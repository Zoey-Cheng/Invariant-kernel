# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Single-writer TTL leases (monotonic generation + auto-expiring handoff), git snapshots, and GPU slots."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import secrets
import subprocess
import time
from typing import Any, Iterator

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

from tools.kernel_sol_opt.step4_merge.gate import path_matches_rule
from tools.kernel_sol_opt.config import atomic_write_text, compute_contract_sha256, get_window, resolve_cfg_path

EXIT_OK = 0
EXIT_CONTRACT_OR_GATE = 2
EXIT_LEASE_CONFLICT = 4


class KsoStateError(RuntimeError):
    def __init__(self, message: str, exit_code: int = EXIT_CONTRACT_OR_GATE, code: str = "STATE_ERROR"):
        super().__init__(message)
        self.exit_code = exit_code
        self.code = code


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _now_ts() -> float:
    return time.time()


def _atomic_write(path: Path, doc: dict[str, Any]) -> None:
    atomic_write_text(path, json.dumps(doc, indent=2, sort_keys=False) + "\n")


def git_snapshot(worktree: Path | None, ignore_paths: list[Path] | None = None) -> dict[str, Any]:
    if not worktree or not worktree.exists():
        return {"is_git": False, "head": "NO_GIT", "dirty": False}
    r_top = subprocess.run(["git", "-C", str(worktree), "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    if r_top.returncode != 0 or not r_top.stdout.strip():
        return {"is_git": False, "head": "NO_GIT", "dirty": False}
    top = Path(r_top.stdout.strip()).resolve()
    r_head = subprocess.run(["git", "-C", str(top), "rev-parse", "HEAD"], capture_output=True, text=True)
    r_st = subprocess.run(["git", "-C", str(top), "status", "--porcelain"], capture_output=True, text=True)
    ignores = [p.resolve() for p in (ignore_paths or ()) if p is not None]
    dirty = any(
        not any((fp := (top / ln[3:].strip().split(" -> ")[-1].strip()).resolve()) == ig or fp.is_relative_to(ig) for ig in ignores)
        for ln in (r_st.stdout.splitlines() if r_st.returncode == 0 else ())
        if len(ln) >= 4
    )
    return {"is_git": True, "head": r_head.stdout.strip() if r_head.returncode == 0 else "UNKNOWN", "dirty": dirty}


def detect_runtime_session_id(explicit: str | None = None) -> str | None:
    if explicit and explicit.strip():
        return explicit.strip()
    return os.environ.get("SOL_OPT_SESSION_ID", "").strip() or None


@contextmanager
def state_lock(state_path: Path) -> Iterator[None]:
    """Serialize read-modify-write state transitions with an advisory POSIX file lock."""
    lock_path = state_path.parent / f".{state_path.name}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if fcntl is None:  # pragma: no cover
        yield
        return
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def load_state(state_path: Path) -> dict[str, Any]:
    if not state_path.is_file():
        raise KsoStateError(f"State file not found: {state_path}", exit_code=EXIT_CONTRACT_OR_GATE, code="STATE_MISSING")
    return json.loads(state_path.read_text(encoding="utf-8"))


def state_path_for_window(cfg: dict[str, Any], window_tag: str) -> Path:
    w = get_window(cfg, window_tag)
    runs_dir = str((cfg.get("paths") or {}).get("runs_dir") or "./sol_opt_runs")
    sp = resolve_cfg_path(cfg, w.get("state_file") or f"{runs_dir}/state_{window_tag}.json")
    assert sp is not None
    return sp


def worktree_for_window(cfg: dict[str, Any], window_tag: str) -> Path:
    wt = resolve_cfg_path(cfg, get_window(cfg, window_tag).get("worktree"))
    return wt if (wt and wt.exists()) else Path(cfg.get("_base_dir", ".")).resolve()


def _kso_ignore_paths(state: dict[str, Any]) -> list[Path]:
    return [Path(str(state[k])) for k in ("config_path", "state_dir") if state.get(k)]


def _check_contract_integrity(state: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    tag = str(state["window_tag"])
    live = compute_contract_sha256(cfg, tag)
    if live != state.get("contract_sha256"):
        raise KsoStateError(
            f"CONTRACT_TAMPERED: window '{tag}' immutable contract changed (expected {str(state.get('contract_sha256'))[:12]}, got {live[:12]})",
            exit_code=EXIT_CONTRACT_OR_GATE, code="CONTRACT_TAMPERED",
        )
    return []


def _fresh_lease(session_id: str | None, rt_sid: str | None, gen: int, expires_at: float, **extra: Any) -> dict[str, Any]:
    now_iso = _now_iso()
    return {
        "session_id": session_id, "runtime_session_id": rt_sid, "generation": gen,
        "acquired_at": now_iso, "renewed_at": now_iso, "expires_at": expires_at,
        "handoff_pending": False, "fenced": False, "handoff_token": None,
        "handoff_expires_at": None, "successor_id": None, **extra,
    }


def normalize_lease(lease: dict[str, Any] | None, now: float | None = None) -> dict[str, Any]:
    """Auto-clear expired handoff fence so a crashed holder never deadlocks a window or its siblings."""
    out = dict(lease or {})
    ts = _now_ts() if now is None else float(now)
    ho_exp = float(out.get("handoff_expires_at") or 0.0)
    if (out.get("fenced") or out.get("handoff_pending")) and ho_exp > 0.0 and ho_exp <= ts:
        out.update({"fenced": False, "handoff_pending": False, "handoff_token": None, "handoff_expires_at": None})
    return out


def _require_lease(state: dict[str, Any], session_id: str | None, auto_renew: bool = True, ttl_sec: int = 3600) -> None:
    now = _now_ts()
    lease = normalize_lease(state.get("lease"), now)
    state["lease"] = lease
    if lease.get("fenced"):
        raise KsoStateError("LEASE_FENCED: window is fenced pending successor handoff claim or explicit rollback", exit_code=EXIT_LEASE_CONFLICT, code="LEASE_FENCED")
    holder, gen = lease.get("session_id"), max(1, int(lease.get("generation", 1)))
    if holder and float(lease.get("expires_at", 0.0)) > now:
        if not session_id or session_id != holder:
            raise KsoStateError(f"LEASE_HELD_BY_OTHER: active lease held by '{holder}' (caller session='{session_id or ''}')", exit_code=EXIT_LEASE_CONFLICT, code="LEASE_HELD_BY_OTHER")
        if auto_renew:
            lease.update({"expires_at": now + ttl_sec, "renewed_at": _now_iso(), "generation": gen})
            if not lease.get("runtime_session_id") and (rt := detect_runtime_session_id()):
                lease["runtime_session_id"] = rt
            state["lease"] = lease
    else:
        if not session_id:
            raise KsoStateError("SESSION_REQUIRED: mutating commands require --session <id>", exit_code=EXIT_LEASE_CONFLICT, code="SESSION_REQUIRED")
        new_gen = gen + 1 if (holder and holder != session_id) else gen
        state["lease"] = _fresh_lease(session_id, detect_runtime_session_id(), new_gen, now + ttl_sec)


def lease_action(
    cfg: dict[str, Any], window_tag: str, action: str, session_id: str,
    ttl_sec: int = 3600, reason: str = "", handoff_token: str | None = None, runtime_session_id: str | None = None,
) -> dict[str, Any]:
    sp = state_path_for_window(cfg, window_tag)
    with state_lock(sp):
        state = load_state(sp)
        _check_contract_integrity(state, cfg)
        now = _now_ts()
        lease = normalize_lease(state.get("lease"), now)
        state["lease"] = lease
        holder, gen, req_tok = lease.get("session_id"), max(1, int(lease.get("generation", 1))), lease.get("handoff_token")
        active, rt_sid = bool(holder and float(lease.get("expires_at", 0.0)) > now), detect_runtime_session_id(runtime_session_id)

        if action in ("acquire", "claim"):
            if req_tok:
                if not handoff_token or handoff_token != req_tok:
                    raise KsoStateError("HANDOFF_TOKEN_REQUIRED: fenced handoff requires matching --handoff-token", exit_code=EXIT_LEASE_CONFLICT, code="HANDOFF_TOKEN_REQUIRED")
            elif lease.get("fenced"):
                raise KsoStateError("LEASE_FENCED: window is fenced without token; run explicit rollback", exit_code=EXIT_LEASE_CONFLICT, code="LEASE_FENCED")
            elif active and holder != session_id and not lease.get("handoff_pending"):
                raise KsoStateError(f"LEASE_HELD_BY_OTHER: '{holder}' holds active lease", exit_code=EXIT_LEASE_CONFLICT, code="LEASE_HELD_BY_OTHER")
            was_ho = bool(lease.get("handoff_pending") or lease.get("fenced"))
            new_gen = gen + 1 if (was_ho or (holder and holder != session_id)) else gen
            if was_ho and holder:
                state["session_history"] = (list(state.get("session_history") or ()) + [{
                    "generation": gen, "session_id": holder, "runtime_session_id": lease.get("runtime_session_id"),
                    "claimed_by": session_id, "claimed_runtime_session_id": rt_sid, "reason": lease.get("handoff_reason") or "handoff", "at": _now_iso(),
                }])[-20:]
            state["lease"] = _fresh_lease(session_id, rt_sid, new_gen, now + ttl_sec)
        elif action == "renew":
            _require_lease(state, session_id, auto_renew=True, ttl_sec=ttl_sec)
        elif action == "handoff":
            _require_lease(state, session_id, auto_renew=False)
            lease.update({"handoff_pending": True, "fenced": True, "handoff_token": secrets.token_hex(12), "handoff_reason": reason or "context_rotation", "handoff_at": _now_iso(), "handoff_expires_at": now + ttl_sec, "generation": gen})
            state["lease"] = lease
        elif action == "rollback":
            if not lease.get("fenced") and not lease.get("handoff_pending"):
                raise KsoStateError("LEASE_NOT_FENCED: no active fenced handoff to roll back", exit_code=EXIT_LEASE_CONFLICT, code="LEASE_NOT_FENCED")
            if holder and holder != session_id:
                raise KsoStateError(f"LEASE_HELD_BY_OTHER: only '{holder}' can roll back fenced handoff", exit_code=EXIT_LEASE_CONFLICT, code="LEASE_HELD_BY_OTHER")
            lease.update({"fenced": False, "handoff_pending": False, "handoff_token": None, "handoff_expires_at": None, "expires_at": now + ttl_sec, "renewed_at": _now_iso()})
            state["lease"] = lease
        elif action == "release":
            _require_lease(state, session_id, auto_renew=False)
            state["lease"] = _fresh_lease(None, None, gen, 0.0, released_at=_now_iso())
        else:
            raise KsoStateError(f"Unknown lease action: {action}")

        state.setdefault("audit_log", []).append({"at": _now_iso(), "event": f"lease_{action}", "session_id": session_id, "generation": state["lease"].get("generation", gen)})
        state["updated_at"] = _now_iso()
        _atomic_write(sp, state)
        return state["lease"]


def _slots_path(cfg: dict[str, Any], window_tag: str) -> Path:
    runs_dir = resolve_cfg_path(cfg, (cfg.get("paths") or {}).get("runs_dir", "./sol_opt_runs")) or Path("./sol_opt_runs")
    return runs_dir / f"slot_leases_{window_tag}.json"


def _load_slots(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"schema_version": 1, "slots": {}}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {**data, "slots": dict(data.get("slots") or {})} if isinstance(data, dict) else {"schema_version": 1, "slots": {}}


def acquire_slot(cfg: dict[str, Any], window_tag: str, slot_id: str, holder_id: str, target_id: str, allowed_files: list[str], ttl_sec: int = 3600) -> dict[str, Any]:
    """Atomically claim a GPU slot with disjoint file ownership."""
    if not slot_id.strip() or not holder_id.strip() or not target_id.strip():
        raise KsoStateError("slot acquire requires non-empty --slot, --holder, and --target", exit_code=EXIT_LEASE_CONFLICT)
    files = sorted({str(f).strip() for f in allowed_files if str(f).strip()})
    if not files:
        raise KsoStateError("slot acquire requires at least one --files entry", exit_code=EXIT_LEASE_CONFLICT)
    sp, now = _slots_path(cfg, window_tag), _now_ts()
    with state_lock(sp):
        doc = _load_slots(sp)
        active = {k: v for k, v in doc["slots"].items() if float(v.get("expires_at", 0.0)) > now}
        if (cur := active.get(slot_id)) and cur.get("holder_id") != holder_id:
            raise KsoStateError(f"SLOT_BUSY: slot '{slot_id}' is held by '{cur.get('holder_id')}' for '{cur.get('target_id')}'", exit_code=EXIT_LEASE_CONFLICT, code="SLOT_BUSY")
        for oid, rec in active.items():
            if oid == slot_id:
                continue
            for nf in files:
                for of in rec.get("allowed_files") or ():
                    if path_matches_rule(nf, str(of)) or path_matches_rule(str(of), nf):
                        raise KsoStateError(f"SLOT_FILE_OVERLAP: '{nf}' overlaps active slot '{oid}' ({of}, holder={rec.get('holder_id')})", exit_code=EXIT_LEASE_CONFLICT, code="SLOT_FILE_OVERLAP")
        entry = {"slot_id": slot_id, "holder_id": holder_id, "target_id": target_id, "allowed_files": files, "acquired_at": _now_iso(), "expires_at": now + int(ttl_sec)}
        active[slot_id] = entry
        doc.update({"slots": active, "updated_at": _now_iso()})
        _atomic_write(sp, doc)
        return entry


def release_slot(cfg: dict[str, Any], window_tag: str, slot_id: str, holder_id: str | None = None) -> dict[str, Any]:
    sp = _slots_path(cfg, window_tag)
    with state_lock(sp):
        doc = _load_slots(sp)
        if not (cur := doc["slots"].get(slot_id)):
            return {"slot_id": slot_id, "released": False, "detail": "not active"}
        if holder_id and cur.get("holder_id") != holder_id:
            raise KsoStateError(f"SLOT_HELD_BY_OTHER: slot '{slot_id}' held by '{cur.get('holder_id')}'", exit_code=EXIT_LEASE_CONFLICT, code="SLOT_HELD_BY_OTHER")
        doc["slots"].pop(slot_id, None)
        doc["updated_at"] = _now_iso()
        _atomic_write(sp, doc)
        return {"slot_id": slot_id, "released": True}


def list_slots(cfg: dict[str, Any], window_tag: str) -> dict[str, Any]:
    now, sp = _now_ts(), _slots_path(cfg, window_tag)
    with state_lock(sp):
        doc = _load_slots(sp)
    return {"window_tag": window_tag, "active_slots": {k: v for k, v in doc["slots"].items() if float(v.get("expires_at", 0.0)) > now}}


def verify_slot_files(cfg: dict[str, Any], window_tag: str, slot_id: str, changed_files: list[str]) -> dict[str, Any]:
    sp = _slots_path(cfg, window_tag)
    with state_lock(sp):
        cur = _load_slots(sp)["slots"].get(slot_id)
    if not cur:
        raise KsoStateError(f"Slot '{slot_id}' is not active", exit_code=EXIT_LEASE_CONFLICT, code="SLOT_NOT_FOUND")
    allowed = [str(f) for f in (cur.get("allowed_files") or ())]
    violations = [cf for cf in changed_files if not any(path_matches_rule(cf, af) for af in allowed)]
    return {"slot_id": slot_id, "holder_id": cur.get("holder_id"), "target_id": cur.get("target_id"), "passed": not violations, "violations": violations}
