# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Single-writer window leases (96-bit fenced handoff), git snapshots, and disjoint GPU slots."""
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

from tools.kernel_sol_opt.config import (
    atomic_write_text,
    compute_contract_sha256,
    compute_ops_sha256,
    get_window,
    resolve_cfg_path,
)
from tools.kernel_sol_opt.auto_opt.gate import path_matches_rule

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
    repo_top = Path(r_top.stdout.strip()).resolve()
    r_head = subprocess.run(["git", "-C", str(repo_top), "rev-parse", "HEAD"], capture_output=True, text=True)
    r_st = subprocess.run(["git", "-C", str(repo_top), "status", "--porcelain"], capture_output=True, text=True)
    ignores = [p.resolve() for p in (ignore_paths or []) if p is not None]
    dirty = False
    if r_st.returncode == 0:
        for line in r_st.stdout.splitlines():
            if len(line) < 4:
                continue
            rel = line[3:].strip().split(" -> ")[-1].strip()
            fp = (repo_top / rel).resolve()
            if not any(fp == ig or fp.is_relative_to(ig) for ig in ignores):
                dirty = True
                break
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
    w = get_window(cfg, window_tag)
    wt = resolve_cfg_path(cfg, w.get("worktree"))
    return wt if (wt and wt.exists()) else Path(cfg.get("_base_dir", ".")).resolve()


def _kso_ignore_paths(state: dict[str, Any]) -> list[Path]:
    return [Path(str(state[k])) for k in ("config_path", "state_dir") if state.get(k)]


def _check_contract_integrity(state: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    tag = str(state["window_tag"])
    live_contract = compute_contract_sha256(cfg, tag)
    if live_contract != state.get("contract_sha256"):
        raise KsoStateError(
            f"CONTRACT_TAMPERED: window '{tag}' immutable contract changed "
            f"(expected {str(state.get('contract_sha256'))[:12]}, got {live_contract[:12]})",
            exit_code=EXIT_CONTRACT_OR_GATE,
            code="CONTRACT_TAMPERED",
        )
    warnings: list[str] = []
    live_ops = compute_ops_sha256(cfg, tag)
    if live_ops != state.get("ops_sha256"):
        warnings.append(f"ops_sha256 changed ({str(state.get('ops_sha256'))[:12]} -> {live_ops[:12]})")
        state["ops_sha256"] = live_ops
        state.setdefault("audit_log", []).append({"at": _now_iso(), "event": "ops_drift", "detail": warnings[-1]})
    return warnings


def _fresh_lease(session_id: str | None, rt_sid: str | None, gen: int, expires_at: float, **extra: Any) -> dict[str, Any]:
    now_iso = _now_iso()
    rec = {
        "session_id": session_id,
        "runtime_session_id": rt_sid,
        "generation": gen,
        "acquired_at": now_iso,
        "renewed_at": now_iso,
        "expires_at": expires_at,
        "handoff_pending": False,
        "fenced": False,
        "handoff_token": None,
        "handoff_expires_at": None,
        "successor_id": None,
    }
    rec.update(extra)
    return rec


def _require_lease(state: dict[str, Any], session_id: str | None, auto_renew: bool = True, ttl_sec: int = 3600) -> None:
    lease = state.get("lease") or {}
    if lease.get("fenced"):
        raise KsoStateError(
            "LEASE_FENCED: window is fenced pending successor handoff claim or explicit rollback",
            exit_code=EXIT_LEASE_CONFLICT,
            code="LEASE_FENCED",
        )
    holder = lease.get("session_id")
    now = _now_ts()
    gen = max(1, int(lease.get("generation", 1)))
    if holder and float(lease.get("expires_at", 0.0)) > now:
        if not session_id or session_id != holder:
            raise KsoStateError(
                f"LEASE_HELD_BY_OTHER: active lease held by '{holder}' (caller session='{session_id or ''}')",
                exit_code=EXIT_LEASE_CONFLICT,
                code="LEASE_HELD_BY_OTHER",
            )
        if auto_renew:
            lease["expires_at"] = now + ttl_sec
            lease["renewed_at"] = _now_iso()
            lease["generation"] = gen
            if not lease.get("runtime_session_id"):
                rt_sid = detect_runtime_session_id()
                if rt_sid:
                    lease["runtime_session_id"] = rt_sid
            state["lease"] = lease
    else:
        if not session_id:
            raise KsoStateError("SESSION_REQUIRED: mutating commands require --session <id>", exit_code=EXIT_LEASE_CONFLICT, code="SESSION_REQUIRED")
        state["lease"] = _fresh_lease(session_id, detect_runtime_session_id(), gen, now + ttl_sec)


def lease_action(
    cfg: dict[str, Any],
    window_tag: str,
    action: str,
    session_id: str,
    ttl_sec: int = 3600,
    reason: str = "",
    handoff_token: str | None = None,
    runtime_session_id: str | None = None,
) -> dict[str, Any]:
    sp = state_path_for_window(cfg, window_tag)
    with state_lock(sp):
        state = load_state(sp)
        _check_contract_integrity(state, cfg)
        now = _now_ts()
        lease = state.get("lease") or {}
        holder = lease.get("session_id")
        active = bool(holder and float(lease.get("expires_at", 0.0)) > now)
        gen = max(1, int(lease.get("generation", 1)))
        req_token = lease.get("handoff_token")
        rt_sid = detect_runtime_session_id(runtime_session_id)

        if action in ("acquire", "claim"):
            if req_token:
                if not handoff_token or handoff_token != req_token:
                    raise KsoStateError("HANDOFF_TOKEN_REQUIRED: fenced handoff requires matching --handoff-token", exit_code=EXIT_LEASE_CONFLICT, code="HANDOFF_TOKEN_REQUIRED")
            elif lease.get("fenced"):
                raise KsoStateError("LEASE_FENCED: window is fenced without token; run explicit rollback", exit_code=EXIT_LEASE_CONFLICT, code="LEASE_FENCED")
            elif active and holder != session_id and not lease.get("handoff_pending"):
                raise KsoStateError(f"LEASE_HELD_BY_OTHER: '{holder}' holds active lease", exit_code=EXIT_LEASE_CONFLICT, code="LEASE_HELD_BY_OTHER")

            was_handoff = bool(lease.get("handoff_pending") or lease.get("fenced"))
            new_gen = gen + 1 if (was_handoff or (holder and holder != session_id)) else gen
            if was_handoff and holder:
                hist = list(state.get("session_history") or [])
                hist.append({
                    "generation": gen, "session_id": holder, "runtime_session_id": lease.get("runtime_session_id"),
                    "claimed_by": session_id, "claimed_runtime_session_id": rt_sid,
                    "reason": lease.get("handoff_reason") or "handoff", "at": _now_iso(),
                })
                state["session_history"] = hist[-20:]
            state["lease"] = _fresh_lease(session_id, rt_sid, new_gen, now + ttl_sec)
        elif action == "renew":
            _require_lease(state, session_id, auto_renew=True, ttl_sec=ttl_sec)
        elif action == "handoff":
            _require_lease(state, session_id, auto_renew=False)
            lease.update({
                "handoff_pending": True, "fenced": True, "handoff_token": secrets.token_hex(12),
                "handoff_reason": reason or "context_rotation", "handoff_at": _now_iso(),
                "handoff_expires_at": now + ttl_sec, "generation": gen,
            })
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


# ---- Disjoint GPU Slot + File-Ownership Coordinator ----


def _slots_path(cfg: dict[str, Any], window_tag: str) -> Path:
    runs_dir = resolve_cfg_path(cfg, (cfg.get("paths") or {}).get("runs_dir", "./sol_opt_runs")) or Path("./sol_opt_runs")
    return runs_dir / f"slot_leases_{window_tag}.json"


def _load_slots(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"schema_version": 1, "slots": {}}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return {"schema_version": 1, "slots": {}}
    data.setdefault("slots", {})
    return data


def acquire_slot(
    cfg: dict[str, Any],
    window_tag: str,
    slot_id: str,
    holder_id: str,
    target_id: str,
    allowed_files: list[str],
    ttl_sec: int = 3600,
) -> dict[str, Any]:
    """Atomically claim a GPU slot with disjoint file ownership."""
    if not slot_id.strip() or not holder_id.strip() or not target_id.strip():
        raise KsoStateError("slot acquire requires non-empty --slot, --holder, and --target", exit_code=EXIT_LEASE_CONFLICT)
    files = sorted({str(f).strip() for f in allowed_files if str(f).strip()})
    if not files:
        raise KsoStateError("slot acquire requires at least one --files entry", exit_code=EXIT_LEASE_CONFLICT)

    sp = _slots_path(cfg, window_tag)
    now = _now_ts()
    with state_lock(sp):
        doc = _load_slots(sp)
        active_slots = {k: v for k, v in (doc["slots"] or {}).items() if float(v.get("expires_at", 0.0)) > now}
        cur = active_slots.get(slot_id)
        if cur and cur.get("holder_id") != holder_id:
            raise KsoStateError(f"SLOT_BUSY: slot '{slot_id}' is held by '{cur.get('holder_id')}' for '{cur.get('target_id')}'", exit_code=EXIT_LEASE_CONFLICT, code="SLOT_BUSY")
        for other_id, rec in active_slots.items():
            if other_id == slot_id:
                continue
            for nf in files:
                for of in rec.get("allowed_files") or []:
                    if path_matches_rule(nf, str(of)) or path_matches_rule(str(of), nf):
                        raise KsoStateError(
                            f"SLOT_FILE_OVERLAP: '{nf}' overlaps active slot '{other_id}' ({of}, holder={rec.get('holder_id')})",
                            exit_code=EXIT_LEASE_CONFLICT,
                            code="SLOT_FILE_OVERLAP",
                        )
        entry = {"slot_id": slot_id, "holder_id": holder_id, "target_id": target_id, "allowed_files": files, "acquired_at": _now_iso(), "expires_at": now + int(ttl_sec)}
        active_slots[slot_id] = entry
        doc["slots"] = active_slots
        doc["updated_at"] = _now_iso()
        _atomic_write(sp, doc)
        return entry


def release_slot(cfg: dict[str, Any], window_tag: str, slot_id: str, holder_id: str | None = None) -> dict[str, Any]:
    sp = _slots_path(cfg, window_tag)
    with state_lock(sp):
        doc = _load_slots(sp)
        slots: dict[str, Any] = doc["slots"]
        cur = slots.get(slot_id)
        if not cur:
            return {"slot_id": slot_id, "released": False, "detail": "not active"}
        if holder_id and cur.get("holder_id") != holder_id:
            raise KsoStateError(f"SLOT_HELD_BY_OTHER: slot '{slot_id}' held by '{cur.get('holder_id')}'", exit_code=EXIT_LEASE_CONFLICT, code="SLOT_HELD_BY_OTHER")
        slots.pop(slot_id, None)
        doc["updated_at"] = _now_iso()
        _atomic_write(sp, doc)
        return {"slot_id": slot_id, "released": True}


def list_slots(cfg: dict[str, Any], window_tag: str) -> dict[str, Any]:
    now = _now_ts()
    sp = _slots_path(cfg, window_tag)
    with state_lock(sp):
        doc = _load_slots(sp)
    return {"window_tag": window_tag, "active_slots": {k: v for k, v in (doc.get("slots") or {}).items() if float(v.get("expires_at", 0.0)) > now}}


def verify_slot_files(cfg: dict[str, Any], window_tag: str, slot_id: str, changed_files: list[str]) -> dict[str, Any]:
    sp = _slots_path(cfg, window_tag)
    with state_lock(sp):
        cur = (_load_slots(sp).get("slots") or {}).get(slot_id)
    if not cur:
        raise KsoStateError(f"Slot '{slot_id}' is not active", exit_code=EXIT_LEASE_CONFLICT, code="SLOT_NOT_FOUND")
    allowed = [str(f) for f in (cur.get("allowed_files") or [])]
    violations = [cf for cf in changed_files if not any(path_matches_rule(cf, af) for af in allowed)]
    return {"slot_id": slot_id, "holder_id": cur.get("holder_id"), "target_id": cur.get("target_id"), "passed": not violations, "violations": violations}
