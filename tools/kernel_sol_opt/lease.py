# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Atomic file locking, git worktree snapshots, contract integrity, and fenced session leases."""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

from tools.kernel_sol_opt.config import (
    compute_contract_sha256,
    compute_ops_sha256,
    get_window,
    resolve_cfg_path,
)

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


def git_snapshot(worktree: Path | None, ignore_paths: list[Path] | None = None) -> dict[str, Any]:
    if not worktree or not (worktree / ".git").exists():
        return {"is_git": False, "head": "NO_GIT", "dirty": False}
    r_head = subprocess.run(["git", "-C", str(worktree), "rev-parse", "HEAD"], capture_output=True, text=True)
    r_st = subprocess.run(["git", "-C", str(worktree), "status", "--porcelain"], capture_output=True, text=True)
    ignores = [p.resolve() for p in (ignore_paths or []) if p is not None]
    dirty = False
    if r_st.returncode == 0:
        for line in r_st.stdout.splitlines():
            if len(line) < 4:
                continue
            rel = line[3:].strip().split(" -> ")[-1].strip()
            fp = (worktree / rel).resolve()
            if any(fp == ig or fp.is_relative_to(ig) for ig in ignores):
                continue
            dirty = True
            break
    return {
        "is_git": True,
        "head": r_head.stdout.strip() if r_head.returncode == 0 else "UNKNOWN",
        "dirty": dirty,
    }


def detect_runtime_session_id(explicit: str | None = None) -> str | None:
    """Resolve optional generic session id from environment."""
    if explicit and explicit.strip():
        return explicit.strip()
    val = os.environ.get("SOL_OPT_SESSION_ID", "").strip()
    return val or None


@contextmanager
def state_lock(state_path: Path) -> Iterator[None]:
    """Serialize read-modify-write state transitions with an advisory POSIX file lock."""
    lock_path = state_path.parent / f".{state_path.name}.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if fcntl is None:  # pragma: no cover - non-POSIX fallback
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


def _atomic_write(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".kso_state_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=2, sort_keys=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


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
    if wt and wt.exists():
        return wt
    return Path(cfg.get("_base_dir", ".")).resolve()


def _kso_ignore_paths(state: dict[str, Any]) -> list[Path]:
    out: list[Path] = []
    if state.get("config_path"):
        out.append(Path(str(state["config_path"])))
    if state.get("state_dir"):
        out.append(Path(str(state["state_dir"])))
    return out


def _check_contract_integrity(state: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    """Verify immutable contract hash (hard error EXIT=2) and audit ops hash (warn-only)."""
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


def _require_lease(state: dict[str, Any], session_id: str | None, auto_renew: bool = True, ttl_sec: int = 3600) -> None:
    """Enforce single-writer fenced lease on all mutations (expired handoff NEVER auto-unfences)."""
    lease = state.get("lease") or {}
    if lease.get("fenced"):
        raise KsoStateError(
            "LEASE_FENCED: window is fenced pending successor handoff claim or explicit rollback",
            exit_code=EXIT_LEASE_CONFLICT,
            code="LEASE_FENCED",
        )
    holder = lease.get("session_id")
    expires_at = float(lease.get("expires_at", 0.0))
    now = _now_ts()
    active = bool(holder and expires_at > now)
    gen = max(1, int(lease.get("generation", 1)))

    if active:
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
            raise KsoStateError(
                "SESSION_REQUIRED: mutating commands require --session <id>",
                exit_code=EXIT_LEASE_CONFLICT,
                code="SESSION_REQUIRED",
            )
        state["lease"] = {
            "session_id": session_id,
            "runtime_session_id": detect_runtime_session_id(),
            "generation": gen,
            "acquired_at": _now_iso(),
            "renewed_at": _now_iso(),
            "expires_at": now + ttl_sec,
            "handoff_pending": False,
            "fenced": False,
            "handoff_token": None,
            "handoff_expires_at": None,
            "successor_id": None,
        }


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
                    raise KsoStateError(
                        "HANDOFF_TOKEN_REQUIRED: fenced handoff requires matching --handoff-token",
                        exit_code=EXIT_LEASE_CONFLICT,
                        code="HANDOFF_TOKEN_REQUIRED",
                    )
            elif lease.get("fenced"):
                raise KsoStateError(
                    "LEASE_FENCED: window is fenced without token; run explicit rollback or pass valid token",
                    exit_code=EXIT_LEASE_CONFLICT,
                    code="LEASE_FENCED",
                )
            elif active and holder != session_id and not lease.get("handoff_pending"):
                raise KsoStateError(
                    f"LEASE_HELD_BY_OTHER: '{holder}' holds active lease",
                    exit_code=EXIT_LEASE_CONFLICT,
                    code="LEASE_HELD_BY_OTHER",
                )

            was_handoff = bool(lease.get("handoff_pending") or lease.get("fenced"))
            new_gen = gen + 1 if (was_handoff or (holder and holder != session_id)) else gen
            if was_handoff and holder:
                hist = list(state.get("session_history") or [])
                hist.append(
                    {
                        "generation": gen,
                        "session_id": holder,
                        "runtime_session_id": lease.get("runtime_session_id"),
                        "claimed_by": session_id,
                        "claimed_runtime_session_id": rt_sid,
                        "reason": lease.get("handoff_reason") or "handoff",
                        "at": _now_iso(),
                    }
                )
                state["session_history"] = hist[-20:]
            state["lease"] = {
                "session_id": session_id,
                "runtime_session_id": rt_sid,
                "generation": new_gen,
                "acquired_at": _now_iso(),
                "renewed_at": _now_iso(),
                "expires_at": now + ttl_sec,
                "handoff_pending": False,
                "fenced": False,
                "handoff_token": None,
                "handoff_expires_at": None,
                "successor_id": None,
            }
        elif action == "renew":
            _require_lease(state, session_id, auto_renew=True, ttl_sec=ttl_sec)
        elif action == "handoff":
            _require_lease(state, session_id, auto_renew=False)
            lease["handoff_pending"] = True
            lease["handoff_reason"] = reason or "context_rotation"
            lease["handoff_at"] = _now_iso()
            lease["generation"] = gen
            state["lease"] = lease
        elif action == "release":
            _require_lease(state, session_id, auto_renew=False)
            state["lease"] = {
                "session_id": None,
                "runtime_session_id": None,
                "generation": gen,
                "expires_at": 0.0,
                "handoff_pending": False,
                "fenced": False,
                "handoff_token": None,
                "handoff_expires_at": None,
                "successor_id": None,
                "released_at": _now_iso(),
            }
        else:
            raise KsoStateError(f"Unknown lease action: {action}")

        state.setdefault("audit_log", []).append(
            {"at": _now_iso(), "event": f"lease_{action}", "session_id": session_id, "generation": state["lease"].get("generation", gen)}
        )
        state["updated_at"] = _now_iso()
        _atomic_write(sp, state)
        return state["lease"]
