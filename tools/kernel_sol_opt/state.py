# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Schema v3 atomic `(target, gpu)` state machine with partitioned contract locking.

Key invariants (post Round 1 & Round 2 adversarial audit):
- F1/R2-S1: Reads `sol_opt.json` directly; locks immutable contract subset (`contract_sha256`),
            warns-only on ops drift (`ops_sha256`).
- F2: `sync_round` never flips `QUEUED`/`R0_PENDING` to `ACTIVE`; persists `input_path` + trajectory.
- F3: Enforces non-empty matching `--session` on every mutating call when lease active (`EXIT=4`);
      enforces `_check_contract_integrity` on every command; `approve_escalation` verifies `BUDGET_ESCALATE`.
- B1/B3: Separates `s2_cleared` from `allow_gpu_release`; `check_stop` requires BOTH `s2_cleared`
         AND all `required_s3_gates` passed at the live clean `git_head`.
- R2-2: Per-item `floor_revision` bump archives previous `hypotheses_tried`.
- R2-3: Explicit `reopen` + `Path.parts` `reopen_affected`; any reopen or S2 change rolls
        `S3/S4/COMPLETED` back to `S2_SEARCH_LOOP` + `ACTIVE` and invalidates old S3 gates.
"""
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

from tools.kernel_sol_opt.audit import path_matches_rule
from tools.kernel_sol_opt.config import (
    compute_contract_sha256,
    compute_ops_sha256,
    get_window,
    load_kso_config,
    required_s3_gates,
    resolve_cfg_path,
)
from tools.kernel_sol_opt.gate import sha256_file
from tools.kernel_sol_opt._io import CLEARED_STATUSES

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


def _check_contract_integrity(state: dict[str, Any], cfg: dict[str, Any]) -> list[str]:
    """Verify immutable contract hash (hard error EXIT=2) and audit ops hash (warn-only) [R2-S1, F3]."""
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


def _kso_ignore_paths(state: dict[str, Any]) -> list[Path]:
    out: list[Path] = []
    if state.get("config_path"):
        out.append(Path(str(state["config_path"])))
    if state.get("state_dir"):
        out.append(Path(str(state["state_dir"])))
    return out


def missing_s3_gates(state: dict[str, Any], worktree: Path | None) -> list[dict[str, str]]:
    """Return required S3 gates that are missing, failed, or stale vs live clean git HEAD [B1, B3]."""
    req = list(state.get("required_s3_gates", []))
    if not req:
        return [{"level": "CONFIG", "reason": "required_s3_gates is empty"}]
    snap = git_snapshot(worktree, ignore_paths=_kso_ignore_paths(state))
    gates = state.get("verification_gates", {})
    missing: list[dict[str, str]] = []
    for lvl in req:
        rec = gates.get(lvl)
        if not isinstance(rec, dict) or rec.get("status") != "passed":
            missing.append({"level": lvl, "reason": "not passed"})
            continue
        if rec.get("dirty"):
            missing.append({"level": lvl, "reason": "gate was recorded on a dirty worktree"})
            continue
        if snap["is_git"]:
            if snap["dirty"]:
                missing.append({"level": lvl, "reason": "worktree has uncommitted changes"})
                continue
            if rec.get("git_head") != snap["head"]:
                missing.append({"level": lvl, "reason": f"stale git_head ({str(rec.get('git_head'))[:8]} != {snap['head'][:8]})"})
                continue
    return missing


def recompute_summary(state: dict[str, Any], worktree: Path | None) -> None:
    """Derive s2_cleared, s3_passed, allow_gpu_release, and stage monotonically from truth [B1, B3, R2-3]."""
    matrix = state.get("target_matrix", {})
    total = len(matrix)
    cleared = sum(1 for r in matrix.values() if r["status"] in ("LOCKED", "BLOCKED_EXTERNAL"))
    s2_cleared = (total > 0 and cleared == total)
    miss = missing_s3_gates(state, worktree)
    s3_passed = (len(miss) == 0)

    state["summary"] = {
        "total": total,
        "cleared": cleared,
        "s2_cleared": s2_cleared,
        "s3_passed": s3_passed,
        "missing_s3_gates": miss,
    }

    if state.get("aborted_by_human"):
        state["allow_gpu_release"] = True
        state["campaign_status"] = "ABORTED_BY_HUMAN"
        return

    if not s2_cleared:
        # Roll back S3/S4/COMPLETED whenever any target reopens [R2-3]
        state["allow_gpu_release"] = False
        if state.get("stage") in ("S3_FINAL_GATE", "S4_RELEASE", "COMPLETED"):
            state["stage"] = "S2_SEARCH_LOOP"
        state["campaign_status"] = "ACTIVE"
        return

    if s2_cleared and not s3_passed:
        state["allow_gpu_release"] = False
        state["stage"] = "S3_FINAL_GATE"
        state["campaign_status"] = "WAITING_S3_GATES"
        return

    state["allow_gpu_release"] = True
    state["stage"] = "COMPLETED"
    state["campaign_status"] = "COMPLETED"


def init_window_state(
    cfg: dict[str, Any],
    window_tag: str,
    session_id: str,
    max_active: int = 2,
    ttl_sec: int = 3600,
    force: bool = False,
    runtime_session_id: str | None = None,
    confirm_file: str | None = None,
) -> dict[str, Any]:
    sp = state_path_for_window(cfg, window_tag)
    with state_lock(sp):
        if sp.is_file():
            if not force:
                raise KsoStateError(f"State already exists at {sp}; use `kso next` or pass --force", code="ALREADY_INITIALIZED")
            existing = load_state(sp)
            existing_lease = existing.get("lease") or {}
            has_rounds = bool(existing.get("round_ledger"))
            other_holder = (
                bool(existing_lease.get("session_id"))
                and existing_lease.get("session_id") != session_id
                and float(existing_lease.get("expires_at") or 0.0) > _now_ts()
            )
            if has_rounds or other_holder:
                if not confirm_file or not Path(confirm_file).is_file():
                    raise KsoStateError(
                        f"Refusing destructive init --force on active/non-empty ledger {sp}; pass --confirm-file containing CONFIRM_RESET",
                        exit_code=EXIT_CONTRACT_OR_GATE,
                        code="FORCE_INIT_REQUIRES_CONFIRM",
                    )
                if "CONFIRM_RESET" not in Path(confirm_file).read_text(encoding="utf-8", errors="ignore"):
                    raise KsoStateError(
                        f"Confirm file {confirm_file} missing token CONFIRM_RESET",
                        exit_code=EXIT_CONTRACT_OR_GATE,
                        code="FORCE_INIT_REQUIRES_CONFIRM",
                    )
        w = get_window(cfg, window_tag)
        wt = worktree_for_window(cfg, window_tag)
        req_gates = required_s3_gates(cfg, window_tag)

        matrix: dict[str, dict[str, Any]] = {}
        active_count = 0
        for t in w["targets"]:
            tid = str(t["id"])
            gpus = [str(g).lower() for g in (t.get("gpus") or w.get("gpus") or [])]
            needs_r0 = bool(t.get("needs_r0_bringup", False))
            base_cls = str(t.get("base_class", "")).lower()
            for g in gpus:
                key = f"{tid}::{g}"
                if base_cls == "small_ref":
                    init_status = "LOCKED"
                elif needs_r0:
                    init_status = "R0_PENDING"
                elif active_count < max_active:
                    init_status = "ACTIVE"
                    active_count += 1
                else:
                    init_status = "QUEUED"
                rec_init: dict[str, Any] = {
                    "target_id": tid,
                    "name": str(t.get("name") or tid),
                    "gpu": g,
                    "category": str(t.get("category", "single_2d")),
                    "priority": str(t.get("priority", "P1")).upper(),
                    "status": init_status,
                    "judge_status": "DONE_SOL" if base_cls == "small_ref" else None,
                    "floor_revision": 1,
                    "budget_accept_rounds": int(t.get("budget_accept_rounds", 6)),
                    "budget_used_rounds": 0,
                    "hypotheses_tried": [],
                    "archived_hypotheses": [],
                    "best_speedup": 1.0,
                    "best_sol_practical_pct": None,
                    "best_sol_theo_pct": None,
                    "best_ratio": None,
                    "depends_files": list(t.get("depends_files", [])),
                    "trajectory": [],
                }
                if t.get("layer") is not None:
                    rec_init["layer"] = str(t["layer"]).lower()
                if base_cls:
                    rec_init["base_class"] = base_cls
                matrix[key] = rec_init

        now = _now_ts()
        rt_sid = detect_runtime_session_id(runtime_session_id)
        state: dict[str, Any] = {
            "schema_version": 3,
            "project": cfg["project"]["name"],
            "window_tag": window_tag,
            "config_path": cfg["_config_path"],
            "state_dir": str(resolve_cfg_path(cfg, cfg.get("paths", {}).get("runs_dir", "./sol_opt_runs"))),
            "worktree": str(wt),
            "contract_sha256": compute_contract_sha256(cfg, window_tag),
            "ops_sha256": compute_ops_sha256(cfg, window_tag),
            "required_s3_gates": req_gates,
            "stage": "S0_INTAKE",
            "campaign_status": "ACTIVE",
            "allow_gpu_release": False,
            "aborted_by_human": False,
            "lease": {
                "session_id": session_id,
                "runtime_session_id": rt_sid,
                "generation": 1,
                "acquired_at": _now_iso(),
                "renewed_at": _now_iso(),
                "expires_at": now + ttl_sec,
                "handoff_pending": False,
                "fenced": False,
                "handoff_token": None,
                "handoff_expires_at": None,
                "successor_id": None,
            },
            "inflight_jobs": {},
            "session_history": [],
            "target_matrix": matrix,
            "round_ledger": [],
            "verification_gates": {},
            "audit_log": [{"at": _now_iso(), "event": "init", "session_id": session_id, "generation": 1}],
            "updated_at": _now_iso(),
        }
        recompute_summary(state, wt)
        _atomic_write(sp, state)
        return state


def _classify_inflight_jobs(state: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (pending_harvestable_jobs, active_keepalives), tagging overdue jobs without killing."""
    jobs = state.get("inflight_jobs") or {}
    now = _now_ts()
    harvestable: list[dict[str, Any]] = []
    keepalives: list[dict[str, Any]] = []
    for jid, rec in jobs.items():
        if not isinstance(rec, dict):
            continue
        st = str(rec.get("status", "running")).lower()
        if st in ("completed", "failed", "cancelled"):
            continue
        started_ts = float(rec.get("started_ts", 0.0) or 0.0)
        timeout_sec = float(rec.get("timeout_sec", 0.0) or 0.0)
        if started_ts > 0 and timeout_sec > 0 and (now - started_ts) > timeout_sec and st != "stale_check_required":
            rec["status"] = "STALE_CHECK_REQUIRED"
        entry = dict(rec)
        entry.setdefault("job_id", jid)
        if str(rec.get("kind", "")).lower() == "keepalive":
            keepalives.append(entry)
        else:
            harvestable.append(entry)
    return harvestable, keepalives


def select_next(cfg: dict[str, Any], window_tag: str, session_id: str | None = None, max_active: int = 2) -> dict[str, Any]:
    """Combined resume + status + active-target promotion (`kso next`)."""
    sp = state_path_for_window(cfg, window_tag)
    with state_lock(sp):
        state = load_state(sp)
        warnings = _check_contract_integrity(state, cfg)
        wt = worktree_for_window(cfg, window_tag)
        if session_id:
            _require_lease(state, session_id, auto_renew=True)

        matrix = state["target_matrix"]
        # Promote REOPEN / QUEUED up to max_active when caller owns the lease (GPU-balanced, never promote small_ref)
        active_keys = [
            k for k, r in matrix.items()
            if r["status"] in ("ACTIVE", "REOPEN") and str(r.get("base_class", "")).lower() != "small_ref"
        ]
        if session_id and len(active_keys) < max_active:
            prio_rank = {"P0": 0, "P1": 1, "P2": 2}
            gpu_active_counts: dict[str, int] = {}
            for k in active_keys:
                g = str(matrix[k].get("gpu", "")).lower()
                gpu_active_counts[g] = gpu_active_counts.get(g, 0) + 1
            queued = [
                k for k, r in matrix.items()
                if r["status"] == "QUEUED" and str(r.get("base_class", "")).lower() != "small_ref"
            ]
            wcfg = get_window(cfg, window_tag)
            tcfg_by_tid = {
                str(t["id"]): t
                for t in (wcfg.get("targets") or [])
                if isinstance(t, dict) and t.get("id")
            }
            e2e_by_tid = {tid: float(t.get("e2e_share", 0.1)) for tid, t in tcfg_by_tid.items()}

            # Collect cleared (target_id, gpu) pairs across current and sibling initialized windows
            cleared_global: set[tuple[str, str]] = {
                (str(r.get("target_id") or k.split("::", 1)[0]), str(r.get("gpu") or "").lower())
                for k, r in matrix.items()
                if r.get("status") in ("LOCKED", "BLOCKED_EXTERNAL")
            }
            for other_w in cfg.get("windows") or []:
                otag = str(other_w.get("tag") or "")
                if not otag or otag == window_tag:
                    continue
                osp = state_path_for_window(cfg, otag)
                if osp.is_file():
                    try:
                        ost = json.loads(osp.read_text(encoding="utf-8"))
                        for ok, orec in (ost.get("target_matrix") or {}).items():
                            if isinstance(orec, dict) and orec.get("status") in ("LOCKED", "BLOCKED_EXTERNAL"):
                                cleared_global.add(
                                    (str(orec.get("target_id") or ok.split("::", 1)[0]), str(orec.get("gpu") or "").lower())
                                )
                    except Exception:
                        pass

            def _resolve_phase(rec: dict[str, Any], key_str: str) -> int:
                tid = str(rec.get("target_id") or key_str.split("::", 1)[0])
                tcfg = tcfg_by_tid.get(tid) or {}
                if tcfg.get("phase") is not None:
                    return int(tcfg["phase"])
                if rec.get("phase") is not None:
                    return int(rec["phase"])
                low = tid.lower()
                cat = str(rec.get("category") or tcfg.get("category") or "single_2d")
                if cat == "comm_3d":
                    return 5 if low.startswith(("fuse3d_", "fused3d_")) else 4
                if low.startswith(("fuse2d_", "fused2d_")):
                    return 3
                if low.startswith("excl_") or str(rec.get("layer") or tcfg.get("layer") or "").lower() == "model_exclusive":
                    return 2
                return 1

            blocked_by_dependencies: dict[str, list[str]] = {}
            eligible_queued: list[str] = []
            for k in queued:
                rec = matrix[k]
                tid = str(rec.get("target_id") or k.split("::", 1)[0])
                g = str(rec.get("gpu") or "").lower()
                deps = list((tcfg_by_tid.get(tid) or {}).get("depends_targets") or rec.get("depends_targets") or [])
                unmet = [d for d in deps if (str(d), g) not in cleared_global]
                if unmet:
                    blocked_by_dependencies[k] = unmet
                else:
                    eligible_queued.append(k)

            while eligible_queued and len(active_keys) < max_active:
                eligible_queued.sort(
                    key=lambda k: (
                        _resolve_phase(matrix[k], k),
                        prio_rank.get(matrix[k]["priority"], 9),
                        gpu_active_counts.get(str(matrix[k].get("gpu", "")).lower(), 0),
                        -e2e_by_tid.get(str(matrix[k].get("target_id") or k.split("::", 1)[0]), 0.1),
                        k,
                    )
                )
                pick = eligible_queued.pop(0)
                matrix[pick]["status"] = "ACTIVE"
                active_keys.append(pick)
                g = str(matrix[pick].get("gpu", "")).lower()
                gpu_active_counts[g] = gpu_active_counts.get(g, 0) + 1
        else:
            blocked_by_dependencies = {}

        pending_jobs, active_keepalives = _classify_inflight_jobs(state)
        recompute_summary(state, wt)
        state["updated_at"] = _now_iso()
        if session_id:
            _atomic_write(sp, state)

        r0_pending = [k for k, r in matrix.items() if r["status"] == "R0_PENDING"]
        if pending_jobs:
            jids = [j["job_id"] for j in pending_jobs]
            next_action = f"Poll/harvest in-flight detached GPU jobs {jids} before dispatching new runs."
        elif state["allow_gpu_release"]:
            next_action = "All targets cleared and S3 gates verified; run `python -m tools.kernel_sol_opt check-stop`."
        elif state["summary"]["s2_cleared"]:
            miss_lvls = [m["level"] for m in state["summary"]["missing_s3_gates"]]
            next_action = f"S2 cleared; run `python -m tools.kernel_sol_opt gate --level <L>` for missing S3 gates: {miss_lvls}"
        elif r0_pending and not active_keys:
            next_action = f"Complete R0 correctness bring-up for {r0_pending}, then `python -m tools.kernel_sol_opt override r0-ready`."
        else:
            next_action = f"Profile & optimize active targets {active_keys}, then run `python -m tools.kernel_sol_opt round`."

        return {
            "window_tag": window_tag,
            "stage": state["stage"],
            "campaign_status": state["campaign_status"],
            "allow_gpu_release": state["allow_gpu_release"],
            "summary": state["summary"],
            "lease": state.get("lease"),
            "active_targets": active_keys,
            "blocked_by_dependencies": blocked_by_dependencies,
            "r0_pending": r0_pending,
            "pending_inflight_jobs": pending_jobs,
            "active_keepalives": active_keepalives,
            "next_action": next_action,
            "warnings": warnings,
        }


def run_round_locked(
    cfg: dict[str, Any],
    window_tag: str,
    session_id: str,
    eval_fn: Any,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Acquire window lock and verify lease BEFORE running judge_round (eliminates TOCTOU)."""
    sp = state_path_for_window(cfg, window_tag)
    with state_lock(sp):
        state = load_state(sp)
        _check_contract_integrity(state, cfg)
        _require_lease(state, session_id, auto_renew=True)
        summary = eval_fn(state)
        if int(summary.get("exit_code", 2)) == 3:
            return summary, None
        new_state = _sync_round_to_state_unlocked(cfg, sp, window_tag, session_id, summary)
        return summary, new_state


def sync_plan_targets(
    cfg: dict[str, Any],
    window_tag: str,
    session_id: str,
    plan_doc: dict[str, Any],
    *,
    reason: str = "plan_sync",
) -> dict[str, Any]:
    """Controlled, audited evolution of candidates from an updated plan.json.

    - Appends newly discovered candidates (e.g. trace-mined fuses) as QUEUED.
    - Updates metadata (depends_files, priority) ONLY on unlocked QUEUED/R0_PENDING targets.
    - Never mutates ACTIVE or LOCKED targets.
    - Re-seals contract_sha256 in state and writes a PLAN_SYNCED audit record.
    """
    sp = state_path_for_window(cfg, window_tag)
    w = get_window(cfg, window_tag)
    win_gpus = [str(g).lower() for g in (w.get("gpus") or [])]
    is_3d_win = any(str(t.get("category", "")) == "comm_3d" for t in (w.get("targets") or []))

    cfg_path_str = cfg.get("_config_path")
    if cfg_path_str and Path(cfg_path_str).suffix.lower() != ".json":
        raise KsoStateError(
            f"sync-plan requires a writable .json config (got {cfg_path_str}); convert .toml to .json first.",
            exit_code=EXIT_CONTRACT_OR_GATE,
            code="UNSUPPORTED_SYNC_FORMAT",
        )

    with state_lock(sp):
        state = load_state(sp)
        _check_contract_integrity(state, cfg)
        _require_lease(state, session_id, auto_renew=True)
        matrix = state["target_matrix"]
        cfg_targets = w.setdefault("targets", [])
        cfg_by_id = {str(t["id"]): t for t in cfg_targets}

        added: list[str] = []
        updated_queued: list[str] = []
        skipped_locked: list[str] = []

        # Build 2D->3D coupling lookup from plan_doc so newly synced 3D targets inherit coupled depends_files
        # WITHOUT ever leaking those 2D files into w3d.owned_files.
        plan_files_by_id: dict[str, list[str]] = {}
        for sec in ("shared_modules", "model_exclusive", "fusion_candidates"):
            for item in plan_doc.get(sec) or []:
                if isinstance(item, dict) and item.get("id"):
                    plan_files_by_id[str(item["id"])] = list(item.get("files") or [])
        coupled_2d_files_by_3d: dict[str, set[str]] = {}
        for cp in plan_doc.get("couplings_2d_to_3d") or []:
            f2, t3 = str(cp.get("from_2d") or ""), str(cp.get("to_3d") or "")
            if f2 and t3:
                coupled_2d_files_by_3d.setdefault(t3, set()).update(plan_files_by_id.get(f2, []))

        new_owned_files: set[str] = set()
        for c in plan_doc.get("candidates_ordered") or []:
            cid = str(c.get("id") or "")
            if not cid:
                continue
            c_is3 = str(c.get("category", "single_2d")) == "comm_3d"
            if c_is3 != is_3d_win:
                continue
            own_files = sorted(set(c.get("files") or []))
            dep_files = set(own_files)
            if c_is3:
                dep_files.update(coupled_2d_files_by_3d.get(cid, set()))
                for src_id in c.get("source_ops") or []:
                    dep_files.update(coupled_2d_files_by_3d.get(str(src_id), set()))
            sorted_deps = sorted(dep_files)
            if cid not in cfg_by_id:
                new_t = {
                    "id": cid,
                    "name": str(c.get("name") or cid),
                    "phase": int(c.get("phase") or (4 if c_is3 else 1)),
                    "depends_targets": list(c.get("depends_targets") or []),
                    "category": str(c.get("category") or "onchip_coupled"),
                    "precision": str(c.get("precision") or "bf16").lower(),
                    "track": str(c.get("track") or "forward_0ulp"),
                    "l2_regime": str(c.get("l2_regime") or "cold_l2").lower(),
                    "small_m_latency": bool(c.get("small_m_latency", False)),
                    "priority": str(c.get("priority") or "P1").upper(),
                    "e2e_share": round(max(0.05, min(0.35, 0.05 * max(1, int(c.get("fan_in", 1))))), 3),
                    "budget_accept_rounds": 6 if str(c.get("priority", "")).upper() == "P0" else 4,
                    "depends_files": sorted_deps,
                }
                if c_is3:
                    new_t["comm_mode"] = "ce_sharp"
                cfg_targets.append(new_t)
                cfg_by_id[cid] = new_t
                new_owned_files.update(own_files)
                for g in win_gpus:
                    mkey = f"{cid}::{g}"
                    matrix[mkey] = {
                        "target_id": cid,
                        "name": new_t["name"],
                        "gpu": g,
                        "phase": int(new_t["phase"]),
                        "depends_targets": list(new_t["depends_targets"]),
                        "category": new_t["category"],
                        "priority": new_t["priority"],
                        "status": "QUEUED",
                        "judge_status": None,
                        "floor_revision": 1,
                        "budget_accept_rounds": int(new_t["budget_accept_rounds"]),
                        "budget_used_rounds": 0,
                        "hypotheses_tried": [],
                        "archived_hypotheses": [],
                        "best_speedup": 1.0,
                        "best_sol_practical_pct": None,
                        "best_ratio": None,
                        "depends_files": list(new_t["depends_files"]),
                        "trajectory": [],
                    }
                added.append(cid)
            else:
                # Only update metadata if ALL GPU instances for this target are still QUEUED/R0_PENDING
                keys = [f"{cid}::{g}" for g in win_gpus if f"{cid}::{g}" in matrix]
                if keys and all(matrix[k]["status"] in ("QUEUED", "R0_PENDING") for k in keys):
                    t_cfg = cfg_by_id[cid]
                    new_deps = sorted(set(t_cfg.get("depends_files") or []) | set(sorted_deps))
                    changed = False
                    if new_deps != sorted(set(t_cfg.get("depends_files") or [])):
                        t_cfg["depends_files"] = new_deps
                        for k in keys:
                            matrix[k]["depends_files"] = list(new_deps)
                        changed = True
                    for mk in ("precision", "track", "l2_regime", "small_m_latency", "phase", "depends_targets"):
                        if mk in c and t_cfg.get(mk) != c[mk]:
                            t_cfg[mk] = c[mk]
                            if mk in ("phase", "depends_targets"):
                                for k in keys:
                                    matrix[k][mk] = c[mk]
                            changed = True
                    if changed:
                        new_owned_files.update(own_files)
                        updated_queued.append(cid)
                else:
                    skipped_locked.append(cid)

        # Persist updated config atomically under a dedicated config lock.
        # Expand owned_files ONLY from target-owned `c["files"]`, NEVER coupled 2D `depends_files`.
        cfg_path_str = cfg.get("_config_path")
        forb = set(w.get("forbidden_files") or [])
        if new_owned_files:
            owned_cur = set(w.get("owned_files") or [])
            for f in sorted(new_owned_files):
                if f not in forb and not any(f.startswith(p) or p == f for p in owned_cur):
                    owned_cur.add(f)
            w["owned_files"] = sorted(owned_cur)

        if cfg_path_str and Path(cfg_path_str).suffix.lower() == ".json":
            cfg_p = Path(cfg_path_str)
            with state_lock(cfg_p):
                disk_cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.is_file() else {}
                disk_wins = disk_cfg.get("windows") or []
                replaced = False
                for idx_w, dw in enumerate(disk_wins):
                    if str(dw.get("tag")) == window_tag:
                        disk_wins[idx_w] = w
                        replaced = True
                        break
                if not replaced:
                    disk_wins.append(w)
                disk_cfg["windows"] = disk_wins
                _atomic_write(cfg_p, disk_cfg)
        state["contract_sha256"] = compute_contract_sha256(cfg, window_tag)
        state["ops_sha256"] = compute_ops_sha256(cfg, window_tag)
        state.setdefault("audit_log", []).append(
            {
                "at": _now_iso(),
                "action": "PLAN_SYNCED",
                "session": session_id,
                "reason": reason,
                "added": added,
                "updated_queued": updated_queued,
            }
        )
        wt = worktree_for_window(cfg, window_tag)
        recompute_summary(state, wt)
        state["updated_at"] = _now_iso()
        _atomic_write(sp, state)
        return {
            "window_tag": window_tag,
            "added": added,
            "updated_queued": updated_queued,
            "skipped_active_or_locked": skipped_locked,
            "contract_sha256": state["contract_sha256"],
            "summary": state["summary"],
        }


def sync_round_to_state(
    cfg: dict[str, Any],
    window_tag: str,
    session_id: str,
    summary: dict[str, Any],
) -> dict[str, Any]:
    """Ingest judge_round output atomically into state (never flips QUEUED/R0_PENDING [F2, F3, R2-2])."""
    sp = state_path_for_window(cfg, window_tag)
    with state_lock(sp):
        return _sync_round_to_state_unlocked(cfg, sp, window_tag, session_id, summary)


def _sync_round_to_state_unlocked(
    cfg: dict[str, Any],
    sp: Path,
    window_tag: str,
    session_id: str,
    summary: dict[str, Any],
) -> dict[str, Any]:
    state = load_state(sp)
    _check_contract_integrity(state, cfg)
    _require_lease(state, session_id, auto_renew=True)
    wt = worktree_for_window(cfg, window_tag)

    gpu_key = str(summary["gpu"]).lower()
    round_idx = int(summary["round"])
    matrix = state["target_matrix"]

    # Record round ledger with deduplication on (gpu, round, input_path) [F2]
    ledger_entry = {
        "gpu": gpu_key,
        "round": round_idx,
        "verdict": summary["verdict"],
        "input_path": summary["input_path"],
        "summary_path": summary.get("summary_path"),
        "at": _now_iso(),
    }
    ledger = state.setdefault("round_ledger", [])
    replaced = False
    for i, old in enumerate(ledger):
        if old.get("gpu") == gpu_key and int(old.get("round", -1)) == round_idx and old.get("input_path") == ledger_entry["input_path"]:
            ledger[i] = ledger_entry
            replaced = True
            break
    if not replaced:
        ledger.append(ledger_entry)

    # Invalidate prior S3 gates whenever new S2 round measurements arrive [B3]
    state["verification_gates"] = {}
    state["stage"] = "S2_SEARCH_LOOP"

    for it in summary.get("items", []):
        if it.get("inherited"):
            continue
        tid = str(it["id"])
        key = f"{tid}::{gpu_key}"
        if key not in matrix:
            continue
        rec = matrix[key]
        # Never mutate untouched QUEUED or R0_PENDING (only submitted items appear here)
        jstat = str(it["status"])
        rec["judge_status"] = jstat
        rec["trajectory"] = it.get("trajectory", rec.get("trajectory", []))

        hyp = it.get("hypothesis_id")
        if hyp and hyp not in rec["hypotheses_tried"]:
            rec["hypotheses_tried"].append(str(hyp))

        if it.get("route_accepted"):
            rec["budget_used_rounds"] = int(rec.get("budget_used_rounds", 0)) + 1

        sp_val = float(it.get("speedup", 1.0))
        basis_sig = it.get("metric_basis_sig")
        prev_sig = rec.get("metric_basis_sig")
        basis_changed = bool(basis_sig and prev_sig and basis_sig != prev_sig)
        if basis_sig:
            rec["metric_basis_sig"] = basis_sig

        # Always persist authoritative latest round measurements to prevent cross-basis staleness
        rec["latest_speedup"] = sp_val
        rec["latest_lat_base_us"] = it.get("lat_base_us")
        rec["latest_lat_cur_us"] = it.get("lat_cur_us")
        rec["latest_ai"] = it.get("ai")
        rec["latest_tf"] = it.get("tf")
        if it.get("sol_practical_pct") is not None:
            rec["latest_sol_practical_pct"] = it["sol_practical_pct"]
        if it.get("sol_theo_pct") is not None:
            rec["latest_sol_theo_pct"] = it["sol_theo_pct"]
        if it.get("ratio_vs_practical_overlap") is not None:
            rec["latest_ratio"] = it["ratio_vs_practical_overlap"]
        if it.get("unfused_sol_pct") is not None:
            rec["unfused_sol_pct"] = it["unfused_sol_pct"]
        if it.get("oss_sota") is not None:
            rec["oss_sota"] = it["oss_sota"]
        elif it.get("ratio_vs_oss_sota") is not None:
            rec["oss_sota"] = {
                "lib": it.get("oss_sota_lib"),
                "ratio": it.get("ratio_vs_oss_sota"),
                "lat_us": it.get("oss_sota_us"),
                "preserves_0ulp": it.get("oss_sota_0ulp"),
            }
        if it.get("fusion_gap_pct") is not None:
            rec["fusion_gap_pct"] = it["fusion_gap_pct"]
        if it.get("bottleneck_engine") is not None:
            rec["bottleneck_engine"] = it["bottleneck_engine"]
        if it.get("dram_traffic_ratio") is not None:
            rec["dram_traffic_ratio"] = it["dram_traffic_ratio"]
        if it.get("fusion_audit_status") is not None:
            rec["fusion_audit_status"] = it["fusion_audit_status"]

        if jstat != "REGRESSION" and (basis_changed or sp_val >= float(rec.get("best_speedup", 1.0))):
            rec["best_speedup"] = sp_val
            if it.get("sol_practical_pct") is not None:
                rec["best_sol_practical_pct"] = it["sol_practical_pct"]
            if it.get("sol_theo_pct") is not None:
                rec["best_sol_theo_pct"] = it["sol_theo_pct"]
            if it.get("ratio_vs_practical_overlap") is not None:
                rec["best_ratio"] = it["ratio_vs_practical_overlap"]

        if str(rec.get("base_class", "")).lower() == "small_ref":
            rec["status"] = "LOCKED"
        elif jstat == "FLOOR_INVALIDATED":
            # Per-item floor bump + isolate old hypotheses [R2-2]
            rec["archived_hypotheses"].append({"floor_revision": rec["floor_revision"], "hypotheses": list(rec["hypotheses_tried"])})
            rec["hypotheses_tried"] = []
            rec["floor_revision"] = int(rec.get("floor_revision", 1)) + 1
            rec["status"] = "ACTIVE"
        elif jstat == "DONE_WALL":
            # Guard against bypassing >=2 distinct hypotheses [F3] or unverified fusion_audit
            if len(it.get("distinct_hypotheses") or []) < 2:
                rec["status"] = "ACTIVE"
            elif it.get("fusion_audit_required") and not it.get("fusion_audit_verified"):
                rec["status"] = "ACTIVE"
            else:
                rec["status"] = "LOCKED"
        elif jstat in ("DONE_SOL", "DONE_LATENCY_FLOOR", "DONE_BUDGET"):
            rec["status"] = "LOCKED"
        elif jstat == "BLOCKED_EXTERNAL":
            rec["status"] = "BLOCKED_EXTERNAL"
            rec["blocker_evidence"] = it.get("blocker_evidence")
        else:
            rec["status"] = "ACTIVE"

    state.setdefault("audit_log", []).append(
        {"at": _now_iso(), "event": "round_sync", "gpu": gpu_key, "round": round_idx, "verdict": summary["verdict"]}
    )
    recompute_summary(state, wt)
    state["updated_at"] = _now_iso()
    _atomic_write(sp, state)
    return state


def record_gate_result(
    cfg: dict[str, Any],
    window_tag: str,
    session_id: str,
    level: str,
    passed: bool,
    exit_code: int,
    cmd: str,
    manifest_sha: str | None = None,
) -> dict[str, Any]:
    sp = state_path_for_window(cfg, window_tag)
    with state_lock(sp):
        state = load_state(sp)
        _check_contract_integrity(state, cfg)
        _require_lease(state, session_id, auto_renew=True)
        wt = worktree_for_window(cfg, window_tag)
        snap = git_snapshot(wt, ignore_paths=_kso_ignore_paths(state))

        state.setdefault("verification_gates", {})[level] = {
            "status": "passed" if passed else "failed",
            "exit_code": int(exit_code),
            "cmd": cmd,
            "git_head": snap["head"],
            "dirty": snap["dirty"],
            "manifest_sha256": manifest_sha,
            "at": _now_iso(),
        }
        state.setdefault("audit_log", []).append({"at": _now_iso(), "event": "gate", "level": level, "passed": passed, "head": snap["head"][:8]})
        recompute_summary(state, wt)
        state["updated_at"] = _now_iso()
        _atomic_write(sp, state)
        return state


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


def override_action(
    cfg: dict[str, Any],
    window_tag: str,
    action: str,
    session_id: str,
    target_id: str | None = None,
    gpu: str | None = None,
    reason: str = "",
    confirm_file: str | None = None,
    changed_files: list[str] | None = None,
    apply: bool = False,
    extend_budget: int = 0,
) -> dict[str, Any]:
    sp = state_path_for_window(cfg, window_tag)
    with state_lock(sp):
        return _override_action_unlocked(
            cfg, sp, window_tag, action, session_id, target_id, gpu, reason, confirm_file, changed_files, apply, extend_budget
        )


def _override_action_unlocked(
    cfg: dict[str, Any],
    sp: Path,
    window_tag: str,
    action: str,
    session_id: str,
    target_id: str | None = None,
    gpu: str | None = None,
    reason: str = "",
    confirm_file: str | None = None,
    changed_files: list[str] | None = None,
    apply: bool = False,
    extend_budget: int = 0,
) -> dict[str, Any]:
    state = load_state(sp)
    _check_contract_integrity(state, cfg)
    _require_lease(state, session_id, auto_renew=True)
    wt = worktree_for_window(cfg, window_tag)
    matrix = state["target_matrix"]

    def _matching_keys() -> list[str]:
        keys = []
        for k, r in matrix.items():
            if target_id and r["target_id"] != target_id:
                continue
            if gpu and r["gpu"] != gpu.lower():
                continue
            keys.append(k)
        return keys

    def _validate_confirm_file(path_str: str | None, label: str) -> tuple[Path, str]:
        if not path_str:
            raise KsoStateError(f"{label} requires --confirm-file")
        cp = Path(path_str).resolve()
        if not cp.is_file() or len(cp.read_text(encoding="utf-8").strip()) < 16:
            raise KsoStateError(f"Invalid human confirmation file for {label}: {cp}")
        # Prevent worker sub-agents from forging confirmation files inside their own writable worktree
        if wt and wt.is_dir():
            try:
                if cp.is_relative_to(wt.resolve()):
                    raise KsoStateError(
                        f"CONFIRM_FILE_INSIDE_WORKTREE: {label} --confirm-file must live outside writable worktree {wt}",
                        code="CONFIRM_FILE_INSIDE_WORKTREE",
                    )
            except ValueError:
                pass
        cdir_raw = str((cfg.get("project") or {}).get("confirm_dir") or os.environ.get("SOL_OPT_CONFIRM_DIR") or "").strip()
        if cdir_raw:
            cdir = resolve_cfg_path(cfg, cdir_raw)
            if cdir is not None and not cp.is_relative_to(cdir.resolve()):
                raise KsoStateError(
                    f"CONFIRM_FILE_OUTSIDE_CONTROLLED_DIR: {cp} must be inside {cdir.resolve()}",
                    code="CONFIRM_FILE_OUTSIDE_CONTROLLED_DIR",
                )
        return cp, sha256_file(cp)

    if action == "r0-ready":
        keys = [k for k in _matching_keys() if matrix[k]["status"] == "R0_PENDING"]
        if not keys:
            raise KsoStateError("No matching R0_PENDING target found")
        for k in keys:
            matrix[k]["status"] = "ACTIVE"
        state["verification_gates"] = {}
        detail = {"promoted_from_r0": keys}

    elif action == "reopen":
        if not target_id or len(reason.strip()) < 8:
            raise KsoStateError("override reopen requires --target and --reason (>=8 chars)")
        keys = _matching_keys()
        if not keys:
            raise KsoStateError(f"Target '{target_id}' not found in window '{window_tag}'")
        for k in keys:
            matrix[k]["status"] = "REOPEN"
            matrix[k]["judge_status"] = "REOPENED"
            matrix[k].pop("judge_signoff_path", None)
            matrix[k]["floor_revision"] = int(matrix[k].get("floor_revision", 1)) + 1
            if matrix[k].get("hypotheses_tried"):
                hist = list(matrix[k].get("archived_hypotheses") or [])
                hist.append({"floor_revision": int(matrix[k]["floor_revision"]) - 1, "hypotheses": matrix[k]["hypotheses_tried"]})
                matrix[k]["archived_hypotheses"] = hist
                matrix[k]["hypotheses_tried"] = []
            matrix[k]["reopen_reason"] = reason.strip()
        state["verification_gates"] = {}
        detail = {"reopened": keys}

    elif action == "reopen-affected":
        files = changed_files or []
        if not files:
            raise KsoStateError("override reopen-affected requires --changed-files")
        # Layer 1 live union: static depends_files + current worktree AST reverse-import closure
        from tools.kernel_sol_opt.planner import compute_live_impact_files

        pkg_name = str((cfg.get("project") or {}).get("name") or "") or None
        explicit_hubs: list[str] = []
        plan_rel = (cfg.get("paths") or {}).get("plan_path")
        if plan_rel:
            pp = resolve_cfg_path(cfg, str(plan_rel))
            if pp and pp.is_file():
                try:
                    explicit_hubs = list((json.loads(pp.read_text(encoding="utf-8")).get("explicit_hubs") or []))
                except Exception:
                    pass
        live_impacted = (
            compute_live_impact_files(wt, files, package=pkg_name, explicit_hubs_raw=explicit_hubs)
            if (wt and wt.is_dir())
            else list(files)
        )
        effective_files = sorted(set(files) | set(live_impacted))
        affected = []
        for k, r in matrix.items():
            if r["status"] != "LOCKED":
                continue
            deps = r.get("depends_files", [])
            if any(path_matches_rule(cf, df) for cf in effective_files for df in deps):
                affected.append(k)
        if apply and affected:
            for k in affected:
                matrix[k]["status"] = "REOPEN"
                matrix[k]["judge_status"] = "REOPENED"
                matrix[k].pop("judge_signoff_path", None)
                matrix[k]["floor_revision"] = int(matrix[k].get("floor_revision", 1)) + 1
                if matrix[k].get("hypotheses_tried"):
                    hist = list(matrix[k].get("archived_hypotheses") or [])
                    hist.append({"floor_revision": int(matrix[k]["floor_revision"]) - 1, "hypotheses": matrix[k]["hypotheses_tried"]})
                    matrix[k]["archived_hypotheses"] = hist
                    matrix[k]["hypotheses_tried"] = []
                matrix[k]["reopen_reason"] = f"depends_files/live-AST touched: {files}"
            state["verification_gates"] = {}
        detail = {
            "affected": affected,
            "applied": bool(apply and affected),
            "live_impacted_files": live_impacted,
        }

    elif action == "block":
        if not target_id or len(reason.strip()) < 16 or not confirm_file:
            raise KsoStateError("override block requires --target, verifiable --reason (>=16 chars), and --confirm-file")
        _, csha = _validate_confirm_file(confirm_file, "override block")
        keys = _matching_keys()
        if not keys:
            raise KsoStateError(f"Target '{target_id}' not found")
        for k in keys:
            matrix[k]["status"] = "BLOCKED_EXTERNAL"
            matrix[k]["blocker_evidence"] = reason.strip()
            matrix[k]["blocker_confirm_sha256"] = csha
        detail = {"blocked": keys, "confirm_sha256": csha}

    elif action == "escalate":
        if not target_id or not confirm_file:
            raise KsoStateError("override escalate requires --target and --confirm-file")
        _, csha = _validate_confirm_file(confirm_file, "override escalate")
        keys = _matching_keys()
        if not keys:
            raise KsoStateError(f"Target '{target_id}' not found")
        for k in keys:
            if matrix[k].get("judge_status") != "BUDGET_ESCALATE":
                raise KsoStateError(f"Target '{k}' is not in BUDGET_ESCALATE (current={matrix[k].get('judge_status')})")
            if extend_budget > 0:
                matrix[k]["budget_accept_rounds"] = int(matrix[k]["budget_accept_rounds"]) + int(extend_budget)
                matrix[k]["status"] = "ACTIVE"
            else:
                matrix[k]["status"] = "LOCKED"
                matrix[k]["judge_status"] = "DONE_BUDGET"
            matrix[k]["escalation_confirm_sha256"] = csha
        detail = {"escalated": keys, "confirm_sha256": csha, "extend_budget": extend_budget}

    elif action == "abort":
        _, csha = _validate_confirm_file(confirm_file, "override abort")
        state["aborted_by_human"] = True
        state["abort_confirm_sha256"] = csha
        detail = {"aborted": True, "confirm_sha256": csha}

    else:
        raise KsoStateError(f"Unknown override action: {action}")

    state.setdefault("audit_log", []).append({"at": _now_iso(), "event": f"override_{action}", "detail": detail})
    recompute_summary(state, wt)
    state["updated_at"] = _now_iso()
    _atomic_write(sp, state)
    return {"window_tag": window_tag, "action": action, "detail": detail, "summary": state["summary"], "allow_gpu_release": state["allow_gpu_release"]}


def reopen_affected_all_windows(
    cfg: dict[str, Any],
    session_id: str,
    changed_files: list[str],
    apply: bool = False,
) -> dict[str, Any]:
    """Propagate upstream base-file edits across ALL initialized windows (2D -> 3D coupling closure)."""
    if not changed_files:
        raise KsoStateError("reopen-affected requires non-empty --changed-files")
    from tools.kernel_sol_opt.planner import compute_live_impact_files

    pkg_name = str((cfg.get("project") or {}).get("name") or "") or None
    explicit_hubs: list[str] = []
    plan_rel = (cfg.get("paths") or {}).get("plan_path")
    if plan_rel:
        pp = resolve_cfg_path(cfg, str(plan_rel))
        if pp and pp.is_file():
            try:
                explicit_hubs = list((json.loads(pp.read_text(encoding="utf-8")).get("explicit_hubs") or []))
            except Exception:
                pass
    live_cache: dict[str, list[str]] = {}
    results: list[dict[str, Any]] = []
    total_affected = 0
    for w in cfg.get("windows") or []:
        wtag = str(w["tag"])
        sp = state_path_for_window(cfg, wtag)
        if not sp.is_file():
            continue
        with state_lock(sp):
            state = load_state(sp)
            _check_contract_integrity(state, cfg)
            lease = state.get("lease") or {}
            # Fail-closed fencing boundary: never mutate a fenced sibling window during handoff;
            # never steal or modify sibling leases, and only transition LOCKED -> REOPEN.
            if apply and bool(lease.get("fenced", False)):
                raise KsoStateError(
                    f"SIBLING_WINDOW_FENCED: window '{wtag}' is fenced during handoff; retry after claim.",
                    exit_code=EXIT_LEASE_CONFLICT,
                    code="SIBLING_WINDOW_FENCED",
                )
            wt = worktree_for_window(cfg, wtag)
            wt_key = str(wt.resolve()) if (wt and wt.is_dir()) else ""
            if wt_key:
                if wt_key not in live_cache:
                    live_cache[wt_key] = compute_live_impact_files(
                        wt, changed_files, package=pkg_name, explicit_hubs_raw=explicit_hubs
                    )
                live_impacted = live_cache[wt_key]
            else:
                live_impacted = list(changed_files)
            effective_files = sorted(set(changed_files) | set(live_impacted))
            matrix = state["target_matrix"]
            affected = [
                k
                for k, r in matrix.items()
                if r.get("status") == "LOCKED"
                and any(path_matches_rule(cf, df) for cf in effective_files for df in (r.get("depends_files") or []))
            ]
            if apply and affected:
                for k in affected:
                    matrix[k]["status"] = "REOPEN"
                    matrix[k]["judge_status"] = "REOPENED"
                    matrix[k].pop("judge_signoff_path", None)
                    matrix[k]["floor_revision"] = int(matrix[k].get("floor_revision", 1)) + 1
                    if matrix[k].get("hypotheses_tried"):
                        hist = list(matrix[k].get("archived_hypotheses") or [])
                        hist.append(
                            {
                                "floor_revision": int(matrix[k]["floor_revision"]) - 1,
                                "hypotheses": matrix[k]["hypotheses_tried"],
                            }
                        )
                        matrix[k]["archived_hypotheses"] = hist
                        matrix[k]["hypotheses_tried"] = []
                    matrix[k]["reopen_reason"] = f"cross-window depends_files/live-AST touched: {changed_files}"
                    matrix[k]["cross_window_invalidated_by"] = session_id
                state["verification_gates"] = {}
                state.setdefault("audit_log", []).append(
                    {
                        "at": _now_iso(),
                        "event": "override_reopen_affected_cross_window",
                        "session_id": session_id,
                        "affected": affected,
                        "changed_files": changed_files,
                        "live_impacted_files": live_impacted,
                    }
                )
                recompute_summary(state, wt)
                state["updated_at"] = _now_iso()
                _atomic_write(sp, state)
            total_affected += len(affected)
            results.append(
                {
                    "window": wtag,
                    "affected": affected,
                    "applied": bool(apply and affected),
                    "live_impacted_files": live_impacted,
                }
            )
    return {
        "changed_files": changed_files,
        "apply": bool(apply),
        "total_affected": total_affected,
        "windows": results,
    }


def check_stop(cfg: dict[str, Any], window_tag: str) -> dict[str, Any]:
    """Fail-closed GPU release check: returns exit_code=0 ONLY when S2 cleared, S3 gates valid, and depends_windows cleared [B1, B3]."""
    sp = state_path_for_window(cfg, window_tag)
    wcfg = get_window(cfg, window_tag)
    dep_windows = [str(x) for x in (wcfg.get("depends_windows") or []) if str(x) != window_tag]
    blocking_windows: list[dict[str, str]] = []
    for dw in dep_windows:
        try:
            dsp = state_path_for_window(cfg, dw)
            if not dsp.is_file():
                blocking_windows.append({"window": dw, "reason": "dependency state file not initialized"})
                continue
            dst = load_state(dsp)
            _check_contract_integrity(dst, cfg)
            dwt = worktree_for_window(cfg, dw)
            recompute_summary(dst, dwt)
            dsum = dst.get("summary") or {}
            if not bool(dsum.get("s2_cleared", False)):
                blocking_windows.append({"window": dw, "reason": f"dependency window '{dw}' s2_cleared is false"})
            elif not bool(dsum.get("s3_passed", False)):
                blocking_windows.append({"window": dw, "reason": f"dependency window '{dw}' s3_passed is false ({dsum.get('missing_s3_gates')})"})
        except Exception as exc:
            blocking_windows.append({"window": dw, "reason": f"dependency check failed: {exc}"})

    with state_lock(sp):
        state = load_state(sp)
        _check_contract_integrity(state, cfg)
        wt = worktree_for_window(cfg, window_tag)
        recompute_summary(state, wt)
        aborted = bool(state.get("aborted_by_human", False))
        eff_blocking = [] if aborted else blocking_windows
        if eff_blocking:
            state["allow_gpu_release"] = False
            if state.get("campaign_status") == "COMPLETED":
                state["campaign_status"] = "ACTIVE"
        _atomic_write(sp, state)
        allowed = bool(state["allow_gpu_release"])
        out = {
            "exit_code": EXIT_OK if allowed else EXIT_CONTRACT_OR_GATE,
            "allow_gpu_release": allowed,
            "blocking_windows": eff_blocking,
        }
        return {
            **out,
            "stage": state["stage"],
            "campaign_status": state["campaign_status"],
            "summary": state["summary"],
        }
