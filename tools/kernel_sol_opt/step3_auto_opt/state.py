# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Atomic ``(target, gpu)`` campaign state machine with partitioned contract locking."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tools.kernel_sol_opt.step4_merge.experience import (
    DEFAULT_LEDGER_RELPATH,
    load_experience_ledger,
    lookup_winning_tactics,
    resolve_arch_family,
)
from tools.kernel_sol_opt.step4_merge.gate import path_matches_rule, sha256_file
from tools.kernel_sol_opt.step3_auto_opt.locks import (
    EXIT_CONTRACT_OR_GATE,
    EXIT_LEASE_CONFLICT,
    EXIT_OK,
    KsoStateError,
    _atomic_write,
    _check_contract_integrity,
    _kso_ignore_paths,
    _now_iso,
    _now_ts,
    _require_lease,
    detect_runtime_session_id,
    git_snapshot,
    list_slots,
    load_state,
    normalize_lease,
    state_lock,
    state_path_for_window,
    worktree_for_window,
)
from tools.kernel_sol_opt.config import (
    compute_contract_sha256,
    get_window,
    required_s3_gates,
    resolve_cfg_path,
    validate_kso_config,
)
from tools.kernel_sol_opt.sol import load_gpu_specs
from tools.kernel_sol_opt.step2_fusion_plan.scope import (
    TARGET_OPTIONAL_KEYS,
    candidate_owned_files,
    is_candidate_emittable,
    plan_candidate_to_target_cfg,
)


def _policy_thresholds(cfg: dict[str, Any]) -> dict[str, Any]:
    ov = resolve_cfg_path(cfg, (cfg.get("hardware") or {}).get("specs_overlay"))
    return dict(load_gpu_specs(overlay_path=ov).get("stopping_thresholds") or {})


def missing_s3_gates(state: dict[str, Any], worktree: Path | None) -> list[dict[str, str]]:
    req = list(state.get("required_s3_gates", ()))
    if not req:
        return [{"level": "CONFIG", "reason": "required_s3_gates is empty"}]
    snap = git_snapshot(worktree, ignore_paths=_kso_ignore_paths(state))
    gates = state.get("verification_gates", {})
    missing: list[dict[str, str]] = []
    for lvl in req:
        rec = gates.get(lvl)
        if not isinstance(rec, dict) or rec.get("status") != "passed":
            missing.append({"level": lvl, "reason": "not passed"})
        elif rec.get("dirty"):
            missing.append({"level": lvl, "reason": "gate was recorded on a dirty worktree"})
        elif snap["is_git"] and snap["dirty"]:
            missing.append({"level": lvl, "reason": "worktree has uncommitted changes"})
        elif snap["is_git"] and rec.get("git_head") != snap["head"]:
            missing.append({"level": lvl, "reason": f"stale git_head ({str(rec.get('git_head'))[:8]} != {snap['head'][:8]})"})
    return missing


def recompute_summary(state: dict[str, Any], worktree: Path | None) -> None:
    matrix = state.get("target_matrix", {})
    total = len(matrix)
    cleared = sum(1 for r in matrix.values() if r["status"] in ("LOCKED", "BLOCKED_EXTERNAL"))
    s2_ok = total > 0 and cleared == total
    miss = missing_s3_gates(state, worktree)
    s3_ok = not miss
    state["summary"] = {"total": total, "cleared": cleared, "s2_cleared": s2_ok, "s3_passed": s3_ok, "missing_s3_gates": miss}
    if state.get("aborted_by_human"):
        state["allow_gpu_release"], state["campaign_status"] = True, "ABORTED_BY_HUMAN"
    elif not s2_ok:
        state["allow_gpu_release"], state["campaign_status"] = False, "ACTIVE"
        if state.get("stage") in ("S3_FINAL_GATE", "S4_RELEASE", "COMPLETED"):
            state["stage"] = "S2_SEARCH_LOOP"
    elif not s3_ok:
        state["allow_gpu_release"], state["stage"], state["campaign_status"] = False, "S3_FINAL_GATE", "WAITING_S3_GATES"
    else:
        state["allow_gpu_release"], state["stage"], state["campaign_status"] = True, "COMPLETED", "COMPLETED"


def _init_matrix_entry(t: dict[str, Any], gpu: str, *, depends_files: list[str] | None = None, depends_targets: list[str] | None = None) -> dict[str, Any]:
    tid, base_cls = str(t["id"]), str(t.get("base_class", "")).lower()
    init_st = "LOCKED" if base_cls == "small_ref" else ("R0_PENDING" if t.get("needs_r0_bringup") else "QUEUED")
    rec: dict[str, Any] = {
        "target_id": tid, "name": str(t.get("name") or tid), "gpu": gpu,
        "category": str(t.get("category", "single_2d")), "priority": str(t.get("priority", "P1")).upper(),
        "status": init_st, "judge_status": "DONE_SOL" if base_cls == "small_ref" else None,
        "floor_revision": 1, "budget_accept_rounds": int(t.get("budget_accept_rounds", 6)), "budget_used_rounds": 0,
        "total_attempts": 0, "consecutive_failures": 0, "started_at_ts": None, "top_candidates": [],
        "hypotheses_tried": [], "archived_hypotheses": [], "best_speedup": 1.0,
        "best_sol_practical_pct": None, "best_sol_theo_pct": None, "best_ratio": None,
        "depends_files": list(depends_files if depends_files is not None else (t.get("depends_files") or ())),
        "depends_targets": list(depends_targets if depends_targets is not None else [str(d) for d in (t.get("depends_targets") or ()) if str(d)]),
        "trajectory": [],
    }
    if t.get("phase") is not None:
        rec["phase"] = int(t["phase"])
    if t.get("layer") is not None:
        rec["layer"] = str(t["layer"]).lower()
    if base_cls:
        rec["base_class"] = base_cls
    if t.get("fusion_state"):
        rec["fusion_state"] = str(t["fusion_state"])
    if t.get("trigger_action") is not None:
        rec["trigger_action"] = str(t["trigger_action"]).strip().lower()
    return rec


def init_window_state(
    cfg: dict[str, Any], window_tag: str, session_id: str, max_active: int = 2,
    ttl_sec: int = 3600, force: bool = False, runtime_session_id: str | None = None, confirm_file: str | None = None,
) -> dict[str, Any]:
    sp = state_path_for_window(cfg, window_tag)
    with state_lock(sp):
        if sp.is_file():
            if not force:
                raise KsoStateError(f"State already exists at {sp}; use `kso next` or pass --force", code="ALREADY_INITIALIZED")
            ex = load_state(sp)
            ex_l = ex.get("lease") or {}
            other = bool(ex_l.get("session_id") and ex_l.get("session_id") != session_id and float(ex_l.get("expires_at") or 0.0) > _now_ts())
            if (ex.get("round_ledger") or other) and not (confirm_file and Path(confirm_file).is_file()):
                raise KsoStateError(f"Refusing destructive init --force on active/non-empty ledger {sp}; pass existing --confirm-file", exit_code=EXIT_CONTRACT_OR_GATE, code="FORCE_INIT_REQUIRES_CONFIRM")
        w, wt = get_window(cfg, window_tag), worktree_for_window(cfg, window_tag)
        matrix = {
            f"{t['id']}::{str(g).lower()}": _init_matrix_entry(t, str(g).lower())
            for t in w["targets"] for g in (t.get("gpus") or w.get("gpus") or ())
        }
        _promote_eligible_targets(cfg, window_tag, matrix, [], max_active)
        now = _now_ts()
        state: dict[str, Any] = {
            "schema_version": 3, "project": cfg["project"]["name"], "window_tag": window_tag,
            "config_path": cfg["_config_path"],
            "state_dir": str(resolve_cfg_path(cfg, cfg.get("paths", {}).get("runs_dir", "./sol_opt_runs"))),
            "worktree": str(wt), "contract_sha256": compute_contract_sha256(cfg, window_tag),
            "required_s3_gates": required_s3_gates(cfg, window_tag), "stage": "S0_INTAKE",
            "campaign_status": "ACTIVE", "allow_gpu_release": False, "aborted_by_human": False,
            "lease": {
                "session_id": session_id, "runtime_session_id": detect_runtime_session_id(runtime_session_id),
                "generation": 1, "acquired_at": _now_iso(), "renewed_at": _now_iso(), "expires_at": now + ttl_sec,
                "handoff_pending": False, "fenced": False, "handoff_token": None, "handoff_expires_at": None, "successor_id": None,
            },
            "session_history": [], "target_matrix": matrix, "round_ledger": [], "verification_gates": {},
            "audit_log": [{"at": _now_iso(), "event": "init", "session_id": session_id, "generation": 1}],
            "updated_at": _now_iso(),
        }
        recompute_summary(state, wt)
        _atomic_write(sp, state)
        return state


def _collect_cleared_global(cfg: dict[str, Any], window_tag: str, matrix: dict[str, dict[str, Any]]) -> set[tuple[str, str]]:
    cleared = {(str(r.get("target_id") or k.split("::", 1)[0]), str(r.get("gpu") or "").lower()) for k, r in matrix.items() if r.get("status") in ("LOCKED", "BLOCKED_EXTERNAL")}
    for ow in cfg.get("windows") or ():
        otag = str(ow.get("tag") or "")
        if not otag or otag == window_tag:
            continue
        osp = state_path_for_window(cfg, otag)
        if not osp.is_file():
            continue
        try:
            ost = json.loads(osp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise KsoStateError(f"CORRUPT_SIBLING_STATE: sibling window '{otag}' state unreadable: {exc}", exit_code=EXIT_CONTRACT_OR_GATE, code="CORRUPT_SIBLING_STATE") from exc
        cleared.update((str(r.get("target_id") or k.split("::", 1)[0]), str(r.get("gpu") or "").lower()) for k, r in (ost.get("target_matrix") or {}).items() if isinstance(r, dict) and r.get("status") in ("LOCKED", "BLOCKED_EXTERNAL"))
    return cleared


def _build_live_unblocks(cfg: dict[str, Any], cleared: set[tuple[str, str]]) -> dict[tuple[str, str], int]:
    rev: dict[tuple[str, str], set[tuple[str, str]]] = {}
    for w in cfg.get("windows") or ():
        wg = [str(g).lower() for g in (w.get("gpus") or ())]
        for t in w.get("targets") or ():
            if not isinstance(t, dict) or not t.get("id") or not (deps := [str(d) for d in (t.get("depends_targets") or ()) if str(d)]):
                continue
            for g in (str(x).lower() for x in (t.get("gpus") or wg)):
                if (str(t["id"]), g) not in cleared:
                    for d in deps:
                        rev.setdefault((d, g), set()).add((str(t["id"]), g))
    counts: dict[tuple[str, str], int] = {}
    for node in rev:
        vis, stack = set(), list(rev[node])
        while stack:
            if (cur := stack.pop()) not in vis:
                vis.add(cur)
                stack.extend(rev.get(cur, ()))
        counts[node] = len(vis)
    return counts


def _resolve_target_phase(rec: dict[str, Any], key_str: str, tcfg_by_tid: dict[str, dict[str, Any]]) -> int:
    tid = str(rec.get("target_id") or key_str.split("::", 1)[0])
    tcfg = tcfg_by_tid.get(tid) or {}
    if tcfg.get("phase") is not None:
        return int(tcfg["phase"])
    if rec.get("phase") is not None:
        return int(rec["phase"])
    low, cat = tid.lower(), str(rec.get("category") or tcfg.get("category") or "single_2d")
    if cat == "comm_3d":
        return 5 if low.startswith(("fuse3d_", "fused3d_")) else 4
    if low.startswith(("fuse2d_", "fused2d_")):
        return 3
    return 2 if (low.startswith("excl_") or str(rec.get("layer") or tcfg.get("layer") or "").lower() == "model_exclusive") else 1


def _promote_eligible_targets(cfg: dict[str, Any], window_tag: str, matrix: dict[str, dict[str, Any]], active_keys: list[str], max_active: int) -> dict[str, list[str]]:
    prio_rank = {"P0": 0, "P1": 1, "P2": 2}
    tcfg = {str(t["id"]): t for t in (get_window(cfg, window_tag).get("targets") or ()) if isinstance(t, dict) and t.get("id")}
    e2e = {tid: float(t.get("e2e_share", 0.1)) for tid, t in tcfg.items()}
    cleared = _collect_cleared_global(cfg, window_tag, matrix)
    unblocks = _build_live_unblocks(cfg, cleared)

    blocked, eligible = {}, []
    for k, r in matrix.items():
        if r["status"] not in ("REOPEN", "QUEUED") or str(r.get("base_class", "")).lower() == "small_ref":
            continue
        tid, g = str(r.get("target_id") or k.split("::", 1)[0]), str(r.get("gpu") or "").lower()
        deps = list((tcfg.get(tid) or {}).get("depends_targets") or r.get("depends_targets") or ())
        if unmet := [d for d in deps if (str(d), g) not in cleared]:
            blocked[k] = unmet
        else:
            eligible.append(k)

    gpu_cnt: dict[str, int] = {}
    for k in active_keys:
        g = str(matrix[k].get("gpu", "")).lower()
        gpu_cnt[g] = gpu_cnt.get(g, 0) + 1

    default_phys = float(_policy_thresholds(cfg).get("physical_sol_practical_pct", 90.0))

    def _headroom_score(k: str) -> float:
        r = matrix[k]
        tid = str(r.get("target_id") or k.split("::", 1)[0])
        sol = float(r.get("best_sol_practical_pct") or 0.0)
        phys = float(tcfg.get(tid, {}).get("physical_sol_practical_pct") or default_phys)
        return e2e.get(tid, 0.1) * max(0.05, 1.0 - min(sol, phys) / phys)

    while eligible and len(active_keys) < max_active:
        eligible.sort(key=lambda k: (
            _resolve_target_phase(matrix[k], k, tcfg),
            0 if matrix[k]["status"] == "REOPEN" else 1,
            -unblocks.get((str(matrix[k].get("target_id") or k.split("::", 1)[0]), str(matrix[k].get("gpu") or "").lower()), 0),
            -_headroom_score(k),
            prio_rank.get(matrix[k]["priority"], 9),
            gpu_cnt.get(str(matrix[k].get("gpu", "")).lower(), 0),
            k,
        ))
        pick = eligible.pop(0)
        matrix[pick]["status"] = "ACTIVE"
        active_keys.append(pick)
        g = str(matrix[pick].get("gpu", "")).lower()
        gpu_cnt[g] = gpu_cnt.get(g, 0) + 1
    return blocked


def _load_prior_lessons(cfg: dict[str, Any], active_keys: list[str], limit: int = 3) -> list[dict[str, Any]]:
    dp = resolve_cfg_path(cfg, str((cfg.get("paths") or {}).get("dead_ends_file") or "./sol_opt_runs/dead_ends.jsonl"))
    if not (dp and dp.is_file()):
        return []
    targets = {k.split("::", 1)[0] for k in active_keys}
    gpus = {k.split("::", 1)[1].lower() for k in active_keys if "::" in k}
    rows: list[dict[str, Any]] = []
    for ln in dp.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not ln.strip():
            continue
        try:
            rec = json.loads(ln)
        except Exception:
            continue
        if isinstance(rec, dict) and (str(rec.get("target_id") or "") in targets or str(rec.get("gpu") or "").lower() in gpus):
            rows.append({"target_id": rec.get("target_id"), "gpu": rec.get("gpu"), "hypothesis_id": rec.get("hypothesis_id"), "stall_tag": rec.get("stall_tag"), "lesson": rec.get("lesson") or rec.get("reason")})
    return rows[-limit:]


def record_dead_end(
    cfg: dict[str, Any], target_id: str, gpu: str, hypothesis_id: str, *,
    round_num: int, floor_revision: int = 1, profiler_tool: str = "ncu", profiler_path: str = "",
    prev_ci_hi: float = 1.0, stall_tag: str = "", lesson: str = "", fused_prototype: bool = False,
) -> dict[str, Any]:
    dp = resolve_cfg_path(cfg, str((cfg.get("paths") or {}).get("dead_ends_file") or "./sol_opt_runs/dead_ends.jsonl"))
    assert dp is not None
    rec: dict[str, Any] = {
        "target_id": target_id, "gpu": gpu.lower(), "floor_revision": int(floor_revision),
        "hypothesis_id": hypothesis_id, "round": int(round_num),
        "vs_prev_ci": {"lo": min(1.0, float(prev_ci_hi)), "hi": float(prev_ci_hi)},
        "profiler_artifact": {"tool": profiler_tool, "path": profiler_path} if profiler_path else None,
        "stall_tag": stall_tag or None, "lesson": lesson or None, "fused_prototype": bool(fused_prototype), "at": _now_iso(),
    }
    with state_lock(dp):
        dp.parent.mkdir(parents=True, exist_ok=True)
        with dp.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return {"dead_ends_file": str(dp), "recorded": rec}


def _load_prior_winning_tactics(cfg: dict[str, Any], wt: Path | None, matrix: dict[str, dict[str, Any]], active_keys: list[str]) -> list[dict[str, Any]]:
    if not (wt and active_keys):
        return []
    lp = wt / DEFAULT_LEDGER_RELPATH
    if not lp.is_file():
        return []
    ledger = load_experience_ledger(lp)
    ov = resolve_cfg_path(cfg, (cfg.get("hardware") or {}).get("specs_overlay"))
    out: list[dict[str, Any]] = []
    for k in active_keys:
        rec = matrix.get(k) or {}
        tid = str(rec.get("target_id") or k.split("::", 1)[0])
        gpu = str(rec.get("gpu") or (k.split("::", 1)[1] if "::" in k else "b200"))
        tactics = lookup_winning_tactics(
            ledger,
            target_id=tid,
            category=str(rec.get("category") or "single_2d"),
            arch_family=resolve_arch_family(gpu, specs_overlay=ov),
            engine=rec.get("bottleneck_engine"),
            files=list(rec.get("depends_files") or ()),
        )
        if tactics:
            out.append({"target": k, "tactics": tactics})
    return out


def select_next(cfg: dict[str, Any], window_tag: str, session_id: str | None = None, max_active: int = 2) -> dict[str, Any]:
    sp = state_path_for_window(cfg, window_tag)
    with state_lock(sp):
        state = load_state(sp)
        warnings = _check_contract_integrity(state, cfg)
        wt = worktree_for_window(cfg, window_tag)
        if session_id:
            _require_lease(state, session_id, auto_renew=True)
        matrix = state["target_matrix"]
        active = [k for k, r in matrix.items() if r["status"] == "ACTIVE" and str(r.get("base_class", "")).lower() != "small_ref"]
        blocked = _promote_eligible_targets(cfg, window_tag, matrix, active, max_active) if session_id else {}
        recompute_summary(state, wt)
        state["updated_at"] = _now_iso()
        if session_id:
            _atomic_write(sp, state)
        r0 = [k for k, r in matrix.items() if r["status"] == "R0_PENDING"]
        if state["allow_gpu_release"]:
            action = "All targets cleared and S3 gates verified; run `python -m tools.kernel_sol_opt verify stop`."
        elif state["summary"]["s2_cleared"]:
            action = f"S2 cleared; run `python -m tools.kernel_sol_opt verify gate --level <L>` for missing S3 gates: {[m['level'] for m in state['summary']['missing_s3_gates']]}"
        elif r0 and not active:
            action = f"Complete R0 correctness bring-up for {r0}, then `python -m tools.kernel_sol_opt override r0-ready`."
        else:
            action = f"Profile & optimize active targets {active}, then run `python -m tools.kernel_sol_opt round`."
        return {
            "window_tag": window_tag, "stage": state["stage"], "campaign_status": state["campaign_status"],
            "allow_gpu_release": state["allow_gpu_release"], "summary": state["summary"], "lease": state.get("lease"),
            "active_targets": active, "blocked_by_dependencies": blocked, "r0_pending": r0,
            "prior_lessons": _load_prior_lessons(cfg, active),
            "prior_winning_tactics": _load_prior_winning_tactics(cfg, wt, matrix, active),
            "next_action": action, "warnings": warnings,
        }


def run_round_locked(cfg: dict[str, Any], window_tag: str, session_id: str, eval_fn: Any) -> tuple[dict[str, Any], dict[str, Any] | None]:
    sp = state_path_for_window(cfg, window_tag)
    with state_lock(sp):
        state = load_state(sp)
        _check_contract_integrity(state, cfg)
        _require_lease(state, session_id, auto_renew=True)
        summary = eval_fn(state)
        if int(summary.get("exit_code", 2)) == 3:
            return summary, None
        return summary, _sync_round_to_state_unlocked(cfg, sp, window_tag, session_id, summary)


def sync_plan_targets(cfg: dict[str, Any], window_tag: str, session_id: str, plan_doc: dict[str, Any], *, reason: str = "plan_sync") -> dict[str, Any]:
    sp, w = state_path_for_window(cfg, window_tag), get_window(cfg, window_tag)
    win_gpus = [str(g).lower() for g in (w.get("gpus") or ())] or sorted({str(g).lower() for t in (w.get("targets") or ()) for g in (t.get("gpus") or ())})
    is_3d = any(str(t.get("category", "")) == "comm_3d" for t in (w.get("targets") or ()))
    cfg_path_str = cfg.get("_config_path")
    if cfg_path_str and Path(cfg_path_str).suffix.lower() != ".json":
        raise KsoStateError(f"sync-plan requires a writable .json config (got {cfg_path_str}).", exit_code=EXIT_CONTRACT_OR_GATE, code="UNSUPPORTED_SYNC_FORMAT")

    with state_lock(sp):
        state = load_state(sp)
        _check_contract_integrity(state, cfg)
        _require_lease(state, session_id, auto_renew=True)
        matrix, cfg_targets = state["target_matrix"], w.setdefault("targets", [])
        cfg_by_id = {str(t["id"]): t for t in cfg_targets}

        pfiles = {str(it["id"]): list(it.get("files") or ()) for sec in ("shared_modules", "model_exclusive", "fusion_candidates") for it in (plan_doc.get(sec) or ()) if isinstance(it, dict) and it.get("id")}
        coupled_3d: dict[str, set[str]] = {}
        for cp in plan_doc.get("couplings_2d_to_3d") or ():
            if cp.get("from_2d") and cp.get("to_3d"):
                coupled_3d.setdefault(str(cp["to_3d"]), set()).update(pfiles.get(str(cp["from_2d"]), ()))

        incoming = [c for c in (plan_doc.get("candidates_ordered") or ()) if isinstance(c, dict) and c.get("id") and is_candidate_emittable(c) and (str(c.get("category", "single_2d")) == "comm_3d") == is_3d]
        known_tids = {str(t["id"]) for wi in (cfg.get("windows") or ()) for t in (wi.get("targets") or ()) if isinstance(t, dict) and t.get("id")} | {str(c["id"]) for c in incoming}

        added, updated, skipped, new_owned = [], [], [], set()
        sync_keys = ("precision", "track", "l2_regime", "small_m_latency", "phase", "depends_targets", "priority", "layer", "base_class") + TARGET_OPTIONAL_KEYS
        mat_keys = {"phase", "depends_targets", "priority", "layer", "base_class", "fusion_state", "trigger_action"}

        for c in incoming:
            cid, own = str(c["id"]), candidate_owned_files(c)
            dep_f = set(own) | (coupled_3d.get(cid, set()) if is_3d else set())
            if is_3d:
                for s in c.get("source_ops") or ():
                    dep_f.update(coupled_3d.get(str(s), set()))
            clean_dt = [str(d) for d in (c.get("depends_targets") or ()) if str(d) in known_tids and str(d) != cid]
            if cid not in cfg_by_id:
                nt = plan_candidate_to_target_cfg(c, depends_files=sorted(dep_f), depends_targets=clean_dt)
                cfg_targets.append(nt)
                cfg_by_id[cid] = nt
                if str(nt.get("trigger_action") or "").lower() != "verify_new_shapes_only":
                    new_owned.update(own)
                for g in win_gpus:
                    matrix[f"{cid}::{g}"] = _init_matrix_entry(nt, g, depends_files=list(nt["depends_files"]), depends_targets=list(nt["depends_targets"]))
                added.append(cid)
            else:
                keys = [f"{cid}::{g}" for g in win_gpus if f"{cid}::{g}" in matrix]
                if keys and all(matrix[k]["status"] in ("QUEUED", "R0_PENDING") for k in keys):
                    tc = cfg_by_id[cid]
                    new_deps = sorted(set(tc.get("depends_files") or ()) | dep_f)
                    changed = new_deps != sorted(set(tc.get("depends_files") or ()))
                    if changed:
                        tc["depends_files"] = new_deps
                        for k in keys:
                            matrix[k]["depends_files"] = list(new_deps)
                    mc = plan_candidate_to_target_cfg(c, depends_files=new_deps, depends_targets=clean_dt)
                    for mk in sync_keys:
                        if mk in mc and mc[mk] is not None and tc.get(mk) != mc[mk]:
                            tc[mk], changed = mc[mk], True
                            if mk in mat_keys:
                                for k in keys:
                                    matrix[k][mk] = mc[mk]
                    if str(tc.get("base_class", "")).lower() == "small_ref":
                        for k in keys:
                            matrix[k]["status"], matrix[k]["judge_status"] = "LOCKED", "DONE_SOL"
                    if changed:
                        if str(tc.get("trigger_action") or "").lower() != "verify_new_shapes_only":
                            new_owned.update(own)
                        updated.append(cid)
                elif keys and (nbc := str(c.get("base_class") or "").lower()) and nbc != "small_ref" and all(matrix[k]["status"] == "LOCKED" and str(matrix[k].get("base_class", "")).lower() == "small_ref" and not (matrix[k].get("trajectory") or ()) for k in keys):
                    cfg_by_id[cid]["base_class"] = nbc
                    for k in keys:
                        matrix[k].update({"base_class": nbc, "status": "QUEUED", "judge_status": None})
                    updated.append(cid)
                else:
                    skipped.append(cid)

        forb = list(w.get("forbidden_files") or ())

        def _merge_owned(peer_wins: list[dict[str, Any]]) -> None:
            if not new_owned:
                return
            peer = [str(f) for pw in peer_wins if str(pw.get("tag")) != window_tag for f in (pw.get("owned_files") or ())]
            cur = set(w.get("owned_files") or ())
            for f in sorted(new_owned):
                if not any(path_matches_rule(f, x) or path_matches_rule(x, f) for x in (*forb, *peer)) and not any(path_matches_rule(f, p) for p in cur):
                    cur.add(f)
            w["owned_files"] = sorted(cur)

        if cfg_path_str and Path(cfg_path_str).suffix.lower() == ".json":
            cp = Path(cfg_path_str)
            with state_lock(cp):
                dcfg = json.loads(cp.read_text(encoding="utf-8")) if cp.is_file() else {}
                dwins = list(dcfg.get("windows") or ())
                _merge_owned(dwins)
                if (idx := next((i for i, dw in enumerate(dwins) if str(dw.get("tag")) == window_tag), None)) is not None:
                    dwins[idx] = w
                else:
                    dwins.append(w)
                dcfg["windows"] = dwins
                validate_kso_config(dcfg)
                _atomic_write(cp, dcfg)
        else:
            _merge_owned(list(cfg.get("windows") or ()))

        state["contract_sha256"] = compute_contract_sha256(cfg, window_tag)
        state.setdefault("audit_log", []).append({"at": _now_iso(), "action": "PLAN_SYNCED", "session": session_id, "reason": reason, "added": added, "updated_queued": updated})
        recompute_summary(state, worktree_for_window(cfg, window_tag))
        state["updated_at"] = _now_iso()
        _atomic_write(sp, state)
        return {"window_tag": window_tag, "added": added, "updated_queued": updated, "skipped_active_or_locked": skipped, "contract_sha256": state["contract_sha256"], "summary": state["summary"]}


def sync_round_to_state(cfg: dict[str, Any], window_tag: str, session_id: str, summary: dict[str, Any]) -> dict[str, Any]:
    sp = state_path_for_window(cfg, window_tag)
    with state_lock(sp):
        return _sync_round_to_state_unlocked(cfg, sp, window_tag, session_id, summary)


def _sync_round_to_state_unlocked(cfg: dict[str, Any], sp: Path, window_tag: str, session_id: str, summary: dict[str, Any]) -> dict[str, Any]:
    state = load_state(sp)
    _check_contract_integrity(state, cfg)
    _require_lease(state, session_id, auto_renew=True)
    wt, gpu_key, round_idx, matrix = worktree_for_window(cfg, window_tag), str(summary["gpu"]).lower(), int(summary["round"]), state["target_matrix"]

    entry = {"gpu": gpu_key, "round": round_idx, "verdict": summary["verdict"], "input_path": summary["input_path"], "summary_path": summary.get("summary_path"), "at": _now_iso()}
    ledger = state.setdefault("round_ledger", [])
    if (idx := next((i for i, o in enumerate(ledger) if o.get("gpu") == gpu_key and int(o.get("round", -1)) == round_idx and o.get("input_path") == entry["input_path"]), None)) is not None:
        ledger[idx] = entry
    else:
        ledger.append(entry)
    state["verification_gates"], state["stage"] = {}, "S2_SEARCH_LOOP"

    for it in summary.get("items", ()):
        if it.get("inherited") or (key := f"{it['id']}::{gpu_key}") not in matrix:
            continue
        rec, jstat = matrix[key], str(it["status"])
        rec["judge_status"], rec["trajectory"] = jstat, it.get("trajectory", rec.get("trajectory", []))
        if not rec.get("started_at_ts") and round_idx > 0:
            rec["started_at_ts"] = _now_ts()
        if (hyp := it.get("hypothesis_id")) and hyp not in rec["hypotheses_tried"]:
            rec["hypotheses_tried"].append(str(hyp))
        if it.get("total_attempts") is not None:
            rec["total_attempts"] = int(it["total_attempts"])
        elif round_idx > 0:
            rec["total_attempts"] = int(rec.get("total_attempts", 0)) + 1
        if it.get("consecutive_failures") is not None:
            rec["consecutive_failures"] = int(it["consecutive_failures"])
        if it.get("route_accepted") and jstat not in ("REGRESSION", "FLOOR_INVALIDATED"):
            rec["budget_used_rounds"] = int(rec.get("budget_used_rounds", 0)) + 1

        sp_val = float(it.get("speedup", 1.0))
        rec.update({"latest_speedup": sp_val, "latest_lat_base_us": it.get("lat_base_us"), "latest_lat_cur_us": it.get("lat_cur_us"), "latest_ai": it.get("ai"), "latest_tf": it.get("tf")})
        for rk, ik in (("latest_sol_practical_pct", "sol_practical_pct"), ("latest_sol_theo_pct", "sol_theo_pct"), ("latest_ratio", "ratio_vs_practical_overlap"), ("unfused_sol_pct", "unfused_sol_pct"), ("fusion_gap_pct", "fusion_gap_pct"), ("bottleneck_engine", "bottleneck_engine"), ("dram_traffic_ratio", "dram_traffic_ratio"), ("fusion_audit_status", "fusion_audit_status")):
            if it.get(ik) is not None:
                rec[rk] = it[ik]
        if it.get("oss_sota") is not None:
            rec["oss_sota"] = it["oss_sota"]
        elif it.get("ratio_vs_oss_sota") is not None:
            rec["oss_sota"] = {"lib": it.get("oss_sota_lib"), "ratio": it.get("ratio_vs_oss_sota"), "lat_us": it.get("oss_sota_us"), "preserves_0ulp": it.get("oss_sota_0ulp")}

        if jstat not in ("REGRESSION", "FLOOR_INVALIDATED") and not it.get("redline_failed"):
            cand = {"round": round_idx, "parent_round_id": it.get("parent_round_id"), "commit_sha": it.get("commit_sha"), "hypothesis_id": it.get("hypothesis_id"), "speedup": sp_val, "sol_practical_pct": it.get("sol_practical_pct"), "lat_cur_us": it.get("lat_cur_us")}
            top = [c for c in (rec.get("top_candidates") or ()) if not (c.get("round") == round_idx and c.get("hypothesis_id") == cand["hypothesis_id"])]
            top.append(cand)
            rec["top_candidates"] = sorted(top, key=lambda c: (-float(c.get("speedup") or 0.0), -int(c.get("round") or 0)))[:3]
            if not it.get("screen") and not it.get("stepping_blocked"):
                ci_b = it.get("vs_base_ci")
                ci_lo = float(ci_b["lo"]) if (isinstance(ci_b, dict) and ci_b.get("lo") is not None) else None
                sd_b = it.get("saved_memory_delta_bytes")
                saved_mb = round(max(0.0, -float(sd_b)) / 1e6, 2) if sd_b is not None else None
                if str(rec.get("category", "")) == "comm_3d":
                    rv = it.get("ratio_vs_practical_overlap")
                    if rv is not None and (rec.get("best_ratio") is None or float(rv) <= float(rec["best_ratio"])):
                        rec["best_ratio"] = float(rv)
                        rec["best_speedup"] = max(sp_val, float(rec.get("best_speedup", 1.0)))
                        if ci_lo is not None:
                            rec["best_vs_base_ci_lo"] = ci_lo
                        if saved_mb is not None:
                            rec["best_saved_memory_saved_mb"] = saved_mb
                        if it.get("hypothesis_id"):
                            rec["best_hypothesis_id"] = str(it["hypothesis_id"])
                        if it.get("commit_sha"):
                            rec["best_commit_sha"] = str(it["commit_sha"])
                elif sp_val >= float(rec.get("best_speedup", 1.0)):
                    rec["best_speedup"] = sp_val
                    if ci_lo is not None:
                        rec["best_vs_base_ci_lo"] = ci_lo
                    if saved_mb is not None:
                        rec["best_saved_memory_saved_mb"] = saved_mb
                    if it.get("hypothesis_id"):
                        rec["best_hypothesis_id"] = str(it["hypothesis_id"])
                    if it.get("commit_sha"):
                        rec["best_commit_sha"] = str(it["commit_sha"])
                    for rk, ik in (("best_sol_practical_pct", "sol_practical_pct"), ("best_sol_theo_pct", "sol_theo_pct")):
                        if it.get(ik) is not None:
                            rec[rk] = it[ik]

        if str(rec.get("base_class", "")).lower() == "small_ref":
            rec["status"] = "LOCKED"
        elif jstat == "FLOOR_INVALIDATED":
            rec["archived_hypotheses"].append({"floor_revision": rec["floor_revision"], "hypotheses": list(rec["hypotheses_tried"])})
            rec.update({"hypotheses_tried": [], "floor_revision": int(rec.get("floor_revision", 1)) + 1, "status": "ACTIVE", "best_speedup": 1.0, "best_sol_practical_pct": None, "best_sol_theo_pct": None, "best_ratio": None, "best_vs_base_ci_lo": None, "best_saved_memory_saved_mb": None, "best_hypothesis_id": None})
        elif jstat == "TIMEOUT_STOP":
            rec["status"] = "TIMEOUT_STOP"
        elif jstat == "DONE_WALL":
            rec["status"] = "ACTIVE" if (len(it.get("distinct_hypotheses") or ()) < 2 or (it.get("fusion_audit_required") and not it.get("fusion_audit_verified"))) else "LOCKED"
        elif jstat in ("DONE_SOL", "DONE_LATENCY_FLOOR", "DONE_BUDGET", "DONE_HEADROOM"):
            rec["status"] = "LOCKED"
            rec.pop("reopen_mode", None)
        elif jstat == "BLOCKED_EXTERNAL":
            rec["status"], rec["blocker_evidence"] = "BLOCKED_EXTERNAL", it.get("blocker_evidence")
        elif (
            rec.get("reopen_mode") == "stale_verify"
            and rec.get("prior_judge_status")
            and jstat == "OPEN"
            and not it.get("screen")
            and not it.get("stepping_blocked")
            and bool(it.get("oss_sota_ok", True))
            and not it.get("hygiene_blockers")
            and it.get("benchmark_receipt_status", "verified") == "verified"
            and "MISSING_RAW_ACCOUNTING" not in str(it.get("reason") or "")
            and "provenance" not in str(it.get("reason") or "")
            and (
                (it.get("ratio_vs_practical_overlap") is not None and rec.get("prior_best_ratio") is not None and float(it["ratio_vs_practical_overlap"]) <= 1.01 * float(rec["prior_best_ratio"]))
                if str(rec.get("category", "")) == "comm_3d"
                else (sp_val >= 0.99 * float(rec.get("prior_best_speedup", 1.0)))
            )
        ):
            rec["status"] = "LOCKED"
            rec["judge_status"] = str(rec.pop("prior_judge_status"))
            rec.pop("reopen_mode", None)
        else:
            rec["status"] = "ACTIVE"

    state.setdefault("audit_log", []).append({"at": _now_iso(), "event": "round_sync", "gpu": gpu_key, "round": round_idx, "verdict": summary["verdict"]})
    recompute_summary(state, wt)
    state["updated_at"] = _now_iso()
    _atomic_write(sp, state)
    return state


def record_gate_result(cfg: dict[str, Any], window_tag: str, session_id: str, level: str, passed: bool, exit_code: int, cmd: str, manifest_sha: str | None = None) -> dict[str, Any]:
    sp = state_path_for_window(cfg, window_tag)
    with state_lock(sp):
        state = load_state(sp)
        _check_contract_integrity(state, cfg)
        _require_lease(state, session_id, auto_renew=True)
        wt = worktree_for_window(cfg, window_tag)
        snap = git_snapshot(wt, ignore_paths=_kso_ignore_paths(state))
        state.setdefault("verification_gates", {})[level] = {"status": "passed" if passed else "failed", "exit_code": int(exit_code), "cmd": cmd, "git_head": snap["head"], "dirty": snap["dirty"], "manifest_sha256": manifest_sha, "at": _now_iso()}
        state.setdefault("audit_log", []).append({"at": _now_iso(), "event": "gate", "level": level, "passed": passed, "head": snap["head"][:8]})
        recompute_summary(state, wt)
        state["updated_at"] = _now_iso()
        _atomic_write(sp, state)
        return state


def _reopen_matrix_entry(rec: dict[str, Any], reason: str, *, invalidated_by: str | None = None, allow_stale_verify: bool = False) -> None:
    was_locked = rec.get("status") == "LOCKED" and rec.get("judge_status") in ("DONE_SOL", "DONE_WALL", "DONE_LATENCY_FLOOR", "DONE_BUDGET", "DONE_HEADROOM")
    if allow_stale_verify and was_locked:
        rec["prior_best_speedup"] = float(rec.get("best_speedup") or 1.0)
        if rec.get("best_ratio") is not None:
            rec["prior_best_ratio"] = float(rec["best_ratio"])
        rec["prior_judge_status"] = str(rec["judge_status"])
        rec["reopen_mode"] = "stale_verify"
    else:
        for pk in ("reopen_mode", "prior_best_speedup", "prior_best_ratio", "prior_judge_status"):
            rec.pop(pk, None)
    rec.update({"status": "REOPEN", "judge_status": "REOPENED", "floor_revision": int(rec.get("floor_revision", 1)) + 1, "reopen_reason": reason, "best_speedup": 1.0, "best_sol_practical_pct": None, "best_sol_theo_pct": None, "best_ratio": None, "best_vs_base_ci_lo": None, "best_saved_memory_saved_mb": None, "best_hypothesis_id": None, "total_attempts": 0, "consecutive_failures": 0, "started_at_ts": None})
    rec.pop("judge_signoff_path", None)
    if rec.get("hypotheses_tried"):
        rec.setdefault("archived_hypotheses", []).append({"floor_revision": int(rec["floor_revision"]) - 1, "hypotheses": rec["hypotheses_tried"]})
        rec["hypotheses_tried"] = []
    if invalidated_by:
        rec["cross_window_invalidated_by"] = invalidated_by


def _load_explicit_hubs(cfg: dict[str, Any]) -> list[str]:
    pp = resolve_cfg_path(cfg, str((cfg.get("paths") or {}).get("plan_path") or ""))
    if not (pp and pp.is_file()):
        return []
    try:
        return list(json.loads(pp.read_text(encoding="utf-8")).get("explicit_hubs") or ())
    except Exception:
        return []


def _bfs_reopen_nodes(
    windows_matrices: list[tuple[str, dict[str, dict[str, Any]], list[str]]],
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Unified full-graph (tid, gpu) BFS across 1 or N windows; traverses all statuses, reopens LOCKED non-small_ref."""
    rev_deps: dict[tuple[str, str], list[tuple[str, str]]] = {}
    locked_owner: dict[tuple[str, str], tuple[str, str]] = {}
    small_refs: dict[str, set[str]] = {}
    seeds: set[tuple[str, str]] = set()
    affected: dict[str, set[str]] = {}

    for wtag, matrix, eff_files in windows_matrices:
        for k, r in matrix.items():
            tid = str(r.get("target_id") or k.split("::", 1)[0])
            g = str(r.get("gpu") or (k.split("::", 1)[1] if "::" in k else "")).lower()
            node = (tid, g)
            for d in r.get("depends_targets") or ():
                rev_deps.setdefault((str(d), g), []).append(node)
            is_sr = str(r.get("base_class", "")).lower() == "small_ref"
            if r.get("status") == "LOCKED" and not is_sr:
                locked_owner[node] = (wtag, k)
            if any(path_matches_rule(cf, df) for cf in eff_files for df in (r.get("depends_files") or ())):
                seeds.add(node)
                if r.get("status") == "LOCKED":
                    (small_refs.setdefault(wtag, set()).add(tid) if is_sr else affected.setdefault(wtag, set()).add(k))

    visited, q = set(seeds), list(seeds)
    while q:
        for nxt in rev_deps.get(q.pop(0), ()):
            if nxt not in visited:
                visited.add(nxt)
                q.append(nxt)
                if nxt in locked_owner:
                    ow, ok = locked_owner[nxt]
                    affected.setdefault(ow, set()).add(ok)
    return {w: sorted(ks) for w, ks in affected.items()}, {w: sorted(s) for w, s in small_refs.items()}


def override_action(
    cfg: dict[str, Any], window_tag: str, action: str, session_id: str,
    target_id: str | None = None, gpu: str | None = None, reason: str = "",
    confirm_file: str | None = None, changed_files: list[str] | None = None, apply: bool = False, extend_budget: int = 0,
) -> dict[str, Any]:
    sp = state_path_for_window(cfg, window_tag)
    with state_lock(sp):
        state = load_state(sp)
        _check_contract_integrity(state, cfg)
        _require_lease(state, session_id, auto_renew=True)
        wt, matrix = worktree_for_window(cfg, window_tag), state["target_matrix"]
        keys = [k for k, r in matrix.items() if (not target_id or r["target_id"] == target_id) and (not gpu or r["gpu"] == gpu.lower())]

        def _confirm_sha() -> str:
            if not confirm_file or not (cp := Path(confirm_file).resolve()).is_file():
                raise KsoStateError(f"override {action} requires existing --confirm-file")
            return sha256_file(cp)

        if action == "r0-ready":
            rk = [k for k in keys if matrix[k]["status"] == "R0_PENDING"]
            if not rk:
                raise KsoStateError("No matching R0_PENDING target found")
            for k in rk:
                matrix[k]["status"] = "ACTIVE"
            state["verification_gates"] = {}
            detail: dict[str, Any] = {"promoted_from_r0": rk}
        elif action == "reopen":
            if not target_id or not reason.strip() or not keys:
                raise KsoStateError("override reopen requires existing --target and --reason")
            for k in keys:
                _reopen_matrix_entry(matrix[k], reason.strip())
            state["verification_gates"] = {}
            detail = {"reopened": keys}
        elif action == "reopen-affected":
            if not changed_files:
                raise KsoStateError("override reopen-affected requires --changed-files")
            from tools.kernel_sol_opt.step1_topology import compute_live_impact_files
            live = compute_live_impact_files(wt, changed_files, package=str((cfg.get("project") or {}).get("name") or "") or None, explicit_hubs_raw=_load_explicit_hubs(cfg)) if (wt and wt.is_dir()) else list(changed_files)
            aff_map, sr_map = _bfs_reopen_nodes([(window_tag, matrix, sorted(set(changed_files) | set(live)))])
            aff = aff_map.get(window_tag, [])
            if apply and aff:
                for k in aff:
                    _reopen_matrix_entry(matrix[k], f"depends_files/live-AST touched: {changed_files}", allow_stale_verify=True)
                state["verification_gates"] = {}
            detail = {"affected": aff, "touched_small_refs": sr_map.get(window_tag, []), "applied": bool(apply and aff), "live_impacted_files": live}
        elif action == "block":
            if not target_id or not reason.strip() or not keys:
                raise KsoStateError("override block requires --target and --reason")
            csha = _confirm_sha()
            for k in keys:
                matrix[k].update({"status": "BLOCKED_EXTERNAL", "blocker_evidence": reason.strip(), "blocker_confirm_sha256": csha})
            detail = {"blocked": keys, "confirm_sha256": csha}
        elif action == "escalate":
            if not target_id or not keys:
                raise KsoStateError("override escalate requires --target")
            csha = _confirm_sha()
            for k in keys:
                if matrix[k].get("judge_status") != "BUDGET_ESCALATE":
                    raise KsoStateError(f"Target '{k}' is not in BUDGET_ESCALATE")
                if extend_budget > 0:
                    wcfg_t = next((t for t in (get_window(cfg, window_tag).get("targets") or ()) if isinstance(t, dict) and str(t.get("id")) == matrix[k]["target_id"]), {})
                    default_max_att = int(_policy_thresholds(cfg).get("max_total_attempts", 12))
                    cur_max_att = int(matrix[k].get("max_total_attempts") or wcfg_t.get("max_total_attempts") or default_max_att)
                    matrix[k]["budget_accept_rounds"] = int(matrix[k]["budget_accept_rounds"]) + int(extend_budget)
                    matrix[k]["max_total_attempts"] = max(cur_max_att, int(matrix[k].get("total_attempts") or 0) + 2 * int(extend_budget))
                    matrix[k]["consecutive_failures"] = 0
                    matrix[k]["started_at_ts"] = None
                    matrix[k]["status"] = "ACTIVE"
                else:
                    matrix[k]["status"], matrix[k]["judge_status"] = "LOCKED", "DONE_BUDGET"
                matrix[k]["escalation_confirm_sha256"] = csha
            detail = {"escalated": keys, "confirm_sha256": csha, "extend_budget": extend_budget}
        elif action == "abort":
            csha = _confirm_sha()
            state["aborted_by_human"], state["abort_confirm_sha256"] = True, csha
            detail = {"aborted": True, "confirm_sha256": csha}
        else:
            raise KsoStateError(f"Unknown override action: {action}")

        state.setdefault("audit_log", []).append({"at": _now_iso(), "event": f"override_{action}", "detail": detail})
        recompute_summary(state, wt)
        state["updated_at"] = _now_iso()
        _atomic_write(sp, state)
        return {"window_tag": window_tag, "action": action, "detail": detail, "summary": state["summary"], "allow_gpu_release": state["allow_gpu_release"]}


def reopen_affected_all_windows(cfg: dict[str, Any], session_id: str, changed_files: list[str], apply: bool = False) -> dict[str, Any]:
    if not changed_files:
        raise KsoStateError("reopen-affected requires non-empty --changed-files")
    if apply and not str(session_id or "").strip():
        raise KsoStateError("SESSION_REQUIRED: reopen-affected --apply requires non-empty --session", exit_code=EXIT_LEASE_CONFLICT, code="SESSION_REQUIRED")
    from tools.kernel_sol_opt.step1_topology import compute_live_impact_files

    pkg, hubs = str((cfg.get("project") or {}).get("name") or "") or None, _load_explicit_hubs(cfg)
    live_cache: dict[str, list[str]] = {}
    snaps, bfs_in = [], []

    for w in sorted(cfg.get("windows") or (), key=lambda x: str(x["tag"])):
        wtag = str(w["tag"])
        sp = state_path_for_window(cfg, wtag)
        if not sp.is_file():
            continue
        with state_lock(sp):
            state = load_state(sp)
            _check_contract_integrity(state, cfg)
            if apply and bool(normalize_lease(state.get("lease")).get("fenced", False)):
                raise KsoStateError(f"SIBLING_WINDOW_FENCED: window '{wtag}' is fenced; retry after claim.", exit_code=EXIT_LEASE_CONFLICT, code="SIBLING_WINDOW_FENCED")
            wt = worktree_for_window(cfg, wtag)
            wkey = str(wt.resolve()) if (wt and wt.is_dir()) else ""
            if wkey:
                live = live_cache.setdefault(wkey, compute_live_impact_files(wt, changed_files, package=pkg, explicit_hubs_raw=hubs))
            else:
                live = list(changed_files)
            bfs_in.append((wtag, state["target_matrix"], sorted(set(changed_files) | set(live))))
            snaps.append((wtag, sp, wt, live))

    aff_map, sr_map = _bfs_reopen_nodes(bfs_in)
    results, total = [], 0
    for wtag, sp, wt, live in snaps:
        aff = aff_map.get(wtag, [])
        if apply and aff:
            with state_lock(sp):
                state = load_state(sp)
                _check_contract_integrity(state, cfg)
                if bool(normalize_lease(state.get("lease")).get("fenced", False)):
                    raise KsoStateError(f"SIBLING_WINDOW_FENCED: window '{wtag}' is fenced; retry after claim.", exit_code=EXIT_LEASE_CONFLICT, code="SIBLING_WINDOW_FENCED")
                matrix = state["target_matrix"]
                aff = [k for k in aff if k in matrix and matrix[k].get("status") == "LOCKED"]
                for k in aff:
                    _reopen_matrix_entry(matrix[k], f"cross-window depends_files/depends_targets/live-AST touched: {changed_files}", invalidated_by=session_id, allow_stale_verify=True)
                if aff:
                    state["verification_gates"] = {}
                    state.setdefault("audit_log", []).append({"at": _now_iso(), "event": "override_reopen_affected_cross_window", "session_id": session_id, "affected": aff, "changed_files": changed_files, "live_impacted_files": live})
                    recompute_summary(state, wt)
                    state["updated_at"] = _now_iso()
                    _atomic_write(sp, state)
        total += len(aff)
        results.append({"window": wtag, "affected": aff, "touched_small_refs": sr_map.get(wtag, []), "applied": bool(apply and aff), "live_impacted_files": live})
    return {"changed_files": changed_files, "apply": bool(apply), "total_affected": total, "windows": results}


def check_stop(cfg: dict[str, Any], window_tag: str, *, allow_timeout: bool = False) -> dict[str, Any]:
    sp, wcfg = state_path_for_window(cfg, window_tag), get_window(cfg, window_tag)
    active_slots = list_slots(cfg, window_tag).get("active_slots") or {}
    blocking: list[dict[str, str]] = []
    if active_slots:
        blocking.append({"window": window_tag, "reason": f"active GPU slot locks remain: {sorted(active_slots.keys())}"})
    for dw in sorted(str(x) for x in (wcfg.get("depends_windows") or ()) if str(x) != window_tag):
        try:
            dsp = state_path_for_window(cfg, dw)
            if not dsp.is_file():
                blocking.append({"window": dw, "reason": "dependency state file not initialized"})
                continue
            with state_lock(dsp):
                dst = load_state(dsp)
                _check_contract_integrity(dst, cfg)
                recompute_summary(dst, worktree_for_window(cfg, dw))
                dsum = dst.get("summary") or {}
            if not dsum.get("s2_cleared"):
                blocking.append({"window": dw, "reason": f"dependency window '{dw}' s2_cleared is false"})
            elif not dsum.get("s3_passed"):
                blocking.append({"window": dw, "reason": f"dependency window '{dw}' s3_passed is false ({dsum.get('missing_s3_gates')})"})
        except (KsoStateError, KeyError, OSError, json.JSONDecodeError, ValueError) as exc:
            blocking.append({"window": dw, "reason": f"dependency check failed: {exc}"})

    with state_lock(sp):
        state = load_state(sp)
        _check_contract_integrity(state, cfg)
        recompute_summary(state, worktree_for_window(cfg, window_tag))
        eff_block = ([{"window": window_tag, "reason": f"active GPU slot locks remain: {sorted(active_slots.keys())}"}] if active_slots else []) if state.get("aborted_by_human") else blocking
        matrix = state.get("target_matrix") or {}
        timed_out = [k for k, r in matrix.items() if r.get("status") == "TIMEOUT_STOP"]
        # Downstream QUEUED/REOPEN targets transitively blocked by a TIMEOUT_STOP upstream cannot run and should not deadlock overnight GPU release
        to_nodes = {(str(r.get("target_id") or k.split("::", 1)[0]), str(r.get("gpu") or "").lower()) for k, r in matrix.items() if r.get("status") == "TIMEOUT_STOP"}
        blocked_by_to: set[str] = set()
        changed_bt = True
        while changed_bt and to_nodes:
            changed_bt = False
            for k, r in matrix.items():
                if k in blocked_by_to or r.get("status") not in ("QUEUED", "REOPEN", "R0_PENDING"):
                    continue
                g = str(r.get("gpu") or "").lower()
                if any((str(d), g) in to_nodes for d in (r.get("depends_targets") or ())):
                    blocked_by_to.add(k)
                    to_nodes.add((str(r.get("target_id") or k.split("::", 1)[0]), g))
                    changed_bt = True
        all_settled_or_timeout = bool(matrix) and all(r.get("status") in ("LOCKED", "BLOCKED_EXTERNAL", "TIMEOUT_STOP") or k in blocked_by_to for k, r in matrix.items())
        if eff_block:
            state["allow_gpu_release"] = False
            if state.get("campaign_status") == "COMPLETED":
                state["campaign_status"] = "ACTIVE"
        _atomic_write(sp, state)
        allowed = bool(state["allow_gpu_release"])
        if state.get("aborted_by_human"):
            s3_merge_allowed, release_reason = False, ("ABORTED_BY_HUMAN" if allowed else None)
        else:
            s3_merge_allowed, release_reason = allowed, ("COMPLETED" if allowed else None)
        if not allowed and allow_timeout and all_settled_or_timeout and timed_out and not active_slots:
            allowed, s3_merge_allowed, release_reason = True, False, "TIMEOUT_STOP"
        return {
            "exit_code": EXIT_OK if allowed else EXIT_CONTRACT_OR_GATE,
            "allow_gpu_release": allowed,
            "s3_merge_allowed": s3_merge_allowed,
            "release_reason": release_reason,
            "timed_out_targets": timed_out,
            "blocked_by_timeout_targets": sorted(blocked_by_to),
            "active_slots": sorted(active_slots.keys()),
            "blocking_windows": eff_block,
            "stage": state["stage"],
            "campaign_status": state["campaign_status"],
            "summary": state["summary"],
        }
