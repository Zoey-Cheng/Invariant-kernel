# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Step 4 merge closure: Accept/Hold verdict, placement check, and topology index sync."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tools.kernel_sol_opt.config import get_window, resolve_cfg_path
from tools.kernel_sol_opt.sol import load_gpu_specs
from tools.kernel_sol_opt.step1_topology.index import (
    DEFAULT_INDEX_RELPATH,
    diff_dependency_index,
    extract_dependency_index,
    write_dependency_index,
)
from tools.kernel_sol_opt.step2_fusion_plan.builder import build_dependency_plan
from tools.kernel_sol_opt.step3_auto_opt.locks import load_state, state_path_for_window, worktree_for_window
from tools.kernel_sol_opt.step3_auto_opt.state import check_stop
from tools.kernel_sol_opt.step4_merge.experience import (
    DEFAULT_LEDGER_RELPATH,
    load_experience_ledger,
    update_experience_ledger,
    write_experience_ledger,
)
from tools.kernel_sol_opt.step4_merge.gate import audit_window


def evaluate_merge(
    cfg: dict[str, Any],
    window_tag: str,
    *,
    worktree_override: Path | str | None = None,
    update_index: bool = False,
    check_topology: bool = True,
) -> dict[str, Any]:
    """Verify Step 4 landing readiness: accept/drop/hold per target, placement, retirement advisory, and topology sync."""
    w = get_window(cfg, window_tag)
    wt = Path(worktree_override).resolve() if worktree_override else worktree_for_window(cfg, window_tag)
    ov = resolve_cfg_path(cfg, (cfg.get("hardware") or {}).get("specs_overlay"))
    thresholds = dict(load_gpu_specs(overlay_path=ov).get("stopping_thresholds") or {})
    e2e_floor = float(w["e2e_gain_floor_pct"] if w.get("e2e_gain_floor_pct") is not None else thresholds.get("e2e_gain_floor_pct", 0.3))
    mem_screen_mb = float(thresholds.get("memory_screen_min_mb", 64.0))
    sota_max_fwd = float(thresholds.get("sota_max_ratio_fwd", 1.05))
    sota_max_bwd = float(thresholds.get("sota_max_ratio_bwd", 1.00))

    stop_res = check_stop(cfg, window_tag, allow_timeout=False)
    audit_res = audit_window(cfg, window_tag=window_tag, worktree_override=wt)
    sp = state_path_for_window(cfg, window_tag)
    state = load_state(sp) if sp.is_file() else {}
    matrix = state.get("target_matrix") or {}

    decisions: list[dict[str, Any]] = []
    placement_issues: list[dict[str, str]] = []
    retire_candidates: list[dict[str, Any]] = []
    tcfg_by_id = {str(t["id"]): t for t in (w.get("targets") or ()) if isinstance(t, dict) and t.get("id")}
    for key, rec in sorted(matrix.items()):
        tid = str(rec.get("target_id") or key.split("::", 1)[0])
        st = str(rec.get("status") or "ACTIVE")
        tcfg = tcfg_by_id.get(tid, {})
        rec_file = str(tcfg.get("recommended_file") or "").strip()
        fusion_state = str(rec.get("fusion_state") or tcfg.get("fusion_state") or "").strip().lower()
        saved_mb = float(rec.get("best_saved_memory_saved_mb") or 0.0)
        mem_win = saved_mb >= mem_screen_mb

        drop_reason: str | None = None
        if st == "LOCKED" and fusion_state == "unfused" and not mem_win:
            ci_lo = rec.get("best_vs_base_ci_lo")
            best_sp = float(rec.get("best_speedup") or 1.0)
            e2e_src = str(tcfg.get("e2e_share_source") or "").strip().lower()
            e2e_share = float(tcfg.get("e2e_share") or 0.0)
            if ci_lo is not None and float(ci_lo) <= 1.0:
                drop_reason = f"New fusion vs_base CI lower bound {float(ci_lo):.3f}x <= 1.0x with no memory win ({saved_mb:.1f} MB < {mem_screen_mb:.0f} MB)"
            elif e2e_src == "trace" and best_sp > 0.0 and (est_gain := e2e_share * (1.0 - 1.0 / best_sp) * 100.0) < e2e_floor:
                drop_reason = f"Trace-grounded E2E gain {est_gain:.3f}% < {e2e_floor:.2f}% floor with no memory win"

        if st == "LOCKED" and drop_reason:
            decision = "DROP_LOW_ROI"
        elif st == "LOCKED":
            decision = "ACCEPT"
        elif st == "BLOCKED_EXTERNAL":
            decision = "SKIP"
        else:
            decision = "HOLD_OR_DROP"

        drec: dict[str, Any] = {
            "key": key, "target_id": tid, "status": st, "decision": decision,
            "recommended_file": rec_file or None,
        }
        if drop_reason:
            drec["drop_reason"] = drop_reason
        decisions.append(drec)

        if decision == "ACCEPT" and rec_file and not (wt / rec_file).is_file():
            placement_issues.append({
                "target_id": tid, "expected_file": rec_file,
                "detail": "Accepted new/fused kernel missing at recommended placement path",
            })

        if st == "LOCKED" and fusion_state == "already_fused" and not mem_win:
            sota = rec.get("oss_sota") if isinstance(rec.get("oss_sota"), dict) else None
            track = str(tcfg.get("track") or "forward_0ulp").lower()
            substitutable = bool(sota and (track != "forward_0ulp" or sota.get("preserves_0ulp") is True))
            sota_ratio = float(sota["ratio"]) if (sota and sota.get("ratio") is not None) else None
            max_tax = sota_max_fwd if track == "forward_0ulp" else sota_max_bwd
            if substitutable and sota_ratio is not None and sota_ratio > max_tax:
                retire_candidates.append({
                    "key": key, "target_id": tid, "gpu": rec.get("gpu"),
                    "oss_sota_lib": sota.get("lib"), "ratio_vs_oss_sota": round(sota_ratio, 4), "max_ratio": max_tax,
                    "reason": f"Existing fused kernel slower than substitutable OSS SOTA ({sota.get('lib')}, {sota_ratio:.3f}x > {max_tax:.2f}x) with no memory win; consider retiring.",
                })

    topo_status: dict[str, Any] = {"checked": False, "in_sync": True, "updated": False}
    idx_path = wt / DEFAULT_INDEX_RELPATH
    live_plan: dict[str, Any] | None = None
    if check_topology and idx_path.is_file():
        gpu = str((w.get("gpus") or ["b200"])[0])
        live_plan = build_dependency_plan(repo_root=wt, package=(cfg.get("project") or {}).get("name"), gpu=gpu)
        if update_index:
            write_dependency_index(live_plan, idx_path)
            topo_status = {"checked": True, "in_sync": True, "updated": True, "index_path": str(idx_path)}
        else:
            diff = diff_dependency_index(extract_dependency_index(live_plan), json.loads(idx_path.read_text(encoding="utf-8")))
            topo_status = {"checked": True, "in_sync": bool(diff["in_sync"]), "updated": False, "index_path": str(idx_path), "diff": diff}

    ledger_path = wt / DEFAULT_LEDGER_RELPATH
    exp_status: dict[str, Any] = {"updated": False, "ledger_path": str(ledger_path)}
    if update_index:
        active_tids = {str(c["id"]) for c in (live_plan.get("candidates_ordered") or ()) if isinstance(c, dict) and c.get("id")} if live_plan else None
        cur_ledger = load_experience_ledger(ledger_path)
        new_ledger, lstats = update_experience_ledger(
            cur_ledger,
            decisions=decisions,
            retire_candidates=retire_candidates,
            matrix=matrix,
            tcfg_by_id=tcfg_by_id,
            repo_root=wt,
            active_target_ids=active_tids,
            specs_overlay=ov,
        )
        write_experience_ledger(new_ledger, ledger_path)
        exp_status = {"updated": True, "ledger_path": str(ledger_path), "stats": lstats}

    blockers: list[str] = []
    if not stop_res.get("s3_merge_allowed"):
        blockers.extend(str(b) for b in (stop_res.get("blockers") or ["verify stop failed"]))
    if not audit_res.get("passed"):
        blockers.append(f"audit_window failed ({audit_res.get('violation_count')} violations)")
    if placement_issues:
        blockers.append(f"placement_mismatch ({len(placement_issues)} target(s))")
    if topo_status["checked"] and not topo_status["in_sync"]:
        blockers.append("dependency_index_out_of_sync (re-run with --update-index)")

    ready = not blockers
    return {
        "window_tag": window_tag,
        "merge_ready": ready,
        "exit_code": 0 if ready else 2,
        "decisions": decisions,
        "placement_issues": placement_issues,
        "retire_candidates": retire_candidates,
        "topology_index": topo_status,
        "experience_ledger": exp_status,
        "audit_passed": bool(audit_res.get("passed")),
        "stop_summary": stop_res.get("summary"),
        "blockers": blockers,
    }
