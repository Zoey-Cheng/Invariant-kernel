# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Step 4 merge closure: Accept/Hold verdict, placement check, and topology index sync."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tools.kernel_sol_opt.config import get_window, resolve_cfg_path
from tools.kernel_sol_opt.step1_topology.index import (
    DEFAULT_INDEX_RELPATH,
    diff_dependency_index,
    extract_dependency_index,
    write_dependency_index,
)
from tools.kernel_sol_opt.step2_fusion_plan.builder import build_dependency_plan
from tools.kernel_sol_opt.step3_auto_opt.locks import load_state, state_path_for_window, worktree_for_window
from tools.kernel_sol_opt.step3_auto_opt.state import check_stop
from tools.kernel_sol_opt.step4_merge.gate import audit_window


def evaluate_merge(
    cfg: dict[str, Any],
    window_tag: str,
    *,
    worktree_override: Path | str | None = None,
    update_index: bool = False,
    check_topology: bool = True,
) -> dict[str, Any]:
    """Verify Step 4 landing readiness: accept/hold per target, folder placement, and topology sync."""
    w = get_window(cfg, window_tag)
    wt = Path(worktree_override).resolve() if worktree_override else worktree_for_window(cfg, window_tag)
    stop_res = check_stop(cfg, window_tag, allow_timeout=False)
    audit_res = audit_window(cfg, window_tag=window_tag, worktree_override=wt)
    sp = state_path_for_window(cfg, window_tag)
    state = load_state(sp) if sp.is_file() else {}
    matrix = state.get("target_matrix") or {}

    decisions: list[dict[str, Any]] = []
    placement_issues: list[dict[str, str]] = []
    tcfg_by_id = {str(t["id"]): t for t in (w.get("targets") or ()) if isinstance(t, dict) and t.get("id")}
    for key, rec in sorted(matrix.items()):
        tid = str(rec.get("target_id") or key.split("::", 1)[0])
        st = str(rec.get("status") or "ACTIVE")
        tcfg = tcfg_by_id.get(tid, {})
        rec_file = str(tcfg.get("recommended_file") or "").strip()
        accept = st == "LOCKED"
        decisions.append({
            "key": key, "target_id": tid, "status": st,
            "decision": "ACCEPT" if accept else ("SKIP" if st == "BLOCKED_EXTERNAL" else "HOLD_OR_DROP"),
            "recommended_file": rec_file or None,
        })
        if accept and rec_file and not (wt / rec_file).is_file():
            placement_issues.append({
                "target_id": tid, "expected_file": rec_file,
                "detail": "Accepted new/fused kernel missing at recommended placement path",
            })

    topo_status: dict[str, Any] = {"checked": False, "in_sync": True, "updated": False}
    idx_path = wt / DEFAULT_INDEX_RELPATH
    if check_topology and idx_path.is_file():
        gpu = str((w.get("gpus") or ["b200"])[0])
        plan = build_dependency_plan(repo_root=wt, package=(cfg.get("project") or {}).get("name"), gpu=gpu)
        if update_index:
            write_dependency_index(plan, idx_path)
            topo_status = {"checked": True, "in_sync": True, "updated": True, "index_path": str(idx_path)}
        else:
            diff = diff_dependency_index(extract_dependency_index(plan), json.loads(idx_path.read_text(encoding="utf-8")))
            topo_status = {"checked": True, "in_sync": bool(diff["in_sync"]), "updated": False, "index_path": str(idx_path), "diff": diff}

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
        "topology_index": topo_status,
        "audit_passed": bool(audit_res.get("passed")),
        "stop_summary": stop_res.get("summary"),
        "blockers": blockers,
    }
