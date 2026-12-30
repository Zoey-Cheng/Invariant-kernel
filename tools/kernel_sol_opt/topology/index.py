# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Deterministic static dependency index (lockfile) + drift check for AST-derived plans."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

DEFAULT_INDEX_RELPATH = Path("tools/kernel_sol_opt/topology/dependency_index.json")


def _norm_rel_list(items: Any) -> list[str]:
    out = []
    for x in items or []:
        s = str(x).replace("\\", "/").lstrip("./")
        if s:
            out.append(s)
    return sorted(set(out))


def extract_dependency_index(plan: dict[str, Any]) -> dict[str, Any]:
    """Extract a machine-independent, Git-diffable static index snapshot from a live plan."""
    cands = list(plan.get("candidates_ordered") or [])
    by_stage = Counter(str(c.get("layer_stage") or "base_2d") for c in cands)
    stats = dict(plan.get("stats") or {})
    cov = dict(plan.get("coverage_audit") or {})
    pspecs = dict(plan.get("parallel_specs") or {})

    models_out: list[dict[str, Any]] = []
    for m in sorted(plan.get("models") or [], key=lambda x: str(x.get("id") or "")):
        mid = str(m.get("id") or "")
        act = dict((pspecs.get(mid) or {}).get("active_axes") or {})
        active_nonzero = {k: int(v) for k, v in sorted(act.items()) if int(v or 1) > 1}
        models_out.append(
            {
                "id": mid,
                "name": str(m.get("name") or mid),
                "kernel_dir": str(m.get("kernel_dir") or mid),
                "active_axes": active_nonzero,
            }
        )

    targets_out: list[dict[str, Any]] = []
    for c in sorted(cands, key=lambda x: str(x.get("id") or "")):
        rec: dict[str, Any] = {
            "id": str(c["id"]),
            "layer_stage": str(c.get("layer_stage") or "base_2d"),
            "phase": int(c.get("phase") or 1),
            "category": str(c.get("category") or "single_2d"),
            "base_class": str(c.get("base_class") or "shared"),
            "direction": str(c.get("direction") or ("bwd" if str(c.get("track") or "") == "backward_tol" else "fwd")),
            "track": str(c.get("track") or "forward_0ulp"),
            "precision": str(c.get("precision") or "bf16"),
            "recommended_placement": str(c.get("recommended_placement") or ""),
            "recommended_file": str(c.get("recommended_file") or ""),
            "models": sorted(str(m) for m in (c.get("models") or []) if str(m)),
            "depends_targets": sorted(str(d) for d in (c.get("depends_targets") or []) if str(d)),
            "files": _norm_rel_list(c.get("files")),
        }
        for opt_k in ("selection_tier", "oss_role", "fusion_state", "fusion_kind", "skip_reason"):
            if c.get(opt_k) is not None:
                rec[opt_k] = c[opt_k]
        targets_out.append(rec)

    couplings_out = sorted(
        (
            {
                "from_2d": str(cp["from_2d"]),
                "to_3d": str(cp["to_3d"]),
                "models": sorted(str(m) for m in (cp.get("models") or []) if str(m)),
            }
            for cp in (plan.get("couplings_2d_to_3d") or [])
            if cp.get("from_2d") and cp.get("to_3d")
        ),
        key=lambda x: (x["from_2d"], x["to_3d"]),
    )

    existing_fused = sorted(
        {str(e.get("file") or "") for e in (plan.get("existing_fused_kernels") or []) if e.get("file")}
    )

    return {
        "schema_version": 1,
        "gpu": str(plan.get("gpu") or "b200"),
        "package": str(plan.get("package") or "invariant_kernel"),
        "summary": {
            "models": len(models_out),
            "total_kernel_files": int(cov.get("total_kernel_files", 0)),
            "integration_kernel_files": len(cov.get("integration_kernel_files") or []),
            "zero_orphan_ok": bool(cov.get("zero_orphan_ok", False)),
            "existing_fused_kernels": len(existing_fused),
            "fusion_candidates": int(stats.get("fusion_candidates", 0)),
            "tunable_candidates": int(stats.get("tunable_candidates", len(targets_out))),
            "by_stage": {
                "base_2d": int(by_stage.get("base_2d", 0)),
                "base_3d": int(by_stage.get("base_3d", 0)),
                "fused_2d": int(by_stage.get("fused_2d", 0)),
                "fused_3d": int(by_stage.get("fused_3d", 0)),
            },
            "l1_existing_targets": int(stats.get("l1_existing_targets", 0)),
            "l2_oss_baseline_targets": int(stats.get("l2_oss_baseline_targets", 0)),
            "l2_oss_reference_targets": int(stats.get("l2_oss_reference_targets", 0)),
            "l3_self_mined_targets": int(stats.get("l3_self_mined_targets", 0)),
            "backward_tol_targets": int(stats.get("backward_tol_targets", 0)),
            "couplings_2d_to_3d": len(couplings_out),
        },
        "models": models_out,
        "existing_fused_kernels": existing_fused,
        "targets": targets_out,
        "couplings_2d_to_3d": couplings_out,
    }


def write_dependency_index(plan: dict[str, Any], out_path: Path | str) -> dict[str, Any]:
    """Write deterministic dependency_index.json and return the written payload."""
    payload = extract_dependency_index(plan)
    p = Path(out_path).resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def diff_dependency_index(
    live_index: dict[str, Any],
    saved_index: dict[str, Any],
) -> dict[str, Any]:
    """Compare live AST-derived index against saved static lockfile and report exact structured drift."""
    live_by_id = {str(t["id"]): t for t in (live_index.get("targets") or []) if isinstance(t, dict) and t.get("id")}
    saved_by_id = {str(t["id"]): t for t in (saved_index.get("targets") or []) if isinstance(t, dict) and t.get("id")}

    added_targets = sorted(set(live_by_id) - set(saved_by_id))
    removed_targets = sorted(set(saved_by_id) - set(live_by_id))
    changed_targets: list[dict[str, Any]] = []
    for tid in sorted(set(live_by_id) & set(saved_by_id)):
        lt, st = live_by_id[tid], saved_by_id[tid]
        if lt != st:
            fdiff = {}
            for k in sorted(set(lt) | set(st)):
                if lt.get(k) != st.get(k):
                    fdiff[k] = {"saved": st.get(k), "live": lt.get(k)}
            changed_targets.append({"id": tid, "fields": fdiff})

    live_cp = {(c["from_2d"], c["to_3d"]) for c in (live_index.get("couplings_2d_to_3d") or [])}
    saved_cp = {(c["from_2d"], c["to_3d"]) for c in (saved_index.get("couplings_2d_to_3d") or [])}
    added_couplings = [f"{a} -> {b}" for a, b in sorted(live_cp - saved_cp)]
    removed_couplings = [f"{a} -> {b}" for a, b in sorted(saved_cp - live_cp)]

    summary_diff = {}
    ls, ss = live_index.get("summary") or {}, saved_index.get("summary") or {}
    for k in sorted(set(ls) | set(ss)):
        if ls.get(k) != ss.get(k):
            summary_diff[k] = {"saved": ss.get(k), "live": ls.get(k)}

    models_changed = (live_index.get("models") or []) != (saved_index.get("models") or [])
    fused_changed = (live_index.get("existing_fused_kernels") or []) != (saved_index.get("existing_fused_kernels") or [])

    in_sync = not (
        added_targets
        or removed_targets
        or changed_targets
        or added_couplings
        or removed_couplings
        or summary_diff
        or models_changed
        or fused_changed
    )
    return {
        "in_sync": in_sync,
        "added_targets": added_targets,
        "removed_targets": removed_targets,
        "changed_targets": changed_targets,
        "added_couplings": added_couplings,
        "removed_couplings": removed_couplings,
        "summary_diff": summary_diff,
        "models_changed": models_changed,
        "existing_fused_changed": fused_changed,
    }
