# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Fusion legality audit (`fusion_audit`) and exact 4-engine candidate ranking.

Theoretical basis:
- Default-Fusible legality with 4 hard vetoes + 1 soft reuse boundary (aligned with Apache TVM
  OpPatternKind, OpenXLA instruction_fusion.h legality/multi-output fusion, PyTorch TorchInductor
  can_fuse/score_fusion, Mirage OSDI'25 arXiv:2405.05751, FlashAttention-4 arXiv:2603.05451, and
  NVIDIA SOLAR arXiv:2606.26383).
- Exact 4-engine candidate saving: Delta_T(S) = T_unfused(S) - T_SOL_fused(S), replacing naive
  2*Bytes(T)/BW heuristics that double-count compute-bound or saved_for_backward chains.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tools.kernel_sol_opt.gate import extract_profiler_evidence
from tools.kernel_sol_opt.sol import compute_item_sol

NON_FUSIBLE_REASON_CODES = {
    "smem_tmem_reg_overflow",
    "global_cross_cta_barrier",
    "forward_0ulp_reduction_order",
    "fused_prototype_slower",
    "comm_dependency_serialization",
    "shared_base_reuse_boundary",
    "single_kernel_already_fused",
}

OVERLAP_MECHANISMS = {
    "warp_specialized_tma_mma",
    "multistage_async_cp",
    "pingpong_sfu_mma",
    "comm_compute_stream_overlap",
    "persistent_cta_pipeline",
}

FORBIDDEN_EVIDENCE_PHRASES = {"todo", "tbd", "placeholder", "n/a", "none", "null", "same as above"}


def is_valid_audit_text(text: Any, min_len: int = 24) -> bool:
    s = str(text or "").strip()
    if len(s) < min_len:
        return False
    low = s.lower()
    if low in FORBIDDEN_EVIDENCE_PHRASES:
        return False
    if any(tok in low for tok in ("placeholder", "todo", "tbd")):
        return False
    return True


def verify_fusion_audit(
    item: dict[str, Any],
    signoff_doc: dict[str, Any] | None,
    dead_ends: list[dict[str, Any]],
    strict: bool = True,
    known_target_ids: set[str] | None = None,
) -> tuple[bool, str, dict[str, Any]]:
    """Fail-closed audit proving non-fusibility + intra/inter-kernel overlap before DONE_WALL."""
    audit_doc: dict[str, Any] | None = None
    audit_path = item.get("fusion_audit_path")
    if audit_path:
        p = Path(str(audit_path))
        if not p.is_file():
            return False, f"fusion_audit_path not found: {audit_path}", {}
        try:
            loaded = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            return False, f"corrupt fusion_audit_path JSON: {exc}", {}
        if not isinstance(loaded, dict):
            return False, "fusion_audit_path JSON must be an object", {}
        audit_doc = loaded
    elif isinstance(item.get("fusion_audit"), dict):
        audit_doc = dict(item["fusion_audit"])
    elif isinstance(signoff_doc, dict) and isinstance(signoff_doc.get("fusion_audit"), dict):
        audit_doc = dict(signoff_doc["fusion_audit"])

    if not isinstance(audit_doc, dict):
        return False, "missing fusion_audit (supply fusion_audit, fusion_audit_path, or embed in judge_signoff)", {}

    errs: list[str] = []

    if strict:
        signoff_attested = isinstance(signoff_doc, dict) and (
            signoff_doc.get("fusion_audit_verified") is True or isinstance(signoff_doc.get("fusion_audit"), dict)
        )
        if not signoff_attested:
            errs.append("judge_signoff must set fusion_audit_verified=true or embed fusion_audit")

    # Part 1: Non-fusibility proof (Default-Fusible unless vetoed or backed by shared base reuse)
    reason_code = str(audit_doc.get("non_fusible_reason_code") or "").strip().lower()
    if reason_code not in NON_FUSIBLE_REASON_CODES:
        errs.append(f"invalid non_fusible_reason_code='{reason_code}' (allowed: {sorted(NON_FUSIBLE_REASON_CODES)})")
    if not is_valid_audit_text(audit_doc.get("non_fusible_evidence")):
        errs.append("non_fusible_evidence must be >=24 chars of non-placeholder proof")

    sb_tid = str(audit_doc.get("shared_base_target_id") or "").strip()
    sb_mod = str(audit_doc.get("shared_base_module") or "").strip()
    shared_base_ref = sb_tid or sb_mod
    if reason_code == "shared_base_reuse_boundary":
        if not is_valid_audit_text(shared_base_ref, min_len=3):
            errs.append(
                "shared_base_reuse_boundary requires non-placeholder shared_base_target_id or shared_base_module"
            )
        elif sb_tid and known_target_ids and sb_tid not in known_target_ids:
            errs.append(
                f"shared_base_target_id='{sb_tid}' not found in known contract targets (or supply shared_base_module path)"
            )
        elif sb_mod and not sb_tid and ("/" not in sb_mod and "." not in sb_mod):
            errs.append(
                f"shared_base_module='{sb_mod}' must be a valid module or file path containing '.' or '/'"
            )

    proto_sha: str | None = None
    if reason_code == "fused_prototype_slower":
        proto_art = audit_doc.get("prototype_profiler_artifact")
        proto_hyp = str(audit_doc.get("prototype_hypothesis_id") or "").strip()
        proto_ok = False
        if isinstance(proto_art, dict):
            p_ok, _, p_det, p_sha = extract_profiler_evidence({"profiler_artifact": proto_art}, strict=strict)
            if p_ok:
                proto_ok = True
                proto_sha = p_sha
            else:
                errs.append(f"prototype_profiler_artifact rejected: {p_det}")
        elif proto_hyp:
            matched = [
                de
                for de in dead_ends
                if str(de.get("hypothesis_id")) == proto_hyp
                and bool(de.get("fused_prototype", False))
                and float(de.get("gain_ub", 1.0)) <= 0.0
            ]
            if matched:
                proto_ok = True
            else:
                errs.append(
                    f"prototype_hypothesis_id='{proto_hyp}' not found in verified dead_ends with fused_prototype=true and gain_ub<=0"
                )
        if not proto_ok and not any("prototype_" in e for e in errs):
            errs.append("fused_prototype_slower requires verified prototype_profiler_artifact or fused_prototype dead_end")

    # Part 2: Intra-kernel (TMA/MMA/SFU) or inter-kernel (compute/comm) overlap proof
    if audit_doc.get("overlap_attempted") is not True:
        errs.append("overlap_attempted must be true")
    ov_mech = str(audit_doc.get("overlap_mechanism") or "").strip().lower()
    if ov_mech not in OVERLAP_MECHANISMS:
        errs.append(f"invalid overlap_mechanism='{ov_mech}' (allowed: {sorted(OVERLAP_MECHANISMS)})")
    if not is_valid_audit_text(audit_doc.get("overlap_evidence")):
        errs.append("overlap_evidence must be >=24 chars of non-placeholder ncu/nsys proof")

    ov_sha: str | None = None
    ov_art = audit_doc.get("overlap_profiler_artifact")
    if strict:
        if not isinstance(ov_art, dict):
            errs.append("strict mode requires overlap_profiler_artifact (verified local ncu/nsys file)")
        else:
            o_ok, _, o_det, o_sha = extract_profiler_evidence({"profiler_artifact": ov_art}, strict=True)
            if not o_ok:
                errs.append(f"overlap_profiler_artifact rejected: {o_det}")
            else:
                ov_sha = o_sha
    elif isinstance(ov_art, dict):
        o_ok, _, o_det, o_sha = extract_profiler_evidence({"profiler_artifact": ov_art}, strict=False)
        if not o_ok:
            errs.append(f"overlap_profiler_artifact rejected: {o_det}")
        else:
            ov_sha = o_sha

    meta = {
        "non_fusible_reason_code": reason_code or None,
        "shared_base_target_id": shared_base_ref or None,
        "overlap_mechanism": ov_mech or None,
        "overlap_profiler_sha": ov_sha,
        "prototype_profiler_sha": proto_sha,
    }
    if errs:
        return False, "; ".join(errs), meta
    return True, "verified", meta


def rank_fusion_candidates(
    candidates: list[dict[str, Any]],
    gpu: dict[str, Any],
    layer_us: float | None = None,
    fusion_gap_trigger_pct: float = 15.0,
    e2e_gain_floor_pct: float = 0.3,
    top_k: int | None = None,
    memory_screen_min_mb: float = 64.0,
) -> dict[str, Any]:
    """Rank fusion/overlap candidates by exact 4-engine analytical saving Delta_T(S) = T_unfused - T_SOL_fused.

    Classifies each candidate as:
      - `reuse_shared`: covered by an existing Layer-1 shared base (avoid duplicate model-specific kernel)
      - `vetoed`: hits one of the 4 hard legality vetoes (global sync, capacity, unpreservable 0-ULP, empirical slower)
      - `exempt`: analytical saving <= 0, fusion_gap < trigger, or E2E gain upper bound < floor
      - `fuse_candidate`: actionable candidate with regime-routed R1 strategy
    """
    layer_f = float(layer_us) if (layer_us is not None and float(layer_us) > 0.0) else None
    ranked: list[dict[str, Any]] = []

    for idx, cand in enumerate(candidates):
        if not isinstance(cand, dict):
            continue
        name = str(cand.get("id") or cand.get("name") or f"cand_{idx}")
        cat = str(cand.get("category", "multi_serial"))
        m = compute_item_sol({**cand, "lat_cur_us": 0.0}, gpu)
        t_fused = m.get("t_sol_prac_us")
        t_unfused = m.get("t_unfused_us")
        delta_us = float(m.get("delta_us") or 0.0)
        occurrences = max(1, int(cand.get("occurrences", 1) or 1))
        total_delta_us = delta_us * occurrences
        fgap = m.get("fusion_gap_pct")
        engine = m.get("bottleneck_engine")

        if layer_f is not None:
            e2e_gain_ub = (total_delta_us / layer_f) * 100.0
        elif cand.get("e2e_share") is not None and fgap is not None:
            e2e_gain_ub = float(cand["e2e_share"]) * float(fgap)
        else:
            e2e_gain_ub = float(fgap or 0.0)

        veto_code = str(cand.get("veto_code") or "").strip().lower()
        track = str(cand.get("track") or "forward_0ulp").strip().lower()
        direction = str(cand.get("direction") or ("bwd" if track == "backward_tol" else "fwd")).strip().lower()
        relaxed_bwd_ulp = False
        if veto_code == "forward_0ulp_reduction_order" and (direction == "bwd" or track == "backward_tol"):
            # Backward relaxes forward 0-ULP bit-exactness to numerical tolerance (atomicAdd/unordered reduction allowed).
            veto_code = ""
            relaxed_bwd_ulp = True
        shared_exists = bool(cand.get("shared_base_exists", False))
        force_model = bool(cand.get("force_model_specific", False))
        saves_quad_mem = bool(cand.get("saves_quadratic_memory", False))
        elim_copy = bool(cand.get("eliminates_redundant_copy", False))
        saved_mem_mb = float(cand.get("saved_memory_bytes", 0.0) or 0.0) / 1e6
        mem_copy_hit = bool(saves_quad_mem or elim_copy or saved_mem_mb >= float(memory_screen_min_mb))
        screen_source = "4engine_time_screen"

        if shared_exists and not force_model:
            decision = "reuse_shared"
            reason = f"Reuse Layer-1 shared base ({cand.get('shared_base_target_id') or 'shared_base'})"
        elif veto_code:
            decision = "vetoed"
            reason = f"Legality veto: {veto_code}"
        elif delta_us > 0.0 and fgap is not None and float(fgap) >= fusion_gap_trigger_pct and (
            layer_f is None or e2e_gain_ub >= e2e_gain_floor_pct
        ):
            decision = "fuse_candidate"
            reason = f"Saves {delta_us:.1f} us ({float(fgap):.1f}% gap, engine={engine})"
        elif mem_copy_hit:
            decision = "fuse_candidate"
            screen_source = "memory_copy_screen"
            mem_tags = []
            if saves_quad_mem:
                mem_tags.append("eliminates O(L^2) tensor")
            if elim_copy:
                mem_tags.append("eliminates redundant copy")
            if saved_mem_mb >= float(memory_screen_min_mb):
                mem_tags.append(f"saves {saved_mem_mb:.0f} MB")
            reason = f"Promoted by memory/zero-copy screen ({', '.join(mem_tags)})"
        elif delta_us <= 0.0 or fgap is None:
            decision = "exempt"
            reason = "No positive analytical fusion/overlap saving (compute-bound or atomic)"
        elif float(fgap) < fusion_gap_trigger_pct:
            decision = "exempt"
            reason = f"fusion_gap {float(fgap):.1f}% < trigger {fusion_gap_trigger_pct:.1f}%"
        else:
            decision = "exempt"
            reason = f"E2E gain UB {e2e_gain_ub:.2f}% < floor {e2e_gain_floor_pct:.2f}%"

        if decision != "fuse_candidate":
            r1_strategy = "reuse_or_skip"
        elif screen_source == "memory_copy_screen":
            r1_strategy = "fuse_memory_zero_copy_r1"
        elif cat == "comm_3d":
            r1_strategy = "3d_stream_overlap_r1"
        elif engine in ("hbm", "l2", "launch"):
            r1_strategy = "fuse_r1_direct"
        else:
            r1_strategy = "stabilize_main_engine_then_epilogue"

        ranked.append(
            {
                "name": name,
                "category": cat,
                "direction": direction,
                "precision": str(cand.get("precision") or "bf16").lower(),
                "relaxed_backward_ulp": relaxed_bwd_ulp,
                "decision": decision,
                "screen_source": screen_source,
                "r1_strategy": r1_strategy,
                "bottleneck_engine": engine,
                "t_sol_prac_us": round(float(t_fused), 3) if t_fused is not None else None,
                "t_unfused_us": round(float(t_unfused), 3) if t_unfused is not None else None,
                "delta_us": round(delta_us, 3),
                "occurrences": occurrences,
                "total_delta_us": round(total_delta_us, 3),
                "saved_memory_mb": round(saved_mem_mb, 2),
                "unfused_sol_pct": round(float(m["unfused_sol_pct"]), 2) if m["unfused_sol_pct"] is not None else None,
                "fusion_gap_pct": round(float(fgap), 2) if fgap is not None else None,
                "e2e_gain_ub_pct": round(e2e_gain_ub, 3),
                "reason": reason,
            }
        )

    ranked.sort(
        key=lambda r: (
            r["decision"] != "fuse_candidate",
            -r["e2e_gain_ub_pct"],
            -r["total_delta_us"],
            -r["saved_memory_mb"],
            r["name"],
        )
    )
    actionable = [r["name"] for r in ranked if r["decision"] == "fuse_candidate"]
    if top_k is not None and int(top_k) > 0:
        selected = actionable[: int(top_k)]
    else:
        selected = actionable

    return {
        "layer_us": layer_f,
        "fusion_gap_trigger_pct": fusion_gap_trigger_pct,
        "e2e_gain_floor_pct": e2e_gain_floor_pct,
        "selected_candidates": selected,
        "ranked": ranked,
    }
