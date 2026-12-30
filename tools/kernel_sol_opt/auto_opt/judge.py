# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Fail-closed 2D+3D Roofline Judge (1 Intercept + 3 Exits)."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from tools.kernel_sol_opt.config import CLEARED_STATUSES, atomic_write_text
from tools.kernel_sol_opt.auto_opt._judge_checks import (
    _budget_or_continue,
    _check_hard_gates,
    _collect_hygiene_blockers,
    _compute_history_stalled,
    _compute_unfused_and_fusion_flag,
    _derive_ai_tf,
    _evaluate_buckets,
    _finalize_done_wall,
    _load_verified_dead_ends,
    _metric_basis_sig,
    _r0_practical_sol,
    _r0_ratio,
    _read_ci,
    _validate_oss_sota,
    _verify_benchmark_receipt,
    _verify_judge_signoff,
)
from tools.kernel_sol_opt.sol import (
    GPU_ALIASES,
    compute_item_sol,
    load_gpu_specs,
    resolve_gpu_spec,
    scale_theo_to_practical,
)
from tools.kernel_sol_opt.auto_opt.gate import (
    extract_profiler_evidence as _extract_profiler_evidence,
    is_valid_audit_text as _is_valid_audit_text,
)

_CONTRACT_LOCKED_KEYS = (
    "category", "op_subtype", "precision", "track", "l2_regime", "priority",
    "e2e_share", "budget_accept_rounds", "comm_mode", "small_m_latency",
    "small_m_floor_us", "t_floor_empirical_us", "latency_floor_class",
    "sota_exempt_reason", "layer", "base_class", "sota_required",
    "sota_require_provenance", "require_unfused_accounting",
    "require_benchmark_receipt", "require_strict_hygiene", "min_ci_pairs",
    "phase", "depends_targets", "fusion_state", "selection_tier", "oss_role",
    "direction", "recommended_file", "collective_op", "world_size",
    "physical_sol_practical_pct", "trigger_action",
)


@dataclass(frozen=True)
class _EvalContext:
    """Shared gate/hygiene/profiler/wall bundle passed to 2D & 3D evaluators."""

    item: dict[str, Any]
    track: str
    priority: str
    thresholds: dict[str, Any]
    common_meta: dict[str, Any]
    strict: bool
    known_target_ids: set[str] | None
    oss_ratio: float | None
    sota_invalid: bool
    sota_warns: list[str]
    sota_exempt_valid: bool
    hygiene_blockers: list[str]
    req_receipt: bool
    receipt_ok: bool
    receipt_detail: str
    has_prof: bool
    prof_tool: str
    stalled: bool
    has_judge: bool
    distinct_hyps: list[str]
    wall_delta: float
    fusion_audit_required: bool
    missing_unfused_acct: bool
    wall_finalizer: Any


def _finalize_clear_gate(
    prefix: str,
    done_status: str,
    done_reason: str,
    missing_prof_reason: str,
    ctx: _EvalContext,
) -> dict[str, Any]:
    if ctx.hygiene_blockers:
        return {"status": "OPEN", "reason": f"{prefix}, blocked by strict hygiene: {'; '.join(ctx.hygiene_blockers)}.", **ctx.common_meta}
    if ctx.req_receipt and not ctx.receipt_ok:
        return {"status": "OPEN", "reason": f"{prefix}, blocked by require_benchmark_receipt ({ctx.receipt_detail}).", **ctx.common_meta}
    if ctx.has_prof:
        return {"status": done_status, "reason": done_reason, **ctx.common_meta}
    return {"status": "PROFILE_DEEP_DIVE", "reason": missing_prof_reason, **ctx.common_meta}


def _evaluate_comm_3d(ctx: _EvalContext, ratio_prac: float | None) -> dict[str, Any]:
    """Evaluate 3D comm_3d target against practical overlap ceiling, SOTA, and wall signoff."""
    item = ctx.item
    if ratio_prac is None:
        return {"status": "OPEN", "reason": "3D overlap not measured yet; run multi-GPU bench + nsys.", **ctx.common_meta}
    comm_mode = str(item.get("comm_mode", "ce_sharp")).lower()
    ch = ctx.thresholds.get("comm_hybrid", {})
    target_ratio = float(ch.get("max_ratio_sm_only", 1.05) if comm_mode == "sm_only" else ch.get("max_ratio_ce_sharp", 1.03))
    max_tax_3d = 1.05 if ctx.track == "forward_0ulp" else 1.00
    sota_req_3d = bool(item.get("sota_required", False))
    oss_ok_3d = False if ctx.sota_invalid else (((not sota_req_3d) or ctx.sota_exempt_valid) if ctx.oss_ratio is None else float(ctx.oss_ratio) <= max_tax_3d)

    if ratio_prac <= target_ratio:
        if ctx.strict and item.get("t_local_us") is not None and float(item.get("t_local_us") or 0.0) > 0.0:
            has_raw_local = any(float(item.get(k, 0.0) or 0.0) > 0.0 for k in ("flops", "simt_flops", "sfu_ops", "bytes_fused", "bytes"))
            bound_2d = str(item.get("bound_2d_target_id") or "").strip()
            has_bound_2d = bool(bound_2d and ctx.known_target_ids and bound_2d in ctx.known_target_ids)
            loc_rcpt_p = str(item.get("local_receipt_path") or item.get("benchmark_receipt_path") or "").strip()
            has_theo_rcpt = bool(
                item.get("t_local_theo_us") is not None and float(item.get("t_local_theo_us") or 0.0) > 0.0
                and loc_rcpt_p and Path(loc_rcpt_p).is_file() and Path(loc_rcpt_p).stat().st_size > 0
            )
            if not (has_raw_local or has_bound_2d or has_theo_rcpt):
                return {
                    "status": "OPEN",
                    "reason": (
                        f"3D overlap {ratio_prac:.3f}x <= {target_ratio:.2f}x, blocked in strict mode: "
                        "t_local_us requires local floor provenance (raw flops/bytes_fused, bound_2d_target_id, "
                        "or t_local_theo_us + local_receipt_path)."
                    ),
                    **ctx.common_meta,
                }
        if sota_req_3d and not ctx.sota_exempt_valid:
            if ctx.sota_invalid or ctx.oss_ratio is None:
                return {"status": "OPEN", "reason": f"3D overlap {ratio_prac:.3f}x <= {target_ratio:.2f}x, blocked by sota_required (missing/invalid same-fixture oss_sota).", **ctx.common_meta}
            if float(ctx.oss_ratio) > max_tax_3d:
                return {"status": "OPEN", "reason": f"3D overlap {ratio_prac:.3f}x <= {target_ratio:.2f}x, blocked by OSS SOTA ({float(ctx.oss_ratio):.3f}x > {max_tax_3d:.2f}x).", **ctx.common_meta}
        return _finalize_clear_gate(
            f"3D overlap {ratio_prac:.3f}x <= {target_ratio:.2f}x",
            "DONE_SOL",
            f"3D overlap {ratio_prac:.3f}x <= {target_ratio:.2f}x ({comm_mode}) with Profiler[{ctx.prof_tool}] verified.",
            f"3D overlap {ratio_prac:.3f}x <= {target_ratio:.2f}x, missing verified nsys/ncu artifact.",
            ctx,
        )

    if ctx.stalled and ctx.has_prof and ctx.has_judge:
        return ctx.wall_finalizer(f"3D physical wall signed ({len(ctx.distinct_hyps)} distinct hypotheses < {ctx.wall_delta:.2f}%, Profiler[{ctx.prof_tool}]).")
    return _budget_or_continue(
        item, ctx.priority, ctx.has_prof, ctx.prof_tool, f"3D overlap {ratio_prac:.2f}x > {target_ratio:.2f}x", ctx.common_meta,
        oss_ok=oss_ok_3d, req_receipt=ctx.req_receipt, receipt_ok=ctx.receipt_ok,
        fusion_audit_required=ctx.fusion_audit_required, missing_unfused_acct=ctx.missing_unfused_acct, hygiene_blockers=ctx.hygiene_blockers,
    )


def _evaluate_2d(
    ctx: _EvalContext,
    computed: dict[str, Any],
    bucket_summaries: list[dict[str, Any]],
    sol_prac: float,
    sol_theo: float,
    lat_cur: float,
    t_floor_us: float,
    knee_roof_us: float,
) -> dict[str, Any]:
    """Evaluate 2D target against Small-M latency floor or Large-M practical SOL ceiling."""
    item = ctx.item
    phys_prac_line = float(item.get("physical_sol_practical_pct", ctx.thresholds.get("physical_sol_practical_pct", 92.0)))
    lat_max_ratio = float(ctx.thresholds.get("small_m_latency_max_ratio", 1.15))
    max_tax = 1.05 if ctx.track == "forward_0ulp" else 1.00
    sota_required = bool(item.get("sota_required", False))
    oss_ok = False if ctx.sota_invalid else (((not sota_required) or ctx.sota_exempt_valid) if ctx.oss_ratio is None else float(ctx.oss_ratio) <= max_tax)

    all_buckets_small_m = (
        all(
            b.get("bottleneck_engine") == "launch"
            or (b.get("sol_practical_pct") is not None and float(b.get("lat_cur_us", 0.0) or 0.0) <= knee_roof_us * lat_max_ratio)
            for b in bucket_summaries
        )
        if bucket_summaries
        else True
    )
    auto_small_m = bool(computed.get("below_small_m_knee")) and computed.get("t_sol_prac_us") is not None and float(computed["t_sol_prac_us"]) <= knee_roof_us

    if (item.get("small_m_latency", False) or auto_small_m) and all_buckets_small_m:
        eff_floor = max(t_floor_us, float(computed.get("t_sol_prac_us") or 0.0))
        if lat_cur > 0 and lat_cur <= eff_floor * lat_max_ratio and oss_ok:
            return _finalize_clear_gate(
                f"Small-M {lat_cur:.2f} us <= {lat_max_ratio:.2f}x floor",
                "DONE_LATENCY_FLOOR",
                f"Small-M {lat_cur:.2f} us <= {lat_max_ratio:.2f}x floor ({eff_floor:.1f} us) with Profiler[{ctx.prof_tool}].",
                "Small-M within latency floor, missing verified ncu artifact.",
                ctx,
            )
        if ctx.stalled and ctx.has_prof and ctx.has_judge:
            if not oss_ok:
                return {"status": "OPEN", "reason": "Small-M latency wall blocked: missing required same-fixture oss_sota (or sota_exempt_reason).", **ctx.common_meta}
            return ctx.wall_finalizer(f"Small-M latency wall signed ({len(ctx.distinct_hyps)} distinct hypotheses < {ctx.wall_delta:.2f}%).")
        return _budget_or_continue(
            item, ctx.priority, ctx.has_prof, ctx.prof_tool, f"Small-M {lat_cur:.1f} us > {lat_max_ratio:.2f}x floor ({eff_floor:.1f} us)", ctx.common_meta,
            oss_ok=oss_ok, req_receipt=ctx.req_receipt, receipt_ok=ctx.receipt_ok,
            fusion_audit_required=ctx.fusion_audit_required, missing_unfused_acct=ctx.missing_unfused_acct, hygiene_blockers=ctx.hygiene_blockers,
        )

    if sol_prac >= phys_prac_line and oss_ok:
        return _finalize_clear_gate(
            f"Practical SOL {sol_prac:.1f}% >= {phys_prac_line:.0f}%",
            "DONE_SOL",
            f"Practical SOL {sol_prac:.1f}% >= {phys_prac_line:.0f}% (theo {sol_theo:.1f}%) with Profiler[{ctx.prof_tool}] verified.",
            f"Practical SOL {sol_prac:.1f}% >= {phys_prac_line:.0f}%, missing verified ncu artifact.",
            ctx,
        )

    if ctx.stalled and ctx.has_prof and ctx.has_judge:
        return ctx.wall_finalizer(f"Physical wall signed (practical {sol_prac:.1f}%, {len(ctx.distinct_hyps)} distinct hypotheses < {ctx.wall_delta:.2f}%).")

    gap = max(0.0, phys_prac_line - sol_prac)
    extra = (
        ""
        if oss_ok
        else (
            f" & invalid SOTA provenance ({'; '.join(ctx.sota_warns)})"
            if ctx.sota_invalid
            else (" & missing required ratio_vs_oss_sota" if ctx.oss_ratio is None else f" & slower than SOTA ({float(ctx.oss_ratio):.2f}x > {max_tax:.2f}x)")
        )
    )
    return _budget_or_continue(
        item, ctx.priority, ctx.has_prof, ctx.prof_tool, f"Practical SOL {sol_prac:.1f}%, {gap:.1f}% below {phys_prac_line:.0f}% roof{extra}", ctx.common_meta,
        oss_ok=oss_ok, req_receipt=ctx.req_receipt, receipt_ok=ctx.receipt_ok,
        fusion_audit_required=ctx.fusion_audit_required, missing_unfused_acct=ctx.missing_unfused_acct, hygiene_blockers=ctx.hygiene_blockers,
    )


def evaluate_item(
    item: dict[str, Any],
    gpu_spec: dict[str, Any],
    thresholds: dict[str, Any],
    item_history: list[dict[str, Any]],
    dead_ends: list[dict[str, Any]],
    dead_ends_skipped: list[dict[str, str]] | None = None,
    e2e_gain_floor_pct: float = 0.3,
    strict: bool = True,
    allow_self_reported: bool = False,
    has_ledger: bool = False,
    gpu_key: str = "",
    known_target_ids: set[str] | None = None,
    worker_session_id: str | None = None,
) -> dict[str, Any]:
    """Evaluate a single target item across SOL accounting, hard gates, hygiene, and stop rules."""
    cat = str(item.get("category", "single_2d"))
    track = str(item.get("track", "forward_0ulp"))
    priority = str(item.get("priority", "P1")).upper()
    e2e_share = max(1e-4, float(item.get("e2e_share", 0.1)))
    floor_rev = int(item.get("floor_revision", 1))

    if str(item.get("base_class", "")).lower() == "small_ref":
        return {"status": "OPEN", "reason": "base_class='small_ref' targets are 0-ULP reference only and must not enter S2 speed tuning.", "speedup": 1.0, "floor_revision": floor_rev}

    lat_base = float(item.get("lat_base_us", 0.0))
    lat_cur = float(item.get("lat_cur_us", 0.0))
    speedup = (lat_base / lat_cur) if (lat_base > 0 and lat_cur > 0) else float(item.get("speedup", 1.0))
    base_lo, base_hi = _read_ci(item.get("vs_base_ci"), item.get("ci_lo"), item.get("ci_hi"))
    prev_lo, prev_hi = _read_ci(item.get("vs_prev_ci"), item.get("prev_ci_lo"), item.get("prev_ci_hi"))

    if item.get("blocked_external") and not (strict and has_ledger):
        bev = str(item.get("blocker_evidence") or "").strip()
        if len(bev) >= 16:
            return {"status": "BLOCKED_EXTERNAL", "reason": f"Verified external blocker: {bev}", "speedup": speedup, "floor_revision": floor_rev, "blocker_evidence": bev}

    computed = compute_item_sol(item, gpu_spec)
    t_floor_us = float(computed["t_floor_us"] or gpu_spec["latency_floor_us"]["simple"])
    bucket_summaries, bucket_reg_names, bucket_sota_ratios, bucket_sota_invalid, bucket_sota_warns = _evaluate_buckets(item, gpu_spec, thresholds)

    if cat == "comm_3d":
        ratio_prac = computed["ratio_vs_practical_overlap"]
        if ratio_prac is None and item.get("ratio_vs_practical_overlap") is not None:
            ratio_prac = float(item["ratio_vs_practical_overlap"])
        elif ratio_prac is None and item.get("ratio_vs_ideal_overlap") is not None:
            ratio_prac = float(item["ratio_vs_ideal_overlap"])
        ratio_theo = computed["ratio_vs_theo_floor"]
        if ratio_theo is None and item.get("ratio_vs_theo_floor") is not None:
            ratio_theo = float(item["ratio_vs_theo_floor"])
        sol_theo, sol_prac = None, None
    else:
        ratio_prac, ratio_theo = None, None
        if computed["sol_theo_pct"] is not None and computed["sol_practical_pct"] is not None:
            sol_theo, sol_prac = float(computed["sol_theo_pct"]), float(computed["sol_practical_pct"])
        elif not allow_self_reported:
            item_id = str(item.get("id") or item.get("name") or "")
            return {
                "status": "OPEN",
                "reason": "MISSING_RAW_ACCOUNTING: 2D target requires raw flops & bytes_fused; self-reported sol_pct is rejected in strict mode.",
                "id": item_id, "name": str(item.get("name") or item_id), "category": cat,
                "speedup": round(speedup, 4), "lat_base_us": lat_base, "lat_cur_us": lat_cur, "priority": priority, "e2e_share": e2e_share,
            }
        else:
            sol_theo = float(item.get("sol_theo_pct", item.get("sol_cur_pct", 0.0)))
            sol_prac = float(item["sol_practical_pct"]) if item.get("sol_practical_pct") is not None else scale_theo_to_practical(item, gpu_spec, sol_theo)

    derived_ai, derived_tf = _derive_ai_tf(item)
    oss_ratio, sota_meta, sota_warns, sota_invalid = _validate_oss_sota(item, lat_base, lat_cur)
    acct_warns: list[str] = [str(computed["l2_resident_warning"])] if computed.get("l2_resident_warning") else []
    knee_roof_us = float(thresholds.get("small_m_knee_roof_us", 10.0))
    if cat != "comm_3d" and bool(computed.get("below_small_m_knee")) and computed.get("t_sol_prac_us") is not None and float(computed["t_sol_prac_us"]) <= knee_roof_us:
        acct_warns.append(
            f"Working set below small-M knee (t_sol={float(computed['t_sol_prac_us']):.2f}us <= {knee_roof_us:.1f}us); "
            "switch to small_m_latency / hot_l2 regime before chasing large-M HBM roofline."
        )
    if bucket_summaries:
        b_pracs = [float(b["sol_practical_pct"]) for b in bucket_summaries if b.get("sol_practical_pct") is not None]
        b_theos = [float(b["sol_theo_pct"]) for b in bucket_summaries if b.get("sol_theo_pct") is not None]
        b_rprac = [float(b["ratio_vs_practical_overlap"]) for b in bucket_summaries if b.get("ratio_vs_practical_overlap") is not None]
        b_rtheo = [float(b["ratio_vs_theo_floor"]) for b in bucket_summaries if b.get("ratio_vs_theo_floor") is not None]
        if b_pracs and (sol_prac is None or min(b_pracs) < sol_prac):
            sol_prac = min(b_pracs)
        if b_theos and (sol_theo is None or max(b_theos) > sol_theo):
            sol_theo = max(b_theos)
        if cat == "comm_3d":
            if b_rprac and (ratio_prac is None or max(b_rprac) > ratio_prac):
                ratio_prac = max(b_rprac)
            if b_rtheo and (ratio_theo is None or min(b_rtheo) < ratio_theo):
                ratio_theo = min(b_rtheo)
    if bucket_sota_ratios and (oss_ratio is None or max(bucket_sota_ratios) > float(oss_ratio)):
        oss_ratio = max(bucket_sota_ratios)
        sota_meta["ratio_vs_oss_sota"] = round(float(oss_ratio), 4)
    sota_invalid = sota_invalid or bucket_sota_invalid
    sota_warns.extend(bucket_sota_warns)

    if cat == "comm_3d" and float(item.get("flops", 0.0) or 0.0) > 0.0 and float(item.get("t_local_us", 0.0) or 0.0) > 0.0:
        peak_tf = float(gpu_spec.get("fp8_tc_tflops", gpu_spec.get("bf16_tc_tflops", 2000.0)))
        min_math_us = float(item["flops"]) / (peak_tf * 1e6)
        if min_math_us > float(item["t_local_us"]) * 20.0:
            acct_warns.append(f"comm_3d flops={float(item['flops']):.3g} implies >={min_math_us:.1f}us math (>20x t_local_us={float(item['t_local_us']):.1f}us); verify FLOPs scale.")

    achieved_pct = (100.0 / float(ratio_prac)) if (cat == "comm_3d" and ratio_prac is not None and float(ratio_prac) > 0.0) else sol_prac
    eff_unfused_pct, eff_fusion_gap, fusion_audit_required = _compute_unfused_and_fusion_flag(
        item, cat, computed, bucket_summaries, item_history, gpu_spec, thresholds, floor_rev, achieved_pct, acct_warns
    )
    require_unfused_acct = bool(item.get("require_unfused_accounting", False))

    common_meta: dict[str, Any] = {
        "speedup": round(speedup, 4), "lat_base_us": lat_base, "lat_cur_us": lat_cur,
        "ai": derived_ai, "tf": derived_tf,
        "sol_theo_pct": round(sol_theo, 2) if sol_theo is not None else None,
        "sol_practical_pct": round(sol_prac, 2) if sol_prac is not None else None,
        "unfused_sol_pct": round(float(eff_unfused_pct), 2) if eff_unfused_pct is not None else None,
        "fusion_gap_pct": round(float(eff_fusion_gap), 2) if eff_fusion_gap is not None else None,
        "bottleneck_engine": computed.get("bottleneck_engine"),
        "dram_traffic_ratio": computed.get("dram_traffic_ratio"),
        "l2_regime": computed.get("l2_regime"),
        "below_small_m_knee": bool(computed.get("below_small_m_knee", False)),
        "fusion_audit_required": fusion_audit_required, "fusion_audit_verified": None,
        "fusion_audit_status": "required_pending" if fusion_audit_required else "exempt",
        "ratio_vs_practical_overlap": round(ratio_prac, 4) if ratio_prac is not None else None,
        "ratio_vs_theo_floor": round(ratio_theo, 4) if ratio_theo is not None else None,
        "vs_base_ci": {"lo": base_lo, "hi": base_hi} if base_hi is not None else None,
        "vs_prev_ci": {"lo": prev_lo, "hi": prev_hi} if prev_hi is not None else None,
        "floor_revision": floor_rev, "metric_basis_sig": _metric_basis_sig(item, lat_base),
        "hypothesis_id": item.get("hypothesis_id"), "route_accepted": bool(item.get("route_accepted", False)),
        "selection_tier": item.get("selection_tier"),
        "oss_role": item.get("oss_role"),
        "direction": item.get("direction") or ("bwd" if track == "backward_tol" else "fwd"),
        "requires_0ulp_rewrite": bool(str(item.get("oss_role") or "").lower() == "reference" and track == "forward_0ulp"),
        "trigger_action": item.get("trigger_action"),
        "priority": priority, "e2e_share": e2e_share, **sota_meta,
    }
    if sota_warns:
        common_meta["sota_warnings"] = sota_warns
    if acct_warns:
        common_meta["accounting_warnings"] = acct_warns

    hard_fail, peak_ratio, saved_ratio, plus1_ratio = _check_hard_gates(
        item, cat, computed, bucket_summaries, bucket_reg_names, sol_theo, ratio_theo, speedup, base_hi, prev_hi, lat_cur, thresholds, common_meta
    )
    if hard_fail is not None:
        return hard_fail

    req_receipt = bool(item.get("require_benchmark_receipt", False))
    require_strict_hygiene = bool(item.get("require_strict_hygiene", False))
    receipt_ok, receipt_sha, receipt_detail, receipt_doc = _verify_benchmark_receipt(
        item, strict=strict, gpu_key=gpu_key, target_id=str(item.get("id") or item.get("name") or ""), require_strict_hygiene=require_strict_hygiene
    )
    if receipt_sha:
        common_meta["benchmark_receipt_sha"] = receipt_sha
    if req_receipt:
        common_meta["benchmark_receipt_status"] = "verified" if receipt_ok else f"missing:{receipt_detail}"

    z_flag = item.get("zero_ulp") if item.get("zero_ulp") is not None else (receipt_doc.get("zero_ulp") if isinstance(receipt_doc, dict) else None)
    d_bits = item.get("diff_bits") if item.get("diff_bits") is not None else (receipt_doc.get("diff_bits") if isinstance(receipt_doc, dict) else None)
    if track == "forward_0ulp" and (z_flag is False or (d_bits is not None and int(d_bits) != 0)):
        return {"status": "REGRESSION", "reason": f"ZERO_ULP_VIOLATION: forward_0ulp track requires bitwise diff_bits==0 (got zero_ulp={z_flag}, diff_bits={d_bits}).", **common_meta}
    zero_ulp_verified = bool(z_flag is True or (d_bits is not None and int(d_bits) == 0))
    common_meta["zero_ulp_verified"] = zero_ulp_verified if track == "forward_0ulp" else None

    bwd_flag = (
        item.get("bwd_tol")
        if item.get("bwd_tol") is not None
        else (
            item.get("backward_tol_ok")
            if item.get("backward_tol_ok") is not None
            else (
                (receipt_doc.get("bwd_tol") if receipt_doc.get("bwd_tol") is not None else receipt_doc.get("backward_tol_ok"))
                if isinstance(receipt_doc, dict)
                else None
            )
        )
    )
    cos_val = item.get("cosine") if item.get("cosine") is not None else (receipt_doc.get("cosine") if isinstance(receipt_doc, dict) else None)
    if track == "backward_tol" and (bwd_flag is False or (cos_val is not None and float(cos_val) < 0.9999)):
        return {
            "status": "REGRESSION",
            "reason": f"BACKWARD_TOL_VIOLATION: backward_tol requires bwd_tol=true and cosine>=0.9999 (got bwd_tol={bwd_flag}, cosine={cos_val}).",
            **common_meta,
        }
    bwd_tol_verified = bool(bwd_flag is True or (cos_val is not None and float(cos_val) >= 0.9999))
    common_meta["bwd_tol_verified"] = bwd_tol_verified if track == "backward_tol" else None

    hygiene_blockers = _collect_hygiene_blockers(
        item, cat, track, strict, require_strict_hygiene, zero_ulp_verified, bwd_tol_verified,
        peak_ratio, saved_ratio, plus1_ratio, prev_hi, thresholds,
    )
    if hygiene_blockers:
        common_meta["hygiene_blockers"] = hygiene_blockers

    has_prof, prof_tool, _, prof_sha = _extract_profiler_evidence(item, strict=strict)
    has_judge, judge_sha, judge_doc = _verify_judge_signoff(
        item, strict=strict, gpu_key=gpu_key, floor_rev=floor_rev, worker_session_id=worker_session_id, prof_sha=prof_sha, require_strict_hygiene=require_strict_hygiene
    )
    wall_delta = min(float(thresholds.get("wall_max_gain_cap_pct", 3.0)), max(float(thresholds.get("wall_base_gain_floor_pct", 1.5)), e2e_gain_floor_pct / e2e_share))
    stalled, distinct_hyps = _compute_history_stalled(
        item, item_history, dead_ends, wall_delta_pct=wall_delta, min_distinct_hyps=int(thresholds.get("wall_min_distinct_hypotheses", 2)),
        allow_self_reported=allow_self_reported, strict=strict,
    )
    common_meta.update({"profiler_artifact_sha": prof_sha, "judge_signoff_sha": judge_sha, "distinct_hypotheses": distinct_hyps, "wall_delta_pct": round(wall_delta, 2)})
    if dead_ends_skipped:
        common_meta["dead_ends_skipped"] = dead_ends_skipped

    missing_unfused_acct = bool(require_unfused_acct and cat in ("multi_serial", "onchip_coupled") and eff_unfused_pct is None)
    sota_exempt_valid = _is_valid_audit_text(item.get("sota_exempt_reason"), min_len=24)

    def _wall_finalizer(reason: str) -> dict[str, Any]:
        return _finalize_done_wall(
            reason, item, cat, track, common_meta,
            hygiene_blockers=hygiene_blockers, req_receipt=req_receipt, receipt_ok=receipt_ok, receipt_detail=receipt_detail,
            sota_exempt_valid=sota_exempt_valid, sota_invalid=sota_invalid, sota_warns=sota_warns, oss_ratio=oss_ratio,
            require_unfused_acct=require_unfused_acct, eff_unfused_pct=eff_unfused_pct, eff_fusion_gap=eff_fusion_gap,
            achieved_pct=achieved_pct, fusion_audit_required=fusion_audit_required, judge_doc=judge_doc, dead_ends=dead_ends,
            strict=strict, known_target_ids=known_target_ids,
        )

    ctx = _EvalContext(
        item=item, track=track, priority=priority, thresholds=thresholds, common_meta=common_meta,
        strict=strict, known_target_ids=known_target_ids, oss_ratio=oss_ratio, sota_invalid=sota_invalid,
        sota_warns=sota_warns, sota_exempt_valid=sota_exempt_valid, hygiene_blockers=hygiene_blockers,
        req_receipt=req_receipt, receipt_ok=receipt_ok, receipt_detail=receipt_detail, has_prof=has_prof,
        prof_tool=prof_tool, stalled=stalled, has_judge=has_judge, distinct_hyps=distinct_hyps,
        wall_delta=wall_delta, fusion_audit_required=fusion_audit_required,
        missing_unfused_acct=missing_unfused_acct, wall_finalizer=_wall_finalizer,
    )
    if cat == "comm_3d":
        return _evaluate_comm_3d(ctx, ratio_prac)
    assert sol_prac is not None and sol_theo is not None
    return _evaluate_2d(ctx, computed, bucket_summaries, sol_prac, sol_theo, lat_cur, t_floor_us, knee_roof_us)


def _merge_contract_authoritative(raw_sub: dict[str, Any], tcfg_item: dict[str, Any], window_cfg: dict[str, Any]) -> dict[str, Any]:
    out_m = dict(raw_sub)
    if raw_sub.get("l2_regime") is not None:
        out_m["submitted_l2_regime"] = str(raw_sub["l2_regime"]).strip().lower()
    for ck in _CONTRACT_LOCKED_KEYS:
        out_m.pop(ck, None)
        if ck in tcfg_item:
            out_m[ck] = tcfg_item[ck]
    out_m.setdefault("category", "single_2d")
    max_launches = max(1, int(tcfg_item.get("num_launches", 1) or 1))
    if raw_sub.get("num_launches") is not None:
        out_m["num_launches"] = max(1, min(int(raw_sub["num_launches"]), max_launches))
    elif "num_launches" in tcfg_item:
        out_m["num_launches"] = max_launches
    for wkey in ("require_unfused_accounting", "sota_required", "sota_require_provenance", "require_benchmark_receipt", "require_strict_hygiene"):
        if wkey not in tcfg_item and window_cfg.get(wkey):
            out_m[wkey] = bool(window_cfg[wkey])
    return out_m


def _build_trajectory(merged: dict[str, Any], hist: list[dict[str, Any]], gpu_spec: dict[str, Any], ev: dict[str, Any]) -> list[dict[str, Any]]:
    traj: list[dict[str, Any]] = []
    if merged.get("category") == "comm_3d":
        r0_r = _r0_ratio(merged, gpu_spec)
        if r0_r is not None:
            traj.append({"label": "R0", "ratio": r0_r})
        for idx, h in enumerate(hist, start=1):
            c = compute_item_sol(h, gpu_spec)
            rr = c["ratio_vs_practical_overlap"] or h.get("ratio_vs_practical_overlap") or h.get("ratio_vs_ideal_overlap")
            if rr is not None:
                pt: dict[str, Any] = {"label": f"R{idx}", "ratio": round(float(rr), 4)}
                if h.get("hypothesis_id"):
                    pt["hypothesis_id"] = str(h["hypothesis_id"])
                if h.get("lat_cur_us"):
                    pt["lat_cur_us"] = round(float(h["lat_cur_us"]), 3)
                traj.append(pt)
        ev["ratio_base"] = r0_r
        return traj
    r0_s = _r0_practical_sol(merged, gpu_spec)
    r0_lat = float(merged.get("lat_base_us", 0.0) or 0.0)
    r0_ai, r0_tf = _derive_ai_tf(merged, lat_override_us=r0_lat if r0_lat > 0 else None)
    if r0_s is not None:
        r0_pt: dict[str, Any] = {"label": "R0", "sol_practical_pct": r0_s, "ai": r0_ai, "tf": r0_tf}
        if r0_lat > 0:
            r0_pt["lat_cur_us"] = round(r0_lat, 3)
        traj.append(r0_pt)
    for idx, h in enumerate(hist, start=1):
        c = compute_item_sol(h, gpu_spec)
        sp = c["sol_practical_pct"] if c["sol_practical_pct"] is not None else h.get("sol_practical_pct")
        if sp is None and h.get("sol_theo_pct") is not None:
            sp = scale_theo_to_practical(merged, gpu_spec, float(h["sol_theo_pct"]))
        if sp is not None:
            h_ai, h_tf = _derive_ai_tf(h)
            pt = {"label": f"R{idx}", "sol_practical_pct": round(float(sp), 2), "ai": h_ai if h_ai is not None else r0_ai, "tf": h_tf}
            if h.get("hypothesis_id"):
                pt["hypothesis_id"] = str(h["hypothesis_id"])
            if h.get("lat_cur_us"):
                pt["lat_cur_us"] = round(float(h["lat_cur_us"]), 3)
            traj.append(pt)
    return traj


def judge_round(
    round_doc: dict[str, Any],
    input_path: Path | str,
    window_cfg: dict[str, Any],
    out_dir: Path,
    state_doc: dict[str, Any] | None = None,
    specs_overlay: Path | str | None = None,
    dead_ends_path: Path | None = None,
    strict: bool = True,
    all_contract_2d_ids: set[str] | None = None,
    worker_session_id: str | None = None,
    partial: bool = False,
) -> dict[str, Any]:
    """Evaluate a round against window contract + durable state ledger (returns summary + exit_code)."""
    specs = load_gpu_specs(overlay_path=specs_overlay)
    raw_gpu = round_doc.get("gpu")
    if not raw_gpu:
        item_gpus = {str(it.get("gpu")).strip().lower() for it in round_doc.get("items", []) if isinstance(it, dict) and str(it.get("gpu") or "").strip()}
        if len(item_gpus) == 1:
            raw_gpu = next(iter(item_gpus))
        elif len(item_gpus) > 1:
            raise ValueError(f"Round input JSON contains multiple GPUs ({sorted(item_gpus)}) without top-level 'gpu'; submit one per-GPU round file (e.g. rN_<gpu>.json).")
        else:
            raise ValueError("Round input JSON is missing required top-level 'gpu' field.")
    try:
        gpu_key, gpu_spec = resolve_gpu_spec(str(raw_gpu), specs["gpus"])
    except ValueError as exc:
        raise KeyError(str(exc)) from exc
    thresholds = specs["stopping_thresholds"]
    round_idx, e2e_floor, window_tag = int(round_doc.get("round", 1)), float(window_cfg.get("e2e_gain_floor_pct", 0.3)), str(window_cfg["tag"])

    contract_targets = {
        str(t["id"]): dict(t)
        for t in window_cfg.get("targets", [])
        if gpu_key in [GPU_ALIASES.get(str(g).lower(), str(g).lower()) for g in (t.get("gpus") or window_cfg.get("gpus") or [])]
    }
    matrix = (state_doc or {}).get("target_matrix", {})
    history_by_key: dict[tuple[str, int], list[dict[str, Any]]] = {}
    ledger_warnings: list[str] = []
    for rec in (state_doc or {}).get("round_ledger", []):
        ip = rec.get("input_path")
        if str(rec.get("gpu", "")).lower() != gpu_key or not ip or not Path(str(ip)).is_file():
            continue
        try:
            prev_doc = json.loads(Path(str(ip)).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            ledger_warnings.append(f"unreadable prior round input '{ip}': {exc}")
            continue
        if not isinstance(prev_doc, dict):
            ledger_warnings.append(f"prior round input '{ip}' is not a JSON object")
            continue
        for pit in prev_doc.get("items", []):
            pid = str(pit.get("id") or pit.get("name"))
            frev = int(pit.get("floor_revision", prev_doc.get("floor_revision", 1)))
            pit_copy = _merge_contract_authoritative(pit, contract_targets.get(pid, {}), window_cfg)
            pit_copy["_round"] = int(prev_doc.get("round", rec.get("round", 0)) or 0)
            history_by_key.setdefault((pid, frev), []).append(pit_copy)

    submitted = {str(raw_it.get("id") or raw_it.get("name")): dict(raw_it) for raw_it in round_doc.get("items", [])}
    invalid_small_refs = [tid for tid in submitted if tid in contract_targets and str(contract_targets[tid].get("base_class", "")).lower() == "small_ref"]
    if invalid_small_refs:
        return {
            "exit_code": 3, "verdict": "REJECT_SMALL_REF_IN_S2", "gpu": gpu_key, "round": round_idx,
            "window_tag": window_tag, "input_path": str(Path(input_path).resolve()), "invalid_targets": invalid_small_refs,
            "hint": "base_class='small_ref' targets are 0-ULP reference only and must not be submitted to S2 speed rounds.", "items": [],
        }

    missing_active = [tid for tid in contract_targets if str((matrix.get(f"{tid}::{gpu_key}") or {}).get("status", "ACTIVE")) in ("ACTIVE", "REOPEN") and tid not in submitted]
    if missing_active and not partial:
        return {
            "exit_code": 3, "verdict": "REJECT_INCOMPLETE_REPORT", "gpu": gpu_key, "round": round_idx,
            "window_tag": window_tag, "input_path": str(Path(input_path).resolve()), "missing_targets": missing_active,
            "hint": "Include every ACTIVE/REOPEN target for this GPU in 'items' (or pass --partial for single-target slot submissions).", "items": [],
        }
    if partial and not any(tid in contract_targets for tid in submitted):
        return {
            "exit_code": 3, "verdict": "REJECT_INCOMPLETE_REPORT", "gpu": gpu_key, "round": round_idx,
            "window_tag": window_tag, "input_path": str(Path(input_path).resolve()), "missing_targets": missing_active,
            "hint": "--partial requires at least one valid contract target in 'items'.", "items": [],
        }

    items_eval: list[dict[str, Any]] = []
    has_ledger = state_doc is not None
    local_non3d_ids = {str(t["id"]) for t in window_cfg.get("targets", []) if str(t.get("category", "single_2d")) != "comm_3d"}
    all_known_ids = (set(all_contract_2d_ids) if all_contract_2d_ids is not None else set()) | local_non3d_ids

    for tid, tcfg in contract_targets.items():
        mrec = matrix.get(f"{tid}::{gpu_key}") or {}
        mstat = str(mrec.get("status", "ACTIVE"))
        if tid not in submitted:
            if mstat == "LOCKED":
                items_eval.append({
                    "id": tid, "name": str(tcfg.get("name") or tid), "category": str(tcfg.get("category", "single_2d")),
                    "status": str(mrec.get("judge_status") or "DONE_SOL"), "reason": "Inherited LOCKED target from durable state",
                    "speedup": float(mrec.get("best_speedup", 1.0)), "sol_practical_pct": mrec.get("best_sol_practical_pct"),
                    "sol_theo_pct": mrec.get("best_sol_theo_pct"), "unfused_sol_pct": mrec.get("unfused_sol_pct"),
                    "fusion_gap_pct": mrec.get("fusion_gap_pct"), "bottleneck_engine": mrec.get("bottleneck_engine"),
                    "dram_traffic_ratio": mrec.get("dram_traffic_ratio"), "fusion_audit_status": mrec.get("fusion_audit_status"),
                    "ratio_vs_practical_overlap": mrec.get("best_ratio"), "floor_revision": int(mrec.get("floor_revision", 1)),
                    "inherited": True, "trajectory": mrec.get("trajectory", []),
                })
            elif mstat == "BLOCKED_EXTERNAL":
                items_eval.append({
                    "id": tid, "name": str(tcfg.get("name") or tid), "category": str(tcfg.get("category", "single_2d")),
                    "status": "BLOCKED_EXTERNAL", "reason": str(mrec.get("blocker_evidence") or "External blocker"),
                    "speedup": float(mrec.get("best_speedup", 1.0)), "floor_revision": int(mrec.get("floor_revision", 1)),
                    "inherited": True, "trajectory": mrec.get("trajectory", []),
                })
            continue

        merged = _merge_contract_authoritative(submitted[tid], tcfg, window_cfg)
        merged["id"] = tid
        merged["name"] = str(tcfg.get("name") or merged.get("name") or tid)
        merged["floor_revision"] = int(mrec["floor_revision"]) if (mrec and mrec.get("floor_revision") is not None) else int(submitted[tid].get("floor_revision", round_doc.get("floor_revision", 1)))
        merged["budget_used_rounds"] = int(mrec["budget_used_rounds"]) if (mrec and mrec.get("budget_used_rounds") is not None) else int(merged.get("budget_used_rounds", 0))
        frev = int(merged["floor_revision"])
        merged["_round"] = round_idx
        hist = list(history_by_key.get((tid, frev), [])) + [merged]
        dead_ends, dead_ends_skipped = _load_verified_dead_ends(dead_ends_path, tid, gpu_key, frev, strict=strict)

        ev = evaluate_item(
            merged, gpu_spec, thresholds, item_history=hist, dead_ends=dead_ends, dead_ends_skipped=dead_ends_skipped,
            e2e_gain_floor_pct=e2e_floor, strict=strict, allow_self_reported=(not has_ledger and not strict),
            has_ledger=has_ledger, gpu_key=gpu_key, known_target_ids=all_known_ids, worker_session_id=worker_session_id,
        )
        traj = _build_trajectory(merged, hist, gpu_spec, ev)
        items_eval.append({"id": tid, "name": merged["name"], "category": merged.get("category", "single_2d"), "trajectory": traj, **ev})

    statuses = [it["status"] for it in items_eval]
    has_unsubmitted_active = bool(missing_active)
    has_queued_remaining = any(str((matrix.get(f"{tid}::{gpu_key}") or {}).get("status", "ACTIVE")) in ("QUEUED", "R0_PENDING") and tid not in submitted for tid in contract_targets)
    other_gpus_open = any(
        str(rec.get("gpu") or (mkey.split("::")[-1] if "::" in mkey else "")).lower() != gpu_key
        and str(rec.get("status", "ACTIVE")) not in ("LOCKED", "BLOCKED_EXTERNAL")
        for mkey, rec in matrix.items() if isinstance(rec, dict)
    )
    if "FLOOR_INVALIDATED" in statuses:
        verdict, exit_code = "FLOOR_INVALIDATED", 4
    elif items_eval and all(s in CLEARED_STATUSES for s in statuses) and not has_queued_remaining and not has_unsubmitted_active:
        if other_gpus_open:
            verdict, exit_code = "GPU_CLEARED_WINDOW_OPEN", 2
        elif state_doc is not None and bool(state_doc.get("required_s3_gates") or window_cfg.get("required_s3_gates")):
            verdict, exit_code = "S2_CLEARED_PENDING_S3", 2
        else:
            verdict, exit_code = "ALLOW_STOP", 0
    else:
        verdict, exit_code = "CONTINUE_NEXT_ROUND", 2

    out_dir.mkdir(parents=True, exist_ok=True)
    if partial and submitted:
        slug = "__".join(sorted(tid for tid in submitted if tid in contract_targets))[:64] or "partial"
        summary_path = out_dir / f"{gpu_key}_r{round_idx}_{slug}_summary.json"
    else:
        summary_path = out_dir / f"{gpu_key}_r{round_idx}_summary.json"
    summary: dict[str, Any] = {
        "exit_code": exit_code, "verdict": verdict, "gpu": gpu_key, "round": round_idx,
        "window_tag": window_tag, "input_path": str(Path(input_path).resolve()),
        "partial": bool(partial),
        "cleared": sum(1 for s in statuses if s in CLEARED_STATUSES),
        "total_evaluated": len(items_eval), "total_scoped": len(contract_targets),
        "artifacts": {"summary_json": str(summary_path)}, "items": items_eval, "summary_path": str(summary_path),
    }
    if missing_active:
        summary["unsubmitted_active_targets"] = missing_active
    if ledger_warnings:
        summary["warnings"] = ledger_warnings
    atomic_write_text(summary_path, json.dumps(summary, indent=2) + "\n")
    return summary
