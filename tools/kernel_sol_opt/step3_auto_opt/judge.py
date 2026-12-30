# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Fail-closed 2D+3D Roofline Judge (1 Intercept + 3 Exits)."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

from tools.kernel_sol_opt.step3_auto_opt._judge_checks import (
    _apply_hard_stop_cap,
    _budget_or_continue,
    _check_hard_gates,
    _collect_hygiene_blockers,
    _compute_history_stalled,
    _compute_unfused_and_fusion_flag,
    _derive_ai_tf,
    _evaluate_buckets,
    _finalize_done_wall,
    _load_verified_dead_ends,
    _r0_practical_sol,
    _r0_ratio,
    _read_ci,
    _validate_oss_sota,
    _verify_benchmark_receipt,
    _verify_judge_signoff,
)
from tools.kernel_sol_opt.step4_merge.gate import extract_profiler_evidence as _extract_profiler_evidence, is_valid_audit_text as _is_valid_audit_text
from tools.kernel_sol_opt.config import CLEARED_STATUSES, atomic_write_text
from tools.kernel_sol_opt.sol import GPU_ALIASES, compute_item_sol, load_gpu_specs, resolve_gpu_spec, scale_theo_to_practical

_CONTRACT_LOCKED_KEYS = (
    "category", "op_subtype", "precision", "track", "l2_regime", "priority", "e2e_share",
    "budget_accept_rounds", "comm_mode", "small_m_latency", "small_m_floor_us", "t_floor_empirical_us",
    "latency_floor_class", "sota_exempt_reason", "layer", "base_class", "sota_required",
    "sota_require_provenance", "require_unfused_accounting", "require_benchmark_receipt",
    "require_strict_hygiene", "min_ci_pairs", "phase", "depends_targets", "fusion_state",
    "selection_tier", "oss_role", "direction", "recommended_file", "collective_op", "world_size",
    "physical_sol_practical_pct", "trigger_action", "e2e_share_source",
    "max_total_attempts", "max_consecutive_failures", "wall_clock_sec",
)


@dataclass(frozen=True)
class _EvalContext:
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
    e2e_gain_floor_pct: float
    screen: bool
    stepping_blocked: bool
    fusion_audit_required: bool
    missing_unfused_acct: bool
    wall_finalizer: Any


def _finalize_clear_gate(prefix: str, done_status: str, done_reason: str, missing_prof: str, ctx: _EvalContext) -> dict[str, Any]:
    if ctx.screen or ctx.stepping_blocked:
        tag = "screen mode" if ctx.screen else "stepping-stone regression vs baseline/prev"
        return _apply_hard_stop_cap({"status": "OPEN", "reason": f"{prefix}, held in OPEN ({tag}; run full verified round to lock).", **ctx.common_meta}, ctx.item, ctx.thresholds, is_failure=(not bool(ctx.common_meta.get("route_accepted"))))
    if ctx.hygiene_blockers:
        return _apply_hard_stop_cap({"status": "OPEN", "reason": f"{prefix}, blocked by strict hygiene: {'; '.join(ctx.hygiene_blockers)}.", **ctx.common_meta}, ctx.item, ctx.thresholds, is_failure=True)
    if ctx.req_receipt and not ctx.receipt_ok:
        return _apply_hard_stop_cap({"status": "OPEN", "reason": f"{prefix}, blocked by require_benchmark_receipt ({ctx.receipt_detail}).", **ctx.common_meta}, ctx.item, ctx.thresholds, is_failure=True)
    return {"status": done_status, "reason": done_reason, **ctx.common_meta} if ctx.has_prof else _apply_hard_stop_cap({"status": "PROFILE_DEEP_DIVE", "reason": missing_prof, **ctx.common_meta}, ctx.item, ctx.thresholds, is_failure=True)


def _evaluate_comm_3d(ctx: _EvalContext, ratio_prac: float | None) -> dict[str, Any]:
    if ratio_prac is None:
        return {"status": "OPEN", "reason": "3D overlap not measured yet; run multi-GPU bench + nsys.", **ctx.common_meta}
    item = ctx.item
    if str(item.get("trigger_action") or "").strip().lower() == "verify_new_shapes_only":
        return _finalize_clear_gate(
            f"Shared 3D base shape verification passed (overlap {ratio_prac:.3f}x)",
            "DONE_SOL",
            f"Shared 3D base verified on new shapes without re-tuning (overlap {ratio_prac:.3f}x, Profiler[{ctx.prof_tool}]).",
            "Shared 3D base verification passed, missing verified nsys/ncu artifact.",
            ctx,
        )
    comm_mode = str(item.get("comm_mode", "ce_sharp")).lower()
    ch = ctx.thresholds.get("comm_hybrid", {})
    target_r = float(ch.get("max_ratio_sm_only", 1.05) if comm_mode == "sm_only" else ch.get("max_ratio_ce_sharp", 1.03))
    max_tax = float(ctx.thresholds.get("sota_max_ratio_fwd", 1.05)) if ctx.track == "forward_0ulp" else float(ctx.thresholds.get("sota_max_ratio_bwd", 1.00))
    sota_req = bool(item.get("sota_required", False))
    oss_ok = False if ctx.sota_invalid else (((not sota_req) or ctx.sota_exempt_valid) if ctx.oss_ratio is None else float(ctx.oss_ratio) <= max_tax)

    if ratio_prac <= target_r:
        if ctx.strict and float(item.get("t_local_us") or 0.0) > 0.0:
            has_raw = any(float(item.get(k, 0.0) or 0.0) > 0.0 for k in ("flops", "simt_flops", "sfu_ops", "bytes_fused", "bytes"))
            has_bound = bool((b2 := str(item.get("bound_2d_target_id") or "").strip()) and ctx.known_target_ids and b2 in ctx.known_target_ids)
            rcpt = str(item.get("local_receipt_path") or item.get("benchmark_receipt_path") or "").strip()
            has_rcpt = bool(float(item.get("t_local_theo_us") or 0.0) > 0.0 and rcpt and Path(rcpt).is_file() and Path(rcpt).stat().st_size > 0)
            if not (has_raw or has_bound or has_rcpt):
                return _apply_hard_stop_cap({"status": "OPEN", "reason": f"3D overlap {ratio_prac:.3f}x <= {target_r:.2f}x, blocked: t_local_us requires local floor provenance.", **ctx.common_meta}, item, ctx.thresholds, is_failure=True)
        if sota_req and not ctx.sota_exempt_valid and not oss_ok:
            return _apply_hard_stop_cap({"status": "OPEN", "reason": f"3D overlap {ratio_prac:.3f}x <= {target_r:.2f}x, blocked by OSS SOTA ({ctx.oss_ratio} vs {max_tax:.2f}x).", **ctx.common_meta}, item, ctx.thresholds, is_failure=True)
        return _finalize_clear_gate(f"3D overlap {ratio_prac:.3f}x <= {target_r:.2f}x", "DONE_SOL", f"3D overlap {ratio_prac:.3f}x <= {target_r:.2f}x ({comm_mode}) with Profiler[{ctx.prof_tool}] verified.", f"3D overlap {ratio_prac:.3f}x <= {target_r:.2f}x, missing verified nsys/ncu artifact.", ctx)
    if ctx.stalled and ctx.has_prof and ctx.has_judge and not ctx.screen and not ctx.stepping_blocked:
        return ctx.wall_finalizer(f"3D physical wall signed ({len(ctx.distinct_hyps)} distinct hypotheses < {ctx.wall_delta:.2f}%, Profiler[{ctx.prof_tool}]).")
    return _budget_or_continue(item, ctx.priority, ctx.has_prof, ctx.prof_tool, f"3D overlap {ratio_prac:.2f}x > {target_r:.2f}x", ctx.common_meta, oss_ok=oss_ok, req_receipt=ctx.req_receipt, receipt_ok=ctx.receipt_ok, fusion_audit_required=ctx.fusion_audit_required, missing_unfused_acct=ctx.missing_unfused_acct, hygiene_blockers=ctx.hygiene_blockers, thresholds=ctx.thresholds, screen=ctx.screen, stepping_blocked=ctx.stepping_blocked)


def _evaluate_2d(ctx: _EvalContext, computed: dict[str, Any], bucket_summaries: list[dict[str, Any]], sol_prac: float, sol_theo: float, lat_cur: float, t_floor_us: float, knee_roof_us: float) -> dict[str, Any]:
    item = ctx.item
    if str(item.get("trigger_action") or "").strip().lower() == "verify_new_shapes_only":
        return _finalize_clear_gate(
            f"Shared base shape verification passed (speedup={ctx.common_meta['speedup']:.3f}x, SOL {sol_prac:.1f}%)",
            "DONE_SOL",
            f"Shared base verified on new model shapes without re-tuning (SOL {sol_prac:.1f}%, Profiler[{ctx.prof_tool}]).",
            "Shared base shape verification passed, missing verified ncu artifact.",
            ctx,
        )
    phys_line = float(item.get("physical_sol_practical_pct", ctx.thresholds.get("physical_sol_practical_pct", 90.0)))
    lat_max_r = float(ctx.thresholds.get("small_m_latency_max_ratio", 1.15))
    max_tax = float(ctx.thresholds.get("sota_max_ratio_fwd", 1.05)) if ctx.track == "forward_0ulp" else float(ctx.thresholds.get("sota_max_ratio_bwd", 1.00))
    sota_req = bool(item.get("sota_required", False))
    oss_ok = False if ctx.sota_invalid else (((not sota_req) or ctx.sota_exempt_valid) if ctx.oss_ratio is None else float(ctx.oss_ratio) <= max_tax)

    all_small = all(b.get("bottleneck_engine") == "launch" or (b.get("sol_practical_pct") is not None and 0.0 < float(b.get("lat_cur_us", 0.0) or 0.0) <= knee_roof_us * lat_max_r) for b in bucket_summaries) if bucket_summaries else True
    auto_small = bool(computed.get("below_small_m_knee")) and computed.get("t_sol_prac_us") is not None and float(computed["t_sol_prac_us"]) <= knee_roof_us
    if (item.get("small_m_latency", False) or auto_small) and all_small:
        eff_floor = max(t_floor_us, float(computed.get("t_sol_prac_us") or 0.0))
        if lat_cur > 0 and lat_cur <= eff_floor * lat_max_r and oss_ok:
            return _finalize_clear_gate(f"Small-M {lat_cur:.2f} us <= {lat_max_r:.2f}x floor", "DONE_LATENCY_FLOOR", f"Small-M {lat_cur:.2f} us <= {lat_max_r:.2f}x floor ({eff_floor:.1f} us) with Profiler[{ctx.prof_tool}].", "Small-M within latency floor, missing verified ncu artifact.", ctx)
        if ctx.stalled and ctx.has_prof and ctx.has_judge and not ctx.screen and not ctx.stepping_blocked:
            return ctx.wall_finalizer(f"Small-M latency wall signed ({len(ctx.distinct_hyps)} distinct hypotheses < {ctx.wall_delta:.2f}%).") if oss_ok else _apply_hard_stop_cap({"status": "OPEN", "reason": "Small-M latency wall blocked: missing required oss_sota.", **ctx.common_meta}, item, ctx.thresholds, is_failure=True)
        return _budget_or_continue(item, ctx.priority, ctx.has_prof, ctx.prof_tool, f"Small-M {lat_cur:.1f} us > {lat_max_r:.2f}x floor ({eff_floor:.1f} us)", ctx.common_meta, oss_ok=oss_ok, req_receipt=ctx.req_receipt, receipt_ok=ctx.receipt_ok, fusion_audit_required=ctx.fusion_audit_required, missing_unfused_acct=ctx.missing_unfused_acct, hygiene_blockers=ctx.hygiene_blockers, thresholds=ctx.thresholds, screen=ctx.screen, stepping_blocked=ctx.stepping_blocked)

    if sol_prac >= phys_line and oss_ok:
        return _finalize_clear_gate(f"Practical SOL {sol_prac:.1f}% >= {phys_line:.0f}%", "DONE_SOL", f"Practical SOL {sol_prac:.1f}% >= {phys_line:.0f}% (theo {sol_theo:.1f}%) with Profiler[{ctx.prof_tool}] verified.", f"Practical SOL {sol_prac:.1f}% >= {phys_line:.0f}%, missing verified ncu artifact.", ctx)
    # Trace-grounded E2E headroom early stop (never enabled on static heuristic e2e_share or missing unfused accounting)
    if str(item.get("e2e_share_source") or "").strip().lower() == "trace" and oss_ok and not ctx.fusion_audit_required and not ctx.missing_unfused_acct:
        rem_e2e_pct = float(ctx.common_meta.get("e2e_share", 0.1)) * max(0.0, phys_line - sol_prac)
        if rem_e2e_pct < ctx.e2e_gain_floor_pct:
            return _finalize_clear_gate(f"Remaining trace E2E headroom {rem_e2e_pct:.3f}% < {ctx.e2e_gain_floor_pct:.2f}%", "DONE_HEADROOM", f"Trace-grounded E2E headroom {rem_e2e_pct:.3f}% < {ctx.e2e_gain_floor_pct:.2f}% with Profiler[{ctx.prof_tool}].", "Trace E2E headroom below floor, missing verified ncu artifact.", ctx)
    if ctx.stalled and ctx.has_prof and ctx.has_judge and not ctx.screen and not ctx.stepping_blocked:
        return ctx.wall_finalizer(f"Physical wall signed (practical {sol_prac:.1f}%, {len(ctx.distinct_hyps)} distinct hypotheses < {ctx.wall_delta:.2f}%).")
    extra = "" if oss_ok else (f" & invalid SOTA ({'; '.join(ctx.sota_warns)})" if ctx.sota_invalid else (f" & slower than SOTA ({ctx.oss_ratio} > {max_tax:.2f}x)" if ctx.oss_ratio is not None else " & missing required ratio_vs_oss_sota"))
    return _budget_or_continue(item, ctx.priority, ctx.has_prof, ctx.prof_tool, f"Practical SOL {sol_prac:.1f}%, {max(0.0, phys_line - sol_prac):.1f}% below {phys_line:.0f}% roof{extra}", ctx.common_meta, oss_ok=oss_ok, req_receipt=ctx.req_receipt, receipt_ok=ctx.receipt_ok, fusion_audit_required=ctx.fusion_audit_required, missing_unfused_acct=ctx.missing_unfused_acct, hygiene_blockers=ctx.hygiene_blockers, thresholds=ctx.thresholds, screen=ctx.screen, stepping_blocked=ctx.stepping_blocked)


def evaluate_item(
    item: dict[str, Any], gpu_spec: dict[str, Any], thresholds: dict[str, Any], item_history: list[dict[str, Any]],
    dead_ends: list[dict[str, Any]], dead_ends_skipped: list[dict[str, str]] | None = None,
    e2e_gain_floor_pct: float = 0.3, strict: bool = True, allow_self_reported: bool = False,
    has_ledger: bool = False, gpu_key: str = "", known_target_ids: set[str] | None = None, worker_session_id: str | None = None,
    screen: bool = False,
) -> dict[str, Any]:
    cat, track = str(item.get("category", "single_2d")), str(item.get("track", "forward_0ulp"))
    priority, e2e_share, floor_rev = str(item.get("priority", "P1")).upper(), max(1e-4, float(item.get("e2e_share", 0.1))), int(item.get("floor_revision", 1))
    if str(item.get("base_class", "")).lower() == "small_ref":
        return {"status": "OPEN", "reason": "base_class='small_ref' targets are 0-ULP reference only.", "speedup": 1.0, "floor_revision": floor_rev}

    lat_base, lat_cur = float(item.get("lat_base_us", 0.0)), float(item.get("lat_cur_us", 0.0))
    speedup = (lat_base / lat_cur) if (lat_base > 0 and lat_cur > 0) else float(item.get("speedup", 1.0))
    base_lo, base_hi = _read_ci(item.get("vs_base_ci"), item.get("ci_lo"), item.get("ci_hi"))
    prev_lo, prev_hi = _read_ci(item.get("vs_prev_ci"), item.get("prev_ci_lo"), item.get("prev_ci_hi"))
    if item.get("blocked_external") and not (strict and has_ledger) and len(bev := str(item.get("blocker_evidence") or "").strip()) >= 16:
        return {"status": "BLOCKED_EXTERNAL", "reason": f"Verified external blocker: {bev}", "speedup": speedup, "floor_revision": floor_rev, "blocker_evidence": bev}

    computed = compute_item_sol(item, gpu_spec)
    t_floor_us = float(computed["t_floor_us"] or gpu_spec["latency_floor_us"]["simple"])
    b_sums, b_regs, b_srats, b_sinv, b_swarns = _evaluate_buckets(item, gpu_spec, thresholds)

    if cat == "comm_3d":
        r_raw = computed["ratio_vs_practical_overlap"]
        ratio_prac = float(r_raw) if r_raw is not None else (float(item["ratio_vs_practical_overlap"]) if item.get("ratio_vs_practical_overlap") is not None else (float(item["ratio_vs_ideal_overlap"]) if item.get("ratio_vs_ideal_overlap") is not None else None))
        rt_raw = computed["ratio_vs_theo_floor"]
        ratio_theo = float(rt_raw) if rt_raw is not None else (float(item["ratio_vs_theo_floor"]) if item.get("ratio_vs_theo_floor") is not None else None)
        sol_theo, sol_prac = None, None
    else:
        ratio_prac, ratio_theo = None, None
        if computed["sol_theo_pct"] is not None and computed["sol_practical_pct"] is not None:
            sol_theo, sol_prac = float(computed["sol_theo_pct"]), float(computed["sol_practical_pct"])
        elif not allow_self_reported:
            iid = str(item.get("id") or item.get("name") or "")
            return {"status": "OPEN", "reason": "MISSING_RAW_ACCOUNTING: 2D target requires raw flops & bytes_fused in strict mode.", "id": iid, "name": str(item.get("name") or iid), "category": cat, "speedup": round(speedup, 4), "lat_base_us": lat_base, "lat_cur_us": lat_cur, "priority": priority, "e2e_share": e2e_share}
        else:
            sol_theo = float(item.get("sol_theo_pct", item.get("sol_cur_pct", 0.0)))
            sol_prac = float(item["sol_practical_pct"]) if item.get("sol_practical_pct") is not None else scale_theo_to_practical(item, gpu_spec, sol_theo)

    ai_v, tf_v = _derive_ai_tf(item)
    oss_ratio, sota_meta, sota_warns, sota_invalid = _validate_oss_sota(item, lat_base, lat_cur)
    acct_warns = [str(computed["l2_resident_warning"])] if computed.get("l2_resident_warning") else []
    knee_us = float(thresholds.get("small_m_knee_roof_us", 10.0))
    if cat != "comm_3d" and bool(computed.get("below_small_m_knee")) and computed.get("t_sol_prac_us") is not None and float(computed["t_sol_prac_us"]) <= knee_us:
        acct_warns.append(f"Working set below small-M knee (t_sol={float(computed['t_sol_prac_us']):.2f}us <= {knee_us:.1f}us)")
    if b_sums:
        if bp := [float(b["sol_practical_pct"]) for b in b_sums if b.get("sol_practical_pct") is not None]:
            sol_prac = min(bp) if sol_prac is None else min(sol_prac, min(bp))
        if bt := [float(b["sol_theo_pct"]) for b in b_sums if b.get("sol_theo_pct") is not None]:
            sol_theo = max(bt) if sol_theo is None else max(sol_theo, max(bt))
        if cat == "comm_3d":
            if brp := [float(b["ratio_vs_practical_overlap"]) for b in b_sums if b.get("ratio_vs_practical_overlap") is not None]:
                ratio_prac = max(brp) if ratio_prac is None else max(ratio_prac, max(brp))
            if brt := [float(b["ratio_vs_theo_floor"]) for b in b_sums if b.get("ratio_vs_theo_floor") is not None]:
                ratio_theo = min(brt) if ratio_theo is None else min(ratio_theo, min(brt))
    if b_srats and (oss_ratio is None or max(b_srats) > float(oss_ratio)):
        oss_ratio = max(b_srats)
        sota_meta["ratio_vs_oss_sota"] = round(float(oss_ratio), 4)
    sota_invalid = sota_invalid or b_sinv
    sota_warns.extend(b_swarns)

    achieved_pct = (100.0 / float(ratio_prac)) if (cat == "comm_3d" and ratio_prac and float(ratio_prac) > 0) else sol_prac
    eff_u, eff_g, fa_req = _compute_unfused_and_fusion_flag(item, cat, computed, b_sums, item_history, gpu_spec, thresholds, floor_rev, achieved_pct, acct_warns)
    req_unfused = bool(item.get("require_unfused_accounting", False))

    is_r0 = int(item.get("_round", 1) or 0) == 0 or bool(item.get("is_baseline", False))
    prior_best = float(item.get("_best_speedup", 1.0) or 1.0)
    prior_ratio = item.get("_best_ratio") if item.get("_best_ratio") is not None else _r0_ratio(item, gpu_spec)
    improved = False if is_r0 else (
        (ratio_prac is not None and (float(ratio_prac) < float(prior_ratio) * 0.999 if prior_ratio is not None else speedup > 1.001))
        if cat == "comm_3d"
        else (speedup > prior_best * 1.001 and (prev_hi is None or prev_hi >= 1.0) and (base_hi is None or base_hi >= 1.0))
    )
    allow_step = bool(screen or item.get("stepping_stone") or item.get("parent_round_id") is not None)
    step_blocked = bool(allow_step and (bool(b_regs) or (base_hi is not None and base_hi < 0.99) or (prev_hi is not None and prev_hi < 0.99) or speedup < 0.99))
    route_acc = bool(item.get("route_accepted", False)) if allow_self_reported else bool(improved and not screen and not step_blocked)

    common_meta: dict[str, Any] = {
        "speedup": round(speedup, 4), "lat_base_us": lat_base, "lat_cur_us": lat_cur, "ai": ai_v, "tf": tf_v,
        "sol_theo_pct": round(sol_theo, 2) if sol_theo is not None else None,
        "sol_practical_pct": round(sol_prac, 2) if sol_prac is not None else None,
        "unfused_sol_pct": round(float(eff_u), 2) if eff_u is not None else None,
        "fusion_gap_pct": round(float(eff_g), 2) if eff_g is not None else None,
        "bottleneck_engine": computed.get("bottleneck_engine"), "dram_traffic_ratio": computed.get("dram_traffic_ratio"),
        "l2_regime": computed.get("l2_regime"), "below_small_m_knee": bool(computed.get("below_small_m_knee", False)),
        "fusion_audit_required": fa_req, "fusion_audit_verified": None, "fusion_audit_status": "required_pending" if fa_req else "exempt",
        "ratio_vs_practical_overlap": round(ratio_prac, 4) if ratio_prac is not None else None,
        "ratio_vs_theo_floor": round(ratio_theo, 4) if ratio_theo is not None else None,
        "vs_base_ci": {"lo": base_lo, "hi": base_hi} if (base_lo is not None or base_hi is not None) else None,
        "vs_prev_ci": {"lo": prev_lo, "hi": prev_hi} if (prev_lo is not None or prev_hi is not None) else None,
        "saved_memory_delta_bytes": (float(item["saved_memory_bytes"]) - float(item["base_saved_memory_bytes"])) if (item.get("saved_memory_bytes") is not None and item.get("base_saved_memory_bytes") is not None) else None,
        "floor_revision": floor_rev, "hypothesis_id": item.get("hypothesis_id"), "route_accepted": route_acc,
        "parent_round_id": item.get("parent_round_id"), "commit_sha": item.get("commit_sha"), "screen": bool(screen),
        "stepping_blocked": step_blocked,
        "selection_tier": item.get("selection_tier"), "oss_role": item.get("oss_role"),
        "direction": item.get("direction") or ("bwd" if track == "backward_tol" else "fwd"),
        "requires_0ulp_rewrite": bool(str(item.get("oss_role") or "").lower() == "reference" and track == "forward_0ulp"),
        "trigger_action": item.get("trigger_action"), "priority": priority, "e2e_share": e2e_share, **sota_meta,
    }
    if sota_warns:
        common_meta["sota_warnings"] = sota_warns
    if acct_warns:
        common_meta["accounting_warnings"] = acct_warns

    hard_fail, peak_r, saved_r, plus1_r = _check_hard_gates(item, cat, computed, b_sums, b_regs, sol_theo, ratio_theo, speedup, base_hi, prev_hi, lat_cur, thresholds, common_meta, allow_stepping_stone=allow_step)
    if hard_fail is not None:
        if hard_fail.get("status") == "REGRESSION":
            hard_fail["route_accepted"] = False
            return _apply_hard_stop_cap(hard_fail, item, thresholds, is_failure=True)
        return hard_fail

    req_rcpt, req_hyg = bool(item.get("require_benchmark_receipt", False)), bool(item.get("require_strict_hygiene", False))
    rcpt_ok, rcpt_sha, rcpt_det, rcpt_doc = _verify_benchmark_receipt(item, strict=strict, gpu_key=gpu_key, target_id=str(item.get("id") or item.get("name") or ""), require_strict_hygiene=req_hyg)
    if rcpt_sha:
        common_meta["benchmark_receipt_sha"] = rcpt_sha
    if req_rcpt:
        common_meta["benchmark_receipt_status"] = "verified" if rcpt_ok else f"missing:{rcpt_det}"

    rd = rcpt_doc if isinstance(rcpt_doc, dict) else {}
    z_flag = item["zero_ulp"] if item.get("zero_ulp") is not None else rd.get("zero_ulp")
    d_bits = item["diff_bits"] if item.get("diff_bits") is not None else rd.get("diff_bits")
    if track == "forward_0ulp" and (z_flag is False or (d_bits is not None and int(d_bits) != 0)):
        return _apply_hard_stop_cap({"status": "REGRESSION", "reason": f"ZERO_ULP_VIOLATION: diff_bits={d_bits}, zero_ulp={z_flag}.", **common_meta, "route_accepted": False}, item, thresholds, is_failure=True)
    z_ok = bool(z_flag is True or (d_bits is not None and int(d_bits) == 0))
    common_meta["zero_ulp_verified"] = z_ok if track == "forward_0ulp" else None

    bwd_flag = next((v for v in (item.get("bwd_tol"), item.get("backward_tol_ok"), rd.get("bwd_tol"), rd.get("backward_tol_ok")) if v is not None), None)
    cos_val = item["cosine"] if item.get("cosine") is not None else rd.get("cosine")
    min_cos = float(thresholds.get("backward_min_cosine", 0.9999))
    if track == "backward_tol" and (bwd_flag is False or (cos_val is not None and float(cos_val) < min_cos)):
        return _apply_hard_stop_cap({"status": "REGRESSION", "reason": f"BACKWARD_TOL_VIOLATION: bwd_tol={bwd_flag}, cosine={cos_val} < {min_cos}.", **common_meta, "route_accepted": False}, item, thresholds, is_failure=True)
    bwd_ok = bool(bwd_flag is True or (cos_val is not None and float(cos_val) >= min_cos))
    common_meta["bwd_tol_verified"] = bwd_ok if track == "backward_tol" else None

    hyg = _collect_hygiene_blockers(item, cat, track, strict, req_hyg, z_ok, bwd_ok, peak_r, saved_r, plus1_r, prev_hi, thresholds)
    if hyg:
        common_meta["hygiene_blockers"] = hyg

    has_prof, prof_tool, _, prof_sha = _extract_profiler_evidence(item, strict=strict)
    has_judge, judge_sha, judge_doc = _verify_judge_signoff(item, strict=strict, gpu_key=gpu_key, floor_rev=floor_rev, worker_session_id=worker_session_id, prof_sha=prof_sha, require_strict_hygiene=req_hyg)
    wall_delta = min(float(thresholds.get("wall_max_gain_cap_pct", 3.0)), max(float(thresholds.get("wall_base_gain_floor_pct", 1.5)), e2e_gain_floor_pct / e2e_share))
    stalled, d_hyps = _compute_history_stalled(item, item_history, dead_ends, wall_delta_pct=wall_delta, min_distinct_hyps=int(thresholds.get("wall_min_distinct_hypotheses", 2)), allow_self_reported=allow_self_reported, strict=strict, thresholds=thresholds)
    common_meta.update({"profiler_artifact_sha": prof_sha, "judge_signoff_sha": judge_sha, "distinct_hypotheses": d_hyps, "wall_delta_pct": round(wall_delta, 2)})
    if dead_ends_skipped:
        common_meta["dead_ends_skipped"] = dead_ends_skipped

    miss_unfused = bool(req_unfused and cat in ("multi_serial", "onchip_coupled") and eff_u is None)
    sota_exempt = _is_valid_audit_text(item.get("sota_exempt_reason")) and (
        track != "forward_0ulp" or sota_meta.get("oss_sota_0ulp") is not True
    )
    max_tax_eff = float(thresholds.get("sota_max_ratio_fwd", 1.05)) if track == "forward_0ulp" else float(thresholds.get("sota_max_ratio_bwd", 1.00))
    sota_req_eff = bool(item.get("sota_required", False))
    common_meta["oss_sota_ok"] = False if sota_invalid else (((not sota_req_eff) or sota_exempt) if oss_ratio is None else float(oss_ratio) <= max_tax_eff)
    ctx = _EvalContext(
        item=item, track=track, priority=priority, thresholds=thresholds, common_meta=common_meta, strict=strict,
        known_target_ids=known_target_ids, oss_ratio=oss_ratio, sota_invalid=sota_invalid, sota_warns=sota_warns,
        sota_exempt_valid=sota_exempt, hygiene_blockers=hyg, req_receipt=req_rcpt, receipt_ok=rcpt_ok,
        receipt_detail=rcpt_det, has_prof=has_prof, prof_tool=prof_tool, stalled=stalled, has_judge=has_judge,
        distinct_hyps=d_hyps, wall_delta=wall_delta, e2e_gain_floor_pct=e2e_gain_floor_pct, screen=screen,
        stepping_blocked=step_blocked, fusion_audit_required=fa_req, missing_unfused_acct=miss_unfused,
        wall_finalizer=lambda r: _finalize_done_wall(
            r, item, cat, track, common_meta, hygiene_blockers=hyg, req_receipt=req_rcpt, receipt_ok=rcpt_ok,
            receipt_detail=rcpt_det, sota_exempt_valid=sota_exempt, sota_invalid=sota_invalid, sota_warns=sota_warns,
            oss_ratio=oss_ratio, require_unfused_acct=req_unfused, eff_unfused_pct=eff_u, eff_fusion_gap=eff_g,
            achieved_pct=achieved_pct, fusion_audit_required=fa_req, judge_doc=judge_doc, dead_ends=dead_ends,
            strict=strict, known_target_ids=known_target_ids, thresholds=thresholds,
        ),
    )
    if cat == "comm_3d":
        return _evaluate_comm_3d(ctx, ratio_prac)
    assert sol_prac is not None and sol_theo is not None
    return _evaluate_2d(ctx, computed, b_sums, sol_prac, sol_theo, lat_cur, t_floor_us, knee_us)


def _merge_contract_authoritative(raw_sub: dict[str, Any], tcfg_item: dict[str, Any], window_cfg: dict[str, Any]) -> dict[str, Any]:
    out = dict(raw_sub)
    if raw_sub.get("l2_regime") is not None:
        out["submitted_l2_regime"] = str(raw_sub["l2_regime"]).strip().lower()
    for ck in _CONTRACT_LOCKED_KEYS:
        out.pop(ck, None)
        if ck in tcfg_item:
            out[ck] = tcfg_item[ck]
    out.setdefault("category", "single_2d")
    max_l = max(1, int(tcfg_item.get("num_launches", 1) or 1))
    if raw_sub.get("num_launches") is not None:
        out["num_launches"] = max(1, min(int(raw_sub["num_launches"]), max_l))
    elif "num_launches" in tcfg_item:
        out["num_launches"] = max_l
    for wk in ("require_unfused_accounting", "sota_required", "sota_require_provenance", "require_benchmark_receipt", "require_strict_hygiene"):
        if wk not in tcfg_item and window_cfg.get(wk):
            out[wk] = bool(window_cfg[wk])
    return out


def _build_trajectory(merged: dict[str, Any], hist: list[dict[str, Any]], gpu_spec: dict[str, Any], ev: dict[str, Any]) -> list[dict[str, Any]]:
    traj: list[dict[str, Any]] = []
    if merged.get("category") == "comm_3d":
        if (r0 := _r0_ratio(merged, gpu_spec)) is not None:
            traj.append({"label": "R0", "ratio": r0})
        ev["ratio_base"] = r0
        for idx, h in enumerate(hist, start=1):
            rr = compute_item_sol(h, gpu_spec)["ratio_vs_practical_overlap"] or h.get("ratio_vs_practical_overlap") or h.get("ratio_vs_ideal_overlap")
            if rr is not None:
                pt: dict[str, Any] = {"label": f"R{idx}", "ratio": round(float(rr), 4)}
                if h.get("hypothesis_id"):
                    pt["hypothesis_id"] = str(h["hypothesis_id"])
                if h.get("lat_cur_us"):
                    pt["lat_cur_us"] = round(float(h["lat_cur_us"]), 3)
                traj.append(pt)
        return traj
    r0_s, r0_lat = _r0_practical_sol(merged, gpu_spec), float(merged.get("lat_base_us", 0.0) or 0.0)
    r0_ai, r0_tf = _derive_ai_tf(merged, lat_override_us=r0_lat if r0_lat > 0 else None)
    if r0_s is not None:
        traj.append({"label": "R0", "sol_practical_pct": r0_s, "ai": r0_ai, "tf": r0_tf, **({"lat_cur_us": round(r0_lat, 3)} if r0_lat > 0 else {})})
    for idx, h in enumerate(hist, start=1):
        c = compute_item_sol(h, gpu_spec)
        sp = c["sol_practical_pct"] if c["sol_practical_pct"] is not None else (h.get("sol_practical_pct") if h.get("sol_practical_pct") is not None else (scale_theo_to_practical(merged, gpu_spec, float(h["sol_theo_pct"])) if h.get("sol_theo_pct") is not None else None))
        if sp is not None:
            hai, htf = _derive_ai_tf(h)
            pt = {"label": f"R{idx}", "sol_practical_pct": round(float(sp), 2), "ai": hai if hai is not None else r0_ai, "tf": htf}
            if h.get("hypothesis_id"):
                pt["hypothesis_id"] = str(h["hypothesis_id"])
            if h.get("lat_cur_us"):
                pt["lat_cur_us"] = round(float(h["lat_cur_us"]), 3)
            traj.append(pt)
    return traj


def judge_round(
    round_doc: dict[str, Any], input_path: Path | str, window_cfg: dict[str, Any], out_dir: Path,
    state_doc: dict[str, Any] | None = None, specs_overlay: Path | str | None = None, dead_ends_path: Path | None = None,
    strict: bool = True, all_contract_2d_ids: set[str] | None = None, worker_session_id: str | None = None, partial: bool = False,
    screen: bool = False,
) -> dict[str, Any]:
    specs = load_gpu_specs(overlay_path=specs_overlay)
    raw_gpu = round_doc.get("gpu")
    if not raw_gpu:
        ig = {str(it.get("gpu")).strip().lower() for it in round_doc.get("items", ()) if isinstance(it, dict) and str(it.get("gpu") or "").strip()}
        if len(ig) != 1:
            raise ValueError(f"Round input requires unambiguous top-level 'gpu' (found item gpus={sorted(ig)}).")
        raw_gpu = next(iter(ig))
    try:
        gpu_key, gpu_spec = resolve_gpu_spec(str(raw_gpu), specs["gpus"])
    except ValueError as exc:
        raise KeyError(str(exc)) from exc
    thresholds = specs["stopping_thresholds"]
    round_idx, wtag = int(round_doc.get("round", 1)), str(window_cfg["tag"])
    e2e_floor = float(window_cfg["e2e_gain_floor_pct"]) if window_cfg.get("e2e_gain_floor_pct") is not None else float(thresholds.get("e2e_gain_floor_pct", 0.3))

    contract = {
        str(t["id"]): dict(t) for t in window_cfg.get("targets", ())
        if gpu_key in [GPU_ALIASES.get(str(g).lower(), str(g).lower()) for g in (t.get("gpus") or window_cfg.get("gpus") or ())]
    }
    matrix = (state_doc or {}).get("target_matrix", {})
    hist_map: dict[tuple[str, int], list[dict[str, Any]]] = {}
    ledger_warns: list[str] = []
    for rec in (state_doc or {}).get("round_ledger", ()):
        ip = rec.get("input_path")
        if str(rec.get("gpu", "")).lower() != gpu_key or not ip or not Path(str(ip)).is_file():
            continue
        try:
            pdoc = json.loads(Path(str(ip)).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            ledger_warns.append(f"unreadable prior round input '{ip}': {exc}")
            continue
        if not isinstance(pdoc, dict):
            continue
        for pit in pdoc.get("items", ()):
            pid = str(pit.get("id") or pit.get("name"))
            frev = int(pit.get("floor_revision", pdoc.get("floor_revision", 1)))
            pc = _merge_contract_authoritative(pit, contract.get(pid, {}), window_cfg)
            pc["_round"] = int(pdoc.get("round", rec.get("round", 0)) or 0)
            hist_map.setdefault((pid, frev), []).append(pc)

    submitted = {str(it.get("id") or it.get("name")): dict(it) for it in round_doc.get("items", ())}
    if bad_sr := [tid for tid in submitted if tid in contract and str(contract[tid].get("base_class", "")).lower() == "small_ref"]:
        return {"exit_code": 3, "verdict": "REJECT_SMALL_REF_IN_S2", "gpu": gpu_key, "round": round_idx, "window_tag": wtag, "input_path": str(Path(input_path).resolve()), "invalid_targets": bad_sr, "hint": "small_ref targets must not enter S2 speed rounds.", "items": []}

    missing_active = [tid for tid in contract if str((matrix.get(f"{tid}::{gpu_key}") or {}).get("status", "ACTIVE")) in ("ACTIVE", "REOPEN") and tid not in submitted]
    if (missing_active and not partial) or (partial and not any(tid in contract for tid in submitted)):
        return {"exit_code": 3, "verdict": "REJECT_INCOMPLETE_REPORT", "gpu": gpu_key, "round": round_idx, "window_tag": wtag, "input_path": str(Path(input_path).resolve()), "missing_targets": missing_active, "hint": "Include every ACTIVE/REOPEN target (or pass --partial with a valid target).", "items": []}

    items_eval: list[dict[str, Any]] = []
    has_ledger = state_doc is not None
    all_known_ids = set(all_contract_2d_ids or ()) | {str(t["id"]) for t in window_cfg.get("targets", ()) if str(t.get("category", "single_2d")) != "comm_3d"}
    for tid, tcfg in contract.items():
        mrec = matrix.get(f"{tid}::{gpu_key}") or {}
        mstat = str(mrec.get("status", "ACTIVE"))
        if tid not in submitted:
            if mstat in ("LOCKED", "BLOCKED_EXTERNAL", "TIMEOUT_STOP"):
                items_eval.append({
                    "id": tid, "name": str(tcfg.get("name") or tid), "category": str(tcfg.get("category", "single_2d")),
                    "status": mstat if mstat in ("BLOCKED_EXTERNAL", "TIMEOUT_STOP") else str(mrec.get("judge_status") or "DONE_SOL"),
                    "reason": str(mrec.get("blocker_evidence") or f"Inherited {mstat} target from durable state"),
                    "speedup": float(mrec.get("best_speedup", 1.0)), "sol_practical_pct": mrec.get("best_sol_practical_pct"),
                    "sol_theo_pct": mrec.get("best_sol_theo_pct"), "unfused_sol_pct": mrec.get("unfused_sol_pct"),
                    "fusion_gap_pct": mrec.get("fusion_gap_pct"), "bottleneck_engine": mrec.get("bottleneck_engine"),
                    "dram_traffic_ratio": mrec.get("dram_traffic_ratio"), "fusion_audit_status": mrec.get("fusion_audit_status"),
                    "ratio_vs_practical_overlap": mrec.get("best_ratio"), "floor_revision": int(mrec.get("floor_revision", 1)),
                    "inherited": True, "trajectory": mrec.get("trajectory", []),
                })
            continue
        merged = _merge_contract_authoritative(submitted[tid], tcfg, window_cfg)
        merged["id"], merged["name"] = tid, str(tcfg.get("name") or merged.get("name") or tid)
        merged["floor_revision"] = int(mrec["floor_revision"]) if mrec.get("floor_revision") is not None else int(submitted[tid].get("floor_revision", round_doc.get("floor_revision", 1)))
        if mrec.get("budget_accept_rounds") is not None:
            merged["budget_accept_rounds"] = int(mrec["budget_accept_rounds"])
        if mrec.get("max_total_attempts") is not None:
            merged["max_total_attempts"] = int(mrec["max_total_attempts"])
        merged["budget_used_rounds"] = int(mrec["budget_used_rounds"]) if mrec.get("budget_used_rounds") is not None else int(merged.get("budget_used_rounds", 0))
        merged["total_attempts"] = int(mrec.get("total_attempts", 0))
        merged["consecutive_failures"] = int(mrec.get("consecutive_failures", 0))
        merged["_best_speedup"] = float(mrec.get("best_speedup", 1.0) or 1.0)
        merged["_best_ratio"] = mrec.get("best_ratio")
        if mrec.get("started_at_ts"):
            merged["elapsed_sec"] = max(0.0, time.time() - float(mrec["started_at_ts"]))
        merged["_round"] = round_idx
        frev = int(merged["floor_revision"])
        hist = list(hist_map.get((tid, frev), ())) + [merged]
        des, des_skip = _load_verified_dead_ends(dead_ends_path, tid, gpu_key, frev, strict=strict)
        ev = evaluate_item(merged, gpu_spec, thresholds, item_history=hist, dead_ends=des, dead_ends_skipped=des_skip, e2e_gain_floor_pct=e2e_floor, strict=strict, allow_self_reported=(not has_ledger and not strict), has_ledger=has_ledger, gpu_key=gpu_key, known_target_ids=all_known_ids, worker_session_id=worker_session_id, screen=screen)
        items_eval.append({"id": tid, "name": merged["name"], "category": merged.get("category", "single_2d"), "trajectory": _build_trajectory(merged, hist, gpu_spec, ev), **ev})

    statuses = [it["status"] for it in items_eval]
    has_queued = any(str((matrix.get(f"{tid}::{gpu_key}") or {}).get("status", "ACTIVE")) in ("QUEUED", "R0_PENDING") and tid not in submitted for tid in contract)
    other_open = any(str(r.get("gpu") or (k.split("::")[-1] if "::" in k else "")).lower() != gpu_key and str(r.get("status", "ACTIVE")) not in ("LOCKED", "BLOCKED_EXTERNAL") for k, r in matrix.items() if isinstance(r, dict))
    if "FLOOR_INVALIDATED" in statuses:
        verdict, exit_code = "FLOOR_INVALIDATED", 4
    elif items_eval and all(s in CLEARED_STATUSES for s in statuses) and not has_queued and not missing_active:
        verdict, exit_code = ("GPU_CLEARED_WINDOW_OPEN", 2) if other_open else (("S2_CLEARED_PENDING_S3", 2) if (state_doc is not None and bool(state_doc.get("required_s3_gates") or window_cfg.get("required_s3_gates"))) else ("ALLOW_STOP", 0))
    else:
        verdict, exit_code = "CONTINUE_NEXT_ROUND", 2

    out_dir.mkdir(parents=True, exist_ok=True)
    slug = "__".join(sorted(tid for tid in submitted if tid in contract))[:64] if (partial and submitted) else ""
    spath = out_dir / (f"{gpu_key}_r{round_idx}_{slug}_summary.json" if slug else f"{gpu_key}_r{round_idx}_summary.json")
    summary: dict[str, Any] = {
        "exit_code": exit_code, "verdict": verdict, "gpu": gpu_key, "round": round_idx, "window_tag": wtag,
        "input_path": str(Path(input_path).resolve()), "partial": bool(partial),
        "cleared": sum(1 for s in statuses if s in CLEARED_STATUSES), "total_evaluated": len(items_eval),
        "total_scoped": len(contract), "artifacts": {"summary_json": str(spath)}, "items": items_eval, "summary_path": str(spath),
        **({"unsubmitted_active_targets": missing_active} if missing_active else {}),
        **({"warnings": ledger_warns} if ledger_warns else {}),
    }
    atomic_write_text(spath, json.dumps(summary, indent=2) + "\n")
    return summary
