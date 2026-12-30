# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Pure verification helpers for ``tools.kernel_sol_opt.judge`` (receipts, SOTA, hard gates, wall checks)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tools.kernel_sol_opt.step4_merge.gate import (
    extract_profiler_evidence as _extract_profiler_evidence,
    sha256_file,
    verify_fusion_audit as _verify_fusion_audit,
)
from tools.kernel_sol_opt.sol import compute_item_sol, scale_theo_to_practical

_FORBIDDEN_SOTA_LIBS = {"placeholder", "todo", "tbd", "none", "null", "r0", "baseline", "self", "repo", "internal", "old", "orig", "original"}


def _read_ci(ci_obj: Any, fallback_lo: Any = None, fallback_hi: Any = None) -> tuple[float | None, float | None]:
    if isinstance(ci_obj, dict):
        lo, hi = ci_obj.get("lo", ci_obj.get("ci_lo")), ci_obj.get("hi", ci_obj.get("ci_hi"))
        return (float(lo) if lo is not None else None, float(hi) if hi is not None else None)
    return (float(fallback_lo) if fallback_lo is not None else None, float(fallback_hi) if fallback_hi is not None else None)


def _verify_benchmark_receipt(
    item: dict[str, Any], strict: bool = True, gpu_key: str = "", target_id: str = "", require_strict_hygiene: bool = False,
) -> tuple[bool, str | None, str, dict[str, Any] | None]:
    if not (rpath := item.get("benchmark_receipt_path")):
        return (True, None, "non-strict override", None) if (not strict and item.get("benchmark_receipt_ok")) else (False, None, "missing benchmark_receipt_path", None)
    p = Path(str(rpath))
    if not p.is_file():
        return False, None, f"benchmark_receipt_path not found: {p}", None
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        return False, None, f"benchmark_receipt_path invalid JSON: {exc}", None
    if not isinstance(doc, dict) or not doc or doc.get("passed") is False:
        return False, None, "benchmark receipt invalid or passed=false", doc if isinstance(doc, dict) else None
    if gpu_key and (rg := str(doc.get("gpu") or "").strip().lower()) and rg != gpu_key.lower():
        return False, None, f"benchmark receipt gpu '{rg}' != '{gpu_key.lower()}'", doc
    if target_id and (rt := str(doc.get("target_id") or "").strip()) and rt != target_id:
        return False, None, f"benchmark receipt target_id '{rt}' != '{target_id}'", doc
    if strict and require_strict_hygiene and (not doc.get("manifest_sha256") or not (doc.get("git_head") or doc.get("source_sha256"))):
        return False, None, "strict hygiene requires manifest_sha256 and git_head/source_sha256 in benchmark receipt", doc
    return True, sha256_file(p), "verified", doc


def _verify_judge_signoff(
    item: dict[str, Any], strict: bool = True, gpu_key: str = "", floor_rev: int | None = None,
    worker_session_id: str | None = None, prof_sha: str | None = None, require_strict_hygiene: bool = False,
) -> tuple[bool, str | None, dict[str, Any] | None]:
    """Optional external signoff verifier: absent path defers to profiler-SHA evidence; provided path is strictly validated."""
    if not (sign_path := item.get("judge_signoff_path")):
        return True, None, None
    p = Path(str(sign_path))
    if not p.is_file():
        return False, None, None
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return False, None, None
    tid = str(item.get("id") or item.get("name"))
    signed = bool(doc.get("signed", False) or doc.get("approved", False))
    verdict = str(doc.get("verdict", "")).upper()
    raw_tid, raw_gpu = str(doc.get("target_id") or "").strip(), str(doc.get("gpu") or "").strip().lower()
    if (raw_tid and raw_tid != tid) or (strict and not raw_tid):
        return False, None, None
    if (raw_gpu and gpu_key and raw_gpu != gpu_key.lower()) or verdict not in ("DONE_WALL", "WALL") or not signed:
        return False, None, None
    if (raw_frev := doc.get("floor_revision")) is not None and floor_rev is not None:
        try:
            if int(raw_frev) != int(floor_rev):
                return False, None, None
        except (TypeError, ValueError):
            return False, None, None
    j_sid, w_sid = str(doc.get("judge_session_id") or "").strip(), str(worker_session_id or item.get("worker_session_id") or "").strip()
    if (j_sid and w_sid and j_sid == w_sid) or (strict and require_strict_hygiene and not j_sid):
        return False, None, None
    doc_psha = str(doc.get("profiler_artifact_sha") or "").strip().lower()
    if doc_psha and prof_sha and doc_psha != prof_sha.lower():
        return False, None, None
    return True, sha256_file(p), doc


def _load_verified_dead_ends(
    dead_ends_path: Path | None, target_id: str, gpu_key: str, floor_rev: int, strict: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    if not dead_ends_path or not dead_ends_path.is_file():
        return [], []
    out, skipped = [], []
    for idx, line in enumerate(dead_ends_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            skipped.append({"line": str(idx), "hypothesis_id": "", "reason": f"corrupt JSONL: {exc}"})
            continue
        if not isinstance(rec, dict) or str(rec.get("target_id")) != target_id or str(rec.get("gpu", "")).lower() != gpu_key or int(rec.get("floor_revision", 1)) != floor_rev:
            continue
        hyp = str(rec.get("hypothesis_id") or "").strip()
        if not hyp:
            skipped.append({"line": str(idx), "hypothesis_id": "", "reason": "missing hypothesis_id"})
            continue
        ok, tool, det, psha = _extract_profiler_evidence(rec, strict=strict)
        if not ok:
            skipped.append({"line": str(idx), "hypothesis_id": hyp, "reason": f"profiler rejected (tool={tool}): {det}"})
            continue
        prev_lo, prev_hi = _read_ci(rec.get("vs_prev_ci"), rec.get("prev_ci_lo"), rec.get("prev_ci_hi"))
        de_round = rec.get("round", rec.get("after_round"))
        if prev_hi is None or (prev_lo is not None and prev_lo > 1.0) or (strict and de_round is None):
            skipped.append({"line": str(idx), "hypothesis_id": hyp, "reason": "invalid vs_prev_ci or missing round"})
            continue
        out.append({"hypothesis_id": hyp, "gain_ub": (prev_hi - 1.0) * 100.0, "round": int(de_round) if de_round is not None else None, "fused_prototype": bool(rec.get("fused_prototype", False)), "profiler_sha": psha})
    return out, skipped


def _compute_history_stalled(
    item: dict[str, Any], item_history: list[dict[str, Any]], dead_ends: list[dict[str, Any]],
    wall_delta_pct: float, min_distinct_hyps: int, allow_self_reported: bool, strict: bool = True,
    thresholds: dict[str, Any] | None = None,
) -> tuple[bool, list[str]]:
    """Check wall stagnation ONLY via incremental vs_prev_ci across distinct hypotheses + distinct profiler SHAs."""
    th = thresholds or {}
    min_cos = float(th.get("backward_min_cosine", 0.9999))
    peak_lim = float(th.get("memory_peak_max_ratio", 1.05))
    saved_lim = float(th.get("memory_saved_max_ratio", 1.015))
    p1_lim = float(th.get("plus1_canary_max_ratio", 1.25))
    reg_lim = float(th.get("regression_ci_hi", 0.99))
    attempts: list[tuple[str, float, int, str | None]] = []
    prev_lat: float | None = None
    prev_ratio: float | None = None
    last_win_round, latest_win = 0, False

    for h_idx, e in enumerate(item_history, start=1):
        hyp, lat = str(e.get("hypothesis_id") or "").strip(), float(e.get("lat_cur_us", 0.0))
        ratio = e.get("ratio_vs_practical_overlap", e.get("ratio_vs_ideal_overlap"))
        _, prev_hi = _read_ci(e.get("vs_prev_ci"), e.get("prev_ci_lo"), e.get("prev_ci_hi"))
        er = int(e.get("_round", e.get("round", h_idx)))
        if er == 0 or bool(e.get("is_baseline", False)):
            prev_lat = lat if lat > 0 else prev_lat
            prev_ratio = float(ratio) if ratio is not None else prev_ratio
            latest_win = False
            continue
        # Broken kernels (correctness/memory/+1 violations) never count toward valid DONE_WALL hypotheses
        if (
            e.get("zero_ulp") is False
            or (e.get("diff_bits") is not None and int(e["diff_bits"]) != 0)
            or e.get("bwd_tol") is False
            or (e.get("cosine") is not None and float(e["cosine"]) < min_cos)
            or (e.get("peak_memory_ratio") is not None and float(e["peak_memory_ratio"]) > peak_lim)
            or (e.get("saved_memory_ratio") is not None and float(e["saved_memory_ratio"]) > saved_lim)
            or (e.get("canary_plus1_ratio") is not None and float(e["canary_plus1_ratio"]) > p1_lim)
        ):
            latest_win = False
            continue
        replay = (prev_lat is not None and lat > 0 and abs(lat - prev_lat) <= 1e-6 * max(1.0, prev_lat)) or (
            e.get("category") == "comm_3d" and prev_ratio is not None and ratio is not None and abs(float(ratio) - prev_ratio) <= 1e-6
        )
        is_reg = (prev_hi is not None and prev_hi < reg_lim) or (prev_hi is None and prev_lat and lat > prev_lat * 1.01)
        gain_ub = 0.0 if replay else ((prev_hi - 1.0) * 100.0 if prev_hi is not None else (
            ((float(prev_ratio) - float(ratio)) / float(prev_ratio) * 100.0) if (e.get("category") == "comm_3d" and prev_ratio and ratio)
            else (((prev_lat - lat) / prev_lat * 100.0) if (prev_lat and prev_lat > 0 and lat > 0) else None)
        ))
        latest_win = False
        if gain_ub is not None:
            if gain_ub >= wall_delta_pct and not replay and not is_reg:
                last_win_round, latest_win = max(last_win_round, er), True
            if hyp and not replay:
                ok, psha = (True, None) if not (strict and gain_ub < wall_delta_pct) else ((r := _extract_profiler_evidence(e, strict=True))[0], r[3])
                if ok:
                    attempts.append((hyp, min(gain_ub, 0.0) if is_reg else gain_ub, er, psha))
        if not is_reg:
            if lat > 0:
                prev_lat = lat
            if ratio is not None:
                prev_ratio = float(ratio)

    if latest_win and sum(1 for de in dead_ends if de.get("round") is not None and int(de["round"]) > last_win_round) < min_distinct_hyps:
        return False, []

    by_hyp: dict[str, tuple[int, int, float, str | None]] = {}
    seq = 0
    for de in dead_ends:
        dr = de.get("round")
        if dr is not None and int(dr) <= last_win_round:
            continue
        seq += 1
        sr, h = (int(dr) if dr is not None else 0), str(de["hypothesis_id"])
        if h not in by_hyp or sr >= by_hyp[h][0]:
            by_hyp[h] = (sr, seq, float(de["gain_ub"]), de.get("profiler_sha"))
    for h, g, er, psha in attempts:
        if er < last_win_round or (er == last_win_round and g >= wall_delta_pct):
            continue
        seq += 1
        if h not in by_hyp or er >= by_hyp[h][0]:
            by_hyp[h] = (er, seq, g, psha)

    ordered = sorted(((r, s, h, g, psha) for h, (r, s, g, psha) in by_hyp.items()), key=lambda t: (t[0], t[1]))
    if strict:
        by_sha: dict[str, tuple[int, int, str, float, str | None]] = {}
        no_sha = []
        for row in ordered:
            (by_sha.__setitem__(row[4], row) if row[4] else no_sha.append(row))
        ordered = sorted(no_sha + list(by_sha.values()), key=lambda t: (t[0], t[1]))
    hyps = [(h, g) for _, _, h, g, _ in ordered]
    return (len(hyps) >= min_distinct_hyps and all(g < wall_delta_pct for _, g in hyps[-min_distinct_hyps:])), [h for h, _ in hyps[-min_distinct_hyps:]]


def _validate_oss_sota(item: dict[str, Any], lat_base: float, lat_cur: float) -> tuple[float | None, dict[str, Any], list[str], bool]:
    warns, invalid = [], False
    so = item.get("oss_sota") if isinstance(item.get("oss_sota"), dict) else {}
    lib = str(so.get("lib") or so.get("library") or item.get("oss_sota_lib") or "").strip()
    su_raw = so.get("lat_us") if so.get("lat_us") is not None else item.get("oss_sota_us")
    sota_us = float(su_raw) if su_raw is not None and float(su_raw) > 0 else None
    sota_0ulp = so.get("preserves_0ulp") if "preserves_0ulp" in so else item.get("oss_sota_0ulp")
    ratio = item.get("ratio_vs_oss_sota")
    if sota_us is not None and lat_cur > 0:
        calc = round(lat_cur / sota_us, 4)
        if ratio is not None and abs(float(ratio) - calc) / max(calc, 1e-9) > 0.02:
            warns.append(f"ratio_vs_oss_sota={float(ratio):.4f} contradicts lat_cur_us/oss_sota_us={calc:.4f}")
            invalid = True
        ratio = calc
    rf = float(ratio) if ratio is not None else None
    if lib and lib.lower() in _FORBIDDEN_SOTA_LIBS:
        warns.append(f"oss_sota_lib='{lib}' is a placeholder/self-baseline")
        invalid = True
    if sota_us is not None and lat_base > 0 and abs(sota_us - lat_base) / max(lat_base, 1e-9) < 0.005 and not lib:
        warns.append("oss_sota_us matches lat_base_us without external oss_sota_lib")
        invalid = True
    if rf is not None and (not lib or sota_us is None):
        warns.append("oss_sota requires BOTH oss_sota_lib and oss_sota_us")
        if item.get("sota_require_provenance", False):
            invalid = True
    return rf, {"ratio_vs_oss_sota": round(rf, 4) if rf is not None else None, "oss_sota_lib": lib or None, "oss_sota_us": round(sota_us, 3) if sota_us is not None else None, "oss_sota_0ulp": bool(sota_0ulp) if sota_0ulp is not None else None}, warns, invalid


def _derive_ai_tf(item: dict[str, Any], lat_override_us: float | None = None) -> tuple[float | None, float | None]:
    ai, tf = item.get("ai"), item.get("tf")
    fl, bf = float(item.get("flops", 0.0) or 0.0), float(item.get("bytes_fused", item.get("bytes", 0.0)) or 0.0)
    lat = float(lat_override_us if lat_override_us is not None else (item.get("lat_cur_us", 0.0) or 0.0))
    ai_out = round(fl / bf, 3) if (ai is None and fl > 0 and bf > 0) else (float(ai) if ai is not None else None)
    tf_out = round(fl / (lat * 1e6), 3) if ((tf is None or lat_override_us is not None) and fl > 0 and lat > 0) else (float(tf) if tf is not None else None)
    return ai_out, tf_out


def _r0_practical_sol(item: dict[str, Any], gpu_spec: dict[str, Any]) -> float | None:
    lb = float(item.get("lat_base_us", 0.0))
    if lb > 0 and any(float(item.get(k, 0.0) or 0.0) > 0 for k in ("flops", "simt_flops", "sfu_ops", "bytes_fused", "bytes")):
        if (sp := compute_item_sol(item, gpu_spec, lat_override_us=lb)["sol_practical_pct"]) is not None:
            return round(float(sp), 2)
    if item.get("sol_base_practical_pct") is not None:
        return round(float(item["sol_base_practical_pct"]), 2)
    return round(scale_theo_to_practical(item, gpu_spec, float(item["sol_base_pct"])), 2) if item.get("sol_base_pct") is not None else None


def _r0_ratio(item: dict[str, Any], gpu_spec: dict[str, Any]) -> float | None:
    if (lb := float(item.get("lat_base_us", 0.0))) > 0 and (rp := compute_item_sol(item, gpu_spec, lat_override_us=lb)["ratio_vs_practical_overlap"]) is not None:
        return round(float(rp), 4)
    for k in ("ratio_base", "ratio_base_vs_ideal"):
        if item.get(k) is not None:
            return round(float(item[k]), 4)
    return None


def _evaluate_buckets(item: dict[str, Any], gpu_spec: dict[str, Any], thresholds: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str], list[float], bool, list[str]]:
    raw = item.get("buckets")
    if not (isinstance(raw, list) and raw):
        return [], [], [], False, []
    base_cfg = {k: item[k] for k in ("category", "precision", "latency_floor_class", "comm_mode", "l2_regime", "num_launches", "small_m_floor_us", "comm_link", "comm_topology", "sota_require_provenance") if k in item}
    reg_lim, p1_lim = float(thresholds.get("regression_ci_hi", 0.99)), float(thresholds.get("plus1_canary_max_ratio", 1.25))
    sums, regs, srats, sinv, swarns = [], [], [], False, []
    for bi, b in enumerate(raw):
        if not isinstance(b, dict):
            continue
        bname = str(b.get("name") or f"bucket_{bi}")
        bm_in = {**b, **base_cfg}
        if b.get("num_launches") is not None and "num_launches" in base_cfg:
            bm_in["num_launches"] = max(1, min(int(b["num_launches"]), max(1, int(base_cfg["num_launches"]))))
        bm = compute_item_sol(bm_in, gpu_spec)
        cis = [x for x in (_read_ci(b.get("vs_base_ci"), b.get("ci_lo"), b.get("ci_hi"))[1], _read_ci(b.get("vs_prev_ci"), b.get("prev_ci_lo"), b.get("prev_ci_hi"))[1]) if x is not None]
        lb, lc = float(b.get("lat_base_us", 0.0) or 0.0), float(b.get("lat_cur_us", 0.0) or 0.0)
        is_p1 = bool(b.get("canary_plus1")) or bool((b.get("case") or {}).get("canary_plus1") if isinstance(b.get("case"), dict) else False)
        if is_p1:
            if lb > 0 and lc > 0 and (lc / lb) > p1_lim:
                regs.append(bname)
        elif (cis and min(cis) < reg_lim) or (not cis and lb > 0 and lc > 0 and (lb / lc) < 0.97):
            regs.append(bname)
        if any(k in b for k in ("oss_sota", "oss_sota_us", "oss_sota_lib", "ratio_vs_oss_sota")):
            br, _, bw, bi_inv = _validate_oss_sota(bm_in, lb, lc)
            if br is not None:
                srats.append(float(br))
            sinv = sinv or bi_inv
            swarns.extend(f"[{bname}] {w}" for w in bw)
        sums.append({"name": bname, "lat_cur_us": lc, **{k: bm.get(k) for k in ("sol_practical_pct", "sol_theo_pct", "sol_compute_theo_pct", "unfused_sol_pct", "fusion_gap_pct", "ratio_vs_practical_overlap", "ratio_vs_theo_floor", "bottleneck_engine")}})
    return sums, regs, srats, sinv, swarns


def _compute_unfused_and_fusion_flag(
    item: dict[str, Any], cat: str, computed: dict[str, Any], bucket_summaries: list[dict[str, Any]],
    item_history: list[dict[str, Any]], gpu_spec: dict[str, Any], thresholds: dict[str, Any],
    floor_rev: int, achieved_pct: float | None, acct_warns: list[str],
) -> tuple[float | None, float | None, bool]:
    cur_u, cur_g = computed.get("unfused_sol_pct"), computed.get("fusion_gap_pct")
    if bgaps := [float(b["fusion_gap_pct"]) for b in bucket_summaries if b.get("fusion_gap_pct") is not None]:
        if cur_g is None or max(bgaps) > float(cur_g):
            cur_g, cur_u = max(bgaps), max(0.0, 100.0 - max(bgaps))
    hist_gaps = [float(g) for h in item_history[:-1] if (g := compute_item_sol(h, gpu_spec).get("fusion_gap_pct")) is not None]
    eff_g, eff_u = cur_g, cur_u
    if hist_gaps and (cur_g is None or max(hist_gaps) > float(cur_g) + 1e-6):
        eff_g, eff_u = max(hist_gaps), max(0.0, 100.0 - max(hist_gaps))
        acct_warns.append(f"Pre-hoc fusion_gap_pct inherited in floor_revision={floor_rev} ({eff_g:.1f}% vs {cur_g})")
    if cat in ("multi_serial", "onchip_coupled") and eff_u is None:
        acct_warns.append(f"Composite category '{cat}' missing pre-hoc Unfused SOL accounting")
    gt, bt = float(thresholds.get("fusion_gap_trigger_pct", 15.0)), float(thresholds.get("fusion_breakthrough_margin_pct", 3.0))
    _need = lambda u, g: bool(u is not None and g is not None and float(g) >= gt and achieved_pct is not None and float(achieved_pct) <= (max(float(u) + 15.0, 75.0) if cat in ("onchip_coupled", "multi_serial") else float(u) + bt))
    req = False if str(item.get("fusion_state") or "unfused").strip().lower() == "already_fused" else (_need(eff_u, eff_g) or _need(cur_u, cur_g))
    return eff_u, eff_g, req


def _check_hard_gates(
    item: dict[str, Any], cat: str, computed: dict[str, Any], bucket_summaries: list[dict[str, Any]],
    bucket_reg_names: list[str], sol_theo: float | None, ratio_theo: float | None, speedup: float,
    base_hi: float | None, prev_hi: float | None, lat_cur: float, thresholds: dict[str, Any], common_meta: dict[str, Any],
    *, allow_stepping_stone: bool = False,
) -> tuple[dict[str, Any] | None, float | None, float | None, float | None]:
    exp_l2, sub_l2 = str(item.get("l2_regime") or "cold_l2").strip().lower(), str(item.get("submitted_l2_regime") or item.get("l2_regime") or "cold_l2").strip().lower()
    if cat != "comm_3d" and exp_l2 == "cold_l2" and sub_l2 == "hot_l2":
        return {"status": "REGRESSION", "reason": "L2_REGIME_MISMATCH: target requires cold_l2 but submission measured hot_l2.", **common_meta}, None, None, None

    f2_lim, f3_lim = float(thresholds.get("floor_invalidated_2d_theo_pct", 100.5)), float(thresholds.get("floor_invalidated_3d_ci_hi", 0.995))
    if cat == "comm_3d" and ratio_theo is not None:
        r_hi = float(item["ratio_theo_ci_hi"]) if item.get("ratio_theo_ci_hi") is not None else ratio_theo
        if r_hi < f3_lim:
            return {"status": "FLOOR_INVALIDATED", "reason": f"3D ratio vs theoretical floor {ratio_theo:.3f}x (CI_hi={r_hi:.3f} < {f3_lim}) broke physical floor.", **common_meta}, None, None, None
    elif cat != "comm_3d" and sol_theo is not None and sol_theo > f2_lim:
        ct = max([float(x) for x in [computed.get("sol_compute_theo_pct"), *(b.get("sol_compute_theo_pct") for b in bucket_summaries)] if x is not None], default=None)
        if not (exp_l2 == "hot_l2" and computed.get("bottleneck_engine") == "hbm" and (ct is None or ct <= f2_lim)):
            return {"status": "FLOOR_INVALIDATED", "reason": f"2D theoretical SOL {sol_theo:.1f}% > {f2_lim:.1f}% (broke chip peak); audit FLOP/byte accounting.", **common_meta}, None, None, None

    if bucket_reg_names and not allow_stepping_stone:
        return {"status": "REGRESSION", "reason": f"Per-bucket regression in {bucket_reg_names}", **common_meta, "bucket_summaries": bucket_summaries}, None, None, None

    if not allow_stepping_stone:
        reg_lim = float(thresholds.get("regression_ci_hi", 0.99))
        cis = [x for x in (base_hi, prev_hi) if x is not None]
        if (cis and min(cis) < reg_lim) or (not cis and speedup < 0.97):
            return {"status": "REGRESSION", "reason": f"Measured regression (speedup={speedup:.3f}x, base_hi={base_hi}, prev_hi={prev_hi} < {reg_lim})", **common_meta}, None, None, None

    def _mem_check(rk: str, bk: str, bbk: str, lim_k: str, def_lim: float, slack_k: str, def_slack: float, label: str) -> tuple[dict[str, Any] | None, float | None]:
        rat, delta = item.get(rk), None
        if item.get(bk) and item.get(bbk) and float(item[bbk]) > 0:
            delta = float(item[bk]) - float(item[bbk])
            if rat is None:
                rat = float(item[bk]) / float(item[bbk])
        lim, slack = float(thresholds.get(lim_k, def_lim)), float(thresholds.get(slack_k, def_slack)) * 1024.0 * 1024.0
        if rat is not None and float(rat) > lim and not (delta is not None and delta <= slack):
            return {"status": "REGRESSION", "reason": f"MEMORY_REGRESSION: {label} ratio {float(rat):.3f}x > {lim:.3f}x limit.", rk: round(float(rat), 4), **common_meta}, float(rat)
        return None, (float(rat) if rat is not None else None)

    fail, peak_r = _mem_check("peak_memory_ratio", "peak_memory_bytes", "base_peak_memory_bytes", "memory_peak_max_ratio", 1.05, "memory_peak_slack_mib", 64.0, "peak memory")
    if fail:
        return fail, peak_r, None, None
    fail, saved_r = _mem_check("saved_memory_ratio", "saved_memory_bytes", "base_saved_memory_bytes", "memory_saved_max_ratio", 1.015, "memory_saved_slack_mib", 4.0, "saved memory")
    if fail:
        return fail, peak_r, saved_r, None

    p1_r = item.get("canary_plus1_ratio") or ((float(item["canary_plus1_us"]) / lat_cur) if (item.get("canary_plus1_us") and lat_cur > 0) else None)
    p1_lim = float(thresholds.get("plus1_canary_max_ratio", 1.25))
    if p1_r is not None and float(p1_r) > p1_lim:
        return {"status": "REGRESSION", "reason": f"CANARY_PLUS1_REGRESSION: +1 ratio {float(p1_r):.3f}x > {p1_lim:.3f}x.", "canary_plus1_ratio": round(float(p1_r), 4), **common_meta}, peak_r, saved_r, float(p1_r)
    return None, peak_r, saved_r, (float(p1_r) if p1_r is not None else None)


def _collect_hygiene_blockers(
    item: dict[str, Any], cat: str, track: str, strict: bool, require_strict_hygiene: bool,
    zero_ulp_ok: bool, bwd_tol_ok: bool, peak_r: float | None, saved_r: float | None, plus1_r: float | None,
    prev_hi: float | None, thresholds: dict[str, Any],
) -> list[str]:
    if not (strict and require_strict_hygiene):
        return []
    b = []
    if track == "forward_0ulp" and not zero_ulp_ok:
        b.append("missing forward_0ulp verification (zero_ulp=true / diff_bits=0)")
    if track == "backward_tol" and not bwd_tol_ok:
        min_cos = float(thresholds.get("backward_min_cosine", 0.9999))
        b.append(f"missing backward_tol verification (bwd_tol=true / cosine>={min_cos})")
    if peak_r is None:
        b.append("missing peak_memory_ratio")
    if saved_r is None:
        b.append("missing saved_memory_ratio")
    if cat != "comm_3d" and plus1_r is None:
        b.append("missing canary_plus1_ratio")
    if int(item.get("_round", 1) or 0) > 0 and prev_hi is None:
        b.append("missing paired vs_prev_ci")
    min_p = int(item.get("min_ci_pairs", thresholds.get("min_ci_pairs", 20)) or 20)
    ci = item.get("vs_prev_ci") if isinstance(item.get("vs_prev_ci"), dict) else item.get("vs_base_ci")
    if isinstance(ci, dict) and ci.get("n_pairs") is not None and int(ci["n_pairs"]) < min_p:
        b.append(f"paired CI n_pairs={int(ci['n_pairs'])} < {min_p}")
    return b


def _finalize_done_wall(
    wall_reason: str, item: dict[str, Any], cat: str, track: str, common_meta: dict[str, Any], *,
    hygiene_blockers: list[str], req_receipt: bool, receipt_ok: bool, receipt_detail: str,
    sota_exempt_valid: bool, sota_invalid: bool, sota_warns: list[str], oss_ratio: float | None,
    require_unfused_acct: bool, eff_unfused_pct: float | None, eff_fusion_gap: float | None,
    achieved_pct: float | None, fusion_audit_required: bool, judge_doc: dict[str, Any] | None,
    dead_ends: list[dict[str, Any]], strict: bool, known_target_ids: set[str] | None,
    thresholds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    _blk = lambda r, extra=None: _apply_hard_stop_cap({"status": "OPEN", "reason": r, **(extra or common_meta)}, item, thresholds, is_failure=True)
    if hygiene_blockers:
        return _blk(f"DONE_WALL blocked by strict hygiene: {'; '.join(hygiene_blockers)}.")
    if req_receipt and not receipt_ok:
        return _blk(f"DONE_WALL blocked: require_benchmark_receipt=true ({receipt_detail}).")
    th = thresholds or {}
    max_tax = float(th.get("sota_max_ratio_fwd", 1.05)) if track == "forward_0ulp" else float(th.get("sota_max_ratio_bwd", 1.00))
    if bool(item.get("sota_required", False)) and not sota_exempt_valid:
        if sota_invalid or oss_ratio is None or float(oss_ratio) > max_tax:
            return _blk(f"DONE_WALL blocked by OSS SOTA gate (ratio={oss_ratio}, max={max_tax:.2f}x, warns={sota_warns}).")
    if require_unfused_acct and cat in ("multi_serial", "onchip_coupled") and eff_unfused_pct is None:
        return _blk(f"DONE_WALL blocked: require_unfused_accounting=true for '{cat}'.", {**common_meta, "fusion_audit_status": "missing_unfused_accounting", "fusion_audit_verified": False})
    if not fusion_audit_required:
        return {"status": "DONE_WALL", "reason": wall_reason, **common_meta}
    fa_ok, fa_det, fa_meta = _verify_fusion_audit(item, judge_doc, dead_ends, strict=strict, known_target_ids=known_target_ids)
    meta_fa = {**common_meta, "fusion_audit_meta": fa_meta, "fusion_audit_verified": fa_ok, "fusion_audit_status": "verified" if fa_ok else "failed"}
    if not fa_ok:
        return _blk(f"DONE_WALL blocked by fusion_audit (unfused={float(eff_unfused_pct or 0):.1f}%, gap={float(eff_fusion_gap or 0):.1f}%): {fa_det}.", meta_fa)
    return {"status": "DONE_WALL", "reason": f"{wall_reason} [fusion_audit verified]", **meta_fa}


def _apply_hard_stop_cap(
    res: dict[str, Any], item: dict[str, Any], thresholds: dict[str, Any] | None, *, is_failure: bool,
) -> dict[str, Any]:
    """Single source of truth for max_total_attempts / max_consecutive_failures / wall_clock_sec (skips R0 baseline)."""
    if int(item.get("_round", 1) or 0) == 0 or bool(item.get("is_baseline", False)):
        return res
    th = thresholds or {}
    att = int(item.get("total_attempts", 0)) + 1
    cf = (int(item.get("consecutive_failures", 0)) + 1) if is_failure else 0
    max_att = int(item.get("max_total_attempts", th.get("max_total_attempts", 12)) or 0)
    max_cf = int(item.get("max_consecutive_failures", th.get("max_consecutive_failures", 4)) or 0)
    wall_lim = float(item.get("wall_clock_sec", th.get("wall_clock_sec", 0)) or 0.0)
    elapsed = float(item.get("elapsed_sec", 0.0) or 0.0)
    was_reg = res.get("status") == "REGRESSION"
    res.update({"total_attempts": att, "consecutive_failures": cf})
    if was_reg:
        res["redline_failed"] = True
    if (max_att > 0 and att >= max_att) or (max_cf > 0 and cf >= max_cf) or (wall_lim > 0 and elapsed >= wall_lim):
        why = f"attempts={att}/{max_att}, consec_fail={cf}/{max_cf}" + (f", elapsed={elapsed:.0f}s/{wall_lim:.0f}s" if wall_lim > 0 else "")
        res["status"] = "TIMEOUT_STOP"
        res["route_accepted"] = False
        res["reason"] = f"Hard stop cap reached ({why}); safe for GPU release, blocked from S3 merge. ({res.get('reason', '')})"
    return res


def _budget_or_continue(
    item: dict[str, Any], priority: str, has_prof: bool, prof_tool: str, msg: str, meta: dict[str, Any], *,
    oss_ok: bool = True, req_receipt: bool = False, receipt_ok: bool = True,
    fusion_audit_required: bool = False, missing_unfused_acct: bool = False, hygiene_blockers: list[str] | None = None,
    thresholds: dict[str, Any] | None = None, screen: bool = False, stepping_blocked: bool = False,
) -> dict[str, Any]:
    bmax = item.get("budget_accept_rounds")
    bused = int(item.get("budget_used_rounds", 0)) + (1 if meta.get("route_accepted") else 0)
    meta.update({"budget_used_rounds": bused, "budget_accept_rounds": bmax})
    base_res = {"status": "OPEN", "reason": f"{msg}" + (f" [Profiler:{prof_tool}]" if has_prof else " [run ncu/nsys]"), **meta}
    capped = _apply_hard_stop_cap(dict(base_res), item, thresholds, is_failure=(not bool(meta.get("route_accepted"))))
    if capped["status"] == "TIMEOUT_STOP":
        return capped
    if bmax is not None and bused >= int(bmax) and not screen and not stepping_blocked:
        blockers = [
            *(["P0 requires human confirmation"] if priority == "P0" else []),
            *(["OSS SOTA gate unmet"] if not oss_ok else []),
            *(["missing verified profiler artifact"] if not has_prof else []),
            *(["missing benchmark receipt"] if (req_receipt and not receipt_ok) else []),
            *(["fusion_audit required"] if fusion_audit_required else []),
            *(["missing required unfused accounting"] if missing_unfused_acct else []),
            *(hygiene_blockers or ()),
        ]
        if blockers:
            return {**capped, "status": "BUDGET_ESCALATE", "reason": f"{priority} target reached ACCEPT budget ({bused}/{bmax}) blocked ({', '.join(blockers)}). ({msg})"}
        return {**capped, "status": "DONE_BUDGET", "reason": f"{priority} target reached ACCEPT budget ({bused}/{bmax}) with SOTA/profiler verified."}
    return capped
