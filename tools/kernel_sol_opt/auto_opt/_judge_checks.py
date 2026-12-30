# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Pure verification helpers for ``tools.kernel_sol_opt.judge`` (receipts, SOTA, hard gates, wall checks)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tools.kernel_sol_opt.auto_opt.gate import (
    extract_profiler_evidence as _extract_profiler_evidence,
    sha256_file,
    verify_fusion_audit as _verify_fusion_audit,
)
from tools.kernel_sol_opt.sol import compute_item_sol, scale_theo_to_practical

_FORBIDDEN_SOTA_LIBS = {
    "placeholder", "todo", "tbd", "none", "null", "r0", "baseline", "self",
    "repo", "internal", "triton_old", "old_triton", "old", "orig", "original",
}


def _verify_benchmark_receipt(
    item: dict[str, Any],
    strict: bool = True,
    gpu_key: str = "",
    target_id: str = "",
    require_strict_hygiene: bool = False,
) -> tuple[bool, str | None, str, dict[str, Any] | None]:
    """Verify external benchmark receipt (e.g. fast/+1 campaign JSON)."""
    rpath = item.get("benchmark_receipt_path")
    if rpath:
        p = Path(str(rpath))
        if not p.is_file():
            return False, None, f"benchmark_receipt_path not found: {p}", None
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            return False, None, f"benchmark_receipt_path invalid JSON: {exc}", None
        if not isinstance(doc, dict) or not doc:
            return False, None, "benchmark receipt JSON must be a non-empty object", None
        if doc.get("passed") is False:
            return False, None, "benchmark receipt reports passed=false", doc
        rec_gpu = str(doc.get("gpu") or "").strip().lower()
        if gpu_key and rec_gpu and rec_gpu != gpu_key.lower():
            return False, None, f"benchmark receipt gpu '{rec_gpu}' != '{gpu_key.lower()}'", doc
        rec_tid = str(doc.get("target_id") or "").strip()
        if target_id and rec_tid and rec_tid != target_id:
            return False, None, f"benchmark receipt target_id '{rec_tid}' != '{target_id}'", doc
        if strict and require_strict_hygiene:
            if not doc.get("manifest_sha256"):
                return False, None, "strict hygiene requires manifest_sha256 in benchmark receipt", doc
            if not (doc.get("git_head") or doc.get("source_sha256")):
                return False, None, "strict hygiene requires git_head or source_sha256 in benchmark receipt", doc
        return True, sha256_file(p), "verified", doc
    if not strict and item.get("benchmark_receipt_ok"):
        return True, None, "non-strict override", None
    return False, None, "missing benchmark_receipt_path", None


def _verify_judge_signoff(
    item: dict[str, Any],
    strict: bool = True,
    gpu_key: str = "",
    floor_rev: int | None = None,
    worker_session_id: str | None = None,
    prof_sha: str | None = None,
    require_strict_hygiene: bool = False,
) -> tuple[bool, str | None, dict[str, Any] | None]:
    sign_path = item.get("judge_signoff_path")
    if sign_path:
        p = Path(str(sign_path))
        if not p.is_file():
            return False, None, None
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return False, None, None
        tid = str(item.get("id") or item.get("name"))
        signed = bool(doc.get("signed", False))
        verdict = str(doc.get("verdict", "")).upper()
        raw_tid = str(doc.get("target_id") or "").strip()
        id_ok = (raw_tid == tid) if strict else ((not raw_tid) or raw_tid == tid)
        raw_gpu = str(doc.get("gpu") or "").strip().lower()
        gpu_ok = (not raw_gpu) or (not gpu_key) or (raw_gpu == gpu_key.lower())
        raw_frev = doc.get("floor_revision")
        try:
            frev_ok = (raw_frev is None) or (floor_rev is None) or (int(raw_frev) == int(floor_rev))
        except (TypeError, ValueError):
            frev_ok = False
        rationale = str(doc.get("rationale") or doc.get("reason") or "").strip()
        bad_tpl = any(tok in rationale for tok in ("None%", "SOTA ratio None", "SOTA None", "TBD", "TODO", "PLACEHOLDER"))
        rat_ok = (len(rationale) >= 24 and not bad_tpl) if strict else True
        j_sid = str(doc.get("judge_session_id") or "").strip()
        w_sid = str(worker_session_id or "").strip()
        if j_sid and w_sid and j_sid == w_sid:
            return False, None, None
        if strict and require_strict_hygiene and (not j_sid or (w_sid and j_sid == w_sid)):
            return False, None, None
        doc_prof_sha = str(doc.get("profiler_artifact_sha") or "").strip().lower()
        if doc_prof_sha and prof_sha and doc_prof_sha != prof_sha.lower():
            return False, None, None
        if signed and id_ok and gpu_ok and frev_ok and rat_ok and verdict in ("DONE_WALL", "WALL"):
            return True, sha256_file(p), doc
        return False, None, None
    if strict:
        return False, None, None
    return bool(item.get("judge_signed", False)), None, None


def _read_ci(ci_obj: Any, fallback_lo: Any = None, fallback_hi: Any = None) -> tuple[float | None, float | None]:
    if isinstance(ci_obj, dict):
        lo = ci_obj.get("lo", ci_obj.get("ci_lo"))
        hi = ci_obj.get("hi", ci_obj.get("ci_hi"))
        return (float(lo) if lo is not None else None, float(hi) if hi is not None else None)
    return (float(fallback_lo) if fallback_lo is not None else None, float(fallback_hi) if fallback_hi is not None else None)


def _load_verified_dead_ends(
    dead_ends_path: Path | None,
    target_id: str,
    gpu_key: str,
    floor_rev: int,
    strict: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Read verified dead-end hypotheses filtered strictly by (target_id, gpu, floor_revision)."""
    if not dead_ends_path or not dead_ends_path.is_file():
        return [], []
    out: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for idx, line in enumerate(dead_ends_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            skipped.append({"line": str(idx), "hypothesis_id": "", "reason": f"corrupt JSONL: {exc}"})
            continue
        if not isinstance(rec, dict):
            skipped.append({"line": str(idx), "hypothesis_id": "", "reason": "JSONL entry is not a JSON object"})
            continue
        if str(rec.get("target_id")) != target_id or str(rec.get("gpu", "")).lower() != gpu_key:
            continue
        if int(rec.get("floor_revision", 1)) != floor_rev:
            continue
        hyp = str(rec.get("hypothesis_id") or "").strip()
        if not hyp:
            skipped.append({"line": str(idx), "hypothesis_id": "", "reason": "missing hypothesis_id"})
            continue
        has_prof, prof_tool, prof_detail, prof_sha = _extract_profiler_evidence(rec, strict=strict)
        if not has_prof:
            skipped.append({"line": str(idx), "hypothesis_id": hyp, "reason": f"profiler rejected (tool={prof_tool}): {prof_detail}"})
            continue
        prev_lo, prev_hi = _read_ci(rec.get("vs_prev_ci"), rec.get("prev_ci_lo"), rec.get("prev_ci_hi"))
        if prev_hi is None:
            skipped.append({"line": str(idx), "hypothesis_id": hyp, "reason": "missing vs_prev_ci"})
            continue
        if prev_lo is not None and prev_lo > 1.0:
            skipped.append(
                {
                    "line": str(idx),
                    "hypothesis_id": hyp,
                    "reason": f"statistically significant win (vs_prev_ci.lo={prev_lo:.4f} > 1.0) must be adopted, not recorded as dead-end",
                }
            )
            continue
        de_round = rec.get("round", rec.get("after_round"))
        if strict and de_round is None:
            skipped.append({"line": str(idx), "hypothesis_id": hyp, "reason": "strict mode requires explicit round on dead_end record"})
            continue
        out.append(
            {
                "hypothesis_id": hyp,
                "gain_ub": (prev_hi - 1.0) * 100.0,
                "round": int(de_round) if de_round is not None else None,
                "fused_prototype": bool(rec.get("fused_prototype", False)),
                "profiler_sha": prof_sha,
            }
        )
    return out, skipped


def _compute_history_stalled(
    item: dict[str, Any],
    item_history: list[dict[str, Any]],
    dead_ends: list[dict[str, Any]],
    wall_delta_pct: float,
    min_distinct_hyps: int,
    allow_self_reported: bool,
    strict: bool = True,
) -> tuple[bool, list[str]]:
    """Check wall stagnation ONLY via incremental `vs_prev_ci` across distinct hypotheses."""
    hist_attempts: list[tuple[str, float, int, str | None]] = []
    prev_lat: float | None = None
    prev_ratio: float | None = None
    last_win_round = 0
    latest_is_real_win = False

    for h_idx, entry in enumerate(item_history, start=1):
        hyp = str(entry.get("hypothesis_id") or "").strip()
        lat = float(entry.get("lat_cur_us", 0.0))
        ratio = entry.get("ratio_vs_practical_overlap", entry.get("ratio_vs_ideal_overlap"))
        _, prev_hi = _read_ci(entry.get("vs_prev_ci"), entry.get("prev_ci_lo"), entry.get("prev_ci_hi"))
        e_round = int(entry.get("_round", entry.get("round", h_idx)))
        if (e_round == 0) or bool(entry.get("is_baseline", False)):
            if lat > 0:
                prev_lat = lat
            if ratio is not None:
                prev_ratio = float(ratio)
            latest_is_real_win = False
            continue

        unchanged_replay = (
            (prev_lat is not None and lat > 0 and abs(lat - prev_lat) <= 1e-6 * max(1.0, prev_lat))
            or (
                entry.get("category") == "comm_3d"
                and prev_ratio is not None
                and ratio is not None
                and abs(float(ratio) - prev_ratio) <= 1e-6
            )
        )
        is_reg_entry = bool(
            (prev_hi is not None and prev_hi < 0.99)
            or (prev_hi is None and prev_lat is not None and prev_lat > 0 and lat > prev_lat * 1.01)
        )
        if is_reg_entry:
            latest_is_real_win = False
            continue

        gain_ub: float | None = None
        if unchanged_replay:
            gain_ub = 0.0
        elif prev_hi is not None:
            gain_ub = (prev_hi - 1.0) * 100.0
        elif entry.get("category") == "comm_3d" and prev_ratio and ratio:
            gain_ub = (float(prev_ratio) - float(ratio)) / float(prev_ratio) * 100.0
        elif prev_lat and prev_lat > 0 and lat > 0:
            gain_ub = (prev_lat - lat) / prev_lat * 100.0

        latest_is_real_win = False
        if gain_ub is not None:
            if gain_ub >= wall_delta_pct and not unchanged_replay:
                last_win_round = max(last_win_round, e_round)
                latest_is_real_win = True
            if hyp and not unchanged_replay:
                prof_ok, p_sha = True, None
                if strict and gain_ub < wall_delta_pct:
                    prof_ok, _, _, p_sha = _extract_profiler_evidence(entry, strict=True)
                if prof_ok:
                    hist_attempts.append((hyp, gain_ub, e_round, p_sha))
        if lat > 0:
            prev_lat = lat
        if ratio is not None:
            prev_ratio = float(ratio)

    post_win_dead_ends = [de for de in dead_ends if de.get("round") is not None and int(de["round"]) > last_win_round]
    if latest_is_real_win and len(post_win_dead_ends) < min_distinct_hyps:
        return False, []

    by_hyp: dict[str, tuple[int, int, float, str | None]] = {}
    seq = 0
    for de in dead_ends:
        hyp = str(de["hypothesis_id"])
        de_round = de.get("round")
        if de_round is not None and int(de_round) <= last_win_round:
            continue
        sort_r = int(de_round) if de_round is not None else 0
        seq += 1
        prev = by_hyp.get(hyp)
        if prev is None or sort_r >= prev[0]:
            by_hyp[hyp] = (sort_r, seq, float(de["gain_ub"]), de.get("profiler_sha"))

    for hyp, gain_ub, e_round, p_sha in hist_attempts:
        if (e_round <= last_win_round and gain_ub >= wall_delta_pct) or e_round < last_win_round:
            continue
        seq += 1
        prev = by_hyp.get(hyp)
        if prev is None or e_round >= prev[0]:
            by_hyp[hyp] = (e_round, seq, gain_ub, p_sha)

    if allow_self_reported:
        for hrec in item.get("hypothesis_history", []):
            hyp = str(hrec.get("hypothesis_id") or "").strip()
            if not hyp or hyp in by_hyp:
                continue
            _, prev_hi = _read_ci(hrec.get("vs_prev_ci"), hrec.get("prev_ci_lo"), hrec.get("prev_ci_hi"))
            g = (prev_hi - 1.0) * 100.0 if prev_hi is not None else hrec.get("gain_ub_pct")
            if g is not None:
                seq += 1
                by_hyp[hyp] = (0, seq, float(g), None)

    ordered = sorted(((r, s, h, g, psha) for h, (r, s, g, psha) in by_hyp.items()), key=lambda t: (t[0], t[1]))
    if strict:
        dedup_by_sha: dict[str, tuple[int, int, str, float, str | None]] = {}
        unique_ordered: list[tuple[int, int, str, float, str | None]] = []
        for r, s, h, g, psha in ordered:
            if psha:
                dedup_by_sha[psha] = (r, s, h, g, psha)
            else:
                unique_ordered.append((r, s, h, g, psha))
        ordered = sorted(unique_ordered + list(dedup_by_sha.values()), key=lambda t: (t[0], t[1]))
    stalled_hyps = [(h, g) for _, _, h, g, _ in ordered]
    if len(stalled_hyps) < min_distinct_hyps:
        return False, [h for h, _ in stalled_hyps]
    recent = stalled_hyps[-min_distinct_hyps:]
    return all(g < wall_delta_pct for _, g in recent), [h for h, _ in recent]


def _validate_oss_sota(
    item: dict[str, Any], lat_base: float, lat_cur: float
) -> tuple[float | None, dict[str, Any], list[str], bool]:
    """Validate OSS SOTA benchmark provenance. Non-0-ULP industry libs count as valid SOTA."""
    warns: list[str] = []
    sota_obj = item.get("oss_sota") if isinstance(item.get("oss_sota"), dict) else {}
    lib = str(sota_obj.get("lib") or sota_obj.get("library") or item.get("oss_sota_lib") or "").strip()
    sota_us_raw = sota_obj.get("lat_us") if sota_obj.get("lat_us") is not None else item.get("oss_sota_us")
    sota_us = float(sota_us_raw) if sota_us_raw is not None and float(sota_us_raw) > 0 else None
    sota_0ulp = sota_obj.get("preserves_0ulp") if "preserves_0ulp" in sota_obj else item.get("oss_sota_0ulp")

    ratio = item.get("ratio_vs_oss_sota")
    invalid = False
    if sota_us is not None and lat_cur > 0:
        calc_ratio = round(lat_cur / sota_us, 4)
        if ratio is not None and abs(float(ratio) - calc_ratio) / max(calc_ratio, 1e-9) > 0.02:
            warns.append(
                f"ratio_vs_oss_sota={float(ratio):.4f} contradicts lat_cur_us/oss_sota_us={calc_ratio:.4f}; using computed ratio and flagging provenance invalid."
            )
            invalid = True
        ratio = calc_ratio
    ratio_f = float(ratio) if ratio is not None else None

    if lib and lib.lower() in _FORBIDDEN_SOTA_LIBS:
        warns.append(f"oss_sota_lib='{lib}' is a placeholder/self-baseline, not an external SOTA library.")
        invalid = True
    if sota_us is not None and lat_base > 0 and abs(sota_us - lat_base) / max(lat_base, 1e-9) < 0.005 and not lib:
        warns.append("oss_sota_us matches lat_base_us without external oss_sota_lib; refusing self-baseline as SOTA.")
        invalid = True
    if ratio_f is not None and (not lib or sota_us is None):
        warns.append("oss_sota requires BOTH oss_sota_lib and oss_sota_us provenance (incomplete SOTA metadata).")
        if item.get("sota_require_provenance", False):
            invalid = True

    meta = {
        "ratio_vs_oss_sota": round(ratio_f, 4) if ratio_f is not None else None,
        "oss_sota_lib": lib or None,
        "oss_sota_us": round(sota_us, 3) if sota_us is not None else None,
        "oss_sota_0ulp": bool(sota_0ulp) if sota_0ulp is not None else None,
    }
    return ratio_f, meta, warns, invalid


def _metric_basis_sig(item: dict[str, Any], lat_base: float) -> str:
    """Fingerprint accounting basis so state resets stale best_* on metric/floor changes."""
    def _fmt(v: Any) -> str:
        if v is None:
            return "-"
        try:
            f = float(v)
            return f"{f:.4g}" if f != 0.0 else "0"
        except Exception:
            return str(v)

    parts = [
        _fmt(item.get("flops")),
        _fmt(item.get("bytes_fused", item.get("bytes"))),
        _fmt(lat_base),
        _fmt(item.get("t_local_us")),
        _fmt(item.get("t_comm_us")),
    ]
    simt_v = float(item.get("simt_flops", 0.0) or 0.0)
    sfu_v = float(item.get("sfu_ops", 0.0) or 0.0)
    if simt_v > 0.0 or sfu_v > 0.0:
        parts.extend([f"simt={_fmt(simt_v)}", f"sfu={_fmt(sfu_v)}"])
    return "|".join(parts)


def _derive_ai_tf(item: dict[str, Any], lat_override_us: float | None = None) -> tuple[float | None, float | None]:
    """Derive arithmetic intensity (FLOPs/Byte) and achieved TF/s when raw flops/bytes/latency are supplied."""
    ai_val, tf_val = item.get("ai"), item.get("tf")
    flops = float(item.get("flops", 0.0) or 0.0)
    bytes_fused = float(item.get("bytes_fused", item.get("bytes", 0.0)) or 0.0)
    lat_us = float(lat_override_us if lat_override_us is not None else (item.get("lat_cur_us", 0.0) or 0.0))
    if ai_val is None and flops > 0.0 and bytes_fused > 0.0:
        ai_val = round(flops / bytes_fused, 3)
    elif ai_val is not None:
        ai_val = float(ai_val)
    if (tf_val is None or lat_override_us is not None) and flops > 0.0 and lat_us > 0.0:
        tf_val = round(flops / (lat_us * 1e6), 3)
    elif tf_val is not None:
        tf_val = float(tf_val)
    return ai_val, tf_val


def _r0_practical_sol(item: dict[str, Any], gpu_spec: dict[str, Any]) -> float | None:
    """Compute R0 on the SAME practical axis as R1+."""
    lat_base = float(item.get("lat_base_us", 0.0))
    has_raw = any(float(item.get(k, 0.0) or 0.0) > 0 for k in ("flops", "simt_flops", "sfu_ops", "bytes_fused", "bytes"))
    if lat_base > 0 and has_raw:
        c0 = compute_item_sol(item, gpu_spec, lat_override_us=lat_base)
        if c0["sol_practical_pct"] is not None:
            return round(float(c0["sol_practical_pct"]), 2)
    if item.get("sol_base_practical_pct") is not None:
        return round(float(item["sol_base_practical_pct"]), 2)
    if item.get("sol_base_pct") is not None:
        return round(scale_theo_to_practical(item, gpu_spec, float(item["sol_base_pct"])), 2)
    return None


def _r0_ratio(item: dict[str, Any], gpu_spec: dict[str, Any]) -> float | None:
    lat_base = float(item.get("lat_base_us", 0.0))
    if lat_base > 0:
        c0 = compute_item_sol(item, gpu_spec, lat_override_us=lat_base)
        if c0["ratio_vs_practical_overlap"] is not None:
            return round(float(c0["ratio_vs_practical_overlap"]), 4)
    for k in ("ratio_base", "ratio_base_vs_ideal"):
        if item.get(k) is not None:
            return round(float(item[k]), 4)
    return None


def _evaluate_buckets(
    item: dict[str, Any],
    gpu_spec: dict[str, Any],
    thresholds: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str], list[float], bool, list[str]]:
    """Evaluate optional multi-bucket shape subsets for SOL, regression, and SOTA."""
    bucket_summaries: list[dict[str, Any]] = []
    bucket_reg_names: list[str] = []
    bucket_sota_ratios: list[float] = []
    bucket_sota_invalid = False
    bucket_sota_warns: list[str] = []
    raw_buckets = item.get("buckets")
    if not (isinstance(raw_buckets, list) and raw_buckets):
        return bucket_summaries, bucket_reg_names, bucket_sota_ratios, bucket_sota_invalid, bucket_sota_warns

    b_base_cfg = {
        k: item[k]
        for k in (
            "category", "precision", "latency_floor_class", "comm_mode", "l2_regime",
            "num_launches", "small_m_floor_us", "comm_link", "comm_topology", "sota_require_provenance",
        )
        if k in item
    }
    reg_lim_b = float(thresholds.get("regression_ci_hi", 0.99))
    plus1_lim_b = float(thresholds.get("plus1_canary_max_ratio", 1.25))
    for bi, b in enumerate(raw_buckets):
        if not isinstance(b, dict):
            continue
        b_name = str(b.get("name") or f"bucket_{bi}")
        b_merged = {**b, **b_base_cfg}
        if b.get("num_launches") is not None and "num_launches" in b_base_cfg:
            b_merged["num_launches"] = max(1, min(int(b["num_launches"]), max(1, int(b_base_cfg["num_launches"]))))
        bm = compute_item_sol(b_merged, gpu_spec)
        _, b_base_hi = _read_ci(b.get("vs_base_ci"), b.get("ci_lo"), b.get("ci_hi"))
        _, b_prev_hi = _read_ci(b.get("vs_prev_ci"), b.get("prev_ci_lo"), b.get("prev_ci_hi"))
        b_cis = [x for x in (b_base_hi, b_prev_hi) if x is not None]
        b_lb = float(b.get("lat_base_us", 0.0) or 0.0)
        b_lc = float(b.get("lat_cur_us", 0.0) or 0.0)
        b_case = b.get("case") if isinstance(b.get("case"), dict) else {}
        is_plus1_bucket = bool(b.get("canary_plus1")) or bool(b_case.get("canary_plus1"))
        if is_plus1_bucket:
            if b_lb > 0.0 and b_lc > 0.0 and (b_lc / b_lb) > plus1_lim_b:
                bucket_reg_names.append(b_name)
        elif (b_cis and min(b_cis) < reg_lim_b) or (not b_cis and b_lb > 0.0 and b_lc > 0.0 and (b_lb / b_lc) < 0.97):
            bucket_reg_names.append(b_name)
        if any(k in b for k in ("oss_sota", "oss_sota_us", "oss_sota_lib", "ratio_vs_oss_sota")):
            bs_rat, _, bs_warns, bs_inv = _validate_oss_sota(b_merged, b_lb, b_lc)
            if bs_rat is not None:
                bucket_sota_ratios.append(float(bs_rat))
            if bs_inv:
                bucket_sota_invalid = True
            bucket_sota_warns.extend(f"[{b_name}] {bw}" for bw in bs_warns)
        bucket_summaries.append(
            {
                "name": b_name,
                "sol_practical_pct": bm.get("sol_practical_pct"),
                "sol_theo_pct": bm.get("sol_theo_pct"),
                "sol_compute_theo_pct": bm.get("sol_compute_theo_pct"),
                "unfused_sol_pct": bm.get("unfused_sol_pct"),
                "fusion_gap_pct": bm.get("fusion_gap_pct"),
                "ratio_vs_practical_overlap": bm.get("ratio_vs_practical_overlap"),
                "ratio_vs_theo_floor": bm.get("ratio_vs_theo_floor"),
                "bottleneck_engine": bm.get("bottleneck_engine"),
            }
        )
    return bucket_summaries, bucket_reg_names, bucket_sota_ratios, bucket_sota_invalid, bucket_sota_warns


def _compute_unfused_and_fusion_flag(
    item: dict[str, Any],
    cat: str,
    computed: dict[str, Any],
    bucket_summaries: list[dict[str, Any]],
    item_history: list[dict[str, Any]],
    gpu_spec: dict[str, Any],
    thresholds: dict[str, Any],
    floor_rev: int,
    achieved_pct: float | None,
    acct_warns: list[str],
) -> tuple[float | None, float | None, bool]:
    """Compute SOLAR Unfused SOL, anti-drop inheritance, and whether fusion_audit is required."""
    cur_unfused_pct = computed.get("unfused_sol_pct")
    cur_fusion_gap = computed.get("fusion_gap_pct")
    if bucket_summaries:
        b_gaps = [float(b["fusion_gap_pct"]) for b in bucket_summaries if b.get("fusion_gap_pct") is not None]
        if b_gaps and (cur_fusion_gap is None or max(b_gaps) > float(cur_fusion_gap)):
            cur_fusion_gap = max(b_gaps)
            cur_unfused_pct = max(0.0, 100.0 - cur_fusion_gap)
    max_hist_gap: float | None = None
    for hentry in item_history[:-1]:
        hgap = compute_item_sol(hentry, gpu_spec).get("fusion_gap_pct")
        if hgap is not None and (max_hist_gap is None or float(hgap) > max_hist_gap):
            max_hist_gap = float(hgap)

    eff_fusion_gap, eff_unfused_pct = cur_fusion_gap, cur_unfused_pct
    if max_hist_gap is not None and (cur_fusion_gap is None or max_hist_gap > float(cur_fusion_gap) + 1e-6):
        eff_fusion_gap = max_hist_gap
        eff_unfused_pct = max(0.0, 100.0 - max_hist_gap)
        acct_warns.append(
            f"Pre-hoc fusion_gap_pct inherited from earlier round in floor_revision={floor_rev} "
            f"({eff_fusion_gap:.1f}% vs current {cur_fusion_gap}); bump floor_revision to revise analytical floor."
        )
    if cat in ("multi_serial", "onchip_coupled") and eff_unfused_pct is None:
        acct_warns.append(
            f"Composite category '{cat}' is missing pre-hoc Unfused SOL accounting (provide t_unfused_us, sub_kernels, or bytes_unfused)."
        )

    gap_trigger = float(thresholds.get("fusion_gap_trigger_pct", 15.0))
    bt_margin = float(thresholds.get("fusion_breakthrough_margin_pct", 3.0))

    def _needs_audit(u_pct: float | None, gap_pct: float | None) -> bool:
        if u_pct is None or gap_pct is None or float(gap_pct) < gap_trigger or achieved_pct is None:
            return False
        if cat in ("onchip_coupled", "multi_serial"):
            return float(achieved_pct) <= max(float(u_pct) + 15.0, 75.0)
        return float(achieved_pct) <= float(u_pct) + bt_margin

    fusion_state = str(item.get("fusion_state") or "unfused").strip().lower()
    req_audit = (
        False
        if fusion_state == "already_fused"
        else (_needs_audit(eff_unfused_pct, eff_fusion_gap) or _needs_audit(cur_unfused_pct, cur_fusion_gap))
    )
    return eff_unfused_pct, eff_fusion_gap, req_audit


def _check_hard_gates(
    item: dict[str, Any],
    cat: str,
    computed: dict[str, Any],
    bucket_summaries: list[dict[str, Any]],
    bucket_reg_names: list[str],
    sol_theo: float | None,
    ratio_theo: float | None,
    speedup: float,
    base_hi: float | None,
    prev_hi: float | None,
    lat_cur: float,
    thresholds: dict[str, Any],
    common_meta: dict[str, Any],
) -> tuple[dict[str, Any] | None, float | None, float | None, float | None]:
    """Enforce L2 contract, FLOOR_INVALIDATED, regression, memory (+slack), and +1 canary gates."""
    expected_l2 = str(item.get("l2_regime") or "cold_l2").strip().lower()
    submitted_l2 = str(item.get("submitted_l2_regime") or expected_l2).strip().lower()
    if cat != "comm_3d" and expected_l2 == "cold_l2" and submitted_l2 == "hot_l2":
        return {"status": "REGRESSION", "reason": "L2_REGIME_MISMATCH: target contract requires cold_l2 but submission measured hot_l2.", **common_meta}, None, None, None

    floor_2d_lim = float(thresholds.get("floor_invalidated_2d_theo_pct", 100.5))
    floor_3d_lim = float(thresholds.get("floor_invalidated_3d_ci_hi", 0.995))
    if cat == "comm_3d" and ratio_theo is not None:
        r_ci_hi = float(item["ratio_theo_ci_hi"]) if item.get("ratio_theo_ci_hi") is not None else ratio_theo
        if r_ci_hi < floor_3d_lim:
            return {
                "status": "FLOOR_INVALIDATED",
                "reason": f"3D ratio vs theoretical floor {ratio_theo:.3f}x (CI_hi={r_ci_hi:.3f} < {floor_3d_lim}) broke physical floor; bump floor_revision.",
                **common_meta,
            }, None, None, None
    elif cat != "comm_3d" and sol_theo is not None and sol_theo > floor_2d_lim:
        comp_theo = computed.get("sol_compute_theo_pct")
        b_comp = [float(b["sol_compute_theo_pct"]) for b in bucket_summaries if b.get("sol_compute_theo_pct") is not None]
        if b_comp and (comp_theo is None or max(b_comp) > float(comp_theo)):
            comp_theo = max(b_comp)
        # hot_l2 already prices memory against L2 theoretical peak in sol.py; only exempt HBM-denominated over-100%, never unbounded L2.
        if expected_l2 == "hot_l2" and computed.get("bottleneck_engine") == "hbm":
            if comp_theo is not None and float(comp_theo) > floor_2d_lim:
                return {
                    "status": "FLOOR_INVALIDATED",
                    "reason": f"2D hot_l2 compute theoretical SOL {float(comp_theo):.1f}% > {floor_2d_lim:.1f}% (broke TC/SIMT/SFU peak); audit FLOP accounting.",
                    **common_meta,
                }, None, None, None
        else:
            return {
                "status": "FLOOR_INVALIDATED",
                "reason": f"2D theoretical SOL {sol_theo:.1f}% > {floor_2d_lim:.1f}% (impossible on chip peak); audit FLOP/byte accounting.",
                **common_meta,
            }, None, None, None

    if bucket_reg_names:
        return {
            "status": "REGRESSION",
            "reason": f"Per-bucket regression detected in {bucket_reg_names} (all shape buckets must remain non-regressing)",
            **common_meta,
            "bucket_summaries": bucket_summaries,
        }, None, None, None

    reg_lim = float(thresholds.get("regression_ci_hi", 0.99))
    ci_hi_candidates = [x for x in (base_hi, prev_hi) if x is not None]
    if (ci_hi_candidates and min(ci_hi_candidates) < reg_lim) or (not ci_hi_candidates and speedup < 0.97):
        return {
            "status": "REGRESSION",
            "reason": f"Measured regression (speedup={speedup:.3f}x, base_hi={base_hi}, prev_hi={prev_hi} < {reg_lim})",
            **common_meta,
        }, None, None, None

    peak_mem_lim = float(thresholds.get("memory_peak_max_ratio", 1.05))
    saved_mem_lim = float(thresholds.get("memory_saved_max_ratio", 1.015))
    peak_slack_bytes = float(thresholds.get("memory_peak_slack_mib", 64.0)) * 1024.0 * 1024.0
    saved_slack_bytes = float(thresholds.get("memory_saved_slack_mib", 4.0)) * 1024.0 * 1024.0
    plus1_lim = float(thresholds.get("plus1_canary_max_ratio", 1.25))

    peak_ratio = item.get("peak_memory_ratio")
    peak_delta = None
    if item.get("peak_memory_bytes") and item.get("base_peak_memory_bytes") and float(item["base_peak_memory_bytes"]) > 0:
        bpb = float(item["base_peak_memory_bytes"])
        peak_delta = float(item["peak_memory_bytes"]) - bpb
        if peak_ratio is None:
            peak_ratio = float(item["peak_memory_bytes"]) / bpb
    if peak_ratio is not None and float(peak_ratio) > peak_mem_lim and not (peak_delta is not None and peak_delta <= peak_slack_bytes):
        return {
            "status": "REGRESSION",
            "reason": f"MEMORY_REGRESSION: peak memory ratio {float(peak_ratio):.3f}x > {peak_mem_lim:.3f}x limit.",
            "peak_memory_ratio": round(float(peak_ratio), 4),
            **common_meta,
        }, peak_ratio, None, None

    saved_ratio = item.get("saved_memory_ratio")
    saved_delta = None
    if item.get("saved_memory_bytes") and item.get("base_saved_memory_bytes") and float(item["base_saved_memory_bytes"]) > 0:
        bsb = float(item["base_saved_memory_bytes"])
        saved_delta = float(item["saved_memory_bytes"]) - bsb
        if saved_ratio is None:
            saved_ratio = float(item["saved_memory_bytes"]) / bsb
    if saved_ratio is not None and float(saved_ratio) > saved_mem_lim and not (saved_delta is not None and saved_delta <= saved_slack_bytes):
        return {
            "status": "REGRESSION",
            "reason": f"MEMORY_REGRESSION: saved activation memory ratio {float(saved_ratio):.3f}x > {saved_mem_lim:.3f}x limit.",
            "saved_memory_ratio": round(float(saved_ratio), 4),
            **common_meta,
        }, peak_ratio, saved_ratio, None

    plus1_ratio = item.get("canary_plus1_ratio")
    if plus1_ratio is None and item.get("canary_plus1_us") and lat_cur > 0:
        plus1_ratio = float(item["canary_plus1_us"]) / lat_cur
    if plus1_ratio is not None and float(plus1_ratio) > plus1_lim:
        return {
            "status": "REGRESSION",
            "reason": f"CANARY_PLUS1_REGRESSION: +1 unaligned length ratio {float(plus1_ratio):.3f}x > {plus1_lim:.3f}x limit.",
            "canary_plus1_ratio": round(float(plus1_ratio), 4),
            **common_meta,
        }, peak_ratio, saved_ratio, plus1_ratio

    return None, peak_ratio, saved_ratio, plus1_ratio


def _collect_hygiene_blockers(
    item: dict[str, Any],
    cat: str,
    track: str,
    strict: bool,
    require_strict_hygiene: bool,
    zero_ulp_verified: bool,
    bwd_tol_verified: bool,
    peak_ratio: float | None,
    saved_ratio: float | None,
    plus1_ratio: float | None,
    prev_hi: float | None,
    thresholds: dict[str, Any],
) -> list[str]:
    if not (strict and require_strict_hygiene):
        return []
    blockers: list[str] = []
    if track == "forward_0ulp" and not zero_ulp_verified:
        blockers.append("missing forward_0ulp verification (zero_ulp=true / diff_bits=0)")
    if track == "backward_tol" and not bwd_tol_verified:
        blockers.append("missing backward_tol verification (bwd_tol=true / cosine>=0.9999)")
    if peak_ratio is None:
        blockers.append("missing peak_memory_ratio")
    if saved_ratio is None:
        blockers.append("missing saved_memory_ratio")
    if cat != "comm_3d" and plus1_ratio is None:
        blockers.append("missing canary_plus1_ratio")
    if int(item.get("_round", 1) or 0) > 0 and prev_hi is None:
        blockers.append("missing paired vs_prev_ci")
    min_pairs = int(item.get("min_ci_pairs", thresholds.get("min_ci_pairs", 20)) or 20)
    ci_obj = item.get("vs_prev_ci") if isinstance(item.get("vs_prev_ci"), dict) else item.get("vs_base_ci")
    if isinstance(ci_obj, dict) and ci_obj.get("n_pairs") is not None and int(ci_obj["n_pairs"]) < min_pairs:
        blockers.append(f"paired CI n_pairs={int(ci_obj['n_pairs'])} < {min_pairs}")
    return blockers


def _finalize_done_wall(
    wall_reason: str,
    item: dict[str, Any],
    cat: str,
    track: str,
    common_meta: dict[str, Any],
    *,
    hygiene_blockers: list[str],
    req_receipt: bool,
    receipt_ok: bool,
    receipt_detail: str,
    sota_exempt_valid: bool,
    sota_invalid: bool,
    sota_warns: list[str],
    oss_ratio: float | None,
    require_unfused_acct: bool,
    eff_unfused_pct: float | None,
    eff_fusion_gap: float | None,
    achieved_pct: float | None,
    fusion_audit_required: bool,
    judge_doc: dict[str, Any] | None,
    dead_ends: list[dict[str, Any]],
    strict: bool,
    known_target_ids: set[str] | None,
) -> dict[str, Any]:
    """Enforce fail-closed hygiene, receipt, SOTA & fusion_audit before granting DONE_WALL."""
    if hygiene_blockers:
        return {"status": "OPEN", "reason": f"DONE_WALL blocked by strict hygiene: {'; '.join(hygiene_blockers)}.", **common_meta}
    if req_receipt and not receipt_ok:
        return {"status": "OPEN", "reason": f"DONE_WALL blocked: require_benchmark_receipt=true ({receipt_detail}).", **common_meta}
    max_tax_wall = 1.05 if track == "forward_0ulp" else 1.00
    if bool(item.get("sota_required", False)) and not sota_exempt_valid:
        if sota_invalid:
            return {"status": "OPEN", "reason": f"DONE_WALL blocked: invalid oss_sota provenance ({'; '.join(sota_warns)}).", **common_meta}
        if oss_ratio is None:
            return {"status": "OPEN", "reason": "DONE_WALL blocked: sota_required=true requires same-fixture oss_sota (or sota_exempt_reason).", **common_meta}
        if float(oss_ratio) > max_tax_wall:
            return {"status": "OPEN", "reason": f"DONE_WALL blocked: slower than OSS SOTA ({float(oss_ratio):.3f}x > {max_tax_wall:.2f}x).", **common_meta}
    if require_unfused_acct and cat in ("multi_serial", "onchip_coupled") and eff_unfused_pct is None:
        return {
            "status": "OPEN",
            "reason": f"DONE_WALL blocked: require_unfused_accounting=true for '{cat}' requires pre-hoc t_unfused_us / sub_kernels / bytes_unfused before wall sign-off.",
            **common_meta,
            "fusion_audit_status": "missing_unfused_accounting",
            "fusion_audit_verified": False,
        }
    if not fusion_audit_required:
        return {"status": "DONE_WALL", "reason": wall_reason, **common_meta}
    fa_ok, fa_detail, fa_meta = _verify_fusion_audit(item, judge_doc, dead_ends, strict=strict, known_target_ids=known_target_ids)
    meta_fa = {**common_meta, "fusion_audit_meta": fa_meta}
    if not fa_ok:
        meta_fa["fusion_audit_verified"] = False
        meta_fa["fusion_audit_status"] = "failed"
        return {
            "status": "OPEN",
            "reason": (
                f"DONE_WALL blocked by fusion_audit (unfused={float(eff_unfused_pct or 0.0):.1f}%, "
                f"gap={float(eff_fusion_gap or 0.0):.1f}%, achieved={float(achieved_pct or 0.0):.1f}%): {fa_detail}. "
                "Escalate to Fusion (eliminate intermediate HBM) + Intra/Inter-kernel Overlap or submit verified fusion_audit."
            ),
            **meta_fa,
        }
    meta_fa["fusion_audit_verified"] = True
    meta_fa["fusion_audit_status"] = "verified"
    return {"status": "DONE_WALL", "reason": f"{wall_reason} [fusion_audit verified]", **meta_fa}


def _budget_or_continue(
    item: dict[str, Any],
    priority: str,
    has_prof: bool,
    prof_tool: str,
    msg: str,
    meta: dict[str, Any],
    *,
    oss_ok: bool = True,
    req_receipt: bool = False,
    receipt_ok: bool = True,
    fusion_audit_required: bool = False,
    missing_unfused_acct: bool = False,
    hygiene_blockers: list[str] | None = None,
) -> dict[str, Any]:
    budget_max = item.get("budget_accept_rounds")
    budget_used = int(item.get("budget_used_rounds", 0)) + (1 if item.get("route_accepted") else 0)
    meta = {**meta, "budget_used_rounds": budget_used, "budget_accept_rounds": budget_max}
    if budget_max is not None and budget_used >= int(budget_max):
        if priority == "P0":
            return {"status": "BUDGET_ESCALATE", "reason": f"P0 target reached ACCEPT budget ({budget_used}/{budget_max}); human confirmation required. ({msg})", **meta}
        blockers: list[str] = []
        if not oss_ok:
            blockers.append("OSS SOTA gate unmet")
        if not has_prof:
            blockers.append("missing verified profiler artifact")
        if req_receipt and not receipt_ok:
            blockers.append("missing benchmark receipt")
        if fusion_audit_required:
            blockers.append("fusion_audit required")
        if missing_unfused_acct:
            blockers.append("missing required unfused accounting")
        if hygiene_blockers:
            blockers.extend(hygiene_blockers)
        if blockers:
            return {
                "status": "BUDGET_ESCALATE",
                "reason": f"{priority} target reached ACCEPT budget ({budget_used}/{budget_max}) but blocked from DONE_BUDGET ({', '.join(blockers)}); human confirmation required. ({msg})",
                **meta,
            }
        return {"status": "DONE_BUDGET", "reason": f"{priority} target reached ACCEPT budget ({budget_used}/{budget_max}) with SOTA/profiler verified; retiring best version.", **meta}
    return {"status": "OPEN", "reason": f"{msg}" + (f" [Profiler:{prof_tool}]" if has_prof else " [run ncu/nsys]"), **meta}
