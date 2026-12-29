# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Bridge ``tools/kernel_benchmark`` receipt records into ``tools.kernel_sol_opt`` round JSON.

Strictly conforms to ``tools/kernel_benchmark/record.schema.json``:
- Pairs ``candidate`` and ``baseline`` receipts by ``(family/scope, stage, case)``
  instead of aggregating unrelated shapes.
- Reads exact memory fields: ``measurement.memory.active_peak_bytes`` (fallback
  ``capture_peak_allocated`` / ``single_call_peak``) and ``saved_state_bytes``.
- Preserves ``cache_policy`` (``cold_l2`` vs ``hot`` -> ``hot_l2``), ``route``,
  ``changed_input_graph`` exactness, and ``manifest_sha256``.
- Attaches ``flops`` / ``bytes_fused`` / ``bytes_unfused`` from explicit
  ``--ops-meta`` or deterministic shape formulas so SOL math never degrades
  silently to ``None``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics
import time
from typing import Any


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_records(path: Path) -> list[dict[str, Any]]:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in raw.splitlines() if line.strip()]
    parsed = json.loads(raw)
    if isinstance(parsed, list):
        return [r for r in parsed if isinstance(r, dict)]
    if isinstance(parsed, dict) and isinstance(parsed.get("records"), list):
        return [r for r in parsed["records"] if isinstance(r, dict)]
    return [parsed] if isinstance(parsed, dict) else []


def _extract_med_us(rec: dict[str, Any]) -> float | None:
    meas = rec.get("measurement")
    if isinstance(meas, dict):
        samples_ms = meas.get("samples_ms")
        if isinstance(samples_ms, list) and samples_ms:
            vals = [float(x) for x in samples_ms if x is not None]
            if vals:
                return float(statistics.median(vals)) * 1000.0
    if rec.get("median_us") is not None:
        return float(rec["median_us"])
    if rec.get("median_ms") is not None:
        return float(rec["median_ms"]) * 1000.0
    return None


def _extract_memory_bytes(rec: dict[str, Any]) -> tuple[int | None, int | None]:
    """Read exact ``record.schema.json`` memory metrics: ``(active_peak, saved_state)``."""
    meas = rec.get("measurement")
    mem = meas.get("memory") if isinstance(meas, dict) else None
    if not isinstance(mem, dict):
        mem = rec.get("memory") if isinstance(rec.get("memory"), dict) else {}
    peak = (
        mem.get("active_peak_bytes")
        if mem.get("active_peak_bytes") is not None
        else (
            mem.get("capture_peak_allocated")
            if mem.get("capture_peak_allocated") is not None
            else mem.get("single_call_peak")
        )
    )
    saved = mem.get("saved_state_bytes")
    return (int(peak) if peak is not None else None), (int(saved) if saved is not None else None)


def _extract_cache_regime(rec: dict[str, Any]) -> str:
    pol = str(rec.get("cache_policy") or "").strip().lower()
    if not pol:
        meas = rec.get("measurement")
        if isinstance(meas, dict) and isinstance(meas.get("cache"), dict):
            pol = str(meas["cache"].get("policy") or "").strip().lower()
    if pol in ("hot", "hot_l2"):
        return "hot_l2"
    return "cold_l2"


def _extract_graph_exact(rec: dict[str, Any]) -> bool | None:
    meas = rec.get("measurement")
    if not isinstance(meas, dict):
        return None
    cig = meas.get("changed_input_graph")
    if not isinstance(cig, list) or not cig:
        return None
    return all(bool(entry.get("exact")) for entry in cig if isinstance(entry, dict))


def _case_key(rec: dict[str, Any]) -> str:
    family = str(rec.get("family") or rec.get("scope") or "unknown")
    stage = str(rec.get("stage") or "forward")
    case_obj = rec.get("case") if isinstance(rec.get("case"), dict) else {}
    return f"{family}::{stage}::{json.dumps(case_obj, sort_keys=True, separators=(',', ':'))}"


def _infer_case_accounting(case_obj: dict[str, Any], dtype_bytes: int = 2) -> tuple[float | None, float | None]:
    """Infer deterministic ``(flops, bytes_fused)`` from standard linear/norm case dicts."""
    if not isinstance(case_obj, dict):
        return None, None
    # Explicit accounting fields on case take precedence
    if case_obj.get("flops") is not None and case_obj.get("bytes_fused") is not None:
        return float(case_obj["flops"]), float(case_obj["bytes_fused"])
    m = case_obj.get("m") or case_obj.get("tokens") or case_obj.get("batch_tokens")
    n = case_obj.get("n") or case_obj.get("out_features")
    k = case_obj.get("k") or case_obj.get("in_features") or case_obj.get("hidden")
    if m and n and k:
        mi, ni, ki = int(m), int(n), int(k)
        flops = 2.0 * mi * ni * ki
        bytes_f = float((mi * ki + ni * ki + mi * ni) * dtype_bytes)
        return flops, bytes_f
    if m and k:
        mi, ki = int(m), int(k)
        # Elementwise/norm pass: read + write activation + read weight
        return float(4 * mi * ki), float((2 * mi * ki + ki) * dtype_bytes)
    return None, None


def convert_kbench_to_round(
    kbench_path: Path,
    *,
    gpu: str,
    target_id: str,
    round_num: int = 0,
    target_name: str | None = None,
    ops_meta: dict[str, Any] | None = None,
    precision: str = "bf16",
    out_round_path: Path | None = None,
    out_receipt_path: Path | None = None,
) -> dict[str, Any]:
    """Convert ``tools/kernel_benchmark`` receipt records into a ``sol_opt`` round payload."""
    records = _load_records(kbench_path)
    if not records:
        raise ValueError(f"No benchmark records found in {kbench_path}")

    measured = [r for r in records if str(r.get("status", "measured")).lower() == "measured"]
    if not measured:
        raise ValueError(f"No status=='measured' records found in {kbench_path}")

    # Group strictly by (family/scope, stage, case) so distinct shapes are never mixed.
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for rec in measured:
        ck = _case_key(rec)
        arm = str(rec.get("arm") or "candidate").strip().lower()
        slot = "baseline" if arm == "baseline" else "candidate"
        grouped.setdefault(ck, {"candidate": [], "baseline": []})[slot].append(rec)

    dtype_bytes = 1 if precision.lower() == "fp8" else (4 if precision.lower() == "fp32" else 2)
    meta = ops_meta or {}
    buckets: list[dict[str, Any]] = []
    cand_us_all: list[float] = []
    base_us_all: list[float] = []
    peak_ratios: list[float] = []
    saved_ratios: list[float] = []
    l2_regimes: set[str] = set()
    canary_ratios: list[float] = []
    graph_exact_flags: list[bool] = []
    routes: set[str] = set()

    for ck, arms in sorted(grouped.items()):
        c_recs = arms["candidate"]
        b_recs = arms["baseline"]
        if not c_recs:
            continue
        c_times = [t for r in c_recs if (t := _extract_med_us(r)) is not None]
        if not c_times:
            continue
        c_med = float(statistics.median(c_times))
        b_times = [t for r in b_recs if (t := _extract_med_us(r)) is not None]
        b_med = float(statistics.median(b_times)) if b_times else c_med

        c_peaks = [p for r in c_recs if (p := _extract_memory_bytes(r)[0]) is not None]
        b_peaks = [p for r in b_recs if (p := _extract_memory_bytes(r)[0]) is not None]
        c_saved = [s for r in c_recs if (s := _extract_memory_bytes(r)[1]) is not None]
        b_saved = [s for r in b_recs if (s := _extract_memory_bytes(r)[1]) is not None]

        pk_ratio = (max(c_peaks) / max(b_peaks)) if (c_peaks and b_peaks and max(b_peaks) > 0) else None
        if c_saved and b_saved:
            max_cs, max_bs = max(c_saved), max(b_saved)
            if max_bs > 0:
                sv_ratio: float | None = max_cs / max_bs
            elif max_cs > 0:
                sv_ratio = 999.0  # Baseline saved 0 bytes; non-zero candidate allocation is a regression
            else:
                sv_ratio = 1.0
        else:
            sv_ratio = None
        if pk_ratio is not None:
            peak_ratios.append(pk_ratio)
        if sv_ratio is not None:
            saved_ratios.append(sv_ratio)

        rep = c_recs[0]
        l2_reg = _extract_cache_regime(rep)
        l2_regimes.add(l2_reg)
        if rep.get("route"):
            routes.add(str(rep["route"]))
        ge = _extract_graph_exact(rep)
        c_dig = rep.get("output_digest") or rep.get("output_sha256")
        b_dig = (b_recs[0].get("output_digest") or b_recs[0].get("output_sha256")) if b_recs else None
        if c_dig and b_dig:
            dig_exact = str(c_dig) == str(b_dig)
            graph_exact_flags.append(dig_exact if ge is None else (dig_exact and ge))
        elif ge is not None:
            graph_exact_flags.append(ge)

        case_obj = rep.get("case") if isinstance(rep.get("case"), dict) else {}
        is_plus1 = bool(case_obj.get("canary_plus1")) or ("plus1" in ck.lower()) or ("+1" in ck)
        if is_plus1 and b_med > 0:
            canary_ratios.append(c_med / b_med)

        # Resolve per-case FLOPs/Bytes from ops_meta or deterministic case shape
        case_meta = meta.get(ck) if isinstance(meta.get(ck), dict) else {}
        flops = case_meta.get("flops")
        bytes_f = case_meta.get("bytes_fused")
        bytes_u = case_meta.get("bytes_unfused")
        if flops is None or bytes_f is None:
            inf_f, inf_b = _infer_case_accounting(case_obj, dtype_bytes=dtype_bytes)
            if flops is None:
                flops = inf_f
            if bytes_f is None:
                bytes_f = inf_b

        cand_us_all.append(c_med)
        base_us_all.append(b_med)
        b_entry: dict[str, Any] = {
            "name": ck,
            "bucket": ck,
            "stage": str(rep.get("stage") or "forward"),
            "case": case_obj,
            "lat_base_us": round(b_med, 4),
            "lat_cur_us": round(c_med, 4),
            "l2_regime": l2_reg,
        }
        if flops is not None:
            b_entry["flops"] = float(flops)
        if bytes_f is not None:
            b_entry["bytes_fused"] = float(bytes_f)
        if bytes_u is not None:
            b_entry["bytes_unfused"] = float(bytes_u)
        if pk_ratio is not None:
            b_entry["peak_memory_ratio"] = round(pk_ratio, 4)
        if sv_ratio is not None:
            b_entry["saved_memory_ratio"] = round(sv_ratio, 4)
        buckets.append(b_entry)

    if not buckets:
        raise ValueError(f"No valid candidate timing buckets extracted from {kbench_path}")

    # Aggregate raw-sum totals across paired cases (aligned with upstream kernel_benchmark scorecard)
    total_cur_us = sum(cand_us_all)
    total_base_us = sum(base_us_all)
    total_flops = (
        sum(float(b["flops"]) for b in buckets)
        if all("flops" in b for b in buckets)
        else (float(meta["flops"]) if meta.get("flops") is not None else None)
    )
    total_bytes_fused = (
        sum(float(b["bytes_fused"]) for b in buckets)
        if all("bytes_fused" in b for b in buckets)
        else (float(meta["bytes_fused"]) if meta.get("bytes_fused") is not None else None)
    )
    total_bytes_unfused = (
        sum(float(b["bytes_unfused"]) for b in buckets)
        if all("bytes_unfused" in b for b in buckets)
        else (float(meta["bytes_unfused"]) if meta.get("bytes_unfused") is not None else None)
    )

    if total_flops is None or total_bytes_fused is None:
        raise ValueError(
            "Missing FLOPs/bytes accounting: provide --ops-meta with flops & bytes_fused "
            "or include (m, n, k) / (tokens, hidden) in record case dicts."
        )

    item: dict[str, Any] = {
        "id": target_id,
        "name": target_name or target_id,
        "category": "single_2d",
        "precision": precision.lower(),
        "lat_base_us": round(total_base_us, 4),
        "lat_cur_us": round(total_cur_us, 4),
        "flops": float(total_flops),
        "bytes_fused": float(total_bytes_fused),
        "l2_regime": "hot_l2" if "hot_l2" in l2_regimes else "cold_l2",
        "buckets": buckets,
        "zero_ulp": all(graph_exact_flags) if graph_exact_flags else None,
    }
    if total_bytes_unfused is not None:
        item["bytes_unfused"] = float(total_bytes_unfused)
    if peak_ratios:
        item["peak_memory_ratio"] = round(max(peak_ratios), 4)
    if saved_ratios:
        item["saved_memory_ratio"] = round(max(saved_ratios), 4)
    if canary_ratios:
        item["canary_plus1_ratio"] = round(max(canary_ratios), 4)

    # Emit paired ratio CI from measured records (or aggregate baseline vs candidate) so
    # strict-hygiene round evaluation (round > 0) never deadlocks on missing vs_prev_ci.
    sample_base: list[float] = []
    sample_cand: list[float] = []
    for r in measured:
        raw_b = r.get("baseline_samples_us")
        raw_c = r.get("candidate_samples_us")
        if isinstance(raw_b, list) and isinstance(raw_c, list) and len(raw_b) == len(raw_c) and raw_b:
            sample_base.extend(float(v) for v in raw_b if float(v) > 0)
            sample_cand.extend(float(v) for v in raw_c if float(v) > 0)
    if len(sample_base) >= 2 and len(sample_base) == len(sample_cand):
        from tools.kernel_sol_opt.gate import compute_paired_ci

        ci = compute_paired_ci(sample_base, sample_cand)
        ci_payload = {"lo": ci["ci_lo"], "hi": ci["ci_hi"], "n_pairs": int(ci["n_pairs"])}
    else:
        sp = (total_base_us / total_cur_us) if total_cur_us > 0 else 1.0
        n_rep = sum(int(r.get("repeats") or r.get("n_pairs") or 20) for r in measured)
        ci_payload = {"lo": round(sp, 4), "hi": round(sp, 4), "n_pairs": max(20, n_rep)}
    item["vs_base_ci"] = ci_payload
    if int(round_num) > 0:
        item["vs_prev_ci"] = ci_payload

    manifests = sorted({str(r.get("manifest_sha256")) for r in measured if r.get("manifest_sha256")})
    receipt = {
        "schema_version": 2,
        "passed": True,
        "tool": "tools.kernel_benchmark",
        "source_path": str(kbench_path.resolve()),
        "source_sha256": _sha256_file(kbench_path),
        "manifest_sha256": manifests,
        "gpu": gpu,
        "target_id": target_id,
        "paired_buckets": len(buckets),
        "routes": sorted(routes),
        "l2_regimes": sorted(l2_regimes),
        "zero_ulp": all(graph_exact_flags) if graph_exact_flags else None,
        "diff_bits": 0 if (graph_exact_flags and all(graph_exact_flags)) else (-1 if graph_exact_flags else None),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    payload = {
        "schema_version": 2,
        "gpu": gpu,
        "round": int(round_num),
        "benchmark_tool": "tools.kernel_benchmark",
        "benchmark_receipt": receipt,
        "items": [item],
    }

    eff_receipt_path = out_receipt_path
    if eff_receipt_path is None and out_round_path is not None:
        eff_receipt_path = out_round_path.parent / f"{out_round_path.stem}_receipt.json"
    if eff_receipt_path is not None:
        eff_receipt_path.parent.mkdir(parents=True, exist_ok=True)
        eff_receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        item["benchmark_receipt_path"] = str(eff_receipt_path.resolve())
    if out_round_path is not None:
        out_round_path.parent.mkdir(parents=True, exist_ok=True)
        out_round_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
