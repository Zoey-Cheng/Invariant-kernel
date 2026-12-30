# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Bridge ``tools/kernel_benchmark`` receipt records into ``tools.kernel_sol_opt`` round JSON."""
from __future__ import annotations

import json
from pathlib import Path
import statistics
import time
from typing import Any

from tools._common import sha256_file as _sha256_file
from tools.kernel_sol_opt.step4_merge.gate import compute_paired_ci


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


def _extract_samples_us(rec: dict[str, Any]) -> list[float]:
    meas = rec.get("measurement")
    if isinstance(meas, dict) and isinstance(meas.get("samples_ms"), list):
        return [float(x) * 1000.0 for x in meas["samples_ms"] if x is not None and float(x) > 0]
    return []


def _extract_med_us(rec: dict[str, Any]) -> float | None:
    if samps := _extract_samples_us(rec):
        return float(statistics.median(samps))
    if rec.get("median_us") is not None:
        return float(rec["median_us"])
    return float(rec["median_ms"]) * 1000.0 if rec.get("median_ms") is not None else None


def _extract_memory_bytes(rec: dict[str, Any]) -> tuple[int | None, int | None]:
    meas = rec.get("measurement")
    mem = (meas.get("memory") if isinstance(meas, dict) else None) or rec.get("memory")
    if not isinstance(mem, dict):
        return None, None
    peak = next((mem[k] for k in ("active_peak_bytes", "capture_peak_allocated", "single_call_peak") if mem.get(k) is not None), None)
    saved = mem.get("saved_state_bytes")
    return (int(peak) if peak is not None else None), (int(saved) if saved is not None else None)


def _extract_cache_regime(rec: dict[str, Any]) -> str:
    pol = str(rec.get("cache_policy") or "").strip().lower()
    if not pol and isinstance(rec.get("measurement"), dict) and isinstance(rec["measurement"].get("cache"), dict):
        pol = str(rec["measurement"]["cache"].get("policy") or "").strip().lower()
    return "hot_l2" if pol in ("hot", "hot_l2") else "cold_l2"


def _extract_graph_exact(rec: dict[str, Any]) -> bool | None:
    cig = rec.get("measurement", {}).get("changed_input_graph") if isinstance(rec.get("measurement"), dict) else None
    return all(bool(e.get("exact")) for e in cig if isinstance(e, dict)) if (isinstance(cig, list) and cig) else None


def _case_key(rec: dict[str, Any]) -> str:
    case_obj = rec.get("case") if isinstance(rec.get("case"), dict) else {}
    return f"{rec.get('family') or rec.get('scope') or 'unknown'}::{rec.get('stage') or 'forward'}::{json.dumps(case_obj, sort_keys=True, separators=(',', ':'))}"


def _infer_case_accounting(case_obj: dict[str, Any], dtype_bytes: int = 2) -> tuple[float | None, float | None]:
    if not isinstance(case_obj, dict):
        return None, None
    if case_obj.get("flops") is not None and case_obj.get("bytes_fused") is not None:
        return float(case_obj["flops"]), float(case_obj["bytes_fused"])
    m = case_obj.get("m") or case_obj.get("tokens") or case_obj.get("batch_tokens")
    n = case_obj.get("n") or case_obj.get("out_features")
    k = case_obj.get("k") or case_obj.get("in_features") or case_obj.get("hidden")
    if m and n and k:
        mi, ni, ki = int(m), int(n), int(k)
        return 2.0 * mi * ni * ki, float((mi * ki + ni * ki + mi * ni) * dtype_bytes)
    if m and k:
        mi, ki = int(m), int(k)
        return float(4 * mi * ki), float((2 * mi * ki + ki) * dtype_bytes)
    return None, None


def _aggregate_paired_ci(case_pairs: list[tuple[list[float], list[float]]]) -> dict[str, Any] | None:
    """Aggregate paired samples across cases by iteration index (preserves true n_pairs == min_n)."""
    if not case_pairs:
        return None
    min_n = min(len(bs) for bs, _ in case_pairs)
    if min_n < 2:
        return None
    b_agg = [sum(bs[i] for bs, _ in case_pairs) for i in range(min_n)]
    c_agg = [sum(cs[i] for _, cs in case_pairs) for i in range(min_n)]
    ci = compute_paired_ci(b_agg, c_agg)
    return {"lo": ci["ci_lo"], "hi": ci["ci_hi"], "n_pairs": int(ci["n_pairs"])}


def _collect_record_pairs(records: list[dict[str, Any]], base_key: str, cand_key: str, *, fallback_samples: bool = False) -> list[tuple[list[float], list[float]]]:
    out: list[tuple[list[float], list[float]]] = []
    for r in records:
        if str(r.get("arm") or "").strip().lower() != "candidate":
            continue
        rb, rc = r.get(base_key), r.get(cand_key) or (_extract_samples_us(r) if fallback_samples else None)
        if isinstance(rb, list) and isinstance(rc, list) and len(rb) == len(rc) and rb:
            pairs = [(float(bv), float(cv)) for bv, cv in zip(rb, rc) if float(bv) > 0 and float(cv) > 0]
            if len(pairs) >= 2:
                out.append(([p[0] for p in pairs], [p[1] for p in pairs]))
    return out


def convert_kbench_to_round(
    kbench_path: Path, *, gpu: str, target_id: str, round_num: int = 0, target_name: str | None = None,
    ops_meta: dict[str, Any] | None = None, precision: str = "bf16",
    out_round_path: Path | None = None, out_receipt_path: Path | None = None,
    prev_kbench_path: Path | None = None, hypothesis_id: str | None = None,
    profiler_path: str | None = None, profiler_tool: str = "ncu",
    parent_round_id: int | None = None, commit_sha: str | None = None,
) -> dict[str, Any]:
    records = _load_records(kbench_path)
    measured = [r for r in records if str(r.get("status", "measured")).lower() == "measured"]
    if not measured:
        raise ValueError(f"No status=='measured' records found in {kbench_path}")

    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for idx, rec in enumerate(measured):
        raw_arm = rec.get("arm")
        arm = str(raw_arm).strip().lower() if raw_arm is not None else ""
        if arm not in ("candidate", "baseline"):
            raise ValueError(f"Record[{idx}] in {kbench_path} has missing/invalid arm={raw_arm!r}; expected 'candidate' or 'baseline'")
        grouped.setdefault(_case_key(rec), {"candidate": [], "baseline": []})[arm].append(rec)

    dtype_b = 1 if precision.lower() == "fp8" else (4 if precision.lower() == "fp32" else 2)
    meta = ops_meta or {}
    buckets, cand_all, base_all, per_case_pairs = [], [], [], []
    peak_ratios, saved_ratios, canary_ratios, exact_flags = [], [], [], []
    l2_regimes, routes = set(), set()

    for ck, arms in sorted(grouped.items()):
        c_recs, b_recs = arms["candidate"], arms["baseline"]
        c_times = [t for r in c_recs if (t := _extract_med_us(r)) is not None]
        if not c_recs or not c_times:
            continue
        c_med = float(statistics.median(c_times))
        b_times = [t for r in b_recs if (t := _extract_med_us(r)) is not None]
        b_ci_payload: dict[str, Any] | None = None
        if not b_times:
            if int(round_num) > 0:
                raise ValueError(f"Missing baseline record for case {ck!r} at round {round_num} in {kbench_path}")
            b_med = c_med
        else:
            b_med = float(statistics.median(b_times))
            bs = [s for r in b_recs for s in _extract_samples_us(r)]
            cs = [s for r in c_recs for s in _extract_samples_us(r)]
            if (n_pair := min(len(bs), len(cs))) >= 2:
                per_case_pairs.append((bs[:n_pair], cs[:n_pair]))
                b_ci = compute_paired_ci(bs[:n_pair], cs[:n_pair])
                b_ci_payload = {"lo": b_ci["ci_lo"], "hi": b_ci["ci_hi"], "n_pairs": int(b_ci["n_pairs"])}

        c_pk = [p for r in c_recs if (p := _extract_memory_bytes(r)[0]) is not None]
        b_pk = [p for r in b_recs if (p := _extract_memory_bytes(r)[0]) is not None]
        c_sv = [s for r in c_recs if (s := _extract_memory_bytes(r)[1]) is not None]
        b_sv = [s for r in b_recs if (s := _extract_memory_bytes(r)[1]) is not None]
        pk_r = (max(c_pk) / max(b_pk)) if (c_pk and b_pk and max(b_pk) > 0) else None
        sv_r = ((max(c_sv) / max(b_sv)) if max(b_sv) > 0 else (999.0 if max(c_sv) > 0 else 1.0)) if (c_sv and b_sv) else None
        if pk_r is not None:
            peak_ratios.append(pk_r)
        if sv_r is not None:
            saved_ratios.append(sv_r)

        rep = c_recs[0]
        l2_reg = _extract_cache_regime(rep)
        l2_regimes.add(l2_reg)
        if rep.get("route"):
            routes.add(str(rep["route"]))
        ge = _extract_graph_exact(rep)
        c_dig, b_dig = rep.get("output_digest") or rep.get("output_sha256"), ((b_recs[0].get("output_digest") or b_recs[0].get("output_sha256")) if b_recs else None)
        if c_dig and b_dig:
            exact_flags.append((str(c_dig) == str(b_dig)) and (ge is not False))
        elif ge is not None:
            exact_flags.append(ge)

        case_obj = rep.get("case") if isinstance(rep.get("case"), dict) else {}
        is_p1 = bool(case_obj.get("canary_plus1")) or ("plus1" in ck.lower()) or ("+1" in ck)
        if is_p1 and b_med > 0:
            canary_ratios.append(c_med / b_med)

        cmeta = meta.get(ck) if isinstance(meta.get(ck), dict) else {}
        inf_f, inf_b = _infer_case_accounting(case_obj, dtype_bytes=dtype_b)
        flops, bytes_f, bytes_u = cmeta.get("flops") if cmeta.get("flops") is not None else inf_f, cmeta.get("bytes_fused") if cmeta.get("bytes_fused") is not None else inf_b, cmeta.get("bytes_unfused")

        cand_all.append(c_med)
        base_all.append(b_med)
        b_entry: dict[str, Any] = {
            "name": ck, "bucket": ck, "stage": str(rep.get("stage") or "forward"), "case": case_obj,
            "lat_base_us": round(b_med, 4), "lat_cur_us": round(c_med, 4), "l2_regime": l2_reg,
            **({"flops": float(flops)} if flops is not None else {}),
            **({"bytes_fused": float(bytes_f)} if bytes_f is not None else {}),
            **({"bytes_unfused": float(bytes_u)} if bytes_u is not None else {}),
            **({"peak_memory_ratio": round(pk_r, 4)} if pk_r is not None else {}),
            **({"saved_memory_ratio": round(sv_r, 4)} if sv_r is not None else {}),
            **({"vs_base_ci": b_ci_payload} if b_ci_payload is not None else {}),
            **({"canary_plus1": True} if is_p1 else {}),
        }
        buckets.append(b_entry)

    if not buckets:
        raise ValueError(f"No valid candidate timing buckets extracted from {kbench_path}")

    tot_f = sum(float(b["flops"]) for b in buckets) if all("flops" in b for b in buckets) else (float(meta["flops"]) if meta.get("flops") is not None else None)
    tot_bf = sum(float(b["bytes_fused"]) for b in buckets) if all("bytes_fused" in b for b in buckets) else (float(meta["bytes_fused"]) if meta.get("bytes_fused") is not None else None)
    tot_bu = sum(float(b["bytes_unfused"]) for b in buckets) if all("bytes_unfused" in b for b in buckets) else (float(meta["bytes_unfused"]) if meta.get("bytes_unfused") is not None else None)
    if tot_f is None or tot_bf is None:
        raise ValueError("Missing FLOPs/bytes accounting: provide --ops-meta or (m, n, k)/(tokens, hidden) in case dicts.")

    item: dict[str, Any] = {
        "id": target_id, "name": target_name or target_id, "category": "single_2d", "precision": precision.lower(),
        "lat_base_us": round(sum(base_all), 4), "lat_cur_us": round(sum(cand_all), 4),
        "flops": float(tot_f), "bytes_fused": float(tot_bf),
        "l2_regime": "hot_l2" if "hot_l2" in l2_regimes else "cold_l2", "buckets": buckets,
        "zero_ulp": all(exact_flags) if exact_flags else None,
        **({"hypothesis_id": str(hypothesis_id).strip()} if hypothesis_id and str(hypothesis_id).strip() else {}),
        **({"profiler_artifact": {"tool": profiler_tool, "path": str(profiler_path)}} if profiler_path else {}),
        **({"parent_round_id": int(parent_round_id)} if parent_round_id is not None else {}),
        **({"commit_sha": str(commit_sha).strip()} if commit_sha and str(commit_sha).strip() else {}),
        **({"bytes_unfused": float(tot_bu)} if tot_bu is not None else {}),
        **({"peak_memory_ratio": round(max(peak_ratios), 4)} if peak_ratios else {}),
        **({"saved_memory_ratio": round(max(saved_ratios), 4)} if saved_ratios else {}),
        **({"canary_plus1_ratio": round(max(canary_ratios), 4)} if canary_ratios else {}),
    }

    base_ci = _aggregate_paired_ci(per_case_pairs if len(per_case_pairs) == len(buckets) else _collect_record_pairs(measured, "baseline_samples_us", "candidate_samples_us"))
    if base_ci is not None:
        item["vs_base_ci"] = base_ci
        if int(round_num) == 1:
            item["vs_prev_ci"] = dict(base_ci)
    if int(round_num) >= 2:
        prev_pairs = _collect_record_pairs(measured, "prev_samples_us", "candidate_samples_us", fallback_samples=True)
        if not prev_pairs and prev_kbench_path is not None:
            if not prev_kbench_path.is_file():
                raise FileNotFoundError(f"Previous round kbench file not found: {prev_kbench_path}")
            prev_recs = [r for r in _load_records(prev_kbench_path) if str(r.get("status", "measured")).lower() == "measured" and str(r.get("arm") or "").strip().lower() == "candidate"]
            prev_by_case: dict[str, list[float]] = {}
            for pr in prev_recs:
                prev_by_case.setdefault(_case_key(pr), []).extend(_extract_samples_us(pr))
            b_by_ck = {b["name"]: b for b in buckets}
            for ck, arms in sorted(grouped.items()):
                ps = prev_by_case.get(ck) or []
                cs = [s for r in arms["candidate"] for s in _extract_samples_us(r)]
                if (np := min(len(ps), len(cs))) >= 2:
                    prev_pairs.append((ps[:np], cs[:np]))
                    if ck in b_by_ck:
                        pci = compute_paired_ci(ps[:np], cs[:np])
                        b_by_ck[ck]["vs_prev_ci"] = {"lo": pci["ci_lo"], "hi": pci["ci_hi"], "n_pairs": int(pci["n_pairs"])}
            if len(prev_pairs) != len(buckets):
                raise ValueError(f"prev_kbench_path {prev_kbench_path} matched only {len(prev_pairs)}/{len(buckets)} cases; refusing skewed vs_prev_ci.")
        if prev_ci := _aggregate_paired_ci(prev_pairs):
            item["vs_prev_ci"] = prev_ci

    man_shas = sorted({str(r["manifest_sha256"]) for r in measured if r.get("manifest_sha256")})
    receipt = {
        "schema_version": 2, "passed": True, "tool": "tools.kernel_benchmark",
        "source_path": str(kbench_path.resolve()), "source_sha256": _sha256_file(kbench_path),
        "manifest_sha256": (man_shas[0] if len(man_shas) == 1 else man_shas) if man_shas else None,
        "gpu": gpu, "target_id": target_id, "paired_buckets": len(buckets), "routes": sorted(routes),
        "l2_regimes": sorted(l2_regimes), "zero_ulp": all(exact_flags) if exact_flags else None,
        "diff_bits": 0 if (exact_flags and all(exact_flags)) else (-1 if exact_flags else None),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    payload = {"schema_version": 2, "gpu": gpu, "round": int(round_num), "benchmark_tool": "tools.kernel_benchmark", "benchmark_receipt": receipt, "items": [item]}

    eff_rp = out_receipt_path or (out_round_path.parent / f"{out_round_path.stem}_receipt.json" if out_round_path else None)
    if eff_rp is not None:
        eff_rp.parent.mkdir(parents=True, exist_ok=True)
        eff_rp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        item["benchmark_receipt_path"] = str(eff_rp.resolve())
    if out_round_path is not None:
        out_round_path.parent.mkdir(parents=True, exist_ok=True)
        out_round_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
