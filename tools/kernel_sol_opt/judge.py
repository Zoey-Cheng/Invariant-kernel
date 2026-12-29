# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Fail-closed 2D+3D Roofline Judge (v6: 1 Intercept + 3 Exits).

Fixes all Round 1 & Round 2 verified defects:
- F2: Ledger-aware evaluation (inherits LOCKED, skips QUEUED/R0_PENDING, merges contract
      op_subtype/precision/budget, writes input_path + full plot fields into summary).
- F3/B2: Default fail-closed (requires real disk profiler SHA & Judge signoff JSON; rejects
      self-reported hypothesis_history when ledger exists; checks SOTA ratio).
- F5: 2D FLOOR_INVALIDATED excludes t_floor; R0 rescaled to practical axis.
- B4: 3D FLOOR_INVALIDATED checks theoretical floor (or explicit empirical floor), NOT practical 450 GB/s.
- R2-1: Splits `vs_base_ci` (vs R0) and `vs_prev_ci` (vs previous best); REGRESSION checks min < 0.99;
      DONE_WALL reads ONLY `vs_prev_ci` + verified `dead_ends.jsonl` filtered by (id, gpu, floor_revision).
- R2-2: Per-item `floor_revision` filtering so one target's floor bump never wipes sibling targets.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from tools.kernel_sol_opt.fusion import (
    FORBIDDEN_EVIDENCE_PHRASES as _FORBIDDEN_EVIDENCE_PHRASES,
    NON_FUSIBLE_REASON_CODES as _NON_FUSIBLE_REASON_CODES,
    OVERLAP_MECHANISMS as _OVERLAP_MECHANISMS,
    is_valid_audit_text as _is_valid_audit_text,
    verify_fusion_audit as _verify_fusion_audit,
)
from tools.kernel_sol_opt.gate import (
    VALID_PROF_TOOLS as _VALID_PROF_TOOLS,
    extract_profiler_evidence as _extract_profiler_evidence,
    sha256_file,
)
from tools.kernel_sol_opt._io import CLEARED_STATUSES, atomic_write_text
from tools.kernel_sol_opt.sol import compute_item_sol, load_gpu_specs, scale_theo_to_practical

_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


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
        except Exception as exc:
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
        except Exception:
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
    """Read verified dead-end hypotheses filtered strictly by (target_id, gpu, floor_revision) [R2-1].

    Returns `(verified_records, skipped_diagnostics)` so non-profiler or malformed entries are
    surfaced clearly instead of silently dropped.
    """
    if not dead_ends_path or not dead_ends_path.is_file():
        return [], []
    out: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for idx, line in enumerate(dead_ends_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except Exception:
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
    """Check wall stagnation ONLY via incremental `vs_prev_ci` across distinct hypotheses [R2-1, F3].

    Key invariants:
    - R0 / baseline rounds (`round == 0` or `is_baseline: true`) establish baseline latency only
      and never count as a stalled optimization hypothesis.
    - Regressed rounds (`vs_prev_ci.hi < 0.99` or latency regression) never count as stalled
      hypotheses and never overwrite `prev_lat`/`prev_ratio`.
    - In strict mode, historical rounds without verified profiler evidence cannot satisfy wall stall.
    """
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
        is_r0 = (e_round == 0) or bool(entry.get("is_baseline", False))

        if is_r0:
            if lat > 0:
                prev_lat = lat
            if ratio is not None:
                prev_ratio = float(ratio)
            latest_is_real_win = False
            continue

        # Detect signoff replay of the exact same unchanged best point (lat/ratio unchanged vs previous round)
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
                prof_ok = True
                p_sha: str | None = None
                if strict and gain_ub < wall_delta_pct:
                    prof_ok, _, _, p_sha = _extract_profiler_evidence(entry, strict=True)
                if prof_ok:
                    hist_attempts.append((hyp, gain_ub, e_round, p_sha))
        if lat > 0:
            prev_lat = lat
        if ratio is not None:
            prev_ratio = float(ratio)

    # Check whether verified dead-ends strictly post-date the last winning round
    post_win_dead_ends = [
        de for de in dead_ends if de.get("round") is not None and int(de["round"]) > last_win_round
    ]
    # Latest submitted round broke through with a real incremental gain and no newer dead-ends exist -> NEVER stalled!
    if latest_is_real_win and len(post_win_dead_ends) < min_distinct_hyps:
        return False, []

    # Merge eligible history attempts and dead-ends in chronological order so undated
    # historical dead-ends never shadow newer post-win attempts in `[-min_distinct_hyps:]`.
    # In strict mode, distinct hypothesis_ids reusing the exact same profiler_sha collapse into 1.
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
        if e_round <= last_win_round and gain_ub >= wall_delta_pct:
            continue
        if e_round < last_win_round:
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
    stalled_hyps: list[tuple[str, float]] = [(h, g) for _, _, h, g, _ in ordered]

    if len(stalled_hyps) < min_distinct_hyps:
        return False, [h for h, _ in stalled_hyps]
    recent = stalled_hyps[-min_distinct_hyps:]
    return all(g < wall_delta_pct for _, g in recent), [h for h, _ in recent]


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
    budget_used = int(item.get("budget_used_rounds", 0))
    if item.get("route_accepted"):
        budget_used += 1
    meta = {**meta, "budget_used_rounds": budget_used, "budget_accept_rounds": budget_max}
    if budget_max is not None and budget_used >= int(budget_max):
        if priority == "P0":
            return {
                "status": "BUDGET_ESCALATE",
                "reason": f"P0 target reached ACCEPT budget ({budget_used}/{budget_max}); human confirmation required. ({msg})",
                **meta,
            }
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
        return {
            "status": "DONE_BUDGET",
            "reason": f"{priority} target reached ACCEPT budget ({budget_used}/{budget_max}) with SOTA/profiler verified; retiring best version.",
            **meta,
        }
    return {
        "status": "OPEN",
        "reason": f"{msg}" + (f" [Profiler:{prof_tool}]" if has_prof else " [run ncu/nsys]"),
        **meta,
    }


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
    cat = str(item.get("category", "single_2d"))
    track = str(item.get("track", "forward_0ulp"))
    priority = str(item.get("priority", "P1")).upper()
    e2e_share = max(1e-4, float(item.get("e2e_share", 0.1)))
    floor_rev = int(item.get("floor_revision", 1))

    if str(item.get("base_class", "")).lower() == "small_ref":
        return {
            "status": "OPEN",
            "reason": "base_class='small_ref' targets are 0-ULP reference only and must not enter S2 speed tuning.",
            "speedup": 1.0,
            "floor_revision": floor_rev,
        }

    lat_base = float(item.get("lat_base_us", 0.0))
    lat_cur = float(item.get("lat_cur_us", 0.0))
    speedup = (lat_base / lat_cur) if (lat_base > 0 and lat_cur > 0) else float(item.get("speedup", 1.0))

    base_lo, base_hi = _read_ci(item.get("vs_base_ci"), item.get("ci_lo"), item.get("ci_hi"))
    prev_lo, prev_hi = _read_ci(item.get("vs_prev_ci"), item.get("prev_ci_lo"), item.get("prev_ci_hi"))

    if item.get("blocked_external") and not (strict and has_ledger):
        bev = str(item.get("blocker_evidence") or "").strip()
        if len(bev) >= 16:
            return {
                "status": "BLOCKED_EXTERNAL",
                "reason": f"Verified external blocker: {bev}",
                "speedup": speedup,
                "floor_revision": floor_rev,
                "blocker_evidence": bev,
            }

    computed = compute_item_sol(item, gpu_spec)
    t_floor_us = float(computed["t_floor_us"] or gpu_spec["latency_floor_us"]["simple"])

    # Optional multi-bucket evaluation: isolate per-bucket metrics (supports 2D and comm_3d)
    bucket_summaries: list[dict[str, Any]] = []
    bucket_reg_names: list[str] = []
    bucket_sota_ratios: list[float] = []
    bucket_sota_invalid = False
    bucket_sota_warns: list[str] = []
    raw_buckets = item.get("buckets")
    if isinstance(raw_buckets, list) and raw_buckets:
        b_base_cfg = {
            k: item[k]
            for k in (
                "category",
                "precision",
                "latency_floor_class",
                "comm_mode",
                "l2_regime",
                "num_launches",
                "small_m_floor_us",
                "comm_link",
                "comm_topology",
                "sota_require_provenance",
            )
            if k in item
        }
        reg_lim_b = float(thresholds.get("regression_ci_hi", 0.99))
        for bi, b in enumerate(raw_buckets):
            if not isinstance(b, dict):
                continue
            b_name = str(b.get("name") or f"bucket_{bi}")
            # Protect contract-locked keys from per-bucket override; allow bucket num_launches <= contract upper bound
            b_merged = {**b, **b_base_cfg}
            if b.get("num_launches") is not None and "num_launches" in b_base_cfg:
                b_merged["num_launches"] = max(1, min(int(b["num_launches"]), max(1, int(b_base_cfg["num_launches"]))))
            bm = compute_item_sol(b_merged, gpu_spec)
            _, b_base_hi = _read_ci(b.get("vs_base_ci"), b.get("ci_lo"), b.get("ci_hi"))
            _, b_prev_hi = _read_ci(b.get("vs_prev_ci"), b.get("prev_ci_lo"), b.get("prev_ci_hi"))
            b_cis = [x for x in (b_base_hi, b_prev_hi) if x is not None]
            b_lb = float(b.get("lat_base_us", 0.0) or 0.0)
            b_lc = float(b.get("lat_cur_us", 0.0) or 0.0)
            if b_cis:
                if min(b_cis) < reg_lim_b:
                    bucket_reg_names.append(b_name)
            else:
                if b_lb > 0.0 and b_lc > 0.0 and (b_lb / b_lc) < 0.97:
                    bucket_reg_names.append(b_name)
            if any(k in b for k in ("oss_sota", "oss_sota_us", "oss_sota_lib", "ratio_vs_oss_sota")):
                bs_rat, _, bs_warns, bs_inv = _validate_oss_sota(b_merged, b_lb, b_lc)
                if bs_rat is not None:
                    bucket_sota_ratios.append(float(bs_rat))
                if bs_inv:
                    bucket_sota_invalid = True
                for bw in bs_warns:
                    bucket_sota_warns.append(f"[{b_name}] {bw}")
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
            sol_theo = float(computed["sol_theo_pct"])
            sol_prac = float(computed["sol_practical_pct"])
        elif not allow_self_reported:
            item_id = str(item.get("id") or item.get("name") or "")
            return {
                "status": "OPEN",
                "reason": "MISSING_RAW_ACCOUNTING: 2D target requires raw flops & bytes_fused; self-reported sol_pct is rejected in strict mode.",
                "id": item_id,
                "name": str(item.get("name") or item_id),
                "category": cat,
                "speedup": round(speedup, 4),
                "lat_base_us": lat_base,
                "lat_cur_us": lat_cur,
                "priority": priority,
                "e2e_share": e2e_share,
            }
        else:
            sol_theo = float(item.get("sol_theo_pct", item.get("sol_cur_pct", 0.0)))
            sol_prac = (
                float(item["sol_practical_pct"])
                if item.get("sol_practical_pct") is not None
                else scale_theo_to_practical(item, gpu_spec, sol_theo)
            )

    derived_ai, derived_tf = _derive_ai_tf(item)
    oss_ratio, sota_meta, sota_warns, sota_invalid = _validate_oss_sota(item, lat_base, lat_cur)
    acct_warns: list[str] = []
    if computed.get("l2_resident_warning"):
        acct_warns.append(str(computed["l2_resident_warning"]))
    knee_roof_us = float(thresholds.get("small_m_knee_roof_us", 10.0))
    if (
        cat != "comm_3d"
        and bool(computed.get("below_small_m_knee"))
        and computed.get("t_sol_prac_us") is not None
        and float(computed["t_sol_prac_us"]) <= knee_roof_us
    ):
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
    if bucket_sota_invalid:
        sota_invalid = True
    if bucket_sota_warns:
        sota_warns.extend(bucket_sota_warns)
    if cat == "comm_3d":
        flops_raw = float(item.get("flops", 0.0) or 0.0)
        t_loc_raw = float(item.get("t_local_us", 0.0) or 0.0)
        if flops_raw > 0.0 and t_loc_raw > 0.0:
            peak_tf = float(gpu_spec.get("fp8_tc_tflops", gpu_spec.get("bf16_tc_tflops", 2000.0)))
            min_math_us = flops_raw / (peak_tf * 1e6)
            if min_math_us > t_loc_raw * 20.0:
                acct_warns.append(
                    f"comm_3d flops={flops_raw:.3g} implies >={min_math_us:.1f}us math (>20x t_local_us={t_loc_raw:.1f}us); verify FLOPs scale."
                )

    # Pre-hoc SOLAR Unfused SOL & anti-drop inheritance across rounds within the same floor_revision
    cur_unfused_pct = computed.get("unfused_sol_pct")
    cur_fusion_gap = computed.get("fusion_gap_pct")
    if bucket_summaries:
        b_gaps = [float(b["fusion_gap_pct"]) for b in bucket_summaries if b.get("fusion_gap_pct") is not None]
        if b_gaps and (cur_fusion_gap is None or max(b_gaps) > float(cur_fusion_gap)):
            cur_fusion_gap = max(b_gaps)
            cur_unfused_pct = max(0.0, 100.0 - cur_fusion_gap)
    max_hist_gap: float | None = None
    for hentry in item_history[:-1]:
        hc = compute_item_sol(hentry, gpu_spec)
        hgap = hc.get("fusion_gap_pct")
        if hgap is not None and (max_hist_gap is None or float(hgap) > max_hist_gap):
            max_hist_gap = float(hgap)

    eff_fusion_gap = cur_fusion_gap
    eff_unfused_pct = cur_unfused_pct
    if max_hist_gap is not None and (cur_fusion_gap is None or max_hist_gap > float(cur_fusion_gap) + 1e-6):
        eff_fusion_gap = max_hist_gap
        eff_unfused_pct = max(0.0, 100.0 - max_hist_gap)
        acct_warns.append(
            f"Pre-hoc fusion_gap_pct inherited from earlier round in floor_revision={floor_rev} "
            f"({eff_fusion_gap:.1f}% vs current {cur_fusion_gap}); bump floor_revision to revise analytical floor."
        )

    require_unfused_acct = bool(item.get("require_unfused_accounting", False))
    if cat in ("multi_serial", "onchip_coupled") and eff_unfused_pct is None:
        acct_warns.append(
            f"Composite category '{cat}' is missing pre-hoc Unfused SOL accounting (provide t_unfused_us, sub_kernels, or bytes_unfused)."
        )

    gap_trigger = float(thresholds.get("fusion_gap_trigger_pct", 15.0))
    bt_margin = float(thresholds.get("fusion_breakthrough_margin_pct", 3.0))
    achieved_pct: float | None = (
        (100.0 / float(ratio_prac))
        if (cat == "comm_3d" and ratio_prac is not None and float(ratio_prac) > 0.0)
        else sol_prac
    )
    def _needs_audit(u_pct: float | None, gap_pct: float | None) -> bool:
        if u_pct is None or gap_pct is None or float(gap_pct) < gap_trigger or achieved_pct is None:
            return False
        if cat in ("onchip_coupled", "multi_serial"):
            # Prevent reverse incentive from inflating bytes_unfused (lowering u_pct) to bypass fusion_audit.
            audit_ceiling = max(float(u_pct) + 15.0, 75.0)
            return float(achieved_pct) <= audit_ceiling
        return float(achieved_pct) <= float(u_pct) + bt_margin

    fusion_state = str(item.get("fusion_state") or "unfused").strip().lower()
    fusion_audit_required = (
        False
        if fusion_state == "already_fused"
        else (_needs_audit(eff_unfused_pct, eff_fusion_gap) or _needs_audit(cur_unfused_pct, cur_fusion_gap))
    )

    common_meta: dict[str, Any] = {
        "speedup": round(speedup, 4),
        "lat_base_us": lat_base,
        "lat_cur_us": lat_cur,
        "ai": derived_ai,
        "tf": derived_tf,
        "sol_theo_pct": round(sol_theo, 2) if sol_theo is not None else None,
        "sol_practical_pct": round(sol_prac, 2) if sol_prac is not None else None,
        "unfused_sol_pct": round(float(eff_unfused_pct), 2) if eff_unfused_pct is not None else None,
        "fusion_gap_pct": round(float(eff_fusion_gap), 2) if eff_fusion_gap is not None else None,
        "bottleneck_engine": computed.get("bottleneck_engine"),
        "dram_traffic_ratio": computed.get("dram_traffic_ratio"),
        "l2_regime": computed.get("l2_regime"),
        "below_small_m_knee": bool(computed.get("below_small_m_knee", False)),
        "fusion_audit_required": fusion_audit_required,
        "fusion_audit_verified": None,
        "fusion_audit_status": "required_pending" if fusion_audit_required else "exempt",
        "ratio_vs_practical_overlap": round(ratio_prac, 4) if ratio_prac is not None else None,
        "ratio_vs_theo_floor": round(ratio_theo, 4) if ratio_theo is not None else None,
        "vs_base_ci": {"lo": base_lo, "hi": base_hi} if base_hi is not None else None,
        "vs_prev_ci": {"lo": prev_lo, "hi": prev_hi} if prev_hi is not None else None,
        "floor_revision": floor_rev,
        "metric_basis_sig": _metric_basis_sig(item, lat_base),
        "hypothesis_id": item.get("hypothesis_id"),
        "route_accepted": bool(item.get("route_accepted", False)),
        "priority": priority,
        "e2e_share": e2e_share,
        **sota_meta,
    }
    if sota_warns:
        common_meta["sota_warnings"] = sota_warns
    if acct_warns:
        common_meta["accounting_warnings"] = acct_warns

    # 0. L2 REGIME CONTRACT ENFORCEMENT (prevent hot_l2 cheating on cold_l2 targets)
    expected_l2 = str(item.get("l2_regime") or "cold_l2").strip().lower()
    submitted_l2 = str(item.get("submitted_l2_regime") or expected_l2).strip().lower()
    if cat != "comm_3d" and expected_l2 == "cold_l2" and submitted_l2 == "hot_l2":
        return {
            "status": "REGRESSION",
            "reason": "L2_REGIME_MISMATCH: target contract requires cold_l2 but submission measured hot_l2.",
            **common_meta,
        }

    # 1. TOP INTERCEPT: FLOOR_INVALIDATED (EXIT=4) [F5, B4]
    floor_2d_lim = float(thresholds.get("floor_invalidated_2d_theo_pct", 100.5))
    floor_3d_lim = float(thresholds.get("floor_invalidated_3d_ci_hi", 0.995))
    if cat == "comm_3d" and ratio_theo is not None:
        r_ci_hi = float(item["ratio_theo_ci_hi"]) if item.get("ratio_theo_ci_hi") is not None else ratio_theo
        if r_ci_hi < floor_3d_lim:
            return {
                "status": "FLOOR_INVALIDATED",
                "reason": f"3D ratio vs theoretical floor {ratio_theo:.3f}x (CI_hi={r_ci_hi:.3f} < {floor_3d_lim}) broke physical floor; bump floor_revision.",
                **common_meta,
            }
    elif cat != "comm_3d" and sol_theo is not None and sol_theo > floor_2d_lim:
        # Legal hot_l2 decode may exceed HBM peak bandwidth via L2 residency; still enforce TC/SIMT/SFU ceilings.
        comp_theo = computed.get("sol_compute_theo_pct")
        b_comp_theos = [float(b["sol_compute_theo_pct"]) for b in bucket_summaries if b.get("sol_compute_theo_pct") is not None]
        if b_comp_theos and (comp_theo is None or max(b_comp_theos) > float(comp_theo)):
            comp_theo = max(b_comp_theos)
        if expected_l2 == "hot_l2" and computed.get("bottleneck_engine") == "hbm":
            if comp_theo is not None and float(comp_theo) > floor_2d_lim:
                return {
                    "status": "FLOOR_INVALIDATED",
                    "reason": f"2D hot_l2 compute theoretical SOL {float(comp_theo):.1f}% > {floor_2d_lim:.1f}% (broke TC/SIMT/SFU peak); audit FLOP accounting.",
                    **common_meta,
                }
        else:
            return {
                "status": "FLOOR_INVALIDATED",
                "reason": f"2D theoretical SOL {sol_theo:.1f}% > {floor_2d_lim:.1f}% (impossible on chip peak); audit FLOP/byte accounting.",
                **common_meta,
            }

    if bucket_reg_names:
        return {
            "status": "REGRESSION",
            "reason": f"Per-bucket regression detected in {bucket_reg_names} (all shape buckets must remain non-regressing)",
            **common_meta,
            "bucket_summaries": bucket_summaries,
        }

    # 2. HARD REGRESSION (checks BOTH vs R0 and vs previous best [R2-1])
    reg_lim = float(thresholds.get("regression_ci_hi", 0.99))
    ci_hi_candidates = [x for x in (base_hi, prev_hi) if x is not None]
    if ci_hi_candidates:
        is_reg = min(ci_hi_candidates) < reg_lim
    else:
        is_reg = speedup < 0.97
    if is_reg:
        return {
            "status": "REGRESSION",
            "reason": f"Measured regression (speedup={speedup:.3f}x, base_hi={base_hi}, prev_hi={prev_hi} < {reg_lim})",
            **common_meta,
        }

    # 2b. HARD MEMORY & +1 CANARY GATES (aligned with benchmark-invariant-kernels small-tensor allowances)
    peak_mem_lim = float(thresholds.get("memory_peak_max_ratio", 1.05))
    saved_mem_lim = float(thresholds.get("memory_saved_max_ratio", 1.015))
    peak_slack_bytes = float(thresholds.get("memory_peak_slack_mib", 64.0)) * 1024.0 * 1024.0
    saved_slack_bytes = float(thresholds.get("memory_saved_slack_mib", 4.0)) * 1024.0 * 1024.0
    plus1_lim = float(thresholds.get("plus1_canary_max_ratio", 1.25))

    peak_ratio = item.get("peak_memory_ratio")
    peak_delta_bytes: float | None = None
    if item.get("peak_memory_bytes") and item.get("base_peak_memory_bytes"):
        bpb = float(item["base_peak_memory_bytes"])
        if bpb > 0:
            peak_delta_bytes = float(item["peak_memory_bytes"]) - bpb
            if peak_ratio is None:
                peak_ratio = float(item["peak_memory_bytes"]) / bpb
    peak_within_slack = peak_delta_bytes is not None and peak_delta_bytes <= peak_slack_bytes
    if peak_ratio is not None and float(peak_ratio) > peak_mem_lim and not peak_within_slack:
        return {
            "status": "REGRESSION",
            "reason": f"MEMORY_REGRESSION: peak memory ratio {float(peak_ratio):.3f}x > {peak_mem_lim:.3f}x limit.",
            "peak_memory_ratio": round(float(peak_ratio), 4),
            **common_meta,
        }

    saved_ratio = item.get("saved_memory_ratio")
    saved_delta_bytes: float | None = None
    if item.get("saved_memory_bytes") and item.get("base_saved_memory_bytes"):
        bsb = float(item["base_saved_memory_bytes"])
        if bsb > 0:
            saved_delta_bytes = float(item["saved_memory_bytes"]) - bsb
            if saved_ratio is None:
                saved_ratio = float(item["saved_memory_bytes"]) / bsb
    saved_within_slack = saved_delta_bytes is not None and saved_delta_bytes <= saved_slack_bytes
    if saved_ratio is not None and float(saved_ratio) > saved_mem_lim and not saved_within_slack:
        return {
            "status": "REGRESSION",
            "reason": f"MEMORY_REGRESSION: saved activation memory ratio {float(saved_ratio):.3f}x > {saved_mem_lim:.3f}x limit.",
            "saved_memory_ratio": round(float(saved_ratio), 4),
            **common_meta,
        }

    plus1_ratio = item.get("canary_plus1_ratio")
    if plus1_ratio is None and item.get("canary_plus1_us") and lat_cur > 0:
        plus1_ratio = float(item["canary_plus1_us"]) / lat_cur
    if plus1_ratio is not None and float(plus1_ratio) > plus1_lim:
        return {
            "status": "REGRESSION",
            "reason": f"CANARY_PLUS1_REGRESSION: +1 unaligned length ratio {float(plus1_ratio):.3f}x > {plus1_lim:.3f}x limit.",
            "canary_plus1_ratio": round(float(plus1_ratio), 4),
            **common_meta,
        }

    req_receipt = bool(item.get("require_benchmark_receipt", False))
    require_strict_hygiene = bool(item.get("require_strict_hygiene", False))
    tid_str = str(item.get("id") or item.get("name") or "")
    receipt_ok, receipt_sha, receipt_detail, receipt_doc = _verify_benchmark_receipt(
        item,
        strict=strict,
        gpu_key=gpu_key,
        target_id=tid_str,
        require_strict_hygiene=require_strict_hygiene,
    )
    if receipt_sha:
        common_meta["benchmark_receipt_sha"] = receipt_sha
    if req_receipt:
        common_meta["benchmark_receipt_status"] = "verified" if receipt_ok else f"missing:{receipt_detail}"

    z_flag = item.get("zero_ulp")
    d_bits = item.get("diff_bits")
    if z_flag is None and isinstance(receipt_doc, dict) and "zero_ulp" in receipt_doc:
        z_flag = receipt_doc.get("zero_ulp")
    if d_bits is None and isinstance(receipt_doc, dict) and "diff_bits" in receipt_doc:
        d_bits = receipt_doc.get("diff_bits")
    if track == "forward_0ulp":
        if z_flag is False or (d_bits is not None and int(d_bits) != 0):
            return {
                "status": "REGRESSION",
                "reason": f"ZERO_ULP_VIOLATION: forward_0ulp track requires bitwise diff_bits==0 (got zero_ulp={z_flag}, diff_bits={d_bits}).",
                **common_meta,
            }
    zero_ulp_verified = bool(z_flag is True or (d_bits is not None and int(d_bits) == 0))
    common_meta["zero_ulp_verified"] = zero_ulp_verified if track == "forward_0ulp" else None

    hygiene_blockers: list[str] = []
    if strict and require_strict_hygiene:
        if track == "forward_0ulp" and not zero_ulp_verified:
            hygiene_blockers.append("missing forward_0ulp verification (zero_ulp=true / diff_bits=0)")
        if peak_ratio is None:
            hygiene_blockers.append("missing peak_memory_ratio")
        if saved_ratio is None:
            hygiene_blockers.append("missing saved_memory_ratio")
        if cat != "comm_3d" and plus1_ratio is None:
            hygiene_blockers.append("missing canary_plus1_ratio")
        cur_round_i = int(item.get("_round", 1) or 0)
        if cur_round_i > 0 and prev_hi is None:
            hygiene_blockers.append("missing paired vs_prev_ci")
        min_pairs = int(item.get("min_ci_pairs", thresholds.get("min_ci_pairs", 20)) or 20)
        ci_obj = item.get("vs_prev_ci") if isinstance(item.get("vs_prev_ci"), dict) else item.get("vs_base_ci")
        if isinstance(ci_obj, dict) and ci_obj.get("n_pairs") is not None and int(ci_obj["n_pairs"]) < min_pairs:
            hygiene_blockers.append(f"paired CI n_pairs={int(ci_obj['n_pairs'])} < {min_pairs}")
    if hygiene_blockers:
        common_meta["hygiene_blockers"] = hygiene_blockers

    has_prof, prof_tool, _, prof_sha = _extract_profiler_evidence(item, strict=strict)
    has_judge, judge_sha, judge_doc = _verify_judge_signoff(
        item,
        strict=strict,
        gpu_key=gpu_key,
        floor_rev=floor_rev,
        worker_session_id=worker_session_id,
        prof_sha=prof_sha,
        require_strict_hygiene=require_strict_hygiene,
    )
    base_wall_gain = float(thresholds.get("wall_base_gain_floor_pct", 1.5))
    wall_max_cap = float(thresholds.get("wall_max_gain_cap_pct", 3.0))
    min_hyps = int(thresholds.get("wall_min_distinct_hypotheses", 2))
    wall_delta = min(wall_max_cap, max(base_wall_gain, e2e_gain_floor_pct / e2e_share))
    stalled, distinct_hyps = _compute_history_stalled(
        item,
        item_history,
        dead_ends,
        wall_delta_pct=wall_delta,
        min_distinct_hyps=min_hyps,
        allow_self_reported=allow_self_reported,
        strict=strict,
    )
    common_meta.update(
        {
            "profiler_artifact_sha": prof_sha,
            "judge_signoff_sha": judge_sha,
            "distinct_hypotheses": distinct_hyps,
            "wall_delta_pct": round(wall_delta, 2),
        }
    )
    if dead_ends_skipped:
        common_meta["dead_ends_skipped"] = dead_ends_skipped

    missing_unfused_acct = bool(require_unfused_acct and cat in ("multi_serial", "onchip_coupled") and eff_unfused_pct is None)
    sota_exempt_valid = _is_valid_audit_text(item.get("sota_exempt_reason"), min_len=24)

    def _finalize_done_wall(wall_reason: str) -> dict[str, Any]:
        """Enforce fail-closed hygiene, receipt, SOTA & fusion_audit before granting DONE_WALL."""
        if hygiene_blockers:
            return {
                "status": "OPEN",
                "reason": f"DONE_WALL blocked by strict hygiene: {'; '.join(hygiene_blockers)}.",
                **common_meta,
            }
        if req_receipt and not receipt_ok:
            return {
                "status": "OPEN",
                "reason": f"DONE_WALL blocked: require_benchmark_receipt=true ({receipt_detail}).",
                **common_meta,
            }
        max_tax_wall = 1.05 if track == "forward_0ulp" else 1.00
        if bool(item.get("sota_required", False)) and not sota_exempt_valid:
            if sota_invalid:
                return {
                    "status": "OPEN",
                    "reason": f"DONE_WALL blocked: invalid oss_sota provenance ({'; '.join(sota_warns)}).",
                    **common_meta,
                }
            if oss_ratio is None:
                return {
                    "status": "OPEN",
                    "reason": "DONE_WALL blocked: sota_required=true requires same-fixture oss_sota (or sota_exempt_reason).",
                    **common_meta,
                }
            if float(oss_ratio) > max_tax_wall:
                return {
                    "status": "OPEN",
                    "reason": f"DONE_WALL blocked: slower than OSS SOTA ({float(oss_ratio):.3f}x > {max_tax_wall:.2f}x).",
                    **common_meta,
                }
        if require_unfused_acct and cat in ("multi_serial", "onchip_coupled") and eff_unfused_pct is None:
            meta_open = {**common_meta, "fusion_audit_status": "missing_unfused_accounting", "fusion_audit_verified": False}
            return {
                "status": "OPEN",
                "reason": (
                    f"DONE_WALL blocked: require_unfused_accounting=true for '{cat}' requires pre-hoc "
                    "t_unfused_us / sub_kernels / bytes_unfused before wall sign-off."
                ),
                **meta_open,
            }
        if not fusion_audit_required:
            return {"status": "DONE_WALL", "reason": wall_reason, **common_meta}
        fa_ok, fa_detail, fa_meta = _verify_fusion_audit(
            item, judge_doc, dead_ends, strict=strict, known_target_ids=known_target_ids
        )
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

    # 3. 3D comm_3d evaluation (practical ceiling for DONE_SOL)
    if cat == "comm_3d":
        if ratio_prac is None:
            return {"status": "OPEN", "reason": "3D overlap not measured yet; run multi-GPU bench + nsys.", **common_meta}
        comm_mode = str(item.get("comm_mode", "ce_sharp")).lower()
        ch = thresholds.get("comm_hybrid", {})
        target_ratio = float(ch.get("max_ratio_sm_only", 1.05) if comm_mode == "sm_only" else ch.get("max_ratio_ce_sharp", 1.03))
        max_tax_3d = 1.05 if track == "forward_0ulp" else 1.00
        sota_req_3d = bool(item.get("sota_required", False))
        if sota_invalid:
            oss_ok_3d = False
        elif oss_ratio is None:
            oss_ok_3d = (not sota_req_3d) or sota_exempt_valid
        else:
            oss_ok_3d = float(oss_ratio) <= max_tax_3d
        if ratio_prac <= target_ratio:
            if strict and item.get("t_local_us") is not None and float(item.get("t_local_us") or 0.0) > 0.0:
                has_raw_local = any(
                    float(item.get(k, 0.0) or 0.0) > 0.0 for k in ("flops", "simt_flops", "sfu_ops", "bytes_fused", "bytes")
                )
                bound_2d = str(item.get("bound_2d_target_id") or "").strip()
                has_bound_2d = bool(bound_2d and known_target_ids and bound_2d in known_target_ids)
                loc_rcpt_p = str(item.get("local_receipt_path") or item.get("benchmark_receipt_path") or "").strip()
                has_explicit_theo_receipt = bool(
                    item.get("t_local_theo_us") is not None
                    and float(item.get("t_local_theo_us") or 0.0) > 0.0
                    and loc_rcpt_p
                    and Path(loc_rcpt_p).is_file()
                    and Path(loc_rcpt_p).stat().st_size > 0
                )
                if not (has_raw_local or has_bound_2d or has_explicit_theo_receipt):
                    return {
                        "status": "OPEN",
                        "reason": (
                            f"3D overlap {ratio_prac:.3f}x <= {target_ratio:.2f}x, blocked in strict mode: "
                            "t_local_us requires local floor provenance (raw flops/bytes_fused, bound_2d_target_id, "
                            "or t_local_theo_us + local_receipt_path)."
                        ),
                        **common_meta,
                    }
            if sota_req_3d and not sota_exempt_valid:
                if sota_invalid or oss_ratio is None:
                    return {
                        "status": "OPEN",
                        "reason": f"3D overlap {ratio_prac:.3f}x <= {target_ratio:.2f}x, blocked by sota_required (missing/invalid same-fixture oss_sota).",
                        **common_meta,
                    }
                if float(oss_ratio) > max_tax_3d:
                    return {
                        "status": "OPEN",
                        "reason": f"3D overlap {ratio_prac:.3f}x <= {target_ratio:.2f}x, blocked by OSS SOTA ({float(oss_ratio):.3f}x > {max_tax_3d:.2f}x).",
                        **common_meta,
                    }
            if hygiene_blockers:
                return {
                    "status": "OPEN",
                    "reason": f"3D overlap {ratio_prac:.3f}x <= {target_ratio:.2f}x, blocked by strict hygiene: {'; '.join(hygiene_blockers)}.",
                    **common_meta,
                }
            if req_receipt and not receipt_ok:
                return {
                    "status": "OPEN",
                    "reason": f"3D overlap {ratio_prac:.3f}x <= {target_ratio:.2f}x, blocked by require_benchmark_receipt ({receipt_detail}).",
                    **common_meta,
                }
            if has_prof:
                return {
                    "status": "DONE_SOL",
                    "reason": f"3D overlap {ratio_prac:.3f}x <= {target_ratio:.2f}x ({comm_mode}) with Profiler[{prof_tool}] verified.",
                    **common_meta,
                }
            return {
                "status": "PROFILE_DEEP_DIVE",
                "reason": f"3D overlap {ratio_prac:.3f}x <= {target_ratio:.2f}x, missing verified nsys/ncu artifact.",
                **common_meta,
            }
        if stalled and has_prof and has_judge:
            return _finalize_done_wall(
                f"3D physical wall signed ({len(distinct_hyps)} distinct hypotheses < {wall_delta:.2f}%, Profiler[{prof_tool}])."
            )
        return _budget_or_continue(
            item,
            priority,
            has_prof,
            prof_tool,
            f"3D overlap {ratio_prac:.2f}x > {target_ratio:.2f}x",
            common_meta,
            oss_ok=oss_ok_3d,
            req_receipt=req_receipt,
            receipt_ok=receipt_ok,
            fusion_audit_required=fusion_audit_required,
            missing_unfused_acct=missing_unfused_acct,
            hygiene_blockers=hygiene_blockers,
        )

    # 4. 2D evaluation (practical_* hardware ceiling + SOTA floor)
    phys_prac_line = float(item.get("physical_sol_practical_pct", thresholds.get("physical_sol_practical_pct", 92.0)))
    lat_max_ratio = float(thresholds.get("small_m_latency_max_ratio", 1.15))
    max_tax = 1.05 if track == "forward_0ulp" else 1.00
    sota_required = bool(item.get("sota_required", False))
    sota_exempt = sota_exempt_valid
    if sota_invalid:
        oss_ok = False
    elif oss_ratio is None:
        oss_ok = (not sota_required) or sota_exempt
    else:
        oss_ok = float(oss_ratio) <= max_tax

    all_buckets_small_m = (
        all(
            b.get("bottleneck_engine") == "launch"
            or (b.get("sol_practical_pct") is not None and float(b.get("lat_cur_us", 0.0) or 0.0) <= knee_roof_us * lat_max_ratio)
            for b in bucket_summaries
        )
        if bucket_summaries
        else True
    )
    auto_small_m = (
        bool(computed.get("below_small_m_knee"))
        and computed.get("t_sol_prac_us") is not None
        and float(computed["t_sol_prac_us"]) <= knee_roof_us
    )
    if (item.get("small_m_latency", False) or auto_small_m) and all_buckets_small_m:
        eff_floor = max(t_floor_us, float(computed.get("t_sol_prac_us") or 0.0))
        if lat_cur > 0 and lat_cur <= eff_floor * lat_max_ratio and oss_ok:
            if hygiene_blockers:
                return {
                    "status": "OPEN",
                    "reason": f"Small-M {lat_cur:.2f} us <= {lat_max_ratio:.2f}x floor, blocked by strict hygiene: {'; '.join(hygiene_blockers)}.",
                    **common_meta,
                }
            if req_receipt and not receipt_ok:
                return {
                    "status": "OPEN",
                    "reason": f"Small-M {lat_cur:.2f} us <= {lat_max_ratio:.2f}x floor, blocked by require_benchmark_receipt ({receipt_detail}).",
                    **common_meta,
                }
            if has_prof:
                return {
                    "status": "DONE_LATENCY_FLOOR",
                    "reason": f"Small-M {lat_cur:.2f} us <= {lat_max_ratio:.2f}x floor ({eff_floor:.1f} us) with Profiler[{prof_tool}].",
                    **common_meta,
                }
            return {"status": "PROFILE_DEEP_DIVE", "reason": "Small-M within latency floor, missing verified ncu artifact.", **common_meta}
        if stalled and has_prof and has_judge:
            if not oss_ok:
                return {
                    "status": "OPEN",
                    "reason": "Small-M latency wall blocked: missing required same-fixture oss_sota (or sota_exempt_reason).",
                    **common_meta,
                }
            return _finalize_done_wall(
                f"Small-M latency wall signed ({len(distinct_hyps)} distinct hypotheses < {wall_delta:.2f}%)."
            )
        return _budget_or_continue(
            item,
            priority,
            has_prof,
            prof_tool,
            f"Small-M {lat_cur:.1f} us > {lat_max_ratio:.2f}x floor ({eff_floor:.1f} us)",
            common_meta,
            oss_ok=oss_ok,
            req_receipt=req_receipt,
            receipt_ok=receipt_ok,
            fusion_audit_required=fusion_audit_required,
            missing_unfused_acct=missing_unfused_acct,
            hygiene_blockers=hygiene_blockers,
        )

    assert sol_prac is not None
    if sol_prac >= phys_prac_line and oss_ok:
        if hygiene_blockers:
            return {
                "status": "OPEN",
                "reason": f"Practical SOL {sol_prac:.1f}% >= {phys_prac_line:.0f}%, blocked by strict hygiene: {'; '.join(hygiene_blockers)}.",
                **common_meta,
            }
        if req_receipt and not receipt_ok:
            return {
                "status": "OPEN",
                "reason": f"Practical SOL {sol_prac:.1f}% >= {phys_prac_line:.0f}%, blocked by require_benchmark_receipt ({receipt_detail}).",
                **common_meta,
            }
        if has_prof:
            return {
                "status": "DONE_SOL",
                "reason": f"Practical SOL {sol_prac:.1f}% >= {phys_prac_line:.0f}% (theo {sol_theo:.1f}%) with Profiler[{prof_tool}] verified.",
                **common_meta,
            }
        return {"status": "PROFILE_DEEP_DIVE", "reason": f"Practical SOL {sol_prac:.1f}% >= {phys_prac_line:.0f}%, missing verified ncu artifact.", **common_meta}

    if stalled and has_prof and has_judge:
        return _finalize_done_wall(
            f"Physical wall signed (practical {sol_prac:.1f}%, {len(distinct_hyps)} distinct hypotheses < {wall_delta:.2f}%)."
        )

    gap = max(0.0, phys_prac_line - sol_prac)
    extra = (
        ""
        if oss_ok
        else (
            f" & invalid SOTA provenance ({'; '.join(sota_warns)})"
            if sota_invalid
            else (" & missing required ratio_vs_oss_sota" if oss_ratio is None else f" & slower than SOTA ({float(oss_ratio):.2f}x > {max_tax:.2f}x)")
        )
    )
    return _budget_or_continue(
        item,
        priority,
        has_prof,
        prof_tool,
        f"Practical SOL {sol_prac:.1f}%, {gap:.1f}% below {phys_prac_line:.0f}% roof{extra}",
        common_meta,
        oss_ok=oss_ok,
        req_receipt=req_receipt,
        receipt_ok=receipt_ok,
        fusion_audit_required=fusion_audit_required,
        missing_unfused_acct=missing_unfused_acct,
        hygiene_blockers=hygiene_blockers,
    )


_FORBIDDEN_SOTA_LIBS = {
    "placeholder", "todo", "tbd", "none", "null", "r0", "baseline", "self",
    "repo", "internal", "triton_old", "old_triton", "old", "orig", "original",
}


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
        if ratio is not None:
            raw_ratio_f = float(ratio)
            if abs(raw_ratio_f - calc_ratio) / max(calc_ratio, 1e-9) > 0.02:
                warns.append(
                    f"ratio_vs_oss_sota={raw_ratio_f:.4f} contradicts lat_cur_us/oss_sota_us={calc_ratio:.4f}; using computed ratio and flagging provenance invalid."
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
    ai_val = item.get("ai")
    tf_val = item.get("tf")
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
    """Compute R0 on the SAME practical axis as R1+ (fixes F5 fake jump)."""
    lat_base = float(item.get("lat_base_us", 0.0))
    has_raw = (
        float(item.get("flops", 0.0) or 0.0) > 0
        or float(item.get("simt_flops", 0.0) or 0.0) > 0
        or float(item.get("sfu_ops", 0.0) or 0.0) > 0
        or float(item.get("bytes_fused", item.get("bytes", 0.0)) or 0.0) > 0
    )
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


def judge_round(
    round_doc: dict[str, Any],
    input_path: Path | str,
    window_cfg: dict[str, Any],
    out_dir: Path,
    state_doc: dict[str, Any] | None = None,
    specs_overlay: Path | str | None = None,
    dead_ends_path: Path | None = None,
    live_dir: Path | None = None,
    strict: bool = True,
    render_png: bool = False,
    all_contract_2d_ids: set[str] | None = None,
    worker_session_id: str | None = None,
) -> dict[str, Any]:
    """Evaluate a round against window contract + durable state ledger (returns summary + exit_code)."""
    specs = load_gpu_specs(overlay_path=specs_overlay)
    raw_gpu = round_doc.get("gpu")
    if not raw_gpu:
        item_gpus = {
            str(it.get("gpu")).strip().lower()
            for it in round_doc.get("items", [])
            if isinstance(it, dict) and str(it.get("gpu") or "").strip()
        }
        if len(item_gpus) == 1:
            raw_gpu = next(iter(item_gpus))
        elif len(item_gpus) > 1:
            raise ValueError(
                f"Round input JSON contains multiple GPUs ({sorted(item_gpus)}) without top-level 'gpu'; "
                "submit one per-GPU round file (e.g. rN_<gpu>.json)."
            )
        else:
            raise ValueError("Round input JSON is missing required top-level 'gpu' field.")
    gpu_key = str(raw_gpu).lower()
    if gpu_key not in specs["gpus"]:
        raise KeyError(f"Unknown GPU '{gpu_key}'")
    gpu_spec = specs["gpus"][gpu_key]
    thresholds = specs["stopping_thresholds"]
    round_idx = int(round_doc.get("round", 1))
    e2e_floor = float(window_cfg.get("e2e_gain_floor_pct", 0.3))
    window_tag = str(window_cfg["tag"])

    # Index contract targets scoped to this GPU
    contract_targets: dict[str, dict[str, Any]] = {}
    for t in window_cfg.get("targets", []):
        t_gpus = [str(g).lower() for g in (t.get("gpus") or window_cfg.get("gpus") or [])]
        if gpu_key in t_gpus:
            contract_targets[str(t["id"])] = dict(t)

    # Index existing state matrix & round ledger for this GPU
    matrix = (state_doc or {}).get("target_matrix", {})
    round_ledger = (state_doc or {}).get("round_ledger", [])

    _CONTRACT_LOCKED_KEYS = (
        "category",
        "op_subtype",
        "precision",
        "track",
        "l2_regime",
        "priority",
        "e2e_share",
        "budget_accept_rounds",
        "comm_mode",
        "small_m_latency",
        "small_m_floor_us",
        "t_floor_empirical_us",
        "latency_floor_class",
        "sota_exempt_reason",
        "layer",
        "base_class",
        "sota_required",
        "sota_require_provenance",
        "require_unfused_accounting",
        "require_benchmark_receipt",
        "require_strict_hygiene",
        "min_ci_pairs",
        "phase",
        "depends_targets",
        "fusion_state",
        "collective_op",
        "world_size",
        "physical_sol_practical_pct",
    )

    def _merge_contract_authoritative(raw_sub: dict[str, Any], tcfg_item: dict[str, Any]) -> dict[str, Any]:
        out_m = dict(raw_sub)
        if raw_sub.get("l2_regime") is not None:
            out_m["submitted_l2_regime"] = str(raw_sub["l2_regime"]).strip().lower()
        for ck in _CONTRACT_LOCKED_KEYS:
            out_m.pop(ck, None)
            if ck in tcfg_item:
                out_m[ck] = tcfg_item[ck]
        # Cap client num_launches at contract upper bound (allows fusion to reduce launches, blocks floor inflation)
        max_launches = max(1, int(tcfg_item.get("num_launches", 1) or 1))
        if raw_sub.get("num_launches") is not None:
            out_m["num_launches"] = max(1, min(int(raw_sub["num_launches"]), max_launches))
        elif "num_launches" in tcfg_item:
            out_m["num_launches"] = max_launches
        for wkey in (
            "require_unfused_accounting",
            "sota_required",
            "sota_require_provenance",
            "require_benchmark_receipt",
            "require_strict_hygiene",
        ):
            if wkey not in tcfg_item and window_cfg.get(wkey):
                out_m[wkey] = bool(window_cfg[wkey])
        return out_m

    # Build per-(target_id, floor_revision) history from ledger input files [F2, R2-2]
    history_by_key: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for rec in round_ledger:
        if str(rec.get("gpu", "")).lower() != gpu_key:
            continue
        ip = rec.get("input_path")
        if not ip or not Path(str(ip)).is_file():
            continue
        try:
            prev_doc = json.loads(Path(str(ip)).read_text(encoding="utf-8"))
        except Exception:
            continue
        for pit in prev_doc.get("items", []):
            pid = str(pit.get("id") or pit.get("name"))
            frev = int(pit.get("floor_revision", prev_doc.get("floor_revision", 1)))
            pit_copy = _merge_contract_authoritative(pit, contract_targets.get(pid, {}))
            pit_copy["_round"] = int(prev_doc.get("round", rec.get("round", 0)) or 0)
            history_by_key.setdefault((pid, frev), []).append(pit_copy)

    submitted: dict[str, dict[str, Any]] = {}
    for raw_it in round_doc.get("items", []):
        tid = str(raw_it.get("id") or raw_it.get("name"))
        submitted[tid] = dict(raw_it)

    # Reject accidental submission of base_class='small_ref' targets before mutating state
    invalid_small_refs = [
        tid for tid in submitted
        if tid in contract_targets and str(contract_targets[tid].get("base_class", "")).lower() == "small_ref"
    ]
    if invalid_small_refs:
        return {
            "exit_code": 3,
            "verdict": "REJECT_SMALL_REF_IN_S2",
            "gpu": gpu_key,
            "round": round_idx,
            "window_tag": window_tag,
            "input_path": str(Path(input_path).resolve()),
            "invalid_targets": invalid_small_refs,
            "hint": "base_class='small_ref' targets are 0-ULP reference only and must not be submitted to S2 speed rounds.",
            "items": [],
        }

    # Validate completeness: every ACTIVE / REOPEN target MUST be reported; QUEUED / LOCKED / BLOCKED may be omitted [F2]
    missing_active: list[str] = []
    for tid in contract_targets:
        mkey = f"{tid}::{gpu_key}"
        mrec = matrix.get(mkey)
        st = str(mrec["status"]) if mrec else "ACTIVE"
        if st in ("ACTIVE", "REOPEN") and tid not in submitted:
            missing_active.append(tid)

    if missing_active:
        return {
            "exit_code": 3,
            "verdict": "REJECT_INCOMPLETE_REPORT",
            "gpu": gpu_key,
            "round": round_idx,
            "window_tag": window_tag,
            "input_path": str(Path(input_path).resolve()),
            "missing_targets": missing_active,
            "hint": "Include every ACTIVE/REOPEN target for this GPU in 'items' (unchanged targets can be passed with route_accepted=false).",
            "items": [],
        }

    items_eval: list[dict[str, Any]] = []
    has_ledger = state_doc is not None

    for tid, tcfg in contract_targets.items():
        mkey = f"{tid}::{gpu_key}"
        mrec = matrix.get(mkey) or {}
        mstat = str(mrec.get("status", "ACTIVE"))

        # Inherit untouched LOCKED / BLOCKED_EXTERNAL targets from state [F2]
        if tid not in submitted:
            if mstat == "LOCKED":
                items_eval.append(
                    {
                        "id": tid,
                        "name": str(tcfg.get("name") or tid),
                        "category": str(tcfg.get("category", "single_2d")),
                        "status": str(mrec.get("judge_status") or "DONE_SOL"),
                        "reason": "Inherited LOCKED target from durable state",
                        "speedup": float(mrec.get("best_speedup", 1.0)),
                        "sol_practical_pct": mrec.get("best_sol_practical_pct"),
                        "sol_theo_pct": mrec.get("best_sol_theo_pct"),
                        "unfused_sol_pct": mrec.get("unfused_sol_pct"),
                        "fusion_gap_pct": mrec.get("fusion_gap_pct"),
                        "bottleneck_engine": mrec.get("bottleneck_engine"),
                        "dram_traffic_ratio": mrec.get("dram_traffic_ratio"),
                        "fusion_audit_status": mrec.get("fusion_audit_status"),
                        "ratio_vs_practical_overlap": mrec.get("best_ratio"),
                        "floor_revision": int(mrec.get("floor_revision", 1)),
                        "inherited": True,
                        "trajectory": mrec.get("trajectory", []),
                    }
                )
            elif mstat == "BLOCKED_EXTERNAL":
                items_eval.append(
                    {
                        "id": tid,
                        "name": str(tcfg.get("name") or tid),
                        "category": str(tcfg.get("category", "single_2d")),
                        "status": "BLOCKED_EXTERNAL",
                        "reason": str(mrec.get("blocker_evidence") or "External blocker"),
                        "speedup": float(mrec.get("best_speedup", 1.0)),
                        "floor_revision": int(mrec.get("floor_revision", 1)),
                        "inherited": True,
                        "trajectory": mrec.get("trajectory", []),
                    }
                )
            # QUEUED / R0_PENDING omitted from round submission stay untouched!
            continue

        # Contract-authoritative merge: strip ALL _CONTRACT_LOCKED_KEYS from client rN.json first
        merged = _merge_contract_authoritative(submitted[tid], tcfg)
        merged["id"] = tid
        merged["name"] = str(tcfg.get("name") or merged.get("name") or tid)
        # Lock floor_revision and budget_used_rounds to durable state when present
        if mrec and mrec.get("floor_revision") is not None:
            merged["floor_revision"] = int(mrec["floor_revision"])
        else:
            merged["floor_revision"] = int(submitted[tid].get("floor_revision", round_doc.get("floor_revision", 1)))
        if mrec and mrec.get("budget_used_rounds") is not None:
            merged["budget_used_rounds"] = int(mrec["budget_used_rounds"])
        elif "budget_used_rounds" not in merged:
            merged["budget_used_rounds"] = 0

        frev = int(merged["floor_revision"])
        merged["_round"] = round_idx
        hist = list(history_by_key.get((tid, frev), [])) + [merged]
        dead_ends, dead_ends_skipped = _load_verified_dead_ends(dead_ends_path, tid, gpu_key, frev, strict=strict)
        local_non3d_ids = {
            str(t["id"])
            for t in window_cfg.get("targets", [])
            if str(t.get("category", "single_2d")) != "comm_3d"
        }
        all_known_ids = (set(all_contract_2d_ids) if all_contract_2d_ids is not None else set()) | local_non3d_ids

        ev = evaluate_item(
            merged,
            gpu_spec,
            thresholds,
            item_history=hist,
            dead_ends=dead_ends,
            dead_ends_skipped=dead_ends_skipped,
            e2e_gain_floor_pct=e2e_floor,
            strict=strict,
            allow_self_reported=(not has_ledger and not strict),
            has_ledger=has_ledger,
            gpu_key=gpu_key,
            known_target_ids=all_known_ids,
            worker_session_id=worker_session_id,
        )

        # Build clean practical-axis trajectory R0 -> R1..RN [F5]
        traj: list[dict[str, Any]] = []
        if merged.get("category") == "comm_3d":
            r0_r = _r0_ratio(merged, gpu_spec)
            if r0_r is not None:
                traj.append({"label": "R0", "ratio": r0_r})
            for idx, h in enumerate(hist, start=1):
                c = compute_item_sol(h, gpu_spec)
                rr = c["ratio_vs_practical_overlap"] or h.get("ratio_vs_practical_overlap") or h.get("ratio_vs_ideal_overlap")
                if rr is not None:
                    traj.append({"label": f"R{idx}", "ratio": round(float(rr), 4)})
            ev["ratio_base"] = r0_r
        else:
            r0_s = _r0_practical_sol(merged, gpu_spec)
            r0_lat = float(merged.get("lat_base_us", 0.0) or 0.0)
            r0_ai, r0_tf = _derive_ai_tf(merged, lat_override_us=r0_lat if r0_lat > 0 else None)
            if r0_s is not None:
                traj.append({"label": "R0", "sol_practical_pct": r0_s, "ai": r0_ai, "tf": r0_tf})
            for idx, h in enumerate(hist, start=1):
                c = compute_item_sol(h, gpu_spec)
                sp = c["sol_practical_pct"]
                if sp is None:
                    sp = h.get("sol_practical_pct")
                if sp is None and h.get("sol_theo_pct") is not None:
                    sp = scale_theo_to_practical(merged, gpu_spec, float(h["sol_theo_pct"]))
                if sp is not None:
                    h_ai, h_tf = _derive_ai_tf(h)
                    if h_ai is None:
                        h_ai = r0_ai
                    traj.append({"label": f"R{idx}", "sol_practical_pct": round(float(sp), 2), "ai": h_ai, "tf": h_tf})

        items_eval.append({"id": tid, "name": merged["name"], "category": merged["category"], "trajectory": traj, **ev})

    # Determine overall round verdict & exit code (multi-GPU aware!)
    statuses = [it["status"] for it in items_eval]
    has_queued_remaining = any(
        str((matrix.get(f"{tid}::{gpu_key}") or {}).get("status", "ACTIVE")) in ("QUEUED", "R0_PENDING")
        and tid not in submitted
        for tid in contract_targets
    )
    other_gpus_open = any(
        str(rec.get("gpu") or (mkey.split("::")[-1] if "::" in mkey else "")).lower() != gpu_key
        and str(rec.get("status", "ACTIVE")) not in ("LOCKED", "BLOCKED_EXTERNAL")
        for mkey, rec in matrix.items()
        if isinstance(rec, dict)
    )
    if "FLOOR_INVALIDATED" in statuses:
        verdict, exit_code = "FLOOR_INVALIDATED", 4
    elif items_eval and all(s in CLEARED_STATUSES for s in statuses) and not has_queued_remaining:
        if other_gpus_open:
            verdict, exit_code = "GPU_CLEARED_WINDOW_OPEN", 2
        elif state_doc is not None and bool(state_doc.get("required_s3_gates") or window_cfg.get("required_s3_gates")):
            verdict, exit_code = "S2_CLEARED_PENDING_S3", 2
        else:
            verdict, exit_code = "ALLOW_STOP", 0
    else:
        verdict, exit_code = "CONTINUE_NEXT_ROUND", 2

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / f"{gpu_key}_r{round_idx}_summary.json"
    summary = {
        "exit_code": exit_code,
        "verdict": verdict,
        "gpu": gpu_key,
        "round": round_idx,
        "window_tag": window_tag,
        "input_path": str(Path(input_path).resolve()),
        "cleared": sum(1 for s in statuses if s in CLEARED_STATUSES),
        "total_evaluated": len(items_eval),
        "total_scoped": len(contract_targets),
        "artifacts": {"summary_json": str(summary_path)},
        "items": items_eval,
        "summary_path": str(summary_path),
    }
    atomic_write_text(summary_path, json.dumps(summary, indent=2) + "\n")
    return summary
