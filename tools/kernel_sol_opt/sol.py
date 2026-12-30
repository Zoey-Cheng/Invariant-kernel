# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Hardware Speed-of-Light (SOL) calculator for 2D & 3D GPU kernels (F5 + B4 + SOLAR Unfused)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from tools.kernel_sol_opt.config import load_structured

PACKAGE_DATA_SPECS = Path(__file__).resolve().parent / "gpu_specs.toml"
PACKAGE_DATA_POLICY = Path(__file__).resolve().parent / "opt_policy.toml"
GPU_ALIASES: dict[str, str] = {
    "h100": "h100_sxm", "h100_sxm5": "h100_sxm", "b200_sxm": "b200",
    "gb200": "b200", "gb300_sxm": "gb300", "h20_sxm": "h20",
}


def resolve_gpu_spec(gpu_key: str, gpu_specs_map: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    canon = GPU_ALIASES.get(str(gpu_key or "").strip().lower(), str(gpu_key or "").strip().lower())
    if isinstance(spec := gpu_specs_map.get(canon), dict):
        return canon, spec
    raise ValueError(f"Unknown GPU '{gpu_key}' (resolved '{canon}'); supported GPUs: {', '.join(sorted(gpu_specs_map))}")


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in overlay.items():
        out[k] = _deep_merge(out[k], v) if (isinstance(v, dict) and isinstance(out.get(k), dict)) else v
    return out


def _kbench_guard_defaults() -> dict[str, Any]:
    """Single-source sync for shared memory/+1-canary guards when in-repo (CPU-only, no torch)."""
    try:
        from tools.kernel_benchmark import campaign as kb
    except Exception:
        return {}
    return {"stopping_thresholds": {
        "plus1_canary_max_ratio": float(kb.CANARY_PLUS1_THRESHOLD),
        "memory_saved_max_ratio": float(kb.MEM_SAVED_RATIO_LIMIT),
        "memory_saved_slack_mib": float(kb.MEM_SAVED_ABS_SLACK_BYTES) / (1024.0 * 1024.0),
        "memory_peak_max_ratio": float(kb.MEM_TRANSIENT_RATIO_LIMIT),
        "memory_peak_slack_mib": float(kb.MEM_TRANSIENT_ABS_SLACK_BYTES) / (1024.0 * 1024.0),
    }}


def load_gpu_specs(specs_path: Path | str | None = None, overlay_path: Path | str | None = None) -> dict[str, Any]:
    base = load_structured(PACKAGE_DATA_POLICY) if PACKAGE_DATA_POLICY.is_file() else {}
    cfg = _deep_merge(base, _kbench_guard_defaults())
    hw = load_structured(Path(specs_path) if specs_path else PACKAGE_DATA_SPECS)
    if isinstance(hw, dict):
        cfg = _deep_merge(cfg, hw)
    if overlay_path and isinstance(ov := load_structured(Path(overlay_path)), dict):
        cfg = _deep_merge(cfg, ov)
    return cfg


def gpu_arch_family(gpu: dict[str, Any]) -> str:
    arch = str(gpu.get("arch") or "").lower()
    if any(tok in arch for tok in ("100", "103", "110", "120")):
        return "sm100"
    return "sm90" if "90" in arch else (arch or "unknown")


def peak_tflops(gpu: dict[str, Any], precision: str, practical: bool = False) -> float:
    p = str(precision or "bf16").lower()
    if p in ("fp4", "nvfp4"):
        if "fp4_tc_tflops" in gpu or "fp4_tc_practical_tflops" in gpu:
            if practical and gpu.get("fp4_tc_practical_tflops") is not None:
                return float(gpu["fp4_tc_practical_tflops"])
            if gpu.get("fp4_tc_tflops") is not None:
                return float(gpu["fp4_tc_tflops"])
            return float(gpu["fp4_tc_practical_tflops"])
        if gpu_arch_family(gpu) != "sm100":
            raise ValueError(f"Unsupported precision '{precision}' on non-SM100 arch ({gpu.get('arch')})")
        return peak_tflops(gpu, "fp8", practical=practical) * 2.0
    p = "fp32_simt" if p == "fp32" else ("fp8" if p == "mxfp8" else p)
    keys = {"bf16": ("bf16_tc_practical_tflops", "bf16_tc_tflops"), "fp8": ("fp8_tc_practical_tflops", "fp8_tc_tflops"), "fp32_simt": ("fp32_simt_practical_tflops", "fp32_simt_tflops")}
    if p not in keys:
        raise ValueError(f"Unsupported precision: {precision}")
    pk, tk = keys[p]
    return float(gpu.get(pk, gpu[tk]) if practical else gpu[tk])


def hbm_bw_tb_s(gpu: dict[str, Any], practical: bool = False) -> float:
    return float(gpu.get("hbm_bw_practical_tb_s", gpu["hbm_bw_tb_s"]) if practical else gpu["hbm_bw_tb_s"])


def gpu_ridge_point(gpu: dict[str, Any], precision: str = "bf16", practical: bool = True) -> float:
    bw = hbm_bw_tb_s(gpu, practical=practical)
    return peak_tflops(gpu, precision, practical=practical) / bw if bw > 0.0 else 0.0


def l2_bw_tb_s(gpu: dict[str, Any], practical: bool = False) -> float:
    val = gpu.get("l2_bw_practical_tb_s", gpu.get("l2_bw_tb_s")) if practical else gpu.get("l2_bw_tb_s", gpu.get("l2_bw_practical_tb_s"))
    return float(val) if (val is not None and float(val) > 0.0) else hbm_bw_tb_s(gpu, practical=practical) * 2.5


def sfu_tops(gpu: dict[str, Any], practical: bool = False) -> float:
    val = gpu.get("sfu_practical_tops", gpu.get("sfu_tops")) if practical else gpu.get("sfu_tops", gpu.get("sfu_practical_tops"))
    return float(val) if (val is not None and float(val) > 0.0) else peak_tflops(gpu, "fp32_simt", practical=practical) * 0.0625


def comm_bw_gb_s(gpu: dict[str, Any], link: str, practical: bool = True) -> float:
    if str(link or "nvlink").lower() == "nvlink":
        return float(gpu.get("nvlink_practical_gb_s", gpu["nvlink_uni_gb_s"]) if practical else gpu["nvlink_uni_gb_s"])
    return float(gpu.get("ib_practical_gb_s", gpu["ib_uni_gb_s"]) if practical else gpu["ib_uni_gb_s"])


def compute_collective_comm_bytes(collective_op: str, world_size: int, payload_bytes: float) -> float:
    n, p = max(1, int(world_size)), max(0.0, float(payload_bytes))
    if n <= 1 or p <= 0.0:
        return 0.0
    op = str(collective_op or "").strip().lower()
    if op in ("allreduce", "all_reduce", "ar"):
        return 2.0 * (n - 1) / n * p
    if op in ("allgather", "all_gather", "ag", "reducescatter", "reduce_scatter", "rs", "all2all", "all_to_all", "a2a"):
        return (n - 1) / n * p
    if op in ("p2p", "sendrecv", "send_recv"):
        return p
    raise ValueError(f"Unsupported collective_op '{collective_op}'")


def scale_theo_to_practical(item: dict[str, Any], gpu: dict[str, Any], sol_theo_pct: float) -> float:
    sub, prec = str(item.get("op_subtype", "")).lower(), str(item.get("precision", "bf16")).lower()
    if any(k in sub for k in ("hbm", "norm", "head_vjp")):
        theo, prac = hbm_bw_tb_s(gpu, practical=False), hbm_bw_tb_s(gpu, practical=True)
    else:
        p = "fp8" if ("fp8" in sub or prec == "fp8") else ("fp32_simt" if ("fp32" in sub or prec == "fp32_simt") else "bf16")
        theo, prac = peak_tflops(gpu, p, practical=False), peak_tflops(gpu, p, practical=True)
    return sol_theo_pct * (theo / prac) if prac > 0 else sol_theo_pct


def _compute_engine_times_us(gpu: dict[str, Any], precision: str, flops: float, simt_flops: float, sfu_ops: float, bytes_val: float, *, practical: bool, mem_bw_tb: float | None = None) -> tuple[float, float, float, float]:
    bw = mem_bw_tb if mem_bw_tb is not None else hbm_bw_tb_s(gpu, practical=practical)
    return (
        flops / (peak_tflops(gpu, precision, practical=practical) * 1e6) if flops > 0 else 0.0,
        simt_flops / (peak_tflops(gpu, "fp32_simt", practical=practical) * 1e6) if simt_flops > 0 else 0.0,
        sfu_ops / (sfu_tops(gpu, practical=practical) * 1e6) if sfu_ops > 0 else 0.0,
        bytes_val / (bw * 1e6) if (bytes_val > 0 and bw > 0) else 0.0,
    )


def _compute_2d_unfused_time_us(item: dict[str, Any], gpu: dict[str, Any], precision: str, t_floor: float, num_launches: int, t_math_prac: float, t_hbm_prac: float, t_sol_prac: float, bytes_fused: float, mem_bw_prac: float | None = None) -> float | None:
    if (raw_t := item.get("t_unfused_us")) is not None and float(raw_t) > 0.0:
        return float(raw_t)
    bw = float(mem_bw_prac) if (mem_bw_prac is not None and float(mem_bw_prac) > 0.0) else hbm_bw_tb_s(gpu, practical=True)
    simple_floor = float(gpu["latency_floor_us"]["simple"])
    if isinstance(sks := item.get("sub_kernels"), list) and sks:
        total = 0.0
        for sk in sks:
            if not isinstance(sk, dict):
                continue
            sk_fl = float(sk["t_floor_us"]) if (sk.get("t_floor_us") is not None and float(sk["t_floor_us"]) > 0.0) else float(gpu["latency_floor_us"].get(str(sk.get("latency_floor_class", "simple")), simple_floor))
            total += max(sk_fl, *_compute_engine_times_us(gpu, str(sk.get("precision", precision)), float(sk.get("flops", 0.0) or 0.0), float(sk.get("simt_flops", 0.0) or 0.0), float(sk.get("sfu_ops", 0.0) or 0.0), float(sk.get("bytes", sk.get("bytes_fused", 0.0)) or 0.0), practical=True, mem_bw_tb=bw))
        if total > 0.0:
            return total
    if (raw_bu := item.get("bytes_unfused")) is not None and float(raw_bu) > bytes_fused and bw > 0.0:
        bu = float(raw_bu)
        ef = max(0, int(item.get("unfused_num_launches", num_launches) or num_launches) - num_launches) * simple_floor
        return max(t_floor + ef, bu / (bw * 1e6)) if t_hbm_prac >= t_math_prac else t_sol_prac + ((bu - bytes_fused) / (bw * 1e6)) + ef
    return None


def compute_item_sol(item: dict[str, Any], gpu: dict[str, Any], lat_override_us: float | None = None) -> dict[str, Any]:
    lat_us = float(lat_override_us if lat_override_us is not None else item.get("lat_cur_us", 0.0))
    cat, precision = str(item.get("category", "single_2d")), str(item.get("precision", "bf16"))
    base_floor = float(gpu["latency_floor_us"].get(str(item.get("latency_floor_class", "simple")), gpu["latency_floor_us"]["simple"]))
    num_l = max(1, int(item.get("num_launches", 1) or 1))
    ef = item.get("small_m_floor_us")
    t_floor = float(ef) if (ef is not None and float(ef) > 0) else base_floor * num_l
    l2_reg = "hot_l2" if str(item.get("l2_regime", "")).strip().lower() == "hot_l2" else "cold_l2"
    out: dict[str, Any] = {
        "sol_theo_pct": None, "sol_compute_theo_pct": None, "sol_practical_pct": None,
        "unfused_sol_pct": None, "fusion_gap_pct": None, "t_sol_prac_us": None, "t_unfused_us": None,
        "delta_us": None, "bottleneck_engine": None, "dram_traffic_ratio": None, "l2_regime": l2_reg,
        "below_small_m_knee": False, "l2_resident_warning": None, "ratio_vs_practical_overlap": None,
        "ratio_vs_theo_floor": None, "derived_comm_bytes": None, "t_floor_us": t_floor,
    }
    flops, simt, sfu = float(item.get("flops", 0.0)), float(item.get("simt_flops", 0.0) or 0.0), float(item.get("sfu_ops", 0.0) or 0.0)
    bf = float(item.get("bytes_fused", item.get("bytes", 0.0)))
    if float(item.get("dram_actual_bytes", 0.0) or 0.0) > 0 and bf > 0:
        out["dram_traffic_ratio"] = round(float(item["dram_actual_bytes"]) / bf, 3)

    if cat == "comm_3d":
        link = str(item.get("comm_link", "nvlink"))
        tl_p, tc_p, tl_t, tc_t = item.get("t_local_us"), item.get("t_comm_us"), item.get("t_local_theo_us"), item.get("t_comm_theo_us")
        if item.get("nvlink_bytes") or item.get("ib_bytes"):
            nb, ib = float(item.get("nvlink_bytes", 0.0) or 0.0), float(item.get("ib_bytes", 0.0) or 0.0)
            hier = str(item.get("comm_topology", "pipelined")).lower() == "hierarchical"
            comb = (lambda a, b: a + b) if hier else max
            if tc_p is None:
                tc_p = comb(nb / (comm_bw_gb_s(gpu, "nvlink", True) * 1e3) if nb > 0 else 0.0, ib / (comm_bw_gb_s(gpu, "ib", True) * 1e3) if ib > 0 else 0.0)
            if tc_t is None:
                tc_t = comb(nb / (comm_bw_gb_s(gpu, "nvlink", False) * 1e3) if nb > 0 else 0.0, ib / (comm_bw_gb_s(gpu, "ib", False) * 1e3) if ib > 0 else 0.0)
        elif item.get("comm_bytes") or (item.get("collective_op") and item.get("world_size") and item.get("payload_bytes")):
            cb = float(item["comm_bytes"]) if item.get("comm_bytes") else compute_collective_comm_bytes(str(item["collective_op"]), int(item["world_size"]), float(item["payload_bytes"]))
            if not item.get("comm_bytes"):
                out["derived_comm_bytes"] = cb
            if cb > 0:
                tc_p = tc_p if tc_p is not None else cb / (comm_bw_gb_s(gpu, link, True) * 1e3)
                tc_t = tc_t if tc_t is not None else cb / (comm_bw_gb_s(gpu, link, False) * 1e3)

        if flops > 0 or simt > 0 or sfu > 0 or bf > 0:
            tlp_r = max(_compute_engine_times_us(gpu, precision, flops, simt, sfu, bf, practical=True))
            tlt_r = max(_compute_engine_times_us(gpu, precision, flops, simt, sfu, bf, practical=False))
            tl_p = min(float(tl_p), tlp_r) if tl_p is not None else tlp_r
            tl_t = max(float(tl_t), tlt_r) if tl_t is not None else tlt_r

        if tl_p is not None and tc_p is not None:
            tlf, tcf, tef = float(tl_p), float(tc_p), max(0.0, float(item.get("t_epilogue_us", 0.0) or 0.0))
            t_id = max(t_floor, tlf, tcf, tef)
            out["t_sol_prac_us"] = t_id
            if t_id > 0:
                out["bottleneck_engine"] = "comm" if tcf >= max(tlf, tef, t_floor) else ("local" if max(tlf, tef) >= t_floor else "launch")
                if lat_us > 0:
                    out["ratio_vs_practical_overlap"] = lat_us / t_id
            if tlf > 0 and tcf > 0 and (t_ser := max(t_floor, tlf + tcf + tef)) > t_id:
                u_pct = (t_id / t_ser) * 100.0
                out.update({"t_unfused_us": t_ser, "delta_us": t_ser - t_id, "unfused_sol_pct": u_pct, "fusion_gap_pct": max(0.0, 100.0 - u_pct)})
        if lat_us > 0:
            t_emp = item.get("t_floor_empirical_us")
            denom = float(t_emp) if (t_emp is not None and float(t_emp) > 0) else (max(float(tl_t or 0.0), float(tc_t or 0.0)) or None)
            if denom and denom > 0:
                out["ratio_vs_theo_floor"] = lat_us / denom
        return out

    if flops > 0 or simt > 0 or sfu > 0 or bf > 0:
        mbw_t = l2_bw_tb_s(gpu, False) if l2_reg == "hot_l2" else hbm_bw_tb_s(gpu, False)
        mbw_p = l2_bw_tb_s(gpu, True) if l2_reg == "hot_l2" else hbm_bw_tb_s(gpu, True)
        ttc_t, tsi_t, tsf_t, tm_t = _compute_engine_times_us(gpu, precision, flops, simt, sfu, bf, practical=False, mem_bw_tb=mbw_t)
        ttc_p, tsi_p, tsf_p, tm_p = _compute_engine_times_us(gpu, precision, flops, simt, sfu, bf, practical=True, mem_bw_tb=mbw_p)
        t_math_p, t_sol_t, t_sol_p = max(ttc_p, tsi_p, tsf_p), max(ttc_t, tsi_t, tsf_t, tm_t), max(t_floor, ttc_p, tsi_p, tsf_p, tm_p)
        out["t_sol_prac_us"] = t_sol_p
        out["below_small_m_knee"] = bool(t_sol_p < float(item.get("small_m_knee_roof_us", 10.0) or 10.0) or (bf > 0 and (bf / 1e6) < float(gpu.get("small_m_knee_mb", 16.0) or 16.0) and tm_p >= t_math_p))
        out["bottleneck_engine"] = max((("tc", ttc_p), ("l2" if l2_reg == "hot_l2" else "hbm", tm_p), ("sfu", tsf_p), ("simt", tsi_p), ("launch", t_floor)), key=lambda kv: kv[1])[0]
        if lat_us > 0:
            if (tc_t := max(ttc_t, tsi_t, tsf_t)) > 0:
                out["sol_compute_theo_pct"] = (tc_t / lat_us) * 100.0
            if t_sol_t > 0:
                out["sol_theo_pct"] = (t_sol_t / lat_us) * 100.0
            if t_sol_p > 0:
                out["sol_practical_pct"] = (t_sol_p / lat_us) * 100.0
        if t_sol_p > 0:
            if (tu := _compute_2d_unfused_time_us(item, gpu, precision, t_floor, num_l, t_math_p, tm_p, t_sol_p, bf, mem_bw_prac=mbw_p)) is not None and tu > t_sol_p:
                u_pct = (t_sol_p / tu) * 100.0
                out.update({"t_unfused_us": tu, "delta_us": tu - t_sol_p, "unfused_sol_pct": u_pct, "fusion_gap_pct": max(0.0, 100.0 - u_pct)})
            l2_mb = float(gpu.get("l2_mb", 0.0) or 0.0)
            rbu = item.get("bytes_unfused")
            if rbu is None and isinstance(item.get("sub_kernels"), list):
                sk_b = sum(float(sk.get("bytes", sk.get("bytes_fused", 0.0)) or 0.0) for sk in item["sub_kernels"] if isinstance(sk, dict))
                rbu = sk_b if sk_b > bf else None
            if l2_mb > 0 and rbu is not None and float(rbu) > bf and 0 < (imb := ((float(rbu) - bf) / 2.0) / 1e6) <= l2_mb * 0.8:
                out["l2_resident_warning"] = f"Intermediate tensor (~{imb:.1f} MB) fits in L2 ({l2_mb:.1f} MB); HBM unfused_sol_pct may overestimate fusion_gap_pct."
    return out


def evaluate_spec(spec: dict[str, Any], gpu_specs_cfg: dict[str, Any]) -> dict[str, Any]:
    gpu_key = str(spec["gpu"]).lower()
    if gpu_key not in gpu_specs_cfg["gpus"]:
        raise KeyError(f"Unknown GPU '{gpu_key}'. Available: {list(gpu_specs_cfg['gpus'])}")
    gpu, th = gpu_specs_cfg["gpus"][gpu_key], gpu_specs_cfg["stopping_thresholds"]
    phys_line, ftrig = float(th.get("physical_sol_practical_pct", 90.0)), float(th.get("fusion_gap_trigger_pct", 15.0))
    cat, prec, fcls, cmode = str(spec.get("category", "single_2d")), str(spec.get("precision", "bf16")), str(spec.get("latency_floor_class", "simple")), str(spec.get("comm_mode", "ce_sharp")).lower()
    results = []
    for b in spec.get("buckets", ()):
        m = compute_item_sol({**b, "category": cat, "precision": prec, "latency_floor_class": fcls, "comm_mode": cmode}, gpu)
        row: dict[str, Any] = {"name": b.get("name", "bucket"), "lat_us": float(b.get("lat_cur_us", 0.0)), **m, "fusion_priority": bool(m["fusion_gap_pct"] is not None and m["fusion_gap_pct"] >= ftrig)}
        if cat == "comm_3d":
            tr = float(th["comm_hybrid"]["max_ratio_sm_only" if cmode == "sm_only" else "max_ratio_ce_sharp"])
            row.update({"target_ratio": tr, "meets_sol": bool(m["ratio_vs_practical_overlap"] is not None and m["ratio_vs_practical_overlap"] <= tr)})
        else:
            row.update({"target_practical_pct": phys_line, "meets_sol": bool(m["sol_practical_pct"] is not None and m["sol_practical_pct"] >= phys_line)})
        results.append(row)
    out: dict[str, Any] = {"op": spec.get("op", "unknown"), "gpu": gpu_key, "category": cat, "precision": prec, "fusion_gap_trigger_pct": ftrig, "buckets": results}
    if isinstance(spec.get("candidates"), list) and spec["candidates"]:
        out["candidate_ranking"] = rank_fusion_candidates([{"category": cat, "precision": prec, "latency_floor_class": fcls, "comm_mode": cmode, **c} for c in spec["candidates"] if isinstance(c, dict)], gpu, layer_us=spec.get("layer_us"), fusion_gap_trigger_pct=ftrig, e2e_gain_floor_pct=float(spec.get("e2e_gain_floor_pct", th.get("e2e_gain_floor_pct", 0.3))), top_k=spec.get("top_k"), memory_screen_min_mb=float(th.get("memory_screen_min_mb", 64.0)))
    return out


def rank_fusion_candidates(
    candidates: list[dict[str, Any]], gpu: dict[str, Any], layer_us: float | None = None,
    fusion_gap_trigger_pct: float = 15.0, e2e_gain_floor_pct: float = 0.3,
    top_k: int | None = None, memory_screen_min_mb: float = 64.0,
) -> dict[str, Any]:
    layer_f = float(layer_us) if (layer_us is not None and float(layer_us) > 0.0) else None
    ranked = []
    for idx, c in enumerate(candidates):
        if not isinstance(c, dict):
            continue
        name, cat = str(c.get("id") or c.get("name") or f"cand_{idx}"), str(c.get("category", "multi_serial"))
        m = compute_item_sol({**c, "lat_cur_us": 0.0}, gpu)
        delta_us, occ = float(m.get("delta_us") or 0.0), max(1, int(c.get("occurrences", 1) or 1))
        tot_d, fgap, eng = delta_us * occ, m.get("fusion_gap_pct"), m.get("bottleneck_engine")
        e2e_ub = (tot_d / layer_f) * 100.0 if layer_f else (float(c["e2e_share"]) * float(fgap) if (c.get("e2e_share") is not None and fgap is not None) else float(fgap or 0.0))
        veto = str(c.get("veto_code") or "").strip().lower()
        track = str(c.get("track") or "forward_0ulp").strip().lower()
        direction = str(c.get("direction") or ("bwd" if track == "backward_tol" else "fwd")).strip().lower()
        relaxed = veto == "forward_0ulp_reduction_order" and (direction == "bwd" or track == "backward_tol")
        if relaxed:
            veto = ""
        saved_mb = float(c.get("saved_memory_bytes", 0.0) or 0.0) / 1e6
        mem_hit = bool(c.get("saves_quadratic_memory") or c.get("eliminates_redundant_copy") or saved_mb >= float(memory_screen_min_mb))
        screen = "4engine_time_screen"

        if c.get("shared_base_exists") and not c.get("force_model_specific"):
            dec, reason = "reuse_shared", f"Reuse Layer-1 shared base ({c.get('shared_base_target_id') or 'shared_base'})"
        elif veto:
            dec, reason = "vetoed", f"Legality veto: {veto}"
        elif delta_us > 0.0 and fgap is not None and float(fgap) >= fusion_gap_trigger_pct and (layer_f is None or e2e_ub >= e2e_gain_floor_pct):
            dec, reason = "fuse_candidate", f"Saves {delta_us:.1f} us ({float(fgap):.1f}% gap, engine={eng})"
        elif mem_hit:
            dec, screen, reason = "fuse_candidate", "memory_copy_screen", f"Promoted by memory/zero-copy screen (saves {saved_mb:.0f} MB)"
        else:
            dec, reason = "exempt", f"Below screen (delta={delta_us:.1f}us, gap={fgap}, e2e_ub={e2e_ub:.2f}%)"

        strat = "reuse_or_skip" if dec != "fuse_candidate" else ("fuse_memory_zero_copy_r1" if screen == "memory_copy_screen" else ("3d_stream_overlap_r1" if cat == "comm_3d" else ("fuse_r1_direct" if eng in ("hbm", "l2", "launch") else "stabilize_main_engine_then_epilogue")))
        ranked.append({
            "name": name, "category": cat, "direction": direction, "precision": str(c.get("precision") or "bf16").lower(),
            "relaxed_backward_ulp": relaxed, "decision": dec, "screen_source": screen, "r1_strategy": strat, "bottleneck_engine": eng,
            "t_sol_prac_us": round(float(m["t_sol_prac_us"]), 3) if m["t_sol_prac_us"] is not None else None,
            "t_unfused_us": round(float(m["t_unfused_us"]), 3) if m["t_unfused_us"] is not None else None,
            "delta_us": round(delta_us, 3), "occurrences": occ, "total_delta_us": round(tot_d, 3),
            "saved_memory_mb": round(saved_mb, 2),
            "unfused_sol_pct": round(float(m["unfused_sol_pct"]), 2) if m["unfused_sol_pct"] is not None else None,
            "fusion_gap_pct": round(float(fgap), 2) if fgap is not None else None, "e2e_gain_ub_pct": round(e2e_ub, 3),
            "l2_resident_warning": m.get("l2_resident_warning"), "reason": reason,
        })
    ranked.sort(key=lambda r: (r["decision"] != "fuse_candidate", bool(r.get("l2_resident_warning")), -r["e2e_gain_ub_pct"], -r["total_delta_us"], -r["saved_memory_mb"], r["name"]))
    actionable = [r["name"] for r in ranked if r["decision"] == "fuse_candidate"]
    return {"layer_us": layer_f, "fusion_gap_trigger_pct": fusion_gap_trigger_pct, "e2e_gain_floor_pct": e2e_gain_floor_pct, "selected_candidates": actionable[: int(top_k)] if (top_k and int(top_k) > 0) else actionable, "ranked": ranked}
