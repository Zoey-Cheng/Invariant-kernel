# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Hardware Speed-of-Light (SOL) calculator for 2D & 3D GPU kernels.

Design invariants (post Round 1 & Round 2 audit):
- F5: `t_sol_theo` excludes `t_floor` so fast small-M kernels never false-trigger
      FLOOR_INVALIDATED (>100.5% theoretical peak).
- B4: 3D kernels compute BOTH `ratio_vs_theo_floor` (using theoretical chip/NVLink/IB
      peaks for FLOOR_INVALIDATED) AND `ratio_vs_practical_overlap` (using calibrated
      practical ceilings for DONE_SOL).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from tools.kernel_sol_opt.config import load_structured

PACKAGE_DATA_SPECS = Path(__file__).resolve().parent / "data" / "gpu_specs.toml"

GPU_ALIASES: dict[str, str] = {
    "h100": "h100_sxm",
    "h100_sxm5": "h100_sxm",
    "b200_sxm": "b200",
    "gb200": "b200",
    "gb300_sxm": "gb300",
    "h20_sxm": "h20",
}


def resolve_gpu_spec(
    gpu_key: str,
    gpu_specs_map: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Resolve canonical GPU key and spec fail-closed (supports standard aliases like h100 -> h100_sxm)."""
    raw = str(gpu_key or "").strip().lower()
    canon = GPU_ALIASES.get(raw, raw)
    spec = gpu_specs_map.get(canon)
    if isinstance(spec, dict):
        return canon, spec
    supported = ", ".join(sorted(gpu_specs_map.keys()))
    raise ValueError(f"Unknown GPU '{gpu_key}' (resolved '{canon}'); supported GPUs: {supported}")


def _deep_merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in overlay.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_gpu_specs(specs_path: Path | str | None = None, overlay_path: Path | str | None = None) -> dict[str, Any]:
    cfg = load_structured(Path(specs_path) if specs_path else PACKAGE_DATA_SPECS)
    if overlay_path:
        ov = load_structured(Path(overlay_path))
        if isinstance(ov, dict):
            cfg = _deep_merge(cfg, ov)
    return cfg


def gpu_arch_family(gpu: dict[str, Any]) -> str:
    """Return normalized GPU arch family (``sm100`` for SM100/SM103 Blackwell, ``sm90`` for Hopper)."""
    arch = str(gpu.get("arch") or "").lower()
    if any(tok in arch for tok in ("100", "103", "110", "120")):
        return "sm100"
    if "90" in arch:
        return "sm90"
    return arch or "unknown"


def peak_tflops(gpu: dict[str, Any], precision: str, practical: bool = False) -> float:
    p = str(precision or "bf16").lower()
    if p == "fp32":
        p = "fp32_simt"
    elif p == "mxfp8":
        p = "fp8"
    elif p in ("fp4", "nvfp4"):
        if "fp4_tc_tflops" in gpu or "fp4_tc_practical_tflops" in gpu:
            if practical:
                return float(gpu.get("fp4_tc_practical_tflops", gpu["fp4_tc_tflops"]))
            return float(gpu["fp4_tc_tflops"])
        if gpu_arch_family(gpu) != "sm100":
            raise ValueError(f"Unsupported precision '{precision}' on non-SM100 arch ({gpu.get('arch')})")
        # SM100 NVFP4 tensor core peak is 2x FP8 peak
        return peak_tflops(gpu, "fp8", practical=practical) * 2.0
    keys = {
        "bf16": ("bf16_tc_practical_tflops", "bf16_tc_tflops"),
        "fp8": ("fp8_tc_practical_tflops", "fp8_tc_tflops"),
        "fp32_simt": ("fp32_simt_practical_tflops", "fp32_simt_tflops"),
    }
    if p not in keys:
        raise ValueError(f"Unsupported precision: {precision}")
    prac_k, theo_k = keys[p]
    if practical:
        return float(gpu.get(prac_k, gpu[theo_k]))
    return float(gpu[theo_k])


def gpu_ridge_point(gpu: dict[str, Any], precision: str = "bf16", practical: bool = True) -> float:
    """Compute FLOPs/Byte Roofline ridge point for a given GPU and precision."""
    bw = hbm_bw_tb_s(gpu, practical=practical)
    if bw <= 0.0:
        return 0.0
    return peak_tflops(gpu, precision, practical=practical) / bw


def hbm_bw_tb_s(gpu: dict[str, Any], practical: bool = False) -> float:
    if practical:
        return float(gpu.get("hbm_bw_practical_tb_s", gpu["hbm_bw_tb_s"]))
    return float(gpu["hbm_bw_tb_s"])


def l2_bw_tb_s(gpu: dict[str, Any], practical: bool = False) -> float:
    """L2 cache aggregate bandwidth in TB/s for hot_l2 decode targets."""
    if practical:
        val = gpu.get("l2_bw_practical_tb_s", gpu.get("l2_bw_tb_s"))
    else:
        val = gpu.get("l2_bw_tb_s", gpu.get("l2_bw_practical_tb_s"))
    if val is not None and float(val) > 0.0:
        return float(val)
    return hbm_bw_tb_s(gpu, practical=practical) * 2.5


def compute_collective_comm_bytes(collective_op: str, world_size: int, payload_bytes: float) -> float:
    """Derive exact per-rank collective wire bytes from op topology + world_size + payload."""
    n = max(1, int(world_size))
    p = max(0.0, float(payload_bytes))
    if n <= 1 or p <= 0.0:
        return 0.0
    op = str(collective_op or "").strip().lower()
    if op in ("allreduce", "all_reduce", "ar"):
        return 2.0 * (n - 1) / n * p
    if op in ("allgather", "all_gather", "ag", "reducescatter", "reduce_scatter", "rs", "all2all", "all_to_all", "a2a"):
        return (n - 1) / n * p
    if op in ("p2p", "sendrecv", "send_recv"):
        return p
    raise ValueError(f"Unsupported collective_op '{collective_op}' (use allreduce/allgather/reducescatter/all2all/p2p)")


def sfu_tops(gpu: dict[str, Any], practical: bool = False) -> float:
    """Special Function Unit (exp/tanh/rsqrt) throughput in TOPS (1e12 ops/s)."""
    if practical:
        val = gpu.get("sfu_practical_tops", gpu.get("sfu_tops"))
    else:
        val = gpu.get("sfu_tops", gpu.get("sfu_practical_tops"))
    if val is not None and float(val) > 0.0:
        return float(val)
    # Conservative fallback: 16 SFU ops/clk/SM = 1/16 of FP32 SIMT FMA (128 cores * 2 FLOPs/clk)
    return peak_tflops(gpu, "fp32_simt", practical=practical) * 0.0625


def comm_bw_gb_s(gpu: dict[str, Any], link: str, practical: bool = True) -> float:
    lk = str(link or "nvlink").lower()
    if lk == "nvlink":
        return float(gpu.get("nvlink_practical_gb_s", gpu["nvlink_uni_gb_s"]) if practical else gpu["nvlink_uni_gb_s"])
    return float(gpu.get("ib_practical_gb_s", gpu["ib_uni_gb_s"]) if practical else gpu["ib_uni_gb_s"])


def scale_theo_to_practical(item: dict[str, Any], gpu: dict[str, Any], sol_theo_pct: float) -> float:
    sub = str(item.get("op_subtype", "")).lower()
    prec = str(item.get("precision", "bf16")).lower()
    if "hbm" in sub or "norm" in sub or "head_vjp" in sub:
        theo = hbm_bw_tb_s(gpu, practical=False)
        prac = hbm_bw_tb_s(gpu, practical=True)
    else:
        p = "fp8" if ("fp8" in sub or prec == "fp8") else ("fp32_simt" if ("fp32" in sub or prec == "fp32_simt") else "bf16")
        theo = peak_tflops(gpu, p, practical=False)
        prac = peak_tflops(gpu, p, practical=True)
    return sol_theo_pct * (theo / prac) if prac > 0 else sol_theo_pct


def _compute_2d_unfused_time_us(
    item: dict[str, Any],
    gpu: dict[str, Any],
    precision: str,
    t_floor: float,
    num_launches: int,
    t_math_prac: float,
    t_hbm_prac: float,
    t_sol_prac: float,
    bytes_fused: float,
    mem_bw_prac: float | None = None,
) -> float | None:
    """Resolve pre-hoc 2D Unfused analytical time (strictly independent of measured latency).

    Priority: explicit `t_unfused_us` -> `sub_kernels` sum -> `bytes_unfused` (> `bytes_fused`).
    """
    raw_t = item.get("t_unfused_us")
    if raw_t is not None and float(raw_t) > 0.0:
        return float(raw_t)

    bw_prac = float(mem_bw_prac) if (mem_bw_prac is not None and float(mem_bw_prac) > 0.0) else hbm_bw_tb_s(gpu, practical=True)
    simple_floor = float(gpu["latency_floor_us"]["simple"])

    sub_kernels = item.get("sub_kernels")
    if isinstance(sub_kernels, list) and sub_kernels:
        total_us = 0.0
        for sk in sub_kernels:
            if not isinstance(sk, dict):
                continue
            sk_prec = str(sk.get("precision", precision))
            sk_fcls = str(sk.get("latency_floor_class", "simple"))
            sk_floor = (
                float(sk["t_floor_us"])
                if sk.get("t_floor_us") is not None and float(sk["t_floor_us"]) > 0.0
                else float(gpu["latency_floor_us"].get(sk_fcls, simple_floor))
            )
            sk_flops = float(sk.get("flops", 0.0) or 0.0)
            sk_simt = float(sk.get("simt_flops", 0.0) or 0.0)
            sk_sfu = float(sk.get("sfu_ops", 0.0) or 0.0)
            sk_bytes = float(sk.get("bytes", sk.get("bytes_fused", 0.0)) or 0.0)
            sk_math = sk_flops / (peak_tflops(gpu, sk_prec, practical=True) * 1e6) if sk_flops > 0.0 else 0.0
            sk_simt_us = sk_simt / (peak_tflops(gpu, "fp32_simt", practical=True) * 1e6) if sk_simt > 0.0 else 0.0
            sk_sfu_us = sk_sfu / (sfu_tops(gpu, practical=True) * 1e6) if sk_sfu > 0.0 else 0.0
            sk_hbm = sk_bytes / (bw_prac * 1e6) if sk_bytes > 0.0 else 0.0
            total_us += max(sk_floor, sk_math, sk_simt_us, sk_sfu_us, sk_hbm)
        if total_us > 0.0:
            return total_us

    raw_bytes_u = item.get("bytes_unfused")
    if raw_bytes_u is not None and float(raw_bytes_u) > bytes_fused and bw_prac > 0.0:
        bytes_u = float(raw_bytes_u)
        extra_launches = max(0, int(item.get("unfused_num_launches", num_launches) or num_launches) - num_launches)
        extra_floor = extra_launches * simple_floor
        if t_hbm_prac >= t_math_prac:
            return max(t_floor + extra_floor, bytes_u / (bw_prac * 1e6))
        # Compute-bound kernel with extra unfused intermediate HBM traffic serialized outside compute
        return t_sol_prac + ((bytes_u - bytes_fused) / (bw_prac * 1e6)) + extra_floor

    return None


def compute_item_sol(item: dict[str, Any], gpu: dict[str, Any], lat_override_us: float | None = None) -> dict[str, float | None]:
    """Compute theoretical, practical, and pre-hoc Unfused SOL metrics from raw FLOPs / bytes / comm_bytes."""
    lat_us = float(lat_override_us if lat_override_us is not None else item.get("lat_cur_us", 0.0))
    cat = str(item.get("category", "single_2d"))
    precision = str(item.get("precision", "bf16"))
    floor_cls = str(item.get("latency_floor_class", "simple"))
    base_floor = float(gpu["latency_floor_us"].get(floor_cls, gpu["latency_floor_us"]["simple"]))
    num_launches = max(1, int(item.get("num_launches", 1) or 1))
    explicit_floor = item.get("small_m_floor_us")
    t_floor = float(explicit_floor) if (explicit_floor is not None and float(explicit_floor) > 0) else base_floor * num_launches

    l2_regime = "hot_l2" if str(item.get("l2_regime", "")).strip().lower() == "hot_l2" else "cold_l2"
    out: dict[str, Any] = {
        "sol_theo_pct": None,
        "sol_compute_theo_pct": None,
        "sol_practical_pct": None,
        "unfused_sol_pct": None,
        "fusion_gap_pct": None,
        "t_sol_prac_us": None,
        "t_unfused_us": None,
        "delta_us": None,
        "bottleneck_engine": None,
        "dram_traffic_ratio": None,
        "l2_regime": l2_regime,
        "below_small_m_knee": False,
        "l2_resident_warning": None,
        "ratio_vs_practical_overlap": None,
        "ratio_vs_theo_floor": None,
        "derived_comm_bytes": None,
        "t_floor_us": t_floor,
    }

    flops = float(item.get("flops", 0.0))
    simt_flops = float(item.get("simt_flops", 0.0) or 0.0)
    sfu_ops = float(item.get("sfu_ops", 0.0) or 0.0)
    bytes_fused = float(item.get("bytes_fused", item.get("bytes", 0.0)))
    dram_actual = float(item.get("dram_actual_bytes", 0.0) or 0.0)
    if dram_actual > 0.0 and bytes_fused > 0.0:
        out["dram_traffic_ratio"] = round(dram_actual / bytes_fused, 3)

    if cat == "comm_3d":
        link = str(item.get("comm_link", "nvlink"))
        t_local_prac = item.get("t_local_us")
        t_comm_prac = item.get("t_comm_us")
        t_local_theo = item.get("t_local_theo_us")
        t_comm_theo = item.get("t_comm_theo_us")

        if item.get("nvlink_bytes") or item.get("ib_bytes"):
            nvl_b = float(item.get("nvlink_bytes", 0.0) or 0.0)
            ib_b = float(item.get("ib_bytes", 0.0) or 0.0)
            t_nvl_p = nvl_b / (comm_bw_gb_s(gpu, "nvlink", practical=True) * 1e3) if nvl_b > 0 else 0.0
            t_ib_p = ib_b / (comm_bw_gb_s(gpu, "ib", practical=True) * 1e3) if ib_b > 0 else 0.0
            t_nvl_t = nvl_b / (comm_bw_gb_s(gpu, "nvlink", practical=False) * 1e3) if nvl_b > 0 else 0.0
            t_ib_t = ib_b / (comm_bw_gb_s(gpu, "ib", practical=False) * 1e3) if ib_b > 0 else 0.0
            topo = str(item.get("comm_topology", "pipelined")).lower()
            if t_comm_prac is None:
                t_comm_prac = (t_nvl_p + t_ib_p) if topo == "hierarchical" else max(t_nvl_p, t_ib_p)
            if t_comm_theo is None:
                t_comm_theo = (t_nvl_t + t_ib_t) if topo == "hierarchical" else max(t_nvl_t, t_ib_t)
        elif item.get("comm_bytes"):
            cb = float(item["comm_bytes"])
            if t_comm_prac is None:
                t_comm_prac = cb / (comm_bw_gb_s(gpu, link, practical=True) * 1e3)
            if t_comm_theo is None:
                t_comm_theo = cb / (comm_bw_gb_s(gpu, link, practical=False) * 1e3)
        elif item.get("collective_op") and item.get("world_size") and item.get("payload_bytes"):
            cb = compute_collective_comm_bytes(
                str(item["collective_op"]),
                int(item["world_size"]),
                float(item["payload_bytes"]),
            )
            out["derived_comm_bytes"] = cb
            if cb > 0.0:
                if t_comm_prac is None:
                    t_comm_prac = cb / (comm_bw_gb_s(gpu, link, practical=True) * 1e3)
                if t_comm_theo is None:
                    t_comm_theo = cb / (comm_bw_gb_s(gpu, link, practical=False) * 1e3)

        if flops > 0 or simt_flops > 0 or sfu_ops > 0 or bytes_fused > 0:
            t_math_p = flops / (peak_tflops(gpu, precision, practical=True) * 1e6) if flops > 0 else 0.0
            t_simt_p = simt_flops / (peak_tflops(gpu, "fp32_simt", practical=True) * 1e6) if simt_flops > 0 else 0.0
            t_sfu_p = sfu_ops / (sfu_tops(gpu, practical=True) * 1e6) if sfu_ops > 0 else 0.0
            t_hbm_p = bytes_fused / (hbm_bw_tb_s(gpu, practical=True) * 1e6) if bytes_fused > 0 else 0.0
            t_local_prac_raw = max(t_math_p, t_simt_p, t_sfu_p, t_hbm_p)
            # Authoritatively cap client t_local_us by raw FLOP/byte practical time (blocks fake flops=1 bypass)
            t_local_prac = min(float(t_local_prac), t_local_prac_raw) if t_local_prac is not None else t_local_prac_raw
            t_math_t = flops / (peak_tflops(gpu, precision, practical=False) * 1e6) if flops > 0 else 0.0
            t_simt_t = simt_flops / (peak_tflops(gpu, "fp32_simt", practical=False) * 1e6) if simt_flops > 0 else 0.0
            t_sfu_t = sfu_ops / (sfu_tops(gpu, practical=False) * 1e6) if sfu_ops > 0 else 0.0
            t_hbm_t = bytes_fused / (hbm_bw_tb_s(gpu, practical=False) * 1e6) if bytes_fused > 0 else 0.0
            t_local_theo_raw = max(t_math_t, t_simt_t, t_sfu_t, t_hbm_t)
            # Authoritatively floor t_local_theo by raw FLOP/byte theoretical time (blocks t_local_theo_us=1.0 bypass)
            t_local_theo = max(float(t_local_theo), t_local_theo_raw) if t_local_theo is not None else t_local_theo_raw

        if t_local_prac is not None and t_comm_prac is not None:
            t_loc_f = float(t_local_prac)
            t_com_f = float(t_comm_prac)
            t_epi_f = max(0.0, float(item.get("t_epilogue_us", 0.0) or 0.0))
            t_ideal_prac = max(t_floor, t_loc_f, t_com_f, t_epi_f)
            out["t_sol_prac_us"] = t_ideal_prac
            if t_ideal_prac > 0:
                if t_com_f >= t_loc_f and t_com_f >= t_epi_f and t_com_f >= t_floor:
                    out["bottleneck_engine"] = "comm"
                elif max(t_loc_f, t_epi_f) >= t_floor:
                    out["bottleneck_engine"] = "local"
                else:
                    out["bottleneck_engine"] = "launch"
            if lat_us > 0 and t_ideal_prac > 0:
                out["ratio_vs_practical_overlap"] = lat_us / t_ideal_prac
            # SOLAR pre-hoc 3D Unfused (zero-overlap serial) SOL: T_ideal / max(T_floor, T_local + T_comm + T_epilogue)
            if t_loc_f > 0.0 and t_com_f > 0.0:
                t_serial = max(t_floor, t_loc_f + t_com_f + t_epi_f)
                if t_serial > t_ideal_prac:
                    u_pct = (t_ideal_prac / t_serial) * 100.0
                    out["t_unfused_us"] = t_serial
                    out["delta_us"] = t_serial - t_ideal_prac
                    out["unfused_sol_pct"] = u_pct
                    out["fusion_gap_pct"] = max(0.0, 100.0 - u_pct)

        if lat_us <= 0:
            return out

        # B4: Theoretical floor NEVER uses conservative practical bandwidth (e.g. 450 GB/s on 900 GB/s NVLink5).
        # Fallback to t_comm_theo (or t_local_theo) if the counterpart is absent so FLOOR_INVALIDATED stays live.
        t_emp = item.get("t_floor_empirical_us")
        if t_emp is not None and float(t_emp) > 0:
            out["ratio_vs_theo_floor"] = lat_us / float(t_emp)
        elif t_local_theo is not None and t_comm_theo is not None:
            t_ideal_theo = max(float(t_local_theo), float(t_comm_theo))
            if t_ideal_theo > 0:
                out["ratio_vs_theo_floor"] = lat_us / t_ideal_theo
        elif t_comm_theo is not None and float(t_comm_theo) > 0:
            out["ratio_vs_theo_floor"] = lat_us / float(t_comm_theo)
        elif t_local_theo is not None and float(t_local_theo) > 0:
            out["ratio_vs_theo_floor"] = lat_us / float(t_local_theo)
        return out

    if flops > 0 or simt_flops > 0 or sfu_ops > 0 or bytes_fused > 0:
        # F5: Theoretical 4-engine max excludes `t_floor` so fast kernels (<15 us) don't false-trigger >100.5%.
        mem_bw_theo = l2_bw_tb_s(gpu, practical=False) if l2_regime == "hot_l2" else hbm_bw_tb_s(gpu, practical=False)
        mem_bw_prac = l2_bw_tb_s(gpu, practical=True) if l2_regime == "hot_l2" else hbm_bw_tb_s(gpu, practical=True)
        mem_engine_name = "l2" if l2_regime == "hot_l2" else "hbm"

        t_tc_theo = flops / (peak_tflops(gpu, precision, practical=False) * 1e6) if flops > 0 else 0.0
        t_simt_theo = simt_flops / (peak_tflops(gpu, "fp32_simt", practical=False) * 1e6) if simt_flops > 0 else 0.0
        t_sfu_theo = sfu_ops / (sfu_tops(gpu, practical=False) * 1e6) if sfu_ops > 0 else 0.0
        t_hbm_theo = bytes_fused / (mem_bw_theo * 1e6) if bytes_fused > 0 else 0.0
        t_sol_theo = max(t_tc_theo, t_simt_theo, t_sfu_theo, t_hbm_theo)

        t_tc_prac = flops / (peak_tflops(gpu, precision, practical=True) * 1e6) if flops > 0 else 0.0
        t_simt_prac = simt_flops / (peak_tflops(gpu, "fp32_simt", practical=True) * 1e6) if simt_flops > 0 else 0.0
        t_sfu_prac = sfu_ops / (sfu_tops(gpu, practical=True) * 1e6) if sfu_ops > 0 else 0.0
        t_hbm_prac = bytes_fused / (mem_bw_prac * 1e6) if bytes_fused > 0 else 0.0
        t_math_prac = max(t_tc_prac, t_simt_prac, t_sfu_prac)
        t_sol_prac = max(t_floor, t_tc_prac, t_simt_prac, t_sfu_prac, t_hbm_prac)

        out["t_sol_prac_us"] = t_sol_prac
        knee_roof_us = float(item.get("small_m_knee_roof_us", 10.0) or 10.0)
        knee_mb = float(gpu.get("small_m_knee_mb", 16.0) or 16.0)
        ws_mb = bytes_fused / 1e6
        out["below_small_m_knee"] = bool(
            t_sol_prac < knee_roof_us
            or (bytes_fused > 0.0 and ws_mb < knee_mb and t_hbm_prac >= t_math_prac)
        )
        engine_times = [
            ("tc", t_tc_prac),
            (mem_engine_name, t_hbm_prac),
            ("sfu", t_sfu_prac),
            ("simt", t_simt_prac),
            ("launch", t_floor),
        ]
        out["bottleneck_engine"] = max(engine_times, key=lambda kv: kv[1])[0]

        if lat_us > 0:
            t_comp_theo = max(t_tc_theo, t_simt_theo, t_sfu_theo)
            if t_comp_theo > 0:
                out["sol_compute_theo_pct"] = (t_comp_theo / lat_us) * 100.0
            if t_sol_theo > 0:
                out["sol_theo_pct"] = (t_sol_theo / lat_us) * 100.0
            if t_sol_prac > 0:
                out["sol_practical_pct"] = (t_sol_prac / lat_us) * 100.0

        if t_sol_prac > 0:
            t_unfused_us = _compute_2d_unfused_time_us(
                item, gpu, precision, t_floor, num_launches, t_math_prac, t_hbm_prac, t_sol_prac, bytes_fused,
                mem_bw_prac=mem_bw_prac,
            )
            if t_unfused_us is not None and t_unfused_us > t_sol_prac:
                u_pct = (t_sol_prac / t_unfused_us) * 100.0
                out["t_unfused_us"] = t_unfused_us
                out["delta_us"] = t_unfused_us - t_sol_prac
                out["unfused_sol_pct"] = u_pct
                out["fusion_gap_pct"] = max(0.0, 100.0 - u_pct)
            l2_mb = float(gpu.get("l2_mb", 0.0) or 0.0)
            raw_bu = item.get("bytes_unfused")
            if raw_bu is None and isinstance(item.get("sub_kernels"), list):
                sk_bytes_sum = sum(
                    float(sk.get("bytes", sk.get("bytes_fused", 0.0)) or 0.0)
                    for sk in item["sub_kernels"]
                    if isinstance(sk, dict)
                )
                if sk_bytes_sum > bytes_fused:
                    raw_bu = sk_bytes_sum
            if l2_mb > 0.0 and raw_bu is not None and float(raw_bu) > bytes_fused:
                inter_mb = ((float(raw_bu) - bytes_fused) / 2.0) / 1e6
                if 0.0 < inter_mb <= l2_mb * 0.8:
                    out["l2_resident_warning"] = (
                        f"Intermediate tensor (~{inter_mb:.1f} MB) fits in L2 ({l2_mb:.1f} MB); "
                        "HBM unfused_sol_pct may overestimate fusion_gap_pct if L2 caches intermediate traffic."
                    )
    return out


def evaluate_spec(spec: dict[str, Any], gpu_specs_cfg: dict[str, Any]) -> dict[str, Any]:
    """Evaluate a standalone operator YAML spec (`kernel_sol_opt sol --spec <op.yaml>`)."""
    gpu_key = str(spec["gpu"]).lower()
    if gpu_key not in gpu_specs_cfg["gpus"]:
        raise KeyError(f"Unknown GPU '{gpu_key}'. Available: {list(gpu_specs_cfg['gpus'])}")
    gpu = gpu_specs_cfg["gpus"][gpu_key]
    thresholds = gpu_specs_cfg["stopping_thresholds"]
    phys_prac_line = float(thresholds.get("physical_sol_practical_pct", 92.0))
    fusion_trigger = float(thresholds.get("fusion_gap_trigger_pct", 15.0))
    cat = str(spec.get("category", "single_2d"))
    precision = str(spec.get("precision", "bf16"))
    floor_cls = str(spec.get("latency_floor_class", "simple"))
    comm_mode = str(spec.get("comm_mode", "ce_sharp")).lower()

    results = []
    for bucket in spec.get("buckets", []):
        item = {
            **bucket,
            "category": cat,
            "precision": precision,
            "latency_floor_class": floor_cls,
            "comm_mode": comm_mode,
        }
        m = compute_item_sol(item, gpu)
        fgap = m["fusion_gap_pct"]
        row: dict[str, Any] = {
            "name": bucket.get("name", "bucket"),
            "lat_us": float(bucket.get("lat_cur_us", 0.0)),
            **m,
            "fusion_priority": bool(fgap is not None and fgap >= fusion_trigger),
        }
        if cat == "comm_3d":
            target_r = float(
                thresholds["comm_hybrid"]["max_ratio_sm_only"]
                if comm_mode == "sm_only"
                else thresholds["comm_hybrid"]["max_ratio_ce_sharp"]
            )
            r = m["ratio_vs_practical_overlap"]
            row["target_ratio"] = target_r
            row["meets_sol"] = bool(r is not None and r <= target_r)
        else:
            sp = m["sol_practical_pct"]
            row["target_practical_pct"] = phys_prac_line
            row["meets_sol"] = bool(sp is not None and sp >= phys_prac_line)
        results.append(row)

    out: dict[str, Any] = {
        "op": spec.get("op", "unknown"),
        "gpu": gpu_key,
        "category": cat,
        "precision": precision,
        "fusion_gap_trigger_pct": fusion_trigger,
        "buckets": results,
    }
    if isinstance(spec.get("candidates"), list) and spec["candidates"]:
        cands = [
            {
                "category": cat,
                "precision": precision,
                "latency_floor_class": floor_cls,
                "comm_mode": comm_mode,
                **c,
            }
            for c in spec["candidates"]
            if isinstance(c, dict)
        ]
        out["candidate_ranking"] = rank_fusion_candidates(
            cands,
            gpu,
            layer_us=spec.get("layer_us"),
            fusion_gap_trigger_pct=fusion_trigger,
            e2e_gain_floor_pct=float(spec.get("e2e_gain_floor_pct", 0.3)),
            top_k=spec.get("top_k"),
        )
    return out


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
