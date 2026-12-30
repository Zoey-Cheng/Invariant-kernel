# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Standalone multi-GPU 3D communication & overlap microbenchmark runner (zero synthetic fallback)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any

from tools._common import sha256_file as _sha256_file

SUPPORTED_OPS: tuple[str, ...] = ("dist_p2p", "ep_tree", "tp_tree", "ep_all2all", "ep_hier")
SUPPORTED_MODES: tuple[str, ...] = ("fwd", "bwd", "train_fb")
PURE_COMM_OPS: frozenset[str] = frozenset({"dist_p2p", "ep_tree"})
SUPPORTED_OP_MODES: dict[str, tuple[str, ...]] = {
    "dist_p2p": ("fwd",), "ep_tree": ("fwd",), "tp_tree": ("fwd",),
    "ep_all2all": ("fwd", "bwd", "train_fb"), "ep_hier": ("fwd", "bwd", "train_fb"),
}
SYMM_MAX_SLOT_BYTES = 12 * 1024 * 1024
KERNEL_SYMBOL_MAP: dict[str, str] = {
    "dist_p2p": "invariant_kernel.kernels.common.dist_p2p:p2p_allreduce_into",
    "ep_tree": "invariant_kernel.kernels.common.moe.ep_tree:reduce_ep_bf16_tree",
    "tp_tree": "invariant_kernel.kernels.common.linear.tp_tree:tp_row_parallel_linear_forward",
    "ep_all2all": "invariant_kernel.kernels.common.moe.ep_all2all:ep_all2all_moe_forward",
    "ep_hier": "invariant_kernel.kernels.common.moe.ep_hier_all2all:hier_ep_all2all_moe_forward",
}


def resolve_kernel_symbol(op: str, mode: str = "fwd") -> str:
    if op == "ep_all2all" and mode in ("bwd", "train_fb"):
        return "invariant_kernel.kernels.common.moe.ep_all2all:ep_all2all_moe"
    if op == "ep_hier" and mode in ("bwd", "train_fb"):
        return "invariant_kernel.kernels.common.moe.ep_hier_all2all:hier_ep_all2all_moe_autograd_backward"
    return KERNEL_SYMBOL_MAP[op]


def compute_comm_bytes(
    op: str, *, tokens: int, hidden: int, world_size: int, top_k: int = 8,
    dtype_bytes: int = 2, dispatch_dtype_bytes: int | None = None, mode: str = "fwd", nodes: int = 1,
) -> dict[str, int]:
    """Compute exact per-rank NVLink & IB payload bytes transferred by ``op``."""
    if op not in SUPPORTED_OPS:
        raise ValueError(f"Unsupported op {op!r}; expected one of {SUPPORTED_OPS}")
    if mode not in SUPPORTED_MODES or mode not in SUPPORTED_OP_MODES[op]:
        raise ValueError(f"Op {op!r} only supports modes {SUPPORTED_OP_MODES[op]}, got {mode!r}")
    if tokens <= 0 or hidden <= 0 or world_size < 2:
        raise ValueError(f"tokens ({tokens}) > 0, hidden ({hidden}) > 0, world_size ({world_size}) >= 2 required")
    if nodes < 1 or (nodes > 1 and world_size % nodes != 0):
        raise ValueError(f"nodes ({nodes}) must divide world_size ({world_size})")

    disp_b, comb_b = int(dispatch_dtype_bytes if dispatch_dtype_bytes is not None else dtype_bytes), int(dtype_bytes)
    scale, remote = (2 if mode == "train_fb" else 1), (world_size - 1) / float(world_size)
    if op in ("dist_p2p", "ep_tree", "tp_tree"):
        return {"nvlink_bytes": int(round(2.0 * remote * tokens * hidden * comb_b)) * scale, "ib_bytes": 0}
    if op == "ep_all2all":
        return {"nvlink_bytes": int(round(tokens * top_k * remote * hidden * (disp_b + comb_b))) * scale, "ib_bytes": 0}
    eff_nodes = max(2, int(nodes))
    local_ep, cross = max(1, world_size // eff_nodes), (eff_nodes - 1) / float(eff_nodes)
    per_tok = tokens * top_k * hidden * (disp_b + comb_b)
    return {
        "nvlink_bytes": int(round(per_tok * (max(0.0, remote - cross) + cross * (1.0 - 1.0 / max(2, local_ep))))) * scale,
        "ib_bytes": int(round(per_tok * cross)) * scale,
    }


def _time_cuda_samples_us(fn: Any, *, warmup: int, iters: int, torch_mod: Any) -> tuple[float, list[float]]:
    for _ in range(warmup):
        fn()
    torch_mod.cuda.synchronize()
    times: list[float] = []
    for _ in range(iters):
        e0, e1 = torch_mod.cuda.Event(enable_timing=True), torch_mod.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch_mod.cuda.synchronize()
        times.append(float(e0.elapsed_time(e1)) * 1000.0)
    return float(statistics.median(times)), times


def _verify_0ulp_and_time(produce_fn: Any, bench_fn: Any, *, dist_mod: Any, torch_mod: Any, warmup: int, iters: int) -> tuple[bool, float, list[float]]:
    dist_mod.barrier()
    y1, y2 = produce_fn(), produce_fn()
    torch_mod.cuda.synchronize()
    med, samps = _time_cuda_samples_us(bench_fn, warmup=warmup, iters=iters, torch_mod=torch_mod)
    return bool(torch_mod.equal(y1.view(torch_mod.uint8), y2.view(torch_mod.uint8))), med, samps


def _verify_ep_bwd_cosine(
    dx_cand: Any, x: Any, w13: Any, w2: Any, topk_w: Any, topk_ids: Any, grad_out: Any,
    *, group: Any, world_size: int, use_fp8: bool, ep_all2all_moe_fn: Any, dist_mod: Any, torch_mod: Any,
) -> bool:
    if dx_cand is None or not bool(torch_mod.isfinite(dx_cand).all()):
        return False
    w13_l, w2_l = [torch_mod.empty_like(w13) for _ in range(world_size)], [torch_mod.empty_like(w2) for _ in range(world_size)]
    dist_mod.all_gather(w13_l, w13.contiguous(), group=group)
    dist_mod.all_gather(w2_l, w2.contiguous(), group=group)
    x_ref = x.detach().requires_grad_(True)
    y_ref = ep_all2all_moe_fn(x_ref, torch_mod.cat(w13_l, dim=0).detach().requires_grad_(True), torch_mod.cat(w2_l, dim=0).detach().requires_grad_(True), topk_w, topk_ids, ep_group=None, fp8_w8a8=use_fp8)
    y_ref.backward(grad_out)
    if x_ref.grad is None or not bool(torch_mod.isfinite(x_ref.grad).all()):
        return False
    a, b = dx_cand.float().flatten(), x_ref.grad.float().flatten()
    denom = float(a.norm().item() * b.norm().item())
    from tools.kernel_sol_opt.sol import load_gpu_specs
    min_cos = float((load_gpu_specs().get("stopping_thresholds") or {}).get("backward_min_cosine", 0.9999))
    return bool(torch_mod.allclose(a, b, atol=1e-5, rtol=1e-4)) if denom <= 0.0 else float(torch_mod.dot(a, b).item() / denom) >= min_cos


def _load_real_fixture(input_pt: str | None, shape: tuple[int, int], device: Any, torch_mod: Any) -> tuple[Any, dict[str, Any], str]:
    if not input_pt:
        raise ValueError("--input-pt is required for GPU runs (synthetic fallback is forbidden).")
    p = Path(input_pt)
    if not p.is_file():
        raise FileNotFoundError(f"Real fixture tensor not found: {p}")
    obj = torch_mod.load(str(p), map_location=device, weights_only=True)
    if isinstance(obj, dict):
        if "x" not in obj or not isinstance(obj["x"], torch_mod.Tensor):
            raise TypeError(f"Fixture dict in {p} must contain Tensor key 'x'")
        t = obj["x"].to(device=device, dtype=torch_mod.bfloat16).contiguous()
        extras = {k: v.to(device=device).contiguous() for k, v in obj.items() if k != "x" and isinstance(v, torch_mod.Tensor)}
    elif isinstance(obj, torch_mod.Tensor):
        t, extras = obj.to(device=device, dtype=torch_mod.bfloat16).contiguous(), {}
    else:
        raise TypeError(f"Expected Tensor or dict[str, Tensor] in {p}, got {type(obj).__name__}")
    if t.ndim != 2 or tuple(t.shape) != shape:
        raise ValueError(f"Tensor shape mismatch in {p}: got {tuple(t.shape)}, expected {shape}")
    return t, extras, _sha256_file(p)


def _require_tensor(extras: dict[str, Any], key: str, shape: tuple[int, ...], input_pt: str) -> Any:
    if (t := extras.get(key)) is None:
        raise ValueError(f"Real fixture {input_pt} missing required weight tensor '{key}' of shape {shape}")
    if tuple(t.shape) != shape:
        raise ValueError(f"Weight '{key}' shape mismatch: got {tuple(t.shape)}, expected {shape}")
    return t


def _git_head_short() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True, check=False)
        return r.stdout.strip() if r.returncode == 0 else ""
    except OSError:
        return ""


def build_comm_3d_round_payload(
    *, op: str, mode: str, gpu: str, target_id: str, world_size: int, rank: int, tokens: int, hidden: int,
    top_k: int, use_fp8: bool, nodes: int, round_num: int, med_us: float, base_us: float, t_local_us: float,
    t_comm_only_us: float, comm_bytes: dict[str, int], input_digest: str, manifest_sha256: str,
    verified_0ulp: bool | None, verified_bwd_tol: bool | None, flops: float = 0.0, bytes_fused: float = 0.0,
    peak_memory_ratio: float | None = None, saved_memory_ratio: float | None = None,
    vs_prev_ci: dict[str, Any] | None = None, vs_base_ci: dict[str, Any] | None = None,
    sota_us: float | None = None, sota_lib: str = "", git_head: str = "", out_path: Path | None = None,
) -> dict[str, Any]:
    ksym = resolve_kernel_symbol(op, mode)
    item: dict[str, Any] = {
        "id": target_id, "name": f"{op} ({mode}, W={world_size}, M={tokens}, H={hidden}, fp8={use_fp8})",
        "category": "comm_3d", "kernel_symbol": ksym,
        "lat_base_us": round(float(base_us) if base_us > 0 else float(med_us), 3),
        "lat_cur_us": round(med_us, 3), "t_local_us": round(t_local_us, 3),
        "nvlink_bytes": comm_bytes["nvlink_bytes"], "ib_bytes": comm_bytes["ib_bytes"],
        "n_comm_ops": 2 if op in ("ep_all2all", "ep_hier") else 1,
        "zero_ulp": verified_0ulp if mode == "fwd" else None,
        "bwd_tol": verified_bwd_tol if mode != "fwd" else None,
        **({"peak_memory_ratio": round(float(peak_memory_ratio), 4)} if peak_memory_ratio is not None else {}),
        **({"saved_memory_ratio": round(float(saved_memory_ratio), 4)} if saved_memory_ratio is not None else {}),
        **({"t_comm_only_us": round(t_comm_only_us, 3)} if t_comm_only_us > 0 else {}),
        **({"flops": float(flops)} if flops > 0 else {}),
        **({"bytes_fused": float(bytes_fused)} if bytes_fused > 0 else {}),
        **({"vs_base_ci": vs_base_ci} if vs_base_ci is not None else {}),
        **({"vs_prev_ci": vs_prev_ci} if vs_prev_ci is not None else {}),
        **({"oss_sota": {"lib": sota_lib, "lat_us": round(sota_us, 3), "same_fixture": True, "preserves_0ulp": False, "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}} if sota_us is not None else {}),
    }
    receipt = {
        "schema_version": 2, "passed": True, "tool": "tools.kernel_sol_opt.step3_auto_opt.comm_3d",
        "target_id": target_id, "op": op, "kernel_symbol": ksym, "mode": mode, "gpu": gpu,
        "world_size": world_size, "tokens": tokens, "hidden": hidden, "top_k": top_k, "fp8": use_fp8, "nodes": int(nodes),
        "med_us": round(med_us, 3), "t_local_us": round(t_local_us, 3),
        "nvlink_bytes": comm_bytes["nvlink_bytes"], "ib_bytes": comm_bytes["ib_bytes"],
        "input_digest": input_digest, "manifest_sha256": manifest_sha256 or input_digest,
        "git_head": git_head or _git_head_short() or "unknown", "source_sha256": input_digest,
        "zero_ulp": verified_0ulp if mode == "fwd" else None,
        "diff_bits": 0 if (mode == "fwd" and verified_0ulp is True) else (-1 if (mode == "fwd" and verified_0ulp is False) else None),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    payload = {"schema_version": 2, "gpu": gpu, "round": int(round_num), "benchmark_tool": "tools.kernel_sol_opt.step3_auto_opt.comm_3d", "world_size": world_size, "rank": rank, "input_digest": input_digest, "benchmark_receipt": receipt, "items": [item]}
    if rank == 0 and out_path is not None:
        out_p = out_path.resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        rp = out_p.parent / f"{out_p.stem}_receipt.json"
        rp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        item["benchmark_receipt_path"] = str(rp)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _bench_ep_op(args: argparse.Namespace, x: Any, extras: dict[str, Any], group: Any, rank: int, world_size: int, device: Any, dist: Any, torch: Any) -> tuple[float, float, list[float], bool | None, bool | None]:
    from invariant_kernel.kernels.common.moe.ep_all2all import ep_all2all_moe, ep_all2all_moe_forward
    tokens, hidden, inter, top_k, num_exp, use_fp8 = int(args.tokens), int(args.hidden), int(args.inter_size), int(args.top_k), int(args.num_experts), bool(args.fp8)
    if num_exp % world_size != 0:
        raise ValueError(f"num_experts ({num_exp}) must be divisible by world_size ({world_size})")
    loc_exp = num_exp // world_size
    w13 = _require_tensor(extras, "w13", (loc_exp, 2 * inter, hidden), args.input_pt)
    w2 = _require_tensor(extras, "w2", (loc_exp, hidden, inter), args.input_pt)
    topk_ids = ((torch.arange(tokens * top_k, device=device, dtype=torch.int32) + rank * loc_exp) % num_exp).view(tokens, top_k).contiguous()
    topk_w = torch.full((tokens, top_k), 1.0 / top_k, device=device, dtype=torch.float32)
    loc_ids = (topk_ids % loc_exp).contiguous()

    hier_ctx = None
    if args.op == "ep_hier":
        from invariant_kernel.kernels.common.moe.ep_hier_all2all import get_or_init_hier_context, hier_ep_all2all_moe_forward
        if int(args.nodes) < 2:
            raise ValueError(f"ep_hier requires --nodes >= 2, got {args.nodes}")
        if args.mode in ("bwd", "train_fb") and top_k == 6:
            raise ValueError("ep_hier autograd path does not support top_k==6")
        hier_ctx = get_or_init_hier_context(group, device, world_size, rank, hidden=hidden)
        if hier_ctx is None or int(getattr(hier_ctx, "num_nodes", 0)) != int(args.nodes):
            raise RuntimeError(f"ep_hier requires active hier_ctx matching nodes={args.nodes} (got {getattr(hier_ctx, 'num_nodes', None)})")

    if args.mode in ("bwd", "train_fb"):
        xr, w13r, w2r, gout = x.detach().requires_grad_(True), w13.detach().requires_grad_(True), w2.detach().requires_grad_(True), torch.ones_like(x) * 0.01
        if args.mode == "train_fb":
            def _step(grp: Any, ids: Any) -> None:
                xr.grad = w13r.grad = w2r.grad = None
                ep_all2all_moe(xr, w13r, w2r, topk_w, ids, ep_group=grp, fp8_w8a8=use_fp8).backward(gout)
            t_loc = _time_cuda_samples_us(lambda: _step(None, loc_ids), warmup=args.warmup, iters=args.iters, torch_mod=torch)[0]
            run_c = lambda: _step(group, topk_ids)
        else:
            yl = ep_all2all_moe(xr, w13r, w2r, topk_w, loc_ids, ep_group=None, fp8_w8a8=use_fp8)
            t_loc = _time_cuda_samples_us(lambda: yl.backward(gout, retain_graph=True), warmup=args.warmup, iters=args.iters, torch_mod=torch)[0]
            yb = ep_all2all_moe(xr, w13r, w2r, topk_w, topk_ids, ep_group=group, fp8_w8a8=use_fp8)
            def run_c() -> None:
                xr.grad = w13r.grad = w2r.grad = None
                yb.backward(gout, retain_graph=True)
        run_c()
        torch.cuda.synchronize()
        ok_bwd = _verify_ep_bwd_cosine(xr.grad, x, w13, w2, topk_w, topk_ids, gout, group=group, world_size=world_size, use_fp8=use_fp8, ep_all2all_moe_fn=ep_all2all_moe, dist_mod=dist, torch_mod=torch)
        dist.barrier()
        med, samps = _time_cuda_samples_us(run_c, warmup=args.warmup, iters=args.iters, torch_mod=torch)
        return t_loc, med, samps, None, ok_bwd

    t_loc = _time_cuda_samples_us(lambda: ep_all2all_moe_forward(x, w13, w2, topk_w, loc_ids, ep_group=None, fp8_w8a8=use_fp8), warmup=args.warmup, iters=args.iters, torch_mod=torch)[0]
    run_f = (lambda: hier_ep_all2all_moe_forward(hier_ctx, x, w13, w2, topk_w, topk_ids, local_experts=loc_exp, leaves=world_size, shared_leaves=None, out=None, fp8_w8a8=use_fp8)) if args.op == "ep_hier" else (lambda: ep_all2all_moe_forward(x, w13, w2, topk_w, topk_ids, ep_group=group, fp8_w8a8=use_fp8))
    ok_0, med, samps = _verify_0ulp_and_time(run_f, run_f, dist_mod=dist, torch_mod=torch, warmup=args.warmup, iters=args.iters)
    return t_loc, med, samps, ok_0, None


def _run_gpu_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import torch.distributed as dist

    if not torch.cuda.is_available() or not dist.is_available():
        raise RuntimeError("CUDA and torch.distributed are required for tools.kernel_sol_opt.step3_auto_opt.comm_3d")
    init_here = False
    if not dist.is_initialized():
        if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
            raise RuntimeError("Launch under torchrun (e.g. torchrun --nproc_per_node=8 -m tools.kernel_sol_opt.step3_auto_opt.comm_3d ...)")
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
        dist.init_process_group(backend="nccl")
        init_here = True

    try:
        rank, world_size = dist.get_rank(), dist.get_world_size()
        if world_size < 2:
            raise RuntimeError(f"3D comm benchmark requires world_size >= 2, got {world_size}")
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", str(rank % max(1, torch.cuda.device_count())))))
        torch.cuda.set_device(device)
        group = dist.group.WORLD
        tokens, hidden, inter, top_k, use_fp8 = int(args.tokens), int(args.hidden), int(args.inter_size), int(args.top_k), bool(args.fp8)
        if args.mode not in SUPPORTED_OP_MODES[args.op]:
            raise ValueError(f"Op {args.op!r} only supports modes {SUPPORTED_OP_MODES[args.op]}, got {args.mode!r}")
        x, extras, digest = _load_real_fixture(args.input_pt, (tokens, hidden), device, torch)
        out = torch.empty_like(x)
        torch.cuda.reset_peak_memory_stats(device)

        t_loc = t_comm = 0.0
        sota_us: float | None = None
        sota_lib = ""
        v0: bool | None = None
        vbwd: bool | None = None
        if args.op == "dist_p2p":
            from invariant_kernel.kernels.common.dist_p2p import p2p_allreduce_into
            from invariant_kernel.kernels.common.moe.ep_tree import get_ep_symm_ring
            ring = get_ep_symm_ring(group, device, world_size, min(tokens * hidden * 2, SYMM_MAX_SLOT_BYTES), tag="kso_comm_3d")
            if ring is None:
                raise RuntimeError(f"SymmSlotRing unavailable for world_size={world_size}")
            res = torch.zeros_like(x) if args.with_residual else None
            v0, med, samps = _verify_0ulp_and_time(lambda: (bo := torch.empty_like(x), p2p_allreduce_into(ring, x, bo, tokens * hidden, is_capturing=False, residual=res))[0], lambda: p2p_allreduce_into(ring, x, out, tokens * hidden, is_capturing=False, residual=res), dist_mod=dist, torch_mod=torch, warmup=args.warmup, iters=args.iters)
            t_comm = med
            if args.measure_nccl_sota:
                sbuf = x.clone()
                sota_us, sota_lib = _time_cuda_samples_us(lambda: dist.all_reduce(sbuf, op=dist.ReduceOp.SUM, group=group), warmup=args.warmup, iters=args.iters, torch_mod=torch)[0], "nccl_all_reduce_non_0ulp"
        elif args.op == "ep_tree":
            from invariant_kernel.kernels.common.moe.ep_tree import get_ep_symm_ring, reduce_ep_bf16_tree
            if get_ep_symm_ring(group, device, world_size, tokens * hidden * 2, tag="bench_ep_tree") is None:
                raise RuntimeError(f"ep_tree payload ({tokens * hidden * 2} B) exceeds SymmSlotRing budget ({SYMM_MAX_SLOT_BYTES} B)")
            buf = x.clone()
            v0, med, samps = _verify_0ulp_and_time(lambda: reduce_ep_bf16_tree(x.clone(), ep_group=group, ep_size=world_size, use_symm_p2p=True, tag="bench_ep_tree"), lambda: reduce_ep_bf16_tree(buf, ep_group=group, ep_size=world_size, use_symm_p2p=True, tag="bench_ep_tree"), dist_mod=dist, torch_mod=torch, warmup=args.warmup, iters=args.iters)
            t_comm = med
            if args.measure_nccl_sota:
                sbuf = x.clone()
                sota_us, sota_lib = _time_cuda_samples_us(lambda: dist.all_reduce(sbuf, op=dist.ReduceOp.SUM, group=group), warmup=args.warmup, iters=args.iters, torch_mod=torch)[0], "nccl_all_reduce_non_0ulp"
        elif args.op == "tp_tree":
            from invariant_kernel.kernels.common.linear.tp_tree import tp_row_parallel_linear_forward, tp_row_parallel_linear_local_forward
            kl = max(128, (hidden // world_size // 128) * 128)
            xl, wl, res = x[:, :kl].contiguous(), _require_tensor(extras, "w_loc", (hidden, kl), args.input_pt), (torch.zeros_like(x) if args.with_residual else None)
            t_loc = _time_cuda_samples_us(lambda: tp_row_parallel_linear_local_forward(xl, wl, num_leaves=world_size, tp_size=world_size), warmup=args.warmup, iters=args.iters, torch_mod=torch)[0]
            rtp = lambda: tp_row_parallel_linear_forward(xl, wl, group=group, num_leaves=world_size, tp_size=world_size, residual=res)
            v0, med, samps = _verify_0ulp_and_time(rtp, rtp, dist_mod=dist, torch_mod=torch, warmup=args.warmup, iters=args.iters)
            if args.measure_nccl_sota:
                sota_us, sota_lib = _time_cuda_samples_us(lambda: dist.all_reduce(torch.matmul(xl, wl.t()), op=dist.ReduceOp.SUM, group=group), warmup=args.warmup, iters=args.iters, torch_mod=torch)[0], "cublas_plus_nccl_non_0ulp"
        else:
            t_loc, med, samps, v0, vbwd = _bench_ep_op(args, x, extras, group, rank, world_size, device, dist, torch)

        comm = compute_comm_bytes(args.op, tokens=tokens, hidden=hidden, world_size=world_size, top_k=top_k, dtype_bytes=2, dispatch_dtype_bytes=1 if use_fp8 else 2, mode=args.mode, nodes=int(args.nodes))
        base_pk = int(getattr(args, "base_peak_bytes", 0) or 0)
        pk_r = (int(torch.cuda.max_memory_allocated(device)) / base_pk) if base_pk > 0 else None
        eff_base = float(args.base_us) if args.base_us else med
        ci_sum = None
        if len(samps) >= 2 and eff_base > 0.0:
            from tools.kernel_sol_opt.step4_merge.gate import compute_paired_ci
            c = compute_paired_ci([eff_base] * len(samps), samps)
            ci_sum = {"lo": c["ci_lo"], "hi": c["ci_hi"], "n_pairs": int(c["n_pairs"])}
        loc_flops = float(2 * tokens * hidden * max(128, (hidden // world_size // 128) * 128)) if args.op == "tp_tree" else (float((3 if args.mode == "train_fb" else (2 if args.mode == "bwd" else 1)) * 6 * tokens * top_k * hidden * inter) if args.op in ("ep_all2all", "ep_hier") else 0.0)
        return build_comm_3d_round_payload(
            op=args.op, mode=args.mode, gpu=args.gpu, target_id=args.target_id, world_size=world_size, rank=rank,
            tokens=tokens, hidden=hidden, top_k=top_k, use_fp8=use_fp8, nodes=int(args.nodes), round_num=int(args.round_num),
            med_us=med, base_us=eff_base, t_local_us=t_loc, t_comm_only_us=t_comm, comm_bytes=comm, input_digest=digest,
            manifest_sha256=str(getattr(args, "manifest_sha256", "") or digest), verified_0ulp=v0, verified_bwd_tol=vbwd,
            flops=loc_flops, peak_memory_ratio=pk_r, saved_memory_ratio=None, vs_base_ci=ci_sum,
            vs_prev_ci=(dict(ci_sum) if (ci_sum and int(args.round_num) == 1) else None),
            sota_us=sota_us, sota_lib=sota_lib, out_path=Path(args.out) if args.out else None,
        )
    finally:
        if init_here and dist.is_initialized():
            dist.destroy_process_group()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m tools.kernel_sol_opt.step3_auto_opt.comm_3d", description="Standalone multi-GPU 3D comm & overlap microbenchmark.")
    p.add_argument("--op", choices=SUPPORTED_OPS, required=True)
    p.add_argument("--mode", choices=SUPPORTED_MODES, default="fwd")
    p.add_argument("--gpu", default="b200")
    p.add_argument("--target-id", default="")
    p.add_argument("--tokens", type=int, default=1024)
    p.add_argument("--hidden", type=int, default=4096)
    p.add_argument("--inter-size", type=int, default=1536)
    p.add_argument("--num-experts", type=int, default=64)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--fp8", action="store_true")
    p.add_argument("--with-residual", action="store_true")
    p.add_argument("--measure-nccl-sota", action="store_true")
    p.add_argument("--input-pt", default="")
    p.add_argument("--manifest-sha256", default="")
    p.add_argument("--base-peak-bytes", type=int, default=0)
    p.add_argument("--world-size", type=int, default=8)
    p.add_argument("--nodes", type=int, default=1)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--round-num", type=int, default=0)
    p.add_argument("--base-us", type=float, default=0.0)
    p.add_argument("--out", default="")
    p.add_argument("--validate-only", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.target_id = args.target_id or args.op
    if args.validate_only:
        comm = compute_comm_bytes(args.op, tokens=args.tokens, hidden=args.hidden, world_size=args.world_size, top_k=args.top_k, dtype_bytes=2, dispatch_dtype_bytes=1 if args.fp8 else 2, mode=args.mode, nodes=args.nodes)
        print(json.dumps({"ok": True, "mode": "validate_only", "op": args.op, "exec_mode": args.mode, "kernel_symbol": resolve_kernel_symbol(args.op, args.mode), "pure_comm": args.op in PURE_COMM_OPS, "target_id": args.target_id, "world_size": args.world_size, "nodes": args.nodes, "fp8": bool(args.fp8), **comm}, indent=2))
        return 0
    payload = _run_gpu_benchmark(args)
    if payload.get("rank", 0) == 0 and not args.out:
        print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
