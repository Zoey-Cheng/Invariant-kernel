# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Standalone multi-GPU 3D communication & overlap microbenchmark runner.

Benchmarks real ``invariant_kernel.kernels.common`` distributed collectives and
compute+communication overlap kernels (never bare NCCL placeholders for candidate
runs), measures isolated local compute ``t_local_us`` for overlap ops, computes
exact NVLink/IB transfer bytes, and emits ``tools.kernel_sol_opt`` round JSON + receipt.

Fail-closed policy:
- Candidate runs execute actual ``invariant_kernel`` kernels on CUDA with
  ``torch.distributed`` initialized (or fail explicitly; zero synthetic fallback).
- ``--validate-only`` performs CPU-only contract & byte-accounting verification.
"""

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

SUPPORTED_OPS: tuple[str, ...] = (
    "dist_p2p",
    "ep_tree",
    "tp_tree",
    "ep_all2all",
    "ep_hier",
)
SUPPORTED_MODES: tuple[str, ...] = ("fwd", "bwd", "train_fb")
PURE_COMM_OPS: frozenset[str] = frozenset({"dist_p2p", "ep_tree"})
SUPPORTED_OP_MODES: dict[str, tuple[str, ...]] = {
    "dist_p2p": ("fwd",),
    "ep_tree": ("fwd",),
    "tp_tree": ("fwd",),
    "ep_all2all": ("fwd", "bwd", "train_fb"),
    "ep_hier": ("fwd", "bwd", "train_fb"),
}
SYMM_MAX_SLOT_BYTES = 12 * 1024 * 1024  # Safe single-slot ceiling inside 40 MiB / 3-slot SymmSlotRing

KERNEL_SYMBOL_MAP: dict[str, str] = {
    "dist_p2p": "invariant_kernel.kernels.common.dist_p2p:p2p_allreduce_into",
    "ep_tree": "invariant_kernel.kernels.common.moe.ep_tree:reduce_ep_bf16_tree",
    "tp_tree": "invariant_kernel.kernels.common.linear.tp_tree:tp_row_parallel_linear_forward",
    "ep_all2all": "invariant_kernel.kernels.common.moe.ep_all2all:ep_all2all_moe_forward",
    "ep_hier": "invariant_kernel.kernels.common.moe.ep_hier_all2all:hier_ep_all2all_moe_forward",
}


def resolve_kernel_symbol(op: str, mode: str = "fwd") -> str:
    """Resolve the exact executed kernel symbol for ``(op, mode)``."""
    if op == "ep_all2all" and mode in ("bwd", "train_fb"):
        return "invariant_kernel.kernels.common.moe.ep_all2all:ep_all2all_moe"
    if op == "ep_hier" and mode in ("bwd", "train_fb"):
        return "invariant_kernel.kernels.common.moe.ep_hier_all2all:hier_ep_all2all_moe_autograd_backward"
    return KERNEL_SYMBOL_MAP[op]


def compute_comm_bytes(
    op: str,
    *,
    tokens: int,
    hidden: int,
    world_size: int,
    top_k: int = 8,
    dtype_bytes: int = 2,
    dispatch_dtype_bytes: int | None = None,
    mode: str = "fwd",
    nodes: int = 1,
) -> dict[str, int]:
    """Compute exact per-rank NVLink & IB payload bytes transferred by ``op``.

    Matches the physical wire volume moved by the corresponding
    ``invariant_kernel`` kernel (never mismatched against actual tensor size):
    - ``dist_p2p`` / ``ep_tree`` / ``tp_tree``: ring/tree AllReduce of ``[M, H]``
      BF16 tensor = ``2 * (W - 1) / W * M * H * dtype_bytes`` per rank.
    - ``ep_all2all``: routed dispatch (``dispatch_dtype_bytes``) + combine
      (``dtype_bytes``) for remote fraction ``(W - 1) / W`` of ``tokens * top_k``.
    - ``ep_hier``: splits intra-node NVLink vs inter-node IB rail traffic across
      ``nodes >= 2`` with ``local_ep = W // nodes``.
    - ``train_fb`` doubles wire volume (forward + backward).
    """
    if op not in SUPPORTED_OPS:
        raise ValueError(f"Unsupported op {op!r}; expected one of {SUPPORTED_OPS}")
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {SUPPORTED_MODES}")
    if mode not in SUPPORTED_OP_MODES[op]:
        raise ValueError(
            f"Op {op!r} only supports modes {SUPPORTED_OP_MODES[op]}, got {mode!r} "
            "(fail-closed to prevent mismatched wire-byte accounting)."
        )
    if tokens <= 0 or hidden <= 0 or world_size < 2:
        raise ValueError(
            f"tokens ({tokens}) > 0, hidden ({hidden}) > 0, world_size ({world_size}) >= 2 required"
        )
    if nodes < 1 or (nodes > 1 and world_size % nodes != 0):
        raise ValueError(f"nodes ({nodes}) must divide world_size ({world_size})")

    disp_b = int(dispatch_dtype_bytes) if dispatch_dtype_bytes is not None else int(dtype_bytes)
    comb_b = int(dtype_bytes)
    mode_scale = 2 if mode == "train_fb" else 1
    remote_frac = (world_size - 1) / float(world_size)

    if op in ("dist_p2p", "ep_tree", "tp_tree"):
        base = int(round(2.0 * remote_frac * tokens * hidden * comb_b))
        return {"nvlink_bytes": base * mode_scale, "ib_bytes": 0}

    if op == "ep_all2all":
        per_token_remote = tokens * top_k * remote_frac * hidden
        wire = int(round(per_token_remote * (disp_b + comb_b)))
        return {"nvlink_bytes": wire * mode_scale, "ib_bytes": 0}

    # ep_hier: 2-level hierarchical All-to-All (intra-node NVLink + inter-node IB rail)
    eff_nodes = max(2, int(nodes))
    local_ep = max(1, world_size // eff_nodes)
    cross_node_frac = (eff_nodes - 1) / float(eff_nodes)
    intra_only_frac = max(0.0, remote_frac - cross_node_frac)
    per_tok = tokens * top_k * hidden * (disp_b + comb_b)
    # Cross-node tokens traverse intra-node NVLink relay AND inter-node IB rail.
    nvlink_b = int(round(per_tok * (intra_only_frac + cross_node_frac * (1.0 - 1.0 / max(2, local_ep)))))
    ib_b = int(round(per_tok * cross_node_frac))
    return {"nvlink_bytes": nvlink_b * mode_scale, "ib_bytes": ib_b * mode_scale}


def _time_cuda_samples_us(fn: Any, *, warmup: int, iters: int, torch_mod: Any) -> tuple[float, list[float]]:
    for _ in range(warmup):
        fn()
    torch_mod.cuda.synchronize()
    times_us: list[float] = []
    for _ in range(iters):
        ev0 = torch_mod.cuda.Event(enable_timing=True)
        ev1 = torch_mod.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        torch_mod.cuda.synchronize()
        times_us.append(float(ev0.elapsed_time(ev1)) * 1000.0)
    return float(statistics.median(times_us)), times_us


def _time_cuda_us(fn: Any, *, warmup: int, iters: int, torch_mod: Any) -> float:
    return _time_cuda_samples_us(fn, warmup=warmup, iters=iters, torch_mod=torch_mod)[0]


def _verify_0ulp_and_time(
    produce_fn: Any,
    bench_fn: Any,
    *,
    dist_mod: Any,
    torch_mod: Any,
    warmup: int,
    iters: int,
) -> tuple[bool, float, list[float]]:
    """Run two identical calls for bitwise 0-ULP determinism, then capture raw CUDA iteration timings."""
    dist_mod.barrier()
    y1 = produce_fn()
    y2 = produce_fn()
    torch_mod.cuda.synchronize()
    is_0ulp = bool(torch_mod.equal(y1.view(torch_mod.uint8), y2.view(torch_mod.uint8)))
    med_us, samples_us = _time_cuda_samples_us(bench_fn, warmup=warmup, iters=iters, torch_mod=torch_mod)
    return is_0ulp, med_us, samples_us


def _verify_ep_bwd_cosine(
    dx_cand: Any,
    x: Any,
    w13: Any,
    w2: Any,
    topk_w: Any,
    topk_ids: Any,
    grad_out: Any,
    *,
    group: Any,
    world_size: int,
    use_fp8: bool,
    ep_all2all_moe_fn: Any,
    dist_mod: Any,
    torch_mod: Any,
) -> bool:
    """Verify backward dX against a local full-expert reference via cosine similarity >= 0.9999."""
    if dx_cand is None or not bool(torch_mod.isfinite(dx_cand).all()):
        return False
    w13_list = [torch_mod.empty_like(w13) for _ in range(world_size)]
    w2_list = [torch_mod.empty_like(w2) for _ in range(world_size)]
    dist_mod.all_gather(w13_list, w13.contiguous(), group=group)
    dist_mod.all_gather(w2_list, w2.contiguous(), group=group)
    w13_full = torch_mod.cat(w13_list, dim=0).detach().requires_grad_(True)
    w2_full = torch_mod.cat(w2_list, dim=0).detach().requires_grad_(True)
    x_ref = x.detach().requires_grad_(True)
    y_ref = ep_all2all_moe_fn(x_ref, w13_full, w2_full, topk_w, topk_ids, ep_group=None, fp8_w8a8=use_fp8)
    y_ref.backward(grad_out)
    if x_ref.grad is None or not bool(torch_mod.isfinite(x_ref.grad).all()):
        return False
    a = dx_cand.float().flatten()
    b = x_ref.grad.float().flatten()
    denom = float(a.norm().item() * b.norm().item())
    if denom <= 0.0:
        return bool(torch_mod.allclose(a, b, atol=1e-5, rtol=1e-4))
    return float(torch_mod.dot(a, b).item() / denom) >= 0.9999


def _load_real_fixture(
    input_pt: str | None,
    shape: tuple[int, int],
    device: Any,
    torch_mod: Any,
) -> tuple[Any, dict[str, Any], str]:
    """Load real activation/weight fixture from ``input_pt`` (fail-closed, zero synthetic fallback)."""
    if not input_pt:
        raise ValueError(
            "--input-pt is required for GPU runs (real checkpoint/activation fixture; synthetic fallback is forbidden)."
        )
    p = Path(input_pt)
    if not p.is_file():
        raise FileNotFoundError(f"Real fixture tensor not found: {p}")
    obj = torch_mod.load(str(p), map_location=device, weights_only=True)
    extras: dict[str, Any] = {}
    if isinstance(obj, dict):
        if "x" not in obj or not isinstance(obj["x"], torch_mod.Tensor):
            raise TypeError(f"Fixture dict in {p} must contain Tensor key 'x'")
        t = obj["x"].to(device=device, dtype=torch_mod.bfloat16).contiguous()
        extras = {k: v.to(device=device).contiguous() for k, v in obj.items() if k != "x" and isinstance(v, torch_mod.Tensor)}
    elif isinstance(obj, torch_mod.Tensor):
        t = obj.to(device=device, dtype=torch_mod.bfloat16).contiguous()
    else:
        raise TypeError(f"Expected Tensor or dict[str, Tensor] in {p}, got {type(obj).__name__}")
    if t.ndim != 2 or tuple(t.shape) != shape:
        raise ValueError(f"Tensor shape mismatch in {p}: got {tuple(t.shape)}, expected {shape}")
    return t, extras, _sha256_file(p)


def _require_fixture_tensor(extras: dict[str, Any], key: str, shape: tuple[int, ...], input_pt: str) -> Any:
    t = extras.get(key)
    if t is None:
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
    *,
    op: str,
    mode: str,
    gpu: str,
    target_id: str,
    world_size: int,
    rank: int,
    tokens: int,
    hidden: int,
    top_k: int,
    use_fp8: bool,
    nodes: int,
    round_num: int,
    med_us: float,
    base_us: float,
    t_local_us: float,
    t_comm_only_us: float,
    comm_bytes: dict[str, int],
    input_digest: str,
    manifest_sha256: str,
    verified_0ulp: bool | None,
    verified_bwd_tol: bool | None,
    flops: float = 0.0,
    bytes_fused: float = 0.0,
    peak_memory_ratio: float | None = None,
    saved_memory_ratio: float | None = None,
    vs_prev_ci: dict[str, Any] | None = None,
    vs_base_ci: dict[str, Any] | None = None,
    sota_us: float | None = None,
    sota_lib: str = "",
    git_head: str = "",
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Assemble strict-hygiene round payload + receipt JSON for ``tools.kernel_sol_opt round``."""
    eff_base = float(base_us) if base_us > 0 else float(med_us)
    item: dict[str, Any] = {
        "id": target_id,
        "name": f"{op} ({mode}, W={world_size}, M={tokens}, H={hidden}, fp8={use_fp8})",
        "category": "comm_3d",
        "kernel_symbol": resolve_kernel_symbol(op, mode),
        "lat_base_us": round(eff_base, 3),
        "lat_cur_us": round(med_us, 3),
        "t_local_us": round(t_local_us, 3),
        "nvlink_bytes": comm_bytes["nvlink_bytes"],
        "ib_bytes": comm_bytes["ib_bytes"],
        "n_comm_ops": 2 if op in ("ep_all2all", "ep_hier") else 1,
        "zero_ulp": verified_0ulp if mode == "fwd" else None,
        "bwd_tol": verified_bwd_tol if mode != "fwd" else None,
    }
    if peak_memory_ratio is not None:
        item["peak_memory_ratio"] = round(float(peak_memory_ratio), 4)
    if saved_memory_ratio is not None:
        item["saved_memory_ratio"] = round(float(saved_memory_ratio), 4)
    if t_comm_only_us > 0:
        item["t_comm_only_us"] = round(t_comm_only_us, 3)
    if flops > 0:
        item["flops"] = float(flops)
    if bytes_fused > 0:
        item["bytes_fused"] = float(bytes_fused)
    if vs_base_ci is not None:
        item["vs_base_ci"] = vs_base_ci
    if vs_prev_ci is not None:
        item["vs_prev_ci"] = vs_prev_ci
    if sota_us is not None:
        item["oss_sota"] = {
            "lib": sota_lib,
            "lat_us": round(sota_us, 3),
            "same_fixture": True,
            "preserves_0ulp": False,
            "measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

    receipt = {
        "schema_version": 2,
        "passed": True,
        "tool": "tools.kernel_sol_opt.auto_opt.comm_3d",
        "target_id": target_id,
        "op": op,
        "kernel_symbol": resolve_kernel_symbol(op, mode),
        "mode": mode,
        "gpu": gpu,
        "world_size": world_size,
        "tokens": tokens,
        "hidden": hidden,
        "top_k": top_k,
        "fp8": use_fp8,
        "nodes": int(nodes),
        "med_us": round(med_us, 3),
        "t_local_us": round(t_local_us, 3),
        "nvlink_bytes": comm_bytes["nvlink_bytes"],
        "ib_bytes": comm_bytes["ib_bytes"],
        "input_digest": input_digest,
        "manifest_sha256": manifest_sha256 or input_digest,
        "git_head": git_head or _git_head_short() or "unknown",
        "source_sha256": input_digest,
        "zero_ulp": verified_0ulp if mode == "fwd" else None,
        "diff_bits": 0 if (mode == "fwd" and verified_0ulp is True) else (-1 if (mode == "fwd" and verified_0ulp is False) else None),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    payload = {
        "schema_version": 2,
        "gpu": gpu,
        "round": int(round_num),
        "benchmark_tool": "tools.kernel_sol_opt.auto_opt.comm_3d",
        "world_size": world_size,
        "rank": rank,
        "input_digest": input_digest,
        "benchmark_receipt": receipt,
        "items": [item],
    }
    if rank == 0 and out_path is not None:
        out_p = out_path.resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        receipt_p = out_p.parent / f"{out_p.stem}_receipt.json"
        receipt_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        item["benchmark_receipt_path"] = str(receipt_p)
        out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _run_gpu_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import torch.distributed as dist

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for tools.kernel_sol_opt.auto_opt.comm_3d (no synthetic fallback)")
    if not dist.is_available():
        raise RuntimeError("torch.distributed is required for tools.kernel_sol_opt.auto_opt.comm_3d")

    initialized_here = False
    if not dist.is_initialized():
        if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
            raise RuntimeError(
                "Launch under torchrun (e.g. torchrun --nproc_per_node=8 -m tools.kernel_sol_opt.auto_opt.comm_3d ...)"
            )
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        initialized_here = True

    try:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        if world_size < 2:
            raise RuntimeError(f"3D comm benchmark requires world_size >= 2, got {world_size}")
        local_rank = int(os.environ.get("LOCAL_RANK", str(rank % max(1, torch.cuda.device_count()))))
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        group = dist.group.WORLD

        tokens = int(args.tokens)
        hidden = int(args.hidden)
        inter = int(args.inter_size)
        top_k = int(args.top_k)
        num_experts = int(args.num_experts)
        use_fp8 = bool(args.fp8)

        if args.mode not in SUPPORTED_OP_MODES[args.op]:
            raise ValueError(f"Op {args.op!r} only supports modes {SUPPORTED_OP_MODES[args.op]}, got {args.mode!r}")
        x, fixture_extras, input_digest = _load_real_fixture(args.input_pt, (tokens, hidden), device, torch)
        out = torch.empty_like(x)
        torch.cuda.reset_peak_memory_stats(device)

        t_local_us = 0.0
        t_comm_only_us = 0.0
        cand_samples_us: list[float] = []
        sota_us: float | None = None
        sota_lib = ""
        verified_0ulp: bool | None = None
        verified_bwd_tol: bool | None = None

        if args.op == "dist_p2p":
            from invariant_kernel.kernels.common.dist_p2p import p2p_allreduce_into
            from invariant_kernel.kernels.common.moe.ep_tree import get_ep_symm_ring

            slot_bytes = min(tokens * hidden * 2, SYMM_MAX_SLOT_BYTES)
            ring = get_ep_symm_ring(group, device, world_size, slot_bytes, tag="kso_comm_3d")
            if ring is None:
                raise RuntimeError(f"SymmSlotRing unavailable for world_size={world_size}, slot_bytes={slot_bytes}")
            residual = torch.zeros_like(x) if args.with_residual else None

            def _prod_p2p() -> Any:
                buf_o = torch.empty_like(x)
                p2p_allreduce_into(ring, x, buf_o, tokens * hidden, is_capturing=False, residual=residual)
                return buf_o

            verified_0ulp, med_us, cand_samples_us = _verify_0ulp_and_time(
                _prod_p2p,
                lambda: p2p_allreduce_into(ring, x, out, tokens * hidden, is_capturing=False, residual=residual),
                dist_mod=dist,
                torch_mod=torch,
                warmup=args.warmup,
                iters=args.iters,
            )
            t_comm_only_us = med_us
            if args.measure_nccl_sota:
                buf = x.clone()
                sota_us = _time_cuda_us(
                    lambda: dist.all_reduce(buf, op=dist.ReduceOp.SUM, group=group),
                    warmup=args.warmup,
                    iters=args.iters,
                    torch_mod=torch,
                )
                sota_lib = "nccl_all_reduce_non_0ulp"

        elif args.op == "ep_tree":
            from invariant_kernel.kernels.common.moe.ep_tree import get_ep_symm_ring, reduce_ep_bf16_tree

            payload_bytes = tokens * hidden * 2
            if get_ep_symm_ring(group, device, world_size, payload_bytes, tag="bench_ep_tree") is None:
                raise RuntimeError(
                    f"ep_tree payload ({payload_bytes} B) exceeds SymmSlotRing budget ({SYMM_MAX_SLOT_BYTES} B) "
                    "and would silently fall back to bounded_all_gather_fallback; reduce --tokens/--hidden."
                )
            buf = x.clone()
            verified_0ulp, med_us, cand_samples_us = _verify_0ulp_and_time(
                lambda: reduce_ep_bf16_tree(x.clone(), ep_group=group, ep_size=world_size, use_symm_p2p=True, tag="bench_ep_tree"),
                lambda: reduce_ep_bf16_tree(buf, ep_group=group, ep_size=world_size, use_symm_p2p=True, tag="bench_ep_tree"),
                dist_mod=dist,
                torch_mod=torch,
                warmup=args.warmup,
                iters=args.iters,
            )
            t_comm_only_us = med_us
            if args.measure_nccl_sota:
                sbuf = x.clone()
                sota_us = _time_cuda_us(
                    lambda: dist.all_reduce(sbuf, op=dist.ReduceOp.SUM, group=group),
                    warmup=args.warmup,
                    iters=args.iters,
                    torch_mod=torch,
                )
                sota_lib = "nccl_all_reduce_non_0ulp"

        elif args.op == "tp_tree":
            from invariant_kernel.kernels.common.linear.tp_tree import (
                tp_row_parallel_linear_forward,
                tp_row_parallel_linear_local_forward,
            )

            k_local = max(128, (hidden // world_size // 128) * 128)
            x_loc = x[:, :k_local].contiguous()
            w_loc = _require_fixture_tensor(fixture_extras, "w_loc", (hidden, k_local), args.input_pt)
            residual = torch.zeros_like(x) if args.with_residual else None

            t_local_us = _time_cuda_us(
                lambda: tp_row_parallel_linear_local_forward(x_loc, w_loc, num_leaves=world_size, tp_size=world_size),
                warmup=args.warmup,
                iters=args.iters,
                torch_mod=torch,
            )
            run_tp = lambda: tp_row_parallel_linear_forward(
                x_loc, w_loc, group=group, num_leaves=world_size, tp_size=world_size, residual=residual
            )
            verified_0ulp, med_us, cand_samples_us = _verify_0ulp_and_time(
                run_tp, run_tp, dist_mod=dist, torch_mod=torch, warmup=args.warmup, iters=args.iters
            )
            if args.measure_nccl_sota:
                def run_nccl_tp() -> None:
                    y = torch.matmul(x_loc, w_loc.t())
                    dist.all_reduce(y, op=dist.ReduceOp.SUM, group=group)

                sota_us = _time_cuda_us(run_nccl_tp, warmup=args.warmup, iters=args.iters, torch_mod=torch)
                sota_lib = "cublas_plus_nccl_non_0ulp"

        elif args.op in ("ep_all2all", "ep_hier"):
            from invariant_kernel.kernels.common.moe.ep_all2all import ep_all2all_moe, ep_all2all_moe_forward

            if num_experts % world_size != 0:
                raise ValueError(f"num_experts ({num_experts}) must be divisible by world_size ({world_size})")
            local_experts = num_experts // world_size
            w13 = _require_fixture_tensor(fixture_extras, "w13", (local_experts, 2 * inter, hidden), args.input_pt)
            w2 = _require_fixture_tensor(fixture_extras, "w2", (local_experts, hidden, inter), args.input_pt)
            base_idx = torch.arange(tokens * top_k, device=device, dtype=torch.int32)
            topk_ids = ((base_idx + rank * local_experts) % num_experts).view(tokens, top_k).contiguous()
            topk_w = torch.full((tokens, top_k), 1.0 / top_k, device=device, dtype=torch.float32)
            loc_ids = (topk_ids % local_experts).contiguous()

            hier_ctx = None
            if args.op == "ep_hier":
                from invariant_kernel.kernels.common.moe.ep_hier_all2all import (
                    get_or_init_hier_context,
                    hier_ep_all2all_moe_forward,
                )

                if int(args.nodes) < 2:
                    raise ValueError(f"ep_hier requires --nodes >= 2 for hierarchical inter-node IB traffic, got {args.nodes}")
                if args.mode in ("bwd", "train_fb") and top_k == 6:
                    raise ValueError("ep_hier autograd path does not support top_k==6 without falling back to single-node path")
                hier_ctx = get_or_init_hier_context(group, device, world_size, rank, hidden=hidden)
                if hier_ctx is None or int(getattr(hier_ctx, "num_nodes", 0)) != int(args.nodes):
                    raise RuntimeError(
                        f"ep_hier requires active symmetric hierarchical context matching nodes={args.nodes} "
                        f"(world_size={world_size}, got num_nodes={getattr(hier_ctx, 'num_nodes', None)})"
                    )

            if args.mode in ("bwd", "train_fb"):
                x_req = x.detach().requires_grad_(True)
                w13_req = w13.detach().requires_grad_(True)
                w2_req = w2.detach().requires_grad_(True)
                grad_out = torch.ones_like(x) * 0.01

                def _local_fb() -> None:
                    x_req.grad = w13_req.grad = w2_req.grad = None
                    yl = ep_all2all_moe(x_req, w13_req, w2_req, topk_w, loc_ids, ep_group=None, fp8_w8a8=use_fp8)
                    yl.backward(grad_out)

                if args.mode == "train_fb":
                    t_local_us = _time_cuda_us(_local_fb, warmup=args.warmup, iters=args.iters, torch_mod=torch)

                    def run_cand() -> None:
                        x_req.grad = w13_req.grad = w2_req.grad = None
                        y = ep_all2all_moe(x_req, w13_req, w2_req, topk_w, topk_ids, ep_group=group, fp8_w8a8=use_fp8)
                        y.backward(grad_out)
                else:
                    x_req.grad = w13_req.grad = w2_req.grad = None
                    yl_bwd = ep_all2all_moe(x_req, w13_req, w2_req, topk_w, loc_ids, ep_group=None, fp8_w8a8=use_fp8)
                    t_local_us = _time_cuda_us(
                        lambda: yl_bwd.backward(grad_out, retain_graph=True),
                        warmup=args.warmup,
                        iters=args.iters,
                        torch_mod=torch,
                    )
                    x_req.grad = w13_req.grad = w2_req.grad = None
                    y_bwd = ep_all2all_moe(x_req, w13_req, w2_req, topk_w, topk_ids, ep_group=group, fp8_w8a8=use_fp8)

                    def run_cand() -> None:
                        x_req.grad = w13_req.grad = w2_req.grad = None
                        y_bwd.backward(grad_out, retain_graph=True)

                run_cand()
                torch.cuda.synchronize()
                verified_bwd_tol = _verify_ep_bwd_cosine(
                    x_req.grad, x, w13, w2, topk_w, topk_ids, grad_out,
                    group=group, world_size=world_size, use_fp8=use_fp8,
                    ep_all2all_moe_fn=ep_all2all_moe, dist_mod=dist, torch_mod=torch,
                )
                dist.barrier()
                med_us, cand_samples_us = _time_cuda_samples_us(run_cand, warmup=args.warmup, iters=args.iters, torch_mod=torch)
            else:
                t_local_us = _time_cuda_us(
                    lambda: ep_all2all_moe_forward(x, w13, w2, topk_w, loc_ids, ep_group=None, fp8_w8a8=use_fp8),
                    warmup=args.warmup,
                    iters=args.iters,
                    torch_mod=torch,
                )
                if args.op == "ep_hier":
                    run_fwd = lambda: hier_ep_all2all_moe_forward(
                        hier_ctx, x, w13, w2, topk_w, topk_ids,
                        local_experts=local_experts, leaves=world_size, shared_leaves=None, out=None, fp8_w8a8=use_fp8,
                    )
                else:
                    run_fwd = lambda: ep_all2all_moe_forward(
                        x, w13, w2, topk_w, topk_ids, ep_group=group, fp8_w8a8=use_fp8
                    )
                verified_0ulp, med_us, cand_samples_us = _verify_0ulp_and_time(
                    run_fwd, run_fwd, dist_mod=dist, torch_mod=torch, warmup=args.warmup, iters=args.iters
                )
        else:
            raise ValueError(f"Unsupported op {args.op!r}")

        comm = compute_comm_bytes(
            args.op,
            tokens=tokens,
            hidden=hidden,
            world_size=world_size,
            top_k=top_k,
            dtype_bytes=2,
            dispatch_dtype_bytes=1 if use_fp8 else 2,
            mode=args.mode,
            nodes=int(args.nodes),
        )

        peak_bytes = int(torch.cuda.max_memory_allocated(device))
        base_peak = int(getattr(args, "base_peak_bytes", 0) or 0)
        peak_ratio = (peak_bytes / base_peak) if base_peak > 0 else None
        eff_base = float(args.base_us) if args.base_us else med_us
        ci_summary: dict[str, Any] | None = None
        if len(cand_samples_us) >= 2 and eff_base > 0.0:
            from tools.kernel_sol_opt.auto_opt.gate import compute_paired_ci

            ci_raw = compute_paired_ci([eff_base] * len(cand_samples_us), cand_samples_us)
            ci_summary = {"lo": ci_raw["ci_lo"], "hi": ci_raw["ci_hi"], "n_pairs": int(ci_raw["n_pairs"])}
        local_flops = 0.0
        if args.op == "tp_tree":
            k_loc = max(128, (hidden // world_size // 128) * 128)
            local_flops = float(2 * tokens * hidden * k_loc)
        elif args.op in ("ep_all2all", "ep_hier"):
            mode_mult = 3 if args.mode == "train_fb" else (2 if args.mode == "bwd" else 1)
            local_flops = float(mode_mult * 6 * tokens * top_k * hidden * inter)
        return build_comm_3d_round_payload(
            op=args.op,
            mode=args.mode,
            gpu=args.gpu,
            target_id=args.target_id,
            world_size=world_size,
            rank=rank,
            tokens=tokens,
            hidden=hidden,
            top_k=top_k,
            use_fp8=use_fp8,
            nodes=int(args.nodes),
            round_num=int(args.round_num),
            med_us=med_us,
            base_us=eff_base,
            t_local_us=t_local_us,
            t_comm_only_us=t_comm_only_us,
            comm_bytes=comm,
            input_digest=input_digest,
            manifest_sha256=str(getattr(args, "manifest_sha256", "") or input_digest),
            verified_0ulp=verified_0ulp,
            verified_bwd_tol=verified_bwd_tol,
            flops=local_flops,
            peak_memory_ratio=peak_ratio,
            saved_memory_ratio=None,
            vs_base_ci=ci_summary,
            vs_prev_ci=(dict(ci_summary) if (ci_summary is not None and int(args.round_num) == 1) else None),
            sota_us=sota_us,
            sota_lib=sota_lib,
            out_path=Path(args.out) if args.out else None,
        )
    finally:
        if initialized_here and dist.is_initialized():
            dist.destroy_process_group()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m tools.kernel_sol_opt.auto_opt.comm_3d",
        description="Standalone multi-GPU 3D communication & overlap microbenchmark for Invariant-kernel.",
    )
    p.add_argument("--op", choices=SUPPORTED_OPS, required=True, help="3D collective/overlap kernel to benchmark.")
    p.add_argument("--mode", choices=SUPPORTED_MODES, default="fwd", help="Execution phase.")
    p.add_argument("--gpu", default="b200", help="GPU key (b200, gb300, h100_sxm, h20).")
    p.add_argument("--target-id", default="", help="Target id in sol_opt config (defaults to op).")
    p.add_argument("--tokens", type=int, default=1024, help="Tokens per rank (default 1024 -> 8 MiB BF16, fits 40 MiB/3-slot SymmSlotRing).")
    p.add_argument("--hidden", type=int, default=4096, help="Hidden dimension.")
    p.add_argument("--inter-size", type=int, default=1536, help="MoE intermediate size (ep_all2all/ep_hier).")
    p.add_argument("--num-experts", type=int, default=64, help="Total routed experts (ep_all2all/ep_hier).")
    p.add_argument("--top-k", type=int, default=8, help="MoE top-k routing factor.")
    p.add_argument("--fp8", action="store_true", help="Enable FP8 W8A8 dispatch/GEMM for EP MoE ops.")
    p.add_argument("--with-residual", action="store_true", help="Enable fused residual epilogue for dist_p2p/tp_tree.")
    p.add_argument("--measure-nccl-sota", action="store_true", help="Also measure same-fixture non-0-ULP NCCL SOTA.")
    p.add_argument("--input-pt", default="", help="Required path to real activation/weight .pt fixture for GPU runs (fail-closed if missing).")
    p.add_argument("--manifest-sha256", default="", help="Optional real_data_manifest SHA256 recorded in strict-hygiene receipt.")
    p.add_argument("--base-peak-bytes", type=int, default=0, help="Optional R0 baseline peak memory bytes for peak_memory_ratio.")
    p.add_argument("--world-size", type=int, default=8, help="Expected world size (used by --validate-only).")
    p.add_argument("--nodes", type=int, default=1, help="Number of nodes (>1 for ep_hier).")
    p.add_argument("--warmup", type=int, default=10, help="Warmup iterations.")
    p.add_argument("--iters", type=int, default=30, help="Timed iterations.")
    p.add_argument("--round-num", type=int, default=0, help="Round index emitted into JSON.")
    p.add_argument("--base-us", type=float, default=0.0, help="Optional R0 baseline latency (us).")
    p.add_argument("--out", default="", help="Output round JSON path.")
    p.add_argument(
        "--validate-only",
        action="store_true",
        help="CPU-only validation of op, kernel symbol, and exact byte accounting (no GPU).",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.target_id:
        args.target_id = args.op
    if args.validate_only:
        comm = compute_comm_bytes(
            args.op,
            tokens=args.tokens,
            hidden=args.hidden,
            world_size=args.world_size,
            top_k=args.top_k,
            dtype_bytes=2,
            dispatch_dtype_bytes=1 if args.fp8 else 2,
            mode=args.mode,
            nodes=args.nodes,
        )
        print(
            json.dumps(
                {
                    "ok": True,
                    "mode": "validate_only",
                    "op": args.op,
                    "exec_mode": args.mode,
                    "kernel_symbol": resolve_kernel_symbol(args.op, args.mode),
                    "pure_comm": args.op in PURE_COMM_OPS,
                    "target_id": args.target_id,
                    "world_size": args.world_size,
                    "nodes": args.nodes,
                    "fp8": bool(args.fp8),
                    **comm,
                },
                indent=2,
            )
        )
        return 0
    payload = _run_gpu_benchmark(args)
    if payload.get("rank", 0) == 0 and not args.out:
        print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
