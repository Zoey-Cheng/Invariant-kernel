# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Hopper SM90 SwiGLU MoE backward (VJP) matching ``sm100_swiglu_moe_backward`` contracts.

Uses ``torch._grouped_mm`` (CUTLASS SM90 WGMMA grouped GEMM) with pure-Triton fused
dSwiGLU + exact ``droute`` + existing ``sm100_gather_combine``, and falls back cleanly
to per-expert ``torch.mm`` if ``torch._grouped_mm`` is unavailable for any shape.
Zero QuACK SM100 / ``tcgen05`` dependencies.
"""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl

from ..triton_ptx_math import tl_tanh_approx
from .gather_combine import _gather_combine
from .routing_sm90 import sort_routes_sm90
from .triton_sort import sm100_cast_expert_weights_bf16


@triton.jit
def _sm90_dswiglu_fused_kernel(
    fc1_ptr,
    u_ptr,
    scores_ptr,
    dfc1_ptr,
    postact_ptr,
    dscore_ptr,
    total_routes,
    I_DIM,
    stride_fc1,
    stride_u,
    stride_dfc1,
    stride_pa,
    BLOCK_I: tl.constexpr,
    NEED_POSTACT: tl.constexpr,
    NEED_DSCORE: tl.constexpr,
    IS_SITU: tl.constexpr = False,
    GATE_SOFTCAP: tl.constexpr = 0.0,
    UP_SOFTCAP: tl.constexpr = 0.0,
    SWIGLU_LIMIT: tl.constexpr = 0.0,
):
    """Fused dSwiGLU / clamped-dSwiGLU / dSiTU on non-interleaved ``fc1 = [gate, up]`` with exact ``dscore``."""
    row = tl.program_id(0).to(tl.int64)
    if row >= total_routes:
        return
    sc = tl.load(scores_ptr + row).to(tl.float32)
    i64 = I_DIM + tl.zeros((), dtype=tl.int64)
    fc1_row = fc1_ptr + row * stride_fc1
    u_row = u_ptr + row * stride_u
    dfc1_row = dfc1_ptr + row * stride_dfc1
    pa_row = postact_ptr + row * stride_pa

    dscore_vec = tl.zeros((BLOCK_I,), dtype=tl.float32)
    for start in range(0, I_DIM, BLOCK_I):
        offs = start + tl.arange(0, BLOCK_I).to(tl.int64)
        mask = offs < I_DIM
        g = tl.load(fc1_row + offs, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(fc1_row + i64 + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(u_row + offs, mask=mask, other=0.0).to(tl.float32)

        dpost = sc * u
        if IS_SITU:
            sig = 1.0 / (1.0 + tl.math.exp2(-g * 1.4426950408889634))
            if GATE_SOFTCAP > 0.0:
                tg = tl_tanh_approx(g / GATE_SOFTCAP)
                g_cap = GATE_SOFTCAP * tg
                sech2_g = 1.0 - tg * tg
            else:
                g_cap = g
                sech2_g = 1.0
            if UP_SOFTCAP > 0.0:
                tu = tl_tanh_approx(v / UP_SOFTCAP)
                v_cap = UP_SOFTCAP * tu
                sech2_v = 1.0 - tu * tu
            else:
                v_cap = v
                sech2_v = 1.0
            fg = g_cap * sig
            post = (fg * v_cap).to(tl.bfloat16)
            dfg = sech2_g * sig + fg * (1.0 - sig)
            dg = (dpost * v_cap) * dfg
            dv = (dpost * fg) * sech2_v
        elif SWIGLU_LIMIT > 0.0:
            g_c = tl.minimum(g, SWIGLU_LIMIT)
            v_c = tl.maximum(tl.minimum(v, SWIGLU_LIMIT), -SWIGLU_LIMIT)
            g_in = (g <= SWIGLU_LIMIT).to(tl.float32)
            v_in = ((v >= -SWIGLU_LIMIT) & (v <= SWIGLU_LIMIT)).to(tl.float32)
            sig = 1.0 / (1.0 + tl.math.exp2(-g_c * 1.4426950408889634))
            silu_g = g_c * sig
            post = (silu_g * v_c).to(tl.bfloat16)
            dv = dpost * silu_g * v_in
            dg = dpost * v_c * sig * (1.0 + g_c * (1.0 - sig)) * g_in
        else:
            sig = 1.0 / (1.0 + tl.math.exp2(-g * 1.4426950408889634))
            silu_g = g * sig
            post = (silu_g * v).to(tl.bfloat16)
            dv = dpost * silu_g
            dg = dpost * v * sig * (1.0 + g * (1.0 - sig))

        if NEED_DSCORE:
            dscore_vec += tl.where(mask, u * post.to(tl.float32), 0.0)
        if NEED_POSTACT:
            tl.store(pa_row + offs, (post.to(tl.float32) * sc).to(tl.bfloat16), mask=mask)

        tl.store(dfc1_row + offs, dg.to(tl.bfloat16), mask=mask)
        tl.store(dfc1_row + i64 + offs, dv.to(tl.bfloat16), mask=mask)

    if NEED_DSCORE:
        tl.store(dscore_ptr + row, tl.sum(dscore_vec, axis=0))


@triton.jit
def _sm90_gather_rows_i32_kernel(
    src_i32_ptr,
    rows_ptr,
    dst_i32_ptr,
    total_routes,
    max_src_rows,
    D2,
    stride_sm,
    stride_dm,
    BLOCK_D2: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if row >= total_routes:
        return
    src_idx = tl.load(rows_ptr + row).to(tl.int64)
    dst_row = dst_i32_ptr + row * stride_dm
    if (src_idx >= 0) & (src_idx < max_src_rows):
        src_row = src_i32_ptr + src_idx * stride_sm
        for k0 in range(0, D2, BLOCK_D2):
            offs = k0 + tl.arange(0, BLOCK_D2).to(tl.int64)
            mask = offs < D2
            val = tl.load(src_row + offs, mask=mask, other=0)
            tl.store(dst_row + offs, val, mask=mask)
    else:
        zeros = tl.zeros((BLOCK_D2,), dtype=tl.int32)
        for k0 in range(0, D2, BLOCK_D2):
            offs = k0 + tl.arange(0, BLOCK_D2).to(tl.int64)
            tl.store(dst_row + offs, zeros, mask=offs < D2)


@triton.jit
def _sm90_gather_pair_rows_i32_kernel(
    src0_i32_ptr,
    src1_i32_ptr,
    rows_ptr,
    dst0_i32_ptr,
    dst1_i32_ptr,
    total_routes,
    D2,
    stride_s0,
    stride_s1,
    stride_d0,
    stride_d1,
    BLOCK_D2: tl.constexpr,
):
    """Fused int32-packed gather for (x_sorted, dy_sorted) reading rows_ptr once."""
    row = tl.program_id(0).to(tl.int64)
    if row >= total_routes:
        return
    src_idx = tl.load(rows_ptr + row).to(tl.int64)
    d0_row = dst0_i32_ptr + row * stride_d0
    d1_row = dst1_i32_ptr + row * stride_d1
    if src_idx >= 0:
        s0_row = src0_i32_ptr + src_idx * stride_s0
        s1_row = src1_i32_ptr + src_idx * stride_s1
        for k0 in range(0, D2, BLOCK_D2):
            offs = k0 + tl.arange(0, BLOCK_D2).to(tl.int64)
            mask = offs < D2
            tl.store(d0_row + offs, tl.load(s0_row + offs, mask=mask, other=0), mask=mask)
            tl.store(d1_row + offs, tl.load(s1_row + offs, mask=mask, other=0), mask=mask)
    else:
        zeros = tl.zeros((BLOCK_D2,), dtype=tl.int32)
        for k0 in range(0, D2, BLOCK_D2):
            offs = k0 + tl.arange(0, BLOCK_D2).to(tl.int64)
            mask = offs < D2
            tl.store(d0_row + offs, zeros, mask=mask)
            tl.store(d1_row + offs, zeros, mask=mask)


@triton.jit
def _sm90_scatter_dscore_kernel(
    dscore_sorted_ptr,
    inverse_ptr,
    droute_out_ptr,
    num_slots,
    num_sorted_rows,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < num_slots
    pos = tl.load(inverse_ptr + offs, mask=mask, other=-1).to(tl.int64)
    valid = mask & (pos >= 0) & (pos < num_sorted_rows)
    safe_pos = tl.where(valid, pos, 0)
    val = tl.load(dscore_sorted_ptr + safe_pos, mask=valid, other=0.0)
    tl.store(droute_out_ptr + offs, val, mask=mask)


def _grouped_mm_2d_3d(a: torch.Tensor, b: torch.Tensor, cu: torch.Tensor) -> torch.Tensor:
    """Compute ``out[cu[e]:cu[e+1]] = a[cu[e]:cu[e+1]] @ b[e]`` using ``torch._grouped_mm``."""
    total_m = int(a.shape[0])
    n = int(b.shape[2])
    if total_m == 0:
        return torch.empty((0, n), dtype=a.dtype, device=a.device)
    if hasattr(torch, "_grouped_mm"):
        try:
            offs = cu[1:].to(torch.int32).contiguous()
            return torch._grouped_mm(a, b, offs=offs, out_dtype=a.dtype)
        except Exception:
            pass
    out = torch.empty((total_m, n), dtype=a.dtype, device=a.device)
    cu_cpu = cu.tolist()
    for e in range(len(cu_cpu) - 1):
        s, t = cu_cpu[e], cu_cpu[e + 1]
        if t > s:
            torch.mm(a[s:t], b[e], out=out[s:t])
    return out


def _grouped_mm_weight_grad(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    cu: torch.Tensor,
    num_experts: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Compute ``dw[e] = lhs[cu[e]:cu[e+1]].T @ rhs[cu[e]:cu[e+1]]`` -> ``[E, N, K]``."""
    n = int(lhs.shape[1])
    k = int(rhs.shape[1])
    total_m = int(lhs.shape[0])
    if total_m == 0:
        return torch.zeros((num_experts, n, k), dtype=out_dtype, device=lhs.device)
    if hasattr(torch, "_grouped_mm"):
        try:
            offs = cu[1:].to(torch.int32).contiguous()
            # Pass requested out_dtype directly; if _grouped_mm rejects FP32, fall through to FP32 GEMM
            # instead of silently truncating master-weight gradients through BF16.
            return torch._grouped_mm(lhs.t(), rhs, offs=offs, out_dtype=out_dtype)
        except Exception:
            pass
    out = torch.zeros((num_experts, n, k), dtype=out_dtype, device=lhs.device)
    cu_cpu = cu.tolist()
    for e in range(num_experts):
        s, t = cu_cpu[e], cu_cpu[e + 1]
        if t > s:
            if out_dtype is torch.float32:
                torch.addmm(
                    out[e],
                    lhs[s:t].t(),
                    rhs[s:t],
                    beta=0,
                    out_dtype=torch.float32,
                    out=out[e],
                )
            else:
                dw_e = torch.mm(lhs[s:t].t(), rhs[s:t])
                out[e].copy_(dw_e if dw_e.dtype == out_dtype else dw_e.to(out_dtype))
    return out


def _gather_rows(
    src: torch.Tensor, rows: torch.Tensor, total_routes: int, *, max_src_rows: int | None = None
) -> torch.Tensor:
    d = int(src.shape[1])
    dst = torch.empty((total_routes, d), dtype=src.dtype, device=src.device)
    if total_routes == 0:
        return dst
    s_i32 = (src if src.is_contiguous() else src.contiguous()).view(torch.int32)
    d_i32 = dst.view(torch.int32)
    d2 = d // 2
    block_d2 = (
        256
        if (d2 >= 256 and d2 % 256 == 0)
        else min(1024, max(128, triton.next_power_of_2(d2)))
    )
    limit = int(src.shape[0]) if max_src_rows is None else int(max_src_rows)
    with torch.cuda.device(src.device):
        _sm90_gather_rows_i32_kernel[(total_routes,)](
            s_i32,
            rows,
            d_i32,
            total_routes,
            limit,
            d2,
            s_i32.stride(0),
            d_i32.stride(0),
            BLOCK_D2=block_d2,
            num_warps=4,
        )
    return dst


def _gather_pair_rows(
    src0: torch.Tensor, src1: torch.Tensor, rows: torch.Tensor, total_routes: int
) -> tuple[torch.Tensor, torch.Tensor]:
    d = int(src0.shape[1])
    dst0 = torch.empty((total_routes, d), dtype=src0.dtype, device=src0.device)
    dst1 = torch.empty((total_routes, d), dtype=src1.dtype, device=src1.device)
    if total_routes == 0:
        return dst0, dst1
    s0 = (src0 if src0.is_contiguous() else src0.contiguous()).view(torch.int32)
    s1 = (src1 if src1.is_contiguous() else src1.contiguous()).view(torch.int32)
    d0 = dst0.view(torch.int32)
    d1 = dst1.view(torch.int32)
    d2 = d // 2
    block_d2 = min(1024, max(128, triton.next_power_of_2(d2)))
    with torch.cuda.device(src0.device):
        _sm90_gather_pair_rows_i32_kernel[(total_routes,)](
            s0,
            s1,
            rows,
            d0,
            d1,
            total_routes,
            d2,
            s0.stride(0),
            s1.stride(0),
            d0.stride(0),
            d1.stride(0),
            BLOCK_D2=block_d2,
            num_warps=4,
        )
    return dst0, dst1


@torch.no_grad()
def sm90_swiglu_moe_backward_from_state(
    state: list[Any],
    grad_output: torch.Tensor,
    needs: tuple[bool, bool, bool, bool] = (True, True, True, True),
    *,
    dw_dtype: torch.dtype = torch.bfloat16,
    droute_dtype: torch.dtype | None = None,
    release_state: bool = False,
    total_routes: int | None = None,
    act_name: str = "swiglu",
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    swiglu_limit: float = 0.0,
) -> tuple[torch.Tensor | None, ...]:
    """SM90 SwiGLU MoE backward reusing 11-element ``state`` (non-interleaved ``fc1 = [gate, up]``)."""
    hidden = state[0]
    w13 = state[1]
    w2 = state[2]
    weights = state[3]
    fc1 = state[4]
    cu = state[5]
    rows = state[6]
    inverse = state[8]
    sorted_scores = state[9]

    target_droute = weights.dtype if droute_dtype is None else droute_dtype
    if not any(needs):
        if release_state and isinstance(state, list):
            for idx in range(len(state)):
                state[idx] = None
        return (None, None, None, None)

    tokens = int(hidden.shape[0])
    hidden_shape = hidden.shape
    weights_shape = weights.shape
    dev = hidden.device
    num_experts = int(w13.shape[0])
    inter_dim = int(w13.shape[1]) // 2
    hidden_dim = int(w13.shape[2])
    top_k = int(weights.shape[1])

    if tokens == 0:
        if release_state and isinstance(state, list):
            for idx in range(len(state)):
                state[idx] = None
        return (
            torch.zeros_like(hidden) if needs[0] else None,
            torch.zeros(w13.shape, dtype=dw_dtype, device=dev) if needs[1] else None,
            torch.zeros(w2.shape, dtype=dw_dtype, device=dev) if needs[2] else None,
            torch.zeros(weights_shape, dtype=target_droute, device=dev) if needs[3] else None,
        )

    x_2d = (
        hidden
        if (
            hidden.ndim == 2
            and hidden.dtype is torch.bfloat16
            and hidden.is_contiguous()
        )
        else hidden.reshape(tokens, hidden_dim).to(torch.bfloat16).contiguous()
    )
    dy_2d = (
        grad_output
        if (
            grad_output.ndim == 2
            and grad_output.dtype is torch.bfloat16
            and grad_output.is_contiguous()
        )
        else grad_output.reshape(tokens, hidden_dim).to(torch.bfloat16).contiguous()
    )
    w13_b, w2_b = sm100_cast_expert_weights_bf16(w13, w2)
    total_routes = int(cu[-1].item()) if total_routes is None else int(total_routes)

    if total_routes == 0:
        if release_state and isinstance(state, list):
            for idx in range(len(state)):
                state[idx] = None
        return (
            torch.zeros(hidden_shape, dtype=hidden.dtype, device=dev) if needs[0] else None,
            torch.zeros(w13.shape, dtype=dw_dtype, device=dev) if needs[1] else None,
            torch.zeros(w2.shape, dtype=dw_dtype, device=dev) if needs[2] else None,
            torch.zeros(weights_shape, dtype=target_droute, device=dev) if needs[3] else None,
        )

    rows_valid = rows[:total_routes]
    scores_valid = sorted_scores[:total_routes].float().contiguous()

    need_x_sorted = fc1 is None or needs[1]
    if need_x_sorted:
        x_sorted, dy_sorted = _gather_pair_rows(x_2d, dy_2d, rows_valid, total_routes)
    else:
        x_sorted = None
        dy_sorted = _gather_rows(dy_2d, rows_valid, total_routes)

    if fc1 is None:
        assert x_sorted is not None
        fc1_valid = _grouped_mm_2d_3d(x_sorted, w13_b.transpose(1, 2), cu)
    else:
        fc1_valid = fc1[:total_routes]

    u = _grouped_mm_2d_3d(dy_sorted, w2_b, cu)

    dfc1 = torch.empty((total_routes, 2 * inter_dim), dtype=torch.bfloat16, device=dev)
    postact = (
        torch.empty((total_routes, inter_dim), dtype=torch.bfloat16, device=dev)
        if needs[2]
        else dfc1
    )
    dscore_sorted = (
        torch.empty((total_routes,), dtype=torch.float32, device=dev)
        if needs[3]
        else scores_valid
    )

    block_i = (
        128
        if (inter_dim >= 128 and inter_dim % 128 == 0)
        else min(1024, max(64, triton.next_power_of_2(inter_dim)))
    )
    with torch.cuda.device(dev):
        _sm90_dswiglu_fused_kernel[(total_routes,)](
            fc1_valid,
            u,
            scores_valid,
            dfc1,
            postact,
            dscore_sorted,
            total_routes,
            inter_dim,
            fc1_valid.stride(0),
            u.stride(0),
            dfc1.stride(0),
            postact.stride(0),
            BLOCK_I=block_i,
            NEED_POSTACT=needs[2],
            NEED_DSCORE=needs[3],
            IS_SITU=(act_name == "situ"),
            GATE_SOFTCAP=float(gate_softcap),
            UP_SOFTCAP=float(up_softcap),
            SWIGLU_LIMIT=float(swiglu_limit),
            num_warps=4,
        )
    del fc1_valid, u

    grad_x = grad_w13 = grad_w2 = grad_r = None
    if needs[3]:
        num_slots = tokens * top_k
        grad_r_flat = torch.empty((num_slots,), dtype=target_droute, device=dev)
        with torch.cuda.device(dev):
            _sm90_scatter_dscore_kernel[(triton.cdiv(num_slots, 256),)](
                dscore_sorted,
                inverse.view(-1),
                grad_r_flat,
                num_slots,
                total_routes,
                BLOCK=256,
                num_warps=4,
            )
        grad_r = grad_r_flat.view(weights_shape)

    if needs[2]:
        grad_w2 = _grouped_mm_weight_grad(dy_sorted, postact, cu, num_experts, dw_dtype)
        del postact
    del dy_sorted

    if needs[0]:
        sorted_dx = _grouped_mm_2d_3d(dfc1, w13_b, cu)
        if top_k == 1 and (hidden_dim % 2) == 0:
            combined_dx = _gather_rows(
                sorted_dx, inverse.view(-1), tokens, max_src_rows=total_routes
            )
        else:
            combined_dx = torch.empty((tokens, hidden_dim), dtype=sorted_dx.dtype, device=dev)
            block_h = min(1024, max(64, triton.next_power_of_2(hidden_dim)))
            with torch.cuda.device(dev):
                _gather_combine[(tokens, triton.cdiv(hidden_dim, block_h))](
                    sorted_dx,
                    inverse.view(-1),
                    combined_dx,
                    H=hidden_dim,
                    K=top_k,
                    BLOCK_H=block_h,
                    num_sorted_rows=total_routes,
                    num_warps=4,
                )
        grad_x = combined_dx.view(hidden_shape)
        if grad_x.dtype != hidden.dtype:
            grad_x = grad_x.to(hidden.dtype)
        del sorted_dx

    if needs[1]:
        assert x_sorted is not None
        grad_w13 = _grouped_mm_weight_grad(dfc1, x_sorted, cu, num_experts, dw_dtype)

    if release_state and isinstance(state, list):
        for idx in range(len(state)):
            state[idx] = None

    return grad_x, grad_w13, grad_w2, grad_r


@torch.no_grad()
def sm90_swiglu_moe_backward(
    hidden: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    weights: torch.Tensor,
    grad_output: torch.Tensor,
    ids: torch.Tensor,
    needs: tuple[bool, bool, bool, bool] = (True, True, True, True),
    *,
    dw13_dtype: torch.dtype | None = None,
    dw2_dtype: torch.dtype | None = None,
    expert_offset: int = 0,
    total_routes: int | None = None,
    act_name: str = "swiglu",
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    swiglu_limit: float = 0.0,
) -> tuple[torch.Tensor | None, ...]:
    """Compute routed SwiGLU MoE gradients ``(dx, dw13, dw2, droute)`` on Hopper SM90."""
    if not any(needs):
        return (None, None, None, None)
    num_experts = int(w13.shape[0])
    cu, rows, inverse, sorted_scores = sort_routes_sm90(ids, weights, num_experts, expert_offset)
    dw_dtype = w13.dtype if dw13_dtype is None else dw13_dtype
    if dw2_dtype is not None and dw2_dtype == torch.float32:
        dw_dtype = torch.float32
    state = [
        hidden,
        w13,
        w2,
        weights,
        None,
        cu,
        rows,
        rows,
        inverse,
        sorted_scores,
        expert_offset,
    ]
    gx, gw13, gw2, gr = sm90_swiglu_moe_backward_from_state(
        state,
        grad_output,
        needs=needs,
        dw_dtype=dw_dtype,
        droute_dtype=weights.dtype,
        release_state=True,
        total_routes=total_routes,
        act_name=act_name,
        gate_softcap=gate_softcap,
        up_softcap=up_softcap,
        swiglu_limit=swiglu_limit,
    )
    target_dw13 = w13.dtype if dw13_dtype is None else dw13_dtype
    target_dw2 = w2.dtype if dw2_dtype is None else dw2_dtype
    if gw13 is not None and gw13.dtype != target_dw13:
        gw13 = gw13.to(target_dw13)
    if gw2 is not None and gw2.dtype != target_dw2:
        gw2 = gw2.to(target_dw2)
    return gx, gw13, gw2, gr


def _resolve_sm90_bwd_activation(
    act: int | str,
    gate_softcap: float | None,
    up_softcap: float | None,
) -> tuple[str, float, float]:
    if isinstance(act, int):
        act_name = "swiglu" if act == 0 else ("situ" if act == 2 else str(act))
    else:
        act_name = str(act).strip().lower()
    if act_name not in ("swiglu", "situ"):
        raise RuntimeError(
            f"SM90 MoE backward supports swiglu/situ activations, got {act_name!r}"
        )
    return act_name, float(gate_softcap or 0.0), float(up_softcap or 0.0)


def _sm90_dispatch_swiglu_moe_backward(
    hidden: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    weights: torch.Tensor,
    grad_output: torch.Tensor,
    ids: torch.Tensor,
    needs: tuple[bool, bool, bool, bool] = (True, True, True, True),
    *,
    dw13_dtype: torch.dtype | None = None,
    dw2_dtype: torch.dtype | None = None,
    token_chunk: int | None = None,
    direct_accumulation: bool = True,
    expert_offset: int = 0,
    act: int | str = "swiglu",
    gate_softcap: float | None = None,
    up_softcap: float | None = None,
    swiglu_limit: float = 0.0,
) -> tuple[torch.Tensor | None, ...]:
    del token_chunk, direct_accumulation
    act_name, gate_cap, up_cap = _resolve_sm90_bwd_activation(act, gate_softcap, up_softcap)
    return sm90_swiglu_moe_backward(
        hidden,
        w13,
        w2,
        weights,
        grad_output,
        ids,
        needs=needs,
        dw13_dtype=dw13_dtype,
        dw2_dtype=dw2_dtype,
        expert_offset=expert_offset,
        act_name=act_name,
        gate_softcap=gate_cap,
        up_softcap=up_cap,
        swiglu_limit=float(swiglu_limit),
    )


def _sm90_dispatch_swiglu_moe_backward_from_state(
    state: list[Any],
    grad_output: torch.Tensor,
    needs: tuple[bool, bool, bool, bool] = (True, True, True, True),
    *,
    dw_dtype: torch.dtype = torch.bfloat16,
    droute_dtype: torch.dtype | None = None,
    release_state: bool = False,
    act: int | str = "swiglu",
    gate_softcap: float | None = None,
    up_softcap: float | None = None,
    swiglu_limit: float = 0.0,
) -> tuple[torch.Tensor | None, ...]:
    act_name, gate_cap, up_cap = _resolve_sm90_bwd_activation(act, gate_softcap, up_softcap)
    return sm90_swiglu_moe_backward_from_state(
        state,
        grad_output,
        needs=needs,
        dw_dtype=dw_dtype,
        droute_dtype=droute_dtype,
        release_state=release_state,
        act_name=act_name,
        gate_softcap=gate_cap,
        up_softcap=up_cap,
        swiglu_limit=float(swiglu_limit),
    )


def swiglu_moe_forward(
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    expert_offset: int = 0,
    out: torch.Tensor | None = None,
    ep_tree_leaves: int | None = None,
    shared_leaves: torch.Tensor | None = None,
    activation: int | str = 0,
    gate_softcap: float | None = None,
    up_softcap: float | None = None,
) -> torch.Tensor:
    """L3 convention-routed SM90 SwiGLU/SiTU MoE forward (pure Triton WGMMA, 0-ULP)."""
    from .sm100_swiglu import (
        _resolve_ep_tree_leaves,
        _resolve_w13_activation,
        _triton_small_m_forward,
        _validate_swiglu_moe_inputs,
    )

    act_id, gate_cap, up_cap = _resolve_w13_activation(activation, gate_softcap, up_softcap)
    geom, topk_ids = _validate_swiglu_moe_inputs(
        hidden_states, gate_up_weight, down_weight, topk_ids, topk_weights=topk_weights,
    )
    m = int(hidden_states.shape[0])
    leaves = _resolve_ep_tree_leaves(
        geom, expert_offset, ep_tree_leaves, shared_leaves, m,
        hidden_states.device, hidden_states.dtype,
    )
    if not m:
        return torch.empty_like(hidden_states) if out is None else out
    return _triton_small_m_forward(
        hidden_states, gate_up_weight, down_weight, topk_weights, topk_ids,
        geom, expert_offset=expert_offset, out=out,
        ep_tree_leaves=leaves, shared_leaves=shared_leaves,
        activation=act_id, gate_softcap=gate_cap, up_softcap=up_cap,
    )


def swiglu_moe_forward_routed(
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    expert_offset: int = 0,
    out: torch.Tensor | None = None,
    mask_invalid: bool = True,
    activation: int | str = 0,
    gate_softcap: float | None = None,
    up_softcap: float | None = None,
) -> torch.Tensor:
    """L3 convention-routed SM90 uncombined per-slot SwiGLU/SiTU MoE forward."""
    from .sm100_swiglu import (
        _mask_invalid_routed_rows_kernel,
        _resolve_w13_activation,
        _triton_small_m_routed,
        _validate_swiglu_moe_inputs,
    )

    act_id, gate_cap, up_cap = _resolve_w13_activation(activation, gate_softcap, up_softcap)
    geom, topk_ids = _validate_swiglu_moe_inputs(
        hidden_states, gate_up_weight, down_weight, topk_ids,
    )
    m = int(hidden_states.shape[0])
    if not m:
        return (
            torch.empty((0, geom.top_k, geom.hidden), dtype=hidden_states.dtype, device=hidden_states.device)
            if out is None else out
        )
    routed, _ = _triton_small_m_routed(
        hidden_states, gate_up_weight, down_weight, topk_ids,
        geom, expert_offset=expert_offset,
        activation=act_id, gate_softcap=gate_cap, up_softcap=up_cap,
    )
    if mask_invalid:
        total_slots = m * geom.top_k
        block_h = min(1024, max(16, triton.next_power_of_2(geom.hidden)))
        _mask_invalid_routed_rows_kernel[(total_slots, triton.cdiv(geom.hidden, block_h))](
            topk_ids.view(-1), routed.view(total_slots, geom.hidden),
            total_slots, geom.hidden, geom.local_experts, expert_offset, block_h, num_warps=4,
        )
    if out is not None:
        out.copy_(routed)
        return out
    return routed


def swiglu_moe_forward_with_state(
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    expert_offset: int = 0,
    ep_tree_leaves: int | None = None,
    shared_leaves: torch.Tensor | None = None,
    activation: int | str = 0,
    gate_softcap: float | None = None,
    up_softcap: float | None = None,
) -> tuple[torch.Tensor, list[Any]]:
    """L3 convention-routed SM90 SwiGLU/SiTU MoE forward saving compact backward state."""
    from .routing_sm90 import sort_routes_sm90
    from .sm100_swiglu import (
        _resolve_ep_tree_leaves,
        _resolve_w13_activation,
        _triton_small_m_forward,
        _validate_swiglu_moe_inputs,
    )

    act_id, gate_cap, up_cap = _resolve_w13_activation(activation, gate_softcap, up_softcap)
    geom, topk_ids = _validate_swiglu_moe_inputs(
        hidden_states, gate_up_weight, down_weight, topk_ids, topk_weights=topk_weights
    )
    m = int(hidden_states.shape[0])
    leaves = _resolve_ep_tree_leaves(
        geom, expert_offset, ep_tree_leaves, shared_leaves, m,
        hidden_states.device, hidden_states.dtype,
    )
    if not m:
        empty_i32 = torch.empty((0,), dtype=torch.int32, device=hidden_states.device)
        empty_cu = torch.zeros((geom.local_experts + 1,), dtype=torch.int32, device=hidden_states.device)
        empty_f32 = torch.empty((0,), dtype=torch.float32, device=hidden_states.device)
        return torch.empty_like(hidden_states), [
            hidden_states, gate_up_weight, down_weight, topk_weights, None,
            empty_cu, empty_i32, empty_i32, empty_i32, empty_f32, expert_offset,
        ]
    out = _triton_small_m_forward(
        hidden_states, gate_up_weight, down_weight, topk_weights, topk_ids,
        geom, expert_offset=expert_offset, out=None,
        ep_tree_leaves=leaves, shared_leaves=shared_leaves,
        activation=act_id, gate_softcap=gate_cap, up_softcap=up_cap,
    )
    cu, rows, inverse, sorted_scores = sort_routes_sm90(
        topk_ids, topk_weights, geom.local_experts, expert_offset
    )
    state = [
        hidden_states,
        gate_up_weight,
        down_weight,
        topk_weights,
        None,
        cu,
        rows,
        rows,
        inverse,
        sorted_scores,
        expert_offset,
    ]
    return out, state


__all__ = [
    "_grouped_mm_2d_3d",
    "_grouped_mm_weight_grad",
    "_sm90_dispatch_swiglu_moe_backward",
    "_sm90_dispatch_swiglu_moe_backward_from_state",
    "sm90_swiglu_moe_backward",
    "sm90_swiglu_moe_backward_from_state",
    "sort_routes_sm90",
    "swiglu_moe_forward",
    "swiglu_moe_forward_routed",
    "swiglu_moe_forward_with_state",
]
