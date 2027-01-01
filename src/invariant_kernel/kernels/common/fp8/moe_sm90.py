# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Hopper SM90 FP8 W8A8 (FP32 block-scale) MoE prep, activation-quant, and grouped core.

Lazily resolved via ``ArchDispatcher.from_convention`` from :mod:`.moe` so Blackwell
paths never import SM90 FP8 code and SM90 never imports Blackwell-only modules.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ..arch import sm_count as _arch_sm_count
from ..triton_ptx_math import (
    tl_ex2_noftz,
    tl_mul_rn,
    tl_rcp_approx,
    tl_tanh_approx,
)

FP8_BLOCK_SIZE: int = 128
FP8_MAX: float = 448.0
_SCALE_FLOOR: float = 1e-4


@triton.jit
def _sm90_fp8_moe_gather_prequant_row_kernel(
    x_q_i32_ptr,
    x_s_ptr,
    inv_ptr,
    a1_q_i32_ptr,
    a1_s_ptr,
    num_route_slots,
    H4,
    K_BLOCKS,
    stride_xqm,
    stride_xsm,
    stride_xsk,
    stride_a1m,
    stride_sm,
    stride_sk,
    K_TOP: tl.constexpr,
    BLOCK_H4: tl.constexpr,
    KB_POW2: tl.constexpr,
):
    """Gather one full pre-quantized FP8 token row (as packed int32) + FP32 scales into aligned ``a1``."""
    slot = tl.program_id(0).to(tl.int64)
    if slot >= num_route_slots:
        return
    dst = tl.load(inv_ptr + slot).to(tl.int64)
    if dst < 0:
        return
    tok = slot // K_TOP
    x_row = x_q_i32_ptr + tok * stride_xqm
    a_row = a1_q_i32_ptr + dst * stride_a1m
    for k0 in range(0, H4, BLOCK_H4):
        offs = k0 + tl.arange(0, BLOCK_H4).to(tl.int64)
        mask = offs < H4
        vals = tl.load(x_row + offs, mask=mask, other=0)
        tl.store(a_row + offs, vals, mask=mask)
    kb_offs = tl.arange(0, KB_POW2).to(tl.int64)
    kb_mask = kb_offs < K_BLOCKS
    sc = tl.load(x_s_ptr + tok * stride_xsm + kb_offs * stride_xsk, mask=kb_mask, other=1.0)
    tl.store(a1_s_ptr + dst * stride_sm + kb_offs * stride_sk, sc, mask=kb_mask)


@triton.jit
def _sm90_fp8_moe_build_layout_and_zero_pad_kernel(
    meta_ptr,
    cu_ptr,
    m_indices_ptr,
    row_kind_ptr,
    a1_q_i32_ptr,
    a1_s_ptr,
    H4,
    K_BLOCKS,
    stride_a1m,
    stride_sm,
    stride_sk,
    NUM_EXPERTS: tl.constexpr,
    ALIGN: tl.constexpr,
    HAS_CU: tl.constexpr,
    BLOCK_H4: tl.constexpr,
    KB_POW2: tl.constexpr,
):
    """Fill ``m_indices`` + ``row_kind`` and zero only the small aligned tail rows of ``a1``."""
    e = tl.program_id(0).to(tl.int64)
    e64 = NUM_EXPERTS + tl.zeros((), dtype=tl.int64)
    p_start = tl.load(meta_ptr + e).to(tl.int64)
    p_end = tl.load(meta_ptr + e64 + e).to(tl.int64)
    c_start = tl.load(cu_ptr + e).to(tl.int64) if HAS_CU else tl.zeros((), dtype=tl.int64)
    count = p_end - p_start
    padded = ((count + ALIGN - 1) // ALIGN) * ALIGN
    offs = tl.arange(0, ALIGN).to(tl.int64)
    e_i32 = e.to(tl.int32)
    for base in range(0, padded, ALIGN):
        rel = base + offs
        pos = p_start + rel
        tl.store(m_indices_ptr + pos, e_i32)
        rk = tl.where(rel < count, (c_start + rel).to(tl.int32), -1)
        tl.store(row_kind_ptr + pos, rk)

    kb_offs = tl.arange(0, KB_POW2).to(tl.int64)
    kb_mask = kb_offs < K_BLOCKS
    zeros_q = tl.zeros((BLOCK_H4,), dtype=tl.int32)
    ones_s = tl.full((KB_POW2,), 1.0, dtype=tl.float32)
    for row in range(p_end, p_start + padded):
        a_row = a1_q_i32_ptr + row * stride_a1m
        for k0 in range(0, H4, BLOCK_H4):
            h_offs = k0 + tl.arange(0, BLOCK_H4).to(tl.int64)
            tl.store(a_row + h_offs, zeros_q, mask=h_offs < H4)
        tl.store(a1_s_ptr + row * stride_sm + kb_offs * stride_sk, ones_s, mask=kb_mask)


@triton.jit
def _sm90_fp8_moe_swiglu_quant_flat_kernel(
    gate_up_ptr,
    row_kind_ptr,
    a2_q_ptr,
    a2_s_ptr,
    fc1_compact_ptr,
    M_PADDED,
    I_DIM,
    stride_gum,
    stride_a2m,
    stride_sm,
    stride_sk,
    stride_fc1m,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    CAPTURE_FC1: tl.constexpr,
    FP8_MAX_VAL: tl.constexpr,
    SCALE_FLOOR_VAL: tl.constexpr,
    ACT_ID: tl.constexpr = 0,
    GATE_SOFTCAP: tl.constexpr = 0.0,
    UP_SOFTCAP: tl.constexpr = 0.0,
    SWIGLU_LIMIT: tl.constexpr = 0.0,
):
    """Massively parallel coalesced SwiGLU / clamped-SwiGLU / SiTU + 1x128 FP32-scale FP8 quant."""
    pid_m = tl.program_id(0).to(tl.int64)
    kb = tl.program_id(1).to(tl.int64)
    row_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    in_bounds = row_offs < M_PADDED
    rk = tl.load(row_kind_ptr + row_offs, mask=in_bounds, other=-2)
    if tl.max(rk, axis=0) == -2:
        return

    offs_k = kb * BLOCK_K + tl.arange(0, BLOCK_K).to(tl.int64)
    k_mask = offs_k < I_DIM
    i64 = I_DIM + tl.zeros((), dtype=tl.int64)

    is_valid = in_bounds & (rk >= 0)
    is_active = in_bounds & (rk >= -1)
    safe_row = tl.where(is_valid, row_offs, 0)
    gu_ptrs = gate_up_ptr + safe_row[:, None] * stride_gum + offs_k[None, :]
    load_mask = is_valid[:, None] & k_mask[None, :]
    g_bf16 = tl.load(gu_ptrs, mask=load_mask, other=0.0)
    u_bf16 = tl.load(gu_ptrs + i64, mask=load_mask, other=0.0)

    if CAPTURE_FC1:
        c_row = tl.where(is_valid, rk.to(tl.int64), 0)
        fc1_ptrs = fc1_compact_ptr + c_row[:, None] * stride_fc1m + offs_k[None, :]
        tl.store(fc1_ptrs, g_bf16, mask=load_mask)
        tl.store(fc1_ptrs + i64, u_bf16, mask=load_mask)

    g = g_bf16.to(tl.float32)
    u = u_bf16.to(tl.float32)
    if ACT_ID == 2:
        sig = tl_rcp_approx(1.0 + tl_ex2_noftz(tl_mul_rn(g, -1.4426950408889634)))
        if GATE_SOFTCAP > 0.0:
            g_cap = tl_mul_rn(GATE_SOFTCAP, tl_tanh_approx(tl.div_rn(g, GATE_SOFTCAP)))
        else:
            g_cap = g
        if UP_SOFTCAP > 0.0:
            u_cap = tl_mul_rn(UP_SOFTCAP, tl_tanh_approx(tl.div_rn(u, UP_SOFTCAP)))
        else:
            u_cap = u
        y_bf16 = tl_mul_rn(tl_mul_rn(g_cap, sig), u_cap).to(tl.bfloat16)
    elif SWIGLU_LIMIT > 0.0:
        g_c = tl.minimum(g, SWIGLU_LIMIT)
        u_c = tl.maximum(tl.minimum(u, SWIGLU_LIMIT), -SWIGLU_LIMIT)
        sig = tl_rcp_approx(1.0 + tl_ex2_noftz(tl_mul_rn(g_c, -1.4426950408889634)))
        silu_bf16 = tl_mul_rn(g_c, sig).to(tl.bfloat16)
        y_bf16 = tl_mul_rn(silu_bf16.to(tl.float32), u_c).to(tl.bfloat16)
    else:
        sig = 1.0 / (1.0 + tl.exp(-g))
        silu_bf16 = (g * sig).to(tl.bfloat16)
        y_bf16 = (silu_bf16.to(tl.float32) * u).to(tl.bfloat16)
    y = y_bf16.to(tl.float32)
    amax = tl.max(tl.abs(y), axis=1)
    # Match fp8/quant.py IEEE RN scaling (mul.rn.f32 + rcp.rn.f32) for bit-exact SM90 FP32 scales.
    clamped_amax = tl.maximum(amax, SCALE_FLOOR_VAL)
    inv_fp8_max = tl.full(clamped_amax.shape, 1.0 / FP8_MAX_VAL, dtype=tl.float32)
    scale_raw = tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;",
        "=f,f,f",
        args=[clamped_amax, inv_fp8_max],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    scale = tl.where(is_valid, scale_raw, 1.0)
    inv_scale = tl.inline_asm_elementwise(
        "rcp.rn.f32 $0, $1;",
        "=f,f",
        args=[scale],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    inv_scale_2d = tl.broadcast_to(inv_scale[:, None], y.shape)
    scaled_y = tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;",
        "=f,f,f",
        args=[y, inv_scale_2d],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    q = tl.where(
        is_valid[:, None],
        tl.clamp(scaled_y, -FP8_MAX_VAL, FP8_MAX_VAL),
        0.0,
    ).to(a2_q_ptr.dtype.element_ty)

    store_mask = is_active[:, None] & k_mask[None, :]
    tl.store(a2_q_ptr + row_offs[:, None] * stride_a2m + offs_k[None, :], q, mask=store_mask)
    tl.store(a2_s_ptr + row_offs * stride_sm + kb * stride_sk, scale, mask=is_active)


def sm90_fp8_moe_build_layout_and_zero_pad(
    meta: torch.Tensor,
    cu: torch.Tensor | None,
    a1_fp8: torch.Tensor,
    a1_scale: torch.Tensor,
    m_padded: int,
    num_local_experts: int,
    align: int,
    hidden_dim: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build ``(m_indices, row_kind)`` and zero only expert padding tails in ``a1``."""
    m_indices = torch.full((m_padded,), -1, dtype=torch.int32, device=device)
    row_kind = torch.full((m_padded,), -2, dtype=torch.int32, device=device)
    k_blocks = hidden_dim // FP8_BLOCK_SIZE
    kb_pow2 = max(16, triton.next_power_of_2(k_blocks))
    has_cu = cu is not None
    a1_i32 = a1_fp8.view(torch.int32)
    h4 = hidden_dim // 4
    block_h4 = min(1024, max(256, triton.next_power_of_2(h4)))
    with torch.cuda.device(device):
        _sm90_fp8_moe_build_layout_and_zero_pad_kernel[(num_local_experts,)](
            meta,
            cu if has_cu else meta,
            m_indices,
            row_kind,
            a1_i32,
            a1_scale,
            h4,
            k_blocks,
            a1_i32.stride(0),
            a1_scale.stride(0),
            a1_scale.stride(1),
            NUM_EXPERTS=num_local_experts,
            ALIGN=align,
            HAS_CU=has_cu,
            BLOCK_H4=block_h4,
            KB_POW2=kb_pow2,
            num_warps=4,
        )
    return m_indices, row_kind


def sm90_fp8_moe_launch_gather_a1(
    hidden: torch.Tensor,
    inv_flat: torch.Tensor,
    a1_fp8: torch.Tensor,
    a1_scale: torch.Tensor,
    *,
    num_route_slots: int,
    hidden_dim: int,
    top_k: int,
    prequant_x: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> None:
    if prequant_x is None:
        from .quant import fp8_quantize_act_1x128

        xq, xs = fp8_quantize_act_1x128(hidden, use_ue8m0=False, pack_ue8m0=False)
    else:
        xq, xs = prequant_x
    xq_i32 = (xq if xq.is_contiguous() else xq.contiguous()).view(torch.int32)
    a1_i32 = a1_fp8.view(torch.int32)
    h4 = hidden_dim // 4
    block_h4 = min(1024, max(256, triton.next_power_of_2(h4)))
    k_blocks = hidden_dim // FP8_BLOCK_SIZE
    kb_pow2 = max(16, triton.next_power_of_2(k_blocks))
    with torch.cuda.device(a1_fp8.device):
        _sm90_fp8_moe_gather_prequant_row_kernel[(num_route_slots,)](
            xq_i32,
            xs,
            inv_flat,
            a1_i32,
            a1_scale,
            num_route_slots,
            h4,
            k_blocks,
            xq_i32.stride(0),
            xs.stride(0),
            xs.stride(1),
            a1_i32.stride(0),
            a1_scale.stride(0),
            a1_scale.stride(1),
            K_TOP=top_k,
            BLOCK_H4=block_h4,
            KB_POW2=kb_pow2,
            num_warps=4,
        )


def sm90_fp8_moe_launch_swiglu_quant(
    gate_up: torch.Tensor,
    row_kind: torch.Tensor,
    a2_fp8: torch.Tensor,
    a2_scale: torch.Tensor,
    fc1_compact: torch.Tensor | None,
    *,
    m_padded: int,
    intermediate: int,
    act_id: int = 0,
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    swiglu_limit: float = 0.0,
) -> None:
    k_blocks = intermediate // FP8_BLOCK_SIZE
    capture = fc1_compact is not None
    dummy_fc1 = fc1_compact if capture else gate_up
    block_m = 8
    with torch.cuda.device(a2_fp8.device):
        _sm90_fp8_moe_swiglu_quant_flat_kernel[(triton.cdiv(m_padded, block_m), k_blocks)](
            gate_up,
            row_kind,
            a2_fp8,
            a2_scale,
            dummy_fc1,
            m_padded,
            intermediate,
            gate_up.stride(0),
            a2_fp8.stride(0),
            a2_scale.stride(0),
            a2_scale.stride(1),
            dummy_fc1.stride(0),
            BLOCK_M=block_m,
            BLOCK_K=FP8_BLOCK_SIZE,
            CAPTURE_FC1=capture,
            FP8_MAX_VAL=FP8_MAX,
            SCALE_FLOOR_VAL=_SCALE_FLOOR,
            ACT_ID=int(act_id),
            GATE_SOFTCAP=float(gate_softcap),
            UP_SOFTCAP=float(up_softcap),
            SWIGLU_LIMIT=float(swiglu_limit),
            num_warps=4,
            num_stages=2,
        )


def fp8_swiglu_moe_grouped_core(
    hidden: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    dev: torch.device,
    num_tokens: int,
    hidden_dim: int,
    num_local_experts: int,
    intermediate: int,
    top_k: int,
    expert_offset: int,
    prequant_x: tuple[torch.Tensor, torch.Tensor] | None,
    capture_state: bool,
    hidden_bf16: torch.Tensor | None,
    num_total_experts: int | None = None,
    act_id: int = 0,
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    swiglu_limit: float = 0.0,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor,
    int,
]:
    """L3 convention-routed SM90 FP8 W8A8 MoE core (FP32 block scales + DeepGEMM SM90)."""
    del num_total_experts
    from .moe import (
        _align_up,
        _fp8_moe_meta_to_cu_kernel,
        _get_deep_gemm_api,
        _triton_multi_cta_sort_meta,
    )

    two_i = 2 * intermediate
    num_route_slots = num_tokens * top_k
    a1_s_cols = hidden_dim // FP8_BLOCK_SIZE
    a2_s_cols = intermediate // FP8_BLOCK_SIZE

    if prequant_x is not None:
        xq, xs = prequant_x
        if (
            xq.shape != (num_tokens, hidden_dim)
            or xq.dtype is not torch.float8_e4m3fn
            or xs.shape != (num_tokens, a1_s_cols)
            or xs.dtype is not torch.float32
        ):
            raise ValueError(
                f"SM90 prequant_x expects ({(num_tokens, hidden_dim)} fp8, "
                f"{(num_tokens, a1_s_cols)} float32), got ({tuple(xq.shape)} {xq.dtype}, "
                f"{tuple(xs.shape)} {xs.dtype})"
            )
        prequant_pair: tuple[torch.Tensor, torch.Tensor] | None = (
            xq if xq.is_contiguous() else xq.contiguous(),
            xs,
        )
        x_in = hidden
    else:
        prequant_pair = None
        x_in = (
            hidden_bf16
            if hidden_bf16 is not None
            else (hidden if hidden.is_contiguous() else hidden.contiguous())
        )

    ids_contig = (
        topk_ids
        if (topk_ids.dtype is torch.int32 and topk_ids.is_contiguous())
        else topk_ids.to(torch.int32).contiguous()
    )
    dg_grouped_gemm, dg_get_align, _, _, _ = _get_deep_gemm_api()
    align = int(dg_get_align()) if dg_get_align is not None else FP8_BLOCK_SIZE
    max_active_experts = min(num_local_experts, num_route_slots)
    m_padded = _align_up(num_route_slots + max_active_experts * (align - 1), align)
    num_sms = _arch_sm_count(dev)

    meta, inv_flat = _triton_multi_cta_sort_meta(
        ids_contig,
        num_route_slots,
        num_local_experts,
        expert_offset=expert_offset,
        align=align,
    )
    cu: torch.Tensor | None = None
    fc1_compact: torch.Tensor | None = None
    if capture_state:
        cu = torch.empty((num_local_experts + 1,), dtype=torch.int32, device=dev)
        e_pow2 = max(2, triton.next_power_of_2(num_local_experts))
        _fp8_moe_meta_to_cu_kernel[(1,)](
            meta,
            cu,
            NUM_EXPERTS=num_local_experts,
            E_POW2=e_pow2,
            num_warps=4,
        )
        fc1_compact = torch.empty((num_route_slots, two_i), dtype=torch.bfloat16, device=dev)

    out2 = torch.empty((m_padded, hidden_dim), dtype=torch.bfloat16, device=dev)
    gate_up = (
        out2.as_strided((m_padded, two_i), (two_i, 1))
        if two_i <= hidden_dim
        else torch.empty((m_padded, two_i), dtype=torch.bfloat16, device=dev)
    )
    a1_fp8 = torch.empty((m_padded, hidden_dim), dtype=torch.float8_e4m3fn, device=dev)
    a2_fp8 = (
        a1_fp8.as_strided((m_padded, intermediate), (intermediate, 1))
        if intermediate <= hidden_dim
        else torch.empty((m_padded, intermediate), dtype=torch.float8_e4m3fn, device=dev)
    )
    a1_scale = torch.empty_strided((m_padded, a1_s_cols), (1, m_padded), dtype=torch.float32, device=dev)
    a2_scale = torch.empty_strided((m_padded, a2_s_cols), (1, m_padded), dtype=torch.float32, device=dev)

    m_indices, row_kind = sm90_fp8_moe_build_layout_and_zero_pad(
        meta, cu, a1_fp8, a1_scale, m_padded, num_local_experts, align, hidden_dim, dev
    )
    sm90_fp8_moe_launch_gather_a1(
        x_in,
        inv_flat,
        a1_fp8,
        a1_scale,
        num_route_slots=num_route_slots,
        hidden_dim=hidden_dim,
        top_k=top_k,
        prequant_x=prequant_pair,
    )

    dg_grouped_gemm(
        (a1_fp8, a1_scale),
        (w13_fp8, w13_scale),
        gate_up,
        m_indices,
        compiled_dims="nk",
        disable_ue8m0_cast=True,
    )

    sm90_fp8_moe_launch_swiglu_quant(
        gate_up,
        row_kind,
        a2_fp8,
        a2_scale,
        fc1_compact,
        m_padded=m_padded,
        intermediate=intermediate,
        act_id=act_id,
        gate_softcap=gate_softcap,
        up_softcap=up_softcap,
        swiglu_limit=swiglu_limit,
    )

    dg_grouped_gemm(
        (a2_fp8, a2_scale),
        (w2_fp8, w2_scale),
        out2,
        m_indices,
        compiled_dims="nk",
        disable_ue8m0_cast=True,
    )
    del a1_fp8, a2_fp8, a1_scale, a2_scale, m_indices, row_kind
    return out2, inv_flat, meta, cu, fc1_compact, ids_contig, num_sms


__all__ = [
    "fp8_swiglu_moe_grouped_core",
    "sm90_fp8_moe_build_layout_and_zero_pad",
    "sm90_fp8_moe_launch_gather_a1",
    "sm90_fp8_moe_launch_swiglu_quant",
]
