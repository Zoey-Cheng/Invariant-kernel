# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Hopper SM90 0-ULP batch-invariant Gemma 4 D=512 global causal attention kernels.

All forward paths (varlen contiguous training, varlen paged prefill, and single-token
decode) execute the exact same split-``2x256`` Hopper WGMMA ``m64n64k16`` (``BLOCK_M=64``,
``Q_PER_CTA=8`` tokens x ``G=8`` heads, ``BLOCK_N=32``, ``num_warps=8``) FP32 online-softmax
DAG with zero D2H sync (CUDA-Graph safe), guaranteeing strict 0-ULP parity across
``B=1 decode == B=N contiguous == B=N paged`` while saturating H20/H100 Tensor Cores.
"""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl

_LOG2E = 1.4426950408889634
_LN2 = tl.constexpr(0.6931471805599453)


@triton.jit
def _find_req_for_tile(cu_tiles_ptr, tile_id, B):
    """Binary-search ``cu_tiles[0..B-1]`` for the first request with ``cu_tiles[r] > tile_id``."""
    lo = tl.zeros((), dtype=tl.int32)
    hi = B
    for _ in tl.static_range(14):
        mid = (lo + hi) >> 1
        val = tl.load(cu_tiles_ptr + mid, mask=mid < B, other=2147483647)
        active = lo < hi
        go_right = val <= tile_id
        lo = tl.where(active, tl.where(go_right, mid + 1, lo), lo)
        hi = tl.where(active, tl.where(go_right, hi, mid), hi)
    return lo


@triton.jit
def _gemma4_sm90_d512_fwd_kernel(
    q_ptr, k_ptr, v_ptr, out_ptr, lse_ptr,
    cu_q_ptr, cu_k_ptr, cu_tiles_ptr, seqused_q_ptr, seqused_k_ptr, page_table_ptr,
    stride_qs, stride_qh,
    stride_kb, stride_kp, stride_kh,
    stride_vb, stride_vp, stride_vh,
    stride_os, stride_oh, stride_ls, stride_bt,
    B, page_size, scale_log2,
    IS_PAGED: tl.constexpr,
    HAS_SEQUSED_Q: tl.constexpr,
    G: tl.constexpr,
    Q_PER_CTA: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Unified Split-2x256 Hopper WGMMA ``m64n64k16`` D=512 forward (strict 0-ULP)."""
    tile_id = tl.program_id(0).to(tl.int64)
    hkv = tl.program_id(1).to(tl.int64)
    total_tiles = tl.load(cu_tiles_ptr + (B - 1))
    if tile_id >= total_tiles:
        return

    req = _find_req_for_tile(cu_tiles_ptr, tile_id, B).to(tl.int64)
    prev_tiles = tl.where(req > 0, tl.load(cu_tiles_ptr + req - 1, mask=req > 0, other=0), 0)
    local_q0 = (tile_id - prev_tiles).to(tl.int64) * Q_PER_CTA

    q_start = tl.load(cu_q_ptr + req).to(tl.int64)
    q_end = tl.load(cu_q_ptr + req + 1).to(tl.int64)
    q_span = q_end - q_start
    q_len = tl.load(seqused_q_ptr + req).to(tl.int64) if HAS_SEQUSED_Q else q_span
    if IS_PAGED:
        k_len = tl.load(seqused_k_ptr + req).to(tl.int64)
        k_start = tl.zeros((), dtype=tl.int64)
    else:
        k_start = tl.load(cu_k_ptr + req).to(tl.int64)
        k_end = tl.load(cu_k_ptr + req + 1).to(tl.int64)
        k_len = k_end - k_start
    if local_q0 >= q_len or k_len <= 0:
        return

    offs_m = tl.arange(0, BLOCK_M).to(tl.int64)
    tok_in_tile = offs_m // G
    g_in_tok = offs_m % G
    q_local = local_q0 + tok_in_tile
    row_valid = (tok_in_tile < Q_PER_CTA) & (q_local < q_len)
    row_q_abs = q_start + tl.where(row_valid, q_local, 0)
    row_q_pos = (k_len - q_len) + q_local
    hq_idx = hkv * G + g_in_tok
    offs_d0 = tl.arange(0, 256).to(tl.int64)
    offs_d1 = 256 + offs_d0

    q_base = q_ptr + row_q_abs[:, None] * stride_qs + hq_idx[:, None] * stride_qh
    q0 = tl.load(q_base + offs_d0[None, :], mask=row_valid[:, None], other=0.0)
    q1 = tl.load(q_base + offs_d1[None, :], mask=row_valid[:, None], other=0.0)

    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_M, 256), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_M, 256), dtype=tl.float32)

    max_q_local = tl.minimum(local_q0 + Q_PER_CTA - 1, q_len - 1)
    max_kv_len = tl.minimum((k_len - q_len) + max_q_local + 1, k_len)
    num_blocks = tl.cdiv(max_kv_len, BLOCK_N)

    offs_n = tl.arange(0, BLOCK_N).to(tl.int64)
    k_h = k_ptr + hkv * stride_kh
    v_h = v_ptr + hkv * stride_vh
    bt_row = page_table_ptr + req * stride_bt

    for blk in range(0, num_blocks):
        k_pos = blk * BLOCK_N + offs_n
        k_in_seq = k_pos < k_len
        safe_pos = tl.where(k_in_seq, k_pos, 0)
        if IS_PAGED:
            phys_blk = tl.load(bt_row + (safe_pos // page_size), mask=k_in_seq, other=0).to(tl.int64)
            in_blk = safe_pos % page_size
            k_addr = k_h + phys_blk[:, None] * stride_kb + in_blk[:, None] * stride_kp
            v_addr = v_h + phys_blk[:, None] * stride_vb + in_blk[:, None] * stride_vp
        else:
            kv_idx = k_start + safe_pos
            k_addr = k_h + kv_idx[:, None] * stride_kb
            v_addr = v_h + kv_idx[:, None] * stride_vb

        k0 = tl.load(k_addr + offs_d0[None, :], mask=k_in_seq[:, None], other=0.0)
        k1 = tl.load(k_addr + offs_d1[None, :], mask=k_in_seq[:, None], other=0.0)
        scores = (tl.dot(q0, tl.trans(k0)) + tl.dot(q1, tl.trans(k1))) * scale_log2
        causal = row_valid[:, None] & k_in_seq[None, :] & (k_pos[None, :] <= row_q_pos[:, None])
        has_k = row_valid & ((blk * BLOCK_N) <= row_q_pos)
        scores = tl.where(causal, scores, float("-inf"))

        m_blk = tl.max(scores, axis=1)
        m_new = tl.where(has_k, tl.maximum(m_i, m_blk), m_i)
        alpha = tl.where(
            has_k,
            tl.where(m_i == float("-inf"), 0.0, tl.math.exp2(m_i - m_new)),
            1.0,
        )
        p = tl.where(causal, tl.math.exp2(scores - m_new[:, None]), 0.0)
        p_bf16 = p.to(tl.bfloat16)
        l_i = tl.where(has_k, l_i * alpha + tl.sum(p, axis=1), l_i)

        v0 = tl.load(v_addr + offs_d0[None, :], mask=k_in_seq[:, None], other=0.0)
        v1 = tl.load(v_addr + offs_d1[None, :], mask=k_in_seq[:, None], other=0.0)
        acc0 = tl.where(has_k[:, None], tl.dot(p_bf16, v0, acc0 * alpha[:, None]), acc0)
        acc1 = tl.where(has_k[:, None], tl.dot(p_bf16, v1, acc1 * alpha[:, None]), acc1)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out_base = out_ptr + row_q_abs[:, None] * stride_os + hq_idx[:, None] * stride_oh
    tl.store(out_base + offs_d0[None, :], (acc0 * inv_l[:, None]).to(tl.bfloat16), mask=row_valid[:, None])
    tl.store(out_base + offs_d1[None, :], (acc1 * inv_l[:, None]).to(tl.bfloat16), mask=row_valid[:, None])
    lse_nat = (m_i + tl.math.log2(tl.maximum(l_i, 1e-38))) * _LN2
    tl.store(lse_ptr + row_q_abs * stride_ls + hq_idx, lse_nat, mask=row_valid)


@triton.jit
def _gemma4_sm90_d512_paged_per_row_kernel(
    q_ptr, k_cache_ptr, v_cache_ptr, out_ptr,
    block_table_ptr, req_indices_ptr, q_positions_ptr,
    stride_qs, stride_qh,
    stride_kb, stride_kp, stride_kh,
    stride_vb, stride_vp, stride_vh,
    stride_os, stride_oh, stride_bt,
    T, page_size, scale_log2,
    G: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Per-token paged decode counterpart using identical Split-2x256 ``m64n64k16`` WGMMA DAG."""
    row = tl.program_id(0).to(tl.int64)
    hkv = tl.program_id(1).to(tl.int64)
    if row >= T:
        return

    req = tl.load(req_indices_ptr + row).to(tl.int64)
    q_pos = tl.load(q_positions_ptr + row).to(tl.int64)
    kv_len = q_pos + 1

    offs_m = tl.arange(0, BLOCK_M).to(tl.int64)
    row_valid = offs_m < G
    hq_idx = hkv * G + tl.where(row_valid, offs_m, 0)
    offs_d0 = tl.arange(0, 256).to(tl.int64)
    offs_d1 = 256 + offs_d0

    q_base = q_ptr + row * stride_qs + hq_idx[:, None] * stride_qh
    q0 = tl.load(q_base + offs_d0[None, :], mask=row_valid[:, None], other=0.0)
    q1 = tl.load(q_base + offs_d1[None, :], mask=row_valid[:, None], other=0.0)

    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_M, 256), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_M, 256), dtype=tl.float32)

    offs_n = tl.arange(0, BLOCK_N).to(tl.int64)
    bt_row = block_table_ptr + req * stride_bt
    k_h = k_cache_ptr + hkv * stride_kh
    v_h = v_cache_ptr + hkv * stride_vh
    num_blocks = tl.cdiv(kv_len, BLOCK_N)

    for blk in range(0, num_blocks):
        k_pos = blk * BLOCK_N + offs_n
        k_valid = k_pos < kv_len
        safe_pos = tl.where(k_valid, k_pos, 0)
        phys_blk = tl.load(bt_row + (safe_pos // page_size), mask=k_valid, other=0).to(tl.int64)
        in_blk = safe_pos % page_size
        k_addr = k_h + phys_blk[:, None] * stride_kb + in_blk[:, None] * stride_kp
        v_addr = v_h + phys_blk[:, None] * stride_vb + in_blk[:, None] * stride_vp

        k0 = tl.load(k_addr + offs_d0[None, :], mask=k_valid[:, None], other=0.0)
        k1 = tl.load(k_addr + offs_d1[None, :], mask=k_valid[:, None], other=0.0)
        scores = (tl.dot(q0, tl.trans(k0)) + tl.dot(q1, tl.trans(k1))) * scale_log2
        causal = row_valid[:, None] & k_valid[None, :]
        scores = tl.where(causal, scores, float("-inf"))

        m_blk = tl.max(scores, axis=1)
        m_new = tl.where(row_valid, tl.maximum(m_i, m_blk), m_i)
        alpha = tl.where(
            row_valid,
            tl.where(m_i == float("-inf"), 0.0, tl.math.exp2(m_i - m_new)),
            1.0,
        )
        p = tl.where(causal, tl.math.exp2(scores - m_new[:, None]), 0.0)
        p_bf16 = p.to(tl.bfloat16)
        l_i = tl.where(row_valid, l_i * alpha + tl.sum(p, axis=1), l_i)

        v0 = tl.load(v_addr + offs_d0[None, :], mask=k_valid[:, None], other=0.0)
        v1 = tl.load(v_addr + offs_d1[None, :], mask=k_valid[:, None], other=0.0)
        acc0 = tl.where(row_valid[:, None], tl.dot(p_bf16, v0, acc0 * alpha[:, None]), acc0)
        acc1 = tl.where(row_valid[:, None], tl.dot(p_bf16, v1, acc1 * alpha[:, None]), acc1)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out_base = out_ptr + row * stride_os + hq_idx[:, None] * stride_oh
    tl.store(out_base + offs_d0[None, :], (acc0 * inv_l[:, None]).to(tl.bfloat16), mask=row_valid[:, None])
    tl.store(out_base + offs_d1[None, :], (acc1 * inv_l[:, None]).to(tl.bfloat16), mask=row_valid[:, None])


def _cu_tiles_for_varlen(
    cu_seqlens_q: torch.Tensor,
    seqused_q: torch.Tensor | None,
    q_per_cta: int,
) -> torch.Tensor:
    q_lens = seqused_q if seqused_q is not None else (cu_seqlens_q[1:] - cu_seqlens_q[:-1])
    tiles_per_req = (q_lens.to(torch.int32) + (q_per_cta - 1)) // q_per_cta
    return torch.cumsum(tiles_per_req, dim=0, dtype=torch.int32)


def sm90_gemma4_d512_varlen_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    output: torch.Tensor,
    lse: torch.Tensor,
    scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run SM90 0-ULP D=512 varlen contiguous causal attention forward."""
    T, hq, _ = q.shape
    hkv = k.shape[1]
    g = hq // hkv
    if g > 64:
        raise ValueError(f"SM90 Gemma4 D=512 attention requires G <= 64, got {g}")
    q_per_cta = max(1, 64 // g)
    B = int(cu_seqlens_q.shape[0]) - 1
    if T > 0 and B > 0:
        with torch.cuda.device(q.device):
            cu_tiles = _cu_tiles_for_varlen(cu_seqlens_q, None, q_per_cta)
            max_tiles = (T + q_per_cta - 1) // q_per_cta + B
            _gemma4_sm90_d512_fwd_kernel[(max_tiles, hkv)](
                q, k, v, output, lse,
                cu_seqlens_q, cu_seqlens_k, cu_tiles, cu_seqlens_q, cu_seqlens_k, cu_seqlens_q,
                q.stride(0), q.stride(1),
                k.stride(0), 0, k.stride(1),
                v.stride(0), 0, v.stride(1),
                output.stride(0), output.stride(1), lse.stride(0), 0,
                B, 1, float(scale) * _LOG2E,
                IS_PAGED=False, HAS_SEQUSED_Q=False,
                G=g, Q_PER_CTA=q_per_cta, BLOCK_M=64, BLOCK_N=32,
                num_warps=8, num_stages=2,
            )
    return output, lse


def sm90_gemma4_d512_varlen_paged_forward(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seqused_k: torch.Tensor,
    page_table: torch.Tensor,
    *,
    output: torch.Tensor,
    lse: torch.Tensor,
    seqused_q: torch.Tensor | None = None,
    scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-D2H-sync CUDA-Graph-safe SM90 varlen+paged D=512 forward (0-ULP vs varlen contiguous)."""
    T, hq, _ = q.shape
    page_size = int(k_cache.shape[1])
    hkv = int(k_cache.shape[2])
    g = hq // hkv
    if g > 64:
        raise ValueError(f"SM90 Gemma4 D=512 attention requires G <= 64, got {g}")
    q_per_cta = max(1, 64 // g)
    B = int(cu_seqlens_q.shape[0]) - 1
    if T > 0 and B > 0:
        with torch.cuda.device(q.device):
            cu_tiles = _cu_tiles_for_varlen(cu_seqlens_q, seqused_q, q_per_cta)
            max_tiles = (T + q_per_cta - 1) // q_per_cta + B
            seq_q_arg = cu_seqlens_q if seqused_q is None else seqused_q
            _gemma4_sm90_d512_fwd_kernel[(max_tiles, hkv)](
                q, k_cache, v_cache, output, lse,
                cu_seqlens_q, cu_seqlens_q, cu_tiles, seq_q_arg, seqused_k, page_table,
                q.stride(0), q.stride(1),
                k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
                v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
                output.stride(0), output.stride(1), lse.stride(0), page_table.stride(0),
                B, page_size, float(scale) * _LOG2E,
                IS_PAGED=True, HAS_SEQUSED_Q=seqused_q is not None,
                G=g, Q_PER_CTA=q_per_cta, BLOCK_M=64, BLOCK_N=32,
                num_warps=8, num_stages=2,
            )
    return output, lse


def sm90_gemma4_d512_paged_forward(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    req_indices: torch.Tensor,
    q_positions: torch.Tensor,
    *,
    output: torch.Tensor | None = None,
    scale: float = 1.0,
) -> torch.Tensor:
    """Run SM90 0-ULP D=512 per-token paged causal attention forward (0-ULP vs varlen)."""
    T, hq, _ = q.shape
    page_size = int(k_cache.shape[1])
    hkv = int(k_cache.shape[2])
    g = hq // hkv
    if g > 64:
        raise ValueError(f"SM90 Gemma4 D=512 attention requires G <= 64, got {g}")
    out = torch.empty_like(q) if output is None else output
    if T > 0:
        with torch.cuda.device(q.device):
            _gemma4_sm90_d512_paged_per_row_kernel[(T, hkv)](
                q, k_cache, v_cache, out, block_table, req_indices, q_positions,
                q.stride(0), q.stride(1),
                k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
                v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
                out.stride(0), out.stride(1), block_table.stride(0),
                T, page_size, float(scale) * _LOG2E,
                G=g, BLOCK_M=64, BLOCK_N=32,
                num_warps=8, num_stages=2,
            )
    return out


def gemma4_d512_varlen_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    output: torch.Tensor,
    lse: torch.Tensor,
    region_size: int | None = None,
    config: Any = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """L3 convention-routed SM90 Gemma 4 D=512 varlen forward adapter."""
    del region_size, config
    return sm90_gemma4_d512_varlen_forward(
        q, k, v, cu_seqlens_q, cu_seqlens_k, output=output, lse=lse
    )


def gemma4_d512_varlen_paged_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seqused_k: torch.Tensor,
    page_table: torch.Tensor,
    *,
    output: torch.Tensor,
    lse: torch.Tensor,
    seqused_q: torch.Tensor | None = None,
    region_size: int | None = None,
    config: Any = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """L3 convention-routed SM90 Gemma 4 D=512 varlen+paged forward adapter."""
    del region_size, config
    return sm90_gemma4_d512_varlen_paged_forward(
        q, k, v, cu_seqlens_q, seqused_k, page_table, output=output, lse=lse, seqused_q=seqused_q
    )


__all__ = [
    "gemma4_d512_varlen_forward",
    "gemma4_d512_varlen_paged_forward",
    "sm90_gemma4_d512_paged_forward",
    "sm90_gemma4_d512_varlen_forward",
    "sm90_gemma4_d512_varlen_paged_forward",
]
