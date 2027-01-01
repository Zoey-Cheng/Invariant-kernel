# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Hopper SM90 batch-invariant Qwen3.8 GR split-1024 projection kernel."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from ...common.arch import sm_count as _arch_sm_count
from ...common.linear.core_sm90 import _sm90_compute_pid


@triton.jit
def _sm90_gr_split_gemm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    stride_om,
    stride_on,
    SPLIT_K: tl.constexpr,
    CHUNK_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    NUM_SMS: tl.constexpr,
):
    """Compute ``BF16(fold_{s=0..SPLIT_K-1} FP32_MMA(x[:, 1024*s:1024*(s+1)], W))``."""
    start_pid = tl.program_id(0).to(tl.int64)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_tiles = num_pid_m * num_pid_n
    num_pid_in_group = GROUP_M * num_pid_n
    k_tiles_per_split: tl.constexpr = CHUNK_K // BLOCK_K

    offs_m_base = tl.arange(0, BLOCK_M).to(tl.int64)
    offs_n_base = tl.arange(0, BLOCK_N).to(tl.int64)
    offs_k_base = tl.arange(0, BLOCK_K).to(tl.int64)
    zero64 = tl.zeros((), dtype=tl.int64)
    m64 = M + zero64
    n64 = N + zero64

    for tile_id in tl.range(start_pid, num_tiles, NUM_SMS):
        pid_m, pid_n = _sm90_compute_pid(tile_id, num_pid_in_group, num_pid_m, GROUP_M)
        offs_m = (pid_m + zero64) * BLOCK_M + offs_m_base
        offs_n = (pid_n + zero64) * BLOCK_N + offs_n_base
        m_valid = offs_m < m64
        n_valid = offs_n < n64
        safe_m = tl.where(m_valid, offs_m, 0)
        safe_n = tl.where(n_valid, offs_n, 0)

        acc_total = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for s in range(SPLIT_K):
            k_base = s * CHUNK_K
            acc_split = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for ki in range(k_tiles_per_split):
                offs_k = (k_base + ki * BLOCK_K) + offs_k_base
                x_ptrs = x_ptr + safe_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
                w_ptrs = w_ptr + safe_n[:, None] * stride_wn + offs_k[None, :] * stride_wk
                x_tile = tl.load(x_ptrs, mask=m_valid[:, None], other=0.0)
                w_tile = tl.load(w_ptrs, mask=n_valid[:, None], other=0.0)
                acc_split = tl.dot(x_tile, tl.trans(w_tile), acc_split)
            acc_total = acc_total + acc_split

        out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
        tl.store(out_ptrs, acc_total.to(tl.bfloat16), mask=m_valid[:, None] & n_valid[None, :])


def sm90_gr_split10_gemm_into(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """Run batch-invariant SM90 GR ``K in {8192, 10240}`` split-1024 projection."""
    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(weight.shape[0])
    if m == 0:
        return out
    if k % 1024 != 0:
        raise ValueError(f"sm90_gr_split10_gemm_into requires K % 1024 == 0, got K={k}")
    split_k = k // 1024
    # Keep BLOCK_M >= 64 (WGMMA m64nNk16) across all M for strict 0-ULP batch invariance.
    bm = 64 if (n <= 256 or m <= 256) else 128
    bn = 64 if n <= 64 else 128
    warps = 4 if (bm * bn <= 64 * 128) else 8
    stages = 4
    num_sms = _arch_sm_count(x.device)
    num_tiles = triton.cdiv(m, bm) * triton.cdiv(n, bn)
    grid = (min(num_sms, num_tiles),)
    with torch.cuda.device(x.device):
        _sm90_gr_split_gemm_kernel[grid](
            x,
            weight,
            out,
            m,
            n,
            k,
            x.stride(0),
            x.stride(1),
            weight.stride(0),
            weight.stride(1),
            out.stride(0),
            out.stride(1),
            SPLIT_K=split_k,
            CHUNK_K=1024,
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=64,
            GROUP_M=8,
            NUM_SMS=num_sms,
            num_warps=warps,
            num_stages=stages,
        )
    return out


__all__ = ["sm90_gr_split10_gemm_into"]
