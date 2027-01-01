# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Hopper SM90 (H20 / H100 / H800) batch-invariant BF16 linear and K-tree core.

Design invariants:
- Fixed ``BLOCK_K = 64`` reduction order across all ``M`` buckets and Hopper SKUs
  (H20 78-SM vs H100 132-SM) so ``M=1`` vs ``M=8`` vs ``M=2401`` stays 0-ULP identical.
- Dynamic SM-count and MIG-safe SKU dispatch via :func:`hopper_sku` and :func:`sm_count`.
- Zero Blackwell-only ISA (no ``tcgen05``, TMEM, ``v4.u64``, or ``f32x2``).
"""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl

from ..arch import (
    arch_bind_token as _arch_bind_token,
    probe_cuda_device_name_no_init as _probe_cuda_device_name_no_init,
    sm_count as _arch_sm_count,
)

_SKU_CACHE: dict[tuple[int, int | None], str] = {}


def _resolve_sm90_sku(device_name_lower: str, sm_count: int) -> str:
    """MIG-safe Hopper SKU classifier (avoids misclassifying H100 MIG as H20)."""
    is_h20_name = "h20" in device_name_lower and "h200" not in device_name_lower
    if is_h20_name and 0 < sm_count <= 96:
        return "h20"
    if "h800" in device_name_lower and sm_count >= 114:
        return "h800"
    if sm_count >= 114:
        return "h100"
    return "sm90"


def _device_name_lower(device: Any = None) -> str:
    name = _probe_cuda_device_name_no_init(device)
    if name:
        return name.lower()
    try:
        if not torch.cuda.is_available():
            return ""
        idx = device.index if isinstance(device, torch.device) else device
        if idx is None:
            idx = int(torch.cuda.current_device())
        return str(torch.cuda.get_device_name(idx)).lower()
    except Exception:
        return ""


def hopper_sku(device: Any = None) -> str:
    """Return MIG-safe Hopper SKU (``'h20'``/``'h100'``/``'h800'``/``'sm90'``) for SM90 tuning."""
    idx = device.index if isinstance(device, torch.device) else (device if isinstance(device, int) else None)
    key = (_arch_bind_token(), idx)
    cached = _SKU_CACHE.get(key)
    if cached is not None:
        return cached
    sku = _resolve_sm90_sku(_device_name_lower(device), _arch_sm_count(device))
    if len(_SKU_CACHE) > 32:
        _SKU_CACHE.clear()
    _SKU_CACHE[key] = sku
    return sku


@triton.jit
def _sm90_compute_pid(tile_id, num_pid_in_group, num_pid_m, GROUP_SIZE_M):
    group_id = tile_id // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (tile_id % group_size_m)
    pid_n = (tile_id % num_pid_in_group) // group_size_m
    return pid_m, pid_n


@triton.jit
def _sm90_bf16_linear_nt_persistent_kernel(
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
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    NUM_SMS: tl.constexpr,
):
    """Compute ``out[M, N] = x[M, K] @ w[N, K].T`` in BF16 with fixed ``BLOCK_K`` order."""
    start_pid = tl.program_id(0).to(tl.int64)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    k_tiles = tl.cdiv(K, BLOCK_K)
    num_tiles = num_pid_m * num_pid_n
    num_pid_in_group = GROUP_M * num_pid_n

    offs_m_base = tl.arange(0, BLOCK_M).to(tl.int64)
    offs_n_base = tl.arange(0, BLOCK_N).to(tl.int64)
    offs_k_i32 = tl.arange(0, BLOCK_K)
    offs_k_base = offs_k_i32.to(tl.int64)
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

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for ki in range(k_tiles):
            offs_k = ki * BLOCK_K + offs_k_base
            k_valid = offs_k_i32 < (K - ki * BLOCK_K)
            x_ptrs = x_ptr + safe_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
            w_ptrs = w_ptr + safe_n[:, None] * stride_wn + offs_k[None, :] * stride_wk
            x_tile = tl.load(x_ptrs, mask=m_valid[:, None] & k_valid[None, :], other=0.0)
            w_tile = tl.load(w_ptrs, mask=n_valid[:, None] & k_valid[None, :], other=0.0)
            acc = tl.dot(x_tile, tl.trans(w_tile), acc)

        out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
        tl.store(out_ptrs, acc.to(tl.bfloat16), mask=m_valid[:, None] & n_valid[None, :])


def select_sm90_bf16_linear_tile(
    m: int, n: int, k: int, device: torch.device | None
) -> tuple[int, int, int, int, int, int]:
    """Return ``(BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, num_warps, num_stages)`` for SM90.

    Uses wave-efficiency-aware tile selection tuned on H20 (78 SMs) and H100 (132 SMs).
    ``BLOCK_K`` is strictly fixed to ``64`` and ``BLOCK_M >= 64`` (with ``num_warps % 4 == 0``)
    across all ``M`` and GPU profiles (H20/H100/MIG) so Triton consistently emits Hopper
    ``wgmma.m64nNk16`` (never falling back to ``mma.sync.m16n8k16`` at small ``M``), preserving
    exact 0-ULP batch invariance.
    """
    del k
    if m <= 0 or n <= 0:
        return (64, 64, 64, 8, 4, 4)
    prof = hopper_sku(device)
    num_sms = _arch_sm_count(device)
    if num_sms <= 0:
        num_sms = 78 if prof == "h20" else 132
    if prof == "h20" or num_sms <= 96:
        candidates = (
            (128, 256, 64, 8, 8, 3, 1.020),
            (128, 128, 64, 8, 8, 3, 1.000),
            (64, 128, 64, 8, 4, 4, 0.985),
            (128, 64, 64, 8, 4, 4, 0.980),
            (64, 64, 64, 8, 4, 4, 0.955),
        )
        best_cfg = (64, 64, 64, 8, 4, 4)
        best_score = -1.0
        for bm, bn, bk, gm, nw, ns, bonus in candidates:
            if m < (bm // 2) and bm > 64:
                continue
            if n < bn and bn > 64:
                continue
            tm = (m + bm - 1) // bm
            tn = (n + bn - 1) // bn
            nt = tm * tn
            waves = (nt + num_sms - 1) // num_sms
            wave_eff = nt / float(waves * num_sms)
            m_eff = m / float(tm * bm)
            n_eff = n / float(tn * bn)
            score = wave_eff * m_eff * n_eff * bonus
            if score > best_score:
                best_score = score
                best_cfg = (bm, bn, bk, gm, nw, ns)
        return best_cfg
    if m >= 1024 and n >= 2560:
        return (128, 256, 64, 8, 8, 4)
    if m <= 32:
        return (64, 64 if n <= 2048 else 128, 64, 8, 4, 4)
    return (64, 128, 64, 8, 4, 4)


def sm90_bf16_linear_into(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """Run batch-invariant SM90 BF16 ``out = x @ weight.T`` with fixed ``BLOCK_K=64``."""
    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(weight.shape[0])
    if m == 0 or n == 0:
        return out
    bm, bn, bk, gm, warps, stages = select_sm90_bf16_linear_tile(m, n, k, x.device)
    num_sms = _arch_sm_count(x.device)
    num_tiles = triton.cdiv(m, bm) * triton.cdiv(n, bn)
    grid = (min(num_sms, num_tiles),)
    with torch.cuda.device(x.device):
        _sm90_bf16_linear_nt_persistent_kernel[grid](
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
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            GROUP_M=gm,
            NUM_SMS=num_sms,
            num_warps=warps,
            num_stages=stages,
        )
    return out


@triton.jit
def _sm90_bf16_ktree_leaf_dot(
    x_ptr,
    w_ptr,
    safe_m,
    safe_n,
    m_valid,
    n_valid,
    offs_k_base,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    k_base,
    K_TILES_PER_LEAF: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for ki in range(K_TILES_PER_LEAF):
        offs_k = (k_base + ki * BLOCK_K) + offs_k_base
        x_ptrs = x_ptr + safe_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
        w_ptrs = w_ptr + safe_n[:, None] * stride_wn + offs_k[None, :] * stride_wk
        x_tile = tl.load(x_ptrs, mask=m_valid[:, None], other=0.0)
        w_tile = tl.load(w_ptrs, mask=n_valid[:, None], other=0.0)
        acc = tl.dot(x_tile, tl.trans(w_tile), acc)
    return acc.to(tl.bfloat16)


@triton.jit
def _sm90_bf16_ktree_linear_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    M,
    N,
    stride_xm,
    stride_xk,
    stride_wn,
    stride_wk,
    stride_om,
    stride_on,
    TP_SIZE: tl.constexpr,
    K_LEAF: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    NUM_SMS: tl.constexpr,
):
    """Single-kernel SM90 BF16 K-tree O-proj matching per-leaf BF16 + binary tree 0-ULP."""
    start_pid = tl.program_id(0).to(tl.int64)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_tiles = num_pid_m * num_pid_n
    num_pid_in_group = GROUP_M * num_pid_n
    k_tiles_per_leaf: tl.constexpr = K_LEAF // BLOCK_K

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

        l0 = _sm90_bf16_ktree_leaf_dot(
            x_ptr, w_ptr, safe_m, safe_n, m_valid, n_valid, offs_k_base,
            stride_xm, stride_xk, stride_wn, stride_wk, 0,
            k_tiles_per_leaf, BLOCK_M, BLOCK_N, BLOCK_K,
        )
        l1 = _sm90_bf16_ktree_leaf_dot(
            x_ptr, w_ptr, safe_m, safe_n, m_valid, n_valid, offs_k_base,
            stride_xm, stride_xk, stride_wn, stride_wk, K_LEAF,
            k_tiles_per_leaf, BLOCK_M, BLOCK_N, BLOCK_K,
        )
        p01 = (l0.to(tl.float32) + l1.to(tl.float32)).to(tl.bfloat16)

        if TP_SIZE == 2:
            res = p01
        else:
            l2 = _sm90_bf16_ktree_leaf_dot(
                x_ptr, w_ptr, safe_m, safe_n, m_valid, n_valid, offs_k_base,
                stride_xm, stride_xk, stride_wn, stride_wk, 2 * K_LEAF,
                k_tiles_per_leaf, BLOCK_M, BLOCK_N, BLOCK_K,
            )
            l3 = _sm90_bf16_ktree_leaf_dot(
                x_ptr, w_ptr, safe_m, safe_n, m_valid, n_valid, offs_k_base,
                stride_xm, stride_xk, stride_wn, stride_wk, 3 * K_LEAF,
                k_tiles_per_leaf, BLOCK_M, BLOCK_N, BLOCK_K,
            )
            p23 = (l2.to(tl.float32) + l3.to(tl.float32)).to(tl.bfloat16)
            q03 = (p01.to(tl.float32) + p23.to(tl.float32)).to(tl.bfloat16)
            if TP_SIZE == 4:
                res = q03
            else:
                l4 = _sm90_bf16_ktree_leaf_dot(
                    x_ptr, w_ptr, safe_m, safe_n, m_valid, n_valid, offs_k_base,
                    stride_xm, stride_xk, stride_wn, stride_wk, 4 * K_LEAF,
                    k_tiles_per_leaf, BLOCK_M, BLOCK_N, BLOCK_K,
                )
                l5 = _sm90_bf16_ktree_leaf_dot(
                    x_ptr, w_ptr, safe_m, safe_n, m_valid, n_valid, offs_k_base,
                    stride_xm, stride_xk, stride_wn, stride_wk, 5 * K_LEAF,
                    k_tiles_per_leaf, BLOCK_M, BLOCK_N, BLOCK_K,
                )
                p45 = (l4.to(tl.float32) + l5.to(tl.float32)).to(tl.bfloat16)
                l6 = _sm90_bf16_ktree_leaf_dot(
                    x_ptr, w_ptr, safe_m, safe_n, m_valid, n_valid, offs_k_base,
                    stride_xm, stride_xk, stride_wn, stride_wk, 6 * K_LEAF,
                    k_tiles_per_leaf, BLOCK_M, BLOCK_N, BLOCK_K,
                )
                l7 = _sm90_bf16_ktree_leaf_dot(
                    x_ptr, w_ptr, safe_m, safe_n, m_valid, n_valid, offs_k_base,
                    stride_xm, stride_xk, stride_wn, stride_wk, 7 * K_LEAF,
                    k_tiles_per_leaf, BLOCK_M, BLOCK_N, BLOCK_K,
                )
                p67 = (l6.to(tl.float32) + l7.to(tl.float32)).to(tl.bfloat16)
                q47 = (p45.to(tl.float32) + p67.to(tl.float32)).to(tl.bfloat16)
                res = (q03.to(tl.float32) + q47.to(tl.float32)).to(tl.bfloat16)

        out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
        tl.store(out_ptrs, res, mask=m_valid[:, None] & n_valid[None, :])


def sm90_bf16_ktree_linear_into(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    *,
    tp_size: int,
) -> torch.Tensor:
    """Single-kernel SM90 BF16 K-tree O-proj for ``tp_size in (2, 4, 8)`` (0-ULP vs TP tree)."""
    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(weight.shape[0])
    if m == 0 or n == 0:
        return out
    if tp_size not in (2, 4, 8) or k % (tp_size * 64) != 0:
        raise ValueError(
            f"sm90_bf16_ktree_linear_into requires tp_size in (2,4,8) and K%(tp*64)==0, "
            f"got tp={tp_size}, K={k}"
        )
    k_leaf = k // tp_size
    prof = hopper_sku(x.device)
    # Keep BLOCK_M >= 64 (WGMMA m64nNk16) across all M for strict 0-ULP batch invariance.
    # For tp_size == 8, 8 unrolled leaf loops require num_stages=1 and 64x64 to fit SM90 228KB SMEM.
    if tp_size == 8:
        bm, bn, warps, stages = 64, 64, 4, 1
    elif m <= 128:
        bm, bn, warps, stages = 64, 64, 4, 2
    else:
        bm, bn, warps, stages = 128, 64, 8, (2 if prof == "h20" else 3)
    num_sms = _arch_sm_count(x.device)
    num_tiles = triton.cdiv(m, bm) * triton.cdiv(n, bn)
    grid = (min(num_sms, num_tiles),)
    with torch.cuda.device(x.device):
        _sm90_bf16_ktree_linear_kernel[grid](
            x,
            weight,
            out,
            m,
            n,
            x.stride(0),
            x.stride(1),
            weight.stride(0),
            weight.stride(1),
            out.stride(0),
            out.stride(1),
            TP_SIZE=tp_size,
            K_LEAF=k_leaf,
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=64,
            GROUP_M=8,
            NUM_SMS=num_sms,
            num_warps=warps,
            num_stages=stages,
        )
    return out


bf16_linear_into = sm90_bf16_linear_into
bf16_ktree_linear_into = sm90_bf16_ktree_linear_into

__all__ = [
    "_sm90_compute_pid",
    "bf16_ktree_linear_into",
    "bf16_linear_into",
    "hopper_sku",
    "select_sm90_bf16_linear_tile",
    "sm90_bf16_ktree_linear_into",
    "sm90_bf16_linear_into",
]
