# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Hopper SM90 sparse D=256 QSA backward in pure Triton.

Supports all Qwen3.8 head pairs ``(24, 2), (16, 2), (8, 1), (6, 1), (3, 1)`` and any ``B >= 1``.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _qsa_bwd_delta_packed_kernel(
    out_ptr, dout_ptr, delta_ptr, N, Hq,
    stride_os, stride_oh, stride_dos, stride_doh, stride_ds,
    D: tl.constexpr,
):
    s = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    if s >= N or h >= Hq:
        return
    offs_d = tl.arange(0, D).to(tl.int64)
    o = tl.load(out_ptr + s * stride_os + h * stride_oh + offs_d).to(tl.float32)
    do = tl.load(dout_ptr + s * stride_dos + h * stride_doh + offs_d).to(tl.float32)
    delta = tl.sum(o * do, axis=0)
    tl.store(delta_ptr + s * stride_ds + h, delta)


@triton.jit
def _qsa_d256_bwd_sm90_kernel(
    q_ptr, k_ptr, v_ptr, dout_ptr, lse_ptr, delta_ptr, routes_ptr, counts_ptr,
    dq_ptr, dk_f32_ptr, dv_f32_ptr, scale, NQ, NKV,
    stride_qs, stride_qh, stride_ks, stride_kh, stride_vs, stride_vh,
    stride_dos, stride_doh, stride_ls, stride_rs,
    stride_dqs, stride_dqh, stride_dks, stride_dkh,
    G: tl.constexpr, G_PAD: tl.constexpr, BLOCK_KV: tl.constexpr, D: tl.constexpr,
):
    s = tl.program_id(0).to(tl.int64)
    hkv = tl.program_id(1).to(tl.int64)
    if s >= NQ:
        return
    count = tl.load(counts_ptr + s).to(tl.int32)
    offs_g = tl.arange(0, G_PAD).to(tl.int64)
    g_mask = offs_g < G
    offs_d = tl.arange(0, D).to(tl.int64)
    hq_base = hkv * G
    dq_ptrs = dq_ptr + s * stride_dqs + (hq_base + offs_g[:, None]) * stride_dqh + offs_d[None, :]
    if count <= 0:
        tl.store(dq_ptrs, tl.zeros((G_PAD, D), dtype=tl.bfloat16), mask=g_mask[:, None])
        return
    q_tile = tl.load(q_ptr + s * stride_qs + (hq_base + offs_g[:, None]) * stride_qh + offs_d[None, :], mask=g_mask[:, None], other=0.0)
    do_tile = tl.load(dout_ptr + s * stride_dos + (hq_base + offs_g[:, None]) * stride_doh + offs_d[None, :], mask=g_mask[:, None], other=0.0)
    lse_tile = tl.load(lse_ptr + s * stride_ls + hq_base + offs_g, mask=g_mask, other=0.0)
    delta_tile = tl.load(delta_ptr + s * stride_ls + hq_base + offs_g, mask=g_mask, other=0.0)
    dq_acc = tl.zeros((G_PAD, D), dtype=tl.float32)
    offs_kv = tl.arange(0, BLOCK_KV).to(tl.int64)
    routes_row = routes_ptr + s * stride_rs
    k_base = k_ptr + hkv * stride_kh
    v_base = v_ptr + hkv * stride_vh
    dk_base = dk_f32_ptr + hkv * stride_dkh
    dv_base = dv_f32_ptr + hkv * stride_dkh
    for blk in range(tl.cdiv(count, BLOCK_KV)):
        k_pos = blk * BLOCK_KV + offs_kv
        kv_in = k_pos < count
        idx = tl.load(routes_row + k_pos, mask=kv_in, other=-1).to(tl.int64)
        valid_kv = kv_in & (idx >= 0) & (idx < NKV)
        safe_idx = tl.where(valid_kv, idx, 0)
        k_tile = tl.load(k_base + safe_idx[:, None] * stride_ks + offs_d[None, :], mask=valid_kv[:, None], other=0.0)
        v_tile = tl.load(v_base + safe_idx[:, None] * stride_vs + offs_d[None, :], mask=valid_kv[:, None], other=0.0)
        scores = tl.dot(q_tile, tl.trans(k_tile)) * scale
        valid_2d = g_mask[:, None] & valid_kv[None, :]
        p = tl.where(valid_2d, tl.exp(scores - lse_tile[:, None]), 0.0)
        dp = tl.dot(do_tile, tl.trans(v_tile))
        ds = tl.where(valid_2d, p * (dp - delta_tile[:, None]) * scale, 0.0)
        p_bf16 = p.to(tl.bfloat16)
        ds_bf16 = ds.to(tl.bfloat16)
        dq_acc = tl.dot(ds_bf16, k_tile, dq_acc)
        tl.atomic_add(dv_base + safe_idx[:, None] * stride_dks + offs_d[None, :], tl.dot(tl.trans(p_bf16), do_tile), mask=valid_kv[:, None])
        tl.atomic_add(dk_base + safe_idx[:, None] * stride_dks + offs_d[None, :], tl.dot(tl.trans(ds_bf16), q_tile), mask=valid_kv[:, None])
    tl.store(dq_ptrs, dq_acc.to(tl.bfloat16), mask=g_mask[:, None])


def run_qsa_d256_backward_sm90(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    routes: torch.Tensor,
    counts: torch.Tensor,
    *,
    scale: float = 1.0 / 16.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run SM90 sparse D=256 QSA backward in pure Triton."""
    b, sq, hq, d = q.shape
    skv = k.shape[1]
    hkv = k.shape[2]
    g = hq // hkv
    nq = b * sq
    nkv = b * skv
    dev = q.device

    if nq == 0 or nkv == 0:
        return torch.empty_like(q), torch.zeros_like(k), torch.zeros_like(v)

    with torch.cuda.device(dev):
        q_flat = (q if q.is_contiguous() else q.contiguous()).view(nq, hq, d)
        k_flat = (k if k.is_contiguous() else k.contiguous()).view(nkv, hkv, d)
        v_flat = (v if v.is_contiguous() else v.contiguous()).view(nkv, hkv, d)
        o_flat = (out if out.is_contiguous() else out.contiguous()).view(nq, hq, d)
        do_flat = (dout if dout.is_contiguous() else dout.contiguous()).view(nq, hq, d)
        lse_flat = (lse if lse.is_contiguous() else lse.contiguous()).view(nq, hq)
        counts_flat = (counts if counts.is_contiguous() else counts.contiguous()).view(nq)

        routes_c = routes if routes.is_contiguous() else routes.contiguous()
        if b == 1:
            routes_flat = routes_c.view(nq, routes_c.shape[-1])
        else:
            b_offs = (torch.arange(b, dtype=torch.int32, device=dev) * skv).view(b, 1, 1)
            valid_r = (routes_c >= 0) & (routes_c < skv)
            routes_flat = torch.where(valid_r, routes_c + b_offs, -1).view(nq, routes_c.shape[-1])

        delta = torch.empty((nq, hq), dtype=torch.float32, device=dev)
        _qsa_bwd_delta_packed_kernel[(nq, hq)](
            o_flat, do_flat, delta, nq, hq,
            o_flat.stride(0), o_flat.stride(1), do_flat.stride(0), do_flat.stride(1),
            delta.stride(0), D=d, num_warps=4,
        )

        dq_flat = torch.empty_like(q_flat)
        dk_f32 = torch.zeros((nkv, hkv, d), dtype=torch.float32, device=dev)
        dv_f32 = torch.zeros((nkv, hkv, d), dtype=torch.float32, device=dev)
        g_pad = max(16, triton.next_power_of_2(g))
        _qsa_d256_bwd_sm90_kernel[(nq, hkv)](
            q_flat, k_flat, v_flat, do_flat, lse_flat, delta, routes_flat, counts_flat,
            dq_flat, dk_f32, dv_f32, float(scale), nq, nkv,
            q_flat.stride(0), q_flat.stride(1), k_flat.stride(0), k_flat.stride(1),
            v_flat.stride(0), v_flat.stride(1), do_flat.stride(0), do_flat.stride(1),
            lse_flat.stride(0), routes_flat.stride(0), dq_flat.stride(0), dq_flat.stride(1),
            dk_f32.stride(0), dk_f32.stride(1),
            G=g, G_PAD=g_pad, BLOCK_KV=64, D=d, num_warps=4, num_stages=2,
        )
        return (
            dq_flat.view(b, sq, hq, d),
            dk_f32.to(k.dtype).view(b, skv, hkv, d),
            dv_f32.to(v.dtype).view(b, skv, hkv, d),
        )


run_qsa_d256_backward = run_qsa_d256_backward_sm90

__all__ = ["run_qsa_d256_backward", "run_qsa_d256_backward_sm90"]
