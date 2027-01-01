# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Hopper SM90 0-ULP batch-invariant D=256 Gated Causal Attention (ragged + paged + bwd).

All forward paths (ragged training, varlen paged prefill, and single-token decode) execute
the exact same ``BLOCK_M=64`` (``Q_PER_CTA = 64 // G`` tokens x ``G`` heads), ``BLOCK_N=64``
Hopper WGMMA ``m64n64k16`` FP32 online-softmax DAG with zero D2H sync (CUDA-Graph safe),
guaranteeing strict 0-ULP parity across ``B=1 decode == B=N ragged == B=N varlen paged``
while saturating H20/H100 Tensor Cores.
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
    # Support up to 2**14 = 16384 requests per batch without host sync.
    for _ in tl.static_range(14):
        mid = (lo + hi) >> 1
        val = tl.load(cu_tiles_ptr + mid, mask=mid < B, other=2147483647)
        active = lo < hi
        go_right = val <= tile_id
        lo = tl.where(active, tl.where(go_right, mid + 1, lo), lo)
        hi = tl.where(active, tl.where(go_right, hi, mid), hi)
    return lo


@triton.jit
def _qwen35_sm90_causal_gated_fwd_kernel(
    q_ptr, k_ptr, v_ptr, gate_ptr, out_ptr, ungated_ptr, lse_ptr,
    cu_q_ptr, cu_tiles_ptr, seqused_q_ptr, seqused_k_ptr, page_table_ptr,
    stride_qs, stride_qh,
    stride_kb, stride_kp, stride_kh,
    stride_vb, stride_vp, stride_vh,
    stride_gs, stride_gh, stride_os, stride_oh, stride_us, stride_uh,
    stride_ls, stride_bt,
    B, page_size, scale_log2,
    IS_PAGED: tl.constexpr,
    HAS_SEQUSED_Q: tl.constexpr,
    HAS_GATE: tl.constexpr,
    HAS_UNGATED: tl.constexpr,
    WRITE_LSE: tl.constexpr,
    G: tl.constexpr,
    Q_PER_CTA: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D: tl.constexpr,
):
    """Unified WGMMA ``m64n64k16`` forward for ragged training and varlen paged rollout."""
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
        k_len = q_len
        k_start = q_start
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
    offs_d = tl.arange(0, D).to(tl.int64)

    q_tile = tl.load(
        q_ptr + row_q_abs[:, None] * stride_qs + hq_idx[:, None] * stride_qh + offs_d[None, :],
        mask=row_valid[:, None],
        other=0.0,
    )

    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)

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
            k_tile = tl.load(
                k_h + phys_blk[:, None] * stride_kb + in_blk[:, None] * stride_kp + offs_d[None, :],
                mask=k_in_seq[:, None],
                other=0.0,
            )
            v_tile = tl.load(
                v_h + phys_blk[:, None] * stride_vb + in_blk[:, None] * stride_vp + offs_d[None, :],
                mask=k_in_seq[:, None],
                other=0.0,
            )
        else:
            kv_idx = k_start + safe_pos
            k_tile = tl.load(
                k_h + kv_idx[:, None] * stride_kb + offs_d[None, :],
                mask=k_in_seq[:, None],
                other=0.0,
            )
            v_tile = tl.load(
                v_h + kv_idx[:, None] * stride_vb + offs_d[None, :],
                mask=k_in_seq[:, None],
                other=0.0,
            )

        scores = tl.dot(q_tile, tl.trans(k_tile)) * scale_log2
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
        l_i = tl.where(has_k, l_i * alpha + tl.sum(p, axis=1), l_i)
        acc_next = tl.dot(p.to(tl.bfloat16), v_tile, acc * alpha[:, None])
        acc = tl.where(has_k[:, None], acc_next, acc)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    ungated_bf16 = (acc * inv_l[:, None]).to(tl.bfloat16)

    if HAS_UNGATED:
        tl.store(
            ungated_ptr + row_q_abs[:, None] * stride_us + hq_idx[:, None] * stride_uh + offs_d[None, :],
            ungated_bf16,
            mask=row_valid[:, None],
        )
    if HAS_GATE:
        gate_tile = tl.load(
            gate_ptr + row_q_abs[:, None] * stride_gs + hq_idx[:, None] * stride_gh + offs_d[None, :],
            mask=row_valid[:, None],
            other=0.0,
        ).to(tl.float32)
        sig_bf16 = tl.sigmoid(gate_tile).to(tl.bfloat16)
        out_bf16 = (ungated_bf16.to(tl.float32) * sig_bf16.to(tl.float32)).to(tl.bfloat16)
    else:
        out_bf16 = ungated_bf16

    tl.store(
        out_ptr + row_q_abs[:, None] * stride_os + hq_idx[:, None] * stride_oh + offs_d[None, :],
        out_bf16,
        mask=row_valid[:, None],
    )
    if WRITE_LSE:
        lse_nat = (m_i + tl.math.log2(tl.maximum(l_i, 1e-38))) * _LN2
        tl.store(lse_ptr + row_q_abs * stride_ls + hq_idx, lse_nat, mask=row_valid)


@triton.jit
def _qwen35_sm90_paged_per_row_fwd_kernel(
    q_ptr, k_cache_ptr, v_cache_ptr, gate_ptr, out_ptr,
    block_table_ptr, req_indices_ptr, q_positions_ptr,
    stride_qs, stride_qh,
    stride_kb, stride_kp, stride_kh,
    stride_vb, stride_vp, stride_vh,
    stride_gs, stride_gh, stride_os, stride_oh, stride_bt,
    T, page_size, scale_log2,
    G: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D: tl.constexpr,
):
    """Per-token paged decode/arbitrary-order forward using identical ``m64n64k16`` WGMMA DAG."""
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
    offs_d = tl.arange(0, D).to(tl.int64)

    q_tile = tl.load(
        q_ptr + row * stride_qs + hq_idx[:, None] * stride_qh + offs_d[None, :],
        mask=row_valid[:, None],
        other=0.0,
    )

    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)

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

        k_tile = tl.load(
            k_h + phys_blk[:, None] * stride_kb + in_blk[:, None] * stride_kp + offs_d[None, :],
            mask=k_valid[:, None],
            other=0.0,
        )
        v_tile = tl.load(
            v_h + phys_blk[:, None] * stride_vb + in_blk[:, None] * stride_vp + offs_d[None, :],
            mask=k_valid[:, None],
            other=0.0,
        )

        scores = tl.dot(q_tile, tl.trans(k_tile)) * scale_log2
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
        l_i = tl.where(row_valid, l_i * alpha + tl.sum(p, axis=1), l_i)
        acc = tl.where(row_valid[:, None], tl.dot(p.to(tl.bfloat16), v_tile, acc * alpha[:, None]), acc)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    ungated_bf16 = (acc * inv_l[:, None]).to(tl.bfloat16)
    gate_tile = tl.load(
        gate_ptr + row * stride_gs + hq_idx[:, None] * stride_gh + offs_d[None, :],
        mask=row_valid[:, None],
        other=0.0,
    ).to(tl.float32)
    sig_bf16 = tl.sigmoid(gate_tile).to(tl.bfloat16)
    gated_bf16 = (ungated_bf16.to(tl.float32) * sig_bf16.to(tl.float32)).to(tl.bfloat16)
    tl.store(
        out_ptr + row * stride_os + hq_idx[:, None] * stride_oh + offs_d[None, :],
        gated_bf16,
        mask=row_valid[:, None],
    )


@triton.jit
def _qwen35_sm90_causal_bwd_dq_kernel(
    q_ptr, k_ptr, v_ptr, do_ptr, lse_log2_ptr, delta_ptr, dq_ptr,
    seq_start, seq_len, scale, scale_log2,
    stride_qs, stride_qh, stride_ks, stride_kh, stride_vs, stride_vh,
    stride_dos, stride_doh, stride_ls, stride_dqs, stride_dqh,
    G: tl.constexpr, BLOCK_Q: tl.constexpr, BLOCK_KV: tl.constexpr, D: tl.constexpr,
):
    qb = tl.program_id(0).to(tl.int64)
    hq = tl.program_id(1).to(tl.int64)
    hkv = hq // G
    q_local = qb * BLOCK_Q + tl.arange(0, BLOCK_Q).to(tl.int64)
    q_valid = q_local < seq_len
    q_abs = seq_start + tl.where(q_valid, q_local, 0)
    offs_d = tl.arange(0, D).to(tl.int64)

    q_tile = tl.load(q_ptr + q_abs[:, None] * stride_qs + hq * stride_qh + offs_d[None, :], mask=q_valid[:, None], other=0.0)
    do_tile = tl.load(do_ptr + q_abs[:, None] * stride_dos + hq * stride_doh + offs_d[None, :], mask=q_valid[:, None], other=0.0)
    lse_l2 = tl.load(lse_log2_ptr + q_abs * stride_ls + hq, mask=q_valid, other=0.0)
    delta = tl.load(delta_ptr + q_abs * stride_ls + hq, mask=q_valid, other=0.0)

    dq_acc = tl.zeros((BLOCK_Q, D), dtype=tl.float32)
    kv_end = tl.minimum((qb + 1) * BLOCK_Q, seq_len)
    offs_kv = tl.arange(0, BLOCK_KV).to(tl.int64)
    k_base = k_ptr + hkv * stride_kh
    v_base = v_ptr + hkv * stride_vh

    for k0 in range(0, kv_end, BLOCK_KV):
        k_local = k0 + offs_kv
        k_valid = k_local < seq_len
        k_abs = seq_start + tl.where(k_valid, k_local, 0)
        k_tile = tl.load(k_base + k_abs[:, None] * stride_ks + offs_d[None, :], mask=k_valid[:, None], other=0.0)
        v_tile = tl.load(v_base + k_abs[:, None] * stride_vs + offs_d[None, :], mask=k_valid[:, None], other=0.0)
        causal = q_valid[:, None] & k_valid[None, :] & (k_local[None, :] <= q_local[:, None])
        scores = tl.dot(q_tile, tl.trans(k_tile)) * scale_log2
        p = tl.where(causal, tl.math.exp2(scores - lse_l2[:, None]), 0.0)
        dp = tl.dot(do_tile, tl.trans(v_tile))
        ds = tl.where(causal, p * (dp - delta[:, None]) * scale, 0.0)
        dq_acc = tl.dot(ds.to(tl.bfloat16), k_tile, dq_acc)

    tl.store(
        dq_ptr + q_abs[:, None] * stride_dqs + hq * stride_dqh + offs_d[None, :],
        dq_acc.to(tl.bfloat16),
        mask=q_valid[:, None],
    )


@triton.jit
def _qwen35_sm90_causal_bwd_dkv_kernel(
    q_ptr, k_ptr, v_ptr, do_ptr, lse_log2_ptr, delta_ptr, dk_ptr, dv_ptr,
    seq_start, seq_len, scale, scale_log2,
    stride_qs, stride_qh, stride_ks, stride_kh, stride_vs, stride_vh,
    stride_dos, stride_doh, stride_ls, stride_dks, stride_dkh, stride_dvs, stride_dvh,
    G: tl.constexpr, BLOCK_KV: tl.constexpr, BLOCK_Q: tl.constexpr, D: tl.constexpr,
):
    kvb = tl.program_id(0).to(tl.int64)
    hkv = tl.program_id(1).to(tl.int64)
    k_local = kvb * BLOCK_KV + tl.arange(0, BLOCK_KV).to(tl.int64)
    k_valid = k_local < seq_len
    k_abs = seq_start + tl.where(k_valid, k_local, 0)
    offs_d = tl.arange(0, D).to(tl.int64)

    k_tile = tl.load(k_ptr + k_abs[:, None] * stride_ks + hkv * stride_kh + offs_d[None, :], mask=k_valid[:, None], other=0.0)
    v_tile = tl.load(v_ptr + k_abs[:, None] * stride_vs + hkv * stride_vh + offs_d[None, :], mask=k_valid[:, None], other=0.0)
    dk_acc = tl.zeros((BLOCK_KV, D), dtype=tl.float32)
    dv_acc = tl.zeros((BLOCK_KV, D), dtype=tl.float32)
    offs_q = tl.arange(0, BLOCK_Q).to(tl.int64)
    q_start = kvb * BLOCK_KV

    for q0 in range(q_start, seq_len, BLOCK_Q):
        q_local = q0 + offs_q
        q_valid = q_local < seq_len
        q_abs = seq_start + tl.where(q_valid, q_local, 0)
        causal_t = k_valid[:, None] & q_valid[None, :] & (k_local[:, None] <= q_local[None, :])
        for g_off in range(0, G):
            hq = hkv * G + g_off
            q_tile = tl.load(q_ptr + q_abs[:, None] * stride_qs + hq * stride_qh + offs_d[None, :], mask=q_valid[:, None], other=0.0)
            do_tile = tl.load(do_ptr + q_abs[:, None] * stride_dos + hq * stride_doh + offs_d[None, :], mask=q_valid[:, None], other=0.0)
            lse_l2 = tl.load(lse_log2_ptr + q_abs * stride_ls + hq, mask=q_valid, other=0.0)
            delta = tl.load(delta_ptr + q_abs * stride_ls + hq, mask=q_valid, other=0.0)
            scores_t = tl.dot(k_tile, tl.trans(q_tile)) * scale_log2
            p_t = tl.where(causal_t, tl.math.exp2(scores_t - lse_l2[None, :]), 0.0)
            dp_t = tl.dot(v_tile, tl.trans(do_tile))
            ds_t = tl.where(causal_t, p_t * (dp_t - delta[None, :]) * scale, 0.0)
            dv_acc = tl.dot(p_t.to(tl.bfloat16), do_tile, dv_acc)
            dk_acc = tl.dot(ds_t.to(tl.bfloat16), q_tile, dk_acc)

    tl.store(dk_ptr + k_abs[:, None] * stride_dks + hkv * stride_dkh + offs_d[None, :], dk_acc.to(tl.bfloat16), mask=k_valid[:, None])
    tl.store(dv_ptr + k_abs[:, None] * stride_dvs + hkv * stride_dvh + offs_d[None, :], dv_acc.to(tl.bfloat16), mask=k_valid[:, None])


def _cu_tiles_for_varlen(
    cu_seqlens_q: torch.Tensor,
    seqused_q: torch.Tensor | None,
    q_per_cta: int,
) -> torch.Tensor:
    q_lens = seqused_q if seqused_q is not None else (cu_seqlens_q[1:] - cu_seqlens_q[:-1])
    tiles_per_req = (q_lens.to(torch.int32) + (q_per_cta - 1)) // q_per_cta
    return torch.cumsum(tiles_per_req, dim=0, dtype=torch.int32)


def sm90_qwen35_ragged_attention_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor,
    indptr: torch.Tensor,
    *,
    output: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,
    return_aux: bool = False,
    lengths: tuple[int, ...] | None = None,
):
    """Run SM90 0-ULP D=256 ragged causal gated attention (bitwise identical to paged)."""
    T, hq, d = query.shape
    hkv = key.shape[1]
    g = hq // hkv
    if g > 64:
        raise ValueError(f"SM90 Qwen3.5 attention requires G <= 64, got {g}")
    q_per_cta = max(1, 64 // g)
    dev = query.device
    out = torch.empty_like(query) if output is None else output
    lse_out = torch.empty((T, hq), dtype=torch.float32, device=dev) if lse is None else lse
    ungated = torch.empty_like(query) if return_aux else out
    B = int(indptr.shape[0]) - 1
    if T > 0 and B > 0:
        with torch.cuda.device(dev):
            cu_tiles = _cu_tiles_for_varlen(indptr, None, q_per_cta)
            max_tiles = (T + q_per_cta - 1) // q_per_cta + B
            _qwen35_sm90_causal_gated_fwd_kernel[(max_tiles, hkv)](
                query, key, value, gate, out, ungated, lse_out,
                indptr, cu_tiles, indptr, indptr, indptr,
                query.stride(0), query.stride(1),
                key.stride(0), 0, key.stride(1),
                value.stride(0), 0, value.stride(1),
                gate.stride(0), gate.stride(1),
                out.stride(0), out.stride(1),
                ungated.stride(0), ungated.stride(1),
                lse_out.stride(0), 0,
                B, 1, (d ** -0.5) * _LOG2E,
                IS_PAGED=False, HAS_SEQUSED_Q=False, HAS_GATE=True,
                HAS_UNGATED=return_aux, WRITE_LSE=True,
                G=g, Q_PER_CTA=q_per_cta, BLOCK_M=64, BLOCK_N=64, D=d,
                num_warps=8, num_stages=2,
            )
    if return_aux:
        if lengths is not None:
            max_len = max((int(ln) for ln in lengths), default=0)
        else:
            starts = indptr.cpu().tolist()  # host-sync-ok: optional return_aux max_len fallback when lengths omitted
            max_len = max((b - a for a, b in zip(starts, starts[1:])), default=0)
        return out, lse_out, ungated, max_len
    return out, lse_out


def sm90_qwen35_varlen_paged_forward(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seqused_k: torch.Tensor,
    page_table: torch.Tensor,
    *,
    output: torch.Tensor,
    lse: torch.Tensor,
    gate: torch.Tensor | None = None,
    ungated: torch.Tensor | None = None,
    seqused_q: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-D2H-sync CUDA-Graph-safe SM90 varlen+paged D=256 forward (0-ULP vs ragged)."""
    T, hq, d = q.shape
    page_size = int(k_cache.shape[1])
    hkv = int(k_cache.shape[2])
    g = hq // hkv
    if g > 64:
        raise ValueError(f"SM90 Qwen3.5 attention requires G <= 64, got {g}")
    q_per_cta = max(1, 64 // g)
    B = int(cu_seqlens_q.shape[0]) - 1
    if T > 0 and B > 0:
        with torch.cuda.device(q.device):
            cu_tiles = _cu_tiles_for_varlen(cu_seqlens_q, seqused_q, q_per_cta)
            max_tiles = (T + q_per_cta - 1) // q_per_cta + B
            gate_arg = q if gate is None else gate
            ung_arg = output if ungated is None else ungated
            seq_q_arg = cu_seqlens_q if seqused_q is None else seqused_q
            _qwen35_sm90_causal_gated_fwd_kernel[(max_tiles, hkv)](
                q, k_cache, v_cache, gate_arg, output, ung_arg, lse,
                cu_seqlens_q, cu_tiles, seq_q_arg, seqused_k, page_table,
                q.stride(0), q.stride(1),
                k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
                v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
                gate_arg.stride(0), gate_arg.stride(1),
                output.stride(0), output.stride(1),
                ung_arg.stride(0), ung_arg.stride(1),
                lse.stride(0), page_table.stride(0),
                B, page_size, (d ** -0.5) * _LOG2E,
                IS_PAGED=True, HAS_SEQUSED_Q=seqused_q is not None,
                HAS_GATE=gate is not None, HAS_UNGATED=ungated is not None,
                WRITE_LSE=True,
                G=g, Q_PER_CTA=q_per_cta, BLOCK_M=64, BLOCK_N=64, D=d,
                num_warps=8, num_stages=2,
            )
    return output, lse


def sm90_qwen35_paged_attention_forward(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    gate: torch.Tensor,
    block_table: torch.Tensor,
    req_indices: torch.Tensor,
    q_positions: torch.Tensor,
    *,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run SM90 0-ULP D=256 per-token paged causal gated attention (0-ULP vs ragged)."""
    T, hq, d = query.shape
    page_size = int(key_cache.shape[1])
    hkv = int(key_cache.shape[2])
    g = hq // hkv
    if g > 64:
        raise ValueError(f"SM90 Qwen3.5 attention requires G <= 64, got {g}")
    out = torch.empty_like(query) if output is None else output
    if T > 0:
        with torch.cuda.device(query.device):
            _qwen35_sm90_paged_per_row_fwd_kernel[(T, hkv)](
                query, key_cache, value_cache, gate, out,
                block_table, req_indices, q_positions,
                query.stride(0), query.stride(1),
                key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
                value_cache.stride(0), value_cache.stride(1), value_cache.stride(2),
                gate.stride(0), gate.stride(1), out.stride(0), out.stride(1),
                block_table.stride(0),
                T, page_size, (d ** -0.5) * _LOG2E,
                G=g, BLOCK_M=64,
                BLOCK_N=64, D=d, num_warps=8, num_stages=2,
            )
    return out


def sm90_qwen35_causal_attention_backward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    ungated: torch.Tensor,
    grad_attention: torch.Tensor,
    lse: torch.Tensor,
    indptr: torch.Tensor,
    *,
    softmax_scale: float = 1.0 / 16.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-Triton Hopper WGMMA D=256 ragged causal FlashAttention backward."""
    T, hq, d = q.shape
    hkv = k.shape[1]
    g = hq // hkv
    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    if T == 0:
        return dq, dk, dv
    delta = (ungated.float() * grad_attention.float()).sum(dim=-1).contiguous()
    lse_log2 = (lse.float() * _LOG2E).contiguous()
    scale_log2 = float(softmax_scale) * _LOG2E
    starts = indptr.cpu().tolist()
    with torch.cuda.device(q.device):
        for s0, s1 in zip(starts, starts[1:]):
            slen = int(s1) - int(s0)
            if slen <= 0:
                continue
            _qwen35_sm90_causal_bwd_dq_kernel[(triton.cdiv(slen, 64), hq)](
                q, k, v, grad_attention, lse_log2, delta, dq,
                int(s0), slen, float(softmax_scale), scale_log2,
                q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1),
                grad_attention.stride(0), grad_attention.stride(1), lse_log2.stride(0),
                dq.stride(0), dq.stride(1),
                G=g, BLOCK_Q=64, BLOCK_KV=64, D=d, num_warps=8, num_stages=2,
            )
            _qwen35_sm90_causal_bwd_dkv_kernel[(triton.cdiv(slen, 64), hkv)](
                q, k, v, grad_attention, lse_log2, delta, dk, dv,
                int(s0), slen, float(softmax_scale), scale_log2,
                q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1),
                grad_attention.stride(0), grad_attention.stride(1), lse_log2.stride(0),
                dk.stride(0), dk.stride(1), dv.stride(0), dv.stride(1),
                G=g, BLOCK_KV=64, BLOCK_Q=32, D=d, num_warps=8, num_stages=2,
            )
    return dq, dk, dv


def qwen35_ragged_attention_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor,
    indptr: torch.Tensor,
    *,
    return_aux: bool = False,
    lengths: tuple[int, ...] | None = None,
    region_size: int | None = None,
):
    """L3 convention-routed SM90 ragged causal gated attention adapter."""
    del region_size
    from .attention import _attention_inputs

    _attention_inputs(query, key, value, gate)
    return sm90_qwen35_ragged_attention_forward(
        query, key, value, gate, indptr, return_aux=return_aux, lengths=lengths
    )


def qwen35_varlen_paged_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seqused_k: torch.Tensor,
    page_table: torch.Tensor,
    *,
    output: torch.Tensor,
    lse: torch.Tensor,
    gate: torch.Tensor | None = None,
    ungated: torch.Tensor | None = None,
    seqused_q: torch.Tensor | None = None,
    region_size: int | None = None,
    config: Any = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """L3 convention-routed SM90 varlen+paged gated attention adapter."""
    del region_size, config
    return sm90_qwen35_varlen_paged_forward(
        q,
        k,
        v,
        cu_seqlens_q,
        seqused_k,
        page_table,
        output=output,
        lse=lse,
        gate=gate,
        ungated=ungated,
        seqused_q=seqused_q,
    )


def qwen35_paged_decode_forward(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    gate: torch.Tensor | None,
    output: torch.Tensor,
    lse: torch.Tensor,
    page_table: torch.Tensor,
    seqused_k: torch.Tensor | None,
    *,
    capacity: int,
    region: int,
    workspace: torch.Tensor | None = None,
    seqused_q: torch.Tensor | None = None,
    **_kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """L3 convention-routed SM90 paged decode adapter."""
    del capacity, region, workspace
    if seqused_k is None:
        raise ValueError("SM90 Qwen3.5 paged decode requires seqused_k")
    batch = int(q.shape[0])
    q_len = int(q.shape[1]) if q.ndim == 4 else 1
    cu_q = torch.arange(0, (batch + 1) * q_len, q_len, dtype=torch.int32, device=q.device)
    q_3d = q.view(batch * q_len, int(q.shape[-2]), int(q.shape[-1]))
    out_3d = output.view(batch * q_len, int(output.shape[-2]), int(output.shape[-1]))
    g_3d = None if gate is None else gate.view(batch * q_len, int(gate.shape[-2]), int(gate.shape[-1]))
    lse_2d = lse.view(batch * q_len, int(lse.shape[-1]))
    return sm90_qwen35_varlen_paged_forward(
        q_3d,
        k_cache,
        v_cache,
        cu_q,
        seqused_k,
        page_table,
        output=out_3d,
        lse=lse_2d,
        gate=g_3d,
        seqused_q=seqused_q,
    )


def qwen35_ragged_attention_backward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float = 1.0 / 16.0,
    causal: bool = True,
    softcap: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """L3 convention-routed SM90 ragged causal attention backward adapter."""
    del cu_seqlens_k, max_seqlen_q, max_seqlen_k
    if not causal or softcap != 0.0:
        raise ValueError(
            f"SM90 Qwen3.5 ragged attention backward requires causal=True, softcap=0.0 "
            f"(got causal={causal}, softcap={softcap})"
        )
    # L3/HF contract passes heads-first LSE [H, T]; SM90 backward consumes [T, H].
    lse_th = lse.transpose(0, 1).contiguous()
    return sm90_qwen35_causal_attention_backward(
        q,
        k,
        v,
        out,
        dout,
        lse_th,
        cu_seqlens_q,
        softmax_scale=softmax_scale,
    )


__all__ = [
    "qwen35_paged_decode_forward",
    "qwen35_ragged_attention_backward",
    "qwen35_ragged_attention_forward",
    "qwen35_varlen_paged_forward",
    "sm90_qwen35_causal_attention_backward",
    "sm90_qwen35_paged_attention_forward",
    "sm90_qwen35_ragged_attention_forward",
    "sm90_qwen35_varlen_paged_forward",
]
