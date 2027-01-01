# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Pinned FA4 forward for the frozen Gemma 4 BF16 vision tower."""

import torch

from ...common.arch import is_sm90


def _vision_attention_sm90(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, lengths: torch.Tensor
) -> torch.Tensor:
    """Deterministic per-frame noncausal scale-1 BF16 attention for SM90 (H20/H100).

    Slices each frame to its valid key length ``L`` before matmul so trailing
    batch padding (or NaN in padded slots) never perturbs reduction order or outputs.
    """
    b, h, s, d = query.shape
    out = torch.zeros((b, s, h, d), device=query.device, dtype=torch.bfloat16)
    qf = query.float()
    kf = key.float()
    vf = value.float()
    lens = lengths.detach().to(device="cpu").tolist()  # host-sync-ok: SM90 per-frame variable-length slice fallback
    for i, raw_len in enumerate(lens):
        valid_len = max(0, min(int(raw_len), s))
        if valid_len == 0:
            continue
        q_i = qf[i, :, :valid_len, :].contiguous()
        k_i = kf[i, :, :valid_len, :].contiguous()
        v_i = vf[i, :, :valid_len, :].contiguous()
        scores = torch.matmul(q_i, k_i.transpose(-1, -2))
        probs = torch.softmax(scores, dim=-1)
        out[i, :valid_len] = torch.matmul(probs, v_i).transpose(0, 1).to(torch.bfloat16)
    return out


def vision_attention_forward(query, key, value, lengths):
    """BHSD Q/K/V -> BSHD output; noncausal, scale 1, native 72-wide heads.

    A fixed single KV reduction avoids batch-dependent split/combine choices.
    This is forward-only: the vision tower must be frozen; the downstream
    projector retains its own autograd implementation.
    """
    if (query.ndim != 4 or query.shape != key.shape or key.shape != value.shape
            or query.shape[1] != 16 or query.shape[-1] != 72):
        raise ValueError("Gemma 4 vision FA4 requires matching [B,16,S,72] Q/K/V")
    if any(x.dtype != torch.bfloat16 or x.device != query.device or not x.is_cuda
           for x in (query, key, value)):
        raise ValueError("Gemma 4 vision FA4 requires CUDA BF16 Q/K/V")
    if torch.is_grad_enabled() and any(x.requires_grad for x in (query, key, value)):
        raise RuntimeError("Gemma 4 vision FA4 supports only a frozen vision tower")
    if (lengths.dtype != torch.int32 or lengths.shape != (query.shape[0],)
            or lengths.device != query.device):
        raise ValueError("Gemma 4 vision FA4 requires per-frame INT32 key lengths")
    if is_sm90(query.device):
        return _vision_attention_sm90(query, key, value, lengths)
    from flash_attn.cute.interface import _flash_attn_fwd
    output, _lse, *_ = _flash_attn_fwd(
        query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2),
        softmax_scale=1.0, causal=False, num_splits=1, pack_gqa=False,
        seqused_k=lengths, return_lse=True,
    )
    return output
