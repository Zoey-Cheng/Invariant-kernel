# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Pure-Triton BF16 sigmoid output gate shared by Qwen3.8 QSA across SM90/SM100/SM103."""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _qwen38_qsa_sigmoid_gate_fwd_kernel(
    ungated_ptr,
    gate_ptr,
    out_ptr,
    n_elements: tl.int64,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < n_elements
    u = tl.load(ungated_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(g).to(tl.bfloat16).to(tl.float32)
    tl.store(out_ptr + offs, (u * sig).to(tl.bfloat16), mask=mask)


def qwen38_qsa_apply_sigmoid_gate(
    ungated: torch.Tensor,
    gate: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Bandwidth-roof 128-bit vectorized BF16 ungated * sigmoid(gate) kernel."""
    if out is None:
        out = torch.empty_like(ungated)
    n_elem = ungated.numel()
    if n_elem == 0:
        return out
    block = 2048 if n_elem >= (1 << 20) else 1024
    num_warps = 8 if block == 2048 else 4
    grid = ((n_elem + block - 1) // block,)
    with torch.cuda.device(ungated.device):
        _qwen38_qsa_sigmoid_gate_fwd_kernel[grid](
            ungated,
            gate,
            out,
            n_elem,
            BLOCK=block,
            num_warps=num_warps,
        )
    return out


__all__ = ["qwen38_qsa_apply_sigmoid_gate"]
