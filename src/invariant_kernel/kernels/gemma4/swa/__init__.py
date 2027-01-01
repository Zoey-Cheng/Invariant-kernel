# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Gemma 4 sliding-window attention kernels and bind-once L3 architecture dispatch."""

from __future__ import annotations

from typing import Any

from ...common.arch_dispatch import ArchDispatcher


def _swa_contiguous_forward_sm90(
    q: Any,
    k: Any,
    v: Any,
    *,
    output: Any,
    lse: Any,
) -> Any:
    if int(q.numel()) == 0:
        return output, lse
    from .triton import gemma4_swa_contiguous_forward

    out, lse_out, _ = gemma4_swa_contiguous_forward(
        q.detach(),
        k.detach(),
        v.detach(),
        output=output,
        lse=lse,
    )
    return out, lse_out


def _swa_contiguous_forward_sm100(
    q: Any,
    k: Any,
    v: Any,
    *,
    output: Any,
    lse: Any,
) -> Any:
    from .fa4 import gemma4_swa_fa4_contiguous_forward

    return gemma4_swa_fa4_contiguous_forward(q, k, v, output=output, lse=lse)


def _swa_paged_forward_sm90(
    q: Any,
    k_cache: Any,
    v_cache: Any,
    *,
    query_start_loc: Any,
    seq_lens: Any,
    block_table: Any,
    max_query_len: int,
) -> tuple[Any, Any]:
    import torch

    if int(q.numel()) == 0 or int(max_query_len) <= 0 or int(seq_lens.shape[0]) <= 0:
        return (
            torch.empty_like(q),
            torch.empty((int(q.shape[0]), int(q.shape[1])), dtype=torch.float32, device=q.device),
        )
    from .triton import gemma4_swa_paged_forward

    resolved_max_kv = max(int(max_query_len), int(block_table.shape[1]) * 16)
    out, lse, _ = gemma4_swa_paged_forward(
        q.detach(),
        k_cache.detach(),
        v_cache.detach(),
        query_start_loc=query_start_loc,
        seq_lens=seq_lens,
        block_table=block_table,
        max_query_len=int(max_query_len),
        max_seq_len=resolved_max_kv,
    )
    return out, lse


def _swa_paged_forward_sm100(
    q: Any,
    k_cache: Any,
    v_cache: Any,
    *,
    query_start_loc: Any,
    seq_lens: Any,
    block_table: Any,
    max_query_len: int,
) -> tuple[Any, Any]:
    from .fa4 import gemma4_swa_fa4_paged_forward

    return gemma4_swa_fa4_paged_forward(
        q,
        k_cache,
        v_cache,
        query_start_loc=query_start_loc,
        seq_lens=seq_lens,
        block_table=block_table,
        max_query_len=int(max_query_len),
    )


_SWA_CONTIG_DISPATCH = ArchDispatcher(
    name="gemma4.swa.contiguous_forward",
    by_sm={
        90: _swa_contiguous_forward_sm90,
        100: _swa_contiguous_forward_sm100,
    },
)
_SWA_PAGED_DISPATCH = ArchDispatcher(
    name="gemma4.swa.paged_forward",
    by_sm={
        90: _swa_paged_forward_sm90,
        100: _swa_paged_forward_sm100,
    },
)


def gemma4_swa_contiguous_forward(
    q: Any,
    k: Any,
    v: Any,
    *,
    output: Any,
    lse: Any,
) -> Any:
    """Dispatch Gemma 4 SWA contiguous forward via L3 ``ArchDispatcher``."""
    if not getattr(q, "is_cuda", False):
        raise ValueError("Gemma 4 SWA contiguous attention requires CUDA tensors")
    impl = _SWA_CONTIG_DISPATCH.resolve(q.device)
    return impl(q, k, v, output=output, lse=lse)


def gemma4_swa_paged_forward(
    q: Any,
    k_cache: Any,
    v_cache: Any,
    *,
    query_start_loc: Any,
    seq_lens: Any,
    block_table: Any,
    max_query_len: int,
) -> tuple[Any, Any]:
    """Dispatch Gemma 4 SWA paged forward via L3 ``ArchDispatcher``."""
    if not getattr(q, "is_cuda", False):
        raise ValueError("Gemma 4 SWA paged attention requires CUDA tensors")
    impl = _SWA_PAGED_DISPATCH.resolve(q.device)
    return impl(
        q,
        k_cache,
        v_cache,
        query_start_loc=query_start_loc,
        seq_lens=seq_lens,
        block_table=block_table,
        max_query_len=max_query_len,
    )


__all__ = [
    "gemma4_swa_contiguous_forward",
    "gemma4_swa_paged_forward",
]
