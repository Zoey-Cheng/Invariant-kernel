# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Gemma 4 global attention kernels and bind-once L3 architecture dispatch."""

from __future__ import annotations

from typing import Any

from ...common.arch_dispatch import ArchDispatcher

def _gemma4_varlen_forward_sm100(
    q: Any,
    k: Any,
    v: Any,
    cu_seqlens_q: Any,
    cu_seqlens_k: Any,
    *,
    output: Any,
    lse: Any,
    region_size: int | None = None,
    config: Any = None,
) -> tuple[Any, Any]:
    from .fa4.runtime import Config, run_varlen_contiguous_virtual

    if config is None and region_size is not None:
        config = Config(region_size=int(region_size))
    return run_varlen_contiguous_virtual(
        q, k, v, cu_seqlens_q, cu_seqlens_k, output=output, lse=lse, config=config
    )


def _gemma4_varlen_paged_forward_sm100(
    q: Any,
    k: Any,
    v: Any,
    cu_seqlens_q: Any,
    seqused_k: Any,
    page_table: Any,
    *,
    output: Any,
    lse: Any,
    seqused_q: Any = None,
    region_size: int | None = None,
    config: Any = None,
) -> tuple[Any, Any]:
    from .fa4.runtime import Config, run_varlen_paged_virtual

    if config is None and region_size is not None:
        config = Config(region_size=int(region_size))
    return run_varlen_paged_virtual(
        q, k, v, cu_seqlens_q, seqused_k, page_table,
        output=output, lse=lse, seqused_q=seqused_q, config=config,
    )


def _gemma4_d512_varlen_backward_sm100(
    q: Any,
    k: Any,
    v: Any,
    out: Any,
    lse: Any,
    do: Any,
    cu_seqlens_q: Any,
    cu_seqlens_k: Any,
    max_seqlen_q: int,
    max_seqlen_k: int,
    *,
    scale: float = 1.0,
) -> tuple[Any, Any, Any]:
    from . import bwd_sm100

    return bwd_sm100.gemma4_d512_backward_sm100_varlen(
        q,
        k,
        v,
        out,
        lse,
        do,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        scale=scale,
    )


_GEMMA4_VARLEN_DISPATCH = ArchDispatcher.from_convention(
    "invariant_kernel.kernels.gemma4",
    "attention",
    "gemma4_d512_varlen_forward",
    name="gemma4.attention.varlen",
    by_sm={100: _gemma4_varlen_forward_sm100},
)
_GEMMA4_VARLEN_PAGED_DISPATCH = ArchDispatcher.from_convention(
    "invariant_kernel.kernels.gemma4",
    "attention",
    "gemma4_d512_varlen_paged_forward",
    name="gemma4.attention.varlen_paged",
    by_sm={100: _gemma4_varlen_paged_forward_sm100},
)
_GEMMA4_D512_BWD_DISPATCH = ArchDispatcher.from_convention(
    "invariant_kernel.kernels.gemma4.attention",
    "bwd",
    "gemma4_d512_varlen_backward",
    name="gemma4.attention.d512_backward",
    by_sm={100: _gemma4_d512_varlen_backward_sm100},
)


def gemma4_varlen_forward(
    q: Any,
    k: Any,
    v: Any,
    cu_seqlens_q: Any,
    cu_seqlens_k: Any,
    *,
    output: Any,
    lse: Any,
    region_size: int | None = None,
    config: Any = None,
) -> tuple[Any, Any]:
    if not getattr(q, "is_cuda", False):
        raise ValueError("Gemma 4 global varlen attention requires CUDA tensors")
    impl = _GEMMA4_VARLEN_DISPATCH.resolve(q.device)
    return impl(
        q, k, v, cu_seqlens_q, cu_seqlens_k,
        output=output, lse=lse, region_size=region_size, config=config,
    )


def gemma4_varlen_paged_forward(
    q: Any,
    k: Any,
    v: Any,
    cu_seqlens_q: Any,
    seqused_k: Any,
    page_table: Any,
    *,
    output: Any,
    lse: Any,
    seqused_q: Any = None,
    region_size: int | None = None,
    config: Any = None,
) -> tuple[Any, Any]:
    if not getattr(q, "is_cuda", False):
        raise ValueError("Gemma 4 global varlen paged attention requires CUDA tensors")
    impl = _GEMMA4_VARLEN_PAGED_DISPATCH.resolve(q.device)
    return impl(
        q, k, v, cu_seqlens_q, seqused_k, page_table,
        output=output, lse=lse, seqused_q=seqused_q, region_size=region_size, config=config,
    )


def gemma4_d512_varlen_backward(
    q: Any,
    k: Any,
    v: Any,
    out: Any,
    lse: Any,
    do: Any,
    cu_seqlens_q: Any,
    cu_seqlens_k: Any,
    max_seqlen_q: int,
    max_seqlen_k: int,
    *,
    scale: float = 1.0,
) -> tuple[Any, Any, Any]:
    if not getattr(q, "is_cuda", False):
        raise ValueError("Gemma 4 global varlen backward attention requires CUDA tensors")
    impl = _GEMMA4_D512_BWD_DISPATCH.resolve(q.device)
    return impl(
        q,
        k,
        v,
        out,
        lse,
        do,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        scale=scale,
    )


__all__ = [
    "gemma4_d512_varlen_backward",
    "gemma4_varlen_forward",
    "gemma4_varlen_paged_forward",
]
