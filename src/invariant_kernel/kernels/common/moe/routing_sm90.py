# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Hopper SM90 zero-sync Triton route sorting and routing device support."""

from __future__ import annotations

import torch
import triton

from ..arch import is_sm90
from .triton_sort import (
    _sm100_sort_v2_scan_cu,
    sm100_sort_v2_hist_kernel,
    sm100_sort_v2_scatter_kernel,
)


def is_sm90_routing_device(device: torch.device) -> bool:
    """Return True when ``device`` is a Hopper SM90 GPU eligible for Triton routing."""
    return is_sm90(device)


def try_ordered_topk_into(*_args, **_kwargs) -> bool:
    """Fallback convention stub (``routing.py`` dispatches SM90 via warp-bitonic CuTe)."""
    return False


def sort_routes_sm90(
    ids: torch.Tensor,
    weights: torch.Tensor,
    num_local_experts: int,
    expert_offset: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-sync Triton counting sort building ``(cu, rows, inverse, sorted_scores)``."""
    dev = ids.device
    tokens, top_k = int(ids.shape[0]), int(ids.shape[1])
    total_slots = tokens * top_k
    if tokens == 0 or total_slots == 0:
        return (
            torch.zeros((num_local_experts + 1,), dtype=torch.int32, device=dev),
            torch.empty((0,), dtype=torch.int32, device=dev),
            torch.empty((0,), dtype=torch.int32, device=dev),
            torch.empty((0,), dtype=torch.float32, device=dev),
        )
    ids_2d = (
        ids.to(torch.int32).contiguous()
        if (ids.dtype != torch.int32 or not ids.is_contiguous())
        else ids
    )
    weights_2d = (
        weights.to(torch.float32).contiguous()
        if (weights.dtype != torch.float32 or not weights.is_contiguous())
        else weights
    )
    if num_local_experts <= 512 and top_k <= 1024:
        e_bins = max(4, triton.next_power_of_2(num_local_experts + 1))
        e_pow2 = max(2, triton.next_power_of_2(num_local_experts))
        k_pow2 = max(1, triton.next_power_of_2(top_k))
        tokens_per_block = max(1, min(128, 1024 // k_pow2))
        n_tiles = triton.cdiv(tokens, tokens_per_block)
        tile_counts = torch.empty((n_tiles, num_local_experts), dtype=torch.int32, device=dev)
        cu = torch.empty((num_local_experts + 1,), dtype=torch.int32, device=dev)
        rows = torch.empty((total_slots,), dtype=torch.int32, device=dev)
        inverse = torch.empty((total_slots,), dtype=torch.int32, device=dev)
        sorted_scores = torch.empty((total_slots,), dtype=torch.float32, device=dev)
        with torch.cuda.device(dev):
            sm100_sort_v2_hist_kernel[(n_tiles,)](
                ids_2d,
                tile_counts,
                tokens,
                num_local_experts,
                tokens_per_block,
                k_pow2,
                top_k,
                e_bins,
                EXPERT_OFFSET=expert_offset,
            )
            _sm100_sort_v2_scan_cu(tile_counts, cu, n_tiles, num_local_experts, e_pow2)
            sm100_sort_v2_scatter_kernel[(n_tiles,)](
                ids_2d,
                weights_2d,
                tile_counts,
                cu,
                rows,
                rows,
                inverse,
                sorted_scores,
                tokens,
                num_local_experts,
                k_pow2,
                top_k,
                tokens_per_block,
                EXPERT_OFFSET=expert_offset,
                STORE_ORDER=False,
                STORE_SCORES=True,
            )
        return cu, rows, inverse, sorted_scores

    flat_ids = ids_2d.reshape(-1)
    flat_w = weights_2d.reshape(-1)
    local_ids = flat_ids - int(expert_offset)
    valid = (flat_ids >= 0) & (local_ids >= 0) & (local_ids < num_local_experts)
    sort_keys = torch.where(valid, local_ids, num_local_experts)
    order = torch.argsort(sort_keys, stable=True)
    valid_count = int(valid.sum().item())
    valid_order = order[:valid_count]
    sorted_e = local_ids.index_select(0, valid_order)
    counts = torch.bincount(sorted_e, minlength=num_local_experts).to(torch.int32)
    cu = torch.zeros((num_local_experts + 1,), dtype=torch.int32, device=dev)
    cu[1:] = counts.cumsum(0, dtype=torch.int32)
    rows = (valid_order // top_k).to(torch.int32)
    sorted_scores = flat_w.index_select(0, valid_order)
    inverse = torch.full((total_slots,), -1, dtype=torch.int32, device=dev)
    if valid_count > 0:
        inverse.scatter_(0, valid_order, torch.arange(valid_count, dtype=torch.int32, device=dev))
    return cu, rows, inverse, sorted_scores


__all__ = [
    "is_sm90_routing_device",
    "sort_routes_sm90",
    "try_ordered_topk_into",
]
