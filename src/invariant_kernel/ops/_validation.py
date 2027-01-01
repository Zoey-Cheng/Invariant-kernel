# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared SM100 device and 16-byte BF16 alignment guards for `invariant_kernel.ops`."""

from __future__ import annotations

import torch

from invariant_kernel.kernels.common.arch import (
    UnsupportedArchitectureError,
    active_sm,
    blackwell_sms,
    is_sm100,
    is_supported_sm,
    registered_sms,
)


def _require_cuda_tensor(tensor: torch.Tensor, op_name: str) -> None:
    """Validate that ``tensor`` is a CUDA ``torch.Tensor``; let L3 dispatchers enforce SM support."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{op_name} expected torch.Tensor, got {type(tensor).__name__}")
    if not tensor.is_cuda:
        raise RuntimeError(f"{op_name} requires CUDA tensors, got device={tensor.device}")


def _require_supported_cuda(tensor: torch.Tensor, op_name: str) -> None:
    """Validate that ``tensor`` is a CUDA ``torch.Tensor`` on any registered ``ArchProfile`` SM."""
    _require_cuda_tensor(tensor, op_name)
    if not is_supported_sm(tensor.device):
        raise UnsupportedArchitectureError(
            f"{op_name} requires a supported CUDA architecture, got device={tensor.device}",
            current_sm=active_sm(tensor.device),
            supported_sms=tuple(sorted(registered_sms())),
        )


def _require_sm100_cuda(tensor: torch.Tensor, op_name: str) -> None:
    """Validate that ``tensor`` is a ``torch.Tensor`` on an NVIDIA Blackwell (B200/GB300, SM100/SM103) CUDA device."""
    _require_cuda_tensor(tensor, op_name)
    if not is_sm100(tensor.device):
        raise UnsupportedArchitectureError(
            f"{op_name} requires NVIDIA Blackwell B200/GB300 (SM100/SM103) CUDA tensors, "
            f"got device={tensor.device}",
            current_sm=active_sm(tensor.device),
            supported_sms=tuple(sorted(blackwell_sms())),
        )


def _ensure_16b_aligned_bf16(tensor: torch.Tensor) -> torch.Tensor:
    """Return a contiguous ``torch.bfloat16`` tensor whose base pointer is 16-byte aligned."""
    contig = (
        tensor
        if (tensor.dtype is torch.bfloat16 and tensor.is_contiguous())
        else tensor.to(torch.bfloat16).contiguous()
    )
    if (contig.data_ptr() % 16) != 0:
        contig = contig.clone()
    return contig


__all__ = [
    "_ensure_16b_aligned_bf16",
    "_require_cuda_tensor",
    "_require_sm100_cuda",
    "_require_supported_cuda",
]
