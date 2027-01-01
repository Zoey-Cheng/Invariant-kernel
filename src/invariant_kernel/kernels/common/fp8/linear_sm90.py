# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Hopper SM90 FP8 W8A8 (FP32 block-scale) dense linear backend.

Lazily resolved via ``ArchDispatcher.from_convention`` from :mod:`.linear` so
Blackwell paths stay isolated from SM90 FP32-scale validation and dispatch.
"""

from __future__ import annotations

import torch

from .quant import fp8_quantize_act_1x128


def fp8_linear_prequant_body(
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    out: torch.Tensor,
    m: int,
    n: int,
    k: int,
) -> torch.Tensor:
    """Validate SM90 FP32-scale prequant inputs and execute DeepGEMM SM90 FP8 GEMM."""
    del m, n, k
    if x_fp8.dtype is not torch.float8_e4m3fn or x_scale.dtype is not torch.float32:
        raise ValueError(
            f"SM90 prequant_x expects (float8_e4m3fn, torch.float32), "
            f"got ({x_fp8.dtype}, {x_scale.dtype})"
        )
    from .linear import _call_fp8_gemm_nt, _get_fp8_deepgemm_ops

    fp8_gemm_nt, get_pdl, set_pdl = _get_fp8_deepgemm_ops()
    _call_fp8_gemm_nt(
        fp8_gemm_nt,
        get_pdl,
        set_pdl,
        x_fp8,
        x_scale,
        w_fp8,
        w_scale,
        out,
        False,
        disable_ue8m0_cast=True,
    )
    return out


def fp8_linear_forward_body(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    out: torch.Tensor,
    m: int,
    n: int,
    k: int,
    *,
    prequant_x: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Quantize activations with FP32 scales (unless prequant) and run DeepGEMM SM90."""
    if prequant_x is not None:
        x_fp8, x_scale = prequant_x
        if (
            x_fp8.shape != (m, k)
            or x_fp8.dtype is not torch.float8_e4m3fn
            or x_scale.dtype is not torch.float32
        ):
            raise ValueError(
                f"SM90 prequant_x mismatch: expected shape {(m, k)} "
                f"(float8_e4m3fn, float32), got {tuple(x_fp8.shape)} "
                f"({x_fp8.dtype}, {x_scale.dtype})"
            )
    else:
        x_fp8, x_scale = fp8_quantize_act_1x128(x, use_ue8m0=False, pack_ue8m0=False)
    return fp8_linear_prequant_body(x_fp8, x_scale, w_fp8, w_scale, out, m, n, k)


__all__ = [
    "fp8_linear_forward_body",
    "fp8_linear_prequant_body",
]
