# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared Triton inline-PTX math primitives (single source of truth).

Centralizes bit-exact ``tl.inline_asm_elementwise`` helpers used across Triton
kernels (attention, prologue, AttnRes, vision, FP8 MoE backward) so every model
family shares the exact same PTX instruction encodings without duplication.
"""

from __future__ import annotations

import threading
from typing import Any

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only without Triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def tl_ex2_ftz(x):
        """Approximate base-2 exponential with flush-to-zero (``ex2.approx.ftz.f32``)."""
        return tl.inline_asm_elementwise(
            "ex2.approx.ftz.f32 $0, $1;",
            "=f,f",
            [x],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def tl_ex2_noftz(x):
        """Approximate base-2 exponential without flush-to-zero (``ex2.approx.f32``)."""
        return tl.inline_asm_elementwise(
            "ex2.approx.f32 $0, $1;",
            "=f,f",
            [x],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def tl_lg2_ftz(x):
        """Approximate base-2 logarithm with flush-to-zero (``lg2.approx.ftz.f32``)."""
        return tl.inline_asm_elementwise(
            "lg2.approx.ftz.f32 $0, $1;",
            "=f,f",
            [x],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def tl_rcp_approx(x):
        """Approximate FP32 reciprocal (``rcp.approx.f32``)."""
        return tl.inline_asm_elementwise(
            "rcp.approx.f32 $0, $1;",
            "=f,f",
            [x],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def tl_rcp_approx_ftz(x):
        """Approximate FP32 reciprocal with flush-to-zero (``rcp.approx.ftz.f32``)."""
        return tl.inline_asm_elementwise(
            "rcp.approx.ftz.f32 $0, $1;",
            "=f,f",
            [x],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def tl_mul_rn(a, b):
        """Exact IEEE-754 RN FP32 multiply (``mul.rn.f32``) preventing FMA fusion."""
        return tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            [a, b],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def tl_fma_rn(a, b, c):
        """Exact IEEE-754 RN FP32 fused multiply-add (``fma.rn.f32``)."""
        return tl.inline_asm_elementwise(
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            [a, b, c],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def tl_rsqrt_approx(x):
        """Non-FTZ approximate FP32 inverse square root (``rsqrt.approx.f32``)."""
        return tl.inline_asm_elementwise(
            "rsqrt.approx.f32 $0, $1;",
            "=f,f",
            [x],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def tl_tanh_approx(x):
        """Approximate FP32 hyperbolic tangent (``tanh.approx.f32``)."""
        return tl.inline_asm_elementwise(
            "tanh.approx.f32 $0, $1;",
            "=f,f",
            [x],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def tl_nv_logf(x):
        """Exact PTX ``logf`` bitwise-identical to ``cute_ptx_math.nv_logf`` (zero libdevice)."""
        return tl.inline_asm_elementwise(
            """{
                .reg .pred p<4>;
                .reg .b32 r<26>;
                mov.b32 r0, $1;
                setp.lt.f32 p0, r0, 0f00800000;
                mul.f32 r1, r0, 0f4B000000;
                selp.f32 r2, r1, r0, p0;
                selp.f32 r3, 0fC1B80000, 0f00000000, p0;
                add.s32 r4, r2, -1059760811;
                and.b32 r5, r4, -8388608;
                sub.s32 r6, r2, r5;
                cvt.rn.f32.s32 r7, r5;
                fma.rn.ftz.f32 r8, r7, 0f34000000, r3;
                add.f32 r9, r6, 0fBF800000;
                fma.rn.ftz.f32 r10, 0fBE055027, r9, 0f3E1039F6;
                fma.rn.ftz.f32 r11, r10, r9, 0fBDF8CDCC;
                fma.rn.ftz.f32 r12, r11, r9, 0f3E0F2955;
                fma.rn.ftz.f32 r13, r12, r9, 0fBE2AD8B9;
                fma.rn.ftz.f32 r14, r13, r9, 0f3E4CED0B;
                fma.rn.ftz.f32 r15, r14, r9, 0fBE7FFF22;
                fma.rn.ftz.f32 r16, r15, r9, 0f3EAAAA78;
                fma.rn.ftz.f32 r17, r16, r9, 0fBF000000;
                mul.f32 r18, r9, r17;
                fma.rn.ftz.f32 r19, r18, r9, r9;
                fma.rn.ftz.f32 r20, r8, 0f3F317218, r19;
                setp.gt.u32 p1, r2, 2139095039;
                fma.rn.ftz.f32 r21, r2, 0f7F800000, 0f7F800000;
                selp.f32 r22, r21, r20, p1;
                setp.eq.f32 p2, r2, 0f00000000;
                selp.f32 $0, 0fFF800000, r22, p2;
            }""",
            "=f,f",
            [x],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def tl_cvt_bf16_round(x):
        """Force IEEE-754 RN BF16 rounding (``cvt.rn.bf16.f32``) returning FP32."""
        rounded = tl.inline_asm_elementwise(
            "cvt.rn.bf16.f32 $0, $1;",
            "=h,f",
            [x],
            dtype=tl.bfloat16,
            is_pure=True,
            pack=1,
        )
        return rounded.to(tl.float32)


_SM103_PTX_PROBE_LOCK = threading.Lock()
_SM103_PTX_MODE_CACHE: dict[tuple[str, int, int, str], str] = {}
_SM103_4ELEM_SUM_PROBE_KERNEL: Any = None
_SM103_INV_RMS_PROBE_KERNEL: Any = None


def _classify_triton_4elem_sum_ptx(ptx: str) -> str:
    """Classify Triton's 4-elem/thread ``tl.sum`` PTX before warp butterfly shuffles."""
    shfl_idx = ptx.find("shfl.sync.bfly")
    if shfl_idx < 0:
        return "triton"
    pre = ptx[:shfl_idx]
    if "add.f32x2" in pre or "add.rn.f32x2" in pre:
        return "f32x2"
    if "add.f32" in pre or "add.rn.f32" in pre:
        return "scalar"
    return "triton"


def _classify_triton_inv_rms_ptx(ptx: str) -> str:
    """Classify Triton-compiled 1-warp 256-elem inv_rms PTX into 'f32x2', 'scalar', or 'triton'."""
    if "rsqrt.approx.ftz.f32" not in ptx:
        return "triton"
    if (
        "div.full.f32" in ptx
        and "fma.rn.f32x2" in ptx
        and "mul.f32x2" in ptx
        and "add.f32x2" in ptx
    ):
        return "f32x2"
    if "div.full.f32" not in ptx and "fma.rn.f32" in ptx and "f32x2" not in ptx:
        return "scalar"
    return "triton"


def _probe_sm103_triton_ptx_mode(
    device: Any,
    probe_name: str,
    warmup_ptx_fn: Any,
    classify_fn: Any,
) -> str:
    """Run a cached, host-only SM103 Triton `.warmup()` PTX probe (fail-closed -> 'triton')."""
    from .arch import _parse_device_arg, arch_bind_token, is_sm103

    if not is_sm103(device):
        return "scalar"
    is_cuda_target, idx = _parse_device_arg(device)
    if not is_cuda_target or not _HAS_TRITON:
        return "triton"
    try:
        import torch

        dev_idx = int(torch.cuda.current_device()) if idx is None else int(idx)
        cache_key = (probe_name, arch_bind_token(), dev_idx, str(getattr(triton, "__version__", "")))
        cached = _SM103_PTX_MODE_CACHE.get(cache_key)
        if cached is not None:
            return cached

        with _SM103_PTX_PROBE_LOCK:
            cached = _SM103_PTX_MODE_CACHE.get(cache_key)
            if cached is not None:
                return cached
            with torch.cuda.device(dev_idx):
                if torch.cuda.is_current_stream_capturing():
                    return "triton"
                ptx = warmup_ptx_fn(torch, dev_idx)
            mode = classify_fn(ptx)
            _SM103_PTX_MODE_CACHE[cache_key] = mode
            return mode
    except Exception:
        return "triton"


from .arch import _dynamo_constant as _arch_dynamo_constant


@_arch_dynamo_constant
def _resolve_4elem_sum_mode_const(is_cuda: bool, idx: int | None) -> str:
    dev_arg: Any = None if not is_cuda else (None if idx is None else f"cuda:{idx}")
    if not is_cuda:
        from .arch import is_sm103

        return "triton" if is_sm103("cpu") else "scalar"

    def _warmup(torch: Any, dev_idx: int) -> str:
        global _SM103_4ELEM_SUM_PROBE_KERNEL
        if _SM103_4ELEM_SUM_PROBE_KERNEL is None:

            @triton.jit
            def _probe_4elem_sum(x_ptr, out_ptr):
                offs = tl.arange(0, 128)
                x = tl.load(x_ptr + offs).to(tl.float32)
                tl.store(out_ptr, tl.sum(x, axis=0))

            _SM103_4ELEM_SUM_PROBE_KERNEL = _probe_4elem_sum

        if hasattr(triton, "MockTensor"):
            x_sig = triton.MockTensor(torch.float32)
            o_sig = triton.MockTensor(torch.float32)
        else:
            x_sig = torch.empty((128,), dtype=torch.float32, device=f"cuda:{dev_idx}")
            o_sig = torch.empty((1,), dtype=torch.float32, device=f"cuda:{dev_idx}")
        compiled = _SM103_4ELEM_SUM_PROBE_KERNEL.warmup(x_sig, o_sig, grid=(1,), num_warps=1)
        return compiled.asm.get("ptx", "") if hasattr(compiled, "asm") else ""

    return _probe_sm103_triton_ptx_mode(
        dev_arg, "4elem_sum", _warmup, _classify_triton_4elem_sum_ptx
    )


def resolve_sm103_triton_4elem_sum_mode(device: Any = None) -> str:
    """Resolve SM103 Triton 4-elem/thread ``tl.sum`` reduction order via host-only PTX probe."""
    from .arch import _parse_device_arg

    is_cuda, idx = _parse_device_arg(device)
    return _resolve_4elem_sum_mode_const(is_cuda, idx)


@_arch_dynamo_constant
def _resolve_inv_rms_mode_const(is_cuda: bool, idx: int | None) -> str:
    dev_arg: Any = None if not is_cuda else (None if idx is None else f"cuda:{idx}")
    if not is_cuda:
        from .arch import is_sm103

        return "triton" if is_sm103("cpu") else "scalar"

    def _warmup(torch: Any, dev_idx: int) -> str:
        global _SM103_INV_RMS_PROBE_KERNEL
        if _SM103_INV_RMS_PROBE_KERNEL is None:

            @triton.jit
            def _probe_inv_rms(x_ptr, out_ptr, eps: tl.constexpr, HEAD_DIM: tl.constexpr) -> None:
                offs = tl.arange(0, HEAD_DIM)
                x = tl.load(x_ptr + offs).to(tl.float32)
                tl.store(out_ptr, tl.rsqrt(tl.sum(x * x, axis=0) / HEAD_DIM + eps))

            _SM103_INV_RMS_PROBE_KERNEL = _probe_inv_rms

        if hasattr(triton, "MockTensor"):
            x_sig = triton.MockTensor(torch.bfloat16)
            o_sig = triton.MockTensor(torch.float32)
        else:
            x_sig = torch.empty((256,), dtype=torch.bfloat16, device=f"cuda:{dev_idx}")
            o_sig = torch.empty((1,), dtype=torch.float32, device=f"cuda:{dev_idx}")
        compiled = _SM103_INV_RMS_PROBE_KERNEL.warmup(
            x_sig, o_sig, eps=1e-6, HEAD_DIM=256, grid=(1,), num_warps=1
        )
        return compiled.asm.get("ptx", "") if hasattr(compiled, "asm") else ""

    return _probe_sm103_triton_ptx_mode(
        dev_arg, "inv_rms_256", _warmup, _classify_triton_inv_rms_ptx
    )


def resolve_sm103_triton_inv_rms_mode(device: Any = None) -> str:
    """Resolve SM103 Triton 256-elem 1-warp inv_rms lowering via host-only PTX probe."""
    from .arch import _parse_device_arg

    is_cuda, idx = _parse_device_arg(device)
    return _resolve_inv_rms_mode_const(is_cuda, idx)


__all__ = [
    "_classify_triton_inv_rms_ptx",
    "resolve_sm103_triton_4elem_sum_mode",
    "resolve_sm103_triton_inv_rms_mode",
    "tl_cvt_bf16_round",
    "tl_ex2_ftz",
    "tl_ex2_noftz",
    "tl_fma_rn",
    "tl_lg2_ftz",
    "tl_mul_rn",
    "tl_nv_logf",
    "tl_rcp_approx",
    "tl_rcp_approx_ftz",
    "tl_rsqrt_approx",
    "tl_tanh_approx",
]
