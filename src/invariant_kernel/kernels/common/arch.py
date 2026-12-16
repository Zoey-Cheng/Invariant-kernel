# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Unified SM compute-capability query helper without import-time CUDA state."""

from __future__ import annotations

from typing import Any

SM90: tuple[int, int] = (9, 0)
SM100: tuple[int, int] = (10, 0)
SM103: tuple[int, int] = (10, 3)
BLACKWELL_SM100_FAMILY: frozenset[tuple[int, int]] = frozenset({SM100, SM103})

_SM_COUNTS: dict[int, int] = {}
_SM_CAPABILITIES: dict[int, tuple[Any, tuple[int, int]]] = {}
_TORCH_CUDA: Any = None
_TORCH_DEVICE_TYPE: type | None = None
_SM100_FAST_KEY: tuple[Any, Any, Any] | None = None
_SM100_FAST_CACHE: dict[int, bool] = {}


def sm_capability(device: Any = None) -> tuple[int, int]:
    """Return cached ``(major, minor)`` SM capability, or ``(0, 0)`` on CPU/unavailable CUDA."""
    global _TORCH_CUDA, _TORCH_DEVICE_TYPE
    import torch

    if _TORCH_CUDA is None:
        _TORCH_CUDA = torch.cuda
        _TORCH_DEVICE_TYPE = torch.device

    if isinstance(device, torch.Tensor):
        device = device.device
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return (0, 0)
        idx: int | None = device.index
        target: Any = device
    elif isinstance(device, str):
        dev = torch.device(device)
        if dev.type != "cuda":
            return (0, 0)
        idx = dev.index
        target = dev
    elif isinstance(device, int):
        idx = device
        target = device
    elif device is None:
        idx = None
        target = None
    else:
        return (0, 0)

    if not torch.cuda.is_available():
        return (0, 0)

    cap_fn = torch.cuda.get_device_capability
    is_real_cap_fn = (
        getattr(cap_fn, "__module__", None) == "torch.cuda"
        and getattr(cap_fn, "__name__", None) == "get_device_capability"
    )
    if idx is None and is_real_cap_fn:
        idx = int(torch.cuda.current_device())
        target = idx
    if idx is not None:
        cached = _SM_CAPABILITIES.get(idx)
        if cached is not None and cached[0] is cap_fn:
            return cached[1]
        major, minor = cap_fn(target)
        cap = (int(major), int(minor))
        _SM_CAPABILITIES[idx] = (cap_fn, cap)
        return cap
    major, minor = cap_fn(target)
    return (int(major), int(minor))


def sm_count(device: Any = None) -> int:
    """Return cached SM (multiprocessor) count for a CUDA device, or ``0`` on CPU/unavailable CUDA."""
    import torch

    if isinstance(device, torch.Tensor):
        device = device.device
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return 0
        idx: int | None = device.index
    elif isinstance(device, str):
        dev = torch.device(device)
        if dev.type != "cuda":
            return 0
        idx = dev.index
    elif isinstance(device, int):
        idx = device
    elif device is None:
        idx = None
    else:
        return 0

    if not torch.cuda.is_available():
        return 0
    if idx is None:
        idx = int(torch.cuda.current_device())
    count = _SM_COUNTS.get(idx)
    if count is None:
        count = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNTS[idx] = count
    return count


def is_sm100(device: Any = None) -> bool:
    """Return True iff ``device`` resolves to an SM100-family Blackwell GPU (B200 ``(10, 0)`` or GB300 ``(10, 3)``)."""
    global _SM100_FAST_KEY
    tc = _TORCH_CUDA
    if tc is not None and type(device) is _TORCH_DEVICE_TYPE:
        if device.type != "cuda":
            return False
        idx = device.index
        if idx is not None:
            key = (tc.get_device_capability, tc.is_available, sm_capability)
            if key == _SM100_FAST_KEY:
                cached = _SM100_FAST_CACHE.get(idx)
                if cached is not None:
                    return cached
            else:
                _SM100_FAST_KEY = key
                _SM100_FAST_CACHE.clear()
            ok = sm_capability(device) in BLACKWELL_SM100_FAMILY
            _SM100_FAST_CACHE[idx] = ok
            return ok
    return sm_capability(device) in BLACKWELL_SM100_FAMILY


def is_sm103(device: Any = None) -> bool:
    """Return True iff ``device`` resolves to an NVIDIA SM103 (GB300, ``(10, 3)``) GPU."""
    return sm_capability(device) == SM103


def cute_arch_tag(device: Any = None) -> str:
    """Return the active architecture-accelerated PTX/CuTe arch tag (e.g. ``sm_100a`` or ``sm_103a``)."""
    cap = sm_capability(device)
    if cap in BLACKWELL_SM100_FAMILY:
        return f"sm_{cap[0]}{cap[1]}a"
    return "sm_100a"


def cute_compile_options(
    base_options: str | None = None,
    device: Any = None,
) -> str:
    """Build CuTe DSL compile options with ``--gpu-arch <cute_arch_tag(device)>`` lazily at compile time."""
    arch = cute_arch_tag(device)
    if base_options is None:
        return f"--opt-level 3 --gpu-arch {arch} --enable-tvm-ffi"
    base = base_options.strip()
    return f"{base} --gpu-arch {arch}" if base else f"--gpu-arch {arch}"


def is_sm90(device: Any = None) -> bool:
    """Return True iff ``device`` resolves to an NVIDIA SM90 (H100/H800, ``(9, 0)``) GPU."""
    return sm_capability(device) == SM90


__all__ = [
    "BLACKWELL_SM100_FAMILY",
    "SM90",
    "SM100",
    "SM103",
    "cute_arch_tag",
    "cute_compile_options",
    "is_sm90",
    "is_sm100",
    "is_sm103",
    "sm_capability",
    "sm_count",
]
