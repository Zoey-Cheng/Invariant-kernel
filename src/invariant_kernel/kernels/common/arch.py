# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Level-1 hardware SM detection and process-scoped active platform cache.

Pure-Python and zero-CUDA at import time: probes NVML before ``torch.cuda``
initialization (fork-safe), caches SM/count/SKU per ``(pid, CUDA_VISIBLE_DEVICES,
device_slot)``, and auto-invalidates on fork, profile registration, or test monkeypatch.
"""

from __future__ import annotations

import ctypes
import importlib
import os
import sys
import threading
from typing import Any

from .arch_profiles import (
    ArchProfile,
    UnsupportedArchitectureError,
    discover_arch_profiles,
    fallback_chain,
    get_arch_profile,
    register_arch_profile,
    registered_sms,
    unregister_arch_profile,
)

SM90: tuple[int, int] = (9, 0)
SM100: tuple[int, int] = (10, 0)
SM103: tuple[int, int] = (10, 3)
BLACKWELL_SM100_FAMILY: frozenset[tuple[int, int]] = frozenset({SM100, SM103})
_BLACKWELL_SM100_FAMILY_SMS: frozenset[int] = frozenset({100, 103})
DEFAULT_BLACKWELL_SM_COUNT: int = 148
SUPPORTED_CUTE_DSL_VERSIONS: frozenset[str] = frozenset({"4.6.2", "4.7.1", "4.8.0"})

_ARCH_LOCK = threading.RLock()
_ARCH_EPOCH: int = 0
_LAST_ENV_SIG: tuple[Any, ...] | None = None
_TORCH_CUDA: Any = None
_TORCH_DEVICE_TYPE: type | None = None

_SM_CAPABILITIES: dict[int, tuple[Any, tuple[int, int]]] = {}
_SM_COUNTS: dict[int, tuple[Any, int]] = {}
_SKU_CACHE: dict[tuple[Any, ...], str] = {}
_ACTIVE_SM_CACHE: dict[int, int] = {}
_NVML_SM_CACHE: dict[tuple[str | None, int], int] = {}
_SM100_FAST_CACHE: dict[int, bool] = {}  # Retained for legacy test .clear() calls.


def _torch_cuda_state() -> tuple[Any, Any, Any, bool]:
    """Return ``(torch_mod, cap_fn, avail_fn, use_torch_capability)`` without importing torch."""
    global _TORCH_CUDA, _TORCH_DEVICE_TYPE
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return None, None, None, False
    cuda_mod = getattr(torch_mod, "cuda", None)
    if cuda_mod is None:
        return torch_mod, None, None, False
    if _TORCH_CUDA is None:
        _TORCH_CUDA = cuda_mod
        _TORCH_DEVICE_TYPE = getattr(torch_mod, "device", None)
    cap_fn = getattr(cuda_mod, "get_device_capability", None)
    avail_fn = getattr(cuda_mod, "is_available", None)
    is_real_cap = (
        getattr(cap_fn, "__module__", None) == "torch.cuda"
        and getattr(cap_fn, "__name__", None) == "get_device_capability"
    )
    is_real_avail = (
        getattr(avail_fn, "__module__", None) == "torch.cuda"
        and getattr(avail_fn, "__name__", None) == "is_available"
    )
    is_init_fn = getattr(cuda_mod, "is_initialized", None)
    use_torch = (not is_real_cap) or (not is_real_avail) or (callable(is_init_fn) and is_init_fn())
    return torch_mod, cap_fn, avail_fn, use_torch


def _is_explicit_non_cuda(device: Any) -> bool:
    """Return True if ``device`` explicitly names a non-CUDA device (zero torch import)."""
    if device is None or isinstance(device, int):
        return False
    if isinstance(device, str):
        return not device.strip().lower().startswith("cuda")
    if _TORCH_DEVICE_TYPE is not None and type(device) is _TORCH_DEVICE_TYPE:
        return device.type != "cuda"
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        if isinstance(device, torch_mod.Tensor):
            return device.device.type != "cuda"
        if isinstance(device, torch_mod.device):
            return device.type != "cuda"
    dev_type = getattr(device, "type", None)
    return isinstance(dev_type, str) and dev_type != "cuda"


def _device_cache_slot(device: Any) -> int:
    """Map a CUDA device argument to an integer cache slot (``-1`` for default/unspecified)."""
    if device is None:
        return -1
    if isinstance(device, int):
        return int(device)
    if isinstance(device, str):
        s = device.strip().lower()
        if ":" in s:
            try:
                return int(s.split(":", 1)[1])
            except ValueError:
                return -1
        return -1
    if _TORCH_DEVICE_TYPE is not None and type(device) is _TORCH_DEVICE_TYPE:
        return -1 if device.index is None else int(device.index)
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        if isinstance(device, torch_mod.Tensor):
            idx = device.device.index
            return -1 if idx is None else int(idx)
        if isinstance(device, torch_mod.device):
            return -1 if device.index is None else int(device.index)
    idx = getattr(device, "index", None)
    return int(idx) if isinstance(idx, int) else -1


def _effective_device_slot(device: Any) -> int:
    """Resolve cache slot; when CUDA is initialized, bind ``device=None`` to ``current_device()``."""
    slot = _device_cache_slot(device)
    if slot == -1:
        torch_mod = sys.modules.get("torch")
        cuda_mod = getattr(torch_mod, "cuda", None) if torch_mod is not None else None
        is_init_fn = getattr(cuda_mod, "is_initialized", None) if cuda_mod is not None else None
        if callable(is_init_fn) and is_init_fn():
            try:
                return int(cuda_mod.current_device())
            except Exception:
                return -1
    return slot


def _probe_cuda_sm_via_nvml(logical_index: int = 0) -> int:
    """Query CUDA compute capability via libnvidia-ml without initializing a CUDA context."""
    raw_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw_vis is not None:
        vis_str = raw_vis.strip()
        if not vis_str or vis_str in ("-1", "NoDevFiles"):
            return 0
        entries = [tok.strip() for tok in vis_str.split(",") if tok.strip()]
        if logical_index < 0 or logical_index >= len(entries):
            return 0
        target_token: str | None = entries[logical_index]
        if target_token in ("-1", "NoDevFiles"):
            return 0
    else:
        if logical_index < 0:
            return 0
        target_token = None

    cache_key = (raw_vis, logical_index)
    cached = _NVML_SM_CACHE.get(cache_key)
    if cached is not None:
        return cached

    try:
        nvml = ctypes.CDLL("libnvidia-ml.so.1")
    except OSError:
        return 0
    if nvml.nvmlInit_v2() != 0:
        return 0
    try:
        handle = ctypes.c_void_p()
        if target_token is None:
            rc = nvml.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(logical_index), ctypes.byref(handle))
        elif target_token.isdigit():
            rc = nvml.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(int(target_token)), ctypes.byref(handle))
        else:
            rc = nvml.nvmlDeviceGetHandleByUUID(target_token.encode("utf-8"), ctypes.byref(handle))
        if rc != 0:
            return 0
        major, minor = ctypes.c_int(0), ctypes.c_int(0)
        if nvml.nvmlDeviceGetCudaComputeCapability(handle, ctypes.byref(major), ctypes.byref(minor)) != 0:
            return 0
        sm = int(major.value) * 10 + int(minor.value)
        _NVML_SM_CACHE[cache_key] = sm
        return sm
    except Exception:
        return 0
    finally:
        try:
            nvml.nvmlShutdown()
        except Exception:
            pass


def probe_cuda_sm_no_init(device: Any = None) -> int:
    """Return active CUDA SM int (e.g. ``103``) or ``0`` without triggering ``torch.cuda._lazy_init()``."""
    if _is_explicit_non_cuda(device):
        return 0
    _, _, _, use_torch = _torch_cuda_state()
    if use_torch:
        try:
            cap = sm_capability(device)
        except Exception:
            return 0
        return int(cap[0]) * 10 + int(cap[1])
    slot = _device_cache_slot(device)
    return _probe_cuda_sm_via_nvml(0 if slot < 0 else slot)


def _resolve_cuda_device(device: Any, torch_mod: Any) -> tuple[bool, int | None, Any]:
    """Normalize ``device`` into ``(is_cuda_target, index_or_none, target_arg)``."""
    if isinstance(device, torch_mod.Tensor):
        device = device.device
    if isinstance(device, torch_mod.device):
        return (False, None, None) if device.type != "cuda" else (True, device.index, device)
    if isinstance(device, str):
        dev = torch_mod.device(device)
        return (False, None, None) if dev.type != "cuda" else (True, dev.index, dev)
    if isinstance(device, int):
        return (True, device, device)
    if device is None:
        return (True, None, None)
    return (False, None, None)


def sm_capability(device: Any = None) -> tuple[int, int]:
    """Return cached ``(major, minor)`` SM capability, or ``(0, 0)`` on CPU/unavailable CUDA."""
    global _TORCH_CUDA, _TORCH_DEVICE_TYPE
    import torch

    if _TORCH_CUDA is None:
        _TORCH_CUDA = torch.cuda
        _TORCH_DEVICE_TYPE = torch.device

    is_cuda_target, idx, target = _resolve_cuda_device(device, torch)
    if not is_cuda_target or not torch.cuda.is_available():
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


_ORIG_SM_CAPABILITY = sm_capability


def reset_active_arch() -> None:
    """Clear all process-level hardware/backend caches and bump the bind epoch."""
    global _ARCH_EPOCH, _LAST_ENV_SIG
    with _ARCH_LOCK:
        _LAST_ENV_SIG = None
        _ACTIVE_SM_CACHE.clear()
        _SKU_CACHE.clear()
        _SM_CAPABILITIES.clear()
        _SM_COUNTS.clear()
        _SM100_FAST_CACHE.clear()
        _NVML_SM_CACHE.clear()
        dispatch_mod = sys.modules.get("invariant_kernel.kernels.common.arch_dispatch")
        cache = getattr(dispatch_mod, "_BACKEND_CACHE", None) if dispatch_mod is not None else None
        if isinstance(cache, dict):
            cache.clear()
        _ARCH_EPOCH += 1


def arch_bind_token() -> int:
    """Return monotonic epoch for bind-once dispatchers; invalidates on fork/env/monkeypatch."""
    global _ARCH_EPOCH, _LAST_ENV_SIG
    _, cap_fn, avail_fn, _ = _torch_cuda_state()
    sig = (os.getpid(), os.environ.get("CUDA_VISIBLE_DEVICES"), cap_fn, avail_fn, sm_capability)
    if sig == _LAST_ENV_SIG:
        return _ARCH_EPOCH
    with _ARCH_LOCK:
        if sig != _LAST_ENV_SIG:
            _LAST_ENV_SIG = sig
            _ACTIVE_SM_CACHE.clear()
            _SKU_CACHE.clear()
            _SM_CAPABILITIES.clear()
            _SM_COUNTS.clear()
            _ARCH_EPOCH += 1
        return _ARCH_EPOCH


def active_sm(device: Any = None) -> int:
    """Return process-cached active CUDA SM int (e.g. ``100``, ``103``, ``90``) or ``0``.

    Lazy, fork-safe, and strictly zero-CUDA-init before ``torch.cuda.is_initialized()``.
    """
    if _is_explicit_non_cuda(device):
        return 0
    epoch = arch_bind_token()
    slot = _effective_device_slot(device)
    cached = _ACTIVE_SM_CACHE.get(slot)
    if cached is not None:
        return cached

    if sm_capability is not _ORIG_SM_CAPABILITY:
        cap = sm_capability(device)
        sm = int(cap[0]) * 10 + int(cap[1])
    else:
        sm = probe_cuda_sm_no_init(device)

    with _ARCH_LOCK:
        if epoch == _ARCH_EPOCH:
            _ACTIVE_SM_CACHE[slot] = sm
    return sm


def active_arch_profile(device: Any = None) -> ArchProfile | None:
    """Return the registered :class:`ArchProfile` for the active CUDA device, or ``None``."""
    sm = active_sm(device)
    return get_arch_profile(sm) if sm > 0 else None


def sm_count(device: Any = None) -> int:
    """Return process-cached SM count for a CUDA device, or ``0`` on CPU/unavailable CUDA."""
    if _is_explicit_non_cuda(device):
        return 0
    epoch = arch_bind_token()
    try:
        import torch
    except ModuleNotFoundError:
        return 0

    is_cuda_target, idx, _ = _resolve_cuda_device(device, torch)
    if not is_cuda_target or not torch.cuda.is_available():
        return 0
    if idx is None:
        idx = int(torch.cuda.current_device())
    props_fn = torch.cuda.get_device_properties
    cached = _SM_COUNTS.get(idx)
    if cached is not None and cached[0] is props_fn:
        return cached[1]
    count = int(props_fn(idx).multi_processor_count)
    with _ARCH_LOCK:
        if epoch == _ARCH_EPOCH:
            _SM_COUNTS[idx] = (props_fn, count)
    return count


def is_sm100(device: Any = None) -> bool:
    """Return True iff ``device`` resolves to an SM100-family Blackwell GPU (B200 or GB300)."""
    return active_sm(device) in _BLACKWELL_SM100_FAMILY_SMS


def is_sm103(device: Any = None) -> bool:
    """Return True iff ``device`` resolves to an NVIDIA SM103 (GB300, ``(10, 3)``) GPU."""
    return active_sm(device) == 103


def is_sm90(device: Any = None) -> bool:
    """Return True iff ``device`` resolves to an NVIDIA SM90 (H20/H100/H800, ``(9, 0)``) GPU."""
    return active_sm(device) == 90


def cute_arch_tag(device: Any = None) -> str:
    """Return the active architecture-accelerated PTX/CuTe arch tag (``sm_90a``/``sm_100a``/``sm_103a``/...)."""
    sm = active_sm(device)
    prof = get_arch_profile(sm) if sm > 0 else None
    if prof is not None:
        return prof.arch_tag
    return f"sm_{sm}a" if sm > 0 else "sm_100a"


def cute_compile_options(base_options: str | None = None, device: Any = None) -> str:
    """Build CuTe DSL compile options with ``--gpu-arch <cute_arch_tag(device)>`` lazily at compile time."""
    arch = cute_arch_tag(device)
    if base_options is None:
        return f"--opt-level 3 --gpu-arch {arch} --enable-tvm-ffi"
    base = base_options.strip()
    return f"{base} --gpu-arch {arch}" if base else f"--gpu-arch {arch}"


def _device_name_lower(device: Any = None) -> str:
    try:
        import torch

        is_cuda_target, idx, _ = _resolve_cuda_device(device, torch)
        if not is_cuda_target or not torch.cuda.is_available():
            return ""
        if idx is None:
            idx = int(torch.cuda.current_device())
        return str(torch.cuda.get_device_name(idx)).lower()
    except Exception:
        return ""


def gpu_profile(device: Any = None) -> str:
    """Return process-cached hardware SKU (``b200``/``gb300``/``h20``/``h100``/``h800``/``unknown``)."""
    sm = active_sm(device)
    if sm <= 0:
        return "unknown"
    epoch = arch_bind_token()
    torch_mod = sys.modules.get("torch")
    cuda_mod = getattr(torch_mod, "cuda", None) if torch_mod is not None else None
    key = (
        sm,
        _effective_device_slot(device),
        _device_name_lower,
        getattr(cuda_mod, "get_device_name", None),
        sm_count,
        getattr(cuda_mod, "get_device_properties", None),
    )
    cached = _SKU_CACHE.get(key)
    if cached is not None:
        return cached
    prof = get_arch_profile(sm)
    if prof is not None:
        sku = prof.sku_resolver(_device_name_lower(device), sm_count(device))
    elif sm == 90:
        name = _device_name_lower(device)
        sms = sm_count(device)
        if "h20" in name and "h200" not in name and 0 < sms <= 96:
            sku = "h20"
        elif "h800" in name and sms >= 114:
            sku = "h800"
        elif sms >= 114:
            sku = "h100"
        else:
            sku = "sm90"
    else:
        sku = "unknown"
    with _ARCH_LOCK:
        if epoch == _ARCH_EPOCH:
            _SKU_CACHE[key] = sku
    return sku


_SM103_4ELEM_SUM_LOCK = threading.Lock()
_SM103_4ELEM_SUM_MODE_CACHE: dict[tuple[int, str], str] = {}
_SM103_4ELEM_SUM_PROBE_KERNEL: Any = None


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


def resolve_sm103_triton_4elem_sum_mode(device: Any = None) -> str:
    """Resolve SM103 Triton 4-elem/thread ``tl.sum`` reduction order via host-only PTX probe."""
    if not is_sm103(device):
        return "scalar"
    import torch

    is_cuda_target, idx, _ = _resolve_cuda_device(device, torch)
    if not is_cuda_target:
        return "triton"
    dev_idx = int(torch.cuda.current_device()) if idx is None else int(idx)
    try:
        import triton
        import triton.language as tl

        cache_key = (dev_idx, str(getattr(triton, "__version__", "")))
        cached = _SM103_4ELEM_SUM_MODE_CACHE.get(cache_key)
        if cached is not None:
            return cached

        global _SM103_4ELEM_SUM_PROBE_KERNEL
        with _SM103_4ELEM_SUM_LOCK:
            cached = _SM103_4ELEM_SUM_MODE_CACHE.get(cache_key)
            if cached is not None:
                return cached
            with torch.cuda.device(dev_idx):
                if torch.cuda.is_current_stream_capturing():
                    return "triton"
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
                ptx = compiled.asm.get("ptx", "") if hasattr(compiled, "asm") else ""
            mode = _classify_triton_4elem_sum_ptx(ptx)
            _SM103_4ELEM_SUM_MODE_CACHE[cache_key] = mode
            return mode
    except Exception:
        return "triton"


_DISPATCH_LAZY_EXPORTS: frozenset[str] = frozenset(
    {"ArchDispatcher", "probe_backend_sms", "resolve_backend", "_BACKEND_CACHE"}
)


def __getattr__(name: str) -> Any:
    if name in _DISPATCH_LAZY_EXPORTS:
        mod_name = f"{__package__}.arch_dispatch"
        mod = sys.modules.get(mod_name) or importlib.import_module(mod_name)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ArchDispatcher",
    "ArchProfile",
    "BLACKWELL_SM100_FAMILY",
    "DEFAULT_BLACKWELL_SM_COUNT",
    "SM90",
    "SM100",
    "SM103",
    "SUPPORTED_CUTE_DSL_VERSIONS",
    "UnsupportedArchitectureError",
    "active_arch_profile",
    "active_sm",
    "arch_bind_token",
    "cute_arch_tag",
    "cute_compile_options",
    "discover_arch_profiles",
    "fallback_chain",
    "get_arch_profile",
    "gpu_profile",
    "is_sm90",
    "is_sm100",
    "is_sm103",
    "probe_backend_sms",
    "probe_cuda_sm_no_init",
    "register_arch_profile",
    "registered_sms",
    "reset_active_arch",
    "resolve_backend",
    "resolve_sm103_triton_4elem_sum_mode",
    "sm_capability",
    "sm_count",
    "unregister_arch_profile",
]
