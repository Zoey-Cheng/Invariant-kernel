# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Level-1 hardware SM detection and process-scoped active platform cache.

Pure-Python and zero-CUDA at import time: probes NVML before ``torch.cuda``
initialization (fork-safe), caches SM/count per ``(pid, CUDA_VISIBLE_DEVICES,
device_slot)``, and auto-invalidates on fork, profile registration, or test monkeypatch.
"""

from __future__ import annotations

import ctypes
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
DEFAULT_BLACKWELL_SM_COUNT: int = 148
SUPPORTED_CUTE_DSL_VERSIONS: frozenset[str] = frozenset({"4.6.2", "4.7.1", "4.8.0"})

_ARCH_LOCK = threading.RLock()
_ARCH_EPOCH: int = 0
_LAST_ENV_SIG: tuple[Any, ...] | None = None
_TORCH_DEVICE_TYPE: type | None = None
_BLACKWELL_SMS_CACHE: tuple[int, frozenset[int]] | None = None

_SM_CAPABILITIES: dict[int, tuple[Any, tuple[int, int]]] = {}
_SM_COUNTS: dict[int, tuple[Any, int]] = {}
_ACTIVE_SM_CACHE: dict[int, int] = {}
_NVML_SM_CACHE: dict[tuple[str | None, int], int] = {}
_GPU_SKU_CACHE: dict[tuple[int, bool], str] = {}


def _dynamo_constant(fn: Any) -> Any:
    """Mark a pure-metadata helper constant for TorchDynamo without importing torch."""
    fn._dynamo_marked_constant = True
    return fn


def _is_real_torch_cuda_fn(fn: Any, name: str) -> bool:
    return getattr(fn, "__module__", None) == "torch.cuda" and getattr(fn, "__name__", None) == name


def _torch_cuda_state() -> tuple[Any, Any, Any, bool]:
    """Return ``(torch_mod, cap_fn, avail_fn, use_torch_capability)`` without importing torch."""
    global _TORCH_DEVICE_TYPE
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return None, None, None, False
    cuda_mod = getattr(torch_mod, "cuda", None)
    if cuda_mod is None:
        return torch_mod, None, None, False
    if _TORCH_DEVICE_TYPE is None:
        _TORCH_DEVICE_TYPE = getattr(torch_mod, "device", None)
    cap_fn = getattr(cuda_mod, "get_device_capability", None)
    avail_fn = getattr(cuda_mod, "is_available", None)
    is_init_fn = getattr(cuda_mod, "is_initialized", None)
    use_torch = (
        not _is_real_torch_cuda_fn(cap_fn, "get_device_capability")
        or not _is_real_torch_cuda_fn(avail_fn, "is_available")
        or (callable(is_init_fn) and is_init_fn())
    )
    return torch_mod, cap_fn, avail_fn, use_torch


def _parse_device_arg(device: Any) -> tuple[bool, int | None]:
    """Parse ``device`` into ``(is_cuda, index_or_none)`` without importing ``torch``."""
    if device is None:
        return True, None
    if isinstance(device, bool):
        return False, None
    if isinstance(device, int):
        return (device >= 0), (int(device) if device >= 0 else None)
    if isinstance(device, str):
        s = device.strip().lower()
        if s == "cuda":
            return True, None
        if s.startswith("cuda:"):
            suffix = s.split(":", 1)[1]
            if suffix.isdigit():
                return True, int(suffix)
        return False, None
    if _TORCH_DEVICE_TYPE is not None and type(device) is _TORCH_DEVICE_TYPE:
        return (device.type == "cuda"), device.index
    # Check .type and .device before touching sys.modules so torch.device / torch.Tensor args
    # never register sys.modules in TorchDynamo fullgraph=True tracing.
    dev_type = getattr(device, "type", None)
    if isinstance(dev_type, str):
        idx = getattr(device, "index", None)
        return (dev_type == "cuda"), (int(idx) if isinstance(idx, int) else None)
    dev = getattr(device, "device", None)
    if dev is not None and dev is not device:
        dev_type = getattr(dev, "type", None)
        if isinstance(dev_type, str):
            idx = getattr(dev, "index", None)
            return (dev_type == "cuda"), (int(idx) if isinstance(idx, int) else None)
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and isinstance(device, torch_mod.Tensor):
        dev = device.device
        idx = getattr(dev, "index", None)
        return (getattr(dev, "type", None) == "cuda"), (int(idx) if isinstance(idx, int) else None)
    return False, None


def _slot_from_idx(idx: int | None) -> int:
    """Resolve integer cache slot from parsed ``idx``; binds ``None`` to ``current_device()`` when CUDA is live."""
    if idx is not None:
        return idx
    cuda_mod = getattr(sys.modules.get("torch"), "cuda", None)
    is_init_fn = getattr(cuda_mod, "is_initialized", None)
    if callable(is_init_fn) and is_init_fn():
        try:
            return int(cuda_mod.current_device())
        except Exception:
            return -1
    return -1


def _resolve_nvml_target_token(logical_index: int) -> tuple[bool, str | None]:
    """Resolve ``(visible, target_token)`` for ``logical_index`` under ``CUDA_VISIBLE_DEVICES``."""
    raw_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw_vis is not None:
        vis_str = raw_vis.strip()
        if not vis_str or vis_str in ("-1", "NoDevFiles"):
            return False, None
        entries = [tok.strip() for tok in vis_str.split(",") if tok.strip()]
        if logical_index < 0 or logical_index >= len(entries):
            return False, None
        token = entries[logical_index]
        if token in ("-1", "NoDevFiles"):
            return False, None
        return True, token
    if logical_index < 0:
        return False, None
    return True, None


def _nvml_get_handle(nvml: Any, logical_index: int, target_token: str | None) -> ctypes.c_void_p | None:
    handle = ctypes.c_void_p()
    if target_token is None:
        rc = nvml.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(logical_index), ctypes.byref(handle))
    elif target_token.isdigit():
        rc = nvml.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(int(target_token)), ctypes.byref(handle))
    else:
        rc = nvml.nvmlDeviceGetHandleByUUID(target_token.encode("utf-8"), ctypes.byref(handle))
    return handle if rc == 0 else None


def _probe_cuda_sm_via_nvml(logical_index: int = 0) -> int:
    """Query CUDA compute capability via libnvidia-ml without initializing a CUDA context."""
    visible, target_token = _resolve_nvml_target_token(logical_index)
    if not visible:
        return 0

    raw_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    epoch = arch_bind_token()
    cache_key = (raw_vis, logical_index)
    cached = _NVML_SM_CACHE.get(cache_key)
    if cached is not None:
        return cached

    def _store_nvml(val: int) -> int:
        with _ARCH_LOCK:
            if epoch == _ARCH_EPOCH:
                _NVML_SM_CACHE[cache_key] = val
        return val

    try:
        nvml = ctypes.CDLL("libnvidia-ml.so.1")
    except Exception:
        return _store_nvml(0)
    try:
        init_fn = getattr(nvml, "nvmlInit_v2", None)
        if not callable(init_fn) or init_fn() != 0:
            return _store_nvml(0)
    except Exception:
        return _store_nvml(0)
    try:
        handle = _nvml_get_handle(nvml, logical_index, target_token)
        if handle is None:
            return 0
        major, minor = ctypes.c_int(0), ctypes.c_int(0)
        if nvml.nvmlDeviceGetCudaComputeCapability(handle, ctypes.byref(major), ctypes.byref(minor)) != 0:
            return 0
        sm = int(major.value) * 10 + int(minor.value)
        return _store_nvml(sm)
    except Exception:
        return 0
    finally:
        try:
            nvml.nvmlShutdown()
        except Exception:
            pass


def probe_cuda_device_name_no_init(device: Any = None) -> str:
    """Return CUDA product name via initialized torch or NVML without initializing CUDA."""
    is_cuda, idx = _parse_device_arg(device)
    if not is_cuda:
        return ""
    logical_idx = 0 if idx is None else int(idx)
    if logical_idx < 0:
        return ""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        cuda_mod = getattr(torch_mod, "cuda", None)
        if cuda_mod is not None and callable(getattr(cuda_mod, "is_initialized", None)):
            try:
                if cuda_mod.is_initialized():
                    target = logical_idx if idx is not None else int(cuda_mod.current_device())
                    return str(cuda_mod.get_device_properties(target).name)
            except Exception:
                pass
    visible, target_token = _resolve_nvml_target_token(logical_idx)
    if not visible:
        return ""
    try:
        nvml = ctypes.CDLL("libnvidia-ml.so.1")
        init_fn = getattr(nvml, "nvmlInit_v2", None)
        if not callable(init_fn) or init_fn() != 0:
            return ""
        try:
            handle = _nvml_get_handle(nvml, logical_idx, target_token)
            if handle is None:
                return ""
            buf = ctypes.create_string_buffer(128)
            if nvml.nvmlDeviceGetName(handle, buf, ctypes.c_uint(len(buf))) == 0:
                return buf.value.decode("utf-8", errors="ignore")
        finally:
            try:
                nvml.nvmlShutdown()
            except Exception:
                pass
    except Exception:
        pass
    return ""


def probe_cuda_sm_no_init(device: Any = None) -> int:
    """Return active CUDA SM int (e.g. ``103``) or ``0`` without triggering ``torch.cuda._lazy_init()``."""
    is_cuda, idx = _parse_device_arg(device)
    if not is_cuda:
        return 0
    _, _, _, use_torch = _torch_cuda_state()
    if use_torch:
        try:
            cap = sm_capability(device)
        except Exception:
            return 0
        return int(cap[0]) * 10 + int(cap[1])
    return _probe_cuda_sm_via_nvml(0 if idx is None or idx < 0 else idx)


@_dynamo_constant
def _sm_capability_for_cuda_idx(idx: int | None) -> tuple[int, int]:
    global _TORCH_DEVICE_TYPE
    import torch

    if _TORCH_DEVICE_TYPE is None:
        _TORCH_DEVICE_TYPE = torch.device

    if not torch.cuda.is_available():
        return (0, 0)

    epoch = arch_bind_token()
    cap_fn = torch.cuda.get_device_capability
    if idx is None and _is_real_torch_cuda_fn(cap_fn, "get_device_capability"):
        idx = int(torch.cuda.current_device())
    if idx is not None:
        cached = _SM_CAPABILITIES.get(idx)
        if cached is not None and cached[0] is cap_fn:
            return cached[1]
        major, minor = cap_fn(idx)
        cap = (int(major), int(minor))
        with _ARCH_LOCK:
            if epoch == _ARCH_EPOCH:
                _SM_CAPABILITIES[idx] = (cap_fn, cap)
        return cap
    major, minor = cap_fn(None)
    return (int(major), int(minor))


def sm_capability(device: Any = None) -> tuple[int, int]:
    """Return cached ``(major, minor)`` SM capability, or ``(0, 0)`` on CPU/unavailable CUDA."""
    is_cuda, idx = _parse_device_arg(device)
    if not is_cuda:
        return (0, 0)
    return _sm_capability_for_cuda_idx(idx)


_ORIG_SM_CAPABILITY = sm_capability


def reset_active_arch() -> None:
    """Clear all process-level hardware caches and bump the bind epoch."""
    global _ARCH_EPOCH, _LAST_ENV_SIG, _BLACKWELL_SMS_CACHE
    with _ARCH_LOCK:
        _LAST_ENV_SIG = None
        _BLACKWELL_SMS_CACHE = None
        _ACTIVE_SM_CACHE.clear()
        _SM_CAPABILITIES.clear()
        _SM_COUNTS.clear()
        _NVML_SM_CACHE.clear()
        _GPU_SKU_CACHE.clear()
        _ARCH_EPOCH += 1


def _after_fork_in_child() -> None:
    global _ARCH_LOCK
    _ARCH_LOCK = threading.RLock()
    reset_active_arch()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


def blackwell_sms() -> frozenset[int]:
    """Return registered Blackwell-family SM ints from ``arch_profiles/`` (cached per epoch)."""
    global _BLACKWELL_SMS_CACHE
    epoch = _ARCH_EPOCH
    cached = _BLACKWELL_SMS_CACHE
    if cached is not None and cached[0] == epoch:
        return cached[1]
    sms = frozenset(s for s, p in discover_arch_profiles().items() if p.family == "blackwell")
    with _ARCH_LOCK:
        if epoch == _ARCH_EPOCH:
            _BLACKWELL_SMS_CACHE = (epoch, sms)
    return sms


@_dynamo_constant
def _blackwell_sms_tuple() -> tuple[int, ...]:
    return tuple(sorted(blackwell_sms()))


@_dynamo_constant
def _registered_sms_tuple() -> tuple[int, ...]:
    return tuple(sorted(registered_sms()))


@_dynamo_constant
def arch_bind_token() -> int:
    """Return monotonic epoch for bind-once dispatchers; invalidates on fork/env/monkeypatch."""
    global _ARCH_EPOCH, _LAST_ENV_SIG
    cuda_mod = getattr(sys.modules.get("torch"), "cuda", None)
    cap_fn = getattr(cuda_mod, "get_device_capability", None)
    avail_fn = getattr(cuda_mod, "is_available", None)
    is_init_fn = getattr(cuda_mod, "is_initialized", None)
    sig = (os.getpid(), os.environ.get("CUDA_VISIBLE_DEVICES"), cap_fn, avail_fn, is_init_fn, sm_capability, active_sm, ctypes.CDLL)
    if sig == _LAST_ENV_SIG:
        return _ARCH_EPOCH
    with _ARCH_LOCK:
        if sig != _LAST_ENV_SIG:
            _LAST_ENV_SIG = sig
            _ACTIVE_SM_CACHE.clear()
            _SM_CAPABILITIES.clear()
            _SM_COUNTS.clear()
            _NVML_SM_CACHE.clear()
            _GPU_SKU_CACHE.clear()
            _ARCH_EPOCH += 1
        return _ARCH_EPOCH


@_dynamo_constant
def _active_sm_for_cuda_idx(idx: int | None, allow_cuda_init: bool) -> int:
    epoch = arch_bind_token()
    slot = _slot_from_idx(idx)
    cached = _ACTIVE_SM_CACHE.get(slot)
    if cached is not None:
        return cached

    dev_arg: Any = None if idx is None else f"cuda:{idx}"
    if sm_capability is not _ORIG_SM_CAPABILITY:
        cap = sm_capability(dev_arg)
        sm = int(cap[0]) * 10 + int(cap[1])
    else:
        sm = probe_cuda_sm_no_init(dev_arg)
        if sm <= 0 and allow_cuda_init:
            try:
                cap = sm_capability(dev_arg)
                sm = int(cap[0]) * 10 + int(cap[1])
            except Exception:
                sm = 0

    # Never permanently poison _ACTIVE_SM_CACHE with 0 from a pre-init NVML miss
    # (e.g. slim container lacking libnvidia-ml.so.1); CPU-only hosts return 0 directly.
    if sm > 0:
        with _ARCH_LOCK:
            if epoch == _ARCH_EPOCH:
                _ACTIVE_SM_CACHE[slot] = sm
    return sm


def active_sm(device: Any = None, *, allow_cuda_init: bool = False) -> int:
    """Return process-cached active CUDA SM int (e.g. ``100``, ``103``, ``90``) or ``0``.

    Lazy, fork-safe, TorchDynamo ``fullgraph=True`` compatible, and strictly
    zero-CUDA-init before ``torch.cuda.is_initialized()`` unless the caller opts
    into ``allow_cuda_init=True``.
    """
    is_cuda, idx = _parse_device_arg(device)
    if not is_cuda:
        return 0
    return _active_sm_for_cuda_idx(idx, bool(allow_cuda_init))


def active_arch_profile(device: Any = None) -> ArchProfile | None:
    """Return the registered :class:`ArchProfile` for the active CUDA device, or ``None``."""
    sm = active_sm(device)
    return get_arch_profile(sm) if sm > 0 else None


@_dynamo_constant
def _sm_count_for_cuda_idx(idx: int | None) -> int:
    epoch = arch_bind_token()
    try:
        import torch
    except ModuleNotFoundError:
        return 0

    if not torch.cuda.is_available():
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


def sm_count(device: Any = None) -> int:
    """Return process-cached SM count for a CUDA device, or ``0`` on CPU/unavailable CUDA."""
    is_cuda, idx = _parse_device_arg(device)
    if not is_cuda:
        return 0
    return _sm_count_for_cuda_idx(idx)


_SKU_RULES: dict[int, tuple[tuple[str, int, int], ...]] = {
    90: (("h200", 114, 0), ("h20", 0, 96), ("h800", 114, 0), ("h100", 114, 0)),
    103: (("gb300", 0, 0), ("b300", 0, 0)),
    100: (("gb200", 0, 0), ("b200", 0, 0)),
}


def _classify_gpu_sku(sm: int, name: str, num_sms: int) -> str:
    if sm <= 0:
        return ""
    low = name.lower()
    if "mig" not in low:
        for sku, lo, hi in _SKU_RULES.get(sm, ()):
            if sku in low and (num_sms <= 0 or ((not lo or num_sms >= lo) and (not hi or num_sms <= hi))):
                return sku
        if sm == 90 and num_sms >= 114:
            return "h100"
    return f"sm{sm}"


@_dynamo_constant
def _gpu_sku_for_cuda_idx(idx: int | None) -> str:
    epoch, slot = arch_bind_token(), _slot_from_idx(idx)
    cuda_mod = getattr(sys.modules.get("torch"), "cuda", None)
    is_init_fn = getattr(cuda_mod, "is_initialized", None)
    cuda_ready = bool(callable(is_init_fn) and is_init_fn())
    key = (slot, cuda_ready)
    if key in _GPU_SKU_CACHE:
        return _GPU_SKU_CACHE[key]
    dev = None if idx is None else f"cuda:{idx}"
    sm = active_sm(dev)
    num_sms = 0
    if sm > 0 and cuda_ready:
        try:
            num_sms = sm_count(dev)
        except Exception:
            num_sms = 0
    sku = _classify_gpu_sku(sm, probe_cuda_device_name_no_init(dev), num_sms) if sm > 0 else ""
    if sku:
        with _ARCH_LOCK:
            if epoch == _ARCH_EPOCH:
                _GPU_SKU_CACHE[key] = sku
    return sku


def gpu_sku(device: Any = None) -> str:
    """Return process-cached GPU SKU (e.g. 'h20'/'h100'/'b200'/'gb300') without CUDA init."""
    is_cuda, idx = _parse_device_arg(device)
    return _gpu_sku_for_cuda_idx(idx) if is_cuda else ""


def is_sm100(device: Any = None, *, allow_cuda_init: bool = False) -> bool:
    """Return True iff ``device`` resolves to an SM100-family Blackwell GPU (B200 or GB300)."""
    return active_sm(device, allow_cuda_init=allow_cuda_init) in _blackwell_sms_tuple()


def is_sm103(device: Any = None, *, allow_cuda_init: bool = False) -> bool:
    """Return True iff ``device`` resolves to an NVIDIA SM103 (GB300, ``(10, 3)``) GPU."""
    return active_sm(device, allow_cuda_init=allow_cuda_init) == 103


def is_sm90(device: Any = None) -> bool:
    """Return True iff ``device`` resolves to an NVIDIA SM90 (H20/H100/H800, ``(9, 0)``) GPU."""
    return active_sm(device) == 90


def is_supported_sm(device: Any = None, *, allow_cuda_init: bool = False) -> bool:
    """Return True iff ``device`` resolves to any registered ``ArchProfile`` SM."""
    return active_sm(device, allow_cuda_init=allow_cuda_init) in _registered_sms_tuple()


@_dynamo_constant
def _profile_capability_for_cuda_idx(attr: str, idx: int | None) -> bool:
    dev_arg: Any = None if idx is None else f"cuda:{idx}"
    sm = active_sm(dev_arg)
    if sm <= 0:
        return True
    prof = get_arch_profile(sm)
    if prof is None:
        return False
    return bool(getattr(prof, attr, False))


def _profile_capability(attr: str, device: Any = None, *, requested: bool = True) -> bool:
    if not requested:
        return False
    is_cuda, idx = _parse_device_arg(device)
    if not is_cuda:
        return False
    return _profile_capability_for_cuda_idx(attr, idx)


def supports_fp8_ue8m0(device: Any = None, *, requested: bool = True) -> bool:
    """Return whether CUDA ``device`` supports FP8 UE8M0 scales (False on non-CUDA/unregistered SM; preserves ``requested`` on NVML miss)."""
    return _profile_capability("supports_fp8_ue8m0", device, requested=requested)


def supports_fp8_backward(device: Any = None, *, requested: bool = True) -> bool:
    """Return whether CUDA ``device`` supports FP8 W8A8 backward (False on non-CUDA/unregistered SM; preserves ``requested`` on NVML miss)."""
    return _profile_capability("supports_fp8_backward", device, requested=requested)


def supports_256b_ldst(device: Any = None, *, requested: bool = True) -> bool:
    """Return whether CUDA ``device`` supports 256-bit global load/store (False on non-CUDA/unregistered SM; preserves ``requested`` on NVML miss)."""
    return _profile_capability("supports_256b_ldst", device, requested=requested)


@_dynamo_constant
def _arch_tag_for_sm(sm: int) -> str:
    prof = get_arch_profile(sm) if sm > 0 else None
    if prof is not None:
        return prof.arch_tag
    return f"sm_{sm}a" if sm > 0 else "sm_100a"


def cute_arch_tag(device: Any = None, *, allow_cuda_init: bool = False) -> str:
    """Return the active architecture-accelerated PTX/CuTe arch tag (``sm_90a``/``sm_100a``/``sm_103a``/...)."""
    sm = active_sm(device, allow_cuda_init=allow_cuda_init)
    return _arch_tag_for_sm(sm)


def cute_compile_options(
    base_options: str | None = None,
    device: Any = None,
    *,
    allow_cuda_init: bool = False,
) -> str:
    """Build CuTe DSL compile options with ``--gpu-arch <cute_arch_tag(device)>`` lazily at compile time."""
    arch = cute_arch_tag(device, allow_cuda_init=allow_cuda_init)
    if base_options is None:
        return f"--opt-level 3 --gpu-arch {arch} --enable-tvm-ffi"
    base = base_options.strip()
    return f"{base} --gpu-arch {arch}" if base else f"--gpu-arch {arch}"


__all__ = [
    "ArchProfile",
    "DEFAULT_BLACKWELL_SM_COUNT",
    "SM90",
    "SM100",
    "SM103",
    "SUPPORTED_CUTE_DSL_VERSIONS",
    "UnsupportedArchitectureError",
    "active_arch_profile",
    "active_sm",
    "arch_bind_token",
    "blackwell_sms",
    "cute_arch_tag",
    "cute_compile_options",
    "discover_arch_profiles",
    "fallback_chain",
    "get_arch_profile",
    "gpu_sku",
    "is_sm90",
    "is_sm100",
    "is_sm103",
    "is_supported_sm",
    "probe_cuda_device_name_no_init",
    "probe_cuda_sm_no_init",
    "register_arch_profile",
    "registered_sms",
    "reset_active_arch",
    "sm_capability",
    "sm_count",
    "supports_256b_ldst",
    "supports_fp8_backward",
    "supports_fp8_ue8m0",
    "unregister_arch_profile",
]
