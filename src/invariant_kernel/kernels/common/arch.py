# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Unified SM compute-capability query helper without import-time CUDA state."""

from __future__ import annotations

from collections.abc import Callable, Mapping
import ctypes
import importlib
import importlib.util
import os
import sys
import threading
from types import ModuleType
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

_SM_COUNTS: dict[int, int] = {}
_SM_CAPABILITIES: dict[int, tuple[Any, tuple[int, int]]] = {}
_BACKEND_CACHE: dict[tuple[str, str, int], ModuleType] = {}
_TORCH_CUDA: Any = None
_TORCH_DEVICE_TYPE: type | None = None
_SM100_FAST_CACHE: dict[int, bool] = {}  # Retained for legacy test .clear() calls.
_NVML_SM_CACHE: dict[tuple[str | None, int], int] = {}
_ARCH_LOCK = threading.RLock()
_ARCH_EPOCH: int = 0
_LAST_ENV_SIG: tuple[Any, ...] | None = None
_ACTIVE_SM_CACHE: dict[int, int] = {}
_ACTIVE_SKU_CACHE: dict[tuple[int, Any, Any], str] = {}
_ACTIVE_SM_COUNT_CACHE: dict[tuple[int, Any], int] = {}


def _probe_cuda_sm_via_nvml(logical_index: int = 0) -> int:
    """Query CUDA compute capability via libnvidia-ml without initializing a CUDA context (fork-safe)."""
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
        major = ctypes.c_int(0)
        minor = ctypes.c_int(0)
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
    """Return active CUDA SM int (e.g. ``103``) or ``0`` without triggering ``torch.cuda._lazy_init()``.

    Safe to call from CLI config builders, vLLM parent processes before worker fork,
    and pytest collection hooks without creating a GPU primary context or importing ``torch``.
    """
    logical_index = 0
    if isinstance(device, str):
        dev_str = device.strip().lower()
        if not dev_str.startswith("cuda"):
            return 0
        if ":" in dev_str:
            try:
                logical_index = int(dev_str.split(":", 1)[1])
            except ValueError:
                return 0
    elif isinstance(device, int):
        logical_index = int(device)
    elif device is not None:
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None:
            is_cuda_target, idx, _ = _resolve_cuda_device(device, torch_mod)
            if not is_cuda_target:
                return 0
            logical_index = 0 if idx is None else int(idx)
        else:
            return 0

    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        cuda_mod = getattr(torch_mod, "cuda", None)
        if cuda_mod is not None:
            cap_fn = getattr(cuda_mod, "get_device_capability", None)
            is_real_cap_fn = (
                getattr(cap_fn, "__module__", None) == "torch.cuda"
                and getattr(cap_fn, "__name__", None) == "get_device_capability"
            )
            is_initialized_fn = getattr(cuda_mod, "is_initialized", None)
            if not is_real_cap_fn or (callable(is_initialized_fn) and is_initialized_fn()):
                try:
                    cap = sm_capability(device)
                except Exception:
                    return 0
                return int(cap[0]) * 10 + int(cap[1])

    return _probe_cuda_sm_via_nvml(logical_index)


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


def sm_count(device: Any = None) -> int:
    """Return cached SM (multiprocessor) count for a CUDA device, or ``0`` on CPU/unavailable CUDA."""
    try:
        import torch
    except ModuleNotFoundError:
        return 0

    is_cuda_target, idx, _ = _resolve_cuda_device(device, torch)
    if not is_cuda_target or not torch.cuda.is_available():
        return 0
    if idx is None:
        idx = int(torch.cuda.current_device())
    count = _SM_COUNTS.get(idx)
    if count is None:
        count = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNTS[idx] = count
    return count


def _is_explicit_non_cuda(device: Any) -> bool:
    """Return True if ``device`` explicitly refers to a non-CUDA device (zero torch import)."""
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
    if isinstance(dev_type, str):
        return dev_type != "cuda"
    return False


def _device_cache_slot(device: Any) -> int:
    """Map a CUDA device argument to an integer cache slot (``-1`` for current/default device)."""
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


def reset_active_arch() -> None:
    """Clear process-level architecture/backend caches and bump the bind epoch."""
    global _ARCH_EPOCH, _LAST_ENV_SIG
    with _ARCH_LOCK:
        _LAST_ENV_SIG = None
        _ACTIVE_SM_CACHE.clear()
        _ACTIVE_SKU_CACHE.clear()
        _ACTIVE_SM_COUNT_CACHE.clear()
        _SM_CAPABILITIES.clear()
        _SM_COUNTS.clear()
        _SM100_FAST_CACHE.clear()
        _NVML_SM_CACHE.clear()
        _BACKEND_CACHE.clear()
        _ARCH_EPOCH += 1


def arch_bind_token() -> int:
    """Return monotonic epoch for bind-once dispatchers; invalidates on fork/env/monkeypatch."""
    global _ARCH_EPOCH, _LAST_ENV_SIG, _TORCH_CUDA, _TORCH_DEVICE_TYPE
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        cuda_mod = getattr(torch_mod, "cuda", None)
        if _TORCH_CUDA is None and cuda_mod is not None:
            _TORCH_CUDA = cuda_mod
            _TORCH_DEVICE_TYPE = getattr(torch_mod, "device", None)
        cap_fn = getattr(cuda_mod, "get_device_capability", None) if cuda_mod is not None else None
        avail_fn = getattr(cuda_mod, "is_available", None) if cuda_mod is not None else None
    else:
        cap_fn = None
        avail_fn = None
    sig = (os.getpid(), os.environ.get("CUDA_VISIBLE_DEVICES"), cap_fn, avail_fn, sm_capability)
    if sig == _LAST_ENV_SIG:
        return _ARCH_EPOCH
    with _ARCH_LOCK:
        if sig != _LAST_ENV_SIG:
            _LAST_ENV_SIG = sig
            _ACTIVE_SM_CACHE.clear()
            _ACTIVE_SKU_CACHE.clear()
            _ACTIVE_SM_COUNT_CACHE.clear()
            _SM_CAPABILITIES.clear()
            _SM_COUNTS.clear()
            _ARCH_EPOCH += 1
        return _ARCH_EPOCH


_ORIG_SM_CAPABILITY = sm_capability


def _effective_device_slot(device: Any) -> int:
    """Resolve cache slot; when CUDA is already initialized, bind ``device=None`` to current_device()."""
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


def active_sm(device: Any = None) -> int:
    """Return process-cached active CUDA SM int (e.g. ``100``, ``103``, ``90``) or ``0``.

    Lazy, fork-safe, and zero-CUDA-init: queries NVML before CUDA is initialized,
    never triggers ``torch.cuda._lazy_init()`` on uninitialized CUDA, returns ``0``
    for CPU devices/tensors, and auto-invalidates on fork or test monkeypatch.
    """
    if _is_explicit_non_cuda(device):
        return 0
    arch_bind_token()
    slot = _effective_device_slot(device)
    cached = _ACTIVE_SM_CACHE.get(slot)
    if cached is not None:
        return cached

    sm = 0
    if sm_capability is not _ORIG_SM_CAPABILITY:
        cap = sm_capability(device)
        sm = int(cap[0]) * 10 + int(cap[1])
    else:
        torch_mod = sys.modules.get("torch")
        use_torch = False
        if torch_mod is not None:
            cuda_mod = getattr(torch_mod, "cuda", None)
            if cuda_mod is not None:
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
                use_torch = (
                    not is_real_cap
                    or not is_real_avail
                    or (callable(is_init_fn) and is_init_fn())
                )
        if use_torch:
            cap = sm_capability(device)
            sm = int(cap[0]) * 10 + int(cap[1])
        else:
            sm = probe_cuda_sm_no_init(device)

    with _ARCH_LOCK:
        _ACTIVE_SM_CACHE[slot] = sm
    return sm


def active_arch_profile(device: Any = None) -> ArchProfile | None:
    """Return the registered :class:`ArchProfile` for the active CUDA device, or ``None``."""
    sm = active_sm(device)
    return get_arch_profile(sm) if sm > 0 else None


def active_sm_count(device: Any = None) -> int:
    """Return process-cached SM count for ``device`` (auto-invalidated on fork/monkeypatch)."""
    if _is_explicit_non_cuda(device):
        return 0
    if active_sm(device) <= 0:
        return 0
    key = (_device_cache_slot(device), sm_count)
    cached = _ACTIVE_SM_COUNT_CACHE.get(key)
    if cached is not None:
        return cached
    count = sm_count(device)
    _ACTIVE_SM_COUNT_CACHE[key] = count
    return count


def active_sku(device: Any = None) -> str:
    """Return process-cached hardware SKU (``b200``/``gb300``/``h20``/``h100``/``h800``/``unknown``)."""
    if _is_explicit_non_cuda(device):
        return "unknown"
    if active_sm(device) <= 0:
        return "unknown"
    key = (_device_cache_slot(device), _device_name_lower, sm_count)
    cached = _ACTIVE_SKU_CACHE.get(key)
    if cached is not None:
        return cached
    sku = gpu_profile(device)
    _ACTIVE_SKU_CACHE[key] = sku
    return sku


def is_sm100(device: Any = None) -> bool:
    """Return True iff ``device`` resolves to an SM100-family Blackwell GPU (B200 ``(10, 0)`` or GB300 ``(10, 3)``)."""
    return active_sm(device) in _BLACKWELL_SM100_FAMILY_SMS


def is_sm103(device: Any = None) -> bool:
    """Return True iff ``device`` resolves to an NVIDIA SM103 (GB300, ``(10, 3)``) GPU."""
    return active_sm(device) == 103


def cute_arch_tag(device: Any = None) -> str:
    """Return the active architecture-accelerated PTX/CuTe arch tag (``sm_90a``/``sm_100a``/``sm_103a``/...)."""
    sm = active_sm(device)
    prof = get_arch_profile(sm) if sm > 0 else None
    if prof is not None:
        return prof.arch_tag
    if sm > 0:
        return f"sm_{sm}a"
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
    """Return True iff ``device`` resolves to an NVIDIA SM90 (H20/H100/H800, ``(9, 0)``) GPU."""
    return active_sm(device) == 90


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
    """Return hardware SKU profile via capability + device name + SM count (MIG-safe).

    Delegates registered SMs to ``arch_profiles``; falls back to MIG-safe SM90
    classification so H100 MIG instances are never misclassified as H20.
    """
    sm = active_sm(device)
    prof = get_arch_profile(sm) if sm > 0 else None
    if prof is not None:
        return prof.sku_resolver(_device_name_lower(device), sm_count(device))
    if sm == 90:
        name = _device_name_lower(device)
        sms = sm_count(device)
        is_h20_name = "h20" in name and "h200" not in name
        if is_h20_name and 0 < sms <= 96:
            return "h20"
        if "h800" in name and sms >= 114:
            return "h800"
        if sms >= 114:
            return "h100"
        return "sm90"
    return "unknown"


def _backend_module_candidates(package: str, op: str, sm: int) -> tuple[str, ...]:
    """Preferred ``<op>_sm<XX>``, legacy ``sm<XX>_<op>``/``_sm<XX>_<op>``, and ``cute_sm<XX>_<op>``."""
    return (
        f"{package}.{op}_sm{sm}",
        f"{package}.sm{sm}_{op}",
        f"{package}._sm{sm}_{op}",
        f"{package}.cute_sm{sm}_{op}",
        f"{package}._cute_sm{sm}_{op}",
    )


_PKG_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def _safe_find_spec(mod_name: str) -> Any:
    if mod_name.startswith("invariant_kernel."):
        rel_parts = mod_name.split(".")
        base = os.path.join(_PKG_ROOT_DIR, *rel_parts)
        if os.path.isfile(base + ".py") or os.path.isfile(os.path.join(base, "__init__.py")):
            return True
        return None
    try:
        return importlib.util.find_spec(mod_name)
    except ModuleNotFoundError:
        return None


def probe_backend_sms(package: str, op: str) -> frozenset[int]:
    """Statically probe which registered SMs have a convention-routed backend for ``package.op``.

    Uses ``importlib.util.find_spec`` only (zero CUDA, zero module import side effects).
    """
    supported: set[int] = set()
    for sm in discover_arch_profiles():
        for cand in fallback_chain(sm):
            if any(
                _safe_find_spec(mod_name) is not None
                for mod_name in _backend_module_candidates(package, op, cand)
            ):
                supported.add(sm)
                break
    return frozenset(supported)


def resolve_backend(
    package: str,
    op: str,
    device: Any = None,
    *,
    sm: int | None = None,
) -> ModuleType:
    """Resolve ``<package>.<op>_sm<XX>`` (or legacy ``sm<XX>_<op>``) along ``fallback_sm``.

    Allows shared ``<op>.py`` entrypoints to dispatch across architectures with
    zero architecture-specific ``if`` branches; fails closed with
    :class:`UnsupportedArchitectureError` when no matching backend exists.
    """
    resolved_sm = active_sm(device) if sm is None else int(sm)

    cache_key = (package, op, resolved_sm)
    cached = _BACKEND_CACHE.get(cache_key)
    if cached is not None:
        return cached

    for cand in fallback_chain(resolved_sm):
        for mod_name in _backend_module_candidates(package, op, cand):
            if _safe_find_spec(mod_name) is not None:
                mod = importlib.import_module(mod_name)
                _BACKEND_CACHE[cache_key] = mod
                return mod

    avail = tuple(sorted(probe_backend_sms(package, op)))
    raise UnsupportedArchitectureError(
        op=f"{package}.{op}",
        current_sm=resolved_sm,
        supported_sms=avail,
        missing_ops=(f"{package}.{op}",),
    )


def _load_target_callable(target: Callable[..., Any] | str) -> Callable[..., Any]:
    """Resolve either a direct callable or a lazy ``'pkg.mod:attr'`` reference."""
    if callable(target):
        return target
    if isinstance(target, str) and ":" in target:
        mod_name, attr_path = target.split(":", 1)
        obj: Any = importlib.import_module(mod_name)
        for part in attr_path.split("."):
            obj = getattr(obj, part)
        if not callable(obj):
            raise TypeError(f"Lazy arch target {target!r} resolved to non-callable {type(obj).__name__}")
        return obj
    raise TypeError(f"ArchDispatcher target must be callable or 'pkg.mod:attr', got {target!r}")


class ArchDispatcher:
    """Process-scoped bind-once operator dispatcher along ``ArchProfile.fallback_sm``.

    Binds the active implementation once per process/architecture (like vLLM's
    ``CustomOp.dispatch_forward``), lazily importing backend targets only for the
    active SM so SM90 and SM100 backends stay import-isolated. Automatically rebinds
    on fork, ``reset_active_arch()``, ``register_arch_profile()``, or monkeypatch.
    """

    def __init__(
        self,
        name: str,
        by_sm: Mapping[int, Callable[..., Any] | str] | None = None,
        *,
        convention: tuple[str, str, str] | None = None,
        fallback: Callable[..., Any] | str | None = None,
        cpu_fallback: Callable[..., Any] | str | None = None,
    ) -> None:
        self.name = str(name)
        self._by_sm: dict[int, Callable[..., Any] | str] = (
            {int(k): v for k, v in by_sm.items()} if by_sm is not None else {}
        )
        self._convention = convention
        self._fallback = fallback
        self._cpu_fallback = cpu_fallback
        self._lock = threading.Lock()
        self._bound_epoch: int = -1
        self._bound_by_slot: dict[int, Callable[..., Any]] = {}
        self._fallback_fn: Callable[..., Any] | None = None
        self._cpu_fallback_fn: Callable[..., Any] | None = None

    @classmethod
    def from_convention(
        cls,
        package: str,
        op: str,
        attr: str,
        *,
        name: str | None = None,
        by_sm: Mapping[int, Callable[..., Any] | str] | None = None,
        fallback: Callable[..., Any] | str | None = None,
        cpu_fallback: Callable[..., Any] | str | None = None,
    ) -> ArchDispatcher:
        """Create a bind-once dispatcher backed by ``resolve_backend(package, op)``."""
        return cls(
            name=name or f"{package}.{op}:{attr}",
            by_sm=by_sm,
            convention=(package, op, attr),
            fallback=fallback,
            cpu_fallback=cpu_fallback,
        )

    def register(self, sm: int, target: Callable[..., Any] | str) -> None:
        """Register or override an architecture implementation and invalidate cached bindings."""
        with self._lock:
            self._by_sm[int(sm)] = target
            self._bound_epoch = -1
            self._bound_by_slot.clear()

    def unregister(self, sm: int) -> None:
        """Remove a registered architecture override and invalidate cached bindings."""
        with self._lock:
            self._by_sm.pop(int(sm), None)
            self._bound_epoch = -1
            self._bound_by_slot.clear()

    def reset(self) -> None:
        """Clear this dispatcher's cached bindings."""
        with self._lock:
            self._bound_epoch = -1
            self._bound_by_slot.clear()
            self._fallback_fn = None
            self._cpu_fallback_fn = None

    def supported_sms(self) -> frozenset[int]:
        """Return SMs supported by explicit ``by_sm`` entries (via fallback) or convention."""
        sms: set[int] = set(self._by_sm)
        for sm in registered_sms():
            if any(cand in self._by_sm for cand in fallback_chain(sm)):
                sms.add(sm)
        if self._convention is not None:
            sms.update(probe_backend_sms(self._convention[0], self._convention[1]))
        return frozenset(sms)

    def _resolve_cpu_fallback(self) -> Callable[..., Any]:
        if self._cpu_fallback is not None:
            fn = self._cpu_fallback_fn
            if fn is None:
                fn = _load_target_callable(self._cpu_fallback)
                self._cpu_fallback_fn = fn
            return fn
        return self._resolve_fallback(0)

    def _resolve_fallback(self, current_sm: int) -> Callable[..., Any]:
        if self._fallback is not None:
            fn = self._fallback_fn
            if fn is None:
                fn = _load_target_callable(self._fallback)
                self._fallback_fn = fn
            return fn
        raise UnsupportedArchitectureError(
            op=self.name,
            current_sm=current_sm,
            supported_sms=tuple(sorted(self.supported_sms())),
            missing_ops=(self.name,),
        )

    def _resolve_for_sm(self, sm: int) -> Callable[..., Any]:
        if sm <= 0:
            return self._resolve_fallback(0)
        chain = fallback_chain(sm) or (sm,)
        for cand in chain:
            target = self._by_sm.get(cand)
            if target is not None:
                return _load_target_callable(target)
        if self._convention is not None:
            pkg, op, attr = self._convention
            try:
                mod = resolve_backend(pkg, op, sm=sm)
            except UnsupportedArchitectureError:
                return self._resolve_fallback(sm)
            fn = getattr(mod, attr, None)
            if callable(fn):
                return fn
            raise AttributeError(f"Backend module {mod.__name__!r} has no callable {attr!r}")
        return self._resolve_fallback(sm)

    def resolve(self, device: Any = None, *, sm: int | None = None) -> Callable[..., Any]:
        """Return the bound implementation for ``device`` (or explicit ``sm``)."""
        if sm is not None:
            return self._resolve_for_sm(int(sm))
        if _is_explicit_non_cuda(device):
            return self._resolve_cpu_fallback()
        epoch = arch_bind_token()
        slot = _effective_device_slot(device)
        if self._bound_epoch == epoch:
            fn = self._bound_by_slot.get(slot)
            if fn is not None:
                return fn
        with self._lock:
            epoch = arch_bind_token()
            if self._bound_epoch != epoch:
                self._bound_by_slot.clear()
                self._bound_epoch = epoch
            fn = self._bound_by_slot.get(slot)
            if fn is not None:
                return fn
            fn = self._resolve_for_sm(active_sm(device))
            self._bound_by_slot[slot] = fn
            return fn

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        device = kwargs.get("device")
        if device is None and args:
            first = args[0]
            dev_attr = getattr(first, "device", None)
            if dev_attr is not None:
                device = dev_attr
        return self.resolve(device)(*args, **kwargs)


_SM103_4ELEM_SUM_LOCK = threading.Lock()
_SM103_4ELEM_SUM_MODE_CACHE: dict[tuple[int, str], str] = {}
_SM103_4ELEM_SUM_PROBE_KERNEL: Any = None


def _classify_triton_4elem_sum_ptx(ptx: str) -> str:
    """Classify Triton's 4-elem/thread ``tl.sum`` PTX before warp butterfly shuffles.

    Returns ``"f32x2"`` when Triton lowers the 4-element thread-local reduction
    to packed ``add[.rn].f32x2`` (pairwise ``(e0+e2)+(e1+e3)``), ``"scalar"``
    for scalar ``add[.rn].f32`` left-to-right ``(((e0+e1)+e2)+e3)``, or
    ``"triton"`` (fail closed) for any unrecognized lowering.
    """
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
    """Resolve SM103 Triton 4-elem/thread ``tl.sum`` reduction order via host-only PTX probe.

    Returns ``"scalar"`` immediately on B200/SM100 (zero overhead, zero behavior change).
    On GB300/SM103, compiles a tiny private 128-elem/1-warp Triton kernel via ``.warmup``
    (zero GPU launch, zero host sync) and caches the lowering per device. Fails closed to
    ``"triton"`` on unknown lowering or cold CUDA Graph capture.
    """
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
                compiled = _SM103_4ELEM_SUM_PROBE_KERNEL.warmup(
                    x_sig,
                    o_sig,
                    grid=(1,),
                    num_warps=1,
                )
                ptx = compiled.asm.get("ptx", "") if hasattr(compiled, "asm") else ""
            mode = _classify_triton_4elem_sum_ptx(ptx)
            _SM103_4ELEM_SUM_MODE_CACHE[cache_key] = mode
            return mode
    except Exception:
        return "triton"


__all__ = [
    "ArchDispatcher",
    "ArchProfile",
    "BLACKWELL_SM100_FAMILY",
    "SM90",
    "SM100",
    "SM103",
    "SUPPORTED_CUTE_DSL_VERSIONS",
    "UnsupportedArchitectureError",
    "active_arch_profile",
    "active_sku",
    "active_sm",
    "active_sm_count",
    "arch_bind_token",
    "cute_arch_tag",
    "cute_compile_options",
    "discover_arch_profiles",
    "probe_cuda_sm_no_init",
    "fallback_chain",
    "get_arch_profile",
    "gpu_profile",
    "is_sm90",
    "is_sm100",
    "is_sm103",
    "probe_backend_sms",
    "register_arch_profile",
    "registered_sms",
    "reset_active_arch",
    "resolve_backend",
    "resolve_sm103_triton_4elem_sum_mode",
    "sm_capability",
    "sm_count",
    "unregister_arch_profile",
]
