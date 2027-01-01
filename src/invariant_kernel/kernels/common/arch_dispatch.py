# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Level-3 multi-architecture backend resolution and bind-once operator dispatch.

Pure-Python and zero-CUDA at import time. Routes shared ``<op>.py`` entrypoints
to ``<op>_sm<XX>.py`` / ``sm<XX>_<op>.py`` / ``cute_sm<XX>_<op>.py`` backends
along ``ArchProfile.fallback_sm`` and caches the bound callable per
``(arch_epoch, device_slot)`` so hot paths pay zero per-call arch checks.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import importlib
import importlib.util
import os
import threading
from types import ModuleType
from typing import Any

from . import arch as _arch
from .arch import UnsupportedArchitectureError

_BACKEND_CACHE: dict[tuple[str, str, int], ModuleType] = {}
_PKG_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def _backend_module_candidates(package: str, op: str, sm: int) -> tuple[str, ...]:
    """Preferred ``<op>_sm<XX>``, legacy ``sm<XX>_<op>``/``_sm<XX>_<op>``, and ``cute_sm<XX>_<op>``."""
    return (
        f"{package}.{op}_sm{sm}",
        f"{package}.sm{sm}_{op}",
        f"{package}._sm{sm}_{op}",
        f"{package}.cute_sm{sm}_{op}",
        f"{package}._cute_sm{sm}_{op}",
    )


def _safe_find_spec(mod_name: str) -> Any:
    """Check whether ``mod_name`` exists without importing parent packages for internal modules."""
    if mod_name.startswith("invariant_kernel."):
        base = os.path.join(_PKG_ROOT_DIR, *mod_name.split("."))
        return True if (os.path.isfile(base + ".py") or os.path.isfile(os.path.join(base, "__init__.py"))) else None
    try:
        return importlib.util.find_spec(mod_name)
    except ModuleNotFoundError:
        return None


def probe_backend_sms(package: str, op: str) -> frozenset[int]:
    """Statically probe which registered SMs have a convention-routed backend for ``package.op``."""
    supported: set[int] = set()
    for sm in _arch.discover_arch_profiles():
        for cand in _arch.fallback_chain(sm):
            if any(_safe_find_spec(m) is not None for m in _backend_module_candidates(package, op, cand)):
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
    """Resolve ``<package>.<op>_sm<XX>`` (or legacy/CuTe variants) along ``fallback_sm``."""
    resolved_sm = _arch.active_sm(device) if sm is None else int(sm)
    cache_key = (package, op, resolved_sm)
    cached = _BACKEND_CACHE.get(cache_key)
    if cached is not None:
        return cached

    for cand in _arch.fallback_chain(resolved_sm):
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

    Binds the active implementation once per ``(arch_epoch, device_slot)``, lazily
    importing backend targets only for the active SM so SM90 and SM100 backends
    stay import-isolated. Automatically rebinds on fork, ``reset_active_arch()``,
    ``register_arch_profile()``, or unit-test capability monkeypatches.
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
        for sm in _arch.registered_sms():
            if any(cand in self._by_sm for cand in _arch.fallback_chain(sm)):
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
        chain = _arch.fallback_chain(sm) or (sm,)
        conv = self._convention
        for cand in chain:
            target = self._by_sm.get(cand)
            if target is not None:
                return _load_target_callable(target)
            if conv is not None:
                pkg, op, attr = conv
                for mod_name in _backend_module_candidates(pkg, op, cand):
                    if _safe_find_spec(mod_name) is None:
                        continue
                    mod = importlib.import_module(mod_name)
                    fn = getattr(mod, attr, None)
                    if callable(fn):
                        return fn
                    raise AttributeError(f"Backend module {mod.__name__!r} has no callable {attr!r}")
        return self._resolve_fallback(sm)

    def resolve(self, device: Any = None, *, sm: int | None = None) -> Callable[..., Any]:
        """Return the bound implementation for ``device`` (or explicit ``sm``)."""
        if sm is not None:
            return self._resolve_for_sm(int(sm))
        is_cuda, idx = _arch._parse_device_arg(device)
        if not is_cuda:
            return self._resolve_cpu_fallback()
        epoch = _arch.arch_bind_token()
        if idx is not None:
            slot = idx
        else:
            cuda_mod = getattr(sys.modules.get("torch"), "cuda", None)
            is_init_fn = getattr(cuda_mod, "is_initialized", None)
            if callable(is_init_fn) and is_init_fn():
                try:
                    slot = int(cuda_mod.current_device())
                except Exception:
                    slot = -1
            else:
                slot = -1
        if self._bound_epoch == epoch:
            fn = self._bound_by_slot.get(slot)
            if fn is not None:
                return fn
        with self._lock:
            epoch = _arch.arch_bind_token()
            if self._bound_epoch != epoch:
                self._bound_by_slot.clear()
                self._bound_epoch = epoch
            fn = self._bound_by_slot.get(slot)
            if fn is not None:
                return fn
            fn = self._resolve_for_sm(_arch.active_sm(device))
            self._bound_by_slot[slot] = fn
            return fn

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        device = kwargs.get("device")
        if device is None and args:
            dev_attr = getattr(args[0], "device", None)
            if dev_attr is not None:
                device = dev_attr
        return self.resolve(device)(*args, **kwargs)


__all__ = [
    "ArchDispatcher",
    "probe_backend_sms",
    "resolve_backend",
]
