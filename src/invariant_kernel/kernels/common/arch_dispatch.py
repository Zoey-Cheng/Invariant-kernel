# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Level-3 multi-architecture backend probing and bind-once operator dispatch.

Pure-Python and zero-CUDA at import time. Routes shared ``<op>.py`` entrypoints
to ``<op>_sm<XX>.py`` (and legacy ``sm<XX>_<op>.py``) backends along
``ArchProfile.fallback_sm`` and caches the bound callable per
``(arch_epoch, device_slot)`` so hot paths pay zero per-call arch checks.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import importlib
import importlib.util
import os
import threading
from typing import Any

from . import arch as _arch
from .arch import UnsupportedArchitectureError

_PKG_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
_PROBE_CACHE: dict[tuple[str, str, int, Any], frozenset[int]] = {}
_PROBE_LOCK = threading.Lock()


def _backend_module_candidates(package: str, op: str, sm: int) -> tuple[str, ...]:
    """Preferred suffix ``<op>_sm<XX>`` plus legacy prefix ``sm<XX>_<op>``."""
    return (
        f"{package}.{op}_sm{sm}",
        f"{package}.sm{sm}_{op}",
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
    epoch = _arch.arch_bind_token()
    key = (package, op, epoch, _safe_find_spec)
    cached = _PROBE_CACHE.get(key)
    if cached is not None:
        return cached
    supported: set[int] = set()
    for sm in _arch.discover_arch_profiles():
        for cand in _arch.fallback_chain(sm):
            if any(_safe_find_spec(m) is not None for m in _backend_module_candidates(package, op, cand)):
                supported.add(sm)
                break
    res = frozenset(supported)
    with _PROBE_LOCK:
        if len(_PROBE_CACHE) > 256:
            _PROBE_CACHE.clear()
        _PROBE_CACHE[key] = res
    return res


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
        self._bound_attr_by_slot: dict[int, str] = {}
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
        """Create a bind-once convention-routed dispatcher for ``package.<op>_sm<XX>:attr``."""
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
            self._bound_attr_by_slot.clear()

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
        reg_chain = _arch.fallback_chain(sm)
        conv = self._convention
        for cand in (reg_chain or (sm,)):
            target = self._by_sm.get(cand)
            if target is not None:
                return _load_target_callable(target)
            # Fail closed on unregistered SMs: only probe convention modules along registered fallback_chain.
            if conv is not None and reg_chain:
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

    @_arch._dynamo_constant
    def _bind_const_sm(self, sm: int) -> str:
        with self._lock:
            fn = self._resolve_for_sm(sm)
            attr = f"_fn_sm_{sm}" if sm > 0 else "_fn_fb"
            if getattr(self, attr, None) is not fn:
                setattr(self, attr, fn)
            return attr

    @_arch._dynamo_constant
    def _bind_const_slot(self, is_cuda: bool, idx: int | None) -> str:
        if not is_cuda:
            with self._lock:
                fn = self._resolve_cpu_fallback()
                attr = "_fn_cpu"
                if getattr(self, attr, None) is not fn:
                    setattr(self, attr, fn)
                return attr
        epoch = _arch.arch_bind_token()
        slot = _arch._slot_from_idx(idx)
        if self._bound_epoch == epoch:
            attr = self._bound_attr_by_slot.get(slot)
            if attr is not None:
                return attr
        with self._lock:
            epoch = _arch.arch_bind_token()
            if self._bound_epoch != epoch:
                self._bound_by_slot.clear()
                self._bound_attr_by_slot.clear()
                self._bound_epoch = epoch
            attr = self._bound_attr_by_slot.get(slot)
            if attr is not None:
                return attr
            dev_arg: Any = None if idx is None else f"cuda:{idx}"
            sm_val = _arch.active_sm(dev_arg)
            fn = self._resolve_for_sm(sm_val)
            # Never poison _bound_by_slot on a pre-init NVML miss (sm == 0).
            if sm_val > 0:
                attr = f"_fn_sm_{sm_val}"
                if getattr(self, attr, None) is not fn:
                    setattr(self, attr, fn)
                self._bound_by_slot[slot] = fn
                self._bound_attr_by_slot[slot] = attr
                return attr
            attr = "_fn_fb"
            if getattr(self, attr, None) is not fn:
                setattr(self, attr, fn)
            return attr

    def resolve(self, device: Any = None, *, sm: int | None = None) -> Callable[..., Any]:
        """Return the bound implementation for ``device`` (or explicit ``sm``)."""
        # Return via real AttrSource (getattr on self) rather than ConstantSource so PyTorch Dynamo
        # can install GuardBuilder.CLOSURE_MATCH on resolved callables under fullgraph=True.
        if sm is not None:
            return getattr(self, self._bind_const_sm(int(sm)))
        is_cuda, idx = _arch._parse_device_arg(device)
        return getattr(self, self._bind_const_slot(is_cuda, idx))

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
]
