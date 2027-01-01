# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Per-model SM support registry, offline preflight ``check_support()``, and ``on_unsupported`` policy.

Pure-Python and zero-CUDA/zero-Torch at import time so CLI tools, schedulers,
and CI impact selectors can query architecture support before loading weights.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import os
from typing import Any, Literal
import warnings

from invariant_kernel.kernels.common.arch import (
    UnsupportedArchitectureError,
    active_sm,
    blackwell_sms,
    get_arch_profile,
    registered_sms,
)
from invariant_kernel.kernels.common.arch_dispatch import probe_backend_sms

OnUnsupportedPolicy = Literal["strict", "fallback"]
ON_UNSUPPORTED_ENV_VAR = "INVARIANT_KERNEL_ON_UNSUPPORTED"
_VALID_POLICIES: frozenset[str] = frozenset({"strict", "fallback"})

_SUPPORTED_SMS: frozenset[int] = blackwell_sms() | frozenset({90})
_COMMON_BASE_OPS: tuple[tuple[str, str], ...] = (
    ("invariant_kernel.kernels.common.linear", "core"),
    ("invariant_kernel.kernels.common.logprob", "selected"),
    ("invariant_kernel.kernels.common.moe", "routing"),
)
_COMMON_SWIGLU_MOE_OPS: tuple[tuple[str, str], ...] = _COMMON_BASE_OPS + (
    ("invariant_kernel.kernels.common.moe", "swiglu"),
)
_BLACKWELL_GDN_OPS: tuple[tuple[str, str], ...] = (
    ("invariant_kernel.kernels.gdn", "causal_conv1d"),
    ("invariant_kernel.kernels.gdn", "backward"),
)
_BLACKWELL_QWEN4_OPS: tuple[tuple[str, str], ...] = _BLACKWELL_GDN_OPS + (
    ("invariant_kernel.kernels.qwen38", "linear"),
    ("invariant_kernel.kernels.qwen38.qsa", "qk_gate"),
)


@dataclass(frozen=True)
class ModelSupportSpec:
    """Declarative architecture support contract for one model family."""

    profile: str
    supported_sms: frozenset[int]
    required_ops: tuple[tuple[str, str], ...] = ()
    required_ops_by_family: Mapping[str, tuple[tuple[str, str], ...]] = field(default_factory=dict)
    supported_families: frozenset[str] = frozenset()

    def resolved_supported_sms(self) -> frozenset[int]:
        """Return effective supported SMs merging explicit ``supported_sms`` and ``supported_families``."""
        if not self.supported_families:
            return self.supported_sms
        from invariant_kernel.kernels.common.arch import discover_arch_profiles

        family_sms = {
            sm
            for sm, prof in discover_arch_profiles().items()
            if prof.family and prof.family in self.supported_families
        }
        return self.supported_sms | frozenset(family_sms)


@dataclass(frozen=True)
class SupportReport:
    """Structured result returned by :func:`check_support`."""

    supported: bool
    profile: str
    current_sm: int
    supported_sms: tuple[int, ...]
    missing_ops: tuple[str, ...]
    reason: str

    def to_fallback_dict(self) -> dict[str, Any]:
        """Return canonical no-op fallback payload for HF/VeOmni apply helpers."""
        return {
            "applied": False,
            "fallback": True,
            "profile": self.profile,
            "current_sm": self.current_sm,
            "supported_sms": self.supported_sms,
            "missing_ops": self.missing_ops,
            "reason": self.reason,
        }


_SUPPORTED_FAMILIES: frozenset[str] = frozenset({"hopper", "blackwell"})

# All 7 model families support Hopper (SM90: H20/H100/H800) and Blackwell (SM100: B200, SM103: B300/GB300).
MODEL_SUPPORT_MATRIX: dict[str, ModelSupportSpec] = {
    "qwen35": ModelSupportSpec(
        "qwen35",
        _SUPPORTED_SMS,
        _COMMON_SWIGLU_MOE_OPS,
        required_ops_by_family={
            "blackwell": _BLACKWELL_GDN_OPS + (
                ("invariant_kernel.kernels.qwen35", "linear"),
                ("invariant_kernel.kernels.qwen35.fa4", "decode"),
            ),
            "hopper": (("invariant_kernel.kernels.qwen35", "attention"),),
        },
        supported_families=_SUPPORTED_FAMILIES,
    ),
    "gemma4": ModelSupportSpec(
        "gemma4",
        _SUPPORTED_SMS,
        _COMMON_BASE_OPS,
        required_ops_by_family={
            "blackwell": (
                ("invariant_kernel.kernels.gemma4", "linear"),
                ("invariant_kernel.kernels.gemma4.swa", "decode"),
                ("invariant_kernel.kernels.gemma4.attention", "bwd"),
                ("invariant_kernel.kernels.gemma4.attention.fa4", "decode"),
            ),
            "hopper": (("invariant_kernel.kernels.gemma4", "attention"),),
        },
        supported_families=_SUPPORTED_FAMILIES,
    ),
    "qwen38": ModelSupportSpec(
        "qwen38",
        _SUPPORTED_SMS,
        _COMMON_SWIGLU_MOE_OPS,
        required_ops_by_family={
            "blackwell": _BLACKWELL_QWEN4_OPS,
            "hopper": (("invariant_kernel.kernels.qwen38.qsa.backward", "qsa_d256_backward"),),
        },
        supported_families=_SUPPORTED_FAMILIES,
    ),
    "qwen4_35b": ModelSupportSpec(
        "qwen4_35b",
        _SUPPORTED_SMS,
        _COMMON_SWIGLU_MOE_OPS,
        required_ops_by_family={
            "blackwell": _BLACKWELL_QWEN4_OPS,
            "hopper": (("invariant_kernel.kernels.qwen38.qsa.backward", "qsa_d256_backward"),),
        },
        supported_families=_SUPPORTED_FAMILIES,
    ),
    "glm5": ModelSupportSpec(
        "glm5",
        _SUPPORTED_SMS,
        _COMMON_SWIGLU_MOE_OPS,
        supported_families=_SUPPORTED_FAMILIES,
    ),
    "inkling2": ModelSupportSpec(
        "inkling2",
        _SUPPORTED_SMS,
        _COMMON_SWIGLU_MOE_OPS,
        required_ops_by_family={
            "blackwell": (
                ("invariant_kernel.kernels.inkling2", "attention_cute"),
                ("invariant_kernel.kernels.inkling2", "attention_bwd_cute"),
            ),
        },
        supported_families=_SUPPORTED_FAMILIES,
    ),
    "deepseek_v41": ModelSupportSpec(
        "deepseek_v41",
        _SUPPORTED_SMS,
        _COMMON_SWIGLU_MOE_OPS,
        supported_families=_SUPPORTED_FAMILIES,
    ),
}

def get_model_support_spec(profile: str) -> ModelSupportSpec:
    """Look up the declared :class:`ModelSupportSpec` for ``profile``."""
    key = profile.strip().lower()
    if key in MODEL_SUPPORT_MATRIX:
        return MODEL_SUPPORT_MATRIX[key]
    raise ValueError(f"Unknown model profile {profile!r}; known profiles: {tuple(sorted(MODEL_SUPPORT_MATRIX))}")


def resolve_on_unsupported_policy(on_unsupported: str | None = None) -> OnUnsupportedPolicy:
    """Resolve ``on_unsupported`` policy (explicit arg > env var > ``'strict'``)."""
    raw = os.environ.get(ON_UNSUPPORTED_ENV_VAR, "strict") if on_unsupported is None else on_unsupported
    if not isinstance(raw, str):
        raise TypeError(f"on_unsupported must be a str or None, got {type(raw).__name__}")
    norm = raw.strip().lower()
    if norm not in _VALID_POLICIES:
        raise ValueError(
            f"Unsupported on_unsupported policy {raw!r}; expected one of {tuple(sorted(_VALID_POLICIES))}"
        )
    return norm  # type: ignore[return-value]


def _resolve_profile_key(model: Any, profile: str) -> str:
    if isinstance(profile, str) and profile.strip().lower() != "auto":
        key = profile.strip().lower()
        if key in MODEL_SUPPORT_MATRIX:
            return key
    if isinstance(model, str):
        key = model.strip().lower()
        if key in MODEL_SUPPORT_MATRIX:
            return key
    from invariant_kernel.vllm import resolve_model_profile

    return resolve_model_profile(model, profile=profile)


def check_support(
    model: Any,
    *,
    device: Any = None,
    sm: int | None = None,
    profile: str = "auto",
) -> SupportReport:
    """Preflight check whether ``model`` is supported on ``device`` / ``sm`` (0-CUDA when ``sm`` is set)."""
    resolved = _resolve_profile_key(model, profile)
    spec = get_model_support_spec(resolved)
    effective_sms = spec.resolved_supported_sms()
    declared_sms = tuple(sorted(effective_sms))
    current_sm = int(sm) if sm is not None else active_sm(device)

    if current_sm <= 0:
        return SupportReport(
            supported=False,
            profile=resolved,
            current_sm=0,
            supported_sms=declared_sms,
            missing_ops=(),
            reason="CUDA is not available",
        )

    prof = get_arch_profile(current_sm)
    family_ops = spec.required_ops_by_family.get(prof.family, ()) if prof is not None else ()
    missing_ops = tuple(
        f"{pkg}.{op}"
        for pkg, op in (spec.required_ops + family_ops)
        if current_sm not in probe_backend_sms(pkg, op)
    )
    reg_sms = registered_sms()

    reasons: list[str] = []
    if current_sm not in reg_sms:
        reasons.append(f"sm_{current_sm} has no registered arch_profile")
    if current_sm not in effective_sms:
        reasons.append(f"model {resolved!r} declares supported_sms={declared_sms}")
    if missing_ops:
        reasons.append(f"missing op backends: {', '.join(missing_ops)}")

    supported = not reasons
    return SupportReport(
        supported=supported,
        profile=resolved,
        current_sm=current_sm,
        supported_sms=declared_sms,
        missing_ops=missing_ops,
        reason="ok" if supported else "; ".join(reasons),
    )


def enforce_model_support(
    model: Any = None,
    *,
    profile: str = "auto",
    device: Any = None,
    sm: int | None = None,
    on_unsupported: str | None = None,
) -> SupportReport | None:
    """Enforce ``on_unsupported`` policy before weight load or kernel patching.

    When ``model is None`` and ``profile == 'auto'``, verifies that at least one
    registered model supports the active SM (for model-agnostic entrypoints).
    Returns ``None`` on CPU-only hosts when ``sm`` is omitted; raises under
    ``strict`` (default) or warns and returns the unsupported report under ``fallback``.
    """
    policy = resolve_on_unsupported_policy(on_unsupported)
    resolved_sm = int(sm) if sm is not None else active_sm(device)
    if sm is None and resolved_sm <= 0:
        return None

    if model is None and profile == "auto":
        supported_union = tuple(
            sorted({s for spec in MODEL_SUPPORT_MATRIX.values() for s in spec.resolved_supported_sms()})
        )
        ok = resolved_sm in registered_sms() and resolved_sm in supported_union
        report = SupportReport(
            supported=ok,
            profile="",
            current_sm=resolved_sm,
            supported_sms=supported_union,
            missing_ops=(),
            reason="ok" if ok else f"supported_sms={supported_union}",
        )
    else:
        report = check_support(model, device=device, sm=resolved_sm, profile=profile)
    if report.supported:
        return report

    if policy == "strict":
        raise UnsupportedArchitectureError(
            profile=report.profile or None,
            current_sm=report.current_sm,
            supported_sms=report.supported_sms,
            missing_ops=report.missing_ops,
            hint=(
                "Pass on_unsupported='fallback' "
                f"(or set {ON_UNSUPPORTED_ENV_VAR}=fallback) to run native non-0-ULP kernels."
            ),
        )

    target = f"model {report.profile!r}" if report.profile else "any model"
    warnings.warn(
        f"Invariant Kernel does not support {target} on sm_{report.current_sm} "
        f"({report.reason}). Falling back to native non-0-ULP execution because "
        "on_unsupported='fallback' was explicitly requested.",
        RuntimeWarning,
        stacklevel=3,
    )
    return report


__all__ = [
    "MODEL_SUPPORT_MATRIX",
    "ON_UNSUPPORTED_ENV_VAR",
    "ModelSupportSpec",
    "OnUnsupportedPolicy",
    "SupportReport",
    "UnsupportedArchitectureError",
    "check_support",
    "enforce_model_support",
]
