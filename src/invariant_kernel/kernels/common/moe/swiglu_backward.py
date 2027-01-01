# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Architecture-neutral Level-3 entrypoint for routed SwiGLU/SiTU MoE backward.

Pure-Python and zero-CUDA at import time. Routes via ``ArchDispatcher`` to
``swiglu_backward_sm<N>.py`` (and legacy ``sm100_swiglu_backward.py``) so future
Hopper/Rubin backends plug in without touching callers or Blackwell kernels.
"""

from __future__ import annotations

import inspect
import math
from typing import Any

from .. import arch as _arch
from ..arch_dispatch import ArchDispatcher


def _validate_swiglu_limit(swiglu_limit: float) -> float:
    if isinstance(swiglu_limit, bool) or not isinstance(swiglu_limit, (int, float)):
        raise ValueError(f"swiglu_limit must be a finite non-negative number, got {swiglu_limit!r}")
    limit = float(swiglu_limit)
    if not math.isfinite(limit) or limit < 0.0:
        raise ValueError(f"swiglu_limit must be a finite non-negative number, got {swiglu_limit!r}")
    return limit


@_arch._dynamo_constant
def _impl_accepts_swiglu_limit(impl: Any) -> bool:
    try:
        params = inspect.signature(impl).parameters
    except (TypeError, ValueError):
        return False
    return "swiglu_limit" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _attach_swiglu_limit(impl: Any, kwargs: dict[str, Any], limit: float) -> None:
    if limit == 0.0:
        return
    if not _impl_accepts_swiglu_limit(impl):
        name = getattr(impl, "__qualname__", repr(impl))
        raise NotImplementedError(f"{name} does not support non-zero swiglu_limit={limit}")
    kwargs["swiglu_limit"] = limit

_SWIGLU_BWD_DISPATCH = ArchDispatcher.from_convention(
    "invariant_kernel.kernels.common.moe",
    "swiglu_backward",
    "swiglu_moe_backward",
    name="moe.swiglu_backward",
    by_sm={
        90: "invariant_kernel.kernels.common.moe.swiglu_sm90:_sm90_dispatch_swiglu_moe_backward",
        100: "invariant_kernel.kernels.common.moe.sm100_swiglu_backward:sm100_swiglu_moe_backward",
    },
)
_SWIGLU_BWD_FROM_STATE_DISPATCH = ArchDispatcher.from_convention(
    "invariant_kernel.kernels.common.moe",
    "swiglu_backward",
    "swiglu_moe_backward_from_state",
    name="moe.swiglu_backward_from_state",
    by_sm={
        90: "invariant_kernel.kernels.common.moe.swiglu_sm90:_sm90_dispatch_swiglu_moe_backward_from_state",
        100: "invariant_kernel.kernels.common.moe.sm100_swiglu_backward:sm100_swiglu_moe_backward_from_state",
    },
)


def swiglu_moe_backward(
    hidden: Any,
    w13: Any,
    w2: Any,
    weights: Any,
    grad_output: Any,
    ids: Any,
    needs: tuple[bool, bool, bool, bool] = (True, True, True, True),
    *,
    dw13_dtype: Any = None,
    dw2_dtype: Any = None,
    token_chunk: int | None = None,
    direct_accumulation: bool = True,
    expert_offset: int = 0,
    act: int | str = "swiglu",
    gate_softcap: float | None = None,
    up_softcap: float | None = None,
    swiglu_limit: float = 0.0,
) -> tuple[Any, ...]:
    """Compute routed SwiGLU/SiTU MoE gradients ``(dx, dw13, dw2, droute)`` via L3 dispatch."""
    limit = _validate_swiglu_limit(swiglu_limit)
    if not any(needs):
        return (None, None, None, None)
    if not getattr(hidden, "is_cuda", False):
        raise ValueError("SwiGLU MoE backward requires CUDA hidden states")
    impl = _SWIGLU_BWD_DISPATCH.resolve(hidden.device)
    kwargs: dict[str, Any] = {
        "dw13_dtype": dw13_dtype,
        "dw2_dtype": dw2_dtype,
        "token_chunk": token_chunk,
        "direct_accumulation": direct_accumulation,
        "expert_offset": expert_offset,
        "act": act,
        "gate_softcap": gate_softcap,
        "up_softcap": up_softcap,
    }
    _attach_swiglu_limit(impl, kwargs, limit)
    return impl(hidden, w13, w2, weights, grad_output, ids, needs, **kwargs)


def swiglu_moe_backward_from_state(
    state: Any,
    grad_output: Any,
    needs: tuple[bool, bool, bool, bool] = (True, True, True, True),
    *,
    dw_dtype: Any = None,
    droute_dtype: Any = None,
    release_state: bool = False,
    act: int | str = "swiglu",
    gate_softcap: float | None = None,
    up_softcap: float | None = None,
    swiglu_limit: float = 0.0,
) -> tuple[Any, ...]:
    """Run unchunked SwiGLU/SiTU MoE backward reusing forward_with_state outputs via L3 dispatch."""
    limit = _validate_swiglu_limit(swiglu_limit)
    hidden = state[0]
    if not any(needs):
        if release_state and isinstance(state, list):
            for idx in range(len(state)):
                state[idx] = None
        return (None, None, None, None)
    if not getattr(hidden, "is_cuda", False):
        raise ValueError("SwiGLU MoE backward requires CUDA hidden states")
    impl = _SWIGLU_BWD_FROM_STATE_DISPATCH.resolve(hidden.device)
    kwargs: dict[str, Any] = {
        "droute_dtype": droute_dtype,
        "release_state": release_state,
        "act": act,
        "gate_softcap": gate_softcap,
        "up_softcap": up_softcap,
    }
    if dw_dtype is not None:
        kwargs["dw_dtype"] = dw_dtype
    _attach_swiglu_limit(impl, kwargs, limit)
    return impl(state, grad_output, needs, **kwargs)


__all__ = [
    "swiglu_moe_backward",
    "swiglu_moe_backward_from_state",
]
