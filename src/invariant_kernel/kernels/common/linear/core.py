# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Architecture-neutral Level-3 linear schedule table router.

Pure-Python and zero-CUDA at import time: separates per-GPU tuning schedules
(``dispatch_by_sm``) from shared kernel code so same-family GPUs (e.g. SM100
B200 vs SM103 B300) swap tables without duplicating kernels.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..arch_dispatch import ArchDispatcher

LinearScheduleTable = Mapping[tuple[int, int], tuple[tuple[int, str], ...]]


def build_schedule_dispatcher(
    model_name: str,
    default_table: LinearScheduleTable,
    *,
    base_sm: int = 100,
    dispatch_by_sm: Mapping[int, LinearScheduleTable] | None = None,
) -> ArchDispatcher | None:
    """Build a bind-once per-SM schedule table dispatcher when per-SM overrides are supplied."""
    if not dispatch_by_sm:
        return None
    by_sm: dict[int, Any] = {int(base_sm): (lambda t=default_table: t)}
    for sm, table in dispatch_by_sm.items():
        by_sm[int(sm)] = (lambda t=table: t)
    return ArchDispatcher(
        name=f"linear.dispatch_table.{model_name}",
        by_sm=by_sm,
        cpu_fallback=(lambda t=default_table: t),
    )


def _sm100_bf16_linear_into(
    x_2d: Any,
    weight: Any,
    out_2d: Any,
    *,
    sm100_fn: Any = None,
    **kwargs: Any,
) -> Any:
    if sm100_fn is None:
        raise ValueError("bf16_linear_into requires an explicit sm100_fn callable on SM100/SM103")
    if not callable(sm100_fn):
        raise TypeError(f"bf16_linear_into sm100_fn must be callable, got {type(sm100_fn).__name__}")
    return sm100_fn(x_2d, weight, out_2d, **kwargs)


def _sm100_bf16_ktree_linear_into(
    x_2d: Any,
    weight: Any,
    out_2d: Any,
    *,
    sm100_fn: Any = None,
    **kwargs: Any,
) -> Any:
    if sm100_fn is None:
        raise ValueError("bf16_ktree_linear_into requires an explicit sm100_fn callable on SM100/SM103")
    if not callable(sm100_fn):
        raise TypeError(f"bf16_ktree_linear_into sm100_fn must be callable, got {type(sm100_fn).__name__}")
    return sm100_fn(x_2d, weight, out_2d, **kwargs)


_BF16_LINEAR_INTO_DISPATCH = ArchDispatcher.from_convention(
    "invariant_kernel.kernels.common.linear",
    "core",
    "bf16_linear_into",
    name="linear.bf16_into",
    by_sm={100: _sm100_bf16_linear_into},
)
_BF16_KTREE_LINEAR_INTO_DISPATCH = ArchDispatcher.from_convention(
    "invariant_kernel.kernels.common.linear",
    "core",
    "bf16_ktree_linear_into",
    name="linear.bf16_ktree_into",
    by_sm={100: _sm100_bf16_ktree_linear_into},
)


def bf16_linear_into(
    x_2d: Any,
    weight: Any,
    out_2d: Any,
    *,
    sm100_fn: Any = None,
    **kwargs: Any,
) -> Any:
    """Dispatch BF16 2D linear ``x_2d @ weight.T -> out_2d`` via L3 ``ArchDispatcher``."""
    if not getattr(x_2d, "is_cuda", False):
        raise ValueError("bf16_linear_into requires CUDA tensors")
    impl = _BF16_LINEAR_INTO_DISPATCH.resolve(x_2d.device)
    if impl is _sm100_bf16_linear_into:
        return impl(x_2d, weight, out_2d, sm100_fn=sm100_fn, **kwargs)
    return impl(x_2d, weight, out_2d, **kwargs)


def bf16_ktree_linear_into(
    x_2d: Any,
    weight: Any,
    out_2d: Any,
    *,
    sm100_fn: Any = None,
    **kwargs: Any,
) -> Any:
    """Dispatch K-tree BF16 2D linear ``x_2d @ weight.T -> out_2d`` via L3 ``ArchDispatcher``."""
    if not getattr(x_2d, "is_cuda", False):
        raise ValueError("bf16_ktree_linear_into requires CUDA tensors")
    impl = _BF16_KTREE_LINEAR_INTO_DISPATCH.resolve(x_2d.device)
    if impl is _sm100_bf16_ktree_linear_into:
        return impl(x_2d, weight, out_2d, sm100_fn=sm100_fn, **kwargs)
    return impl(x_2d, weight, out_2d, **kwargs)


__all__ = [
    "LinearScheduleTable",
    "bf16_ktree_linear_into",
    "bf16_linear_into",
    "build_schedule_dispatcher",
]
