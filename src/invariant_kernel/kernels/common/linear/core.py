# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Architecture-neutral Level-3 linear entrypoint and per-SM schedule table router.

Pure-Python and zero-CUDA at import time:
- Routes dense linear execution along ``<op>_sm<N>.py`` (and legacy ``sm100_core.py``).
- Separates per-GPU tuning schedules (``dispatch_by_sm``) from shared kernel code so
  same-family GPUs (e.g. SM100 B200 vs SM103 B300) swap tables without duplicating kernels.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..arch_dispatch import ArchDispatcher

LinearScheduleTable = Mapping[tuple[int, int], tuple[tuple[int, str], ...]]

_LINEAR_CORE_DISPATCH = ArchDispatcher.from_convention(
    "invariant_kernel.kernels.common.linear",
    "core",
    "run_linear_into",
    name="linear.core",
    by_sm={100: "invariant_kernel.kernels.common.linear.sm100_core:run_sm100_spec_into"},
)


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


def run_linear_into(
    hidden_states: Any,
    weight: Any,
    output: Any,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Dispatch dense linear execution to the active architecture backend."""
    impl = _LINEAR_CORE_DISPATCH.resolve(hidden_states.device)
    return impl(hidden_states, weight, output, *args, **kwargs)


__all__ = [
    "LinearScheduleTable",
    "build_schedule_dispatcher",
    "run_linear_into",
]
