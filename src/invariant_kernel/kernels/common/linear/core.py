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


__all__ = [
    "LinearScheduleTable",
    "build_schedule_dispatcher",
]
