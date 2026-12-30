# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Stage 1 (§2): Repo operator classification, AST dependency graph, and static lockfile index."""
from __future__ import annotations

from tools.kernel_sol_opt.step1_topology.graph import compute_live_impact_files
from tools.kernel_sol_opt.step1_topology.index import (
    DEFAULT_INDEX_RELPATH,
    diff_dependency_index,
    extract_dependency_index,
    write_dependency_index,
)

__all__ = [
    "DEFAULT_INDEX_RELPATH",
    "compute_live_impact_files",
    "diff_dependency_index",
    "extract_dependency_index",
    "write_dependency_index",
]
