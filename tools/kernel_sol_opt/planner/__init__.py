# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Live AST + parallelism-driven optimization planner (python -m tools.kernel_sol_opt plan)."""
from __future__ import annotations

from tools.kernel_sol_opt.planner.builder import build_dependency_plan
from tools.kernel_sol_opt.planner.fusion_mine import (
    discover_existing_fused_kernels,
    mine_static_fusion_candidates,
    mine_trace_fusion_candidates,
)
from tools.kernel_sol_opt.planner.graph import compute_live_impact_files
from tools.kernel_sol_opt.planner.parallel import derive_parallel_3d_candidates
from tools.kernel_sol_opt.planner.scope import (
    audit_kernel_coverage,
    emit_config_from_plan,
    slice_plan_by_scope,
)

__all__ = [
    "audit_kernel_coverage",
    "build_dependency_plan",
    "compute_live_impact_files",
    "derive_parallel_3d_candidates",
    "discover_existing_fused_kernels",
    "emit_config_from_plan",
    "mine_static_fusion_candidates",
    "mine_trace_fusion_candidates",
    "slice_plan_by_scope",
]
