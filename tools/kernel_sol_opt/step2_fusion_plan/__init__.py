# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Stage 2 (§3): 2D/3D fusion candidate mining, 4-tier DAG assembly, and 2D||3D config emission."""
from __future__ import annotations

from tools.kernel_sol_opt.step2_fusion_plan.builder import build_dependency_plan
from tools.kernel_sol_opt.step2_fusion_plan.fusion_mine import (
    discover_existing_fused_kernels,
    mine_static_fusion_candidates,
    mine_trace_fusion_candidates,
)
from tools.kernel_sol_opt.step2_fusion_plan.parallel import derive_parallel_3d_candidates
from tools.kernel_sol_opt.step2_fusion_plan.render_plan import render_plan_html
from tools.kernel_sol_opt.step2_fusion_plan.scope import (
    audit_kernel_coverage,
    emit_config_from_plan,
    slice_plan_by_scope,
)

__all__ = [
    "audit_kernel_coverage",
    "build_dependency_plan",
    "derive_parallel_3d_candidates",
    "discover_existing_fused_kernels",
    "emit_config_from_plan",
    "mine_static_fusion_candidates",
    "mine_trace_fusion_candidates",
    "render_plan_html",
    "slice_plan_by_scope",
]
