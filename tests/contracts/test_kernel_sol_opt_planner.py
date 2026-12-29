# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contract tests for ``tools.kernel_sol_opt.planner`` (0-orphan, 4-tier DAG, 4-scope slicing)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.impact_test_selector import MODEL_FAMILIES
from tools.kernel_sol_opt.config import load_kso_config
from tools.kernel_sol_opt.planner import (
    build_dependency_plan,
    emit_config_from_plan,
    mine_trace_fusion_candidates,
    slice_plan_by_scope,
)
from tools.kernel_sol_opt.state import init_window_state, select_next

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def repo_plan() -> dict:
    """Single cached live zero-topology plan for the repository (avoids repeated AST walks)."""
    return build_dependency_plan(REPO_ROOT, gpu="b200")


@pytest.mark.contract
def test_zero_orphan_kernel_and_integration_coverage(repo_plan: dict) -> None:
    """Every production kernel and shared 3D comm bridge must map to a tunable candidate."""
    cov = repo_plan["coverage_audit"]
    assert cov["zero_orphan_ok"] is True, f"Uncovered files: {cov}"
    assert cov["uncovered_kernel_files"] == []
    assert cov["uncovered_integration_kernels"] == []
    assert cov["covered_kernel_files"] == cov["total_kernel_files"] >= 190
    assert "src/invariant_kernel/integrations/vllm/symm_p2p.py" in cov["integration_kernel_files"]
    assert "src/invariant_kernel/integrations/vllm/copy_all_gather.py" in cov["integration_kernel_files"]
    assert len(repo_plan["comm_boundary_map"]) >= 20


@pytest.mark.contract
def test_discovered_models_match_impact_selector_families(repo_plan: dict) -> None:
    """Auto-discovered models stay in sync with ``tools.impact_test_selector.MODEL_FAMILIES``."""
    discovered = {m["id"] for m in repo_plan["models"]}
    assert set(MODEL_FAMILIES) <= discovered


@pytest.mark.contract
def test_four_tier_dag_monotonic_and_acyclic(repo_plan: dict) -> None:
    """Enforce ``base_2d || base_3d -> fused_2d -> fused_3d`` with zero cycles and dynamic critical-path priority."""
    cands = repo_plan["candidates_ordered"]
    by_id = {c["id"]: c for c in cands}
    rank = {"base_2d": 0, "base_3d": 0, "fused_2d": 1, "fused_3d": 2}
    for c in cands:
        st = c["layer_stage"]
        deps = c["depends_targets"]
        assert isinstance(c.get("unblocks_count"), int) and c["unblocks_count"] >= 0
        if st in ("base_2d", "base_3d"):
            assert deps == [], f"{c['id']} ({st}) must be a parallel root, got {deps}"
        elif st == "fused_2d":
            assert all(by_id[d]["layer_stage"] == "base_2d" for d in deps), f"{c['id']} bad deps={deps}"
        else:
            assert all(rank[by_id[d]["layer_stage"]] < rank[st] for d in deps), f"{c['id']} bad deps={deps}"

    # Dynamic critical-path priority: high-unblock bases (fp8_quant, rms_norm) automatically outrank 0-downstream bases
    p1_ids = [c["id"] for c in cands if c["phase"] == 1]
    assert by_id["common_fp8_quant"]["unblocks_count"] >= 5
    assert by_id["common_fp8_quant"]["priority"] == "P0"
    assert by_id["common_training_vision"]["unblocks_count"] == 0
    assert p1_ids.index("common_fp8_quant") < p1_ids.index("common_training_vision")
    assert p1_ids.index("common_rms_norm") < p1_ids.index("common_training_vision")


@pytest.mark.contract
def test_emitted_config_uses_valid_gate_commands_and_disjoint_windows(repo_plan: dict) -> None:
    """Generated v3 config uses valid CLI entrypoints and strictly disjoint 2D/3D ownership."""
    cfg = json.loads(emit_config_from_plan(repo_plan, window_tag="ci_plan", gpu="b200"))
    assert cfg["gates"]["L1_OP_2D"]["cmd"] == "python -m tools.kernel_benchmark campaign --help"
    assert cfg["gates"]["L2_OP_3D"]["cmd"].startswith("python -m tools.kernel_benchmark_3d ")
    by_tag = {w["tag"]: w for w in cfg["windows"]}
    w2d, w3d = by_tag["ci_plan_2d"], by_tag["ci_plan_3d"]
    assert not (set(w2d["owned_files"]) & set(w3d["owned_files"]))
    assert "ci_plan_2d" in w3d["depends_windows"]


@pytest.mark.contract
def test_scope_model_isolates_single_model_and_marks_shared_base(repo_plan: dict) -> None:
    """Trigger B (`--scope model`) climbs Model -> Base -> Fused with zero dangling deps & no qwen4 clone."""
    by_id = {c["id"]: c for c in repo_plan["candidates_ordered"]}
    # Shared kernel_dir deduplication: qwen4 shares qwen38 without cloning 33 files
    assert "excl_qwen4" not in by_id
    # Multi-subdir models split cleanly by 1st-level subdir & promote existing fused_2d kernels
    assert by_id["excl_gemma4_swa"]["layer_stage"] == "base_2d"
    assert by_id["excl_gemma4_swa_fused"]["layer_stage"] == "fused_2d"
    assert by_id["excl_gemma4_swa_fused"]["depends_targets"] == ["excl_gemma4_swa"]
    assert by_id["excl_qwen38_gr_fused"]["layer_stage"] == "fused_2d"
    assert "auto_fuse2d_sconv__gdn" in by_id

    for mid, expect_excl in (
        ("gemma4", "excl_gemma4_core"),
        ("qwen38", "excl_qwen38_core"),
        ("qwen4", "excl_qwen38_core"),
        ("glm5", "excl_glm5"),
        ("deepseek_v41", "excl_deepseek_v41"),
    ):
        pm = slice_plan_by_scope(repo_plan, scope="model", models=[mid])
        sel_ids = set(pm["scope_selection"]["selected_target_ids"])
        assert expect_excl in sel_ids
        for c in pm["candidates_ordered"]:
            dangling = [d for d in c["depends_targets"] if d not in sel_ids]
            assert dangling == [], f"{mid}:{c['id']} has dangling deps {dangling}"

    # Model-intersecting fused_2d deps: glm5 attn__rmsnorm binds excl_glm5, never common_fa4/vit_fa4
    glm5_by_id = {c["id"]: c for c in slice_plan_by_scope(repo_plan, scope="model", models=["glm5"])["candidates_ordered"]}
    assert "excl_glm5" in glm5_by_id["auto_fuse2d_attn__rmsnorm"]["depends_targets"]
    assert "common_fa4" not in glm5_by_id["auto_fuse2d_attn__rmsnorm"]["depends_targets"]

    pm = slice_plan_by_scope(repo_plan, scope="model", models=["deepseek_v41"])
    sel = set(pm["scope_selection"]["selected_target_ids"])
    assert "excl_gemma4_core" not in sel and "excl_qwen38_core" not in sel
    p1_acts = {c["trigger_action"] for c in pm["candidates_ordered"] if c["phase"] == 1 and c["fan_in"] >= 2}
    assert p1_acts == {"verify_new_shapes_only"}

    # Gemma4 has TP=1, EP=1, BF16-only (no FP8 FSDP2 AG) -> zero 3D targets
    gm = slice_plan_by_scope(repo_plan, scope="model", models=["gemma4"])
    assert all(c["layer_stage"] in ("base_2d", "fused_2d") for c in gm["candidates_ordered"])


@pytest.mark.contract
def test_scope_parallel_isolates_axis_and_lists_readonly_2d_refs(repo_plan: dict) -> None:
    """Trigger C (`--scope parallel`) AST-gates comm_3d, keeps virtual TP in fused_2d, and avoids SP/CP false positives."""
    by_id = {c["id"]: c for c in repo_plan["candidates_ordered"]}
    # Single-GPU virtual TP kernels (tp_tree_cute.py & common/ep_tree.py) have zero torch.distributed -> fused_2d
    assert by_id["common_fp8_tp_tree_cute"]["layer_stage"] == "fused_2d"
    assert {"common_fp8_linear", "common_fp8_quant"} <= set(by_id["common_fp8_tp_tree_cute"]["depends_targets"])
    assert by_id["common_ep_tree"]["layer_stage"] == "fused_2d"
    assert by_id["common_moe_ep_tree"]["layer_stage"] == "base_3d"
    # Small-ref precision convert stays separated from FP8 linear (TP) and FP8 MoE (EP)
    assert by_id["common_fp8_quant"]["base_class"] == "small_ref"
    assert by_id["common_fp8_small_m_cute"]["depends_targets"] == ["common_fp8_moe", "common_fp8_quant"]

    # SP and CP are not enabled in current repo configs -> must return 0 targets (no false promotion)
    assert slice_plan_by_scope(repo_plan, scope="parallel", axis=["sp"])["scope_selection"]["selected_target_ids"] == []
    assert slice_plan_by_scope(repo_plan, scope="parallel", axis=["cp"])["scope_selection"]["selected_target_ids"] == []

    # FSDP2 FP8 all-gather covers all 6 FP8+FSDP models (incl. qwen35/qwen38/qwen4)
    assert set(by_id["auto_fuse3d_fsdp2_fp8_allgather"]["models"]) == {
        "deepseek_v41",
        "glm5",
        "inkling2",
        "qwen35",
        "qwen38",
        "qwen4",
    }

    # Active inference TP axis stays pure TP (zero FSDP2 / virtual-TP / FP8-MoE leakage)
    tp = slice_plan_by_scope(repo_plan, scope="parallel", axis=["tp"])
    tp_ids = set(tp["scope_selection"]["selected_target_ids"])
    assert tp_ids == {
        "common_dist_p2p",
        "common_linear_tp_tree",
        "auto_fuse3d_tp_ar_residual_norm",
        "auto_fuse3d_tp_gemm_rs_bwd",
    }
    assert "common_fp8_tp_tree_cute" not in tp_ids
    assert "auto_fuse3d_fsdp2_fp8_allgather" not in tp_ids
    assert all(c["layer_stage"] in ("base_3d", "fused_3d") for c in tp["candidates_ordered"])
    assert {"common_linear", "common_fp8_linear"} <= set(tp["scope_selection"]["boundary_2d_refs"])
    assert "common_fp8_moe" not in tp["scope_selection"]["boundary_2d_refs"]
    assert "common_fp8_small_m_cute" not in tp["scope_selection"]["boundary_2d_refs"]
    assert "common_fa4" not in tp["scope_selection"]["boundary_2d_refs"]

    # Active EP axis stays pure EP (5 true distributed targets incl. shared dist_p2p + ep_down_combine; zero leakage)
    ep = slice_plan_by_scope(repo_plan, scope="parallel", axis=["ep"])
    assert set(ep["scope_selection"]["selected_target_ids"]) == {
        "common_dist_p2p",
        "common_moe_ep_tree",
        "common_moe_ep_all2all",
        "auto_fuse3d_ep_dispatch_fp8_gemm",
        "auto_fuse3d_ep_down_combine",
    }
    assert {"common_moe", "common_fp8_moe", "common_fp8_small_m_cute"} <= set(ep["scope_selection"]["boundary_2d_refs"])
    assert "common_fp8_linear" not in ep["scope_selection"]["boundary_2d_refs"]


@pytest.mark.contract
def test_sliced_scopes_never_deadlock_state_select_next(repo_plan: dict, tmp_path: Path) -> None:
    """Trigger B/C/D slices must prune depends_targets to sel_set so state.select_next never deadlocks."""
    slices = {
        "c_fsdp2": slice_plan_by_scope(repo_plan, scope="parallel", axis=["fsdp2"]),
        "c_ep": slice_plan_by_scope(repo_plan, scope="parallel", axis=["ep"]),
        "c_tp": slice_plan_by_scope(repo_plan, scope="parallel", axis=["tp"]),
        "d_rms": slice_plan_by_scope(
            repo_plan, scope="diff", changed_files=["src/invariant_kernel/kernels/common/rms_norm.py"]
        ),
        "b_qwen4": slice_plan_by_scope(repo_plan, scope="model", models=["qwen4"]),
    }
    for tag, sl in slices.items():
        sel_ids = set(sl["scope_selection"]["selected_target_ids"])
        assert sel_ids, f"{tag} unexpectedly empty"
        for c in sl["candidates_ordered"]:
            dangling = [d for d in c["depends_targets"] if d not in sel_ids]
            assert dangling == [], f"{tag}:{c['id']} has dangling deps {dangling}"
        cfg_p = tmp_path / f"{tag}.json"
        cfg_p.write_text(emit_config_from_plan(sl, window_tag=tag, gpu="b200"), encoding="utf-8")
        cfg = load_kso_config(cfg_p)
        # First runnable window in every slice must immediately pick >=1 ACTIVE target (zero deadlock)
        # AND never activate a target whose depends_targets are still unmet on day 0!
        first_w = cfg["windows"][0]
        init_window_state(cfg, first_w["tag"], session_id="contract_test")
        res = select_next(cfg, first_w["tag"], session_id="contract_test")
        assert len(res["active_targets"]) >= 1, f"{tag} deadlocked in select_next: {res}"
        t_deps = {str(t["id"]): list(t.get("depends_targets") or []) for t in first_w["targets"]}
        for act_key in res["active_targets"]:
            act_tid = act_key.split("::", 1)[0]
            assert t_deps.get(act_tid, []) == [], f"{tag} jumped the gun on dependent target {act_tid}: {t_deps[act_tid]}"


@pytest.mark.contract
def test_scope_diff_cascades_cleanly_without_cross_model_leaks(repo_plan: dict) -> None:
    """Trigger D (`--scope diff`) isolates vit_fa4, cascades rms_norm -> TP, and seeds integrations/ 1-hop."""
    vit = set(
        slice_plan_by_scope(
            repo_plan, scope="diff", changed_files=["src/invariant_kernel/kernels/common/vit_fa4.py"]
        )["scope_selection"]["selected_target_ids"]
    )
    assert {"common_vit_fa4", "excl_deepseek_v41", "excl_inkling2"} <= vit
    assert "auto_fuse3d_fsdp2_fp8_allgather" not in vit
    assert "common_moe_ep_all2all" not in vit
    assert "excl_gemma4_core" not in vit and "excl_qwen35_core" not in vit

    rms = set(
        slice_plan_by_scope(
            repo_plan, scope="diff", changed_files=["src/invariant_kernel/kernels/common/rms_norm.py"]
        )["scope_selection"]["selected_target_ids"]
    )
    assert {"common_rms_norm", "auto_fuse2d_rmsnorm__fp8_quant", "auto_fuse3d_tp_ar_residual_norm"} <= rms
    assert "auto_fuse3d_fsdp2_fp8_allgather" not in rms
    assert "common_moe_ep_tree" not in rms and "common_dist_p2p" not in rms

    helper = slice_plan_by_scope(
        repo_plan, scope="diff", changed_files=["src/invariant_kernel/kernels/common/cute_ptx_math.py"]
    )["scope_selection"]["selected_target_ids"]
    assert len(helper) >= 10 and "common_rms_norm" in helper

    # Editing an integration comm hook (vllm/qwen3_8/tp.py) seeds its directly imported targets via 1-hop fallback
    vllm_tp = slice_plan_by_scope(
        repo_plan, scope="diff", changed_files=["src/invariant_kernel/integrations/vllm/qwen3_8/tp.py"]
    )["scope_selection"]["selected_target_ids"]
    assert len(vllm_tp) >= 1

    # Editing vllm/moe_streams.py directly selects the MoE dual-stream overlap candidate
    moe_streams = slice_plan_by_scope(
        repo_plan, scope="diff", changed_files=["src/invariant_kernel/integrations/vllm/moe_streams.py"]
    )["scope_selection"]["selected_target_ids"]
    assert "auto_fuse2d_moe_dual_stream_overlap" in moe_streams

    # Editing a 3D kernel (ep_all2all.py) must NEVER flow backward into 2D targets
    ep3d = set(
        slice_plan_by_scope(
            repo_plan, scope="diff", changed_files=["src/invariant_kernel/kernels/common/moe/ep_all2all.py"]
        )["scope_selection"]["selected_target_ids"]
    )
    assert "common_moe_ep_all2all" in ep3d
    assert "excl_qwen38_core" not in ep3d
    assert "auto_fuse2d_swiglu_act__fp8_quant" not in ep3d


@pytest.mark.contract
def test_synthetic_repo_zero_topology_trace_and_optional_override(tmp_path: Path) -> None:
    """Synthetic-repo test covering 3-layer derivation, strict Trace audit, extends:/ulysses SP, fail-closed B, and --topology."""
    syn = tmp_path / "demo_repo"
    for rel, code in {
        "src/demo_pkg/__init__.py": "",
        "src/demo_pkg/kernels/common/rms_norm.py": "def rms_norm(x): return x\n",
        "src/demo_pkg/kernels/common/rope.py": "def apply_rope(x): return x\n",
        "src/demo_pkg/kernels/common/fa4_attn.py": "def fa4_attn(q, k, v): return q\n",
        "src/demo_pkg/kernels/common/_private_helper.py": "def helper(x): return x\n",
        "src/demo_pkg/kernels/beta/custom_op.py": "def custom_op(x): return x\n",
        "src/demo_pkg/integrations/vllm/alpha/modeling.py": (
            "from demo_pkg.kernels.common.rms_norm import rms_norm\n"
            "from demo_pkg.kernels.common.rope import apply_rope\n"
            "from demo_pkg.kernels.common.fa4_attn import fa4_attn\n"
            "class Alpha:\n"
            "    def forward(self, x):\n"
            "        h = rms_norm(x)\n"
            "        q = apply_rope(h)\n"
            "        return fa4_attn(q, q, q)\n"
        ),
        "src/demo_pkg/integrations/vllm/beta/modeling.py": (
            "from demo_pkg.kernels.beta.custom_op import custom_op\n"
            "class Beta:\n"
            "    def forward(self, x): return custom_op(x)\n"
        ),
        "configs/rl/arms/base_arm.yaml": "ulysses_parallel_size: 4\n",
        "configs/rl/arms/child_arm.yaml": "extends:\n  - arms/base_arm\n",
        "configs/rl/models/alpha.yaml": "defaults:\n  - arms/child_arm\ncontext_parallel_size: 4\ntensor_model_parallel_size: 1\n",
    }.items():
        p = syn / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(code, encoding="utf-8")

    trace_p = tmp_path / "trace.json"
    trace_p.write_text(
        json.dumps(
            {
                "traceEvents": [
                    {"ph": "X", "cat": "kernel", "name": "rms_norm_fwd_kernel", "ts": 0, "dur": 400, "tid": 1},
                    {"ph": "X", "cat": "kernel", "name": "cutlass_nvfp4_gemm_custom", "ts": 405, "dur": 600, "tid": 1},
                    {"ph": "X", "cat": "kernel", "name": "rms_norm_fwd_kernel", "ts": 1020, "dur": 400, "tid": 1},
                    {"ph": "X", "cat": "kernel", "name": "cutlass_nvfp4_gemm_custom", "ts": 1425, "dur": 600, "tid": 1},
                    {"ph": "X", "cat": "kernel", "name": "triton_new_untracked_foo_bar", "ts": 2040, "dur": 600, "tid": 1},
                ]
            }
        ),
        encoding="utf-8",
    )
    plan = build_dependency_plan(syn, gpu="b200", trace_path=trace_p)
    assert plan["derivation_mode"] == "zero_topology_ast_parallel"
    # Unified _* helper exemption keeps zero_orphan_ok=True even with common/_private_helper.py
    assert plan["coverage_audit"]["zero_orphan_ok"] is True
    fids = {f["id"] for f in plan["fusion_candidates"]}
    assert {
        "auto_fuse2d_rmsnorm__rope",
        "auto_fuse2d_rope__attn",
        "auto_fuse3d_cp_ring_attn",
        "auto_fuse3d_sp_allgather_attn",
    } <= fids
    # When YAML enables CP=4 and inherits ulysses_parallel_size=4 via extends:, Trigger C selects both cleanly
    cp_slice = slice_plan_by_scope(plan, scope="parallel", axis=["cp"])
    assert cp_slice["scope_selection"]["selected_target_ids"] == ["auto_fuse3d_cp_ring_attn"]
    assert "common_fa4_attn" in cp_slice["scope_selection"]["boundary_2d_refs"]
    sp_slice = slice_plan_by_scope(plan, scope="parallel", axis=["sp"])
    assert sp_slice["scope_selection"]["selected_target_ids"] == ["auto_fuse3d_sp_allgather_attn"]

    # Model without YAML config (beta) must fail-closed on 3D targets and emit a warning
    beta_slice = slice_plan_by_scope(plan, scope="model", models=["beta"])
    assert all(c["layer_stage"] in ("base_2d", "fused_2d") for c in beta_slice["candidates_ordered"])
    assert beta_slice["scope_selection"]["warnings"]

    # Strict word-boundary Trace audit catches adversarial untracked kernels without false-swallowing
    unmapped = {u["kernel"] for u in plan["coverage_audit"]["unmapped_trace_hot_kernels"]}
    assert "cutlass_nvfp4_gemm_custom" in unmapped
    assert "new_untracked_foo_bar" in unmapped
    assert not any("rms_norm" in k for k in unmapped)

    # Trace hotspot fusion candidate (>=5% GPU share) keeps pair_share_pct and P0 in candidates_ordered
    trace_cands = [c for c in plan["candidates_ordered"] if c["id"].startswith("trace_fuse_")]
    assert trace_cands and trace_cands[0]["pair_share_pct"] >= 5.0
    assert trace_cands[0]["priority"] == "P0"

    # Optional --topology TOML override preserves explicit fields including priority
    topo_p = tmp_path / "override.toml"
    topo_p.write_text(
        'package = "demo_pkg"\n'
        '[[shared_modules]]\nid = "rms_custom"\nname = "RMS"\ncategory = "single_2d"\n'
        'patterns = ["common/rms_norm.py"]\nl2_regime = "hot_l2"\npriority = "P2"\n',
        encoding="utf-8",
    )
    plan_ov = build_dependency_plan(syn, gpu="b200", topology_path=topo_p)
    assert any(
        c["id"] == "rms_custom" and c["l2_regime"] == "hot_l2" and c["priority"] == "P2"
        for c in plan_ov["candidates_ordered"]
    )


@pytest.mark.contract
def test_static_fusion_marks_ssa_branches_without_if_else_false_positives(tmp_path: Path) -> None:
    """SSA branch tagging flags fan-out/residual consumers while keeping linear chains and if/else clean."""
    syn = tmp_path / "branch_repo"
    for rel, code in {
        "src/demo_pkg/__init__.py": "",
        "src/demo_pkg/kernels/common/rms_norm.py": "def rms_norm(x): return x\n",
        "src/demo_pkg/kernels/common/rope.py": "def apply_rope(x): return x\n",
        "src/demo_pkg/kernels/common/linear.py": "def q_proj(x): return x\ndef k_proj(x): return x\ndef v_proj(x): return x\ndef down_proj(x): return x\ndef out_proj(x): return x\n",
        "src/demo_pkg/kernels/common/conv.py": "def causal_conv(x): return x\n",
        "src/demo_pkg/kernels/common/gdn.py": "def gdn_chunk(x): return x\n",
        "src/demo_pkg/kernels/common/swiglu.py": "def swiglu(x): return x\n",
        "src/demo_pkg/integrations/vllm/alpha/modeling.py": (
            "from demo_pkg.kernels.common.rms_norm import rms_norm\n"
            "from demo_pkg.kernels.common.rope import apply_rope\n"
            "from demo_pkg.kernels.common.linear import q_proj, k_proj, v_proj, down_proj, out_proj\n"
            "from demo_pkg.kernels.common.conv import causal_conv\n"
            "from demo_pkg.kernels.common.gdn import gdn_chunk\n"
            "from demo_pkg.kernels.common.swiglu import swiglu\n"
            "class Alpha:\n"
            "    def qkv_forward(self, x):\n"
            "        h = rms_norm(x)\n"
            "        q = q_proj(h)\n"
            "        k = k_proj(h)\n"
            "        v = v_proj(h)\n"
            "        return q, k, v\n"
            "    def residual_forward(self, x):\n"
            "        r = rms_norm(x)\n"
            "        y = apply_rope(r)\n"
            "        return y + r\n"
            "    def linear_chain_forward(self, x):\n"
            "        c = causal_conv(x)\n"
            "        return gdn_chunk(c)\n"
            "    def exclusive_arm_forward(self, x, flag):\n"
            "        s = swiglu(x)\n"
            "        if flag:\n"
            "            return down_proj(s)\n"
            "        else:\n"
            "            return out_proj(s)\n"
        ),
    }.items():
        p = syn / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(code, encoding="utf-8")

    plan = build_dependency_plan(syn, gpu="b200")
    by_id = {c["id"]: c for c in plan["candidates_ordered"]}
    # Q/K/V fan-out marks rmsnorm -> linear as branched with all 3 projections
    assert by_id["auto_fuse2d_rmsnorm__linear"]["has_branch"] is True
    assert {"linear:q_proj", "linear:k_proj", "linear:v_proj"} <= set(
        by_id["auto_fuse2d_rmsnorm__linear"]["branch_consumers"]
    )
    # Residual bypass `y + r` marks rmsnorm -> rope as branched
    assert by_id["auto_fuse2d_rmsnorm__rope"]["has_branch"] is True
    assert any(c.startswith("return:") for c in by_id["auto_fuse2d_rmsnorm__rope"]["branch_consumers"])
    # Straight single-consumer chain stays unbranched
    assert by_id["auto_fuse2d_sconv__gdn"]["has_branch"] is False
    assert by_id["auto_fuse2d_sconv__gdn"]["branch_consumers"] == []
    # Mutually exclusive if/else arms must not trigger a false branch
    assert by_id["auto_fuse2d_swiglu_act__linear"]["has_branch"] is False


@pytest.mark.contract
def test_trace_fusion_keeps_sub_1pct_small_op_chain_and_ranks_by_est_saved(tmp_path: Path) -> None:
    """Default trace mining retains <1% repeated small-op chains and ranks by est_total_saved_us."""
    events = [{"ph": "X", "cat": "kernel", "name": "heavy_gemm_main", "ts": 0, "dur": 98000, "tid": 1}]
    ts = 100000
    # 10 repeated tiny pairs (~0.3% share total, yet est_total_saved_us = 10 * (12 + 4) = 160 us)
    for _ in range(10):
        events.append({"ph": "X", "cat": "kernel", "name": "rms_norm_small", "ts": ts, "dur": 12, "tid": 1})
        events.append({"ph": "X", "cat": "kernel", "name": "fp8_quant_small", "ts": ts + 16, "dur": 18, "tid": 1})
        ts += 100
    # 2 low-saving pairs (~0.06% share, est_total_saved_us = 2 * (10 + 2) = 24 us)
    for _ in range(2):
        events.append({"ph": "X", "cat": "kernel", "name": "rope_tiny", "ts": ts, "dur": 10, "tid": 1})
        events.append({"ph": "X", "cat": "kernel", "name": "silu_tiny", "ts": ts + 12, "dur": 20, "tid": 1})
        ts += 100
    trace_p = tmp_path / "small_chain_trace.json"
    trace_p.write_text(json.dumps({"traceEvents": events}), encoding="utf-8")

    res_default = mine_trace_fusion_candidates(trace_p)
    cands = res_default["candidates"]
    assert len(cands) == 2
    assert cands[0]["id"] == "trace_fuse_rms_norm_small__fp8_quant_small"
    assert cands[0]["pair_share_pct"] < 1.0
    assert cands[0]["est_delta_t_us"] == 16.0
    assert cands[0]["est_total_saved_us"] == 160.0
    assert cands[0]["est_total_saved_us"] > cands[1]["est_total_saved_us"]

    # Explicit min_pair_share_pct still acts as an optional noise floor when requested
    res_filtered = mine_trace_fusion_candidates(trace_p, min_pair_share_pct=1.0)
    assert res_filtered["candidates"] == []


@pytest.mark.contract
def test_planner_chains_and_placement(repo_plan: dict, tmp_path: Path) -> None:
    """Verify AST Bug #3 fixes, maximal-chain subsumption, horizontal_fuse/batch, U2 small_ref, and placement."""
    by_id = {c["id"]: c for c in repo_plan["candidates_ordered"]}
    # #3: down_proj.to_local() must NOT pollute linear__fp8_quant
    assert "auto_fuse2d_linear__fp8_quant" not in by_id
    # #4: existing fused kernels carry fusion_state='already_fused' & 3D duplicate ep_hier is deduplicated
    assert by_id["common_linear_tp_tree"]["fusion_state"] == "already_fused"
    assert by_id["common_moe_ep_all2all"]["fusion_state"] == "already_fused"
    assert by_id["common_moe_ep_hier_all2all"]["fusion_state"] == "already_fused"
    assert "auto_fuse3d_ep_hier_nvlink_ib" not in by_id
    # Model-exclusive qwen35/norm_rope.py must NOT falsely mark multi-model rmsnorm__rope as already_fused
    assert by_id["auto_fuse2d_rmsnorm__rope"]["fusion_state"] == "unfused"
    assert by_id["auto_fuse2d_rmsnorm__rope"]["recommended_placement"] == "src/invariant_kernel/kernels/common/fused/"
    # Deterministic unified 4-rule placement
    assert by_id["auto_fuse2d_rmsnorm__fp8_quant"]["recommended_placement"] == "src/invariant_kernel/kernels/common/fused/"
    assert by_id["auto_fuse2d_mhc__rmsnorm"]["recommended_placement"] == "src/invariant_kernel/kernels/deepseek_v41/"
    assert by_id["auto_fuse2d_sconv__gdn"]["recommended_placement"] == "src/invariant_kernel/kernels/gdn/"
    assert by_id["auto_fuse3d_tp_ar_residual_norm"]["recommended_placement"] == "src/invariant_kernel/kernels/common/fused/"
    # Horizontal parallel projections detected on real repo
    assert by_id["auto_fuse2d_horizontal_qkv_proj"]["fusion_kind"] == "horizontal_fuse"
    assert by_id["auto_fuse2d_horizontal_gate_up_proj"]["fusion_kind"] == "horizontal_fuse"
    # U2: small_ref whitelist keeps bucket intact (0 orphan)
    for sid in ("common_fp8_quant", "common_rope_backward", "common_reductions", "excl_gemma4_rope"):
        assert by_id[sid]["base_class"] == "small_ref"

    # Synthetic check: tuple-arg dedup, save_for_backward retention, 3-op maximal-chain subsumption, Trace batch/chain
    pkg = tmp_path / "src" / "toy_pkg"
    (pkg / "integrations" / "transformers" / "alpha").mkdir(parents=True)
    (pkg / "kernels" / "common").mkdir(parents=True)
    (pkg / "integrations" / "transformers" / "alpha" / "modeling.py").write_text(
        "def forward(self, x, y):\n"
        "    m = mhc_prepare(x)\n"
        "    n = rms_norm(m)\n"
        "    q, s = fp8_quant(n)\n"
        "    out = fp8_gemm_nt(q, s)\n"
        "    c = causal_conv1d(y)\n"
        "    ctx.save_for_backward(c)\n"
        "    g = gdn_forward(c)\n"
        "    z = down_proj.to_local()\n"
        "    return out, g, z\n",
        encoding="utf-8",
    )
    models = {"alpha": {"id": "alpha", "name": "Alpha", "aliases": ["alpha"], "kernel_dir": "alpha", "shared_family_with": []}}
    from tools.kernel_sol_opt.planner.fusion_mine import mine_static_fusion_candidates

    mined = mine_static_fusion_candidates(tmp_path, pkg, models)
    m_by_id = {c["id"]: c for c in mined["candidates"]}
    # Tuple args (q, s) into single fp8_gemm_nt counts as 1 consumer -> unbranched 4-op maximal chain subsumes 2-op pairs!
    assert "auto_fuse2d_mhc__rmsnorm__fp8_quant__linear" in m_by_id
    assert m_by_id["auto_fuse2d_mhc__rmsnorm__fp8_quant__linear"]["has_branch"] is False
    assert set(m_by_id["auto_fuse2d_mhc__rmsnorm__fp8_quant__linear"]["subsumed_pairs"]) == {
        "mhc__rmsnorm",
        "rmsnorm__fp8_quant",
        "fp8_quant__linear",
    }
    assert "auto_fuse2d_fp8_quant__linear" not in m_by_id
    assert "auto_fuse2d_mhc__rmsnorm" not in m_by_id
    # Explicit save_for_backward marks saved_for_backward=True without misclassifying as an op
    assert m_by_id["auto_fuse2d_sconv__gdn"]["saved_for_backward"] is True
    assert "auto_fuse2d_linear__fp8_quant" not in m_by_id

    # Trace: 3-op maximal chain subsumes its 2-op sub-pairs + short same-name kernels produce horizontal_batch
    t_events = []
    ts = 0
    for _ in range(5):
        t_events.append({"ph": "X", "cat": "kernel", "name": "mhc_k", "ts": ts, "dur": 10, "tid": 1})
        t_events.append({"ph": "X", "cat": "kernel", "name": "norm_k", "ts": ts + 12, "dur": 12, "tid": 1})
        t_events.append({"ph": "X", "cat": "kernel", "name": "quant_k", "ts": ts + 26, "dur": 14, "tid": 1})
        ts += 200
    for i in range(6):
        t_events.append({"ph": "X", "cat": "kernel", "name": "tiny_expert_gemm", "ts": ts + i * 15, "dur": 10, "tid": 1})
    tp = tmp_path / "t3.json"
    tp.write_text(json.dumps({"traceEvents": t_events}), encoding="utf-8")
    tm = mine_trace_fusion_candidates(tp)
    tm_ids = {c["id"]: c for c in tm["candidates"]}
    assert "trace_fuse_mhc_k__norm_k__quant_k" in tm_ids
    assert "trace_fuse_mhc_k__norm_k" not in tm_ids and "trace_fuse_norm_k__quant_k" not in tm_ids
    assert "trace_batch_tiny_expert_gemm" in tm_ids
    assert tm_ids["trace_batch_tiny_expert_gemm"]["fusion_kind"] == "horizontal_batch"
    assert tm_ids["trace_fuse_mhc_k__norm_k__quant_k"]["saving_kind"] == "upper_bound_unverified"
    assert tm_ids["trace_fuse_mhc_k__norm_k__quant_k"]["selection_tier"] == "L3_trace"


@pytest.mark.contract
def test_l1_l2_l3_zero_ulp_split_backward_relax_and_gpu_precision_screen(repo_plan: dict) -> None:
    """Verify Section 3.2/3.3 invariants: L1/L2/L3 tiers, 0-ULP Baseline/Reference split, bwd relax, GPU x precision."""
    from tools.kernel_sol_opt.fusion import rank_fusion_candidates
    from tools.kernel_sol_opt.planner.fusion_mine import resolve_l2_oss_role
    from tools.kernel_sol_opt.sol import gpu_ridge_point, load_gpu_specs

    # 1. Exact L2 0-ULP split semantics (Forward strict vs Backward tolerance)
    assert resolve_l2_oss_role(True, direction="fwd")[0] == "baseline"
    assert resolve_l2_oss_role(False, direction="fwd")[0] == "reference"
    assert resolve_l2_oss_role(False, direction="bwd", track="backward_tol")[0] == "baseline"

    # 2. Repo plan populates L1/L2/L3 stats and newly researched OSS 2D/3D patterns
    stats = repo_plan["stats"]
    assert stats["l1_existing_targets"] >= 10
    assert stats["l2_oss_baseline_targets"] >= 6
    assert stats["l2_oss_reference_targets"] >= 3
    assert stats["backward_tol_targets"] >= 3

    by_id = {c["id"]: c for c in repo_plan["candidates_ordered"]}
    assert by_id["auto_fuse2d_rmsnorm__fp8_quant"]["selection_tier"] == "L2_oss_pattern"
    assert by_id["auto_fuse2d_rmsnorm__fp8_quant"]["oss_role"] == "baseline"
    assert by_id["auto_fuse2d_oss_router_topk_permute"]["oss_role"] == "reference"
    assert by_id["auto_fuse2d_oss_moe_unpermute_sum"]["oss_role"] == "reference"
    assert by_id["auto_fuse3d_ep_down_combine"]["oss_role"] == "reference"
    assert by_id["auto_fuse2d_oss_mla_concat_cache"]["oss_role"] == "baseline"
    assert by_id["auto_fuse2d_oss_fa4_swa_skip"]["oss_role"] == "baseline"
    assert by_id["auto_fuse2d_oss_add_rmsnorm_bwd"]["direction"] == "bwd"
    assert by_id["auto_fuse2d_oss_add_rmsnorm_bwd"]["oss_role"] == "baseline"
    assert by_id["auto_fuse3d_tp_gemm_rs_bwd"]["direction"] == "bwd"
    assert by_id["auto_fuse3d_tp_gemm_rs_bwd"]["oss_role"] == "baseline"

    # 3. Target-GPU x precision offline screening (SM90 H20 vs SM100 B200; BF16 vs FP8 vs NVFP4)
    specs = load_gpu_specs()["gpus"]
    b200_bf16_ridge = gpu_ridge_point(specs["b200"], "bf16")
    b200_fp8_ridge = gpu_ridge_point(specs["b200"], "fp8")
    b200_fp4_ridge = gpu_ridge_point(specs["b200"], "nvfp4")
    h20_fp8_ridge = gpu_ridge_point(specs["h20"], "fp8")
    assert b200_fp4_ridge > b200_fp8_ridge > b200_bf16_ridge > h20_fp8_ridge

    h20_plan = build_dependency_plan(REPO_ROOT, gpu="h20")
    h20_by_id = {c["id"]: c for c in h20_plan["candidates_ordered"]}
    assert by_id["auto_fuse2d_oss_fa4_swa_skip"]["gpu_suitability"]["arch_compatible"] is True
    assert h20_by_id["auto_fuse2d_oss_fa4_swa_skip"]["gpu_suitability"]["arch_compatible"] is False

    # 4. Backward relaxes forward_0ulp_reduction_order veto in rank_fusion_candidates
    cand_base = {
        "id": "atomic_rs",
        "category": "multi_serial",
        "precision": "fp8",
        "flops": 1e11,
        "bytes_fused": 1e8,
        "bytes_unfused": 2.5e8,
        "veto_code": "forward_0ulp_reduction_order",
    }
    fwd_rank = rank_fusion_candidates([{**cand_base, "direction": "fwd", "track": "forward_0ulp"}], specs["b200"])
    bwd_rank = rank_fusion_candidates([{**cand_base, "direction": "bwd", "track": "backward_tol"}], specs["b200"])
    assert fwd_rank["ranked"][0]["decision"] == "vetoed"
    assert bwd_rank["ranked"][0]["decision"] == "fuse_candidate"
    assert bwd_rank["ranked"][0]["relaxed_backward_ulp"] is True


