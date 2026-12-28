# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU-only contract tests for ``tools.sol_opt`` and ``tools.bench_comm_3d``."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
TOPOLOGY_TOML = REPO_ROOT / "tools" / "sol_opt" / "topology.toml"


def test_pure_stdlib_imports_and_no_private_ide_strings() -> None:
    """``tools.sol_opt`` & ``tools.bench_comm_3d`` must not require PyYAML or private IDE hooks."""
    sol_dir = REPO_ROOT / "tools" / "sol_opt"
    assert not (sol_dir / "handover.py").exists()
    assert not (sol_dir / "report.py").exists()
    forbidden = (
        "ANTIGRAVITY_LS_ADDRESS",
        "ANTIGRAVITY_CONVERSATION_ID",
        "CLAUDE_SESSION_ID",
        ".gemini/antigravity",
        "kernel_sol_opt.data",
        "import yaml",
    )
    for py_file in list(sol_dir.rglob("*.py")) + list((REPO_ROOT / "tools" / "bench_comm_3d").rglob("*.py")):
        txt = py_file.read_text(encoding="utf-8")
        for needle in forbidden:
            assert needle not in txt, f"Forbidden token {needle!r} found in {py_file}"


def test_sol_opt_planner_full_common_coverage_and_config_emission(tmp_path: Path) -> None:
    from tools.sol_opt.config import load_kso_config
    from tools.sol_opt.planner import build_dependency_plan, emit_config_from_plan

    plan = build_dependency_plan(
        repo_root=REPO_ROOT,
        package="invariant_kernel",
        topology_path=TOPOLOGY_TOML,
        gpu="b200",
    )
    assert plan["stats"]["models"] == 7
    assert plan["stats"]["tunable_candidates"] >= 28

    # Verify all 61 non-__init__ files under kernels/common/ are matched by topology.toml
    common_dir = REPO_ROOT / "src" / "invariant_kernel" / "kernels" / "common"
    all_common = {
        str(f.relative_to(REPO_ROOT))
        for f in common_dir.rglob("*.py")
        if f.name != "__init__.py"
    }
    matched = {f for m in plan["shared_modules"] for f in m.get("files", [])}
    missing = sorted(all_common - matched)
    assert not missing, f"Unmatched common/ kernel files: {missing}"

    # Every fusion candidate inherits non-empty depends_files from source_ops
    for fc in plan["fusion_candidates"]:
        assert fc["files"], f"Fusion candidate {fc['id']} has empty files[]"

    # Emit pure-JSON config and verify precision, track, couplings, and gates
    cfg_path = tmp_path / "sol_opt.json"
    cfg_path.write_text(emit_config_from_plan(plan, window_tag="pr1_b200", gpu="b200"), encoding="utf-8")
    cfg = load_kso_config(cfg_path)
    all_targets = {t["id"]: t for w in cfg["windows"] for t in w["targets"]}
    assert all_targets["fp8_compute"]["precision"] == "fp8"
    assert all_targets["fp8_compute_bwd"]["track"] == "backward_tol"
    assert all_targets["linear_fp32_splitk"]["precision"] == "fp32"
    assert all_targets["small_m_cute"]["small_m_latency"] is True
    assert all_targets["small_m_cute"]["l2_regime"] == "hot_l2"
    # 3D targets inherit coupled 2D files so reopen-affected triggers reliably
    assert any("sm100_core" in f for f in all_targets["fused3d_tp_tree"]["depends_files"])
    assert any("common/fp8/" in f for f in all_targets["fused3d_ep_all2all"]["depends_files"])
    # Anti-drift gates are on by default and L2_OP_3D is not a no-op echo
    for w in cfg["windows"]:
        assert w["require_unfused_accounting"] is True
        assert w["sota_required"] is True
        assert w["sota_require_provenance"] is True
        assert w["require_benchmark_receipt"] is True
    assert not cfg["gates"]["L2_OP_3D"]["cmd"].strip().startswith("echo")


def test_kbench_bridge_real_record_schema_and_memory_pairing(tmp_path: Path) -> None:
    from tools.sol_opt.kbench_bridge import convert_kbench_to_round

    kbench_jsonl = tmp_path / "kbench_records.jsonl"
    records = [
        {
            "schema_version": 1,
            "manifest_sha256": "a" * 64,
            "arm": "baseline",
            "round": 0,
            "status": "measured",
            "scope": "linear_sm100",
            "stage": "forward",
            "case": {"m": 4096, "n": 4096, "k": 4096},
            "cache_policy": "cold_l2",
            "route": "cublas",
            "measurement": {
                "samples_ms": [0.10, 0.11, 0.105],
                "cache": {"policy": "cold_l2", "l2_bytes": 132120576, "flush_bytes": 264241152},
                "kernel_names": ["cublas_gemm"],
                "changed_input_graph": [{"exact": True, "equal": 100, "total": 100}],
                "memory": {
                    "pre_capture_allocated": 100,
                    "capture_peak_allocated": 1000,
                    "post_capture_allocated": 100,
                    "reserved_bytes": 2000,
                    "scope": "call",
                    "active_peak_bytes": 1000,
                    "saved_state_bytes": 500,
                },
                "timing_scope": "graph",
                "invocations_per_sample": 10,
                "graph_exact_required": True,
            },
        },
        {
            "schema_version": 1,
            "manifest_sha256": "a" * 64,
            "arm": "candidate",
            "round": 1,
            "status": "measured",
            "scope": "linear_sm100",
            "stage": "forward",
            "case": {"m": 4096, "n": 4096, "k": 4096},
            "cache_policy": "cold_l2",
            "route": "sm100_core",
            "measurement": {
                "samples_ms": [0.08, 0.085, 0.082],
                "cache": {"policy": "cold_l2", "l2_bytes": 132120576, "flush_bytes": 264241152},
                "kernel_names": ["sm100_gemm"],
                "changed_input_graph": [{"exact": True, "equal": 100, "total": 100}],
                "memory": {
                    "pre_capture_allocated": 100,
                    "capture_peak_allocated": 1020,
                    "post_capture_allocated": 100,
                    "reserved_bytes": 2000,
                    "scope": "call",
                    "active_peak_bytes": 1020,
                    "saved_state_bytes": 505,
                },
                "timing_scope": "graph",
                "invocations_per_sample": 10,
                "graph_exact_required": True,
            },
        },
    ]
    kbench_jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    out_r = tmp_path / "r1.json"
    out_rcpt = tmp_path / "r1_receipt.json"
    payload = convert_kbench_to_round(
        kbench_jsonl,
        gpu="b200",
        target_id="linear_sm100",
        round_num=1,
        out_round_path=out_r,
        out_receipt_path=out_rcpt,
    )
    it = payload["items"][0]
    assert it["peak_memory_ratio"] == pytest.approx(1.02, rel=1e-3)
    assert it["saved_memory_ratio"] == pytest.approx(1.01, rel=1e-3)
    assert it["flops"] == 2.0 * 4096 * 4096 * 4096
    assert it["bytes_fused"] > 0
    assert it["l2_regime"] == "cold_l2"
    assert len(it["buckets"]) == 1
    assert it["buckets"][0]["name"] == it["buckets"][0]["bucket"]
    assert it["benchmark_receipt_path"] == str(out_rcpt.resolve())
    assert json.loads(out_rcpt.read_text(encoding="utf-8"))["passed"] is True
    assert out_r.is_file() and out_rcpt.is_file()


def test_judge_strict_gates_and_state_sync_plan_and_board_export(tmp_path: Path) -> None:
    from tools.sol_opt.board_export import export_board_json
    from tools.sol_opt.config import load_kso_config
    from tools.sol_opt.judge import evaluate_item
    from tools.sol_opt.sol import load_gpu_specs
    from tools.sol_opt.state import KsoStateError, init_window_state, run_round_locked, sync_plan_targets

    specs = load_gpu_specs()
    b200 = specs["gpus"]["b200"]
    thr = specs["stopping_thresholds"]

    # 1. Strict mode rejects missing raw flops/bytes
    r_miss = evaluate_item(
        {"id": "op1", "lat_base_us": 100.0, "lat_cur_us": 90.0, "sol_practical_pct": 95.0, "zero_ulp": True},
        b200,
        thr,
        [],
        [],
        allow_self_reported=False,
    )
    assert r_miss["status"] == "OPEN" and "MISSING_RAW_ACCOUNTING" in r_miss["reason"]

    # 2. L2 regime mismatch rejected
    r_l2 = evaluate_item(
        {
            "id": "op2",
            "lat_base_us": 100.0,
            "lat_cur_us": 90.0,
            "flops": 1e10,
            "bytes_fused": 5e8,
            "l2_regime": "cold_l2",
            "submitted_l2_regime": "hot_l2",
            "zero_ulp": True,
        },
        b200,
        thr,
        [],
        [],
        allow_self_reported=False,
    )
    assert r_l2["status"] == "REGRESSION" and "L2_REGIME_MISMATCH" in r_l2["reason"]

    # 3. Auto small-M latency floor exit prevents 92% HBM deadlock
    prof = tmp_path / "ncu.txt"
    prof.write_text("ncu stub", encoding="utf-8")
    import hashlib

    psha = hashlib.sha256(prof.read_bytes()).hexdigest()
    r_sm = evaluate_item(
        {
            "id": "op_sm",
            "lat_base_us": 3.0,
            "lat_cur_us": 2.6,
            "flops": 1e6,
            "bytes_fused": 1e5,
            "l2_regime": "hot_l2",
            "zero_ulp": True,
            "sota_required": True,
            "oss_sota": {"lib": "quack", "lat_us": 2.7, "preserves_0ulp": False},
            "profiler_artifact": {"tool": "ncu", "path": str(prof), "sha256": psha},
        },
        b200,
        thr,
        [],
        [],
        allow_self_reported=False,
    )
    assert r_sm["status"] == "DONE_LATENCY_FLOOR"

    # 4. State lock-before-judge + controlled sync-plan + single-source board export
    cfg_doc = {
        "schema_version": 3,
        "project": {"name": "invariant_kernel"},
        "paths": {
            "runs_dir": str(tmp_path / "runs"),
            "plan_path": str(tmp_path / "plan.json"),
            "board_json": str(tmp_path / "board.json"),
        },
        "windows": [
            {
                "tag": "b200_2d",
                "gpus": ["b200"],
                "sota_required": True,
                "targets": [
                    {
                        "id": "linear_sm100",
                        "name": "Linear",
                        "category": "single_2d",
                        "precision": "bf16",
                        "track": "forward_0ulp",
                        "priority": "P0",
                        "depends_files": ["src/invariant_kernel/kernels/common/linear/sm100_core.py"],
                    }
                ],
            }
        ],
        "gates": {"L0_STATIC": {"cmd": "true", "required_for_s3": True}},
    }
    cfg_p = tmp_path / "sol_opt.json"
    cfg_p.write_text(json.dumps(cfg_doc, indent=2), encoding="utf-8")
    cfg = load_kso_config(cfg_p)
    init_window_state(cfg, "b200_2d", "sess_a")

    # Wrong session fails BEFORE eval_fn executes (no TOCTOU)
    called = []
    with pytest.raises(KsoStateError):
        run_round_locked(cfg, "b200_2d", "wrong_sess", lambda _st: called.append(True))
    assert not called

    # Controlled sync-plan appends new trace-mined candidate without CONTRACT_TAMPERED
    plan_doc = {
        "gpu": "b200",
        "candidates_ordered": [
            {
                "id": "fuse2d_new_trace",
                "name": "New Trace Fuse",
                "category": "onchip_coupled",
                "precision": "fp8",
                "track": "forward_0ulp",
                "priority": "P0",
                "files": ["src/invariant_kernel/kernels/common/rms_norm.py"],
            }
        ],
        "couplings_2d_to_3d": [],
    }
    (tmp_path / "plan.json").write_text(json.dumps(plan_doc), encoding="utf-8")
    res_sync = sync_plan_targets(cfg, "b200_2d", "sess_a", plan_doc)
    assert res_sync["added"] == ["fuse2d_new_trace"]

    board = export_board_json(cfg, out_path=tmp_path / "board.json")
    assert board["source_of_truth"] == "state_json_plus_plan"
    assert board["gpus"]["b200"]["windows"][0]["holder"] == "sess_a"
    tids = {t["id"] for t in board["gpus"]["b200"]["targets"]}
    assert {"linear_sm100", "fuse2d_new_trace"}.issubset(tids)

    # DONE_LATENCY_FLOOR must transition state to LOCKED (no deadlock) & persist oss_sota
    from tools.sol_opt.state import sync_round_to_state

    st_after = sync_round_to_state(
        cfg,
        "b200_2d",
        "sess_a",
        {
            "gpu": "b200",
            "round": 1,
            "verdict": "ALLOW_STOP",
            "input_path": str(tmp_path / "r1.json"),
            "items": [
                {
                    "id": "linear_sm100",
                    "status": "DONE_LATENCY_FLOOR",
                    "speedup": 1.2,
                    "sol_practical_pct": 45.0,
                    "ratio_vs_oss_sota": 0.98,
                    "oss_sota_lib": "cublas",
                    "oss_sota_us": 2.7,
                    "trajectory": [{"label": "R1", "sol_practical_pct": 45.0}],
                }
            ],
        },
    )
    assert st_after["target_matrix"]["linear_sm100::b200"]["status"] == "LOCKED"
    assert st_after["target_matrix"]["linear_sm100::b200"]["oss_sota"]["lib"] == "cublas"

    # Tampered contract must be caught by sync_plan_targets (never laundered)
    cfg["windows"][0]["targets"][0]["precision"] = "fp8"
    with pytest.raises(KsoStateError):
        sync_plan_targets(cfg, "b200_2d", "sess_a", plan_doc)


def test_bench_comm_3d_validate_only_real_kernel_symbols() -> None:
    from tools.bench_comm_3d.runner import KERNEL_SYMBOL_MAP, SUPPORTED_OPS, compute_comm_bytes

    # Unsupported (op, mode) fails closed instead of billing bogus 2x bytes
    with pytest.raises(ValueError):
        compute_comm_bytes("tp_tree", tokens=1024, hidden=4096, world_size=8, mode="train_fb")

    for op in SUPPORTED_OPS:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "tools.bench_comm_3d",
                "--op",
                op,
                "--mode",
                "fwd",
                "--gpu",
                "b200",
                "--world-size",
                "8",
                "--nodes",
                "2" if op == "ep_hier" else "1",
                "--validate-only",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        res = json.loads(proc.stdout)
        assert res["ok"] is True
        assert res["kernel_symbol"] == KERNEL_SYMBOL_MAP[op]
        assert res["nvlink_bytes"] > 0
        if op == "ep_hier":
            assert res["ib_bytes"] > 0
