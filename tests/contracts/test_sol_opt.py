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
    """``tools.sol_opt`` & ``tools.bench_comm_3d`` must stay pure stdlib with zero private/company leakage."""
    sol_dir = REPO_ROOT / "tools" / "sol_opt"
    assert not (sol_dir / "handover.py").exists()
    assert (sol_dir / "report.py").is_file()
    assert (sol_dir / "slots.py").is_file()
    forbidden = (
        "ANTIGRAVITY_LS_ADDRESS",
        "ANTIGRAVITY_CONVERSATION_ID",
        "CLAUDE_SESSION_ID",
        ".gemini/antigravity",
        "kernel_sol_opt.data",
        "import yaml",
        "merlin-cli",
        "ttadk",
        "codex-app-tt",
        "ziyuncheng",
        "byted.org",
        "larkoffice",
        "127.0.0.1:8765",
    )
    scan_files = (
        list(sol_dir.rglob("*.py"))
        + list((REPO_ROOT / "tools" / "bench_comm_3d").rglob("*.py"))
        + list((REPO_ROOT / ".agents" / "skills" / "sol-opt-campaign").rglob("*"))
        + list((REPO_ROOT / ".agents" / "skills" / "gpu-profiler-triage").rglob("*"))
    )
    for fpath in scan_files:
        if not fpath.is_file():
            continue
        txt = fpath.read_text(encoding="utf-8", errors="ignore")
        for needle in forbidden:
            assert needle not in txt, f"Forbidden token {needle!r} found in {fpath}"
    for skill_name in ("sol-opt-campaign", "gpu-profiler-triage"):
        assert (REPO_ROOT / ".agents" / "skills" / skill_name / "agents" / "openai.yaml").is_file()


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
    prof.write_text("ID,Kernel Name,Metric Name,Metric Value\n0,op_sm,dram__throughput,42.0\n", encoding="utf-8")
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


def test_adversarial_r1_all_9_stop_gate_fixes(tmp_path: Path) -> None:
    from tools.sol_opt._io import CLEARED_STATUSES
    from tools.sol_opt.config import compute_contract_sha256, load_kso_config
    from tools.sol_opt.fusion import NON_FUSIBLE_REASON_CODES
    from tools.sol_opt.gate import extract_profiler_evidence
    from tools.sol_opt.judge import evaluate_item, judge_round
    from tools.sol_opt.sol import compute_item_sol, load_gpu_specs
    from tools.sol_opt.state import (
        KsoStateError,
        check_stop,
        init_window_state,
        missing_s3_gates,
        override_action,
        record_gate_result,
    )

    specs = load_gpu_specs()
    b200 = specs["gpus"]["b200"]
    h20 = specs["gpus"]["h20"]
    thresholds = specs["stopping_thresholds"]

    prof = tmp_path / "real_ncu.csv"
    prof.write_text('"ID","Kernel Name","Metric Name","Metric Value"\n0,k,dram,70\n', encoding="utf-8")
    empty_prof = tmp_path / "empty.csv"
    empty_prof.write_text("", encoding="utf-8")
    ok_e, _, _, _ = extract_profiler_evidence({"profiler_artifact": {"tool": "ncu", "path": str(empty_prof)}}, strict=True)
    assert not ok_e  # #3 empty artifact rejected

    # #1 Contract-locked keys: client cannot inject sota_exempt_reason, small_m_floor_us, or inflated num_launches
    cfg_doc = {
        "schema_version": 3,
        "project": {"name": "invariant_kernel"},
        "paths": {"runs_dir": str(tmp_path / "runs"), "board_json": str(tmp_path / "board.json")},
        "windows": [
            {
                "tag": "w1",
                "gpus": ["b200"],
                "sota_required": True,
                "sota_require_provenance": True,
                "targets": [
                    {
                        "id": "t1",
                        "name": "T1",
                        "category": "single_2d",
                        "precision": "bf16",
                        "track": "backward_tol",
                        "priority": "P1",
                        "budget_accept_rounds": 1,
                        "depends_files": ["src/a.py"],
                    }
                ],
            }
        ],
        "gates": {"L0_STATIC": {"cmd": "echo ok", "required_for_s3": True}},
    }
    cfg_p = tmp_path / "sol_opt.json"
    cfg_p.write_text(json.dumps(cfg_doc), encoding="utf-8")
    cfg = load_kso_config(cfg_p)
    st = init_window_state(cfg, "w1", "s1")

    r1_doc = {
        "gpu": "b200",
        "round": 1,
        "items": [
            {
                "id": "t1",
                "lat_base_us": 500.0,
                "lat_cur_us": 500.0,
                "flops": 1e9,
                "bytes_fused": 7e7,  # t_hbm_prac = 10us -> true SOL 2%
                "small_m_floor_us": 500.0,  # injection attempt
                "num_launches": 250,  # injection attempt
                "sota_exempt_reason": "x" * 30,  # injection attempt
                "profiler_artifact": {"tool": "ncu", "path": str(prof)},
                "route_accepted": True,
            }
        ],
    }
    r1_p = tmp_path / "r1.json"
    r1_p.write_text(json.dumps(r1_doc), encoding="utf-8")
    res1 = judge_round(r1_doc, r1_p, cfg["windows"][0], tmp_path / "out", state_doc=st, strict=True)
    it1 = res1["items"][0]
    assert it1["sol_practical_pct"] < 5.0  # floor/launch injection neutralized
    assert it1["status"] == "BUDGET_ESCALATE"  # #5 P1 without SOTA escalated, NOT DONE_BUDGET

    # #2 comm_3d fallback to t_comm_theo + strict local provenance gate
    c3d = compute_item_sol(
        {"category": "comm_3d", "lat_cur_us": 500.0, "t_local_us": 600.0, "nvlink_bytes": 900e6},
        b200,
    )
    assert c3d["ratio_vs_theo_floor"] is not None and c3d["ratio_vs_theo_floor"] < 0.6  # 500 / 1000us
    ev3d = evaluate_item(
        {
            "id": "ep1",
            "category": "comm_3d",
            "lat_base_us": 2000.0,
            "lat_cur_us": 2000.0,
            "t_local_us": 2000.0,
            "nvlink_bytes": 450e6,
            "profiler_artifact": {"tool": "nsys", "path": str(prof)},
        },
        b200,
        thresholds,
        [],
        [],
        strict=True,
    )
    assert ev3d["status"] == "OPEN" and "local floor provenance" in ev3d["reason"]

    # #3 wall_delta capped <=3.0% & dead_ends rejects significant wins (prev_lo > 1.0) and undated strict entries
    de_p = tmp_path / "dead_ends.jsonl"
    de_p.write_text(
        json.dumps({"target_id": "t_w", "gpu": "h20", "floor_revision": 1, "hypothesis_id": "h_win", "round": 2, "vs_prev_ci": {"lo": 1.0289, "hi": 1.0435}, "profiler_artifact": {"tool": "ncu", "path": str(prof)}}) + "\n"
        + json.dumps({"target_id": "t_w", "gpu": "h20", "floor_revision": 1, "hypothesis_id": "h_nodate", "vs_prev_ci": {"lo": 0.99, "hi": 1.01}, "profiler_artifact": {"tool": "ncu", "path": str(prof)}}) + "\n",
        encoding="utf-8",
    )
    from tools.sol_opt.judge import _load_verified_dead_ends
    de_ok, de_skip = _load_verified_dead_ends(de_p, "t_w", "h20", 1, strict=True)
    assert len(de_ok) == 0 and len(de_skip) == 2

    # #4 fusion_audit triggered for onchip_coupled at 41.5% SOL even when unfused=33.5%, plus new reason code
    assert "single_kernel_already_fused" in NON_FUSIBLE_REASON_CODES
    ev4 = evaluate_item(
        {
            "id": "f1",
            "category": "onchip_coupled",
            "e2e_share": 0.05,
            "lat_base_us": 24.0,
            "lat_cur_us": 22.8,
            "flops": 1e6,
            "bytes_fused": 33.8e6,
            "bytes_unfused": 100.9e6,
            "profiler_artifact": {"tool": "ncu", "path": str(prof)},
        },
        h20,
        thresholds,
        [],
        [],
        strict=True,
    )
    assert ev4["wall_delta_pct"] == 3.0  # capped from 6.0%
    assert ev4["fusion_audit_required"] is True  # 41.5% <= max(33.5+15, 75)=75

    # #5 CLEARED_STATUSES includes DONE_BUDGET & override block requires confirm_file
    assert "DONE_BUDGET" in CLEARED_STATUSES
    with pytest.raises(KsoStateError):
        override_action(cfg, "w1", "block", "s1", target_id="t1", reason="valid length reason >=16 chars")

    # #6 dirty gate rejected, reopen-affected clears judge_status & bumps floor_revision, S2_CLEARED_PENDING_S3
    dirty_state = {
        "required_s3_gates": ["L0_STATIC"],
        "verification_gates": {"L0_STATIC": {"status": "passed", "git_head": "abc", "dirty": True}},
    }
    miss_dirty = missing_s3_gates(dirty_state, REPO_ROOT)
    assert any("dirty" in m["reason"] for m in miss_dirty)

    # #7 hot_l2 still enforces compute theoretical peak (TC/SIMT/SFU)
    ev7 = evaluate_item(
        {
            "id": "hl2",
            "category": "single_2d",
            "precision": "bf16",
            "l2_regime": "hot_l2",
            "lat_base_us": 10.0,
            "lat_cur_us": 10.0,
            "flops": 30e9,  # 30e9 / 2250e6 = 13.33us -> 133.3% TC theo!
            "bytes_fused": 140e6,  # 140e6 / 7e6 = 20us -> hbm dominates prac
            "profiler_artifact": {"tool": "ncu", "path": str(prof)},
        },
        b200,
        thresholds,
        [],
        [],
        strict=True,
    )
    assert ev7["status"] == "FLOOR_INVALIDATED"

    # #6b S2_CLEARED_PENDING_S3 & reopen-affected cleanup
    r2_doc = {
        "gpu": "b200",
        "round": 2,
        "items": [
            {
                "id": "t1",
                "lat_base_us": 10.0,
                "lat_cur_us": 10.0,
                "flops": 1e9,
                "bytes_fused": 7e7,  # 70MB / 7TB/s = 10us -> 100% prac, 87.5% theo
                "oss_sota_lib": "cuBLAS",
                "oss_sota_us": 12.0,
                "profiler_artifact": {"tool": "ncu", "path": str(prof)},
            }
        ],
    }
    r2_p = tmp_path / "r2.json"
    r2_p.write_text(json.dumps(r2_doc), encoding="utf-8")
    res2 = judge_round(r2_doc, r2_p, cfg["windows"][0], tmp_path / "out", state_doc=st, strict=True)
    assert res2["verdict"] == "S2_CLEARED_PENDING_S3" and res2["exit_code"] == 2
    from tools.sol_opt.state import sync_round_to_state
    sync_round_to_state(cfg, "w1", "s1", res2)
    ra = override_action(cfg, "w1", "reopen-affected", "s1", changed_files=["src/a.py"], apply=True)
    assert ra["detail"]["applied"] is True
    from tools.sol_opt.state import load_state, state_path_for_window
    st_ra = load_state(state_path_for_window(cfg, "w1"))
    rec_ra = st_ra["target_matrix"]["t1::b200"]
    assert rec_ra["judge_status"] == "REOPENED" and rec_ra["floor_revision"] == 2

    # Blind Spot A: physical_sol_practical_pct, specs_overlay content, and gates.cmd hashed in contract_sha256
    ov_p = tmp_path / "ov.toml"
    ov_p.write_text("[stopping_thresholds]\nphysical_sol_practical_pct = 92.0\n", encoding="utf-8")
    cfg["hardware"] = {"specs_overlay": str(ov_p)}
    h_base = compute_contract_sha256(cfg, "w1")
    ov_p.write_text("[stopping_thresholds]\nphysical_sol_practical_pct = 50.0\n", encoding="utf-8")
    assert compute_contract_sha256(cfg, "w1") != h_base
    ov_p.write_text("[stopping_thresholds]\nphysical_sol_practical_pct = 92.0\n", encoding="utf-8")
    cfg["gates"]["L0_STATIC"]["cmd"] = "true"
    assert compute_contract_sha256(cfg, "w1") != h_base
    cfg["gates"]["L0_STATIC"]["cmd"] = "echo ok"
    cfg["windows"][0]["targets"][0]["physical_sol_practical_pct"] = 50.0
    assert compute_contract_sha256(cfg, "w1") != h_base

    # Blind Spot B: _validate_oss_sota recomputes & catches contradicting ratio + enforces BOTH lib & sota_us
    from tools.sol_opt.judge import _validate_oss_sota
    r_val, _, _, inv_b1 = _validate_oss_sota(
        {"ratio_vs_oss_sota": 0.5, "oss_sota_lib": "cuBLAS", "oss_sota_us": 50.0},
        100.0,
        100.0,
    )
    assert r_val == 2.0 and inv_b1 is True
    _, _, _, inv_b2 = _validate_oss_sota(
        {"ratio_vs_oss_sota": 0.9, "oss_sota_lib": "cuBLAS", "sota_require_provenance": True},
        100.0,
        90.0,
    )
    assert inv_b2 is True

    # Base-first scheduling: select_next promotes base 2D/3D kernels before excl_* and fuse2d_*/fuse3d_*
    from tools.sol_opt.state import select_next
    cfg_order = {
        "schema_version": 3,
        "project": {"name": "invariant_kernel"},
        "paths": {"runs_dir": str(tmp_path / "runs_ord"), "board_json": str(tmp_path / "board_ord.json")},
        "windows": [
            {
                "tag": "w_ord",
                "gpus": ["b200"],
                "targets": [
                    {"id": "fuse2d_alpha", "category": "onchip_coupled", "priority": "P0", "e2e_share": 0.3},
                    {"id": "excl_beta", "category": "single_2d", "priority": "P0", "e2e_share": 0.3},
                    {"id": "rms_norm", "category": "single_2d", "priority": "P0", "e2e_share": 0.35},
                ],
            }
        ],
        "gates": {"L0_STATIC": {"cmd": "echo ok", "required_for_s3": True}},
    }
    cfg_ord_p = tmp_path / "sol_opt_ord.json"
    cfg_ord_p.write_text(json.dumps(cfg_order), encoding="utf-8")
    cfg_o = load_kso_config(cfg_ord_p)
    init_window_state(cfg_o, "w_ord", "s_ord", max_active=0)
    nxt = select_next(cfg_o, "w_ord", "s_ord", max_active=1)
    assert nxt["active_targets"] == ["rms_norm::b200"]

    # Round 2 Judge P0/P1 fixes:
    # P0-2: comm_3d t_local_us=2000 + fake flops=1 cannot bypass local provenance
    c3d_fake = compute_item_sol(
        {"category": "comm_3d", "lat_cur_us": 2000.0, "t_local_us": 2000.0, "flops": 1.0, "nvlink_bytes": 450e6},
        b200,
    )
    assert c3d_fake["ratio_vs_practical_overlap"] > 1.5  # capped by raw FLOPs, not 2000us
    # Also verify t_local_theo_us=1.0 cannot bypass FLOOR_INVALIDATED when raw flops implies 200us theo
    c3d_theo_bypass = compute_item_sol(
        {"category": "comm_3d", "lat_cur_us": 100.0, "t_local_theo_us": 1.0, "flops": 450e9, "nvlink_bytes": 90e6},
        b200,
    )
    assert c3d_theo_bypass["ratio_vs_theo_floor"] is not None and c3d_theo_bypass["ratio_vs_theo_floor"] < 0.6

    # P0-3: t_floor_empirical_us locked to contract
    cfg_3d = {
        "schema_version": 3,
        "project": {"name": "invariant_kernel"},
        "paths": {"runs_dir": str(tmp_path / "runs_3d"), "board_json": str(tmp_path / "board_3d.json")},
        "windows": [
            {
                "tag": "w3d",
                "gpus": ["b200"],
                "targets": [{"id": "ep_op", "category": "comm_3d", "priority": "P0"}],
            }
        ],
        "gates": {"L0_STATIC": {"cmd": "echo ok", "required_for_s3": True}},
    }
    r3d_inj = {
        "gpu": "b200",
        "round": 1,
        "items": [
            {
                "id": "ep_op",
                "lat_base_us": 500.0,
                "lat_cur_us": 500.0,
                "nvlink_bytes": 900e6,  # theo=1000us -> 500/1000=0.5 < 0.995 -> FLOOR_INVALIDATED
                "t_floor_empirical_us": 1.0,  # injection attempt!
                "t_local_us": 500.0,
                "profiler_artifact": {"tool": "nsys", "path": str(prof)},
            }
        ],
    }
    r3d_p = tmp_path / "r3d.json"
    r3d_p.write_text(json.dumps(r3d_inj), encoding="utf-8")
    res3d = judge_round(r3d_inj, r3d_p, cfg_3d["windows"][0], tmp_path / "out3d", strict=True, all_contract_2d_ids={"linear_sm100"})
    assert res3d["items"][0]["status"] == "FLOOR_INVALIDATED"

    # P1-1: bound_2d_target_id accepts cross-window 2D id, rejects self-referencing 3D id
    ev3d_self = evaluate_item(
        {
            "id": "ep_op",
            "category": "comm_3d",
            "lat_base_us": 2000.0,
            "lat_cur_us": 2000.0,
            "t_local_us": 2000.0,
            "nvlink_bytes": 450e6,
            "bound_2d_target_id": "ep_op",
            "profiler_artifact": {"tool": "nsys", "path": str(prof)},
        },
        b200,
        thresholds,
        [],
        [],
        strict=True,
        known_target_ids={"linear_sm100"},
    )
    assert ev3d_self["status"] == "OPEN"
    ev3d_2d = evaluate_item(
        {
            "id": "ep_op",
            "category": "comm_3d",
            "lat_base_us": 2000.0,
            "lat_cur_us": 2000.0,
            "t_local_us": 2000.0,
            "nvlink_bytes": 450e6,
            "bound_2d_target_id": "linear_sm100",
            "profiler_artifact": {"tool": "nsys", "path": str(prof)},
        },
        b200,
        thresholds,
        [],
        [],
        strict=True,
        known_target_ids={"linear_sm100"},
    )
    assert ev3d_2d["status"] == "DONE_SOL"

    # P1-2: missing required unfused accounting blocks P1 DONE_BUDGET -> BUDGET_ESCALATE
    ev_unfus_bud = evaluate_item(
        {
            "id": "f_p1",
            "category": "onchip_coupled",
            "priority": "P1",
            "budget_accept_rounds": 1,
            "route_accepted": True,
            "require_unfused_accounting": True,
            "lat_base_us": 100.0,
            "lat_cur_us": 100.0,
            "flops": 1e6,
            "bytes_fused": 7e7,
            "profiler_artifact": {"tool": "ncu", "path": str(prof)},
        },
        b200,
        thresholds,
        [],
        [],
        strict=True,
    )
    assert ev_unfus_bud["status"] == "BUDGET_ESCALATE" and "unfused accounting" in ev_unfus_bud["reason"]


def test_five_anti_drift_guardrails_live_html_and_slots(tmp_path: Path) -> None:
    """Cover all 5 OSS anti-drift guardrails, live HTML board generation, and disjoint GPU slot leases."""
    from tools.sol_opt.board_export import export_board_json
    from tools.sol_opt.cli import main as sol_cli_main
    from tools.sol_opt.config import load_kso_config, validate_kso_config
    from tools.sol_opt.judge import evaluate_item
    from tools.sol_opt.report import render_board_html
    from tools.sol_opt.slots import acquire_slot, release_slot, verify_slot_files
    from tools.sol_opt.sol import compute_collective_comm_bytes, compute_item_sol, load_gpu_specs
    from tools.sol_opt.state import (
        KsoStateError,
        init_window_state,
        override_action,
        reopen_affected_all_windows,
        select_next,
    )

    specs = load_gpu_specs()
    b200 = specs["gpus"]["b200"]
    thresholds = specs["stopping_thresholds"]

    # Guardrail 1: Static cross-window owned_files overlap rejection + explicit phase/depends_targets blocking
    overlap_cfg = {
        "schema_version": 3,
        "project": {"name": "ov_test", "forbid_cross_window_overlap": True},
        "windows": [
            {
                "tag": "w1",
                "gpus": ["b200"],
                "owned_files": ["src/invariant_kernel/kernels/"],
                "targets": [{"id": "base_op", "phase": 1, "gpus": ["b200"]}],
            },
            {
                "tag": "w2",
                "gpus": ["b200"],
                "owned_files": ["src/invariant_kernel/kernels/qwen38/"],
                "targets": [{"id": "excl_op", "phase": 2, "gpus": ["b200"]}],
            },
        ],
        "gates": {"L0_STATIC": {"cmd": "true", "required_for_s3": True}},
    }
    with pytest.raises(ValueError, match="CROSS_WINDOW_OWNED_OVERLAP"):
        validate_kso_config(overlap_cfg)

    # Disjoint two-window config for depends_targets + cross-window reopen-affected + HTML board + slots
    wt_dir = tmp_path / "wt"
    wt_dir.mkdir()
    cfg_path = tmp_path / "sol_opt.json"
    cfg_doc = {
        "schema_version": 3,
        "project": {
            "name": "oss_guardrails",
            "forbid_cross_window_overlap": True,
            "confirm_dir": str(tmp_path / "confirm_ro"),
        },
        "paths": {
            "runs_dir": str(tmp_path / "runs"),
            "board_json": str(tmp_path / "runs" / "board.json"),
            "board_html": str(tmp_path / "runs" / "board_live.html"),
        },
        "windows": [
            {
                "tag": "w2d",
                "worktree": str(wt_dir),
                "gpus": ["b200"],
                "owned_files": ["src/invariant_kernel/kernels/common/rms_norm.py"],
                "forbidden_files": ["src/invariant_kernel/kernels/common/dist_p2p.py"],
                "targets": [
                    {
                        "id": "base_rms",
                        "phase": 1,
                        "priority": "P0",
                        "gpus": ["b200"],
                        "depends_files": ["src/invariant_kernel/kernels/common/rms_norm.py"],
                    },
                    {
                        "id": "fuse2d_rms_qkv",
                        "phase": 3,
                        "priority": "P0",
                        "category": "onchip_coupled",
                        "gpus": ["b200"],
                        "depends_targets": ["base_rms"],
                        "depends_files": ["src/invariant_kernel/kernels/common/rms_norm.py"],
                    },
                ],
            },
            {
                "tag": "w3d",
                "worktree": str(wt_dir),
                "gpus": ["b200"],
                "owned_files": ["src/invariant_kernel/kernels/common/dist_p2p.py"],
                "forbidden_files": ["src/invariant_kernel/kernels/common/rms_norm.py"],
                "depends_windows": ["w2d"],
                "targets": [
                    {
                        "id": "fused3d_tp_rms",
                        "phase": 5,
                        "category": "comm_3d",
                        "gpus": ["b200"],
                        "depends_targets": ["base_rms"],
                        "depends_files": [
                            "src/invariant_kernel/kernels/common/dist_p2p.py",
                            "src/invariant_kernel/kernels/common/rms_norm.py",
                        ],
                    }
                ],
            },
        ],
        "gates": {"L0_STATIC": {"cmd": "true", "required_for_s3": True}},
    }
    cfg_path.write_text(json.dumps(cfg_doc, indent=2), encoding="utf-8")
    cfg = load_kso_config(cfg_path)
    init_window_state(cfg, "w2d", session_id="s_parent", max_active=1)
    init_window_state(cfg, "w3d", session_id="s_parent", max_active=0)

    nxt = select_next(cfg, "w2d", session_id="s_parent", max_active=4)
    assert nxt["active_targets"] == ["base_rms::b200"]
    assert nxt["blocked_by_dependencies"] == {"fuse2d_rms_qkv::b200": ["base_rms"]}

    # Guardrail 2: Hot-L2 uses L2 bandwidth ceiling (not HBM), Small-M unified 1.15x floor, 3D collective_op bytes
    hot_m = compute_item_sol(
        {"category": "single_2d", "l2_regime": "hot_l2", "flops": 1e6, "bytes_fused": 18e6, "lat_cur_us": 1.0},
        b200,
    )
    assert hot_m["bottleneck_engine"] in ("l2", "launch")
    assert hot_m["sol_theo_pct"] < 100.0  # 18MB / 24 TB/s = 0.75 us -> 75% L2 theo (would be 225% under HBM!)

    assert compute_collective_comm_bytes("allreduce", 8, 16e6) == pytest.approx(2.0 * 7 / 8 * 16e6)
    assert compute_collective_comm_bytes("all2all", 8, 16e6) == pytest.approx(7 / 8 * 16e6)
    m3d_auto = compute_item_sol(
        {
            "category": "comm_3d",
            "collective_op": "allreduce",
            "world_size": 8,
            "payload_bytes": 16e6,
            "t_local_us": 20.0,
            "lat_cur_us": 65.0,
        },
        b200,
    )
    assert m3d_auto["derived_comm_bytes"] == pytest.approx(28e6)
    assert m3d_auto["ratio_vs_practical_overlap"] is not None

    prof1 = tmp_path / "ncu_1.csv"
    prof1.write_text("dram__bytes.sum,123456789\nsm__throughput,91.0\n", encoding="utf-8")
    prof2 = tmp_path / "ncu_2.csv"
    prof2.write_text("dram__bytes.sum,987654321\nsm__throughput,92.0\n", encoding="utf-8")

    # Small-M non-launch kernel (t_hbm=4.0us > simple floor 2.5us, <= 10us knee) exits cleanly via DONE_LATENCY_FLOOR
    ev_sm = evaluate_item(
        {
            "id": "sm_op",
            "category": "single_2d",
            "small_m_latency": True,
            "flops": 1e5,
            "bytes_fused": 28e6,  # 28MB / 7 TB/s = 4.0us
            "lat_base_us": 5.0,
            "lat_cur_us": 4.4,  # <= 4.0 * 1.15 = 4.6us
            "profiler_artifact": {"tool": "ncu", "path": str(prof1)},
        },
        b200,
        thresholds,
        [],
        [],
        strict=True,
    )
    assert ev_sm["status"] == "DONE_LATENCY_FLOOR"

    # Guardrail 3: Explicit 0-ULP violation triggers REGRESSION; require_strict_hygiene blocks missing 0-ULP/mem/+1/CI
    ev_0ulp_fail = evaluate_item(
        {
            "id": "fwd_op",
            "category": "single_2d",
            "track": "forward_0ulp",
            "zero_ulp": False,
            "diff_bits": 8,
            "flops": 1e6,
            "bytes_fused": 7e7,
            "lat_base_us": 12.0,
            "lat_cur_us": 10.0,
            "profiler_artifact": {"tool": "ncu", "path": str(prof1)},
        },
        b200,
        thresholds,
        [],
        [],
        strict=True,
    )
    assert ev_0ulp_fail["status"] == "REGRESSION" and "ZERO_ULP_VIOLATION" in ev_0ulp_fail["reason"]

    ev_hygiene_block = evaluate_item(
        {
            "id": "fwd_op",
            "category": "single_2d",
            "track": "forward_0ulp",
            "require_strict_hygiene": True,
            "flops": 1e6,
            "bytes_fused": 7e7,
            "lat_base_us": 12.0,
            "lat_cur_us": 10.0,
            "profiler_artifact": {"tool": "ncu", "path": str(prof1)},
        },
        b200,
        thresholds,
        [],
        [],
        strict=True,
    )
    assert ev_hygiene_block["status"] == "OPEN"
    assert "strict hygiene" in ev_hygiene_block["reason"]

    # Guardrail 4: CLI blocks --allow-unverified without --dry-run; Judge blocks self-signoff & duplicate profiler SHA
    dummy_round = tmp_path / "r1.json"
    dummy_round.write_text(json.dumps({"gpu": "b200", "round": 1, "items": []}), encoding="utf-8")
    rc_unver = sol_cli_main(
        ["round", "--config", str(cfg_path), "--window", "w2d", "--session", "s_parent", "--input", str(dummy_round), "--allow-unverified"]
    )
    assert rc_unver == 2

    self_sign = tmp_path / "self_sign.json"
    self_sign.write_text(
        json.dumps(
            {
                "signed": True,
                "verdict": "DONE_WALL",
                "target_id": "wall_op",
                "gpu": "b200",
                "floor_revision": 1,
                "judge_session_id": "worker_A",
                "rationale": "Stalled on indirect gather after two independent kernel variants measured by NCU.",
            }
        ),
        encoding="utf-8",
    )
    ev_self_sign = evaluate_item(
        {
            "id": "wall_op",
            "category": "single_2d",
            "lat_base_us": 20.0,
            "lat_cur_us": 18.0,
            "flops": 1e6,
            "bytes_fused": 7e7,
            "judge_signoff_path": str(self_sign),
            "profiler_artifact": {"tool": "ncu", "path": str(prof1)},
        },
        b200,
        thresholds,
        [],
        [
            {"hypothesis_id": "h1", "gain_ub": 0.5, "round": 1, "profiler_sha": "aaa"},
            {"hypothesis_id": "h2", "gain_ub": 0.4, "round": 2, "profiler_sha": "bbb"},
        ],
        strict=True,
        gpu_key="b200",
        worker_session_id="worker_A",
    )
    assert ev_self_sign["status"] == "OPEN"  # blocked because judge_session_id == worker_session_id

    # Duplicate profiler_sha across two hypothesis_ids collapses to 1 -> cannot trigger DONE_WALL
    indep_sign = tmp_path / "indep_sign.json"
    indep_sign.write_text(
        json.dumps(
            {
                "signed": True,
                "verdict": "DONE_WALL",
                "target_id": "wall_op",
                "gpu": "b200",
                "floor_revision": 1,
                "judge_session_id": "judge_B",
                "rationale": "Stalled on indirect gather after two independent kernel variants measured by NCU.",
            }
        ),
        encoding="utf-8",
    )
    ev_dup_prof = evaluate_item(
        {
            "id": "wall_op",
            "category": "single_2d",
            "lat_base_us": 20.0,
            "lat_cur_us": 18.0,
            "flops": 1e6,
            "bytes_fused": 7e7,
            "judge_signoff_path": str(indep_sign),
            "profiler_artifact": {"tool": "ncu", "path": str(prof2)},
        },
        b200,
        thresholds,
        [],
        [
            {"hypothesis_id": "h1", "gain_ub": 0.5, "round": 1, "profiler_sha": "same_sha"},
            {"hypothesis_id": "h2", "gain_ub": 0.4, "round": 2, "profiler_sha": "same_sha"},
        ],
        strict=True,
        gpu_key="b200",
        worker_session_id="worker_A",
    )
    assert ev_dup_prof["status"] == "OPEN"

    # Controlled confirm_dir blocks worker-forged confirm file inside worktree
    forged_cf = wt_dir / "fake_confirm.txt"
    forged_cf.write_text("forged human approval inside writable worktree", encoding="utf-8")
    with pytest.raises(KsoStateError, match="CONFIRM_FILE_INSIDE_WORKTREE"):
        override_action(
            cfg,
            "w2d",
            "block",
            session_id="s_parent",
            target_id="base_rms",
            reason="External hardware driver fault verified in logs",
            confirm_file=str(forged_cf),
        )

    # Cross-window reopen-affected reopens locked coupled 3D targets when 2D base changes
    st_w3d_p = tmp_path / "runs" / "state_w3d.json"
    st_w3d = json.loads(st_w3d_p.read_text(encoding="utf-8"))
    st_w3d["target_matrix"]["fused3d_tp_rms::b200"]["status"] = "LOCKED"
    st_w3d_p.write_text(json.dumps(st_w3d, indent=2), encoding="utf-8")
    ra = reopen_affected_all_windows(
        cfg,
        session_id="s_parent",
        changed_files=["src/invariant_kernel/kernels/common/rms_norm.py"],
        apply=True,
    )
    assert ra["total_affected"] == 1
    st_w3d_after = json.loads(st_w3d_p.read_text(encoding="utf-8"))
    assert st_w3d_after["target_matrix"]["fused3d_tp_rms::b200"]["status"] == "REOPEN"

    # Guardrail 5: Disjoint GPU slot leases + pure-stdlib live HTML board rendering
    acquire_slot(cfg, "w2d", "slot_0", "sub_1", "base_rms", ["src/invariant_kernel/kernels/common/rms_norm.py"])
    with pytest.raises(KsoStateError, match="SLOT_FILE_OVERLAP"):
        acquire_slot(cfg, "w2d", "slot_1", "sub_2", "other_op", ["src/invariant_kernel/kernels/common/rms_norm.py"])
    vd_bad = verify_slot_files(cfg, "w2d", "slot_0", ["src/invariant_kernel/kernels/common/dist_p2p.py"])
    assert not vd_bad["passed"]
    vd_ok = verify_slot_files(cfg, "w2d", "slot_0", ["src/invariant_kernel/kernels/common/rms_norm.py"])
    assert vd_ok["passed"]
    release_slot(cfg, "w2d", "slot_0", holder_id="sub_1")

    board = export_board_json(cfg, out_path=tmp_path / "runs" / "board.json")
    html_out = tmp_path / "runs" / "board_live.html"
    html_str = render_board_html(board, out_path=html_out)
    assert html_out.is_file() and "SOL Optimization Live Board" in html_str and "oss_guardrails" in html_str


def test_zero_topology_three_layer_derivation_and_live_ast_reopen(tmp_path: Path) -> None:
    """Verify 3-layer zero-topology derivation (AST import + forward() 2D fusion + parallel 3D) & live AST reopen."""
    from tools.sol_opt.config import load_kso_config
    from tools.sol_opt.planner import build_dependency_plan, emit_config_from_plan
    from tools.sol_opt.state import init_window_state, override_action

    # 1. Zero-topology mode on the real repository (no --topology file passed!)
    plan = build_dependency_plan(repo_root=REPO_ROOT, gpu="b200")
    assert plan["derivation_mode"] == "zero_topology_ast_parallel"
    assert plan["stats"]["models"] == 7
    assert plan["stats"]["static_ast_2d_fusions"] >= 5
    assert plan["stats"]["parallel_derived_3d_fusions"] >= 3

    static_ids = {c["id"] for c in plan["static_fusion_mining"]["candidates"]}
    assert "auto_fuse2d_lm_head__cross_entropy" in static_ids
    assert "auto_fuse2d_rmsnorm__fp8_quant" in static_ids
    assert "auto_fuse2d_rmsnorm__rope" in static_ids
    assert "auto_fuse2d_linear__swiglu_act" in static_ids
    # Guard against gemma4 false-positive linear match and cross-FFN fake rmsnorm->mhc edge
    assert "auto_fuse2d_rmsnorm__linear" not in static_ids
    assert "auto_fuse2d_rmsnorm__mhc" not in static_ids
    for fc in plan["fusion_candidates"]:
        assert fc["files"], f"Zero-topology fusion candidate {fc['id']} must have non-empty files[]"

    # Existing fused kernel inventory covers both 2D and 3D with zero verl glue
    ex_f = plan["existing_fused_kernels"]
    assert any(e["dim"] == "3d" for e in ex_f)
    assert not any("verl/" in e["file"] for e in ex_f)

    # Layer 3 parallel specs split active_axes vs code_capable_axes and ground SP-PLE + FSDP2
    ps = plan["parallel_specs"]
    assert ps["deepseek_v41"]["tp"] == 8 and ps["deepseek_v41"]["ep"] == 8 and ps["deepseek_v41"]["nnodes"] == 4
    assert ps["glm5"]["tp"] == 8 and ps["glm5"]["ep"] == 8 and ps["glm5"]["nnodes"] >= 4
    assert ps["qwen38"]["tp"] == 4 and ps["qwen38"]["ep"] == 8 and ps["qwen38"]["sp"] > 1
    assert ps["gemma4"]["tp"] == 1 and ps["gemma4"]["ep"] == 1 and ps["gemma4"]["fsdp"] == 8
    assert ps["qwen35"]["active_axes"]["ep"] == 1 and ps["qwen35"]["code_capable_axes"].get("ep", 1) > 1
    fsdp_fc = next(fc for fc in plan["fusion_candidates"] if fc["id"] == "auto_fuse3d_fsdp2_fp8_allgather")
    assert set(fsdp_fc["models"]) == {"deepseek_v41", "glm5", "inkling2"}
    assert any(fc["id"] == "auto_fuse3d_sp_allgather_ple_sconv" for fc in plan["fusion_candidates"])

    # No self-couplings and every 2D->3D coupling points from 2D -> 3D
    assert plan["couplings_2d_to_3d"]
    for cp in plan["couplings_2d_to_3d"]:
        assert cp["from_2d"] != cp["to_3d"]

    # Zero-topology emitted config must be valid with strict cross-window disjoint ownership
    # AND must NEVER place core 2D base kernels into w2d.forbidden_files!
    cfg_zero_p = tmp_path / "zero_topo.json"
    cfg_zero_p.write_text(emit_config_from_plan(plan, window_tag="zero_b200", gpu="b200"), encoding="utf-8")
    cfg_zero = load_kso_config(cfg_zero_p)
    assert len(cfg_zero["windows"]) == 2
    w2d_forb = cfg_zero["windows"][0]["forbidden_files"]
    assert not any(
        tok in f for f in w2d_forb for tok in ("sm100_core", "rms_norm", "fp8/linear", "fp8/quant", "sm100_swiglu")
    ), f"2D base files leaked into w2d.forbidden_files: {w2d_forb}"

    # 2. Synthetic repo: adding a new CP>1 axis auto-derives CP 3D comm+fusion without editing topology.toml
    syn = tmp_path / "syn_repo"
    (syn / "src" / "demo_pkg" / "kernels" / "common").mkdir(parents=True)
    (syn / "src" / "demo_pkg" / "integrations" / "transformers" / "alpha").mkdir(parents=True)
    (syn / "configs" / "rl" / "models").mkdir(parents=True)
    (syn / "src" / "demo_pkg" / "__init__.py").write_text("", encoding="utf-8")
    (syn / "src" / "demo_pkg" / "kernels" / "__init__.py").write_text("", encoding="utf-8")
    (syn / "src" / "demo_pkg" / "kernels" / "common" / "__init__.py").write_text("", encoding="utf-8")
    (syn / "src" / "demo_pkg" / "kernels" / "common" / "rms_norm.py").write_text("def rms_norm(x): return x\n", encoding="utf-8")
    (syn / "src" / "demo_pkg" / "kernels" / "common" / "fa4_attn.py").write_text("def fa4_attn(x): return x\n", encoding="utf-8")
    (syn / "src" / "demo_pkg" / "kernels" / "common" / "fused_head.py").write_text("def fused_head(x): return x\n", encoding="utf-8")
    (syn / "src" / "demo_pkg" / "integrations" / "transformers" / "alpha" / "modeling.py").write_text(
        "from demo_pkg.kernels.common.rms_norm import rms_norm\n"
        "from demo_pkg.kernels.common.fa4_attn import fa4_attn\n"
        "def forward(x):\n"
        "    h = rms_norm(x)\n"
        "    q = rotary_emb(h)\n"
        "    return fa4_attn(q)\n",
        encoding="utf-8",
    )
    (syn / "configs" / "rl" / "models" / "alpha.yaml").write_text(
        "actor_rollout_ref:\n  rollout:\n    context_parallel_size: 4\n",
        encoding="utf-8",
    )
    syn_plan = build_dependency_plan(repo_root=syn, package="demo_pkg", gpu="b200")
    assert syn_plan["parallel_specs"]["alpha"]["cp"] == 4
    syn_fids = {fc["id"] for fc in syn_plan["fusion_candidates"]}
    assert "auto_fuse2d_rmsnorm__rope" in syn_fids
    assert "auto_fuse2d_rope__attn" in syn_fids
    assert "auto_fuse3d_cp_ring_attn" in syn_fids
    assert any(
        cp["from_2d"] == "common_fa4_attn" and cp["to_3d"] == "auto_fuse3d_cp_ring_attn"
        for cp in syn_plan["couplings_2d_to_3d"]
    )

    # 3. Layer 1 live AST reopen: editing fused_head.py AFTER init to import rms_norm.py
    #    must automatically reopen locked fused_head when rms_norm.py changes!
    cfg_syn_p = tmp_path / "syn_sol_opt.json"
    cfg_syn_p.write_text(
        json.dumps(
            {
                "schema_version": 3,
                "project": {"name": "demo_pkg"},
                "paths": {"runs_dir": str(tmp_path / "syn_runs")},
                "windows": [
                    {
                        "tag": "w_syn",
                        "gpus": ["b200"],
                        "worktree": str(syn),
                        "targets": [
                            {
                                "id": "fused_head",
                                "name": "Fused Head",
                                "category": "onchip_coupled",
                                "depends_files": ["src/demo_pkg/kernels/common/fused_head.py"],
                            }
                        ],
                    }
                ],
                "gates": {"L0_STATIC": {"cmd": "true", "required_for_s3": True}},
            }
        ),
        encoding="utf-8",
    )
    cfg_syn = load_kso_config(cfg_syn_p)
    init_window_state(cfg_syn, "w_syn", "s_live")
    st_p = tmp_path / "syn_runs" / "state_w_syn.json"
    st = json.loads(st_p.read_text(encoding="utf-8"))
    st["target_matrix"]["fused_head::b200"]["status"] = "LOCKED"
    st_p.write_text(json.dumps(st, indent=2), encoding="utf-8")

    # Mutate dependency graph AFTER init: fused_head now imports rms_norm
    (syn / "src" / "demo_pkg" / "kernels" / "common" / "fused_head.py").write_text(
        "from demo_pkg.kernels.common.rms_norm import rms_norm\n"
        "def fused_head(x): return rms_norm(x)\n",
        encoding="utf-8",
    )
    res_ra = override_action(
        cfg_syn,
        "w_syn",
        "reopen-affected",
        session_id="s_live",
        changed_files=["src/demo_pkg/kernels/common/rms_norm.py"],
        apply=True,
    )
    assert "fused_head::b200" in res_ra["detail"]["affected"]
    assert "src/demo_pkg/kernels/common/fused_head.py" in res_ra["detail"]["live_impacted_files"]
    st_after = json.loads(st_p.read_text(encoding="utf-8"))
    assert st_after["target_matrix"]["fused_head::b200"]["status"] == "REOPEN"


@pytest.mark.contract
def test_sol_opt_zero_orphan_coverage_and_dag_contracts(tmp_path: Path) -> None:
    """Lock 0-orphan kernel coverage, 4-tier DAG monotonicity, and Trace hot-kernel reconciliation."""
    from tools.sol_opt.planner import build_dependency_plan

    plan = build_dependency_plan(REPO_ROOT, gpu="b200")
    cov = plan["coverage_audit"]
    assert cov["zero_orphan_ok"] is True, f"Uncovered kernels: {cov}"
    assert cov["uncovered_kernel_files"] == []
    assert cov["uncovered_integration_kernels"] == []
    assert cov["covered_kernel_files"] == cov["total_kernel_files"] >= 190
    assert "src/invariant_kernel/integrations/vllm/symm_p2p.py" in cov["integration_kernel_files"]
    assert "src/invariant_kernel/integrations/vllm/copy_all_gather.py" in cov["integration_kernel_files"]
    assert len(plan["comm_boundary_map"]) >= 20

    # Strict 4-tier DAG monotonicity: base_2d || base_3d -> fused_2d -> fused_3d
    cands = plan["candidates_ordered"]
    by_id = {c["id"]: c for c in cands}
    stage_rank = {"base_2d": 0, "base_3d": 0, "fused_2d": 1, "fused_3d": 2}
    for c in cands:
        st = c["layer_stage"]
        deps = c["depends_targets"]
        if st in ("base_2d", "base_3d"):
            assert deps == [], f"{c['id']} ({st}) must be a parallel root, got deps={deps}"
        elif st == "fused_2d":
            assert all(by_id[d]["layer_stage"] == "base_2d" for d in deps), f"fused_2d {c['id']} bad deps={deps}"
        else:
            assert all(by_id[d]["layer_stage"] in ("base_2d", "base_3d", "fused_2d") for d in deps)
            assert all(stage_rank[by_id[d]["layer_stage"]] < stage_rank[st] for d in deps)

    # Trace reconciliation must flag hot (>=1%) kernels that map to no candidate
    trace_p = tmp_path / "hot_trace.json"
    trace_p.write_text(
        json.dumps(
            {
                "traceEvents": [
                    {"ph": "X", "cat": "kernel", "name": "rms_norm_fwd_kernel", "ts": 0, "dur": 400, "tid": 7},
                    {"ph": "X", "cat": "kernel", "name": "mystery_untracked_xyz_kernel", "ts": 410, "dur": 600, "tid": 7},
                ]
            }
        ),
        encoding="utf-8",
    )
    t_plan = build_dependency_plan(REPO_ROOT, gpu="b200", trace_path=trace_p)
    unmapped = [u["kernel"] for u in t_plan["coverage_audit"]["unmapped_trace_hot_kernels"]]
    assert any("mystery_untracked_xyz" in k for k in unmapped)


@pytest.mark.contract
def test_sol_opt_four_scopes_golden_isolation() -> None:
    """Golden static-query assertions for Triggers B(model), C(parallel), and D(diff)."""
    from tools.sol_opt.planner import build_dependency_plan, slice_plan_by_scope

    plan = build_dependency_plan(REPO_ROOT, gpu="b200")

    # Trigger B: --scope model isolates a single model and tags shared P1 as verify_new_shapes_only
    pm = slice_plan_by_scope(plan, scope="model", models=["deepseek_v41"])
    m_ids = set(pm["scope_selection"]["selected_target_ids"])
    assert "excl_deepseek_v41" in m_ids
    assert "excl_gemma4" not in m_ids and "excl_qwen38" not in m_ids
    p1_actions = {
        c["trigger_action"]
        for c in pm["candidates_ordered"]
        if c["phase"] == 1 and c["fan_in"] >= 2
    }
    assert p1_actions == {"verify_new_shapes_only"}

    # Trigger C: --scope parallel sp selects only SP 3D fusion + read-only 2D boundary refs (no FA4 leak)
    pp = slice_plan_by_scope(plan, scope="parallel", axis=["sp"])
    assert pp["scope_selection"]["selected_target_ids"] == ["auto_fuse3d_sp_allgather_ple_sconv"]
    assert "excl_qwen38" in pp["scope_selection"]["boundary_2d_refs"]
    assert "common_fa4" not in pp["scope_selection"]["boundary_2d_refs"]
    assert all(c["layer_stage"] in ("base_3d", "fused_3d") for c in pp["candidates_ordered"])

    # Trigger D1: editing vit_fa4.py hits {common_vit_fa4, excl_deepseek_v41, excl_inkling2} with zero FSDP2/EP leak
    pd_vit = slice_plan_by_scope(
        plan, scope="diff", changed_files=["src/invariant_kernel/kernels/common/vit_fa4.py"]
    )
    vit_ids = set(pd_vit["scope_selection"]["selected_target_ids"])
    assert {"common_vit_fa4", "excl_deepseek_v41", "excl_inkling2"} <= vit_ids
    assert "auto_fuse3d_fsdp2_fp8_allgather" not in vit_ids
    assert "common_moe_ep_all2all" not in vit_ids
    assert "excl_gemma4" not in vit_ids and "excl_qwen35" not in vit_ids

    # Trigger D2: editing rms_norm.py cascades base_2d -> fused_2d -> TP fused_3d, skipping EP/FSDP2
    pd_rms = slice_plan_by_scope(
        plan, scope="diff", changed_files=["src/invariant_kernel/kernels/common/rms_norm.py"]
    )
    rms_ids = set(pd_rms["scope_selection"]["selected_target_ids"])
    assert {"common_rms_norm", "auto_fuse2d_rmsnorm__fp8_quant", "auto_fuse3d_tp_ar_residual_norm"} <= rms_ids
    assert "auto_fuse3d_fsdp2_fp8_allgather" not in rms_ids
    assert "common_ep_tree" not in rms_ids and "common_dist_p2p" not in rms_ids

    # Trigger D3: editing shared helper cute_ptx_math.py propagates cleanly to importing kernels
    pd_helper = slice_plan_by_scope(
        plan, scope="diff", changed_files=["src/invariant_kernel/kernels/common/cute_ptx_math.py"]
    )
    assert len(pd_helper["scope_selection"]["selected_target_ids"]) >= 10
    assert "common_rms_norm" in pd_helper["scope_selection"]["selected_target_ids"]




