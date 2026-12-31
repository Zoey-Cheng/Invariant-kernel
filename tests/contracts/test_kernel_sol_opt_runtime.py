# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contract tests for tools.kernel_sol_opt runtime (SOL, policy, judge, state, locks, CLI, board, and 3D comm)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys

import pytest

from tools.kernel_sol_opt.step3_auto_opt.board import render_board_html
from tools.kernel_sol_opt.step3_auto_opt.comm_3d import (
    SUPPORTED_OPS,
    _load_real_fixture,
    build_comm_3d_round_payload,
    compute_comm_bytes,
    main as runner_main,
)
from tools.kernel_sol_opt.step4_merge.gate import audit_window, compute_paired_ci, run_declared_gate, verify_fusion_audit, verify_real_data_manifest
from tools.kernel_sol_opt.step3_auto_opt.judge import CLEARED_STATUSES, evaluate_item, judge_round
from tools.kernel_sol_opt.step3_auto_opt.kbench_bridge import convert_kbench_to_round
from tools.kernel_sol_opt.step3_auto_opt.locks import KsoStateError, acquire_slot, lease_action, release_slot
from tools.kernel_sol_opt.step3_auto_opt.state import (
    check_stop,
    init_window_state,
    override_action,
    record_gate_result,
    reopen_affected_all_windows,
    select_next,
    sync_plan_targets,
)
from tools.kernel_sol_opt.cli import main as cli_main
from tools.kernel_sol_opt.config import load_kso_config
from tools.kernel_sol_opt.sol import compute_item_sol, evaluate_spec, load_gpu_specs, rank_fusion_candidates

REPO_ROOT = Path(__file__).resolve().parents[2]


# --- 1. SOL Calculator, Policy Sync, Judge Gates & KBench Bridge ---

def _make_prof_and_receipt(tmp_path: Path, *, name: str = "p1", target_id: str = "t1", gpu: str = "b200") -> tuple[Path, Path]:
    prof = tmp_path / f"{name}.ncu"
    prof.write_text(f"ncu-data-{name}", encoding="utf-8")
    rec = tmp_path / f"{name}_receipt.json"
    rec.write_text(
        json.dumps(
            {
                "passed": True,
                "gpu": gpu,
                "target_id": target_id,
                "manifest_sha256": "abc123",
                "git_head": "deadbeef",
                "zero_ulp": True,
                "diff_bits": 0,
            }
        ),
        encoding="utf-8",
    )
    return prof, rec


@pytest.mark.contract
def test_sol_four_engine_hot_l2_small_m_and_3d_wire_bytes(tmp_path: Path) -> None:
    """Verify 4-engine SOL, hot_l2 ceiling + compute cap, Small-M 1.15x floor, and 3D collective bytes."""
    specs = load_gpu_specs()
    b200 = specs["gpus"]["b200"]

    # Hot-L2 uses L2 bandwidth instead of HBM, while still enforcing TC theoretical ceiling
    hot = compute_item_sol(
        {"category": "single_2d", "precision": "bf16", "l2_regime": "hot_l2", "lat_cur_us": 10.0, "flops": 30e9, "bytes_fused": 140e6},
        b200,
    )
    assert hot["sol_theo_pct"] > 100.0  # 30e9 / 2250e6 = 13.33us > 10us

    # Small-M latency floor applies unified 1.15x bound
    sm = compute_item_sol(
        {"category": "single_2d", "small_m_latency": True, "lat_cur_us": 6.0, "flops": 1e6, "bytes_fused": 1e6},
        b200,
    )
    assert sm["t_floor_us"] > 0 and sm["below_small_m_knee"] is True

    # 3D collective auto-derives NVLink bytes from collective_op + world_size + payload_bytes
    c3d = compute_item_sol(
        {"category": "comm_3d", "collective_op": "all_reduce", "world_size": 8, "payload_bytes": 16_000_000, "t_local_us": 50.0, "lat_cur_us": 60.0},
        b200,
    )
    assert c3d["derived_comm_bytes"] > 0 and c3d["ratio_vs_practical_overlap"] is not None

    # evaluate_spec evaluates a full bucketed op spec dict cleanly
    ev = evaluate_spec(
        {"op": "rms", "gpu": "b200", "category": "single_2d", "buckets": [{"name": "b1", "lat_cur_us": 10.0, "flops": 1e8, "bytes_fused": 7e7}]},
        specs,
    )
    assert ev["buckets"][0]["sol_practical_pct"] > 90.0


@pytest.mark.contract
def test_strict_hygiene_gates_memory_slack_and_zero_ulp(tmp_path: Path) -> None:
    """Enforce forward 0-ULP, memory limits with small-tensor slack (+64/+4 MiB), and +1 canary."""
    b200 = load_gpu_specs()["gpus"]["b200"]
    prof, rec = _make_prof_and_receipt(tmp_path)
    base_item = {
        "id": "t1",
        "category": "single_2d",
        "track": "forward_0ulp",
        "lat_base_us": 12.0,
        "lat_cur_us": 10.0,
        "flops": 1e9,
        "bytes_fused": 7e7,
        "oss_sota_lib": "cuBLAS",
        "oss_sota_us": 11.0,
        "canary_plus1_ratio": 1.02,
        "vs_prev_ci": {"lo": 1.15, "hi": 1.25, "n_pairs": 20},
        "profiler_artifact": {"tool": "ncu", "path": str(prof)},
        "benchmark_receipt_path": str(rec),
        "require_benchmark_receipt": True,
        "require_strict_hygiene": True,
    }

    # 1. Forward 0-ULP violation -> REGRESSION
    bad_ulp = evaluate_item({**base_item, "zero_ulp": False, "peak_memory_ratio": 1.0, "saved_memory_ratio": 1.0}, b200, {}, [], [], strict=True)
    assert bad_ulp["status"] == "REGRESSION" and "ZERO_ULP" in bad_ulp["reason"]

    # 2. Small-tensor peak memory delta <= +64 MiB allowed; > +64 MiB fails
    mib = 1024 * 1024
    ok_slack = evaluate_item(
        {
            **base_item,
            "zero_ulp": True,
            "base_peak_memory_bytes": 10 * mib,
            "peak_memory_bytes": 12 * mib,  # 1.20x ratio, but only +2 MiB <= +64 MiB
            "base_saved_memory_bytes": 2 * mib,
            "saved_memory_bytes": 3 * mib,  # 1.50x ratio, but only +1 MiB <= +4 MiB
        },
        b200,
        {},
        [],
        [],
        strict=True,
    )
    assert ok_slack["status"] == "DONE_SOL"

    bad_mem = evaluate_item(
        {**base_item, "zero_ulp": True, "base_peak_memory_bytes": 1000 * mib, "peak_memory_bytes": 1200 * mib, "saved_memory_ratio": 1.0},
        b200,
        {},
        [],
        [],
        strict=True,
    )
    assert bad_mem["status"] == "REGRESSION" and "MEMORY_REGRESSION" in bad_mem["reason"]


@pytest.mark.contract
def test_done_wall_blocks_self_signoff_and_duplicate_profiler_sha(tmp_path: Path) -> None:
    """DONE_WALL rejects self-signoff and requires distinct profiler SHAs across dead-end hypotheses."""
    b200 = load_gpu_specs()["gpus"]["b200"]
    prof1, rec = _make_prof_and_receipt(tmp_path, name="p1")
    sign_p = tmp_path / "signoff.json"
    sign_p.write_text(
        json.dumps(
            {
                "approved": True,
                "verdict": "DONE_WALL",
                "gpu": "b200",
                "floor_revision": 1,
                "judge_session_id": "worker_same",
                "profiler_artifact_sha": "mismatch_or_same",
            }
        ),
        encoding="utf-8",
    )
    dead_ends = [
        {"target_id": "t1", "gpu": "b200", "floor_revision": 1, "hypothesis_id": "h1", "round": 2, "gain_ub": 0.5, "profiler_sha": "dup_sha_123456"},
        {"target_id": "t1", "gpu": "b200", "floor_revision": 1, "hypothesis_id": "h2", "round": 3, "gain_ub": 0.4, "profiler_sha": "dup_sha_123456"},
    ]
    ev = evaluate_item(
        {
            "id": "t1",
            "category": "single_2d",
            "lat_base_us": 50.0,
            "lat_cur_us": 45.0,
            "flops": 1e8,
            "bytes_fused": 7e7,
            "zero_ulp": True,
            "peak_memory_ratio": 1.0,
            "saved_memory_ratio": 1.0,
            "canary_plus1_ratio": 1.0,
            "vs_prev_ci": {"lo": 1.0, "hi": 1.01, "n_pairs": 20},
            "oss_sota_lib": "cuBLAS",
            "oss_sota_us": 45.0,
            "profiler_artifact": {"tool": "ncu", "path": str(prof1)},
            "benchmark_receipt_path": str(rec),
            "judge_signoff_path": str(sign_p),
            "require_benchmark_receipt": True,
            "require_strict_hygiene": True,
            "worker_session_id": "worker_same",
        },
        b200,
        {},
        [],
        dead_ends,
        strict=True,
    )
    assert ev["status"] == "OPEN"
    assert "DONE_BUDGET" in CLEARED_STATUSES


@pytest.mark.contract
def test_fusion_audit_and_paired_ci_math(tmp_path: Path) -> None:
    """Exercise ``fusion.py`` verification/ranking and ``gate.compute_paired_ci``."""
    prof = tmp_path / "ovl.ncu"
    prof.write_text("ncu-overlap-proof", encoding="utf-8")
    ok, _, _ = verify_fusion_audit(
        {"id": "rms_norm", "fusion_audit_required": True},
        {
            "fusion_audit": {
                "non_fusible_reason_code": "single_kernel_already_fused",
                "non_fusible_evidence": "Single pass already fuses residual add + RMSNorm + FP8 quant.",
                "overlap_attempted": True,
                "overlap_mechanism": "warp_specialized_tma_mma",
                "overlap_evidence": "NCU trace confirms TMA producer warps fully hide epilogue stores.",
                "overlap_profiler_artifact": {"tool": "ncu", "path": str(prof)},
            }
        },
        [],
        strict=True,
    )
    assert ok is True
    b200 = load_gpu_specs()["gpus"]["b200"]
    ranked = rank_fusion_candidates(
        [
            {"name": "low", "bytes_unfused": 110e6, "bytes_fused": 100e6, "flops": 1e8, "lat_cur_us": 20.0, "e2e_share": 0.01},
            {"name": "high", "bytes_unfused": 300e6, "bytes_fused": 100e6, "flops": 1e8, "lat_cur_us": 50.0, "e2e_share": 0.10},
        ],
        b200,
    )
    assert ranked["ranked"][0]["name"] == "high"
    ci = compute_paired_ci([12.0] * 24, [10.0] * 24)
    assert int(ci["n_pairs"]) == 24 and ci["ci_lo"] > 1.15


@pytest.mark.contract
def test_kbench_bridge_to_strict_judge_round_trip_no_deadlock(tmp_path: Path) -> None:
    """Real ``kbench_bridge`` output at round > 0 must satisfy strict hygiene without OPEN deadlock."""
    kbench_p = tmp_path / "kbench.jsonl"
    rec_rows = [
        {
            "arm": "baseline",
            "case": {"tokens": 4096, "hidden": 4096},
            "route": "baseline",
            "measurement": {
                "samples_ms": [0.012] * 20,
                "memory": {"active_peak_bytes": 100_000_000, "saved_state_bytes": 50_000_000},
                "cache": {"policy": "cold"},
            },
            "manifest_sha256": "deadbeef1234",
        },
        {
            "arm": "candidate",
            "case": {"tokens": 4096, "hidden": 4096},
            "route": "candidate",
            "measurement": {
                "samples_ms": [0.010] * 20,
                "memory": {"active_peak_bytes": 101_000_000, "saved_state_bytes": 50_000_000},
                "changed_input_graph": [{"exact": True}],
                "cache": {"policy": "cold"},
            },
            "baseline_samples_us": [12.0] * 20,
            "candidate_samples_us": [10.0] * 20,
            "manifest_sha256": "deadbeef1234",
        },
        {
            "arm": "baseline",
            "case": {"tokens": 4097, "hidden": 4096, "canary_plus1": True},
            "route": "baseline",
            "measurement": {"samples_ms": [0.010] * 20},
            "manifest_sha256": "deadbeef1234",
        },
        {
            "arm": "candidate",
            "case": {"tokens": 4097, "hidden": 4096, "canary_plus1": True},
            "route": "candidate",
            "measurement": {"samples_ms": [0.0102] * 20, "changed_input_graph": [{"exact": True}]},
            "manifest_sha256": "deadbeef1234",
        },
    ]
    kbench_p.write_text("\n".join(json.dumps(r) for r in rec_rows) + "\n", encoding="utf-8")
    r_out = tmp_path / "r1.json"
    payload = convert_kbench_to_round(
        kbench_p,
        gpu="b200",
        target_id="rms_norm",
        round_num=1,
        out_round_path=r_out,
    )
    prof, _ = _make_prof_and_receipt(tmp_path, name="kb", target_id="rms_norm")
    payload["items"][0]["profiler_artifact"] = {"tool": "ncu", "path": str(prof)}
    payload["items"][0]["oss_sota_lib"] = "QuACK"
    payload["items"][0]["oss_sota_us"] = 21.0
    r_out.write_text(json.dumps(payload), encoding="utf-8")

    cfg_p = tmp_path / "sol_opt.json"
    cfg_p.write_text(
        json.dumps(
            {
                "schema_version": 3,
                "project": {"name": "demo"},
                "paths": {"runs_dir": str(tmp_path / "runs")},
                "windows": [
                    {
                        "tag": "w2d",
                        "gpus": ["b200"],
                        "require_benchmark_receipt": True,
                        "require_strict_hygiene": True,
                        "sota_required": True,
                        "targets": [{"id": "rms_norm", "name": "RMS", "category": "single_2d"}],
                    }
                ],
                "gates": {"L0_STATIC": {"cmd": "true", "required_for_s3": True}},
            }
        ),
        encoding="utf-8",
    )
    cfg = load_kso_config(cfg_p)
    st = init_window_state(cfg, "w2d", "s1")
    res = judge_round(payload, r_out, cfg["windows"][0], tmp_path / "out", state_doc=st, strict=True)
    it = res["items"][0]
    assert it.get("hygiene_blockers", []) == []
    assert it["status"] == "DONE_SOL"


@pytest.mark.contract
def test_hot_l2_and_rank_occurrences() -> None:
    """Verify hot_l2 uses L2 BW consistently, blocks >100.5% L2 peak inflation, and ranks fusions with occurrences."""
    specs = load_gpu_specs()
    b200 = specs["gpus"]["b200"]
    # hot_l2 with bytes_unfused = 1.05 * bytes_fused must yield ~4.8% fusion_gap_pct (NOT ~62% from HBM/L2 mismatch)
    m_l2 = compute_item_sol(
        {"category": "multi_serial", "precision": "bf16", "l2_regime": "hot_l2", "lat_cur_us": 20.0, "bytes_fused": 100e6, "bytes_unfused": 105e6},
        b200,
    )
    assert m_l2["bottleneck_engine"] == "l2"
    assert m_l2["fusion_gap_pct"] is not None and m_l2["fusion_gap_pct"] < 10.0

    # sub_kernels triggers L2 resident warning when sum(bytes) > bytes_fused fits in L2
    m_sk = compute_item_sol(
        {
            "category": "multi_serial",
            "precision": "bf16",
            "lat_cur_us": 50.0,
            "bytes_fused": 80e6,
            "sub_kernels": [{"bytes": 50e6}, {"bytes": 50e6}],
        },
        b200,
    )
    assert m_sk["l2_resident_warning"] is not None

    # 3D comm_3d optional t_epilogue_us contributes to serial unfused time
    m_3d = compute_item_sol(
        {"category": "comm_3d", "t_local_us": 100.0, "t_comm_us": 100.0, "t_epilogue_us": 20.0, "lat_cur_us": 110.0},
        b200,
    )
    assert m_3d["t_unfused_us"] == pytest.approx(220.0)
    assert m_3d["delta_us"] == pytest.approx(120.0)

    # Judge hot_l2 beating theoretical L2 peak (>100.5%) must still trigger FLOOR_INVALIDATED (no unbounded L2 bypass)
    ev = evaluate_item(
        {
            "target_id": "t_hot_l2",
            "gpu": "b200",
            "category": "single_2d",
            "precision": "bf16",
            "l2_regime": "hot_l2",
            "flops": 1e9,
            "bytes_fused": 200e6,
            "lat_base_us": 12.0,
            "lat_prev_us": 12.0,
            "lat_cur_us": 8.0,
            "zero_ulp": True,
            "diff_bits": 0,
            "profiler_artifact": "ok.ncu",
            "strict_hygiene": False,
        },
        b200,
        specs["stopping_thresholds"],
        [],
        [],
    )
    assert ev["status"] == "FLOOR_INVALIDATED"

    # rank_fusion_candidates respects occurrences multiplier and saved_memory_mb ordering
    ranked = rank_fusion_candidates(
        [
            {"id": "low_occ", "category": "multi_serial", "bytes_fused": 100e6, "bytes_unfused": 200e6, "occurrences": 1},
            {"id": "high_occ", "category": "multi_serial", "bytes_fused": 100e6, "bytes_unfused": 200e6, "occurrences": 32},
        ],
        b200,
        layer_us=5000.0,
    )
    assert ranked["selected_candidates"][0] == "high_occ"
    assert ranked["ranked"][0]["occurrences"] == 32
    assert ranked["ranked"][0]["total_delta_us"] == pytest.approx(ranked["ranked"][0]["delta_us"] * 32, rel=1e-2)


@pytest.mark.contract
def test_backward_tol_fail_closed_gate(tmp_path: Path) -> None:
    """backward_tol track must fail closed on low cosine / missing verification and pass when verified."""
    specs = load_gpu_specs()
    b200 = specs["gpus"]["b200"]
    prof = tmp_path / "bwd.ncu-rep"
    prof.write_bytes(b"real-ncu-profiler-bytes-0123456789")
    base_item = {
        "id": "bwd_norm",
        "category": "single_2d",
        "precision": "bf16",
        "track": "backward_tol",
        "flops": 1e9,
        "bytes_fused": 700e6,
        "lat_base_us": 130.0,
        "lat_cur_us": 100.0,
        "vs_base_ci": {"lo": 1.25, "hi": 1.35, "n_pairs": 25},
        "vs_prev_ci": {"lo": 1.05, "hi": 1.12, "n_pairs": 25},
        "peak_memory_ratio": 1.0,
        "saved_memory_ratio": 1.0,
        "canary_plus1_ratio": 1.05,
        "require_strict_hygiene": True,
        "profiler_artifact": {"tool": "ncu", "path": str(prof)},
    }
    ev_bad = evaluate_item({**base_item, "cosine": 0.998}, b200, specs["stopping_thresholds"], [], [])
    assert ev_bad["status"] == "REGRESSION" and "BACKWARD_TOL_VIOLATION" in ev_bad["reason"]

    ev_miss = evaluate_item(dict(base_item), b200, specs["stopping_thresholds"], [], [])
    assert ev_miss["status"] == "OPEN"
    assert any("backward_tol" in b for b in ev_miss.get("hygiene_blockers", []))

    ev_ok = evaluate_item({**base_item, "bwd_tol": True, "cosine": 0.99995}, b200, specs["stopping_thresholds"], [], [])
    assert ev_ok["status"] == "DONE_SOL" and ev_ok["bwd_tol_verified"] is True


@pytest.mark.contract
def test_kbench_bridge_real_samples_ci_and_fail_closed_validation(tmp_path: Path) -> None:
    """#1: kbench_bridge computes real paired CI from measurement.samples_ms, rejects bad arm/missing baseline, and never clones vs_base_ci for R2+."""
    # Real record.schema.json rows with jittered samples_ms (no legacy baseline_samples_us fields)
    rows = [
        {"arm": "baseline", "case": {"tokens": 4096, "hidden": 4096}, "measurement": {"samples_ms": [0.100 + 0.001 * (i % 4) for i in range(24)]}},
        {"arm": "candidate", "case": {"tokens": 4096, "hidden": 4096}, "measurement": {"samples_ms": [0.060 + 0.001 * ((i + 1) % 4) for i in range(24)]}},
    ]
    kb = tmp_path / "real_schema.jsonl"
    kb.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    p1 = convert_kbench_to_round(kb, gpu="b200", target_id="norm", round_num=1)
    ci1 = p1["items"][0]["vs_base_ci"]
    assert ci1["n_pairs"] == 24 and ci1["lo"] < ci1["hi"] and p1["items"][0]["vs_prev_ci"] == ci1

    # Round >= 2 must NOT clone vs_base_ci into vs_prev_ci
    p2 = convert_kbench_to_round(kb, gpu="b200", target_id="norm", round_num=2)
    assert "vs_base_ci" in p2["items"][0] and "vs_prev_ci" not in p2["items"][0]

    # Multi-case aggregation must NOT inflate n_pairs (5 shapes x 4 iters -> n_pairs == 4, not 20)
    multi_rows = []
    for k_idx in range(5):
        case_d = {"tokens": 1024 * (k_idx + 1), "hidden": 4096}
        multi_rows.append({"arm": "baseline", "case": case_d, "measurement": {"samples_ms": [0.10 + 0.01 * k_idx] * 4}})
        multi_rows.append({"arm": "candidate", "case": case_d, "measurement": {"samples_ms": [0.05 + 0.005 * k_idx] * 4}})
    mkb = tmp_path / "multi_case.jsonl"
    mkb.write_text("\n".join(json.dumps(r) for r in multi_rows) + "\n", encoding="utf-8")
    pm = convert_kbench_to_round(mkb, gpu="b200", target_id="norm", round_num=1)
    assert pm["items"][0]["vs_base_ci"]["n_pairs"] == 4
    assert all(b["vs_base_ci"]["n_pairs"] == 4 for b in pm["items"][0]["buckets"])

    # Invalid/missing arm fails closed
    bad_arm = tmp_path / "bad_arm.jsonl"
    bad_arm.write_text(json.dumps({"case": {"tokens": 4096, "hidden": 4096}, "measurement": {"samples_ms": [0.1] * 5}}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="arm"):
        convert_kbench_to_round(bad_arm, gpu="b200", target_id="norm", round_num=1)

    # Missing baseline at round > 0 fails closed
    no_base = tmp_path / "no_base.jsonl"
    no_base.write_text(json.dumps({"arm": "candidate", "case": {"tokens": 4096, "hidden": 4096}, "measurement": {"samples_ms": [0.1] * 5}}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing baseline"):
        convert_kbench_to_round(no_base, gpu="b200", target_id="norm", round_num=1)


@pytest.mark.contract
def test_partial_round_never_clears_window_prematurely_and_reports_corrupt_dead_ends(tmp_path: Path) -> None:
    """#2 & #6: --partial evaluates single ACTIVE target without premature ALLOW_STOP/S2_CLEARED and surfaces corrupt dead_ends."""
    cfg_p = tmp_path / "sol_opt.json"
    cfg_p.write_text(
        json.dumps(
            {
                "schema_version": 3,
                "project": {"name": "demo"},
                "paths": {"runs_dir": str(tmp_path / "runs")},
                "windows": [
                    {
                        "tag": "w2d",
                        "gpus": ["b200"],
                        "targets": [
                            {"id": "t1", "name": "T1", "category": "single_2d"},
                            {"id": "t2", "name": "T2", "category": "single_2d"},
                        ],
                    }
                ],
                "gates": {"L0_STATIC": {"cmd": "true", "required_for_s3": True}},
            }
        ),
        encoding="utf-8",
    )
    cfg = load_kso_config(cfg_p)
    st = init_window_state(cfg, "w2d", "s1", max_active=2)
    prof, _ = _make_prof_and_receipt(tmp_path, name="p1", target_id="t1")
    dead_ends_p = tmp_path / "dead_ends.jsonl"
    dead_ends_p.write_text("{corrupt json line\n", encoding="utf-8")

    r_doc = {
        "gpu": "b200",
        "round": 1,
        "items": [
            {
                "id": "t1",
                "flops": 1e9,
                "bytes_fused": 700e6,
                "lat_base_us": 130.0,
                "lat_cur_us": 100.0,
                "profiler_artifact": {"tool": "ncu", "path": str(prof)},
            }
        ],
    }
    r_p = tmp_path / "r1.json"
    r_p.write_text(json.dumps(r_doc), encoding="utf-8")

    # Default (partial=False) rejects missing t2
    res_full = judge_round(r_doc, r_p, cfg["windows"][0], tmp_path / "out1", state_doc=st, strict=True, partial=False)
    assert res_full["verdict"] == "REJECT_INCOMPLETE_REPORT" and res_full["exit_code"] == 3

    # partial=True accepts t1 as DONE_SOL but MUST NOT declare S2_CLEARED_PENDING_S3 or ALLOW_STOP while t2 is ACTIVE
    res_part = judge_round(r_doc, r_p, cfg["windows"][0], tmp_path / "out2", state_doc=st, dead_ends_path=dead_ends_p, strict=True, partial=True)
    assert res_part["verdict"] == "CONTINUE_NEXT_ROUND" and res_part["exit_code"] == 2
    assert res_part["unsubmitted_active_targets"] == ["t2"]
    assert res_part["items"][0]["status"] == "DONE_SOL"
    assert any("corrupt JSONL" in s["reason"] for s in res_part["items"][0].get("dead_ends_skipped", []))


@pytest.mark.contract
def test_hard_caps_timeout_stop_stepping_stone_wall_negative_and_kbench_r2(tmp_path: Path) -> None:
    """Verify hard failure caps -> TIMEOUT_STOP, stepping-stone exploration, DONE_WALL counting negative gains, DONE_HEADROOM, and R2 prev-kbench pairing."""
    specs = load_gpu_specs()
    b200 = specs["gpus"]["b200"]
    prof1, rec = _make_prof_and_receipt(tmp_path, name="p1", target_id="t1")
    prof2, _ = _make_prof_and_receipt(tmp_path, name="p2", target_id="t1")

    # 1. Consecutive regressions trigger TIMEOUT_STOP instead of infinite livelock
    reg_item = {
        "id": "t1", "category": "single_2d", "lat_base_us": 100.0, "lat_cur_us": 115.0,
        "flops": 1e9, "bytes_fused": 700e6, "total_attempts": 3, "consecutive_failures": 3,
        "max_consecutive_failures": 4, "vs_prev_ci": {"lo": 0.85, "hi": 0.90, "n_pairs": 20},
    }
    ev_to = evaluate_item(reg_item, b200, specs["stopping_thresholds"], [], [], strict=True)
    assert ev_to["status"] == "TIMEOUT_STOP" and ev_to["consecutive_failures"] == 4

    # 2. Stepping-stone / --screen allows non-monotonic intermediate dip (never locks a regressed kernel, even at budget cap or vs prev_hi)
    ev_step = evaluate_item(
        {**reg_item, "consecutive_failures": 0, "budget_accept_rounds": 1, "budget_used_rounds": 1, "stepping_stone": True, "parent_round_id": 1, "profiler_artifact": {"tool": "ncu", "path": str(prof1)}},
        b200, specs["stopping_thresholds"], [], [], strict=True, screen=True,
    )
    assert ev_step["status"] == "OPEN"
    ev_prev_dip = evaluate_item(
        {"id": "t1", "category": "single_2d", "lat_base_us": 200.0, "lat_cur_us": 100.0, "flops": 1e9, "bytes_fused": 700e6, "stepping_stone": True, "vs_base_ci": {"lo": 1.9, "hi": 2.1, "n_pairs": 20}, "vs_prev_ci": {"lo": 0.65, "hi": 0.70, "n_pairs": 20}, "profiler_artifact": {"tool": "ncu", "path": str(prof1)}},
        b200, specs["stopping_thresholds"], [], [], strict=True,
    )
    assert ev_prev_dip["status"] == "OPEN"

    # 3. DONE_WALL counts negative-gain attempts (no longer skipped), skips broken 0-ULP attempts, and succeeds via distinct profiler SHAs without local signoff file
    hist = [
        {"_round": 1, "id": "t1", "lat_base_us": 160.0, "lat_cur_us": 165.0, "flops": 1e9, "bytes_fused": 700e6, "hypothesis_id": "h_broken", "zero_ulp": False, "vs_prev_ci": {"lo": 0.92, "hi": 0.97, "n_pairs": 20}, "profiler_artifact": {"tool": "ncu", "path": str(prof1)}},
        {"_round": 2, "id": "t1", "lat_base_us": 160.0, "lat_cur_us": 165.0, "flops": 1e9, "bytes_fused": 700e6, "hypothesis_id": "h_warp", "vs_prev_ci": {"lo": 0.92, "hi": 0.97, "n_pairs": 20}, "profiler_artifact": {"tool": "ncu", "path": str(prof1)}},
        {"_round": 3, "id": "t1", "lat_base_us": 160.0, "lat_cur_us": 159.0, "flops": 1e9, "bytes_fused": 700e6, "hypothesis_id": "h_tma", "vs_prev_ci": {"lo": 0.99, "hi": 1.005, "n_pairs": 20}, "profiler_artifact": {"tool": "ncu", "path": str(prof2)}},
    ]
    ev_wall = evaluate_item(hist[-1], b200, specs["stopping_thresholds"], hist, [], strict=True)
    assert ev_wall["status"] == "DONE_WALL" and set(ev_wall["distinct_hypotheses"]) == {"h_warp", "h_tma"}

    # 4. DONE_HEADROOM unlocks ONLY when e2e_share_source == "trace"
    hr_base = {
        "id": "t1", "category": "single_2d", "lat_base_us": 200.0, "lat_cur_us": 120.0,
        "flops": 1e9, "bytes_fused": 700e6, "e2e_share": 0.01, "profiler_artifact": {"tool": "ncu", "path": str(prof1)},
    }
    assert evaluate_item(hr_base, b200, specs["stopping_thresholds"], [], [], e2e_gain_floor_pct=0.3, strict=True)["status"] == "OPEN"
    assert evaluate_item({**hr_base, "e2e_share_source": "trace"}, b200, specs["stopping_thresholds"], [], [], e2e_gain_floor_pct=0.3, strict=True)["status"] == "DONE_HEADROOM"

    # 5. kbench_bridge round >= 2 computes real paired vs_prev_ci when prev_kbench_path is given
    r1_kb = tmp_path / "r1.jsonl"
    r2_kb = tmp_path / "r2.jsonl"
    r1_kb.write_text("\n".join([
        json.dumps({"arm": "baseline", "case": {"tokens": 4096, "hidden": 4096}, "measurement": {"samples_ms": [0.10] * 20}}),
        json.dumps({"arm": "candidate", "case": {"tokens": 4096, "hidden": 4096}, "measurement": {"samples_ms": [0.09] * 20}}),
    ]) + "\n", encoding="utf-8")
    r2_kb.write_text("\n".join([
        json.dumps({"arm": "baseline", "case": {"tokens": 4096, "hidden": 4096}, "measurement": {"samples_ms": [0.10] * 20}}),
        json.dumps({"arm": "candidate", "case": {"tokens": 4096, "hidden": 4096}, "measurement": {"samples_ms": [0.07] * 20}}),
    ]) + "\n", encoding="utf-8")
    p2 = convert_kbench_to_round(r2_kb, gpu="b200", target_id="norm", round_num=2, prev_kbench_path=r1_kb, hypothesis_id="h2", profiler_path=str(prof2))
    assert p2["items"][0]["vs_prev_ci"]["n_pairs"] == 20 and p2["items"][0]["vs_prev_ci"]["lo"] > 1.2
    assert p2["benchmark_receipt"]["manifest_sha256"] is None

    # 6. DONE_BUDGET (P1) and BUDGET_ESCALATE (P0) must both return their true statuses (not overwritten by OPEN)
    bud_item = {
        "id": "t1", "category": "single_2d", "lat_base_us": 200.0, "lat_cur_us": 150.0,
        "flops": 1e9, "bytes_fused": 700e6, "budget_accept_rounds": 1, "budget_used_rounds": 0,
        "profiler_artifact": {"tool": "ncu", "path": str(prof1)},
    }
    assert evaluate_item({**bud_item, "priority": "P1"}, b200, specs["stopping_thresholds"], [], [], strict=True)["status"] == "DONE_BUDGET"
    assert evaluate_item({**bud_item, "priority": "P0"}, b200, specs["stopping_thresholds"], [], [], strict=True)["status"] == "BUDGET_ESCALATE"


def test_opt_policy_and_aggressive_overlay(tmp_path: Path) -> None:
    from tools.kernel_benchmark import campaign as kb
    from tools.kernel_sol_opt.config import load_structured
    from tools.kernel_sol_opt.step2_fusion_plan.scope import emit_config_from_plan
    from tools.kernel_sol_opt.sol import PACKAGE_DATA_POLICY

    raw_policy_th = load_structured(PACKAGE_DATA_POLICY)["stopping_thresholds"]
    assert raw_policy_th["plus1_canary_max_ratio"] == float(kb.CANARY_PLUS1_THRESHOLD)
    assert raw_policy_th["memory_saved_max_ratio"] == float(kb.MEM_SAVED_RATIO_LIMIT)
    assert raw_policy_th["memory_saved_slack_mib"] == float(kb.MEM_SAVED_ABS_SLACK_BYTES) / (1024.0 * 1024.0)
    assert raw_policy_th["memory_peak_max_ratio"] == float(kb.MEM_TRANSIENT_RATIO_LIMIT)
    assert raw_policy_th["memory_peak_slack_mib"] == float(kb.MEM_TRANSIENT_ABS_SLACK_BYTES) / (1024.0 * 1024.0)

    default_th = load_gpu_specs()["stopping_thresholds"]
    assert PACKAGE_DATA_POLICY.is_file()
    assert default_th["physical_sol_practical_pct"] == 90.0
    assert default_th["e2e_gain_floor_pct"] == 0.3
    assert default_th["budget_accept_rounds_p0"] == 6 and default_th["budget_accept_rounds_p1"] == 4

    agg_path = tmp_path / "custom_overlay.toml"
    agg_path.write_text(
        "[stopping_thresholds]\nphysical_sol_practical_pct = 95.0\nfusion_gap_trigger_pct = 10.0\n"
        "e2e_gain_floor_pct = 0.1\nbudget_accept_rounds_p0 = 12\nbudget_accept_rounds_p1 = 8\n"
        "[stopping_thresholds.comm_hybrid]\nmax_ratio_ce_sharp = 1.015\n",
        encoding="utf-8",
    )
    agg_th = load_gpu_specs(overlay_path=agg_path)["stopping_thresholds"]
    assert agg_th["physical_sol_practical_pct"] == 95.0
    assert agg_th["fusion_gap_trigger_pct"] == 10.0
    assert agg_th["e2e_gain_floor_pct"] == 0.1
    assert agg_th["budget_accept_rounds_p0"] == 12 and agg_th["budget_accept_rounds_p1"] == 8
    assert agg_th["comm_hybrid"]["max_ratio_ce_sharp"] == 1.015

    plan = {
        "repo_root": str(tmp_path), "package": "demo", "gpu": "b200",
        "candidates_ordered": [
            {"id": "op_p0", "name": "op_p0", "category": "single_2d", "priority": "P0", "files": ["src/a.py"]},
            {"id": "op_p1", "name": "op_p1", "category": "single_2d", "priority": "P1", "files": ["src/b.py"]},
        ],
    }
    cfg = json.loads(emit_config_from_plan(plan, window_tag="w", gpu="b200", config_out_path=tmp_path / "sol_opt.json", specs_overlay=agg_path))
    assert cfg["hardware"]["specs_overlay"].endswith("custom_overlay.toml")
    assert cfg["windows"][0]["e2e_gain_floor_pct"] == 0.1
    budgets = {t["id"]: t["budget_accept_rounds"] for t in cfg["windows"][0]["targets"]}
    assert budgets == {"op_p0": 12, "op_p1": 8}


# --- 2. State Machine, Leases, Gates, Board & CLI ---

_NESTED_NON_STDLIB_ALLOWLIST = frozenset({"torch", "invariant_kernel"})
_FORBIDDEN_PRIVATE_TOKENS = (
    "merlin-cli",
    "merlin://",
    "byted.org",
    "larkoffice.com",
    "ttadk",
    "hdfs://",
    "HAS_TT_DATA",
)


@pytest.mark.contract
def test_ast_pure_stdlib_imports_and_zero_private_tokens() -> None:
    """AST-verify top-level stdlib purity and zero internal/private tokens across both packages."""
    stdlib = set(sys.stdlib_module_names) | {"tools", "__future__"}
    roots = [
        REPO_ROOT / "tools" / "kernel_sol_opt",
        REPO_ROOT / ".agents" / "skills" / "kernel-sol-opt",
    ]
    for root in roots:
        for fp in sorted(root.rglob("*")):
            if not fp.is_file() or "__pycache__" in fp.parts:
                continue
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            for tok in _FORBIDDEN_PRIVATE_TOKENS:
                assert tok not in txt, f"Private token {tok!r} leaked in {fp}"
            if fp.suffix != ".py":
                continue
            tree = ast.parse(txt, filename=str(fp))
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        assert top in stdlib, f"Non-stdlib top-level import {top!r} in {fp}"
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    top = node.module.split(".")[0]
                    assert top in stdlib, f"Non-stdlib top-level import {top!r} in {fp}"
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        assert top in stdlib or top in _NESTED_NON_STDLIB_ALLOWLIST, f"Disallowed import {top!r} in {fp}"
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    top = node.module.split(".")[0]
                    assert top in stdlib or top in _NESTED_NON_STDLIB_ALLOWLIST, f"Disallowed import {top!r} in {fp}"


@pytest.mark.contract
def test_lease_slots_overlap_and_audit_synthetic_redline(tmp_path: Path) -> None:
    """Verify single-writer lease, disjoint GPU slot locking, cross-window overlap guard, and audit redlines."""
    # Cross-window overlap rejected by load_kso_config
    bad_cfg = tmp_path / "overlap.json"
    bad_cfg.write_text(
        json.dumps(
            {
                "schema_version": 3,
                "project": {"name": "demo", "forbid_cross_window_overlap": True},
                "paths": {"runs_dir": str(tmp_path / "runs")},
                "windows": [
                    {"tag": "w1", "gpus": ["b200"], "owned_files": ["src/a.py"], "targets": [{"id": "t1", "name": "T1"}]},
                    {"tag": "w2", "gpus": ["b200"], "owned_files": ["src/a.py"], "targets": [{"id": "t2", "name": "T2"}]},
                ],
                "gates": {"L0_STATIC": {"cmd": "true", "required_for_s3": True}},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="overlap"):
        load_kso_config(bad_cfg)

    # Disjoint slot acquisition + conflict + release + lease action
    wt = tmp_path / "wt"
    (wt / "src").mkdir(parents=True)
    (wt / "src" / "bad_bench.py").write_text("import torch\nx = torch.randn(4, 4)\n", encoding="utf-8")
    cfg_p = tmp_path / "sol_opt.json"
    cfg_p.write_text(
        json.dumps(
            {
                "schema_version": 3,
                "project": {"name": "demo", "source_paths": ["src/"]},
                "paths": {"runs_dir": str(tmp_path / "runs")},
                "windows": [
                    {
                        "tag": "w1",
                        "gpus": ["b200"],
                        "worktree": str(wt),
                        "owned_files": ["src/"],
                        "targets": [{"id": "t1", "name": "T1"}],
                    }
                ],
                "gates": {"L0_STATIC": {"cmd": "true", "required_for_s3": True}},
            }
        ),
        encoding="utf-8",
    )
    cfg = load_kso_config(cfg_p)
    init_window_state(cfg, "w1", "sess_a")
    assert lease_action(cfg, "w1", "renew", "sess_a")["session_id"] == "sess_a"

    acquire_slot(cfg, "w1", "gpu0", "sub1", "t1", ["src/a.py"])
    with pytest.raises(KsoStateError):
        acquire_slot(cfg, "w1", "gpu1", "sub2", "t1", ["src/a.py"])
    release_slot(cfg, "w1", "gpu0", "sub1")

    # Audit catches synthetic torch.randn inside src/
    aud = audit_window(cfg, "w1", worktree_override=wt)
    assert aud["passed"] is False
    viols = aud.get("all_violations") or [v for w in aud.get("windows", []) for v in w.get("violations", [])]
    assert any(v["rule"] == "synthetic_bench_randn" for v in viols)


@pytest.mark.contract
def test_gate_manifest_check_stop_and_cli_allow_unverified_blocked(tmp_path: Path) -> None:
    """Verify real_data_manifest check, gate execution, check_stop S2+S3 gating, and --allow-unverified block."""
    data_f = tmp_path / "real.pt"
    data_f.write_bytes(b"real-activation-bytes")
    import hashlib

    man_p = tmp_path / "manifest.json"
    man_p.write_text(
        json.dumps(
            {
                "files": [
                    {"path": str(data_f), "sha256": hashlib.sha256(b"real-activation-bytes").hexdigest()}
                ]
            }
        ),
        encoding="utf-8",
    )
    man_res = verify_real_data_manifest(man_p)
    assert man_res["verified_on_disk"] == 1

    cfg_p = tmp_path / "sol_opt.json"
    cfg_p.write_text(
        json.dumps(
            {
                "schema_version": 3,
                "project": {"name": "demo", "real_data_manifest": str(man_p)},
                "paths": {"runs_dir": str(tmp_path / "runs"), "board_html": str(tmp_path / "runs" / "board_live.html")},
                "windows": [
                    {
                        "tag": "w1",
                        "gpus": ["b200"],
                        "worktree": str(tmp_path),
                        "targets": [{"id": "t1", "name": "T1"}],
                    }
                ],
                "gates": {"L0_STATIC": {"cmd": "true", "required_for_s3": True}},
            }
        ),
        encoding="utf-8",
    )
    cfg = load_kso_config(cfg_p)
    init_window_state(cfg, "w1", "s1")

    # Mutating round with --allow-unverified must exit non-zero
    r_in = tmp_path / "r0.json"
    r_in.write_text(json.dumps({"gpu": "b200", "round": 0, "items": []}), encoding="utf-8")
    rc = cli_main(["round", "--config", str(cfg_p), "--window", "w1", "--session", "s1", "--input", str(r_in), "--allow-unverified"])
    assert rc != 0

    # Lock target + run gate + verify check_stop passes (not a git dir -> clean)
    st_p = tmp_path / "runs" / "state_w1.json"
    st = json.loads(st_p.read_text(encoding="utf-8"))
    st["target_matrix"]["t1::b200"]["status"] = "LOCKED"
    st_p.write_text(json.dumps(st), encoding="utf-8")

    gate_res = run_declared_gate(cfg, "L0_STATIC", cwd=tmp_path)
    assert gate_res["passed"] is True
    record_gate_result(cfg, "w1", "s1", "L0_STATIC", gate_res["passed"], gate_res["exit_code"], gate_res["cmd"])
    cs = check_stop(cfg, "w1")
    assert cs["allow_gpu_release"] is True

    # Live HTML board renders cleanly with topology tab
    html_text = render_board_html({"windows": [], "summary": {"cleared": 1, "total": 1}, "dependency_plan": {"models": [], "candidates_ordered": []}})
    assert "<!doctype html>" in html_text.lower() and "dependency topology" in html_text.lower()


@pytest.mark.contract
def test_live_ast_reopen_affected_and_sync_plan(tmp_path: Path) -> None:
    """Adding a new import post-init must reopen locked targets via live AST, and sync-plan appends new targets."""
    syn = tmp_path / "demo"
    (syn / "src" / "demo_pkg" / "kernels" / "common").mkdir(parents=True)
    (syn / "src" / "demo_pkg" / "__init__.py").write_text("", encoding="utf-8")
    (syn / "src" / "demo_pkg" / "kernels" / "common" / "rms.py").write_text("def rms(x): return x\n", encoding="utf-8")
    (syn / "src" / "demo_pkg" / "kernels" / "common" / "head.py").write_text("def head(x): return x\n", encoding="utf-8")

    cfg_p = tmp_path / "sol_opt.json"
    cfg_p.write_text(
        json.dumps(
            {
                "schema_version": 3,
                "project": {"name": "demo_pkg"},
                "paths": {"runs_dir": str(tmp_path / "runs")},
                "windows": [
                    {
                        "tag": "w1",
                        "gpus": ["b200"],
                        "worktree": str(syn),
                        "targets": [{"id": "head", "name": "Head", "depends_files": ["src/demo_pkg/kernels/common/head.py"]}],
                    }
                ],
                "gates": {"L0_STATIC": {"cmd": "true", "required_for_s3": True}},
            }
        ),
        encoding="utf-8",
    )
    cfg = load_kso_config(cfg_p)
    init_window_state(cfg, "w1", "s1")
    st_p = tmp_path / "runs" / "state_w1.json"
    st = json.loads(st_p.read_text(encoding="utf-8"))
    st["target_matrix"]["head::b200"]["status"] = "LOCKED"
    st_p.write_text(json.dumps(st), encoding="utf-8")

    # Mutate AST after init so head.py imports rms.py
    (syn / "src" / "demo_pkg" / "kernels" / "common" / "head.py").write_text(
        "from demo_pkg.kernels.common.rms import rms\ndef head(x): return rms(x)\n",
        encoding="utf-8",
    )
    res = override_action(
        cfg,
        "w1",
        "reopen-affected",
        session_id="s1",
        changed_files=["src/demo_pkg/kernels/common/rms.py"],
        apply=True,
    )
    assert "head::b200" in res["detail"]["affected"]
    assert json.loads(st_p.read_text(encoding="utf-8"))["target_matrix"]["head::b200"]["status"] == "REOPEN"

    # sync-plan cleanly adds a new target and syncs priority on QUEUED targets without overwriting existing history
    plan_doc = {
        "candidates_ordered": [
            {"id": "new_fuse", "name": "New Fuse", "category": "onchip_coupled", "phase": 3, "priority": "P1", "files": []}
        ]
    }
    sp_res = sync_plan_targets(cfg, "w1", "s1", plan_doc)
    assert "new_fuse" in sp_res["added"]
    plan_doc_p0 = {
        "candidates_ordered": [
            {"id": "new_fuse", "name": "New Fuse", "category": "onchip_coupled", "phase": 3, "priority": "P0", "files": []}
        ]
    }
    sp_res2 = sync_plan_targets(cfg, "w1", "s1", plan_doc_p0)
    assert "new_fuse" in sp_res2["updated_queued"]
    assert json.loads(st_p.read_text(encoding="utf-8"))["target_matrix"]["new_fuse::b200"]["priority"] == "P0"


@pytest.mark.contract
def test_init_uses_dynamic_priority_and_reopen_obeys_depends_and_max_active(tmp_path: Path) -> None:
    """init_window_state picks critical-path blockers regardless of order; REOPEN obeys depends_targets & max_active."""
    cfg_p = tmp_path / "prio_reopen.json"
    cfg_p.write_text(
        json.dumps(
            {
                "schema_version": 3,
                "project": {"name": "demo"},
                "paths": {"runs_dir": str(tmp_path / "runs")},
                "windows": [
                    {
                        "tag": "w1",
                        "gpus": ["b200"],
                        "worktree": str(tmp_path),
                        "targets": [
                            {"id": "leaf_a", "name": "Leaf A", "phase": 1, "priority": "P1"},
                            {"id": "small_q", "name": "Quant Ref", "phase": 1, "base_class": "small_ref", "priority": "P0"},
                            {"id": "blocker_base", "name": "Blocker Base", "phase": 1, "priority": "P1", "depends_files": ["src/base.py"]},
                            {"id": "fuse_1", "name": "Fuse 1", "phase": 3, "depends_targets": ["blocker_base"], "depends_files": ["src/base.py"]},
                            {"id": "fuse_2", "name": "Fuse 2", "phase": 3, "depends_targets": ["blocker_base"], "depends_files": ["src/base.py"]},
                        ],
                    }
                ],
                "gates": {"L0_STATIC": {"cmd": "true", "required_for_s3": True}},
            }
        ),
        encoding="utf-8",
    )
    cfg = load_kso_config(cfg_p)
    st = init_window_state(cfg, "w1", "s1", max_active=1)
    # small_ref starts LOCKED without consuming slot; blocker_base (unblocks=2) beats leaf_a (unblocks=0) despite array order
    assert st["target_matrix"]["small_q::b200"]["status"] == "LOCKED"
    assert st["target_matrix"]["blocker_base::b200"]["status"] == "ACTIVE"
    assert st["target_matrix"]["leaf_a::b200"]["status"] == "QUEUED"

    # Lock blocker_base + fuse_1 + fuse_2, then reopen-affected on src/base.py -> all 3 REOPEN
    st_p = tmp_path / "runs" / "state_w1.json"
    disk = json.loads(st_p.read_text(encoding="utf-8"))
    for tid in ("blocker_base", "fuse_1", "fuse_2"):
        disk["target_matrix"][f"{tid}::b200"]["status"] = "LOCKED"
    st_p.write_text(json.dumps(disk), encoding="utf-8")

    override_action(cfg, "w1", "reopen-affected", session_id="s1", changed_files=["src/base.py"], apply=True)
    # Even with max_active=2, fuse_1/fuse_2 must stay blocked behind reopened blocker_base (never jump the gun)
    nxt = select_next(cfg, "w1", session_id="s1", max_active=2)
    assert "blocker_base::b200" in nxt["active_targets"]
    assert "fuse_1::b200" not in nxt["active_targets"] and "fuse_2::b200" not in nxt["active_targets"]
    assert "fuse_1::b200" in nxt["blocked_by_dependencies"] and "fuse_2::b200" in nxt["blocked_by_dependencies"]
    assert len(nxt["active_targets"]) <= 2


@pytest.mark.contract
def test_small_ref_reopen_no_deadlock(tmp_path: Path) -> None:
    """small_ref stays LOCKED on single/multi-window reopen, cascades multi-hop same-GPU, and unlocks on Trace promotion."""
    from tools.kernel_sol_opt.step3_auto_opt.state import reopen_affected_all_windows

    cfg_p = tmp_path / "kso.json"
    cfg_p.write_text(
        json.dumps(
            {
                "schema_version": 3,
                "project": {"name": "demo_sr"},
                "paths": {"runs_dir": str(tmp_path / "runs")},
                "gates": {"L0_STATIC": {"cmd": "echo ok", "required_for_s3": True}},
                "windows": [
                    {
                        "tag": "w1",
                        "gpus": ["b200"],
                        "targets": [
                            {
                                "id": "small_q",
                                "name": "Quant Ref",
                                "phase": 1,
                                "base_class": "small_ref",
                                "priority": "P1",
                                "depends_files": ["src/quant.py"],
                            },
                            {
                                "id": "fused_q",
                                "name": "Fused Quant",
                                "phase": 3,
                                "depends_targets": ["small_q"],
                                "priority": "P0",
                                "depends_files": ["src/fused.py"],
                            },
                            {
                                "id": "fused_3d_q",
                                "name": "Downstream 2-hop",
                                "phase": 5,
                                "depends_targets": ["fused_q"],
                                "priority": "P1",
                                "depends_files": ["src/f3d.py"],
                            },
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    cfg = load_kso_config(cfg_p)
    init_window_state(cfg, "w1", session_id="s1")
    st_p = tmp_path / "runs" / "state_w1.json"
    disk = json.loads(st_p.read_text(encoding="utf-8"))
    disk["target_matrix"]["fused_q::b200"]["status"] = "LOCKED"
    disk["target_matrix"]["fused_3d_q::b200"]["status"] = "LOCKED"
    st_p.write_text(json.dumps(disk), encoding="utf-8")

    # Multi-window reopen_affected_all_windows must also keep small_ref LOCKED and cascade 2 hops
    res_all = reopen_affected_all_windows(cfg, "s1", ["src/quant.py"], apply=True)
    w_res = res_all["windows"][0]
    assert "small_q::b200" not in w_res["affected"]
    assert "small_q" in w_res["touched_small_refs"]
    assert {"fused_q::b200", "fused_3d_q::b200"} <= set(w_res["affected"])
    nxt = select_next(cfg, "w1", session_id="s1", max_active=2)
    assert "fused_q::b200" in nxt["active_targets"]

    # sync_plan_targets adds new small_ref as LOCKED, forwards fusion_state, and unlocks promoted small_ref
    plan_doc = {
        "candidates_ordered": [
            {
                "id": "small_q",
                "name": "Quant Ref Promoted",
                "phase": 1,
                "category": "single_2d",
                "base_class": "shared",
                "files": ["src/quant.py"],
            },
            {
                "id": "new_small_ref",
                "name": "New Small Ref",
                "phase": 1,
                "category": "single_2d",
                "base_class": "small_ref",
                "files": ["src/red.py"],
            },
            {
                "id": "existing_f",
                "name": "Existing Fused",
                "phase": 3,
                "category": "onchip_coupled",
                "fusion_state": "already_fused",
                "files": ["src/ef.py"],
            },
        ],
        "couplings_2d_to_3d": [],
    }
    sync_plan_targets(cfg, "w1", "s1", plan_doc)
    st_after = json.loads(st_p.read_text(encoding="utf-8"))
    assert st_after["target_matrix"]["small_q::b200"]["status"] == "QUEUED"
    assert st_after["target_matrix"]["small_q::b200"]["base_class"] == "shared"
    assert st_after["target_matrix"]["new_small_ref::b200"]["status"] == "LOCKED"
    assert st_after["target_matrix"]["new_small_ref::b200"]["base_class"] == "small_ref"
    assert st_after["target_matrix"]["existing_f::b200"]["fusion_state"] == "already_fused"


@pytest.mark.contract
def test_fenced_handoff_token_rollback_and_offline_board_export(tmp_path: Path) -> None:
    """lease handoff issues a 96-bit fenced token (supporting claim or rollback); board HTML includes capsule & offline download."""
    cfg_p = tmp_path / "sol_opt.json"
    cfg_p.write_text(
        json.dumps(
            {
                "schema_version": 3,
                "project": {"name": "demo_sec4"},
                "paths": {"runs_dir": str(tmp_path / "runs")},
                "windows": [{"tag": "w1", "gpus": ["b200"], "targets": [{"id": "t1", "name": "T1"}]}],
                "gates": {"L0_STATIC": {"cmd": "true", "required_for_s3": True}},
            }
        ),
        encoding="utf-8",
    )
    cfg = load_kso_config(cfg_p)
    init_window_state(cfg, "w1", session_id="s1")

    fenced = lease_action(cfg, "w1", "handoff", "s1", reason="ctx_limit")
    assert fenced["fenced"] is True
    tok = fenced["handoff_token"]
    assert isinstance(tok, str) and len(tok) == 24

    # Claiming without matching token must fail closed
    with pytest.raises(KsoStateError, match="HANDOFF_TOKEN_REQUIRED"):
        lease_action(cfg, "w1", "claim", "s2", handoff_token="wrong")

    # Holder can roll back fenced handoff cleanly
    rolled = lease_action(cfg, "w1", "rollback", "s1")
    assert rolled["fenced"] is False and rolled["handoff_token"] is None

    # Re-fence and claim with valid token bumps generation
    tok2 = lease_action(cfg, "w1", "handoff", "s1")["handoff_token"]
    claimed = lease_action(cfg, "w1", "claim", "s2", handoff_token=tok2)
    assert claimed["session_id"] == "s2" and claimed["fenced"] is False and claimed["generation"] == 2

    html_text = render_board_html({"project": "demo_sec4", "gpus": {"b200": {"spec": {}, "cleared": 0, "total": 1, "windows": [], "targets": []}}})
    assert "btn-dl-html" in html_text and "btn-dl-csv" in html_text and "100% Fused SOL" in html_text and "Round-by-Round Leap History" in html_text


@pytest.mark.contract
def test_emitted_config_non_nested_runs_audit_clean_and_gate_manifest_split(tmp_path: Path) -> None:
    """#3 & Blindspot 1: sol_opt_runs/sol_opt.json has non-nested paths, real worktree/base_ref, L0 skips manifest, L1 enforces it."""
    from tools.kernel_sol_opt.step2_fusion_plan import emit_config_from_plan

    fake_plan = {
        "repo_root": str(REPO_ROOT),
        "package": "invariant_kernel",
        "gpu": "b200",
        "models": [{"id": "gemma4"}],
        "candidates_ordered": [
            {
                "id": "common_rms_norm",
                "name": "RMSNorm",
                "phase": 1,
                "category": "single_2d",
                "precision": "bf16",
                "track": "forward_0ulp",
                "files": ["src/invariant_kernel/kernels/common/rms_norm.py"],
                "trigger_action": "force_optimize",
            },
            {
                "id": "common_dist_p2p",
                "name": "P2P",
                "phase": 4,
                "category": "comm_3d",
                "precision": "bf16",
                "track": "forward_0ulp",
                "bench_op": "dist_p2p",
                "files": ["src/invariant_kernel/kernels/common/dist_p2p.py"],
                "depends_targets": ["common_rms_norm"],
            },
        ],
    }
    runs_dir = tmp_path / "sol_opt_runs"
    runs_dir.mkdir(parents=True)
    cfg_p = runs_dir / "sol_opt.json"
    cfg_p.write_text(
        emit_config_from_plan(fake_plan, window_tag="t", gpu="b200", config_out_path=cfg_p),
        encoding="utf-8",
    )
    cfg = load_kso_config(cfg_p)
    assert cfg["paths"]["runs_dir"] == "."
    assert cfg["project"]["real_data_manifest"] == "./real_data_manifest.json"
    # L0_STATIC dry-run must succeed even before real_data_manifest.json exists; L1_OP_2D must still fail closed!
    l0 = run_declared_gate(cfg, "L0_STATIC", dry_run=True)
    assert l0["passed"] is True and l0["manifest"] is None
    with pytest.raises(FileNotFoundError, match="Real-data manifest"):
        run_declared_gate(cfg, "L1_OP_2D", dry_run=True)

    # verify audit on emitted config against pinned HEAD must see real git repo (not NO_GIT)
    aud = audit_window(cfg, window_tag="t_2d")
    assert aud["windows"][0]["git_head"] != "NO_GIT"

    # Isolated non-sol_opt_runs output dir must stay self-contained (runs_dir == ".", never escaping to main repo)
    iso_dir = tmp_path / "isolated_exp"
    iso_dir.mkdir(parents=True)
    iso_cfg_p = iso_dir / "sol_opt.json"
    iso_cfg_p.write_text(
        emit_config_from_plan(fake_plan, window_tag="iso", gpu="b200", config_out_path=iso_cfg_p),
        encoding="utf-8",
    )
    iso_cfg = load_kso_config(iso_cfg_p)
    assert iso_cfg["paths"]["runs_dir"] == "."
    assert not iso_cfg["windows"][0]["worktree"].startswith("./..")

    # #5: trigger_action propagates into target_matrix and cross-window reopen cascades EVEN when upstream 2D is ACTIVE
    st2d = init_window_state(cfg, "t_2d", "s1")
    st3d = init_window_state(cfg, "t_3d", "s2")
    assert st2d["target_matrix"]["common_rms_norm::b200"]["trigger_action"] == "force_optimize"
    # Keep t_2d common_rms_norm ACTIVE while locking downstream t_3d common_dist_p2p (which only depends via depends_targets)
    sp3 = runs_dir / "state_t_3d.json"
    doc3 = json.loads(sp3.read_text(encoding="utf-8"))
    doc3["target_matrix"]["common_dist_p2p::b200"]["status"] = "LOCKED"
    sp3.write_text(json.dumps(doc3), encoding="utf-8")
    reo = reopen_affected_all_windows(
        cfg, "s1", ["src/invariant_kernel/kernels/common/rms_norm.py"], apply=True
    )
    by_win = {w["window"]: w["affected"] for w in reo["windows"]}
    assert by_win["t_2d"] == []  # ACTIVE target is not re-LOCKED->REOPENed
    assert "common_dist_p2p::b200" in by_win["t_3d"]  # Downstream LOCKED 3D target MUST still reopen!


@pytest.mark.contract
def test_cli_from_kbench_requires_target_id_and_auto_persists_round_json(tmp_path: Path) -> None:
    """Blindspot 2: round --from-kbench requires --target-id and auto-persists JSON+receipt when --out is omitted."""
    kb = tmp_path / "k.jsonl"
    kb.write_text(
        "\n".join(
            [
                json.dumps({"arm": "baseline", "case": {"tokens": 4096, "hidden": 4096}, "measurement": {"samples_ms": [0.10] * 20}}),
                json.dumps({"arm": "candidate", "case": {"tokens": 4096, "hidden": 4096}, "measurement": {"samples_ms": [0.08] * 20}}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    # Missing --target-id fails closed
    rc_bad = cli_main(["round", "--from-kbench", "--input", str(kb), "--gpu", "b200"])
    assert rc_bad == 4

    cfg_p = tmp_path / "sol_opt.json"
    cfg_p.write_text(
        json.dumps(
            {
                "schema_version": 3,
                "project": {"name": "demo"},
                "paths": {"runs_dir": str(tmp_path / "runs")},
                "windows": [
                    {
                        "tag": "w1",
                        "gpus": ["b200"],
                        "targets": [{"id": "t1", "name": "T1"}, {"id": "t2", "name": "T2"}],
                    }
                ],
                "gates": {"L0_STATIC": {"cmd": "true", "required_for_s3": True}},
            }
        ),
        encoding="utf-8",
    )
    cfg = load_kso_config(cfg_p)
    init_window_state(cfg, "w1", "s1", max_active=2)
    rc_ok = cli_main(
        [
            "round", "--from-kbench", "--input", str(kb), "--gpu", "b200",
            "--target-id", "t1", "--round-num", "1", "--partial",
            "--config", str(cfg_p), "--window", "w1", "--session", "s1",
        ]
    )
    assert rc_ok == 2  # CONTINUE_NEXT_ROUND (not 3 REJECT_INCOMPLETE_REPORT)
    auto_round = tmp_path / "runs" / "w1" / "r1_t1.json"
    auto_rcpt = tmp_path / "runs" / "w1" / "r1_t1_receipt.json"
    assert auto_round.is_file() and auto_rcpt.is_file()
    st = json.loads((tmp_path / "runs" / "state_w1.json").read_text(encoding="utf-8"))
    assert st["round_ledger"][-1]["input_path"] == str(auto_round.resolve())


@pytest.mark.contract
def test_expired_handoff_extend_budget_slot_stop_stale_verify_and_lessons(tmp_path: Path) -> None:
    """Verify expired handoff auto-clear, extend-budget persistence, slot blocking check_stop, allow_timeout, stale_verify, and prior_lessons."""
    from tools.kernel_sol_opt.step3_auto_opt.judge import judge_round
    from tools.kernel_sol_opt.step3_auto_opt.state import record_dead_end, run_round_locked

    cfg_p = tmp_path / "sol_opt.json"
    cfg_p.write_text(
        json.dumps(
            {
                "schema_version": 3,
                "project": {"name": "demo_sec43"},
                "paths": {"runs_dir": str(tmp_path / "runs")},
                "windows": [
                    {
                        "tag": "w1",
                        "gpus": ["b200"],
                        "targets": [
                            {"id": "low_share", "name": "Low", "phase": 1, "priority": "P1", "e2e_share": 0.02, "budget_accept_rounds": 1, "depends_files": ["src/a.py"]},
                            {"id": "high_share", "name": "High", "phase": 1, "priority": "P1", "e2e_share": 0.40, "budget_accept_rounds": 1, "depends_files": ["src/b.py"]},
                        ],
                    }
                ],
                "gates": {"L0_STATIC": {"cmd": "true", "required_for_s3": True}},
            }
        ),
        encoding="utf-8",
    )
    cfg = load_kso_config(cfg_p)
    st = init_window_state(cfg, "w1", session_id="s1", max_active=1)
    # Within same phase, higher e2e_share * headroom is promoted first
    assert st["target_matrix"]["high_share::b200"]["status"] == "ACTIVE"

    # 1. Expired handoff fence auto-clears instead of permanently deadlocking
    lease_action(cfg, "w1", "handoff", "s1", ttl_sec=1)
    sp = tmp_path / "runs" / "state_w1.json"
    disk = json.loads(sp.read_text(encoding="utf-8"))
    disk["lease"]["handoff_expires_at"] = 1.0
    disk["lease"]["expires_at"] = 1.0
    sp.write_text(json.dumps(disk), encoding="utf-8")
    claimed = lease_action(cfg, "w1", "claim", "s2")
    assert claimed["session_id"] == "s2" and claimed["fenced"] is False and claimed["generation"] == 2

    # 2. override escalate --extend-budget persists into next judge_round (no contract overwrite)
    disk = json.loads(sp.read_text(encoding="utf-8"))
    disk["target_matrix"]["high_share::b200"]["judge_status"] = "BUDGET_ESCALATE"
    sp.write_text(json.dumps(disk), encoding="utf-8")
    cf = tmp_path / "confirm.txt"
    cf.write_text("human-ok\n", encoding="utf-8")
    override_action(cfg, "w1", "escalate", session_id="s2", target_id="high_share", confirm_file=str(cf), extend_budget=3)
    st_ext = json.loads(sp.read_text(encoding="utf-8"))
    assert st_ext["target_matrix"]["high_share::b200"]["budget_accept_rounds"] == 4
    r_p = tmp_path / "r1.json"
    r_doc = {"gpu": "b200", "round": 1, "items": [{"id": "high_share", "flops": 1e9, "bytes_fused": 700e6, "lat_base_us": 200.0, "lat_cur_us": 150.0, "hypothesis_id": "h1"}]}
    r_p.write_text(json.dumps(r_doc), encoding="utf-8")
    res_ext = judge_round(r_doc, r_p, cfg["windows"][0], tmp_path / "out_ext", state_doc=st_ext, strict=True, partial=True)
    assert res_ext["items"][0]["budget_accept_rounds"] == 4 and res_ext["items"][0]["status"] == "OPEN"

    # 3. Active slot blocks check_stop even when all targets are locked; allow_timeout releases TIMEOUT_STOP with s3_merge_allowed=False
    disk = json.loads(sp.read_text(encoding="utf-8"))
    disk["target_matrix"]["low_share::b200"]["status"] = "LOCKED"
    disk["target_matrix"]["high_share::b200"]["status"] = "TIMEOUT_STOP"
    sp.write_text(json.dumps(disk), encoding="utf-8")
    acquire_slot(cfg, "w1", "gpu0", "sub1", "high_share", ["src/b.py"])
    cs_slot = check_stop(cfg, "w1", allow_timeout=True)
    assert cs_slot["allow_gpu_release"] is False and cs_slot["active_slots"] == ["gpu0"]
    release_slot(cfg, "w1", "gpu0", "sub1")
    cs_to = check_stop(cfg, "w1", allow_timeout=True)
    assert cs_to["allow_gpu_release"] is True and cs_to["s3_merge_allowed"] is False and cs_to["release_reason"] == "TIMEOUT_STOP"

    # 4. record_dead_end surfaces in select_next prior_lessons & stale_verify restores LOCKED on 1 clean round
    record_dead_end(cfg, "high_share", "b200", "h_bad_tile", round_num=2, stall_tag="lg_throttle", lesson="256x128 spills 24B")
    disk = json.loads(sp.read_text(encoding="utf-8"))
    disk["target_matrix"]["high_share::b200"].update({"status": "LOCKED", "best_speedup": 1.30, "judge_status": "DONE_SOL"})
    sp.write_text(json.dumps(disk), encoding="utf-8")
    override_action(cfg, "w1", "reopen-affected", session_id="s2", changed_files=["src/b.py"], apply=True)
    nxt = select_next(cfg, "w1", session_id="s2", max_active=2)
    assert any(ls["hypothesis_id"] == "h_bad_tile" for ls in nxt["prior_lessons"])
    r_ver = tmp_path / "r_ver.json"
    rv_doc = {"gpu": "b200", "round": 3, "items": [{"id": "high_share", "flops": 1e9, "bytes_fused": 700e6, "lat_base_us": 200.0, "lat_cur_us": 152.0, "hypothesis_id": "reverify"}]}
    r_ver.write_text(json.dumps(rv_doc), encoding="utf-8")
    run_round_locked(cfg, "w1", "s2", lambda sd: judge_round(rv_doc, r_ver, cfg["windows"][0], tmp_path / "out_v", state_doc=sd, strict=True, partial=True))
    st_v = json.loads(sp.read_text(encoding="utf-8"))
    assert st_v["target_matrix"]["high_share::b200"]["status"] == "LOCKED"
    assert len(st_v["target_matrix"]["high_share::b200"]["top_candidates"]) >= 1

    # 5. Redline-failed TIMEOUT_STOP never poisons best_speedup/top_candidates; upstream TIMEOUT_STOP does not deadlock check_stop --allow-timeout
    disk = json.loads(sp.read_text(encoding="utf-8"))
    disk["target_matrix"]["low_share::b200"].update({"status": "QUEUED", "depends_targets": ["high_share"]})
    disk["target_matrix"]["high_share::b200"].update({"status": "ACTIVE", "best_speedup": 1.10, "top_candidates": [], "total_attempts": 11, "consecutive_failures": 3})
    sp.write_text(json.dumps(disk), encoding="utf-8")
    r_bad = tmp_path / "r_bad.json"
    rb_doc = {"gpu": "b200", "round": 4, "items": [{"id": "high_share", "flops": 1e9, "bytes_fused": 700e6, "lat_base_us": 200.0, "lat_cur_us": 120.0, "diff_bits": 99, "commit_sha": "badsha"}]}
    r_bad.write_text(json.dumps(rb_doc), encoding="utf-8")
    run_round_locked(cfg, "w1", "s2", lambda sd: judge_round(rb_doc, r_bad, cfg["windows"][0], tmp_path / "out_b", state_doc=sd, strict=True, partial=True))
    st_b = json.loads(sp.read_text(encoding="utf-8"))
    assert st_b["target_matrix"]["high_share::b200"]["status"] == "TIMEOUT_STOP"
    assert st_b["target_matrix"]["high_share::b200"]["best_speedup"] == 1.10 and st_b["target_matrix"]["high_share::b200"]["top_candidates"] == []
    cs_dag = check_stop(cfg, "w1", allow_timeout=True)
    assert cs_dag["allow_gpu_release"] is True and cs_dag["s3_merge_allowed"] is False and "low_share::b200" in cs_dag["blocked_by_timeout_targets"]


# --- 3. 3D Communication Runner (comm_3d) ---

@pytest.mark.contract
def test_validate_only_all_ops_in_process_and_cli_smoke(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify real kernel symbol resolution & exact wire-byte math across all 5 ops + 1 CLI smoke."""
    for op in SUPPORTED_OPS:
        argv = ["--op", op, "--gpu", "b200", "--validate-only"]
        if op == "ep_hier":
            argv += ["--nodes", "2", "--fp8"]
        elif op == "ep_all2all":
            argv += ["--fp8"]
        rc = runner_main(argv)
        assert rc == 0
        rep = json.loads(capsys.readouterr().out)
        assert rep["ok"] is True
        assert rep["mode"] == "validate_only"
        assert rep["nvlink_bytes"] > 0
        if op == "ep_hier":
            assert rep["ib_bytes"] > 0

    proc = subprocess.run(
        [sys.executable, "-m", "tools.kernel_sol_opt.step3_auto_opt.comm_3d", "--op", "ep_all2all", "--gpu", "b200", "--validate-only"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["ok"] is True


@pytest.mark.contract
def test_no_synthetic_randn_fallback_in_3d_runner() -> None:
    """Runner must fail closed when ``--input-pt`` is omitted and contain zero ``torch.randn`` calls."""
    runner_src = (REPO_ROOT / "tools" / "kernel_sol_opt" / "step3_auto_opt" / "comm_3d.py").read_text(encoding="utf-8")
    assert "torch.randn" not in runner_src and "torch_mod.randn" not in runner_src
    # #4: backward tolerance must verify real reference cosine >= 0.9999 (never isfinite-only)
    assert "_verify_ep_bwd_cosine" in runner_src and "0.9999" in runner_src
    from tools.kernel_sol_opt.step3_auto_opt.comm_3d import resolve_kernel_symbol
    assert "autograd" in resolve_kernel_symbol("ep_hier", "bwd")
    assert "forward" in resolve_kernel_symbol("ep_hier", "fwd")
    # None memory ratios must not crash build_comm_3d_round_payload and item/receipt symbols must match for bwd
    comm_h = compute_comm_bytes("ep_hier", tokens=1024, hidden=4096, world_size=16, top_k=8, mode="bwd", nodes=2)
    bwd_p = build_comm_3d_round_payload(
        op="ep_hier", mode="bwd", gpu="b200", target_id="ep_hier_bwd", world_size=16, rank=0,
        tokens=1024, hidden=4096, top_k=8, use_fp8=False, nodes=2, round_num=0,
        med_us=300.0, base_us=300.0, t_local_us=250.0, t_comm_only_us=0.0, comm_bytes=comm_h,
        input_digest="dig", manifest_sha256="man", verified_0ulp=None, verified_bwd_tol=True,
        peak_memory_ratio=None, saved_memory_ratio=None,
    )
    assert "peak_memory_ratio" not in bwd_p["items"][0] and "saved_memory_ratio" not in bwd_p["items"][0]
    assert bwd_p["items"][0]["kernel_symbol"] == bwd_p["benchmark_receipt"]["kernel_symbol"] == resolve_kernel_symbol("ep_hier", "bwd")
    with pytest.raises(ValueError, match="--input-pt"):
        _load_real_fixture("", (1024, 4096), "cpu", None)


@pytest.mark.contract
def test_comm_3d_payload_passes_strict_hygiene_judge_without_deadlock(tmp_path: Path) -> None:
    """``build_comm_3d_round_payload`` at round > 0 must satisfy strict hygiene + receipt checks in ``judge_round``."""
    out_p = tmp_path / "r1_3d.json"
    comm = compute_comm_bytes("ep_all2all", tokens=1024, hidden=4096, world_size=8, top_k=8, dtype_bytes=2, dispatch_dtype_bytes=1, mode="fwd", nodes=1)
    payload = build_comm_3d_round_payload(
        op="ep_all2all",
        mode="fwd",
        gpu="b200",
        target_id="comm_ep_all2all",
        world_size=8,
        rank=0,
        tokens=1024,
        hidden=4096,
        top_k=8,
        use_fp8=True,
        nodes=1,
        round_num=1,
        med_us=200.0,
        base_us=300.0,
        t_local_us=195.0,
        t_comm_only_us=0.0,
        comm_bytes=comm,
        input_digest="real_fixture_sha256",
        manifest_sha256="manifest_sha256_abc",
        verified_0ulp=True,
        verified_bwd_tol=None,
        flops=float(6 * 1024 * 8 * 4096 * 1536),
        peak_memory_ratio=1.01,
        saved_memory_ratio=1.0,
        vs_base_ci={"lo": 1.40, "hi": 1.60, "n_pairs": 20},
        vs_prev_ci={"lo": 1.40, "hi": 1.60, "n_pairs": 20},
        sota_us=210.0,
        sota_lib="nccl_baseline",
        git_head="abc1234",
        out_path=out_p,
    )
    nsys = tmp_path / "r1.sqlite"
    nsys.write_text("sqlite-bytes", encoding="utf-8")
    payload["items"][0]["profiler_artifact"] = {"tool": "nsys", "path": str(nsys)}
    payload["items"][0]["t_local_measured_on"] = "isolated_local_compute_bench"
    out_p.write_text(json.dumps(payload), encoding="utf-8")

    cfg_p = tmp_path / "sol_opt.json"
    cfg_p.write_text(
        json.dumps(
            {
                "schema_version": 3,
                "project": {"name": "demo"},
                "paths": {"runs_dir": str(tmp_path / "runs")},
                "windows": [
                    {
                        "tag": "w3d",
                        "gpus": ["b200"],
                        "require_benchmark_receipt": True,
                        "require_strict_hygiene": True,
                        "sota_required": True,
                        "targets": [{"id": "comm_ep_all2all", "name": "EP All2All", "category": "comm_3d"}],
                    }
                ],
                "gates": {"L0_STATIC": {"cmd": "true", "required_for_s3": True}},
            }
        ),
        encoding="utf-8",
    )
    cfg = load_kso_config(cfg_p)
    st = init_window_state(cfg, "w3d", "s1")
    res = judge_round(payload, out_p, cfg["windows"][0], tmp_path / "out", state_doc=st, strict=True)
    it = res["items"][0]
    assert it.get("hygiene_blockers", []) == []
    assert it["benchmark_receipt_status"] == "verified"
    assert it["status"] == "DONE_SOL"


@pytest.mark.contract
def test_step4_merge_placement_and_topology_closure(tmp_path: Path) -> None:
    """Step 4 verify merge checks accept/hold, recommended_file placement, and blocks when placement is missing."""
    from tools.kernel_sol_opt.step4_merge.merge import evaluate_merge

    cfg_path = tmp_path / "sol_opt.json"
    cfg_path.write_text(json.dumps({
        "schema_version": 3,
        "project": {"name": "demo", "source_paths": ["src/"], "base_ref": "main"},
        "paths": {"runs_dir": "./runs", "dead_ends_file": "./runs/de.jsonl", "board_json": "./runs/board.json", "board_html": "./runs/board.html"},
        "windows": [{
            "tag": "w2d", "gpus": ["b200"], "worktree": ".",
            "owned_files": ["src/demo/kernels/"], "forbidden_files": [], "required_s3_gates": ["L0_STATIC"],
            "targets": [{"id": "fused_op", "name": "Fused Op", "category": "onchip_coupled", "precision": "bf16", "track": "forward_0ulp", "gpus": ["b200"], "recommended_file": "src/demo/kernels/common/fused_op.py", "depends_files": []}],
        }],
        "gates": {"L0_STATIC": {"cmd": "true", "required_for_s3": True}},
    }), encoding="utf-8")
    cfg = load_kso_config(cfg_path)
    init_window_state(cfg, "w2d", "s1")
    record_gate_result(cfg, "w2d", "s1", "L0_STATIC", True, 0, "true")
    st_path = tmp_path / "runs" / "state_w2d.json"
    st = json.loads(st_path.read_text(encoding="utf-8"))
    st["target_matrix"]["fused_op::b200"]["status"] = "LOCKED"
    st_path.write_text(json.dumps(st), encoding="utf-8")

    r1 = evaluate_merge(cfg, "w2d", worktree_override=tmp_path, check_topology=False)
    assert r1["merge_ready"] is False and r1["exit_code"] == 2
    assert r1["placement_issues"][0]["expected_file"] == "src/demo/kernels/common/fused_op.py"
    assert r1["decisions"][0]["decision"] == "ACCEPT"

    target_f = tmp_path / "src/demo/kernels/common/fused_op.py"
    target_f.parent.mkdir(parents=True, exist_ok=True)
    target_f.write_text("# landed kernel\n", encoding="utf-8")
    r2 = evaluate_merge(cfg, "w2d", worktree_override=tmp_path, check_topology=False)
    assert r2["merge_ready"] is True and r2["exit_code"] == 0
    assert r2["placement_issues"] == []


@pytest.mark.contract
def test_verify_new_shapes_only_and_step4_roi_retire(tmp_path: Path) -> None:
    """Shared base verify_new_shapes_only clears without 90% SOL; Step 4 rejects low-ROI new fusions & flags overtaken legacy fusions."""
    from tools.kernel_sol_opt.step4_merge.merge import evaluate_merge

    ncu_p = tmp_path / "r1.ncu-rep"
    ncu_p.write_text("ncu-verified-bytes", encoding="utf-8")
    rcpt_p = tmp_path / "r1_receipt.json"
    rcpt_p.write_text(json.dumps({"passed": True, "gpu": "b200", "target_id": "shared_rms", "manifest_sha256": "m1", "git_head": "h1"}), encoding="utf-8")

    cfg_path = tmp_path / "sol_opt.json"
    cfg_path.write_text(json.dumps({
        "schema_version": 3,
        "project": {"name": "demo", "source_paths": ["src/"], "base_ref": "main"},
        "paths": {"runs_dir": "./runs", "dead_ends_file": "./runs/de.jsonl", "board_json": "./runs/board.json", "board_html": "./runs/board.html"},
        "windows": [{
            "tag": "w2d", "gpus": ["b200"], "worktree": ".",
            "owned_files": ["src/demo/kernels/fused/"], "forbidden_files": [], "required_s3_gates": ["L0_STATIC"],
            "targets": [
                {"id": "shared_rms", "name": "Shared RMS", "category": "single_2d", "precision": "bf16", "track": "forward_0ulp", "gpus": ["b200"], "trigger_action": "verify_new_shapes_only", "depends_files": []},
                {"id": "new_low_roi", "name": "New Low ROI Fusion", "category": "onchip_coupled", "precision": "bf16", "track": "forward_0ulp", "gpus": ["b200"], "fusion_state": "unfused", "e2e_share": 0.05, "e2e_share_source": "trace", "recommended_file": "src/demo/kernels/fused/new_low_roi.py", "depends_files": []},
                {"id": "new_mem_win", "name": "New Mem Win Fusion", "category": "onchip_coupled", "precision": "bf16", "track": "forward_0ulp", "gpus": ["b200"], "fusion_state": "unfused", "recommended_file": "src/demo/kernels/fused/new_mem_win.py", "depends_files": []},
                {"id": "legacy_slow", "name": "Legacy Overtaken Fusion", "category": "onchip_coupled", "precision": "bf16", "track": "forward_0ulp", "gpus": ["b200"], "fusion_state": "already_fused", "depends_files": []},
                {"id": "legacy_0ulp_only", "name": "Legacy 0-ULP Only", "category": "onchip_coupled", "precision": "bf16", "track": "forward_0ulp", "gpus": ["b200"], "fusion_state": "already_fused", "depends_files": []},
            ],
        }],
        "gates": {"L0_STATIC": {"cmd": "true", "required_for_s3": True}},
    }), encoding="utf-8")
    cfg = load_kso_config(cfg_path)
    st = init_window_state(cfg, "w2d", "s1")

    # 1. verify_new_shapes_only at ~50% practical SOL clears DONE_SOL without re-tuning, while zero_ulp=False still fails REGRESSION
    ok_round = {
        "gpu": "b200", "round": 1,
        "items": [{
            "id": "shared_rms", "lat_base_us": 100.0, "lat_cur_us": 100.0, "flops": 1e9, "bytes_fused": 3.5e8,
            "zero_ulp": True, "peak_memory_ratio": 1.0, "saved_memory_ratio": 1.0, "canary_plus1_ratio": 1.0,
            "vs_base_ci": {"lo": 0.99, "hi": 1.01, "n_pairs": 20}, "vs_prev_ci": {"lo": 0.99, "hi": 1.01, "n_pairs": 20},
            "benchmark_receipt_path": str(rcpt_p), "profiler_artifact": {"tool": "ncu", "path": str(ncu_p)},
        }],
    }
    rp = tmp_path / "r1.json"
    rp.write_text(json.dumps(ok_round), encoding="utf-8")
    res_ok = judge_round(ok_round, rp, cfg["windows"][0], tmp_path / "out", state_doc=st, strict=True, partial=True)
    assert res_ok["items"][0]["sol_practical_pct"] < 80.0
    assert res_ok["items"][0]["status"] == "DONE_SOL"

    bad_round = json.loads(json.dumps(ok_round))
    bad_round["items"][0]["zero_ulp"] = False
    res_bad = judge_round(bad_round, rp, cfg["windows"][0], tmp_path / "out", state_doc=st, strict=True, partial=True)
    assert res_bad["items"][0]["status"] == "REGRESSION"

    # 2. Step 4 merge: DROP_LOW_ROI (exempt from placement), memory-win ACCEPT, and non-blocking retire_candidates
    record_gate_result(cfg, "w2d", "s1", "L0_STATIC", True, 0, "true")
    st_path = tmp_path / "runs" / "state_w2d.json"
    sdoc = json.loads(st_path.read_text(encoding="utf-8"))
    for k in sdoc["target_matrix"]:
        sdoc["target_matrix"][k]["status"] = "LOCKED"
    sdoc["target_matrix"]["new_low_roi::b200"].update({"best_speedup": 1.02, "best_vs_base_ci_lo": 0.995, "best_saved_memory_saved_mb": 0.0})
    sdoc["target_matrix"]["new_mem_win::b200"].update({"best_speedup": 1.00, "best_vs_base_ci_lo": 0.99, "best_saved_memory_saved_mb": 128.0})
    sdoc["target_matrix"]["legacy_slow::b200"].update({"best_speedup": 1.0, "oss_sota": {"lib": "flashinfer", "ratio": 1.12, "preserves_0ulp": True}})
    sdoc["target_matrix"]["legacy_0ulp_only::b200"].update({"best_speedup": 1.0, "oss_sota": {"lib": "fast_non_0ulp", "ratio": 1.15, "preserves_0ulp": False}})
    st_path.write_text(json.dumps(sdoc), encoding="utf-8")

    # Land ONLY new_mem_win (NOT new_low_roi): DROP_LOW_ROI must NOT trigger placement_issues!
    mem_f = tmp_path / "src/demo/kernels/fused/new_mem_win.py"
    mem_f.parent.mkdir(parents=True, exist_ok=True)
    mem_f.write_text("# mem win\n", encoding="utf-8")

    mres = evaluate_merge(cfg, "w2d", worktree_override=tmp_path, check_topology=False)
    dec_by_id = {d["target_id"]: d for d in mres["decisions"]}
    assert mres["merge_ready"] is True and mres["exit_code"] == 0
    assert dec_by_id["new_low_roi"]["decision"] == "DROP_LOW_ROI"
    assert dec_by_id["new_mem_win"]["decision"] == "ACCEPT"
    assert dec_by_id["legacy_slow"]["decision"] == "ACCEPT"
    assert mres["placement_issues"] == []
    assert [r["target_id"] for r in mres["retire_candidates"]] == ["legacy_slow"]


@pytest.mark.contract
def test_experience_ledger_taxonomy_indexing_loop_and_autoprune(tmp_path: Path) -> None:
    """End-to-end closed loop: Step 4 updates experience_ledger -> Step 2 promotes/skips by arch -> Step 3 retrieves Top-3 tactics -> auto-prune."""
    from tools.kernel_sol_opt.step2_fusion_plan import build_dependency_plan, render_plan_html, slice_plan_by_scope
    from tools.kernel_sol_opt.step2_fusion_plan.scope import is_candidate_deferred, is_candidate_emittable
    from tools.kernel_sol_opt.step4_merge.experience import (
        DEFAULT_LEDGER_RELPATH,
        classify_op_family,
        load_experience_ledger,
        lookup_winning_tactics,
        normalize_pattern_key,
        update_experience_ledger,
    )
    from tools.kernel_sol_opt.step4_merge.merge import evaluate_merge

    # 1. Committed repo ledger exists, valid schema, 0 machine-specific paths
    repo_ledger = REPO_ROOT / DEFAULT_LEDGER_RELPATH
    assert repo_ledger.is_file()
    raw_txt = repo_ledger.read_text(encoding="utf-8")
    assert "/Users/" not in raw_txt and "/home/" not in raw_txt
    assert load_experience_ledger(repo_ledger)["schema_version"] == 1

    # 2. Deterministic taxonomy & normalized pattern keys
    assert classify_op_family("common_rms_norm") == "norm"
    assert classify_op_family("common_moe_ep_all2all", category="comm_3d") == "comm_3d"
    assert classify_op_family("common_fa4") == "attention"
    assert classify_op_family("gdn") == "ssm_conv"
    assert normalize_pattern_key("auto_fuse2d_rmsnorm__rope") == normalize_pattern_key("trace_fuse_rmsnorm__rope") == "rmsnorm__rope"

    # 3. Synthetic repo: Step 4 writes verified + rejected_low_roi + Top-3 tactics + retire_watch into experience_ledger.json
    syn = tmp_path / "exp_repo"
    for rel, code in {
        "src/demo_pkg/__init__.py": "",
        "src/demo_pkg/kernels/common/rms_norm.py": "def rms_norm(x): return x\n",
        "src/demo_pkg/kernels/common/rope.py": "def apply_rope(x): return x\n",
        "src/demo_pkg/kernels/common/fa4_attn.py": "def fa4_attn(q, k, v): return q\n",
        "src/demo_pkg/kernels/prev_model/fused_2d_rmsnorm_rope.py": "# landed on prev_model\n",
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
    }.items():
        p = syn / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(code, encoding="utf-8")

    cfg_path = syn / "sol_opt.json"
    cfg_path.write_text(json.dumps({
        "schema_version": 3,
        "project": {"name": "demo_pkg", "source_paths": ["src/"], "base_ref": "main"},
        "paths": {"runs_dir": "./runs", "dead_ends_file": "./runs/de.jsonl", "board_json": "./runs/board.json", "board_html": "./runs/board.html"},
        "windows": [{
            "tag": "w2d", "gpus": ["b200"], "worktree": ".",
            "owned_files": ["src/demo_pkg/kernels/"], "forbidden_files": [], "required_s3_gates": ["L0_STATIC"],
            "targets": [
                {"id": "auto_fuse2d_rmsnorm__rope", "name": "RMS+RoPE", "category": "onchip_coupled", "precision": "bf16", "track": "forward_0ulp", "gpus": ["b200"], "fusion_state": "unfused", "recommended_file": "src/demo_pkg/kernels/prev_model/fused_2d_rmsnorm_rope.py", "depends_files": ["src/demo_pkg/kernels/common/rms_norm.py"]},
                {"id": "auto_fuse2d_rope__attn", "name": "RoPE+Attn", "category": "onchip_coupled", "precision": "bf16", "track": "forward_0ulp", "gpus": ["b200"], "fusion_state": "unfused", "recommended_file": "src/demo_pkg/kernels/common/fused/fused_2d_rope_attn.py", "depends_files": ["src/demo_pkg/kernels/common/rope.py"]},
                {"id": "legacy_norm", "name": "Legacy Norm", "category": "onchip_coupled", "precision": "bf16", "track": "forward_0ulp", "gpus": ["b200"], "fusion_state": "already_fused", "depends_files": ["src/demo_pkg/kernels/common/rms_norm.py"]},
            ],
        }],
        "gates": {"L0_STATIC": {"cmd": "true", "required_for_s3": True}},
    }), encoding="utf-8")
    cfg = load_kso_config(cfg_path)
    init_window_state(cfg, "w2d", "s1")
    record_gate_result(cfg, "w2d", "s1", "L0_STATIC", True, 0, "true")
    st_path = syn / "runs" / "state_w2d.json"
    sdoc = json.loads(st_path.read_text(encoding="utf-8"))
    for k in sdoc["target_matrix"]:
        sdoc["target_matrix"][k]["status"] = "LOCKED"
    sdoc["target_matrix"]["auto_fuse2d_rmsnorm__rope::b200"].update({
        "best_speedup": 1.35, "best_vs_base_ci_lo": 1.28, "best_hypothesis_id": "triton_vec128_persistent",
        "bottleneck_engine": "hbm", "best_sol_practical_pct": 93.0,
    })
    sdoc["target_matrix"]["auto_fuse2d_rope__attn::b200"].update({
        "best_speedup": 1.01, "best_vs_base_ci_lo": 0.99, "best_saved_memory_saved_mb": 0.0,
    })
    sdoc["target_matrix"]["legacy_norm::b200"].update({
        "best_speedup": 1.0, "oss_sota": {"lib": "liger", "ratio": 1.14, "preserves_0ulp": True},
    })
    st_path.write_text(json.dumps(sdoc), encoding="utf-8")

    mres = evaluate_merge(cfg, "w2d", worktree_override=syn, update_index=True, check_topology=False)
    assert mres["merge_ready"] is True and mres["experience_ledger"]["updated"] is True
    led = load_experience_ledger(syn / DEFAULT_LEDGER_RELPATH)
    assert led["fusion_outcomes"]["rmsnorm__rope::sm100"]["verdict"] == "verified"
    assert led["fusion_outcomes"]["rope__attn::sm100"]["verdict"] == "rejected_low_roi"
    assert "legacy_norm::sm100" in led["retire_watch"]
    assert led["tactic_index"]["norm::hbm::sm100"][0]["hypothesis_id"] == "triton_vec128_persistent"

    # 4. Step 2 consumes ledger: same arch (b200/sm100) promotes verified L3 & skips rejected_low_roi; different arch (h20/sm90) ignores sm100 rejection
    p_b200 = build_dependency_plan(syn, gpu="b200")
    by_b200 = {c["id"]: c for c in p_b200["candidates_ordered"]}
    assert by_b200["auto_fuse2d_rmsnorm__rope"]["experience_verdict"] == "verified"
    assert is_candidate_deferred(by_b200["auto_fuse2d_rmsnorm__rope"]) is False
    assert is_candidate_emittable(by_b200["auto_fuse2d_rmsnorm__rope"]) is True
    assert by_b200["auto_fuse2d_rope__attn"]["experience_verdict"] == "rejected_low_roi"
    assert is_candidate_emittable(by_b200["auto_fuse2d_rope__attn"]) is False
    # --force-opt overrides same-arch rejection
    p_forced = slice_plan_by_scope(p_b200, scope="arch", force_opt=["auto_fuse2d_rope__attn"])
    by_forced = {c["id"]: c for c in p_forced["candidates_ordered"]}
    assert is_candidate_emittable(by_forced["auto_fuse2d_rope__attn"]) is True
    assert "同架构历史实测低收益" in render_plan_html(p_b200)

    p_h20 = build_dependency_plan(syn, gpu="h20")
    by_h20 = {c["id"]: c for c in p_h20["candidates_ordered"]}
    assert "experience_verdict" not in by_h20["auto_fuse2d_rope__attn"]

    # 5. Step 3 select_next surfaces matching prior_winning_tactics + Top-3 cap + auto-pruning deleted file
    sdoc["target_matrix"]["auto_fuse2d_rmsnorm__rope::b200"]["status"] = "ACTIVE"
    st_path.write_text(json.dumps(sdoc), encoding="utf-8")
    nxt = select_next(cfg, "w2d", session_id="s1")
    assert nxt["prior_winning_tactics"]
    assert nxt["prior_winning_tactics"][0]["tactics"][0]["hypothesis_id"] == "triton_vec128_persistent"

    # Top-3 cap per bucket & auto-prune when landed file is deleted
    for idx, spv in enumerate((1.10, 1.20, 1.50, 1.40), start=1):
        led, _ = update_experience_ledger(
            led,
            decisions=[{"key": "rms::b200", "target_id": "common_rms_norm", "decision": "ACCEPT"}],
            retire_candidates=[],
            matrix={"rms::b200": {"gpu": "b200", "category": "single_2d", "best_speedup": spv, "best_hypothesis_id": f"hyp_{idx}", "bottleneck_engine": "hbm"}},
            tcfg_by_id={"common_rms_norm": {"depends_files": []}},
        )
    top_hyps = [x["hypothesis_id"] for x in lookup_winning_tactics(led, target_id="common_rms_norm", arch_family="sm100", engine="hbm")]
    assert top_hyps == ["hyp_3", "hyp_4", "triton_vec128_persistent"]

    (syn / "src/demo_pkg/kernels/prev_model/fused_2d_rmsnorm_rope.py").unlink()
    led_pruned, pstats = update_experience_ledger(
        led, decisions=[], retire_candidates=[], matrix={}, tcfg_by_id={}, repo_root=syn, active_target_ids=set(),
    )
    assert "rmsnorm__rope::sm100" not in led_pruned["fusion_outcomes"]
    assert "legacy_norm::sm100" not in led_pruned["retire_watch"]
    assert pstats["pruned"] >= 2



