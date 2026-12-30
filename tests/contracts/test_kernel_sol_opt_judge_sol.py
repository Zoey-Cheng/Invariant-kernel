# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contract tests for ``sol.py``, ``judge.py``, ``fusion.py``, and ``kbench_bridge.py``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.kernel_sol_opt.config import load_kso_config
from tools.kernel_sol_opt.sol import rank_fusion_candidates
from tools.kernel_sol_opt.auto_opt.gate import compute_paired_ci, verify_fusion_audit
from tools.kernel_sol_opt.auto_opt.judge import CLEARED_STATUSES, evaluate_item, judge_round
from tools.kernel_sol_opt.auto_opt.kbench_bridge import convert_kbench_to_round
from tools.kernel_sol_opt.sol import compute_item_sol, evaluate_spec, load_gpu_specs
from tools.kernel_sol_opt.auto_opt.state import init_window_state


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
    from tools.kernel_sol_opt.fusion_plan.scope import emit_config_from_plan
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





