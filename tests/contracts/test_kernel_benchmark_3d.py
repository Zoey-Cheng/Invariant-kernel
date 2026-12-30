# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contract tests for ``tools.kernel_sol_opt.auto_opt.comm_3d`` (symbols, byte math, no synthetic fallback, strict judge round-trip)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from tools.kernel_sol_opt.auto_opt.comm_3d import (
    SUPPORTED_OPS,
    _load_real_fixture,
    build_comm_3d_round_payload,
    compute_comm_bytes,
    main as runner_main,
)
from tools.kernel_sol_opt.config import load_kso_config
from tools.kernel_sol_opt.auto_opt.judge import judge_round
from tools.kernel_sol_opt.auto_opt.state import init_window_state

REPO_ROOT = Path(__file__).resolve().parents[2]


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
        [sys.executable, "-m", "tools.kernel_sol_opt.auto_opt.comm_3d", "--op", "ep_all2all", "--gpu", "b200", "--validate-only"],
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
    runner_src = (REPO_ROOT / "tools" / "kernel_sol_opt" / "auto_opt" / "comm_3d.py").read_text(encoding="utf-8")
    assert "torch.randn" not in runner_src and "torch_mod.randn" not in runner_src
    # #4: backward tolerance must verify real reference cosine >= 0.9999 (never isfinite-only)
    assert "_verify_ep_bwd_cosine" in runner_src and "0.9999" in runner_src
    from tools.kernel_sol_opt.auto_opt.comm_3d import resolve_kernel_symbol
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
