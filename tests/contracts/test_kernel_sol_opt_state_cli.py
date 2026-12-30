# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contract tests for AST stdlib purity, ``audit.py``, ``gate.py``, ``state.py``, ``slots.py``, ``report.py``, and ``cli.py``."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import sys

import pytest

from tools.kernel_sol_opt.auto_opt.board import render_board_html
from tools.kernel_sol_opt.cli import main as cli_main
from tools.kernel_sol_opt.config import load_kso_config
from tools.kernel_sol_opt.auto_opt.gate import audit_window, run_declared_gate, verify_real_data_manifest
from tools.kernel_sol_opt.auto_opt.locks import acquire_slot, release_slot
from tools.kernel_sol_opt.auto_opt.locks import KsoStateError, lease_action
from tools.kernel_sol_opt.auto_opt.state import (
    check_stop,
    init_window_state,
    override_action,
    record_gate_result,
    reopen_affected_all_windows,
    select_next,
    sync_plan_targets,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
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
    from tools.kernel_sol_opt.auto_opt.state import reopen_affected_all_windows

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
    from tools.kernel_sol_opt.fusion_plan import emit_config_from_plan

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
    from tools.kernel_sol_opt.auto_opt.judge import judge_round
    from tools.kernel_sol_opt.auto_opt.state import record_dead_end, run_round_locked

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




