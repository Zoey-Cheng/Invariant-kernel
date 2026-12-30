# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Unified ``python -m tools.kernel_sol_opt`` CLI (8 core commands, pure stdlib)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from tools.kernel_sol_opt import __version__
from tools.kernel_sol_opt.step3_auto_opt.board import export_board_json, open_board_html, render_board_html, serve_board_html
from tools.kernel_sol_opt.step4_merge.gate import audit_window, run_declared_gate
from tools.kernel_sol_opt.step4_merge.merge import evaluate_merge
from tools.kernel_sol_opt.step3_auto_opt.judge import judge_round
from tools.kernel_sol_opt.step3_auto_opt.kbench_bridge import convert_kbench_to_round
from tools.kernel_sol_opt.step3_auto_opt.locks import (
    KsoStateError, acquire_slot, lease_action, list_slots, release_slot,
    state_path_for_window, verify_slot_files, worktree_for_window,
)
from tools.kernel_sol_opt.step3_auto_opt.state import (
    check_stop, init_window_state, override_action, record_dead_end, record_gate_result,
    reopen_affected_all_windows, run_round_locked, select_next, sync_plan_targets,
)
from tools.kernel_sol_opt.config import generate_template_json, get_window, load_kso_config, load_structured, resolve_cfg_path
from tools.kernel_sol_opt.step2_fusion_plan import build_dependency_plan, emit_config_from_plan, render_plan_html, slice_plan_by_scope
from tools.kernel_sol_opt.sol import evaluate_spec, load_gpu_specs
from tools.kernel_sol_opt.step1_topology import DEFAULT_INDEX_RELPATH, diff_dependency_index, extract_dependency_index, write_dependency_index


def _jprint(obj: object) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False))


def _csv(raw: str | None) -> list[str]:
    return [x.strip() for x in (raw or "").split(",") if x.strip()]


def _refresh_board(cfg: dict[str, Any], plan_doc: dict[str, Any] | None = None, *, open_browser: bool = False) -> dict[str, Any] | None:
    paths = cfg.get("paths") or {}
    if (bout := resolve_cfg_path(cfg, str(paths.get("board_json", "./sol_opt_runs/board.json")))) is None:
        return None
    payload = export_board_json(cfg, plan_doc=plan_doc, out_path=bout)
    if (hout := resolve_cfg_path(cfg, str(paths.get("board_html", str(bout.with_name("board_live.html")))))) is not None:
        render_board_html(payload, out_path=hout)
        if open_browser:
            open_board_html(hout)
    return payload


def _cmd_plan(args: argparse.Namespace) -> int:
    if args.sol_spec:
        _jprint(evaluate_spec(load_structured(args.sol_spec), load_gpu_specs(specs_path=args.gpu_specs, overlay_path=args.specs_overlay)))
        return 0
    plan = build_dependency_plan(repo_root=args.repo, package=args.package, topology_path=args.topology, gpu=args.gpu, gaps_path=args.gaps, trace_path=args.trace, extra_candidates_path=args.extra_candidates, skip_fusion=bool(args.skip_fusion))
    models, axes, changed, fopt = _csv(args.models), _csv(args.axis), _csv(args.changed_files), _csv(args.force_opt)
    if args.scope != "arch" or models or axes or changed or fopt or args.direction != "both" or args.precision != "all":
        plan = slice_plan_by_scope(plan, scope=args.scope, models=models or None, axis=axes or None, changed_files=changed or None, direction=args.direction, precision=args.precision, force_opt=fopt or None)
    plan_str = "./sol_opt_runs/plan.json"
    if args.out:
        op = Path(args.out).resolve()
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        plan_str = str(op)
    if args.html:
        render_plan_html(plan, out_path=Path(args.html).resolve())
    if args.emit_config:
        ep = Path(args.emit_config).resolve()
        ep.parent.mkdir(parents=True, exist_ok=True)
        ep.write_text(emit_config_from_plan(plan, window_tag=args.window_tag, gpu=str(plan.get("gpu") or args.gpu), plan_path=plan_str, config_out_path=ep, base_ref=args.base_ref, specs_overlay=args.specs_overlay), encoding="utf-8")
    if args.update_index or args.check_index:
        ip = Path(args.index_path).resolve() if args.index_path else (Path(args.repo).resolve() / DEFAULT_INDEX_RELPATH)
        if args.update_index:
            _jprint({"updated_index": str(ip), "summary": write_dependency_index(plan, ip)["summary"]})
            return 0
        if not ip.is_file():
            _jprint({"error": "INDEX_NOT_FOUND", "index_path": str(ip), "hint": "Run with --update-index."})
            return 1
        diff = diff_dependency_index(extract_dependency_index(plan), json.loads(ip.read_text(encoding="utf-8")))
        _jprint({"index_path": str(ip), **diff})
        return 0 if diff["in_sync"] else 1
    _jprint(plan)
    return 1 if (args.strict_coverage and not (plan.get("coverage_audit") or {}).get("zero_orphan_ok", True)) else 0


def _cmd_init(args: argparse.Namespace) -> int:
    if args.template:
        out = Path(args.out or "sol_opt.json")
        if out.exists() and not args.force:
            raise KsoStateError(f"{out} already exists; pass --force to overwrite")
        out.write_text(generate_template_json(project_name=args.project_name), encoding="utf-8")
        _jprint({"created": str(out.resolve())})
        return 0
    if not args.window or not args.session:
        raise KsoStateError("init requires --window <tag> and --session <id> (or --template)", exit_code=4)
    cfg = load_kso_config(args.config)
    if args.sync_plan:
        pdoc = json.loads(Path(args.sync_plan).resolve().read_text(encoding="utf-8"))
        res = sync_plan_targets(cfg, args.window, args.session, pdoc, reason=args.reason or "plan_sync")
        _refresh_board(cfg, plan_doc=pdoc, open_browser=bool(args.open))
        _jprint(res)
        return 0
    st = init_window_state(cfg, args.window, args.session, max_active=args.max_active, ttl_sec=args.ttl_sec, force=args.force, confirm_file=args.confirm_file)
    _refresh_board(cfg, open_browser=bool(args.open))
    _jprint({"window_tag": st["window_tag"], "state_file": str(state_path_for_window(cfg, args.window)), "contract_sha256": st["contract_sha256"], "summary": st["summary"]})
    return 0


def _cmd_next(args: argparse.Namespace) -> int:
    cfg = load_kso_config(args.config)
    res = select_next(cfg, args.window, session_id=args.session, max_active=args.max_active)
    _refresh_board(cfg)
    _jprint(res)
    return 0


def _cmd_round(args: argparse.Namespace) -> int:
    cfg: dict[str, Any] | None = None
    if args.from_kbench:
        if not (tid := str(args.target_id or "").strip()):
            raise KsoStateError("round --from-kbench requires a non-empty --target-id", exit_code=4, code="TARGET_ID_REQUIRED")
        out_rp = Path(args.out).resolve() if args.out else None
        if args.config and args.window:
            cfg = load_kso_config(args.config)
            if out_rp is None:
                rdir = resolve_cfg_path(cfg, (cfg.get("paths") or {}).get("runs_dir", "./sol_opt_runs"))
                assert rdir is not None
                out_rp = (rdir / args.window / f"r{int(args.round_num)}_{tid}.json").resolve()
        round_doc = convert_kbench_to_round(Path(args.input).resolve(), gpu=args.gpu, target_id=tid, round_num=args.round_num, target_name=args.target_name, ops_meta=load_structured(args.ops_meta) if args.ops_meta else None, precision=args.precision, out_round_path=out_rp, out_receipt_path=Path(args.receipt_out).resolve() if args.receipt_out else None, prev_kbench_path=Path(args.prev_kbench).resolve() if args.prev_kbench else None, hypothesis_id=args.hypothesis, profiler_path=args.profiler, parent_round_id=args.parent_round, commit_sha=args.commit_sha)
        if not args.config or not args.window:
            _jprint(round_doc)
            return 0
        assert out_rp is not None
        round_path = out_rp
    else:
        round_path = Path(args.input).resolve()
        round_doc = json.loads(round_path.read_text(encoding="utf-8"))

    if not args.config or not args.window:
        raise KsoStateError("round requires --config and --window", exit_code=4)
    cfg = cfg or load_kso_config(args.config)
    w = get_window(cfg, args.window)
    if not args.dry_run and not args.session:
        raise KsoStateError("round requires --session <id> (or --dry-run)", exit_code=4)
    if args.allow_unverified and not args.dry_run:
        raise KsoStateError("UNVERIFIED_MUTATION_FORBIDDEN: --allow-unverified is permitted ONLY with --dry-run.", exit_code=2, code="UNVERIFIED_MUTATION_FORBIDDEN")

    runs_dir = resolve_cfg_path(cfg, (cfg.get("paths") or {}).get("runs_dir", "./sol_opt_runs"))
    assert runs_dir is not None
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (runs_dir / args.window / f"r{round_doc.get('round', 1)}")
    dead_ends = resolve_cfg_path(cfg, (cfg.get("paths") or {}).get("dead_ends_file", "./sol_opt_runs/dead_ends.jsonl"))
    overlay = resolve_cfg_path(cfg, (cfg.get("hardware") or {}).get("specs_overlay"))
    all_2d = {str(t["id"]) for wi in (cfg.get("windows") or ()) for t in (wi.get("targets") or ()) if isinstance(t, dict) and t.get("id") and str(t.get("category", "single_2d")) != "comm_3d"}
    _eval = lambda sd: judge_round(round_doc=round_doc, input_path=round_path, window_cfg=w, out_dir=out_dir, state_doc=sd, specs_overlay=overlay, dead_ends_path=dead_ends, strict=(not args.allow_unverified), all_contract_2d_ids=all_2d, worker_session_id=args.session, partial=bool(args.partial), screen=bool(args.screen))

    if args.dry_run:
        sp = state_path_for_window(cfg, args.window)
        summary = _eval(json.loads(sp.read_text(encoding="utf-8")) if sp.is_file() else None)
    else:
        summary, _ = run_round_locked(cfg, args.window, args.session, _eval)
        if summary["exit_code"] != 3 and _refresh_board(cfg, open_browser=bool(args.open)) is not None:
            summary["board_json"] = str(resolve_cfg_path(cfg, (cfg.get("paths") or {}).get("board_json", "./sol_opt_runs/board.json")))
    _jprint(summary)
    return int(summary["exit_code"])


def _cmd_lock(args: argparse.Namespace) -> int:
    cfg = load_kso_config(args.config)
    if args.lock_kind == "lease":
        res = lease_action(cfg, args.window, args.action, args.session, ttl_sec=args.ttl_sec, reason=args.reason or "", handoff_token=args.handoff_token)
        _refresh_board(cfg)
        _jprint(res)
        return 0
    files = _csv(args.files)
    if args.action == "acquire":
        _jprint(acquire_slot(cfg, args.window, args.slot, args.holder, args.target, files, ttl_sec=args.ttl_sec))
        return 0
    if args.action == "release":
        _jprint(release_slot(cfg, args.window, args.slot, holder_id=args.holder))
        return 0
    if args.action == "list":
        _jprint(list_slots(cfg, args.window))
        return 0
    res = verify_slot_files(cfg, args.window, args.slot, files)
    _jprint(res)
    return 0 if res["passed"] else 2


def _cmd_override(args: argparse.Namespace) -> int:
    cfg, cfiles = load_kso_config(args.config), _csv(args.changed_files)
    if args.action == "dead-end":
        if not args.target or not args.gpu or not args.hypothesis:
            raise KsoStateError("override dead-end requires --target, --gpu, and --hypothesis")
        res = record_dead_end(cfg, args.target, args.gpu, args.hypothesis, round_num=int(args.round_num), floor_revision=int(args.floor_revision), profiler_path=args.profiler or "", prev_ci_hi=float(args.prev_ci_hi), stall_tag=args.stall_tag or "", lesson=args.reason or "")
        _jprint(res)
        return 0
    if not str(args.session or "").strip():
        raise KsoStateError("override requires --session <id>", exit_code=4, code="SESSION_REQUIRED")
    if args.action == "reopen-affected" and args.all_windows:
        res = reopen_affected_all_windows(cfg, args.session, cfiles, apply=args.apply)
    else:
        if not args.window:
            raise KsoStateError("override requires --window <tag> (or --all-windows for reopen-affected)")
        res = override_action(cfg=cfg, window_tag=args.window, action=args.action, session_id=args.session, target_id=args.target, gpu=args.gpu, reason=args.reason or "", confirm_file=args.confirm_file, changed_files=cfiles, apply=args.apply, extend_budget=args.extend_budget)
    _refresh_board(cfg)
    _jprint(res)
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    cfg = load_kso_config(args.config)
    if args.verify_kind == "stop":
        res = check_stop(cfg, args.window, allow_timeout=bool(args.allow_timeout))
        _jprint(res)
        return int(res["exit_code"])
    if args.verify_kind == "merge":
        res = evaluate_merge(cfg, args.window, worktree_override=args.worktree, update_index=bool(args.update_index), check_topology=(not bool(args.skip_topology)))
        _jprint(res)
        return int(res["exit_code"])
    if args.verify_kind == "audit":
        res = audit_window(cfg, window_tag=args.window, worktree_override=args.worktree)
        _jprint(res)
        return 0 if res["passed"] else 2
    wt = worktree_for_window(cfg, args.window) if args.window else Path(cfg["_base_dir"])
    res = run_declared_gate(cfg, args.level, cwd=wt, dry_run=args.dry_run)
    if args.window and not args.dry_run:
        if not args.session:
            raise KsoStateError("verify gate with --window requires --session <id>", exit_code=4)
        st = record_gate_result(cfg, args.window, args.session, args.level, res["passed"], res["exit_code"], res["cmd"], manifest_sha=(res.get("manifest") or {}).get("sha256"))
        res["state_summary"] = st["summary"]
        _refresh_board(cfg)
    _jprint(res)
    return 0 if res["passed"] else 2


def _cmd_board(args: argparse.Namespace) -> int:
    cfg = load_kso_config(args.config)
    pdoc = json.loads(Path(args.plan).resolve().read_text(encoding="utf-8")) if args.plan else None
    paths = cfg.get("paths") or {}
    out_p = Path(args.out).resolve() if args.out else resolve_cfg_path(cfg, paths.get("board_json", "./sol_opt_runs/board.json"))
    assert out_p is not None
    payload = export_board_json(cfg, plan_doc=pdoc, out_path=out_p)
    html_p = Path(args.html_out).resolve() if args.html_out else resolve_cfg_path(cfg, paths.get("board_html", str(out_p.with_name("board_live.html"))))
    assert html_p is not None
    render_board_html(payload, out_path=html_p)
    if args.serve:
        _jprint({"board_json": str(out_p), "board_html": str(html_p), "serving_port": int(args.port)})
        serve_board_html(html_p, port=int(args.port), open_browser=bool(args.open))
        return 0
    _jprint({"board_json": str(out_p), "board_html": str(html_p), "opened": open_board_html(html_p) if args.open else False, "total_cleared": payload["total_cleared"], "total_targets": payload["total_targets"], "gpus": list(payload["gpus"].keys())})
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m tools.kernel_sol_opt", description=f"SOL optimization planner, judge, and live board CLI (v{__version__})")
    p.add_argument("--version", action="version", version=f"tools.kernel_sol_opt {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("plan", help="Derive AST dependency graph, fusion candidates, 2D||3D config, or evaluate a SOL spec")
    for fl, kw in (
        ("--repo", {"default": "."}), ("--package", {"default": None}), ("--topology", {"default": None}),
        ("--gaps", {"default": None}), ("--trace", {"default": None}), ("--extra-candidates", {"default": None}),
        ("--gpu", {"default": "b200"}), ("--scope", {"choices": ["arch", "model", "parallel", "diff"], "default": "arch"}),
        ("--models", {"default": ""}), ("--axis", {"default": ""}), ("--changed-files", {"default": ""}),
        ("--direction", {"choices": ["both", "fwd", "bwd"], "default": "both"}),
        ("--precision", {"choices": ["all", "bf16", "fp8", "mxfp8", "fp4", "nvfp4"], "default": "all"}),
        ("--force-opt", {"default": ""}), ("--skip-fusion", {"action": "store_true"}), ("--strict-coverage", {"action": "store_true"}),
        ("--index-path", {"default": None}), ("--update-index", {"action": "store_true"}), ("--check-index", {"action": "store_true"}),
        ("--out", {"default": None}), ("--html", {"default": None}), ("--emit-config", {"default": None}), ("--base-ref", {"default": None}),
        ("--window-tag", {"default": "plan_campaign"}), ("--sol-spec", {"default": None}),
        ("--gpu-specs", {"default": None}), ("--specs-overlay", {"default": None}),
    ):
        sp.add_argument(fl, **kw)
    sp.set_defaults(func=_cmd_plan)

    sp = sub.add_parser("init", help="Generate template, initialize a window state, or sync new plan candidates")
    for fl, kw in (
        ("--template", {"action": "store_true"}), ("--out", {"default": "sol_opt.json"}), ("--project-name", {"default": "invariant_kernel"}),
        ("--config", {"default": "sol_opt.json"}), ("--window", {"default": None}), ("--session", {"default": None}),
        ("--sync-plan", {"default": None}), ("--reason", {"default": "plan_sync"}), ("--max-active", {"type": int, "default": 2}),
        ("--ttl-sec", {"type": int, "default": 3600}), ("--force", {"action": "store_true"}), ("--confirm-file", {"default": None}), ("--open", {"action": "store_true"}),
    ):
        sp.add_argument(fl, **kw)
    sp.set_defaults(func=_cmd_init)

    sp = sub.add_parser("next", help="Resume, inspect status, and promote next ready targets")
    sp.add_argument("--config", required=True)
    sp.add_argument("--window", required=True)
    sp.add_argument("--session", default=None)
    sp.add_argument("--max-active", type=int, default=2)
    sp.set_defaults(func=_cmd_next)

    sp = sub.add_parser("round", help="Judge a measured round (or import kernel_benchmark receipt via --from-kbench)")
    for fl, kw in (
        ("--config", {"default": None}), ("--window", {"default": None}), ("--input", {"required": True}),
        ("--session", {"default": None}), ("--out-dir", {"default": None}), ("--dry-run", {"action": "store_true"}),
        ("--allow-unverified", {"action": "store_true"}), ("--partial", {"action": "store_true"}), ("--screen", {"action": "store_true"}), ("--open", {"action": "store_true"}),
        ("--from-kbench", {"action": "store_true"}), ("--prev-kbench", {"default": None}), ("--gpu", {"default": "b200"}), ("--target-id", {"default": ""}),
        ("--target-name", {"default": None}), ("--precision", {"default": "bf16"}), ("--round-num", {"type": int, "default": 0}),
        ("--hypothesis", {"default": None}), ("--profiler", {"default": None}), ("--parent-round", {"type": int, "default": None}), ("--commit-sha", {"default": None}),
        ("--ops-meta", {"default": None}), ("--out", {"default": None}), ("--receipt-out", {"default": None}),
    ):
        sp.add_argument(fl, **kw)
    sp.set_defaults(func=_cmd_round)

    sp = sub.add_parser("lock", help="Manage single-writer window leases and disjoint GPU file slots")
    lsub = sp.add_subparsers(dest="lock_kind", required=True)
    lp = lsub.add_parser("lease")
    lp.add_argument("action", choices=["acquire", "renew", "release", "handoff", "claim", "rollback"])
    for fl, kw in (("--config", {"required": True}), ("--window", {"required": True}), ("--session", {"required": True}), ("--ttl-sec", {"type": int, "default": 3600}), ("--reason", {"default": ""}), ("--handoff-token", {"default": None})):
        lp.add_argument(fl, **kw)
    lp.set_defaults(func=_cmd_lock)
    slp = lsub.add_parser("slot")
    slp.add_argument("action", choices=["acquire", "release", "list", "verify-diff"])
    for fl, kw in (("--config", {"required": True}), ("--window", {"required": True}), ("--slot", {"default": ""}), ("--holder", {"default": ""}), ("--target", {"default": ""}), ("--files", {"default": ""}), ("--ttl-sec", {"type": int, "default": 3600})):
        slp.add_argument(fl, **kw)
    slp.set_defaults(func=_cmd_lock)

    sp = sub.add_parser("override", help="Audited state overrides, dead-end logging & cross-window reopen-affected")
    sp.add_argument("action", choices=["r0-ready", "reopen", "reopen-affected", "block", "escalate", "abort", "dead-end"])
    for fl, kw in (("--config", {"required": True}), ("--window", {"default": None}), ("--all-windows", {"action": "store_true"}), ("--session", {"default": ""}), ("--target", {"default": None}), ("--gpu", {"default": None}), ("--reason", {"default": ""}), ("--confirm-file", {"default": None}), ("--changed-files", {"default": ""}), ("--apply", {"action": "store_true"}), ("--extend-budget", {"type": int, "default": 0}), ("--hypothesis", {"default": None}), ("--round-num", {"type": int, "default": 1}), ("--floor-revision", {"type": int, "default": 1}), ("--profiler", {"default": None}), ("--prev-ci-hi", {"type": float, "default": 1.0}), ("--stall-tag", {"default": ""}) ):
        sp.add_argument(fl, **kw)
    sp.set_defaults(func=_cmd_override)

    sp = sub.add_parser("verify", help="Fail-closed stop check, red-line audit, and L0-L4 regression gate runner")
    vsub = sp.add_subparsers(dest="verify_kind", required=True)
    for name, flags in (
        ("stop", (("--config", {"required": True}), ("--window", {"required": True}), ("--allow-timeout", {"action": "store_true"}))),
        ("merge", (("--config", {"required": True}), ("--window", {"required": True}), ("--worktree", {"default": None}), ("--update-index", {"action": "store_true"}), ("--skip-topology", {"action": "store_true"}))),
        ("audit", (("--config", {"required": True}), ("--window", {"default": None}), ("--worktree", {"default": None}))),
        ("gate", (("--config", {"required": True}), ("--level", {"required": True}), ("--window", {"default": None}), ("--session", {"default": None}), ("--dry-run", {"action": "store_true"}))),
    ):
        vp = vsub.add_parser(name)
        for fl, kw in flags:
            vp.add_argument(fl, **kw)
        vp.set_defaults(func=_cmd_verify)

    sp = sub.add_parser("board", help="Export board.json + board_live.html and optionally open/serve")
    for fl, kw in (("--config", {"required": True}), ("--plan", {"default": None}), ("--out", {"default": None}), ("--html-out", {"default": None}), ("--open", {"action": "store_true"}), ("--serve", {"action": "store_true"}), ("--port", {"type": int, "default": 8766})):
        sp.add_argument(fl, **kw)
    sp.set_defaults(func=_cmd_board)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except KsoStateError as exc:
        _jprint({"error": exc.code, "message": str(exc), "exit_code": exc.exit_code})
        return exc.exit_code
    except Exception as exc:
        _jprint({"error": type(exc).__name__, "message": str(exc), "exit_code": 2})
        return 2


if __name__ == "__main__":
    sys.exit(main())
