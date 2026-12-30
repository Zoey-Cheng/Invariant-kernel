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
from tools.kernel_sol_opt.auto_opt.board import export_board_json, open_board_html, render_board_html, serve_board_html
from tools.kernel_sol_opt.config import (
    generate_template_json,
    get_window,
    load_kso_config,
    load_structured,
    resolve_cfg_path,
)
from tools.kernel_sol_opt.auto_opt.gate import audit_window, run_declared_gate
from tools.kernel_sol_opt.auto_opt.judge import judge_round
from tools.kernel_sol_opt.auto_opt.kbench_bridge import convert_kbench_to_round
from tools.kernel_sol_opt.auto_opt.locks import (
    KsoStateError,
    acquire_slot,
    lease_action,
    list_slots,
    release_slot,
    state_path_for_window,
    verify_slot_files,
    worktree_for_window,
)
from tools.kernel_sol_opt.fusion_plan import (
    build_dependency_plan,
    emit_config_from_plan,
    slice_plan_by_scope,
)
from tools.kernel_sol_opt.topology import (
    DEFAULT_INDEX_RELPATH,
    diff_dependency_index,
    extract_dependency_index,
    write_dependency_index,
)
from tools.kernel_sol_opt.sol import evaluate_spec, load_gpu_specs
from tools.kernel_sol_opt.auto_opt.state import (
    check_stop,
    init_window_state,
    override_action,
    record_gate_result,
    reopen_affected_all_windows,
    run_round_locked,
    select_next,
    sync_plan_targets,
)


def _jprint(obj: object) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False))


def _refresh_board(cfg: dict[str, Any], plan_doc: dict[str, Any] | None = None, *, open_browser: bool = False) -> dict[str, Any] | None:
    paths_cfg = cfg.get("paths") or {}
    board_out = resolve_cfg_path(cfg, str(paths_cfg.get("board_json", "./sol_opt_runs/board.json")))
    if board_out is None:
        return None
    payload = export_board_json(cfg, plan_doc=plan_doc, out_path=board_out)
    html_out = resolve_cfg_path(cfg, str(paths_cfg.get("board_html", str(board_out.with_name("board_live.html")))))
    if html_out is not None:
        render_board_html(payload, out_path=html_out)
        if open_browser:
            open_board_html(html_out)
    return payload


def _cmd_plan(args: argparse.Namespace) -> int:
    if args.sol_spec:
        spec = load_structured(args.sol_spec)
        gpu_specs = load_gpu_specs(specs_path=args.gpu_specs, overlay_path=args.specs_overlay)
        _jprint(evaluate_spec(spec, gpu_specs))
        return 0
    plan = build_dependency_plan(
        repo_root=args.repo,
        package=args.package,
        topology_path=args.topology,
        gpu=args.gpu,
        gaps_path=args.gaps,
        trace_path=args.trace,
        extra_candidates_path=args.extra_candidates,
    )
    models = [x.strip() for x in (args.models or "").split(",") if x.strip()]
    axes = [x.strip() for x in (args.axis or "").split(",") if x.strip()]
    changed = [x.strip() for x in (args.changed_files or "").split(",") if x.strip()]
    force_opt = [x.strip() for x in (args.force_opt or "").split(",") if x.strip()]
    if args.scope != "arch" or models or axes or changed or force_opt or args.direction != "both" or args.precision != "all":
        plan = slice_plan_by_scope(
            plan, scope=args.scope, models=models or None, axis=axes or None,
            changed_files=changed or None, direction=args.direction, precision=args.precision,
            force_opt=force_opt or None,
        )
    plan_out_str = "./sol_opt_runs/plan.json"
    if args.out:
        out_p = Path(args.out).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        plan_out_str = str(out_p)
    if args.emit_config:
        ep = Path(args.emit_config).resolve()
        ep.parent.mkdir(parents=True, exist_ok=True)
        ep.write_text(
            emit_config_from_plan(
                plan,
                window_tag=args.window_tag,
                gpu=str(plan.get("gpu") or args.gpu),
                plan_path=plan_out_str,
                config_out_path=ep,
                base_ref=args.base_ref,
            ),
            encoding="utf-8",
        )
    if args.update_index or args.check_index:
        idx_p = Path(args.index_path).resolve() if args.index_path else (Path(args.repo).resolve() / DEFAULT_INDEX_RELPATH)
        if args.update_index:
            written = write_dependency_index(plan, idx_p)
            _jprint({"updated_index": str(idx_p), "summary": written["summary"]})
            return 0
        if not idx_p.is_file():
            _jprint({"error": "INDEX_NOT_FOUND", "index_path": str(idx_p), "hint": "Run with --update-index."})
            return 1
        diff = diff_dependency_index(extract_dependency_index(plan), json.loads(idx_p.read_text(encoding="utf-8")))
        _jprint({"index_path": str(idx_p), **diff})
        return 0 if diff["in_sync"] else 1
    _jprint(plan)
    if args.strict_coverage and not (plan.get("coverage_audit") or {}).get("zero_orphan_ok", True):
        return 1
    return 0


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
        plan_doc = json.loads(Path(args.sync_plan).resolve().read_text(encoding="utf-8"))
        res = sync_plan_targets(cfg, args.window, args.session, plan_doc, reason=args.reason or "plan_sync")
        _refresh_board(cfg, plan_doc=plan_doc, open_browser=bool(args.open))
        _jprint(res)
        return 0
    st = init_window_state(
        cfg, args.window, args.session,
        max_active=args.max_active, ttl_sec=args.ttl_sec, force=args.force, confirm_file=args.confirm_file,
    )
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
        tid = str(args.target_id or "").strip()
        if not tid:
            raise KsoStateError("round --from-kbench requires a non-empty --target-id", exit_code=4, code="TARGET_ID_REQUIRED")
        ops_meta = load_structured(args.ops_meta) if args.ops_meta else None
        out_round_p = Path(args.out).resolve() if args.out else None
        out_rcpt_p = Path(args.receipt_out).resolve() if args.receipt_out else None
        if args.config and args.window:
            cfg = load_kso_config(args.config)
            if out_round_p is None:
                runs_dir_tmp = resolve_cfg_path(cfg, (cfg.get("paths") or {}).get("runs_dir", "./sol_opt_runs"))
                assert runs_dir_tmp is not None
                out_round_p = (runs_dir_tmp / args.window / f"r{int(args.round_num)}_{tid}.json").resolve()
        payload = convert_kbench_to_round(
            Path(args.input).resolve(),
            gpu=args.gpu, target_id=tid, round_num=args.round_num,
            target_name=args.target_name, ops_meta=ops_meta, precision=args.precision,
            out_round_path=out_round_p,
            out_receipt_path=out_rcpt_p,
        )
        if not args.config or not args.window:
            _jprint(payload)
            return 0
        assert out_round_p is not None
        round_path = out_round_p
        round_doc = payload
    else:
        round_path = Path(args.input).resolve()
        round_doc = json.loads(round_path.read_text(encoding="utf-8"))

    if not args.config or not args.window:
        raise KsoStateError("round requires --config and --window (unless using --from-kbench conversion-only)", exit_code=4)
    if cfg is None:
        cfg = load_kso_config(args.config)
    w = get_window(cfg, args.window)
    if not args.dry_run and not args.session:
        raise KsoStateError("round requires --session <id> (or --dry-run)", exit_code=4)
    if args.allow_unverified and not args.dry_run:
        raise KsoStateError("UNVERIFIED_MUTATION_FORBIDDEN: --allow-unverified is permitted ONLY with --dry-run.", exit_code=2, code="UNVERIFIED_MUTATION_FORBIDDEN")

    runs_dir = resolve_cfg_path(cfg, (cfg.get("paths") or {}).get("runs_dir", "./sol_opt_runs"))
    dead_ends = resolve_cfg_path(cfg, (cfg.get("paths") or {}).get("dead_ends_file", "./sol_opt_runs/dead_ends.jsonl"))
    overlay = resolve_cfg_path(cfg, (cfg.get("hardware") or {}).get("specs_overlay"))
    assert runs_dir is not None
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (runs_dir / args.window / f"r{round_doc.get('round', 1)}")
    all_2d_ids = {
        str(t["id"])
        for win_item in (cfg.get("windows") or [])
        for t in (win_item.get("targets") or [])
        if isinstance(t, dict) and t.get("id") and str(t.get("category", "single_2d")) != "comm_3d"
    }

    def _eval(state_doc: dict[str, Any] | None) -> dict[str, Any]:
        return judge_round(
            round_doc=round_doc, input_path=round_path, window_cfg=w, out_dir=out_dir,
            state_doc=state_doc, specs_overlay=overlay, dead_ends_path=dead_ends,
            strict=(not args.allow_unverified),
            all_contract_2d_ids=all_2d_ids, worker_session_id=args.session,
            partial=bool(args.partial),
        )

    if args.dry_run:
        sp = state_path_for_window(cfg, args.window)
        summary = _eval(json.loads(sp.read_text(encoding="utf-8")) if sp.is_file() else None)
    else:
        summary, _ = run_round_locked(cfg, args.window, args.session, _eval)
        if summary["exit_code"] != 3:
            if _refresh_board(cfg, open_browser=bool(args.open)) is not None:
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
    files = [x.strip() for x in (args.files or "").split(",") if x.strip()]
    if args.action == "acquire":
        _jprint(acquire_slot(cfg, args.window, args.slot, args.holder, args.target, files, ttl_sec=args.ttl_sec))
        return 0
    if args.action == "release":
        _jprint(release_slot(cfg, args.window, args.slot, holder_id=args.holder))
        return 0
    if args.action == "list":
        _jprint(list_slots(cfg, args.window))
        return 0
    if args.action == "verify-diff":
        res = verify_slot_files(cfg, args.window, args.slot, files)
        _jprint(res)
        return 0 if res["passed"] else 2
    raise KsoStateError(f"Unknown slot action: {args.action}")


def _cmd_override(args: argparse.Namespace) -> int:
    cfg = load_kso_config(args.config)
    cfiles = [x.strip() for x in (args.changed_files or "").split(",") if x.strip()]
    if args.action == "reopen-affected" and args.all_windows:
        res = reopen_affected_all_windows(cfg, args.session, cfiles, apply=args.apply)
        _refresh_board(cfg)
        _jprint(res)
        return 0
    if not args.window:
        raise KsoStateError("override requires --window <tag> (or --all-windows for reopen-affected)")
    res = override_action(
        cfg=cfg, window_tag=args.window, action=args.action, session_id=args.session,
        target_id=args.target, gpu=args.gpu, reason=args.reason or "",
        confirm_file=args.confirm_file, changed_files=cfiles, apply=args.apply, extend_budget=args.extend_budget,
    )
    _refresh_board(cfg)
    _jprint(res)
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    cfg = load_kso_config(args.config)
    if args.verify_kind == "stop":
        res = check_stop(cfg, args.window)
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
    plan_doc = json.loads(Path(args.plan).resolve().read_text(encoding="utf-8")) if args.plan else None
    paths_cfg = cfg.get("paths") or {}
    out_p = Path(args.out).resolve() if args.out else resolve_cfg_path(cfg, paths_cfg.get("board_json", "./sol_opt_runs/board.json"))
    assert out_p is not None
    payload = export_board_json(cfg, plan_doc=plan_doc, out_path=out_p)
    html_p = Path(args.html_out).resolve() if args.html_out else resolve_cfg_path(cfg, paths_cfg.get("board_html", str(out_p.with_name("board_live.html"))))
    assert html_p is not None
    render_board_html(payload, out_path=html_p)
    if args.serve:
        _jprint({"board_json": str(out_p), "board_html": str(html_p), "serving_port": int(args.port)})
        serve_board_html(html_p, port=int(args.port), open_browser=bool(args.open))
        return 0
    opened = open_board_html(html_p) if args.open else False
    _jprint({"board_json": str(out_p), "board_html": str(html_p), "opened": opened, "total_cleared": payload["total_cleared"], "total_targets": payload["total_targets"], "gpus": list(payload["gpus"].keys())})
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m tools.kernel_sol_opt", description=f"SOL optimization planner, judge, and live board CLI (v{__version__})")
    p.add_argument("--version", action="version", version=f"tools.kernel_sol_opt {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    # 1. plan (+ --sol-spec)
    sp = sub.add_parser("plan", help="Derive AST dependency graph, fusion candidates, 2D||3D config, or evaluate a SOL spec")
    sp.add_argument("--repo", default=".")
    sp.add_argument("--package", default=None)
    sp.add_argument("--topology", default=None)
    sp.add_argument("--gaps", default=None)
    sp.add_argument("--trace", default=None)
    sp.add_argument("--extra-candidates", default=None)
    sp.add_argument("--gpu", default="b200")
    sp.add_argument("--scope", choices=["arch", "model", "parallel", "diff"], default="arch")
    sp.add_argument("--models", default="")
    sp.add_argument("--axis", default="")
    sp.add_argument("--changed-files", default="")
    sp.add_argument("--direction", choices=["both", "fwd", "bwd"], default="both")
    sp.add_argument("--precision", choices=["all", "bf16", "fp8", "mxfp8", "fp4", "nvfp4"], default="all")
    sp.add_argument("--force-opt", default="", help="Comma-separated target IDs or 'all_base' to force-optimize base kernels")
    sp.add_argument("--strict-coverage", action="store_true")
    sp.add_argument("--index-path", default=None)
    sp.add_argument("--update-index", action="store_true")
    sp.add_argument("--check-index", action="store_true")
    sp.add_argument("--out", default=None)
    sp.add_argument("--emit-config", default=None)
    sp.add_argument("--base-ref", default=None, help="Git ref pinned as project.base_ref for verify audit (defaults to repo HEAD)")
    sp.add_argument("--window-tag", default="plan_campaign")
    sp.add_argument("--sol-spec", default=None, help="Evaluate standalone operator TOML/JSON SOL spec")
    sp.add_argument("--gpu-specs", default=None)
    sp.add_argument("--specs-overlay", default=None)
    sp.set_defaults(func=_cmd_plan)

    # 2. init (+ --template / --sync-plan)
    sp = sub.add_parser("init", help="Generate template, initialize a window state, or sync new plan candidates (--sync-plan)")
    sp.add_argument("--template", action="store_true")
    sp.add_argument("--out", default="sol_opt.json")
    sp.add_argument("--project-name", default="invariant_kernel")
    sp.add_argument("--config", default="sol_opt.json")
    sp.add_argument("--window", default=None)
    sp.add_argument("--session", default=None)
    sp.add_argument("--sync-plan", default=None, help="Path to updated plan.json to hot-enqueue candidates")
    sp.add_argument("--reason", default="plan_sync")
    sp.add_argument("--max-active", type=int, default=2)
    sp.add_argument("--ttl-sec", type=int, default=3600)
    sp.add_argument("--force", action="store_true")
    sp.add_argument("--confirm-file", default=None)
    sp.add_argument("--open", action="store_true")
    sp.set_defaults(func=_cmd_init)

    # 3. next
    sp = sub.add_parser("next", help="Resume, inspect status, and promote next ready targets")
    sp.add_argument("--config", required=True)
    sp.add_argument("--window", required=True)
    sp.add_argument("--session", default=None)
    sp.add_argument("--max-active", type=int, default=2)
    sp.set_defaults(func=_cmd_next)

    # 4. round (+ --from-kbench)
    sp = sub.add_parser("round", help="Judge a measured round (or import kernel_benchmark receipt via --from-kbench) and refresh board")
    sp.add_argument("--config", default=None)
    sp.add_argument("--window", default=None)
    sp.add_argument("--input", required=True)
    sp.add_argument("--session", default=None)
    sp.add_argument("--out-dir", default=None)
    sp.add_argument("--dry-run", action="store_true")
    sp.add_argument("--allow-unverified", action="store_true")
    sp.add_argument("--partial", action="store_true", help="Judge only submitted ACTIVE/REOPEN target(s) without failing on other concurrent ACTIVE targets")
    sp.add_argument("--open", action="store_true")
    sp.add_argument("--from-kbench", action="store_true", help="Convert tools/kernel_benchmark JSONL/JSON receipt before judging")
    sp.add_argument("--gpu", default="b200")
    sp.add_argument("--target-id", default="")
    sp.add_argument("--target-name", default=None)
    sp.add_argument("--precision", default="bf16")
    sp.add_argument("--round-num", type=int, default=0)
    sp.add_argument("--ops-meta", default=None)
    sp.add_argument("--out", default=None)
    sp.add_argument("--receipt-out", default=None)
    sp.set_defaults(func=_cmd_round)

    # 5. lock (lease + slot)
    sp = sub.add_parser("lock", help="Manage single-writer window leases (handoff/rollback) and disjoint GPU file slots")
    lsub = sp.add_subparsers(dest="lock_kind", required=True)
    lp = lsub.add_parser("lease", help="Window single-writer lease & 96-bit fenced handoff")
    lp.add_argument("action", choices=["acquire", "renew", "release", "handoff", "claim", "rollback"])
    lp.add_argument("--config", required=True)
    lp.add_argument("--window", required=True)
    lp.add_argument("--session", required=True)
    lp.add_argument("--ttl-sec", type=int, default=3600)
    lp.add_argument("--reason", default="")
    lp.add_argument("--handoff-token", default=None)
    lp.set_defaults(func=_cmd_lock)
    slp = lsub.add_parser("slot", help="Disjoint GPU slot + file-ownership lease for parallel sub-agents")
    slp.add_argument("action", choices=["acquire", "release", "list", "verify-diff"])
    slp.add_argument("--config", required=True)
    slp.add_argument("--window", required=True)
    slp.add_argument("--slot", default="")
    slp.add_argument("--holder", default="")
    slp.add_argument("--target", default="")
    slp.add_argument("--files", default="")
    slp.add_argument("--ttl-sec", type=int, default=3600)
    slp.set_defaults(func=_cmd_lock)

    # 6. override
    sp = sub.add_parser("override", help="Audited state overrides & cross-window reopen-affected")
    sp.add_argument("action", choices=["r0-ready", "reopen", "reopen-affected", "block", "escalate", "abort"])
    sp.add_argument("--config", required=True)
    sp.add_argument("--window", default=None)
    sp.add_argument("--all-windows", action="store_true")
    sp.add_argument("--session", required=True)
    sp.add_argument("--target", default=None)
    sp.add_argument("--gpu", default=None)
    sp.add_argument("--reason", default="")
    sp.add_argument("--confirm-file", default=None)
    sp.add_argument("--changed-files", default="")
    sp.add_argument("--apply", action="store_true")
    sp.add_argument("--extend-budget", type=int, default=0)
    sp.set_defaults(func=_cmd_override)

    # 7. verify (stop / audit / gate)
    sp = sub.add_parser("verify", help="Fail-closed stop check, red-line audit, and L0-L4 regression gate runner")
    vsub = sp.add_subparsers(dest="verify_kind", required=True)
    vp = vsub.add_parser("stop", help="Fail-closed check before releasing GPUs (EXIT=0 only when S2+S3 verified)")
    vp.add_argument("--config", required=True)
    vp.add_argument("--window", required=True)
    vp.set_defaults(func=_cmd_verify)
    ap = vsub.add_parser("audit", help="Enforce owned_files, forbidden_files, env prefixes, and anti-synthetic rules")
    ap.add_argument("--config", required=True)
    ap.add_argument("--window", default=None)
    ap.add_argument("--worktree", default=None)
    ap.set_defaults(func=_cmd_verify)
    gp = vsub.add_parser("gate", help="Verify real_data_manifest and execute L0-L4 gate")
    gp.add_argument("--config", required=True)
    gp.add_argument("--level", required=True)
    gp.add_argument("--window", default=None)
    gp.add_argument("--session", default=None)
    gp.add_argument("--dry-run", action="store_true")
    gp.set_defaults(func=_cmd_verify)

    # 8. board
    sp = sub.add_parser("board", help="Export board.json + board_live.html and optionally open/serve")
    sp.add_argument("--config", required=True)
    sp.add_argument("--plan", default=None)
    sp.add_argument("--out", default=None)
    sp.add_argument("--html-out", default=None)
    sp.add_argument("--open", action="store_true")
    sp.add_argument("--serve", action="store_true")
    sp.add_argument("--port", type=int, default=8766)
    sp.set_defaults(func=_cmd_board)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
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
