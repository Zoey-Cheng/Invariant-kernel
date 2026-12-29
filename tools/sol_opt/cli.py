# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Unified ``python -m tools.sol_opt`` CLI (pure-stdlib Plan B core)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from tools.sol_opt import __version__
from tools.sol_opt._io import load_structured
from tools.sol_opt.audit import audit_window
from tools.sol_opt.board_export import export_board_json
from tools.sol_opt.config import (
    generate_template_json,
    get_window,
    load_kso_config,
    resolve_cfg_path,
)
from tools.sol_opt.gate import run_declared_gate
from tools.sol_opt.judge import judge_round
from tools.sol_opt.kbench_bridge import convert_kbench_to_round
from tools.sol_opt.planner import build_dependency_plan, emit_config_from_plan, slice_plan_by_scope
from tools.sol_opt.report import open_board_html, render_board_html, serve_board_html
from tools.sol_opt.slots import acquire_slot, list_slots, release_slot, verify_slot_files
from tools.sol_opt.sol import evaluate_spec, load_gpu_specs
from tools.sol_opt.state import (
    KsoStateError,
    check_stop,
    init_window_state,
    lease_action,
    override_action,
    record_gate_result,
    reopen_affected_all_windows,
    run_round_locked,
    select_next,
    state_path_for_window,
    sync_plan_targets,
    worktree_for_window,
)


def _jprint(obj: object) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False))


def _refresh_board(
    cfg: dict[str, Any],
    plan_doc: dict[str, Any] | None = None,
    *,
    open_browser: bool = False,
) -> dict[str, Any] | None:
    paths_cfg = cfg.get("paths") or {}
    board_rel = paths_cfg.get("board_json", "./sol_opt_runs/board.json")
    board_out = resolve_cfg_path(cfg, str(board_rel))
    if board_out is None:
        return None
    payload = export_board_json(cfg, plan_doc=plan_doc, out_path=board_out)
    html_rel = paths_cfg.get("board_html", str(board_out.with_name("board_live.html")))
    html_out = resolve_cfg_path(cfg, str(html_rel))
    if html_out is not None:
        render_board_html(payload, out_path=html_out)
        if open_browser:
            open_board_html(html_out)
    return payload


def _cmd_init(args: argparse.Namespace) -> int:
    if args.template:
        out = Path(args.out or "sol_opt.json")
        if out.exists() and not args.force:
            raise KsoStateError(f"{out} already exists; pass --force to overwrite")
        out.write_text(generate_template_json(project_name=args.project_name), encoding="utf-8")
        _jprint({"created": str(out.resolve())})
        return 0
    if not args.window or not args.session:
        raise KsoStateError("tools.sol_opt init requires --window <tag> and --session <id> (or pass --template)", exit_code=4)
    cfg = load_kso_config(args.config)
    st = init_window_state(
        cfg,
        args.window,
        args.session,
        max_active=args.max_active,
        ttl_sec=args.ttl_sec,
        force=args.force,
        confirm_file=getattr(args, "confirm_file", None),
    )
    _refresh_board(cfg, open_browser=bool(getattr(args, "open", False)))
    _jprint(
        {
            "window_tag": st["window_tag"],
            "state_file": str(state_path_for_window(cfg, args.window)),
            "contract_sha256": st["contract_sha256"],
            "summary": st["summary"],
        }
    )
    return 0


def _cmd_lease(args: argparse.Namespace) -> int:
    cfg = load_kso_config(args.config)
    res = lease_action(
        cfg,
        args.window,
        args.action,
        args.session,
        ttl_sec=args.ttl_sec,
        reason=args.reason or "",
        handoff_token=args.handoff_token,
    )
    _refresh_board(cfg)
    _jprint(res)
    return 0


def _cmd_next(args: argparse.Namespace) -> int:
    cfg = load_kso_config(args.config)
    res = select_next(cfg, args.window, session_id=args.session, max_active=args.max_active)
    _refresh_board(cfg)
    _jprint(res)
    return 0


def _cmd_round(args: argparse.Namespace) -> int:
    cfg = load_kso_config(args.config)
    w = get_window(cfg, args.window)
    if not args.dry_run and not args.session:
        raise KsoStateError("tools.sol_opt round requires --session <id> (or pass --dry-run)", exit_code=4)
    if args.allow_unverified and not args.dry_run:
        raise KsoStateError(
            "UNVERIFIED_MUTATION_FORBIDDEN: --allow-unverified is permitted ONLY with --dry-run.",
            exit_code=2,
            code="UNVERIFIED_MUTATION_FORBIDDEN",
        )

    round_path = Path(args.input).resolve()
    round_doc = json.loads(round_path.read_text(encoding="utf-8"))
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
            round_doc=round_doc,
            input_path=round_path,
            window_cfg=w,
            out_dir=out_dir,
            state_doc=state_doc,
            specs_overlay=overlay,
            dead_ends_path=dead_ends,
            live_dir=None,
            strict=(not args.allow_unverified),
            render_png=False,
            all_contract_2d_ids=all_2d_ids,
            worker_session_id=args.session,
        )

    if args.dry_run:
        sp = state_path_for_window(cfg, args.window)
        st = json.loads(sp.read_text(encoding="utf-8")) if sp.is_file() else None
        summary = _eval(st)
    else:
        summary, _ = run_round_locked(cfg, args.window, args.session, _eval)
        if summary["exit_code"] != 3:
            board = _refresh_board(cfg, open_browser=bool(getattr(args, "open", False)))
            if board is not None:
                summary["board_json"] = str(
                    resolve_cfg_path(cfg, (cfg.get("paths") or {}).get("board_json", "./sol_opt_runs/board.json"))
                )

    _jprint(summary)
    return int(summary["exit_code"])


def _cmd_sync_plan(args: argparse.Namespace) -> int:
    cfg = load_kso_config(args.config)
    plan_doc = json.loads(Path(args.plan).resolve().read_text(encoding="utf-8"))
    res = sync_plan_targets(cfg, args.window, args.session, plan_doc, reason=args.reason or "plan_sync")
    _refresh_board(cfg, plan_doc=plan_doc)
    _jprint(res)
    return 0


def _cmd_kbench_import(args: argparse.Namespace) -> int:
    ops_meta = load_structured(args.ops_meta) if args.ops_meta else None
    payload = convert_kbench_to_round(
        Path(args.input).resolve(),
        gpu=args.gpu,
        target_id=args.target_id,
        round_num=args.round_num,
        target_name=args.target_name,
        ops_meta=ops_meta,
        precision=args.precision,
        out_round_path=Path(args.out).resolve() if args.out else None,
        out_receipt_path=Path(args.receipt_out).resolve() if args.receipt_out else None,
    )
    _jprint(payload)
    return 0


def _cmd_gate(args: argparse.Namespace) -> int:
    cfg = load_kso_config(args.config)
    wt = worktree_for_window(cfg, args.window) if args.window else Path(cfg["_base_dir"])
    res = run_declared_gate(cfg, args.level, cwd=wt, dry_run=args.dry_run)
    if args.window and not args.dry_run:
        if not args.session:
            raise KsoStateError("tools.sol_opt gate with --window requires --session <id>", exit_code=4)
        msha = (res.get("manifest") or {}).get("sha256")
        st = record_gate_result(
            cfg, args.window, args.session, args.level, res["passed"], res["exit_code"], res["cmd"], manifest_sha=msha
        )
        res["state_summary"] = st["summary"]
        _refresh_board(cfg)
    _jprint(res)
    return 0 if res["passed"] else 2


def _cmd_audit(args: argparse.Namespace) -> int:
    cfg = load_kso_config(args.config)
    res = audit_window(cfg, window_tag=args.window, worktree_override=args.worktree)
    _jprint(res)
    return 0 if res["passed"] else 2


def _cmd_export_board(args: argparse.Namespace) -> int:
    cfg = load_kso_config(args.config)
    plan_doc = json.loads(Path(args.plan).resolve().read_text(encoding="utf-8")) if args.plan else None
    paths_cfg = cfg.get("paths") or {}
    out_p = (
        Path(args.out).resolve()
        if args.out
        else resolve_cfg_path(cfg, paths_cfg.get("board_json", "./sol_opt_runs/board.json"))
    )
    assert out_p is not None
    payload = export_board_json(cfg, plan_doc=plan_doc, out_path=out_p)
    html_p = (
        Path(args.html_out).resolve()
        if getattr(args, "html_out", None)
        else resolve_cfg_path(cfg, paths_cfg.get("board_html", str(out_p.with_name("board_live.html"))))
    )
    assert html_p is not None
    render_board_html(payload, out_path=html_p)
    if getattr(args, "serve", False):
        _jprint({"board_json": str(out_p), "board_html": str(html_p), "serving_port": int(args.port)})
        serve_board_html(html_p, port=int(args.port), open_browser=bool(getattr(args, "open", True)))
        return 0
    opened = open_board_html(html_p) if getattr(args, "open", False) else False
    _jprint(
        {
            "board_json": str(out_p),
            "board_html": str(html_p),
            "opened": opened,
            "total_cleared": payload["total_cleared"],
            "total_targets": payload["total_targets"],
            "gpus": list(payload["gpus"].keys()),
        }
    )
    return 0


def _cmd_slot(args: argparse.Namespace) -> int:
    cfg = load_kso_config(args.config)
    files = [x.strip() for x in (args.files or "").split(",") if x.strip()]
    if args.action == "acquire":
        res = acquire_slot(cfg, args.window, args.slot, args.holder, args.target, files, ttl_sec=args.ttl_sec)
        _jprint(res)
        return 0
    if args.action == "release":
        res = release_slot(cfg, args.window, args.slot, holder_id=args.holder)
        _jprint(res)
        return 0
    if args.action == "list":
        res = list_slots(cfg, args.window)
        _jprint(res)
        return 0
    if args.action == "verify-diff":
        res = verify_slot_files(cfg, args.window, args.slot, files)
        _jprint(res)
        return 0 if res["passed"] else 2
    raise KsoStateError(f"Unknown slot action: {args.action}")


def _cmd_override(args: argparse.Namespace) -> int:
    cfg = load_kso_config(args.config)
    cfiles = [x.strip() for x in (args.changed_files or "").split(",") if x.strip()]
    if args.action == "reopen-affected" and getattr(args, "all_windows", False):
        res = reopen_affected_all_windows(cfg, args.session, cfiles, apply=args.apply)
        _refresh_board(cfg)
        _jprint(res)
        return 0
    if not args.window:
        raise KsoStateError("tools.sol_opt override requires --window <tag> (or --all-windows for reopen-affected)")
    res = override_action(
        cfg=cfg,
        window_tag=args.window,
        action=args.action,
        session_id=args.session,
        target_id=args.target,
        gpu=args.gpu,
        reason=args.reason or "",
        confirm_file=args.confirm_file,
        changed_files=cfiles,
        apply=args.apply,
        extend_budget=args.extend_budget,
    )
    _refresh_board(cfg)
    _jprint(res)
    return 0


def _cmd_check_stop(args: argparse.Namespace) -> int:
    cfg = load_kso_config(args.config)
    res = check_stop(cfg, args.window)
    _jprint(res)
    return int(res["exit_code"])


def _cmd_sol(args: argparse.Namespace) -> int:
    spec = load_structured(args.spec)
    gpu_specs = load_gpu_specs(specs_path=args.gpu_specs, overlay_path=args.specs_overlay)
    _jprint(evaluate_spec(spec, gpu_specs))
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    plan = build_dependency_plan(
        repo_root=args.repo,
        package=args.package,
        topology_path=args.topology,
        gpu=args.gpu,
        gaps_path=args.gaps,
        trace_path=getattr(args, "trace", None),
    )
    scope = getattr(args, "scope", "arch") or "arch"
    models = [x.strip() for x in str(getattr(args, "models", "") or "").split(",") if x.strip()]
    axes = [x.strip() for x in str(getattr(args, "axis", "") or "").split(",") if x.strip()]
    changed = [x.strip() for x in str(getattr(args, "changed_files", "") or "").split(",") if x.strip()]
    if scope != "arch" or models or axes or changed:
        plan = slice_plan_by_scope(
            plan,
            scope=scope,
            models=models or None,
            axis=axes or None,
            changed_files=changed or None,
        )
    plan_out_str = "./sol_opt_runs/plan.json"
    if args.out:
        out_p = Path(args.out).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        plan_out_str = str(out_p)
    emit_target = args.emit_config or args.emit_kso_yaml
    if emit_target:
        ep = Path(emit_target).resolve()
        ep.parent.mkdir(parents=True, exist_ok=True)
        ep.write_text(
            emit_config_from_plan(plan, window_tag=args.window_tag, gpu=args.gpu, plan_path=plan_out_str),
            encoding="utf-8",
        )
    _jprint(plan)
    cov = plan.get("coverage_audit") or {}
    if getattr(args, "strict_coverage", False) and not cov.get("zero_orphan_ok", True):
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m tools.sol_opt",
        description=f"Invariant-kernel SOL optimization planner, judge, and ledger CLI (v{__version__})",
    )
    p.add_argument("--version", action="version", version=f"tools.sol_opt {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("init", help="Generate sol_opt.json (--template) or initialize a window state")
    sp.add_argument("--template", action="store_true")
    sp.add_argument("--out", default="sol_opt.json")
    sp.add_argument("--project-name", default="invariant_kernel")
    sp.add_argument("--config", default="sol_opt.json")
    sp.add_argument("--window", default=None)
    sp.add_argument("--session", default=None)
    sp.add_argument("--max-active", type=int, default=2)
    sp.add_argument("--ttl-sec", type=int, default=3600)
    sp.add_argument("--force", action="store_true")
    sp.add_argument("--confirm-file", default=None, help="Required when --force resets a non-empty or leased state")
    sp.add_argument("--open", action="store_true", help="Automatically launch board_live.html in default browser")
    sp.set_defaults(func=_cmd_init)

    sp = sub.add_parser("lease", help="Manage single-writer coordination lock for a window")
    sp.add_argument("action", choices=["acquire", "renew", "release", "handoff", "claim"])
    sp.add_argument("--config", required=True)
    sp.add_argument("--window", required=True)
    sp.add_argument("--session", required=True)
    sp.add_argument("--ttl-sec", type=int, default=3600)
    sp.add_argument("--reason", default="")
    sp.add_argument("--handoff-token", default=None)
    sp.set_defaults(func=_cmd_lease)

    sp = sub.add_parser("next", help="Resume, inspect status, and promote active targets")
    sp.add_argument("--config", required=True)
    sp.add_argument("--window", required=True)
    sp.add_argument("--session", default=None)
    sp.add_argument("--max-active", type=int, default=2)
    sp.set_defaults(func=_cmd_next)

    sp = sub.add_parser("round", help="Acquire lock, verify lease, judge round, sync state, and refresh board.json")
    sp.add_argument("--config", required=True)
    sp.add_argument("--window", required=True)
    sp.add_argument("--input", required=True)
    sp.add_argument("--session", default=None)
    sp.add_argument("--out-dir", default=None)
    sp.add_argument("--dry-run", action="store_true")
    sp.add_argument("--allow-unverified", action="store_true", help="Relax disk SHA checks (ONLY allowed with --dry-run)")
    sp.add_argument("--open", action="store_true", help="Open refreshed board_live.html after syncing round")
    sp.set_defaults(func=_cmd_round)

    sp = sub.add_parser("sync-plan", help="Append newly mined candidates or update QUEUED metadata cleanly")
    sp.add_argument("--config", required=True)
    sp.add_argument("--window", required=True)
    sp.add_argument("--plan", required=True)
    sp.add_argument("--session", required=True)
    sp.add_argument("--reason", default="plan_sync")
    sp.set_defaults(func=_cmd_sync_plan)

    sp = sub.add_parser("kbench-import", help="Convert tools/kernel_benchmark receipt JSONL/JSON into round JSON")
    sp.add_argument("--input", required=True)
    sp.add_argument("--gpu", default="b200")
    sp.add_argument("--target-id", required=True)
    sp.add_argument("--target-name", default=None)
    sp.add_argument("--precision", default="bf16")
    sp.add_argument("--round-num", type=int, default=0)
    sp.add_argument("--ops-meta", default=None, help="Optional JSON/TOML providing per-case flops & bytes_fused")
    sp.add_argument("--out", default=None)
    sp.add_argument("--receipt-out", default=None)
    sp.set_defaults(func=_cmd_kbench_import)

    sp = sub.add_parser("gate", help="Verify real_data_manifest and execute L0-L4 gate")
    sp.add_argument("--config", required=True)
    sp.add_argument("--level", required=True)
    sp.add_argument("--window", default=None)
    sp.add_argument("--session", default=None)
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=_cmd_gate)

    sp = sub.add_parser("audit", help="Enforce owned_files, forbidden_files, env prefixes, and anti-synthetic rules")
    sp.add_argument("--config", required=True)
    sp.add_argument("--window", default=None)
    sp.add_argument("--worktree", default=None)
    sp.set_defaults(func=_cmd_audit)

    for bcmd in ("export-board", "board"):
        sp = sub.add_parser(bcmd, help="Export board.json + board_live.html and optionally launch browser (--open)")
        sp.add_argument("--config", required=True)
        sp.add_argument("--plan", default=None)
        sp.add_argument("--out", default=None, help="Optional board.json output path")
        sp.add_argument("--html-out", default=None, help="Optional board_live.html output path")
        sp.add_argument("--open", action="store_true", help="Open board_live.html in default browser")
        sp.add_argument("--serve", action="store_true", help="Serve board directory over stdlib local read-only HTTP")
        sp.add_argument("--port", type=int, default=8766)
        sp.set_defaults(func=_cmd_export_board)

    sp = sub.add_parser("slot", help="Manage disjoint GPU slot + file-ownership leases for parallel sub-agents")
    sp.add_argument("action", choices=["acquire", "release", "list", "verify-diff"])
    sp.add_argument("--config", required=True)
    sp.add_argument("--window", required=True)
    sp.add_argument("--slot", default="")
    sp.add_argument("--holder", default="")
    sp.add_argument("--target", default="")
    sp.add_argument("--files", default="", help="Comma-separated allowed or changed file paths")
    sp.add_argument("--ttl-sec", type=int, default=3600)
    sp.set_defaults(func=_cmd_slot)

    sp = sub.add_parser("override", help="Audited state overrides (r0-ready/reopen/reopen-affected/block/escalate/abort)")
    sp.add_argument("action", choices=["r0-ready", "reopen", "reopen-affected", "block", "escalate", "abort"])
    sp.add_argument("--config", required=True)
    sp.add_argument("--window", default=None)
    sp.add_argument("--all-windows", action="store_true", help="Apply reopen-affected across all initialized windows")
    sp.add_argument("--session", required=True)
    sp.add_argument("--target", default=None)
    sp.add_argument("--gpu", default=None)
    sp.add_argument("--reason", default="")
    sp.add_argument("--confirm-file", default=None)
    sp.add_argument("--changed-files", default="")
    sp.add_argument("--apply", action="store_true")
    sp.add_argument("--extend-budget", type=int, default=0)
    sp.set_defaults(func=_cmd_override)

    sp = sub.add_parser("check-stop", help="Fail-closed check before releasing GPUs (EXIT=0 only when S2+S3 verified)")
    sp.add_argument("--config", required=True)
    sp.add_argument("--window", required=True)
    sp.set_defaults(func=_cmd_check_stop)

    sp = sub.add_parser("sol", help="Compute 4-engine theoretical & practical SOL bounds for an operator TOML/JSON spec")
    sp.add_argument("--spec", required=True)
    sp.add_argument("--gpu-specs", default=None)
    sp.add_argument("--specs-overlay", default=None)
    sp.set_defaults(func=_cmd_sol)

    sp = sub.add_parser("plan", help="Derive live AST dependency graph, trace fusion candidates, and ordered queue")
    sp.add_argument("--repo", default=".", help="Target repository root")
    sp.add_argument("--package", default=None, help="Python package name (auto-detected if omitted)")
    sp.add_argument("--topology", default=None, help="Optional declarative topology.toml/json")
    sp.add_argument("--gaps", default=None, help="Optional benchmark gap overrides TOML/JSON")
    sp.add_argument("--trace", default=None, help="Optional real profiler trace JSON to auto-mine adjacent fusion candidates")
    sp.add_argument("--gpu", default="b200")
    sp.add_argument("--scope", choices=["arch", "model", "parallel", "diff"], default="arch", help="Trigger scope: A(arch)|B(model)|C(parallel)|D(diff)")
    sp.add_argument("--models", default="", help="Comma-separated model IDs (for --scope model or optional filter for parallel)")
    sp.add_argument("--axis", default="", help="Comma-separated parallel axes tp,ep,hier_ep,sp,cp,fsdp2 (for --scope parallel)")
    sp.add_argument("--changed-files", default="", help="Comma-separated changed relative paths (for --scope diff)")
    sp.add_argument("--strict-coverage", action="store_true", help="Exit 1 if static 0-orphan kernel coverage audit finds uncovered files")
    sp.add_argument("--out", default=None, help="Optional plan.json output path")
    sp.add_argument("--emit-config", default=None, help="Optional output path for generated sol_opt.json v3 config")
    sp.add_argument("--emit-kso-yaml", default=None, help="Deprecated alias for --emit-config")
    sp.add_argument("--window-tag", default="plan_campaign")
    sp.set_defaults(func=_cmd_plan)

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
