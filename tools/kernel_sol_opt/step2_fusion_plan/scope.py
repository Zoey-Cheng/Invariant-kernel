# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Coverage auditing (0-orphan + Trace), 4-scope A/B/C/D slicing, and v3 config emission."""
from __future__ import annotations

import json
import os
import re
import subprocess
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from tools.kernel_sol_opt.step2_fusion_plan.fusion_mine import _BARRIER_KERNEL_RE
from tools.kernel_sol_opt.step2_fusion_plan.parallel import classify_parallel_axes
from tools.kernel_sol_opt.sol import load_gpu_specs, resolve_gpu_spec
from tools.kernel_sol_opt.step1_topology.graph import (
    DEFAULT_SHARED_ROOTS,
    GENERIC_OP_TOKENS,
    _build_package_import_graph,
    _detect_package_root,
    _normalize_model_id,
    compute_live_impact_files,
    compute_unblocks_and_sort,
)

_EXEMPT_HELPER_STEMS: frozenset[str] = frozenset({
    "arch", "checkpoint_frame", "cute_aot_cache", "cute_ptx_math", "cute_ptx_mem",
    "degradation", "dummy_buf", "triton_autotune", "triton_ptx_math",
})
_SHARED_COMM_BRIDGE_STEMS: frozenset[str] = frozenset({"symm_p2p", "copy_all_gather", "fp8_all_gather"})
_KERNEL_DECORATOR_RE = re.compile(r"@\s*(?:triton\.jit|cute\.kernel|cute\.jit)\b")
_EXTERNAL_KERNEL_CALL_RE = re.compile(r"\b(deep_gemm|flash_attn|flashinfer|liger_kernel|quack|causal_conv1d|vllm\._custom_ops|torch\.ops\.vllm)\b")
TARGET_OPTIONAL_KEYS: tuple[str, ...] = (
    "trigger_action", "fusion_state", "fusion_wave", "selection_tier", "oss_role",
    "direction", "recommended_placement", "recommended_file", "est_total_saved_us",
    "e2e_share_source",
)


def audit_kernel_coverage(
    repo_root: Path, pkg_dir: Path, pkg_name: str, candidates: list[dict[str, Any]],
    trace_mining: dict[str, Any] | None = None, *, min_hot_trace_pct: float = 1.0, shared_roots: set[str] | None = None,
) -> dict[str, Any]:
    covered, exact_stems, word_tokens = set(), set(), set()
    for c in candidates:
        cid = str(c.get("id") or "").lower()
        if cid and not cid.startswith("excl_"):
            exact_stems.add(cid)
        if c.get("bench_op"):
            exact_stems.add(str(c["bench_op"]).lower())
        for f in c.get("files") or ():
            nf = str(f).replace("\\", "/").lstrip("./")
            covered.add(nf)
            stem = Path(nf).stem.lower()
            if len(stem) >= 4 and stem not in GENERIC_OP_TOKENS:
                exact_stems.add(stem)
                if len(cmp := stem.replace("_", "")) >= 5 and cmp not in GENERIC_OP_TOKENS:
                    word_tokens.add(cmp)

    sroots, kdir = shared_roots or set(DEFAULT_SHARED_ROOTS), pkg_dir / "kernels"
    all_k, exempt_h, uncov_k = [], [], []
    if kdir.is_dir():
        for fp in sorted(kdir.rglob("*.py")):
            if fp.name == "__init__.py" or fp.name.endswith("_test.py"):
                continue
            rel, kparts = fp.relative_to(repo_root).as_posix(), fp.relative_to(kdir).parts
            if fp.stem in _EXEMPT_HELPER_STEMS or fp.stem.endswith("_ref") or (kparts and kparts[0] in sroots and any(p.startswith("_") for p in kparts)):
                exempt_h.append(rel)
            else:
                all_k.append(rel)
                if rel not in covered:
                    uncov_k.append(rel)

    int_k, uncov_int, ext_sites = [], [], []
    if (idir := pkg_dir / "integrations").is_dir():
        for fp in sorted(idir.rglob("*.py")):
            if fp.name == "__init__.py":
                continue
            rel, txt = fp.relative_to(repo_root).as_posix(), fp.read_text(encoding="utf-8", errors="ignore")
            if _EXTERNAL_KERNEL_CALL_RE.search(txt):
                ext_sites.append(rel)
            if bool(_KERNEL_DECORATOR_RE.search(txt)) or fp.stem in _SHARED_COMM_BRIDGE_STEMS:
                int_k.append(rel)
                if rel not in covered:
                    uncov_int.append(rel)

    unmapped_hot = []
    if isinstance(trace_mining, dict):
        for ks in trace_mining.get("kernel_shares") or ():
            share, kname = float(ks.get("share_pct") or 0.0), str(ks.get("kernel") or "").lower()
            if share < min_hot_trace_pct or not kname or _BARRIER_KERNEL_RE.search(kname):
                continue
            kwords = {p for p in re.split(r"[^a-z0-9]+", kname) if len(p) >= 5 and p not in GENERIC_OP_TOKENS}
            if not (any(re.search(rf"(?:^|_){re.escape(st)}(?:_|$)", kname) for st in exact_stems) or (kwords & word_tokens)):
                unmapped_hot.append({"kernel": kname, "share_pct": share, "raw_sample": ks.get("raw_sample", "")})

    return {
        "zero_orphan_ok": not uncov_k and not uncov_int, "total_kernel_files": len(all_k),
        "covered_kernel_files": len(all_k) - len(uncov_k), "uncovered_kernel_files": uncov_k,
        "integration_kernel_files": int_k, "uncovered_integration_kernels": uncov_int,
        "exempt_helper_files": exempt_h, "external_kernel_call_sites_count": len(ext_sites),
        "external_kernel_call_sites_sample": ext_sites[:12], "unmapped_trace_hot_kernels": unmapped_hot,
    }


def _target_axes(entry: dict[str, Any]) -> set[str]:
    return classify_parallel_axes(f"{entry.get('id') or ''} {entry.get('bench_op') or ''}")


def _target_matches_axis(entry: dict[str, Any], axes: set[str]) -> bool:
    return bool(_target_axes(entry) & {"fsdp2" if a == "fsdp" else ("hier_ep" if a == "multinode_ep" else a) for a in axes})


def _slice_scope_model(plan: dict[str, Any], all_cands: list[dict[str, Any]], models: list[str] | None) -> tuple[list[dict[str, Any]], list[str], str]:
    req = {_normalize_model_id(m) for m in (models or ()) if m.strip()}
    if not req:
        raise ValueError("--models is required when --scope model")
    pspecs = plan.get("parallel_specs") or {}
    req_axes: set[str] = set()
    for rm in req:
        act = (pspecs.get(rm) or {}).get("active_axes") or (pspecs.get(rm) or {})
        for k, ax in (("tp", "tp"), ("ep", "ep"), ("fsdp", "fsdp2"), ("sp", "sp"), ("cp", "cp")):
            if int(act.get(k, 1)) > 1:
                req_axes.add(ax)
        if int(act.get("ep", 1)) > 1 and int(act.get("nnodes", 1)) > 1:
            req_axes.add("hier_ep")
    warnings = [] if req_axes else [f"No active parallel axes found in configs for {sorted(req)}; 3D targets blocked (fail-closed)."]

    _hits = lambda c: bool({_normalize_model_id(m) for m in (c.get("models") or ())} & req)
    b2 = [{**c, "trigger_action": "verify_new_shapes_only" if (int(c.get("phase", 1)) == 1 and int(c.get("fan_in", 0)) >= 2) else "optimize_new"} for c in all_cands if c.get("layer_stage") == "base_2d" and _hits(c)]
    b3 = [{**c, "trigger_action": "optimize_for_model_axes"} for c in all_cands if c.get("layer_stage") == "base_3d" and _hits(c) and (_target_axes(c) & req_axes)]
    b2_ids, b3_ids = {str(c["id"]) for c in b2}, {str(c["id"]) for c in b3}
    f2 = []
    for c in all_cands:
        if c.get("layer_stage") == "fused_2d" and _hits(c):
            deps = [d for d in (c.get("depends_targets") or ()) if d in b2_ids]
            if not (c.get("depends_targets") or ()) or deps:
                f2.append({**c, "depends_targets": deps, "trigger_action": "optimize_new"})
    up_ids = b2_ids | b3_ids | {str(c["id"]) for c in f2}
    f3 = []
    for c in all_cands:
        if c.get("layer_stage") == "fused_3d" and _hits(c) and (_target_axes(c) & req_axes):
            deps = [d for d in (c.get("depends_targets") or ()) if d in up_ids]
            if not (c.get("depends_targets") or ()) or deps:
                f3.append({**c, "depends_targets": deps, "trigger_action": "optimize_for_model_axes"})
    sel_map = {str(c["id"]): c for c in (*b2, *b3, *f2, *f3)}
    return [sel_map[str(c["id"])] for c in all_cands if str(c["id"]) in sel_map], warnings, f"Trigger B (new model {sorted(req)}): Model -> Base_2D({len(b2)}) || Base_3D({len(b3)}) -> climb Fused_2D({len(f2)}) -> climb Fused_3D({len(f3)}) (0 dangling deps)"


def _slice_scope_parallel(all_cands: list[dict[str, Any]], by_id: dict[str, dict[str, Any]], axis: list[str] | None, models: list[str] | None) -> tuple[list[dict[str, Any]], list[str], str]:
    axes = {a.strip().lower() for a in (axis or ()) if a.strip()}
    if not axes:
        raise ValueError("--axis is required when --scope parallel")
    req_m = {_normalize_model_id(m) for m in (models or ()) if m.strip()}
    sel, refs = [], set()
    for c in all_cands:
        if c.get("layer_stage") not in ("base_3d", "fused_3d") or not _target_matches_axis(c, axes):
            continue
        if req_m and (cm := {_normalize_model_id(m) for m in (c.get("models") or ())}) and not (cm & req_m):
            continue
        sel.append({**c, "trigger_action": "optimize_parallel_axis"})
        refs.update(d for d in (c.get("depends_targets") or ()) if d in by_id and by_id[d].get("layer_stage") in ("base_2d", "fused_2d"))
    return sel, sorted(refs), f"Trigger C (new parallel axis {sorted(axes)}): only matching P4/P5 3D targets; unrelated 2D skipped, boundary 2D listed as read-only refs"


def _slice_scope_diff(plan: dict[str, Any], all_cands: list[dict[str, Any]], changed_files: list[str] | None) -> tuple[list[dict[str, Any]], list[str], str]:
    norm = [f.replace("\\", "/").lstrip("./") for f in (changed_files or ()) if f.strip()]
    if not norm:
        raise ValueError("--changed-files is required when --scope diff")
    impacted = compute_live_impact_files(plan["repo_root"], norm, package=plan.get("package"), explicit_hubs_raw=plan.get("explicit_hubs"))
    chg = set(norm)
    impl_imp = {f for f in impacted if f in chg or "/kernels/" in f or Path(f).stem in _SHARED_COMM_BRIDGE_STEMS or f.endswith(("/moe_streams.py", "/ple.py"))}
    _cfiles = lambda c: {str(f).replace("\\", "/").lstrip("./") for f in (c.get("files") or ())}
    direct = [c for c in all_cands if _cfiles(c) & chg]
    only_3d = bool(direct and all(c.get("layer_stage") in ("base_3d", "fused_3d") for c in direct))
    seeds = {
        str(c["id"]) for c in all_cands
        if (_cfiles(c) & impl_imp)
        and not (c.get("layer_stage") == "base_3d" and not (_cfiles(c) & chg))
        and not (only_3d and c.get("layer_stage") in ("base_2d", "fused_2d"))
    }
    if not seeds and any("/integrations/" in cf for cf in chg):
        try:
            pkg_dir, pkg_name = _detect_package_root(Path(plan["repo_root"]), plan.get("package"))
            g = _build_package_import_graph(Path(plan["repo_root"]), pkg_dir, pkg_name)
            dimp = {g["mod_to_rel"][t] for cf in chg if (m := g["rel_to_mod"].get(cf)) for t in g["fwd"].get(m, ()) if t in g["mod_to_rel"]}
            seeds.update(str(c["id"]) for c in all_cands if (_cfiles(c) & dimp) and (c.get("source_kind") == "model_exclusive" or c.get("category") == "comm_3d"))
        except FileNotFoundError:
            pass

    rev: dict[str, set[str]] = defaultdict(set)
    for c in all_cands:
        for d in c.get("depends_targets") or ():
            rev[str(d)].add(str(c["id"]))
    closure, q = set(seeds), deque(seeds)
    while q:
        for nxt in rev.get(q.popleft(), ()):
            if nxt not in closure:
                closure.add(nxt)
                q.append(nxt)
    sel = [{**c, "trigger_action": "reopen_changed" if str(c["id"]) in seeds else "reopen_downstream_cascade"} for c in all_cands if str(c["id"]) in closure]
    return sel, impacted, f"Trigger D (diff {norm}): Live AST impact + forward DAG cascade (base_2d -> fused_2d -> fused_3d)"


def slice_plan_by_scope(
    plan: dict[str, Any], *, scope: str = "arch", models: list[str] | None = None, axis: list[str] | None = None,
    changed_files: list[str] | None = None, direction: str | None = None, precision: str | None = None, force_opt: list[str] | None = None,
) -> dict[str, Any]:
    sn, dn, pn = str(scope or "arch").strip().lower(), str(direction or "both").strip().lower(), str(precision or "all").strip().lower()
    if sn not in ("arch", "model", "parallel", "diff"):
        raise ValueError(f"Unsupported scope={scope!r}; expected arch|model|parallel|diff")
    if dn not in ("both", "fwd", "bwd"):
        raise ValueError(f"Unsupported direction={direction!r}; expected both|fwd|bwd")
    if pn not in ("all", "bf16", "fp8", "mxfp8", "fp4", "nvfp4"):
        raise ValueError(f"Unsupported precision={precision!r}; expected all|bf16|fp8|mxfp8|fp4|nvfp4")

    all_cands = list(plan.get("candidates_ordered") or [])
    by_id = {str(c["id"]): c for c in all_cands}
    b2_refs, imp_files, warns = [], [], []
    if sn == "arch":
        sel, rat = [{**c, "trigger_action": "optimize_full"} for c in all_cands], "Trigger A (new architecture): full 4-tier DAG (base_2d || base_3d -> fused_2d -> fused_3d)"
    elif sn == "model":
        sel, warns, rat = _slice_scope_model(plan, all_cands, models)
    elif sn == "parallel":
        sel, b2_refs, rat = _slice_scope_parallel(all_cands, by_id, axis, models)
    else:
        sel, imp_files, rat = _slice_scope_diff(plan, all_cands, changed_files)

    if dn != "both":
        sel = [c for c in sel if str(c.get("direction") or ("bwd" if str(c.get("track") or "") == "backward_tol" else "fwd")).lower() == dn]
    if pn != "all":
        want = {"fp8", "mxfp8"} if pn in ("fp8", "mxfp8") else ({"fp4", "nvfp4"} if pn in ("fp4", "nvfp4") else {pn})
        sel = [c for c in sel if str(c.get("precision") or "bf16").lower() in want]

    force_toks = [x.strip() for x in (force_opt or ()) if str(x).strip()]
    if force_toks:
        explicit = [t for t in force_toks if t != "all_base"]
        if unk := sorted(t for t in explicit if t not in by_id):
            raise ValueError(f"Unknown --force-opt target id(s): {unk}")
        smap = {str(c["id"]): dict(c) for c in sel}
        for cid in list(smap):
            if cid in explicit or ("all_base" in force_toks and smap[cid].get("layer_stage") in ("base_2d", "base_3d")):
                smap[cid]["trigger_action"] = "force_optimize"
                if str(smap[cid].get("status") or "").lower() == "skip":
                    smap[cid]["status"] = "candidate"
        for cid in explicit:
            if cid not in smap:
                e = dict(by_id[cid])
                e["trigger_action"] = "force_optimize"
                if str(e.get("status") or "").lower() == "skip":
                    e["status"] = "candidate"
                smap[cid] = e
        sel = [smap[str(c["id"])] for c in all_cands if str(c["id"]) in smap]

    sel_set = {str(c["id"]) for c in sel}
    ext_deps: set[str] = set()
    if sn != "arch" or dn != "both" or pn != "all" or force_toks:
        pruned = []
        for c in sel:
            orig = list(c.get("depends_targets") or ())
            ext_deps.update(d for d in orig if d not in sel_set)
            pruned.append({**c, "depends_targets": [d for d in orig if d in sel_set]})
        compute_unblocks_and_sort(pruned)
        sel = pruned

    sel_ids = [str(c["id"]) for c in sel]
    skipped_ids = [str(c["id"]) for c in all_cands if str(c["id"]) not in sel_set]
    return {
        **plan, "candidates_ordered": sel,
        "scope_selection": {
            "scope": sn, "models": sorted({_normalize_model_id(m) for m in (models or ()) if m.strip()}),
            "axis": sorted({a.strip().lower() for a in (axis or ()) if a.strip()}),
            "changed_files": [f.replace("\\", "/").lstrip("./") for f in (changed_files or ()) if f.strip()],
            "force_opt": force_toks, "selected_count": len(sel_ids), "skipped_count": len(skipped_ids),
            "selected_target_ids": sel_ids, "skipped_target_ids": skipped_ids, "boundary_2d_refs": b2_refs,
            "external_depends_refs": sorted(ext_deps), "impacted_files": imp_files, "warnings": warns, "rationale": rat,
        },
    }


def is_candidate_deferred(c: dict[str, Any]) -> bool:
    """Untraced static AST guesses stay visible for plan review until trace, verified ledger, or --force-opt promotes them."""
    if str(c.get("selection_tier") or "") != "L3_ast_rule":
        return False
    if str(c.get("trigger_action") or "").lower() == "force_optimize":
        return False
    if str(c.get("experience_verdict") or "") == "verified":
        return False
    ps = c.get("pair_share_pct")
    return not (ps is not None and float(ps) > 0.0)


def is_candidate_emittable(c: dict[str, Any]) -> bool:
    force_opt = str(c.get("trigger_action") or "").lower() == "force_optimize"
    rejected_same_arch = str(c.get("experience_verdict") or "") == "rejected_low_roi" and not force_opt
    return (
        str(c.get("status") or "").lower() != "skip"
        and not (isinstance(c.get("gpu_suitability"), dict) and c["gpu_suitability"].get("arch_compatible") is False)
        and not rejected_same_arch
        and not is_candidate_deferred(c)
    )


def candidate_owned_files(c: dict[str, Any]) -> list[str]:
    files = {str(f) for f in (c.get("files") or ()) if str(f).strip()}
    if (rf := str(c.get("recommended_file") or "").strip()).endswith(".py"):
        files.add(rf)
    return sorted(files)


def plan_candidate_to_target_cfg(
    c: dict[str, Any], *, depends_files: list[str], depends_targets: list[str] | None = None,
    thresholds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    th = thresholds or {}
    is3 = str(c.get("category") or "single_2d") == "comm_3d"
    ps = c.get("pair_share_pct")
    e2e = round(max(0.01, min(0.50, float(ps) / 100.0)), 3) if (ps is not None and float(ps) > 0.0) else round(max(0.05, min(0.35, 0.05 * max(1, int(c.get("fan_in", 1))))), 3)
    direction = str(c.get("direction") or ("bwd" if str(c.get("track") or "") == "backward_tol" else "fwd")).lower()
    is_p0 = str(c.get("priority") or "").upper() == "P0"
    b_rounds = int(th.get("budget_accept_rounds_p0", 6)) if is_p0 else int(th.get("budget_accept_rounds_p1", 4))
    t: dict[str, Any] = {
        "id": str(c["id"]), "name": str(c.get("name") or c["id"]), "phase": int(c.get("phase") or (4 if is3 else 1)),
        "depends_targets": list(depends_targets if depends_targets is not None else (c.get("depends_targets") or ())),
        "category": str(c.get("category") or "onchip_coupled"), "precision": str(c.get("precision") or "bf16").lower(),
        "track": "backward_tol" if direction == "bwd" else str(c.get("track") or "forward_0ulp"),
        "l2_regime": str(c.get("l2_regime") or "cold_l2").lower(), "small_m_latency": bool(c.get("small_m_latency", False)),
        "layer": str(c.get("layer") or "shared_base").lower(), "base_class": str(c.get("base_class") or "shared").lower(),
        "priority": str(c.get("priority") or "P1").upper(), "e2e_share": e2e,
        "budget_accept_rounds": b_rounds,
        "depends_files": sorted(set(depends_files)),
    }
    for k in TARGET_OPTIONAL_KEYS:
        if c.get(k) is not None:
            t[k] = c[k]
    if ps is not None and float(ps) > 0.0:
        t["e2e_share_source"] = "trace"
    t.setdefault("trigger_action", "optimize_full")
    t["direction"] = direction
    if is3:
        t["comm_mode"] = "ce_sharp"
    return t


def _resolve_git_head_ref(repo_root: Path) -> str:
    try:
        r = subprocess.run(["git", "-C", str(repo_root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    except OSError:
        pass
    return "main"


def _pick_2d_campaign_toml(repo_root: Path, plan: dict[str, Any]) -> str:
    cdir = repo_root / "tools" / "kernel_benchmark" / "campaigns"
    sel_m = list((plan.get("scope_selection") or {}).get("models") or ()) if isinstance(plan.get("scope_selection"), dict) else []
    raw_m = plan.get("models")
    plan_m = list(raw_m.keys()) if isinstance(raw_m, dict) else [str(m.get("id") if isinstance(m, dict) else m) for m in (raw_m or ()) if m]
    for m in (*sel_m, *plan_m):
        if (cdir / f"{m}.toml").is_file():
            return f"tools/kernel_benchmark/campaigns/{m}.toml"
    if cdir.is_dir() and (first := next(iter(sorted(cdir.glob("*.toml"))), None)):
        return f"tools/kernel_benchmark/campaigns/{first.name}"
    return "tools/kernel_benchmark/campaigns/gemma4.toml"


def _rel_cfg_path(base_dir: Path, target: Path) -> str:
    try:
        rel = os.path.relpath(str(target), str(base_dir)).replace("\\", "/")
    except ValueError:
        return str(target)
    return rel if (rel in (".", "..") or rel.startswith(("./", "../"))) else f"./{rel}"


def emit_config_from_plan(
    plan: dict[str, Any], *, window_tag: str, gpu: str, plan_path: str = "./sol_opt_runs/plan.json",
    config_out_path: str | Path | None = None, base_ref: str | None = None,
    specs_overlay: str | Path | None = None,
) -> str:
    specs_cfg = load_gpu_specs(overlay_path=specs_overlay)
    gpu, _ = resolve_gpu_spec(str(gpu or plan.get("gpu") or "b200").strip(), (specs_cfg.get("gpus") or {}))
    thresholds = specs_cfg.get("stopping_thresholds") or {}
    repo_root = Path(str(plan.get("repo_root") or ".").strip()).resolve()
    cfg_dir = Path(config_out_path).resolve().parent if config_out_path else repo_root
    worktree_str = _rel_cfg_path(cfg_dir, repo_root)
    resolved_ref = str(base_ref).strip() if base_ref else _resolve_git_head_ref(repo_root)

    if config_out_path is not None:
        runs_dir = _rel_cfg_path(cfg_dir, (repo_root / "sol_opt_runs") if cfg_dir == repo_root else cfg_dir)
        pfx = "." if runs_dir == "." else runs_dir.rstrip("/")
        pp = Path(plan_path)
        plan_str = _rel_cfg_path(cfg_dir, pp.resolve()) if pp.is_absolute() else (f"{pfx}/plan.json" if plan_path == "./sol_opt_runs/plan.json" else plan_path)
    else:
        runs_dir, pfx, plan_str = "./sol_opt_runs", "./sol_opt_runs", plan_path

    files_by_id = {str(it["id"]): list(it.get("files") or ()) for sec in ("shared_modules", "model_exclusive", "fusion_candidates") for it in (plan.get(sec) or ()) if isinstance(it, dict) and it.get("id")}
    coupled_3d: dict[str, set[str]] = defaultdict(set)
    for cp in plan.get("couplings_2d_to_3d") or ():
        if cp.get("from_2d") and cp.get("to_3d"):
            coupled_3d[str(cp["to_3d"])].update(files_by_id.get(str(cp["from_2d"]), ()))

    emittable = [c for c in (plan.get("candidates_ordered") or ()) if is_candidate_emittable(c)]
    em_ids = {str(c["id"]) for c in emittable}
    t2d, t3d, o2d, o3d, verify_only_files, first_3d = [], [], set(), set(), set(), "ep_all2all"
    for c in emittable:
        owned = candidate_owned_files(c)
        dep_f = set(owned)
        is3 = c.get("category") == "comm_3d"
        is_verify_only = str(c.get("trigger_action") or "").lower() == "verify_new_shapes_only"
        if is_verify_only:
            verify_only_files.update(owned)
        if is3:
            dep_f.update(coupled_3d.get(str(c["id"]), ()))
            for s in c.get("source_ops") or ():
                dep_f.update(coupled_3d.get(str(s), ()))
            if not is_verify_only:
                o3d.update(owned)
            if c.get("bench_op"):
                first_3d = str(c["bench_op"])
        elif not is_verify_only:
            o2d.update(owned)
        t = plan_candidate_to_target_cfg(c, depends_files=sorted(dep_f), depends_targets=[str(d) for d in (c.get("depends_targets") or ()) if str(d) in em_ids], thresholds=thresholds)
        (t3d if is3 else t2d).append(t)

    o2d -= verify_only_files
    o3d -= verify_only_files
    o2d -= o3d
    common_w = {
        "gpus": [gpu], "worktree": worktree_str, "e2e_gain_floor_pct": float(thresholds.get("e2e_gain_floor_pct", 0.3)),
        "require_unfused_accounting": True,
        "sota_required": True, "sota_require_provenance": True, "require_benchmark_receipt": True, "require_strict_hygiene": True,
    }
    windows: list[dict[str, Any]] = []
    if t2d:
        windows.append({"tag": f"{window_tag}_2d", **common_w, "required_s3_gates": ["L0_STATIC", "L1_OP_2D"], "owned_files": sorted(o2d), "forbidden_files": sorted(o3d), "targets": t2d})
    if t3d:
        w3 = {"tag": f"{window_tag}_3d", **common_w, "required_s3_gates": ["L0_STATIC", "L2_OP_3D"], "owned_files": sorted(o3d), "forbidden_files": sorted(o2d), "targets": t3d}
        if t2d:
            w3["depends_windows"] = [f"{window_tag}_2d"]
        windows.append(w3)

    doc: dict[str, Any] = {
        "schema_version": 3,
        "project": {"name": plan.get("package", "invariant_kernel"), "base_ref": resolved_ref, "real_data_manifest": f"{pfx}/real_data_manifest.json", "forbid_cross_window_overlap": True},
        "paths": {"runs_dir": runs_dir, "plan_path": plan_str, "dead_ends_file": f"{pfx}/dead_ends.jsonl", "board_json": f"{pfx}/board.json", "board_html": f"{pfx}/board_live.html"},
        **({"hardware": {"specs_overlay": _rel_cfg_path(cfg_dir, Path(specs_overlay).resolve()) if config_out_path is not None else str(specs_overlay)}} if specs_overlay else {}),
        "windows": windows,
        "gates": {
            "L0_STATIC": {"cmd": "pytest --contract -q", "required_for_s3": True},
            "L1_OP_2D": {"cmd": f"python -m tools.kernel_benchmark campaign --config {_pick_2d_campaign_toml(repo_root, plan)} --dry-run", "required_for_s3": bool(t2d)},
            "L2_OP_3D": {"cmd": f"python -m tools.kernel_sol_opt.step3_auto_opt.comm_3d --op {first_3d} --gpu {gpu} --validate-only", "required_for_s3": bool(t3d)},
        },
    }
    return json.dumps(doc, indent=2) + "\n"
