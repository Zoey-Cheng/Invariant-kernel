# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Coverage auditing (0-orphan + Trace), 4-scope A/B/C/D slicing, and v3 config emission."""
from __future__ import annotations

import json
import re
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from tools.kernel_sol_opt.planner.fusion_mine import _BARRIER_KERNEL_RE
from tools.kernel_sol_opt.planner.graph import (
    _PRIO_RANK,
    _build_package_import_graph,
    _detect_package_root,
    _normalize_model_id,
    compute_live_impact_files,
)

_EXEMPT_KERNEL_HELPER_STEMS: frozenset[str] = frozenset(
    {
        "arch",
        "checkpoint_frame",
        "cute_aot_cache",
        "cute_ptx_math",
        "cute_ptx_mem",
        "degradation",
        "dummy_buf",
        "triton_autotune",
        "triton_ptx_math",
    }
)
_SHARED_COMM_BRIDGE_STEMS: frozenset[str] = frozenset({"symm_p2p", "copy_all_gather", "fp8_all_gather"})
_KERNEL_DECORATOR_RE = re.compile(r"@\s*(?:triton\.jit|cute\.kernel|cute\.jit)\b")
_EXTERNAL_KERNEL_CALL_RE = re.compile(
    r"\b(deep_gemm|flash_attn|flashinfer|liger_kernel|quack|causal_conv1d|vllm\._custom_ops|torch\.ops\.vllm)\b"
)


def audit_kernel_coverage(
    repo_root: Path,
    pkg_dir: Path,
    pkg_name: str,
    candidates: list[dict[str, Any]],
    trace_mining: dict[str, Any] | None = None,
    *,
    min_hot_trace_pct: float = 1.0,
    shared_roots: set[str] | None = None,
) -> dict[str, Any]:
    """Static 0-orphan coverage check over kernels/ + integration kernels, plus strict Trace reconciliation."""
    covered: set[str] = set()
    cand_exact_stems: set[str] = set()
    cand_word_tokens: set[str] = set()
    _GENERIC_TOKENS = frozenset(
        {
            "kernel", "kernels", "fwd", "bwd", "forward", "backward", "sm100", "sm90",
            "cute", "triton", "torch", "cuda", "fused", "common", "ops", "core", "base",
            "gemm", "linear", "norm", "moe", "attn", "decode", "prefill", "quant",
            "tree", "role", "barrier", "bar", "foo", "test", "head", "vision", "model",
            "models", "shared", "auto", "fuse", "fuse2d", "fuse3d", "excl", "small",
        }
    )
    for c in candidates:
        cid = str(c.get("id") or "").lower()
        if cid and not cid.startswith("excl_"):
            cand_exact_stems.add(cid)
        if c.get("bench_op"):
            cand_exact_stems.add(str(c["bench_op"]).lower())
        for f in c.get("files") or []:
            nf = str(f).replace("\\", "/").lstrip("./")
            covered.add(nf)
            stem = Path(nf).stem.lower()
            if len(stem) >= 4 and stem not in _GENERIC_TOKENS:
                cand_exact_stems.add(stem)
                # Also match hyphen/underscore-stripped compound op stems (e.g. rmsnorm vs rms_norm)
                compact = stem.replace("_", "")
                if len(compact) >= 5 and compact not in _GENERIC_TOKENS:
                    cand_word_tokens.add(compact)

    sroots = shared_roots or {"common", "gdn", "base", "fused_2d", "comm", "fused_3d", "utils"}
    kernels_dir = pkg_dir / "kernels"
    all_kernel_files: list[str] = []
    exempt_helpers: list[str] = []
    uncovered_kernels: list[str] = []
    if kernels_dir.is_dir():
        for fp in sorted(kernels_dir.rglob("*.py")):
            if fp.name == "__init__.py" or fp.name.endswith("_test.py"):
                continue
            rel = fp.relative_to(repo_root).as_posix()
            kparts = fp.relative_to(kernels_dir).parts
            stem = fp.stem
            # Unify with build_dependency_plan: private `_*` files under shared_roots are internal helpers
            is_shared_private = len(kparts) >= 1 and kparts[0] in sroots and any(p.startswith("_") for p in kparts)
            if stem in _EXEMPT_KERNEL_HELPER_STEMS or stem.endswith("_ref") or is_shared_private:
                exempt_helpers.append(rel)
                continue
            all_kernel_files.append(rel)
            if rel not in covered:
                uncovered_kernels.append(rel)

    int_dir = pkg_dir / "integrations"
    int_kernel_files: list[str] = []
    uncovered_int_kernels: list[str] = []
    ext_call_sites: list[str] = []
    if int_dir.is_dir():
        for fp in sorted(int_dir.rglob("*.py")):
            if fp.name == "__init__.py":
                continue
            rel = fp.relative_to(repo_root).as_posix()
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            if _EXTERNAL_KERNEL_CALL_RE.search(txt):
                ext_call_sites.append(rel)
            is_real = bool(_KERNEL_DECORATOR_RE.search(txt)) or fp.stem in _SHARED_COMM_BRIDGE_STEMS
            if not is_real:
                continue
            int_kernel_files.append(rel)
            if rel not in covered:
                uncovered_int_kernels.append(rel)

    unmapped_hot: list[dict[str, Any]] = []
    if isinstance(trace_mining, dict):
        for ks in trace_mining.get("kernel_shares") or []:
            share = float(ks.get("share_pct") or 0.0)
            kname = str(ks.get("kernel") or "").lower()
            if share < min_hot_trace_pct or not kname:
                continue
            if _BARRIER_KERNEL_RE.search(kname):
                continue
            # Word-boundary matching only (never arbitrary substring `p in tok`!)
            kwords = {p for p in re.split(r"[^a-z0-9]+", kname) if len(p) >= 5 and p not in _GENERIC_TOKENS}
            matched = any(
                re.search(rf"(?:^|_){re.escape(st)}(?:_|$)", kname)
                for st in cand_exact_stems
            ) or bool(kwords & cand_word_tokens)
            if not matched:
                unmapped_hot.append({"kernel": kname, "share_pct": share, "raw_sample": ks.get("raw_sample", "")})

    return {
        "zero_orphan_ok": not uncovered_kernels and not uncovered_int_kernels,
        "total_kernel_files": len(all_kernel_files),
        "covered_kernel_files": len(all_kernel_files) - len(uncovered_kernels),
        "uncovered_kernel_files": uncovered_kernels,
        "integration_kernel_files": int_kernel_files,
        "uncovered_integration_kernels": uncovered_int_kernels,
        "exempt_helper_files": exempt_helpers,
        "external_kernel_call_sites_count": len(ext_call_sites),
        "external_kernel_call_sites_sample": ext_call_sites[:12],
        "unmapped_trace_hot_kernels": unmapped_hot,
    }


def _target_axes(entry: dict[str, Any]) -> set[str]:
    """Classify a 3D target into its exact parallel axis set using id + bench_op (never free-text notes)."""
    key = f"{entry.get('id') or ''} {entry.get('bench_op') or ''}".lower()
    if any(k in key for k in ("fsdp2", "fp8_allgather", "fp8_all_gather")):
        return {"fsdp2"}
    if any(k in key for k in ("ple_sp", "sp_allgather", "seq_parallel")):
        return {"sp"}
    if any(k in key for k in ("cp_ring", "context_parallel", "ring_attn")):
        return {"cp"}
    if "ep_tree" in key:
        return {"ep", "hier_ep"}  # Shared EP tree comm base serves both single-node and multi-node EP
    if any(k in key for k in ("ep_hier", "hier_nvlink")):
        return {"hier_ep"}
    if any(k in key for k in ("ep_all2all", "ep_dispatch", "ep_down_combine", "ep_combine")):
        return {"ep"}
    if any(k in key for k in ("dist_p2p", "symm_p2p")):
        return {"tp", "ep", "hier_ep"}  # Shared P2P comm transport imported by TP and EP tree/all2all kernels
    if any(k in key for k in ("tp_tree", "tp_ar", "tp_gemm_rs")):
        return {"tp"}
    return set()


def _target_matches_axis(entry: dict[str, Any], axes: set[str]) -> bool:
    norm = {"fsdp2" if a == "fsdp" else ("hier_ep" if a == "multinode_ep" else a) for a in axes}
    return bool(_target_axes(entry) & norm)


def _slice_scope_model(
    plan: dict[str, Any],
    all_cands: list[dict[str, Any]],
    models: list[str] | None,
) -> tuple[list[dict[str, Any]], list[str], str]:
    """Trigger B: Model -> Base_2D || active Base_3D -> climb Fused_2D -> climb Fused_3D (fail-closed)."""
    req = {_normalize_model_id(m) for m in (models or []) if m.strip()}
    if not req:
        raise ValueError("--models is required when --scope model")
    pspecs = plan.get("parallel_specs") or {}
    req_active_axes: set[str] = set()
    for rm in req:
        act = (pspecs.get(rm) or {}).get("active_axes") or (pspecs.get(rm) or {})
        if int(act.get("tp", 1)) > 1:
            req_active_axes.add("tp")
        if int(act.get("ep", 1)) > 1:
            req_active_axes.add("ep")
            if int(act.get("nnodes", 1)) > 1:
                req_active_axes.add("hier_ep")
        if int(act.get("fsdp", 1)) > 1:
            req_active_axes.add("fsdp2")
        if int(act.get("sp", 1)) > 1:
            req_active_axes.add("sp")
        if int(act.get("cp", 1)) > 1:
            req_active_axes.add("cp")

    warnings: list[str] = []
    if not req_active_axes:
        warnings.append(f"No active parallel axes found in configs for {sorted(req)}; 3D targets blocked (fail-closed).")

    base_2d_sel, base_3d_sel = [], []
    for c in all_cands:
        st = c.get("layer_stage")
        if st not in ("base_2d", "base_3d"):
            continue
        if not ({_normalize_model_id(m) for m in (c.get("models") or [])} & req):
            continue
        if st == "base_2d":
            act = "verify_new_shapes_only" if (int(c.get("phase", 1)) == 1 and int(c.get("fan_in", 0)) >= 2) else "optimize_new"
            base_2d_sel.append({**c, "trigger_action": act})
        elif _target_axes(c) & req_active_axes:
            base_3d_sel.append({**c, "trigger_action": "optimize_for_model_axes"})

    base_2d_ids = {str(c["id"]) for c in base_2d_sel}
    base_3d_ids = {str(c["id"]) for c in base_3d_sel}

    fused_2d_sel = []
    for c in all_cands:
        if c.get("layer_stage") != "fused_2d" or not ({_normalize_model_id(m) for m in (c.get("models") or [])} & req):
            continue
        deps = [d for d in (c.get("depends_targets") or []) if d in base_2d_ids]
        if (c.get("depends_targets") or []) and not deps:
            continue
        fused_2d_sel.append({**c, "depends_targets": deps, "trigger_action": "optimize_new"})
    fused_2d_ids = {str(c["id"]) for c in fused_2d_sel}

    upstream_ids = base_2d_ids | base_3d_ids | fused_2d_ids
    fused_3d_sel = []
    for c in all_cands:
        if c.get("layer_stage") != "fused_3d" or not ({_normalize_model_id(m) for m in (c.get("models") or [])} & req):
            continue
        if not (_target_axes(c) & req_active_axes):
            continue
        deps = [d for d in (c.get("depends_targets") or []) if d in upstream_ids]
        if (c.get("depends_targets") or []) and not deps:
            continue
        fused_3d_sel.append({**c, "depends_targets": deps, "trigger_action": "optimize_for_model_axes"})

    sel_by_id = {str(c["id"]): c for c in (base_2d_sel + base_3d_sel + fused_2d_sel + fused_3d_sel)}
    selected = [sel_by_id[str(c["id"])] for c in all_cands if str(c["id"]) in sel_by_id]
    rationale = (
        f"Trigger B (new model {sorted(req)}): Model -> Base_2D({len(base_2d_sel)}) || Base_3D({len(base_3d_sel)}) "
        f"-> climb Fused_2D({len(fused_2d_sel)}) -> climb Fused_3D({len(fused_3d_sel)}) (0 dangling deps)"
    )
    return selected, warnings, rationale


def _slice_scope_parallel(
    all_cands: list[dict[str, Any]],
    by_id: dict[str, dict[str, Any]],
    axis: list[str] | None,
    models: list[str] | None,
) -> tuple[list[dict[str, Any]], list[str], str]:
    """Trigger C: select only matching active P4/P5 3D targets + read-only boundary 2D refs."""
    axes = {a.strip().lower() for a in (axis or []) if a.strip()}
    if not axes:
        raise ValueError("--axis is required when --scope parallel")
    req_models = {_normalize_model_id(m) for m in (models or []) if m.strip()}
    selected: list[dict[str, Any]] = []
    refs: set[str] = set()
    for c in all_cands:
        if c.get("layer_stage") not in ("base_3d", "fused_3d") or not _target_matches_axis(c, axes):
            continue
        if req_models:
            c_models = {_normalize_model_id(m) for m in (c.get("models") or [])}
            if c_models and not (c_models & req_models):
                continue
        selected.append({**c, "trigger_action": "optimize_parallel_axis"})
        for dep in c.get("depends_targets") or []:
            if dep in by_id and by_id[dep].get("layer_stage") in ("base_2d", "fused_2d"):
                refs.add(dep)
    rationale = f"Trigger C (new parallel axis {sorted(axes)}): only matching P4/P5 3D targets; unrelated 2D skipped, boundary 2D listed as read-only refs"
    return selected, sorted(refs), rationale


def _slice_scope_diff(
    plan: dict[str, Any],
    all_cands: list[dict[str, Any]],
    changed_files: list[str] | None,
) -> tuple[list[dict[str, Any]], list[str], str]:
    """Trigger D: Live AST impact + controlled 1-hop integration seed + forward DAG cascade."""
    norm_changed = [f.replace("\\", "/").lstrip("./") for f in (changed_files or []) if f.strip()]
    if not norm_changed:
        raise ValueError("--changed-files is required when --scope diff")
    impacted_files = compute_live_impact_files(
        plan["repo_root"], norm_changed, package=plan.get("package"), explicit_hubs_raw=plan.get("explicit_hubs")
    )
    changed_set = set(norm_changed)
    impl_imp_set = {
        f for f in impacted_files
        if (f in changed_set) or ("/kernels/" in f) or (Path(f).stem in _SHARED_COMM_BRIDGE_STEMS) or f.endswith(("/moe_streams.py", "/ple.py"))
    }
    direct_hits = [c for c in all_cands if {str(f).replace("\\", "/").lstrip("./") for f in (c.get("files") or [])} & changed_set]
    direct_3d_only = bool(direct_hits and all(c.get("layer_stage") in ("base_3d", "fused_3d") for c in direct_hits))

    seed_ids: set[str] = set()
    for c in all_cands:
        c_files = {str(f).replace("\\", "/").lstrip("./") for f in (c.get("files") or [])}
        if not (c_files & impl_imp_set):
            continue
        st = c.get("layer_stage")
        if (st == "base_3d" and not (c_files & changed_set)) or (direct_3d_only and st in ("base_2d", "fused_2d")):
            continue
        seed_ids.add(str(c["id"]))

    if not seed_ids and any("/integrations/" in cf for cf in changed_set):
        try:
            pkg_dir, pkg_name = _detect_package_root(Path(plan["repo_root"]), plan.get("package"))
            g = _build_package_import_graph(Path(plan["repo_root"]), pkg_dir, pkg_name)
            direct_imp_files = {
                g["mod_to_rel"][tgt]
                for cf in changed_set if (mod := g["rel_to_mod"].get(cf))
                for tgt in g["fwd"].get(mod, ()) if tgt in g["mod_to_rel"]
            }
            for c in all_cands:
                c_files = {str(f).replace("\\", "/").lstrip("./") for f in (c.get("files") or [])}
                if (c_files & direct_imp_files) and (c.get("source_kind") == "model_exclusive" or c.get("category") == "comm_3d"):
                    seed_ids.add(str(c["id"]))
        except FileNotFoundError:
            pass

    rev_deps: dict[str, set[str]] = defaultdict(set)
    for c in all_cands:
        for dep in c.get("depends_targets") or []:
            rev_deps[str(dep)].add(str(c["id"]))
    closure: set[str] = set(seed_ids)
    q: deque[str] = deque(seed_ids)
    while q:
        for nxt in rev_deps.get(q.popleft(), ()):
            if nxt not in closure:
                closure.add(nxt)
                q.append(nxt)
    selected = [
        {**c, "trigger_action": "reopen_changed" if str(c["id"]) in seed_ids else "reopen_downstream_cascade"}
        for c in all_cands if str(c["id"]) in closure
    ]
    rationale = f"Trigger D (diff {norm_changed}): Live AST impact + forward DAG cascade (base_2d -> fused_2d -> fused_3d)"
    return selected, impacted_files, rationale


def slice_plan_by_scope(
    plan: dict[str, Any],
    *,
    scope: str = "arch",
    models: list[str] | None = None,
    axis: list[str] | None = None,
    changed_files: list[str] | None = None,
) -> dict[str, Any]:
    """Deterministically slice a full plan for triggers A(arch) / B(model) / C(parallel) / D(diff)."""
    scope_norm = str(scope or "arch").strip().lower()
    if scope_norm not in ("arch", "model", "parallel", "diff"):
        raise ValueError(f"Unsupported scope={scope!r}; expected arch|model|parallel|diff")

    all_cands = list(plan.get("candidates_ordered") or [])
    by_id = {str(c["id"]): c for c in all_cands}
    boundary_2d_refs: list[str] = []
    impacted_files: list[str] = []
    warnings_list: list[str] = []

    if scope_norm == "arch":
        selected = [{**c, "trigger_action": "optimize_full"} for c in all_cands]
        rationale = "Trigger A (new architecture): full 4-tier DAG (base_2d || base_3d -> fused_2d -> fused_3d)"
    elif scope_norm == "model":
        selected, warnings_list, rationale = _slice_scope_model(plan, all_cands, models)
    elif scope_norm == "parallel":
        selected, boundary_2d_refs, rationale = _slice_scope_parallel(all_cands, by_id, axis, models)
    else:
        selected, impacted_files, rationale = _slice_scope_diff(plan, all_cands, changed_files)

    sel_ids = [str(c["id"]) for c in selected]
    sel_set = set(sel_ids)
    skipped_ids = [str(c["id"]) for c in all_cands if str(c["id"]) not in sel_set]

    ext_dep_refs: set[str] = set()
    if scope_norm != "arch":
        pruned: list[dict[str, Any]] = []
        for c in selected:
            orig_deps = list(c.get("depends_targets") or [])
            in_deps = [d for d in orig_deps if d in sel_set]
            ext_dep_refs.update(d for d in orig_deps if d not in sel_set)
            pruned.append({**c, "depends_targets": in_deps})
        # Recompute dynamic unblocks_count on the sliced subgraph and sort by critical path
        sub_rev: dict[str, set[str]] = defaultdict(set)
        for c in pruned:
            cid = str(c["id"])
            for d in c.get("depends_targets") or []:
                sub_rev[str(d)].add(cid)
        for c in pruned:
            vis: set[str] = set()
            dq: deque[str] = deque(sub_rev.get(str(c["id"]), ()))
            while dq:
                nxt = dq.popleft()
                if nxt not in vis:
                    vis.add(nxt)
                    dq.extend(sub_rev.get(nxt, ()))
            c["unblocks_count"] = len(vis)
        pruned.sort(
            key=lambda x: (
                int(x.get("phase", 1)),
                -int(x.get("unblocks_count", 0)),
                -float(x.get("est_total_saved_us", 0.0) or 0.0),
                _PRIO_RANK.get(str(x.get("priority", "P1")), 1),
                -int(x.get("fan_in", 0)),
                str(x.get("id")),
            )
        )
        selected = pruned
        sel_ids = [str(c["id"]) for c in selected]

    out = dict(plan)
    out["candidates_ordered"] = selected
    out["scope_selection"] = {
        "scope": scope_norm,
        "models": sorted({_normalize_model_id(m) for m in (models or []) if m.strip()}),
        "axis": sorted({a.strip().lower() for a in (axis or []) if a.strip()}),
        "changed_files": [f.replace("\\", "/").lstrip("./") for f in (changed_files or []) if f.strip()],
        "selected_count": len(sel_ids),
        "skipped_count": len(skipped_ids),
        "selected_target_ids": sel_ids,
        "skipped_target_ids": skipped_ids,
        "boundary_2d_refs": boundary_2d_refs,
        "external_depends_refs": sorted(ext_dep_refs),
        "impacted_files": impacted_files,
        "warnings": warnings_list,
        "rationale": rationale,
    }
    return out


def emit_config_from_plan(
    plan: dict[str, Any],
    *,
    window_tag: str,
    gpu: str,
    plan_path: str = "./sol_opt_runs/plan.json",
) -> str:
    """Emit a pure-JSON v3 campaign config from a computed plan (zero silent truncation)."""
    files_by_id: dict[str, list[str]] = {}
    for sec in ("shared_modules", "model_exclusive", "fusion_candidates"):
        for item in plan.get(sec) or []:
            if isinstance(item, dict) and item.get("id"):
                files_by_id[str(item["id"])] = list(item.get("files") or [])

    # Map each 3D target -> coupled upstream 2D files so `reopen-affected` triggers reliably
    coupled_files_by_3d: dict[str, set[str]] = {}
    for cp in plan.get("couplings_2d_to_3d") or []:
        f2 = str(cp.get("from_2d") or "")
        t3 = str(cp.get("to_3d") or "")
        if f2 and t3:
            coupled_files_by_3d.setdefault(t3, set()).update(files_by_id.get(f2, []))

    targets_2d: list[dict[str, Any]] = []
    targets_3d: list[dict[str, Any]] = []
    owned_2d: set[str] = set()
    owned_3d: set[str] = set()
    first_3d_op = "ep_all2all"

    for c in plan.get("candidates_ordered", []):
        dep_files = set(c.get("files") or [])
        is3 = c.get("category") == "comm_3d"
        if is3:
            dep_files.update(coupled_files_by_3d.get(str(c["id"]), set()))
            # Also inherit coupled 2D files via source_ops for 3D fusion candidates
            for src_id in c.get("source_ops") or []:
                dep_files.update(coupled_files_by_3d.get(str(src_id), set()))
            owned_3d.update(c.get("files") or [])
            if c.get("bench_op"):
                first_3d_op = str(c["bench_op"])
        else:
            owned_2d.update(c.get("files") or [])

        pair_share = c.get("pair_share_pct")
        if pair_share is not None and float(pair_share) > 0.0:
            e2e_share = round(max(0.01, min(0.50, float(pair_share) / 100.0)), 3)
        else:
            e2e_share = round(max(0.05, min(0.35, 0.05 * max(1, int(c.get("fan_in", 1))))), 3)
        t: dict[str, Any] = {
            "id": c["id"],
            "name": c["name"],
            "phase": int(c.get("phase", 4 if is3 else 1)),
            "depends_targets": list(c.get("depends_targets") or []),
            "category": c["category"],
            "precision": str(c.get("precision") or "bf16").lower(),
            "track": str(c.get("track") or "forward_0ulp"),
            "l2_regime": str(c.get("l2_regime") or "cold_l2").lower(),
            "small_m_latency": bool(c.get("small_m_latency", False)),
            "layer": c.get("layer", "shared_base"),
            "base_class": c.get("base_class", "shared"),
            "priority": c.get("priority", "P1"),
            "e2e_share": e2e_share,
            "budget_accept_rounds": 6 if c.get("priority") == "P0" else 4,
            "depends_files": sorted(dep_files),
        }
        for opt_k in ("fusion_state", "fusion_wave", "selection_tier", "oss_role", "direction", "recommended_placement", "est_total_saved_us"):
            if c.get(opt_k) is not None:
                t[opt_k] = c[opt_k]
        if is3:
            t["comm_mode"] = "ce_sharp"
            targets_3d.append(t)
        else:
            targets_2d.append(t)

    # Guarantee disjoint owned_files between 2D and 3D windows when forbid_cross_window_overlap=True
    owned_2d -= owned_3d
    windows: list[dict[str, Any]] = []
    if targets_2d:
        windows.append(
            {
                "tag": f"{window_tag}_2d",
                "gpus": [gpu],
                "require_unfused_accounting": True,
                "sota_required": True,
                "sota_require_provenance": True,
                "require_benchmark_receipt": True,
                "require_strict_hygiene": True,
                "owned_files": sorted(owned_2d),
                "forbidden_files": sorted(owned_3d),
                "targets": targets_2d,
            }
        )
    if targets_3d:
        w3d: dict[str, Any] = {
            "tag": f"{window_tag}_3d",
            "gpus": [gpu],
            "require_unfused_accounting": True,
            "sota_required": True,
            "sota_require_provenance": True,
            "require_benchmark_receipt": True,
            "require_strict_hygiene": True,
            "owned_files": sorted(owned_3d),
            "forbidden_files": sorted(owned_2d),
            "targets": targets_3d,
        }
        if targets_2d:
            w3d["depends_windows"] = [f"{window_tag}_2d"]
        windows.append(w3d)

    doc = {
        "schema_version": 3,
        "project": {
            "name": plan.get("package", "invariant_kernel"),
            "real_data_manifest": "./sol_opt_runs/real_data_manifest.json",
            "forbid_cross_window_overlap": True,
        },
        "paths": {
            "runs_dir": "./sol_opt_runs",
            "plan_path": plan_path,
            "dead_ends_file": "./sol_opt_runs/dead_ends.jsonl",
            "board_json": "./sol_opt_runs/board.json",
            "board_html": "./sol_opt_runs/board_live.html",
        },
        "windows": windows,
        "gates": {
            "L0_STATIC": {"cmd": "pytest --contract -q", "required_for_s3": True},
            "L1_OP_2D": {
                "cmd": "python -m tools.kernel_benchmark campaign --help",
                "required_for_s3": bool(targets_2d),
            },
            "L2_OP_3D": {
                "cmd": f"python -m tools.kernel_benchmark_3d --op {first_3d_op} --gpu {gpu} --validate-only",
                "required_for_s3": bool(targets_3d),
            },
        },
    }
    return json.dumps(doc, indent=2) + "\n"
