# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Coverage auditing (0-orphan + Trace), 4-scope A/B/C/D slicing, and v3 config emission."""
from __future__ import annotations

import json
import re
from collections import defaultdict, deque
import os
from pathlib import Path
import subprocess
from typing import Any

from tools.kernel_sol_opt.fusion_plan.fusion_mine import _BARRIER_KERNEL_RE
from tools.kernel_sol_opt.topology.graph import (
    DEFAULT_SHARED_ROOTS,
    GENERIC_OP_TOKENS,
    _PRIO_RANK,
    _build_package_import_graph,
    _detect_package_root,
    _normalize_model_id,
    compute_live_impact_files,
)
from tools.kernel_sol_opt.fusion_plan.parallel import classify_parallel_axes
from tools.kernel_sol_opt.sol import load_gpu_specs, resolve_gpu_spec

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
            if len(stem) >= 4 and stem not in GENERIC_OP_TOKENS:
                cand_exact_stems.add(stem)
                # Also match hyphen/underscore-stripped compound op stems (e.g. rmsnorm vs rms_norm)
                compact = stem.replace("_", "")
                if len(compact) >= 5 and compact not in GENERIC_OP_TOKENS:
                    cand_word_tokens.add(compact)

    sroots = shared_roots or set(DEFAULT_SHARED_ROOTS)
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
            kwords = {p for p in re.split(r"[^a-z0-9]+", kname) if len(p) >= 5 and p not in GENERIC_OP_TOKENS}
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
    return classify_parallel_axes(f"{entry.get('id') or ''} {entry.get('bench_op') or ''}")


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
    direction: str | None = None,
    precision: str | None = None,
    force_opt: list[str] | None = None,
) -> dict[str, Any]:
    """Deterministically slice a full plan for triggers A(arch) / B(model) / C(parallel) / D(diff) + optional overrides."""
    scope_norm = str(scope or "arch").strip().lower()
    if scope_norm not in ("arch", "model", "parallel", "diff"):
        raise ValueError(f"Unsupported scope={scope!r}; expected arch|model|parallel|diff")
    dir_norm = str(direction or "both").strip().lower()
    if dir_norm not in ("both", "fwd", "bwd"):
        raise ValueError(f"Unsupported direction={direction!r}; expected both|fwd|bwd")
    prec_norm = str(precision or "all").strip().lower()
    if prec_norm not in ("all", "bf16", "fp8", "mxfp8", "fp4", "nvfp4"):
        raise ValueError(f"Unsupported precision={precision!r}; expected all|bf16|fp8|mxfp8|fp4|nvfp4")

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

    if dir_norm != "both":
        selected = [
            c for c in selected
            if str(c.get("direction") or ("bwd" if str(c.get("track") or "") == "backward_tol" else "fwd")).lower() == dir_norm
        ]
    if prec_norm != "all":
        want_precs = {"fp8", "mxfp8"} if prec_norm in ("fp8", "mxfp8") else ({"fp4", "nvfp4"} if prec_norm in ("fp4", "nvfp4") else {prec_norm})
        selected = [
            c for c in selected
            if str(c.get("precision") or "bf16").lower() in want_precs
        ]

    force_tokens = [x.strip() for x in (force_opt or []) if str(x).strip()]
    if force_tokens:
        force_all_base = "all_base" in force_tokens
        explicit_ids = [t for t in force_tokens if t != "all_base"]
        unknown_ids = sorted(t for t in explicit_ids if t not in by_id)
        if unknown_ids:
            raise ValueError(f"Unknown --force-opt target id(s): {unknown_ids}")
        explicit_set = set(explicit_ids)
        sel_map = {str(c["id"]): dict(c) for c in selected}
        for cid, entry in list(sel_map.items()):
            if cid in explicit_set or (force_all_base and entry.get("layer_stage") in ("base_2d", "base_3d")):
                entry["trigger_action"] = "force_optimize"
                if str(entry.get("status") or "").lower() == "skip":
                    entry["status"] = "candidate"
                sel_map[cid] = entry
        for cid in explicit_ids:
            if cid not in sel_map:
                entry = dict(by_id[cid])
                entry["trigger_action"] = "force_optimize"
                if str(entry.get("status") or "").lower() == "skip":
                    entry["status"] = "candidate"
                sel_map[cid] = entry
        selected = [sel_map[str(c["id"])] for c in all_cands if str(c["id"]) in sel_map]

    sel_ids = [str(c["id"]) for c in selected]
    sel_set = set(sel_ids)
    skipped_ids = [str(c["id"]) for c in all_cands if str(c["id"]) not in sel_set]

    ext_dep_refs: set[str] = set()
    if scope_norm != "arch" or dir_norm != "both" or prec_norm != "all" or force_tokens:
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
        "force_opt": force_tokens,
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


def is_candidate_emittable(c: dict[str, Any]) -> bool:
    """Return False for skipped or target-GPU arch-incompatible candidates (fail-closed SM90/SM100 gate)."""
    if str(c.get("status") or "").lower() == "skip":
        return False
    suit = c.get("gpu_suitability")
    if isinstance(suit, dict) and suit.get("arch_compatible") is False:
        return False
    return True


def candidate_owned_files(c: dict[str, Any]) -> list[str]:
    """Return exact file-level write scope for a candidate (includes planned recommended_file for new kernels)."""
    files = {str(f) for f in (c.get("files") or []) if str(f).strip()}
    rec_file = str(c.get("recommended_file") or "").strip()
    if rec_file.endswith(".py"):
        files.add(rec_file)
    return sorted(files)


TARGET_OPTIONAL_KEYS: tuple[str, ...] = (
    "trigger_action",
    "fusion_state",
    "fusion_wave",
    "selection_tier",
    "oss_role",
    "direction",
    "recommended_placement",
    "recommended_file",
    "est_total_saved_us",
)


def plan_candidate_to_target_cfg(
    c: dict[str, Any],
    *,
    depends_files: list[str],
    depends_targets: list[str] | None = None,
) -> dict[str, Any]:
    """Single-source mapper from plan candidate dict -> sol_opt.json target dict (shared by emit_config & sync-plan)."""
    is3 = str(c.get("category") or "single_2d") == "comm_3d"
    pair_share = c.get("pair_share_pct")
    if pair_share is not None and float(pair_share) > 0.0:
        e2e_share = round(max(0.01, min(0.50, float(pair_share) / 100.0)), 3)
    else:
        e2e_share = round(max(0.05, min(0.35, 0.05 * max(1, int(c.get("fan_in", 1))))), 3)
    direction = str(c.get("direction") or ("bwd" if str(c.get("track") or "") == "backward_tol" else "fwd")).lower()
    track = "backward_tol" if direction == "bwd" else str(c.get("track") or "forward_0ulp")
    t: dict[str, Any] = {
        "id": str(c["id"]),
        "name": str(c.get("name") or c["id"]),
        "phase": int(c.get("phase") or (4 if is3 else 1)),
        "depends_targets": list(depends_targets if depends_targets is not None else (c.get("depends_targets") or [])),
        "category": str(c.get("category") or "onchip_coupled"),
        "precision": str(c.get("precision") or "bf16").lower(),
        "track": track,
        "l2_regime": str(c.get("l2_regime") or "cold_l2").lower(),
        "small_m_latency": bool(c.get("small_m_latency", False)),
        "layer": str(c.get("layer") or "shared_base").lower(),
        "base_class": str(c.get("base_class") or "shared").lower(),
        "priority": str(c.get("priority") or "P1").upper(),
        "e2e_share": e2e_share,
        "budget_accept_rounds": 6 if str(c.get("priority") or "").upper() == "P0" else 4,
        "depends_files": sorted(set(depends_files)),
    }
    for opt_k in TARGET_OPTIONAL_KEYS:
        if c.get(opt_k) is not None:
            t[opt_k] = c[opt_k]
    t.setdefault("trigger_action", "optimize_full")
    t["direction"] = direction
    if is3:
        t["comm_mode"] = "ce_sharp"
    return t


def _resolve_git_head_ref(repo_root: Path) -> str:
    try:
        r = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    except OSError:
        pass
    return "main"


def _pick_2d_campaign_toml(repo_root: Path, plan: dict[str, Any]) -> str:
    camp_dir = repo_root / "tools" / "kernel_benchmark" / "campaigns"
    preferred: list[str] = []
    sel = plan.get("scope_selection") if isinstance(plan.get("scope_selection"), dict) else {}
    for m in sel.get("models") or []:
        preferred.append(str(m))
    raw_models = plan.get("models")
    model_names = (
        list(raw_models.keys())
        if isinstance(raw_models, dict)
        else [str(m.get("id") if isinstance(m, dict) else m) for m in (raw_models or []) if m]
    )
    for m in model_names:
        if str(m) not in preferred:
            preferred.append(str(m))
    for m in preferred:
        cand = camp_dir / f"{m}.toml"
        if cand.is_file():
            return f"tools/kernel_benchmark/campaigns/{m}.toml"
    if camp_dir.is_dir():
        for p in sorted(camp_dir.glob("*.toml")):
            return f"tools/kernel_benchmark/campaigns/{p.name}"
    return "tools/kernel_benchmark/campaigns/gemma4.toml"


def _rel_cfg_path(base_dir: Path, target: Path) -> str:
    try:
        rel = os.path.relpath(str(target), str(base_dir)).replace("\\", "/")
    except ValueError:
        return str(target)
    if rel in (".", "..") or rel.startswith(("./", "../")):
        return rel
    return f"./{rel}"


def emit_config_from_plan(
    plan: dict[str, Any],
    *,
    window_tag: str,
    gpu: str,
    plan_path: str = "./sol_opt_runs/plan.json",
    config_out_path: str | Path | None = None,
    base_ref: str | None = None,
) -> str:
    """Emit a pure-JSON v3 campaign config from a computed plan (zero silent truncation; skips arch-incompatible targets)."""
    raw_gpu = str(gpu or plan.get("gpu") or "b200").strip()
    gpu, _ = resolve_gpu_spec(raw_gpu, (load_gpu_specs().get("gpus") or {}))
    repo_root_raw = str(plan.get("repo_root") or ".").strip()
    repo_root = Path(repo_root_raw).resolve()
    cfg_dir = Path(config_out_path).resolve().parent if config_out_path else repo_root
    worktree_str = _rel_cfg_path(cfg_dir, repo_root)
    resolved_base_ref = str(base_ref).strip() if base_ref else _resolve_git_head_ref(repo_root)

    # Keep runs_dir co-located with config_out_path (unless emitted directly at repo_root) so isolated
    # temp/subdir experiments never write back into the main repo's sol_opt_runs/.
    if config_out_path is not None:
        runs_root = (repo_root / "sol_opt_runs") if cfg_dir == repo_root else cfg_dir
        runs_dir_str = _rel_cfg_path(cfg_dir, runs_root)
        pfx = "." if runs_dir_str == "." else runs_dir_str.rstrip("/")
        manifest_str = f"{pfx}/real_data_manifest.json"
        dead_ends_str = f"{pfx}/dead_ends.jsonl"
        board_json_str = f"{pfx}/board.json"
        board_html_str = f"{pfx}/board_live.html"
        plan_p_obj = Path(plan_path)
        plan_path_str = _rel_cfg_path(cfg_dir, plan_p_obj.resolve()) if plan_p_obj.is_absolute() else (
            f"{pfx}/plan.json" if plan_path == "./sol_opt_runs/plan.json" else plan_path
        )
    else:
        runs_dir_str = "./sol_opt_runs"
        manifest_str = "./sol_opt_runs/real_data_manifest.json"
        dead_ends_str = "./sol_opt_runs/dead_ends.jsonl"
        board_json_str = "./sol_opt_runs/board.json"
        board_html_str = "./sol_opt_runs/board_live.html"
        plan_path_str = plan_path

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

    emittable = [c for c in (plan.get("candidates_ordered") or []) if is_candidate_emittable(c)]
    emittable_ids = {str(c["id"]) for c in emittable}

    targets_2d: list[dict[str, Any]] = []
    targets_3d: list[dict[str, Any]] = []
    owned_2d: set[str] = set()
    owned_3d: set[str] = set()
    first_3d_op = "ep_all2all"

    for c in emittable:
        c_owned = candidate_owned_files(c)
        dep_files = set(c_owned)
        is3 = c.get("category") == "comm_3d"
        if is3:
            dep_files.update(coupled_files_by_3d.get(str(c["id"]), set()))
            # Also inherit coupled 2D files via source_ops for 3D fusion candidates
            for src_id in c.get("source_ops") or []:
                dep_files.update(coupled_files_by_3d.get(str(src_id), set()))
            owned_3d.update(c_owned)
            if c.get("bench_op"):
                first_3d_op = str(c["bench_op"])
        else:
            owned_2d.update(c_owned)

        clean_deps = [str(d) for d in (c.get("depends_targets") or []) if str(d) in emittable_ids]
        t = plan_candidate_to_target_cfg(c, depends_files=sorted(dep_files), depends_targets=clean_deps)
        if is3:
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
                "worktree": worktree_str,
                "required_s3_gates": ["L0_STATIC", "L1_OP_2D"],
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
            "worktree": worktree_str,
            "required_s3_gates": ["L0_STATIC", "L2_OP_3D"],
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

    camp_toml = _pick_2d_campaign_toml(repo_root, plan)
    doc = {
        "schema_version": 3,
        "project": {
            "name": plan.get("package", "invariant_kernel"),
            "base_ref": resolved_base_ref,
            "real_data_manifest": manifest_str,
            "forbid_cross_window_overlap": True,
        },
        "paths": {
            "runs_dir": runs_dir_str,
            "plan_path": plan_path_str,
            "dead_ends_file": dead_ends_str,
            "board_json": board_json_str,
            "board_html": board_html_str,
        },
        "windows": windows,
        "gates": {
            "L0_STATIC": {"cmd": "pytest --contract -q", "required_for_s3": True},
            "L1_OP_2D": {
                "cmd": f"python -m tools.kernel_benchmark campaign --config {camp_toml} --dry-run",
                "required_for_s3": bool(targets_2d),
            },
            "L2_OP_3D": {
                "cmd": f"python -m tools.kernel_sol_opt.auto_opt.comm_3d --op {first_3d_op} --gpu {gpu} --validate-only",
                "required_for_s3": bool(targets_3d),
            },
        },
    }
    return json.dumps(doc, indent=2) + "\n"
