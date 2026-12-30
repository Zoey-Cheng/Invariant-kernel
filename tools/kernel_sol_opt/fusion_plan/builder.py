# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Top-level dependency plan assembly enforcing strict 4-tier DAG monotonicity."""
from __future__ import annotations

import fnmatch
import re
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from tools.kernel_sol_opt.config import load_structured
from tools.kernel_sol_opt.fusion_plan.fusion_mine import (
    _EXISTING_2D_FUSED_RE,
    _NON_FUSED_HELPER_RE,
    discover_existing_fused_kernels,
    discover_fp8_all_gather_models,
    mine_static_fusion_candidates,
    mine_trace_fusion_candidates,
)
from tools.kernel_sol_opt.topology.graph import (
    DEFAULT_SHARED_ROOTS,
    GENERIC_OP_TOKENS,
    _PRIO_RANK,
    _auto_discover_models,
    _build_package_import_graph,
    _classify_relpath,
    _detect_package_root,
    _file_uses_distributed_comm,
    _infer_models_from_name,
    _walk_py_files,
)
from tools.kernel_sol_opt.fusion_plan.parallel import (
    _discover_comm_boundary_map,
    _discover_model_parallel_specs,
    classify_parallel_axes,
    derive_parallel_3d_candidates,
)
from tools.kernel_sol_opt.fusion_plan.scope import (
    _target_axes,
    audit_kernel_coverage,
)
from tools.kernel_sol_opt.sol import (
    gpu_arch_family,
    gpu_ridge_point,
    load_gpu_specs,
    resolve_gpu_spec,
)


def _is_pure_bwd_files(files: list[str]) -> bool:
    """Return True only when every file in the target is a pure backward kernel."""
    if not files:
        return False
    return all(bool(re.search(r"(?:_bwd|_backward)(?:$|_)", Path(f).stem.lower())) for f in files)


def _infer_precision_from_files(files: list[str], fallback: str = "bf16") -> str:
    blob = " ".join(str(f).lower() for f in files)
    if "nvfp4" in blob or "fp4" in blob:
        return "nvfp4"
    if "mxfp8" in blob or "fp8" in blob:
        return "fp8"
    return fallback


def evaluate_gpu_precision_suitability(
    entry: dict[str, Any],
    gpu_key: str,
    gpu_spec: dict[str, Any] | None,
) -> dict[str, Any]:
    """Offline CPU target-GPU x precision suitability check (Section 3.2 step ③, 0 GPU required)."""
    prec = str(entry.get("precision") or "bf16").lower()
    min_arch = str(entry.get("min_arch") or "sm90").lower()
    if not isinstance(gpu_spec, dict):
        return {
            "gpu": gpu_key,
            "arch_family": "unknown",
            "has_tmem": False,
            "min_arch": min_arch,
            "arch_compatible": False,
            "precision": prec,
            "ridge_point_flops_per_byte": None,
            "note": f"unknown GPU spec '{gpu_key}'; fail-closed arch_compatible=False",
        }
    arch_fam = gpu_arch_family(gpu_spec)
    has_tmem = arch_fam == "sm100"
    arch_rank = {"sm90": 90, "sm100": 100}
    arch_ok = arch_rank.get(arch_fam, 90) >= arch_rank.get(min_arch, 90)
    if prec in ("fp4", "nvfp4") and not has_tmem:
        arch_ok = False
    try:
        ridge = round(gpu_ridge_point(gpu_spec, prec, practical=True), 1)
    except ValueError:
        ridge = None
        arch_ok = False
    if not arch_ok:
        note = f"requires {min_arch}/TMEM or unsupported precision '{prec}' on {gpu_key} ({arch_fam}); split or rewrite for SM90"
    elif prec in ("fp8", "mxfp8", "fp4", "nvfp4"):
        note = f"{gpu_key} ({arch_fam}) {prec} ridge={ridge} FLOPs/B (2x-4x higher compute/BW ratio favors Quant+Epilogue fusion)"
    else:
        note = f"{gpu_key} ({arch_fam}) {prec} ridge={ridge} FLOPs/B"
    return {
        "gpu": gpu_key,
        "arch_family": arch_fam,
        "has_tmem": has_tmem,
        "min_arch": min_arch,
        "arch_compatible": arch_ok,
        "precision": prec,
        "ridge_point_flops_per_byte": ridge,
        "note": note,
    }


# Conservative U2 whitelist: lightweight memory-bound ops locked as 0-ULP reference by default
# (keep bucket="base"/"models" for 0-orphan coverage; auto-promoted to shared if Trace share >= 2%).
_SMALL_REF_IDS: frozenset[str] = frozenset(
    {
        "common_fp8_quant",
        "common_rope_backward",
        "common_reductions",
        "excl_gemma4_rope",
    }
)


def compute_recommended_placement(
    entry: dict[str, Any],
    *,
    pkg_name: str,
    dep_files_by_id: dict[str, list[str]],
) -> tuple[str, str]:
    """Deterministic unified 4-rule placement for existing or newly proposed kernels."""
    files = list(entry.get("files") or [])
    if entry.get("reuse_kernel"):
        return str(entry["reuse_kernel"]), "reuse_existing_fused"
    if str(entry.get("fusion_state") or "") == "already_fused" or entry.get("source_kind") in ("shared_base", "model_exclusive"):
        if files:
            return files[0], "existing_in_place"

    # Collect upstream dependency kernel paths
    dep_paths: list[str] = []
    for d in entry.get("depends_targets") or []:
        dep_paths.extend(dep_files_by_id.get(str(d), []))
    all_paths = dep_paths or files

    # Rule 4: framework-bound integration comm kernels
    for p in files:
        if "/integrations/veomni/" in p and "all_gather" in p:
            return f"src/{pkg_name}/integrations/veomni/", "framework_bound_veomni"
        if "/integrations/vllm/" in p and any(k in p for k in ("symm_p2p", "copy_all_gather", "moe_streams")):
            return f"src/{pkg_name}/integrations/vllm/", "framework_bound_vllm"

    # Rule 3: single-model or depends on any model-exclusive kernel dir (acyclic: common must not import <model>)
    model_dirs: set[str] = set()
    common_submods: set[str] = set()
    has_gdn = False
    for p in all_paths:
        m_mod = re.search(r"/kernels/([^/]+)/", p)
        if not m_mod:
            continue
        top = m_mod.group(1)
        if top == "common":
            m_sub = re.search(r"/kernels/common/([^/]+)/", p)
            common_submods.add(m_sub.group(1) if m_sub else "_root")
        elif top == "gdn":
            has_gdn = True
        else:
            model_dirs.add(top)

    models = list(entry.get("models") or [])
    if len(models) == 1:
        md = next(iter(model_dirs)) if len(model_dirs) == 1 else models[0]
        return f"src/{pkg_name}/kernels/{md}/", "single_model_exclusive"
    if len(model_dirs) == 1 and models and all(m.startswith(next(iter(model_dirs))[:4]) or next(iter(model_dirs)) in m for m in models):
        md = next(iter(model_dirs))
        return f"src/{pkg_name}/kernels/{md}/", "model_family_exclusive"
    # Acyclic guard: never place targets with pure model-exclusive deps under common/ (common must not import <model>)
    if model_dirs and not common_submods and not has_gdn:
        if len(model_dirs) == 1:
            md = next(iter(model_dirs))
            return f"src/{pkg_name}/kernels/{md}/", "model_exclusive_dep"
        return f"src/{pkg_name}/kernels/{sorted(model_dirs)[0]}/", "model_exclusive_multi"

    # Rule 1: single dominant shared module (including its 2D/3D parallel fusions)
    if has_gdn and not common_submods:
        return f"src/{pkg_name}/kernels/gdn/", "single_module_gdn"
    non_root_submods = {s for s in common_submods if s != "_root"}
    if len(non_root_submods) == 1 and "_root" not in common_submods and not has_gdn:
        sm = next(iter(non_root_submods))
        return f"src/{pkg_name}/kernels/common/{sm}/", f"single_module_{sm}"

    # Rule 2: cross >=2 common modules with no single dominant owner
    return f"src/{pkg_name}/kernels/common/fused/", "cross_module_shared_fused"


def compute_recommended_file(entry: dict[str, Any], recommended_placement: str) -> str:
    """Deterministic file-level target path (keeps single common/fused/ dir while giving 2D/3D disjoint owned files)."""
    place = str(recommended_placement or "").strip()
    if place.endswith(".py"):
        return place
    if not place.endswith("/"):
        place = f"{place}/"
    raw_id = str(entry.get("id") or "kernel").lower()
    for pfx in ("auto_fuse2d_oss_", "auto_fuse2d_", "auto_fuse3d_", "trace_fuse3d_", "trace_fuse_", "trace_batch_", "agent_fuse3d_", "agent_fuse2d_", "agent_fuse_"):
        if raw_id.startswith(pfx):
            raw_id = raw_id[len(pfx):]
            break
    slug = re.sub(r"[^a-z0-9]+", "_", raw_id).strip("_")[:48] or "kernel"
    is3 = str(entry.get("category") or "") == "comm_3d" or str(entry.get("layer_stage") or "") == "fused_3d"
    dim_tag = "fused_3d" if is3 else "fused_2d"
    return f"{place}{dim_tag}_{slug}.py"


def _affected_models_for_modules(
    seed_mods: set[str],
    graph: dict[str, Any],
    models_map: dict[str, dict[str, Any]],
    model_aliases: dict[str, tuple[str, ...]],
) -> list[str]:
    """Reverse-BFS from kernel modules to affected models with hub & cross-model leak pruning."""
    rev: dict[str, set[str]] = graph["rev"]
    hubs: set[str] = graph["hubs"]
    visited: set[str] = set(seed_mods)
    q: deque[str] = deque(seed_mods)
    hits: set[str] = set()
    while q:
        cur = q.popleft()
        cur_models = _infer_models_from_name(cur, model_aliases)
        hits.update(cur_models)
        for caller in rev.get(cur, ()):
            if caller in visited or caller in hubs:
                continue
            if cur_models:
                caller_models = _infer_models_from_name(caller, model_aliases)
                if not caller_models or not (set(caller_models) & set(cur_models)):
                    continue
            visited.add(caller)
            q.append(caller)
    extra = {
        mid
        for mid, minfo in models_map.items()
        if any(parent_m in hits for parent_m in minfo.get("shared_family_with", []))
    }
    hits |= extra
    return [m for m in models_map if m in hits]


def _discover_shared_modules(
    root: Path,
    graph: dict[str, Any],
    models_map: dict[str, dict[str, Any]],
    model_aliases: dict[str, tuple[str, ...]],
    topo: dict[str, Any],
    gap_overrides: dict[str, dict[str, Any]],
    *,
    kernels_prefix: str,
    shared_roots: set[str],
    skip_dirs: set[str],
) -> tuple[list[dict[str, Any]], set[str]]:
    """Group shared kernel files (Phase 1/3/4/5) via optional topology or pure AST auto-grouping."""
    mod_to_rel: dict[str, str] = graph["mod_to_rel"]
    mod_is_init: dict[str, bool] = graph["mod_is_init"]
    known: set[str] = graph["known"]
    model_ids = list(models_map.keys())
    custom_rules = topo.get("bucket_rules")
    declared_shared = topo.get("shared_modules") or []
    shared_entries: list[dict[str, Any]] = []
    claimed_mods: set[str] = set()

    def _krel(mname: str) -> str | None:
        return mname[len(kernels_prefix) :].replace(".", "/") if mname.startswith(kernels_prefix) else None

    if declared_shared:
        for sm in declared_shared:
            sid = str(sm["id"])
            pats = list(sm.get("patterns") or [])
            matched: set[str] = set()
            matched_files: list[str] = []
            for mname, rel in mod_to_rel.items():
                krel = _krel(mname)
                if krel is not None and any(fnmatch.fnmatch(krel, p) or fnmatch.fnmatch(rel, p) for p in pats):
                    matched.add(mname)
                    matched_files.append(rel)
            claimed_mods |= matched
            ast_models = _affected_models_for_modules(matched, graph, models_map, model_aliases)
            explicit_models = [m for m in (sm.get("models") or []) if m in models_map]
            eff_models = [m for m in model_ids if m in (set(ast_models) | set(explicit_models))]
            default_bkt, default_cat = _classify_relpath(pats[0] if pats else sid, custom_rules)
            bucket = str(sm.get("bucket") or default_bkt)
            cat = str(sm.get("category") or default_cat)
            gap_info = gap_overrides.get(sid) or {}
            prio = str(gap_info.get("priority") or sm.get("priority") or ("P0" if len(eff_models) >= max(2, len(model_ids) // 2) else "P1")).upper()
            base_cls = str(sm.get("base_class") or ("small_ref" if bucket == "small_ref" else ("utils" if bucket == "utils" else "shared")))
            shared_entries.append(
                {
                    "id": sid,
                    "name": str(sm.get("name") or sid),
                    "layer": "shared_base",
                    "bucket": bucket,
                    "base_class": base_cls,
                    "category": cat,
                    "precision": str(sm.get("precision") or "bf16").lower(),
                    "track": str(sm.get("track") or "forward_0ulp"),
                    "l2_regime": str(sm.get("l2_regime") or "cold_l2").lower(),
                    "small_m_latency": bool(sm.get("small_m_latency", False)),
                    "bench_op": str(sm.get("bench_op") or ""),
                    "priority": prio,
                    "fan_in": len(eff_models),
                    "ast_models": ast_models,
                    "models": eff_models,
                    "files": sorted(set(matched_files)),
                    "gap_note": str(gap_info.get("note") or sm.get("gap_note") or ""),
                    "status": str(gap_info.get("status") or sm.get("status") or ("skip" if bucket in ("utils", "small_ref") else "candidate")),
                }
            )
        return shared_entries, claimed_mods

    grouped: dict[str, set[str]] = defaultdict(set)
    gkey_override_bucket: dict[str, tuple[str, str]] = {}
    for mname in sorted(known):
        krel = _krel(mname)
        if not krel or mod_is_init.get(mname):
            continue
        parts = krel.split("/")
        if parts[0] not in shared_roots or parts[0] in skip_dirs or any(p.startswith("_") for p in parts):
            continue
        fbucket, fcat = _classify_relpath(krel, custom_rules)
        if fbucket == "utils":
            continue
        # AST-gate comm_3d: single-GPU wrappers (e.g. common/ep_tree.py) demote to fused_2d.
        if fcat == "comm_3d" and not _file_uses_distributed_comm(root / mod_to_rel[mname]):
            fbucket, fcat = "fused_2d", "onchip_coupled"
            gkey_override_bucket[krel] = (fbucket, fcat)
        if fcat == "comm_3d" or fbucket == "fused_2d":
            gkey = krel
        elif parts[0] == "gdn":
            stem = Path(krel).stem
            if _EXISTING_2D_FUSED_RE.search(stem) and not _NON_FUSED_HELPER_RE.search(stem):
                is_bwd_f = bool(re.search(r"(?:_bwd|_backward)(?:$|_)", stem.lower()))
                gkey = "gdn_fused_bwd" if is_bwd_f else "gdn_fused"
                gkey_override_bucket[gkey] = ("fused_2d", "onchip_coupled")
            else:
                gkey = "gdn"
        elif parts[0] != "common":
            gkey = parts[0]
        elif len(parts) >= 3 and parts[1] == "fp8":
            stem = parts[2].lower()
            if any(k in stem for k in ("quant", "mxfp8", "cast", "convert")):
                gkey = "common/fp8/quant"
            elif any(k in stem for k in ("moe", "expert")):
                gkey = "common/fp8/moe"
            else:
                gkey = "common/fp8/linear"
        else:
            gkey = "/".join(parts[:2]) if len(parts) >= 2 else parts[0]
        grouped[gkey].add(mname)

    for gkey, mods in sorted(grouped.items()):
        claimed_mods |= mods
        ast_models = _affected_models_for_modules(mods, graph, models_map, model_aliases)
        bucket, cat = gkey_override_bucket.get(gkey) or _classify_relpath(gkey, custom_rules)
        if bucket == "utils":
            continue
        sid = re.sub(r"[^a-zA-Z0-9_]+", "_", gkey).strip("_").lower()
        gap_info = gap_overrides.get(sid) or {}
        is_small_ref = sid in _SMALL_REF_IDS
        prio = str(gap_info.get("priority") or ("P1" if is_small_ref else ("P0" if len(ast_models) >= max(2, len(model_ids) // 2) else "P1"))).upper()
        default_note = (
            "Small-ref lightweight op: lock 0-ULP reference; prefer fusing into adjacent ops (auto-promotes if Trace share >= 2%)"
            if is_small_ref
            else ""
        )
        m_files = sorted(mod_to_rel[m] for m in mods)
        is_bwd = _is_pure_bwd_files(m_files)
        shared_entries.append(
            {
                "id": sid,
                "name": gkey,
                "layer": "shared_base",
                "bucket": bucket,
                "base_class": "small_ref" if is_small_ref else "shared",
                "category": cat,
                "precision": "fp8" if "fp8" in sid else _infer_precision_from_files(m_files),
                "track": "backward_tol" if is_bwd else "forward_0ulp",
                "direction": "bwd" if is_bwd else "fwd",
                "priority": prio,
                "fan_in": len(ast_models),
                "ast_models": ast_models,
                "models": ast_models,
                "files": m_files,
                "gap_note": str(gap_info.get("note") or default_note),
                "status": str(gap_info.get("status") or "candidate"),
            }
        )
    return shared_entries, claimed_mods


def _discover_exclusive_modules(
    graph: dict[str, Any],
    models_map: dict[str, dict[str, Any]],
    topo: dict[str, Any],
    gap_overrides: dict[str, dict[str, Any]],
    claimed_mods: set[str],
    *,
    kernels_prefix: str,
) -> list[dict[str, Any]]:
    """Discover Layer-2 model-exclusive targets (deduplicated by kernel_dir, split by 1st subdir & fused_2d)."""
    mod_to_rel: dict[str, str] = graph["mod_to_rel"]
    mod_is_init: dict[str, bool] = graph["mod_is_init"]
    exclusive_entries: list[dict[str, Any]] = []
    declared_excl = topo.get("model_exclusive") or []

    if declared_excl:
        for ex in declared_excl:
            eid = str(ex["id"])
            pats = list(ex.get("patterns") or [])
            matched_files = sorted(
                {
                    rel
                    for mname, rel in mod_to_rel.items()
                    if mname.startswith(kernels_prefix)
                    and any(fnmatch.fnmatch(mname[len(kernels_prefix) :].replace(".", "/"), p) or fnmatch.fnmatch(rel, p) for p in pats)
                }
            )
            owners = [m for m in (ex.get("models") or []) if m in models_map]
            gap_info = gap_overrides.get(eid) or {}
            exclusive_entries.append(
                {
                    "id": eid,
                    "name": str(ex.get("name") or eid),
                    "layer": "model_exclusive",
                    "bucket": "models",
                    "base_class": "model_exclusive",
                    "category": str(ex.get("category") or "onchip_coupled"),
                    "precision": str(ex.get("precision") or "bf16").lower(),
                    "track": str(ex.get("track") or "forward_0ulp"),
                    "l2_regime": str(ex.get("l2_regime") or "cold_l2").lower(),
                    "small_m_latency": bool(ex.get("small_m_latency", False)),
                    "priority": str(gap_info.get("priority") or ex.get("priority") or "P1").upper(),
                    "fan_in": len(owners),
                    "models": owners,
                    "files": matched_files,
                    "gap_note": str(gap_info.get("note") or ex.get("gap_note") or ""),
                    "status": str(gap_info.get("status") or ex.get("status") or "candidate"),
                }
            )
        return exclusive_entries

    seen_kdirs: set[str] = set()
    for mid, minfo in models_map.items():
        kdir = str(minfo.get("kernel_dir") or mid)
        if kdir in seen_kdirs:
            continue
        prefix = f"{kernels_prefix}{kdir}."
        m_files = sorted(
            rel
            for mname, rel in mod_to_rel.items()
            if mname.startswith(prefix) and not mod_is_init.get(mname) and mname not in claimed_mods
        )
        if not m_files:
            continue
        seen_kdirs.add(kdir)
        owners = sorted(
            {
                m
                for m, oi in models_map.items()
                if str(oi.get("kernel_dir") or m) == kdir or mid in (oi.get("shared_family_with") or [])
            }
        )
        sub_groups: dict[str, list[str]] = defaultdict(list)
        for rel in m_files:
            sparts = rel.split(f"/kernels/{kdir}/", 1)[-1].split("/")
            sub_groups[sparts[0] if len(sparts) > 1 else "_root"].append(rel)
        has_subdirs = any(g != "_root" for g in sub_groups)

        for grp, gfiles in sorted(sub_groups.items()):
            base_files: list[str] = []
            fused_files: list[str] = []
            for rel in gfiles:
                stem = Path(rel).stem
                if _EXISTING_2D_FUSED_RE.search(stem) and not _NON_FUSED_HELPER_RE.search(stem):
                    fused_files.append(rel)
                else:
                    base_files.append(rel)
            suffix = "" if (grp == "_root" and not has_subdirs) else (f"_{grp}" if grp != "_root" else "_core")
            base_eid = f"excl_{kdir}{suffix}"
            if base_files:
                gap_info = gap_overrides.get(base_eid) or {}
                is_excl_small = base_eid in _SMALL_REF_IDS
                is_bwd = _is_pure_bwd_files(base_files)
                exclusive_entries.append(
                    {
                        "id": base_eid,
                        "name": f"{minfo['name']} exclusive{f' ({grp})' if suffix else ''} kernels",
                        "layer": "model_exclusive",
                        "bucket": "models",
                        "layer_stage": "base_2d",
                        "base_class": "small_ref" if is_excl_small else "model_exclusive",
                        "category": "onchip_coupled",
                        "precision": _infer_precision_from_files(base_files),
                        "track": "backward_tol" if is_bwd else "forward_0ulp",
                        "direction": "bwd" if is_bwd else "fwd",
                        "priority": str(gap_info.get("priority") or "P1").upper(),
                        "fan_in": len(owners),
                        "models": owners,
                        "files": base_files,
                        "gap_note": str(gap_info.get("note") or ""),
                        "status": str(gap_info.get("status") or "candidate"),
                    }
                )
            if fused_files:
                fused_eid = f"{base_eid}_fused"
                gap_info = gap_overrides.get(fused_eid) or {}
                is_bwd = _is_pure_bwd_files(fused_files)
                exclusive_entries.append(
                    {
                        "id": fused_eid,
                        "name": f"{minfo['name']} exclusive fused 2D{f' ({grp})' if suffix else ''}",
                        "layer": "model_exclusive",
                        "bucket": "fused_2d",
                        "layer_stage": "fused_2d",
                        "depends_targets": [base_eid] if base_files else [],
                        "base_class": "model_exclusive_fused",
                        "category": "onchip_coupled",
                        "precision": _infer_precision_from_files(fused_files),
                        "track": "backward_tol" if is_bwd else "forward_0ulp",
                        "direction": "bwd" if is_bwd else "fwd",
                        "priority": str(gap_info.get("priority") or "P1").upper(),
                        "fan_in": len(owners),
                        "models": owners,
                        "files": fused_files,
                        "gap_note": str(gap_info.get("note") or ""),
                        "status": str(gap_info.get("status") or "candidate"),
                    }
                )
    return exclusive_entries


def _collect_fusions_and_couplings(
    root: Path,
    pkg_dir: Path,
    pkg_name: str,
    graph: dict[str, Any],
    models_map: dict[str, dict[str, Any]],
    model_aliases: dict[str, tuple[str, ...]],
    shared_entries: list[dict[str, Any]],
    exclusive_entries: list[dict[str, Any]],
    topo: dict[str, Any],
    gap_overrides: dict[str, dict[str, Any]],
    *,
    shared_roots: set[str],
    zero_topology_mode: bool,
    trace_path: Path | str | None,
    extra_candidates_path: Path | str | None = None,
    target_arch: str = "sm100",
) -> dict[str, Any]:
    """Combine declared + AST-mined 2D + parallelism-derived 3D + Trace fusions & couplings."""
    couplings_2d_to_3d: list[dict[str, Any]] = [
        {
            "from_2d": str(c["from_2d"]),
            "to_3d": str(c["to_3d"]),
            "reason": str(c.get("reason") or "2D->3D SM/TPC or pipeline coupling recheck"),
            "models": [m for m in (c.get("models") or []) if m in models_map],
        }
        for c in (topo.get("couplings_2d_to_3d") or [])
    ]
    files_by_id = {str(e["id"]): list(e.get("files") or []) for e in shared_entries + exclusive_entries}
    cat_by_id = {str(e["id"]): str(e.get("category") or "single_2d") for e in shared_entries + exclusive_entries}

    fusion_candidates: list[dict[str, Any]] = []
    for fc in topo.get("fusion_candidates") or []:
        fid, fdim = str(fc["id"]), str(fc.get("fusion_dim") or "2d")
        gap_info = gap_overrides.get(fid) or {}
        f_models = [m for m in (fc.get("models") or []) if m in models_map]
        src_ops = list(fc.get("source_ops") or [])
        if fdim == "3d":
            inherited_files = sorted(
                {f for op_id in src_ops if cat_by_id.get(str(op_id)) == "comm_3d" for f in files_by_id.get(str(op_id), [])}
            ) or ["tools/kernel_sol_opt/auto_opt/comm_3d.py"]
            for op_id in src_ops:
                if cat_by_id.get(str(op_id)) != "comm_3d" and str(op_id) in files_by_id:
                    couplings_2d_to_3d.append(
                        {"from_2d": str(op_id), "to_3d": fid, "reason": f"Declared 3D fusion source_op coupling ({op_id} -> {fid})", "models": f_models}
                    )
        else:
            inherited_files = sorted({f for op_id in src_ops for f in files_by_id.get(str(op_id), [])})
        fusion_candidates.append(
            {
                "id": fid,
                "name": str(fc.get("name") or fid),
                "fusion_dim": fdim,
                "bucket": "fused_3d" if fdim == "3d" else "fused_2d",
                "precision": str(fc.get("precision") or "bf16").lower(),
                "track": str(fc.get("track") or "forward_0ulp"),
                "l2_regime": str(fc.get("l2_regime") or "cold_l2").lower(),
                "small_m_latency": bool(fc.get("small_m_latency", False)),
                "bench_op": str(fc.get("bench_op") or ""),
                "screen": str(fc.get("screen") or "traffic"),
                "priority": str(gap_info.get("priority") or fc.get("priority") or "P1").upper(),
                "source_ops": src_ops,
                "files": inherited_files,
                "models": f_models,
                "fan_in": len(f_models),
                "rationale": str(fc.get("rationale") or ""),
                "status": str(gap_info.get("status") or fc.get("status") or "candidate"),
            }
        )

    existing_fused_kernels = discover_existing_fused_kernels(root, pkg_dir, models_map, graph, shared_roots=shared_roots)
    static_fusion_mining = mine_static_fusion_candidates(
        root,
        pkg_dir,
        models_map,
        shared_entries=shared_entries,
        exclusive_entries=exclusive_entries,
        existing_fusions=list(fusion_candidates) + list(existing_fused_kernels),
        target_arch=target_arch,
    )
    parallel_specs = _discover_model_parallel_specs(root, pkg_dir, models_map)

    fsdp_ag_mod = f"{pkg_name}.integrations.veomni.fp8_all_gather"
    fsdp_fp8_ag_models = _affected_models_for_modules({fsdp_ag_mod}, graph, models_map, model_aliases) if fsdp_ag_mod in graph["known"] else []
    if not fsdp_fp8_ag_models:
        fsdp_fp8_ag_models = discover_fp8_all_gather_models(pkg_dir, model_aliases, list(models_map.keys()))

    auto_3d_fusions, auto_3d_couplings = derive_parallel_3d_candidates(
        parallel_specs, shared_entries, exclusive_entries=exclusive_entries, fsdp_fp8_ag_models=fsdp_fp8_ag_models, repo_root=root, pkg_dir=pkg_dir
    )
    # Deduplicate exact 3D duplicate (common_moe_ep_hier_all2all vs auto_fuse3d_ep_hier_nvlink_ib)
    existing_3d_ids = {str(s["id"]) for s in shared_entries if s.get("category") == "comm_3d"}
    if "common_moe_ep_hier_all2all" in existing_3d_ids:
        auto_3d_fusions = [c for c in auto_3d_fusions if str(c.get("id")) != "auto_fuse3d_ep_hier_nvlink_ib"]
        for cp in auto_3d_couplings:
            if cp.get("to_3d") == "auto_fuse3d_ep_hier_nvlink_ib":
                cp["to_3d"] = "common_moe_ep_hier_all2all"

    existing_fids = {str(fc["id"]) for fc in fusion_candidates}
    existing_cp_keys = {(str(c["from_2d"]), str(c["to_3d"])) for c in couplings_2d_to_3d}

    if zero_topology_mode:
        for sc in list(static_fusion_mining.get("candidates", [])) + auto_3d_fusions:
            if sc["id"] not in existing_fids:
                fusion_candidates.append(sc)
                existing_fids.add(sc["id"])
        for cp in auto_3d_couplings:
            k = (cp["from_2d"], cp["to_3d"])
            if k not in existing_cp_keys:
                couplings_2d_to_3d.append(cp)
                existing_cp_keys.add(k)
    else:
        for c3 in auto_3d_fusions:
            cid = str(c3["id"])
            if any(tok in cid for tok in ("_cp_", "_sp_", "_fsdp2_", "_dual_stream_")) and cid not in existing_fids:
                fusion_candidates.append(c3)
                existing_fids.add(cid)
                for cp in auto_3d_couplings:
                    if cp["to_3d"] == cid and (cp["from_2d"], cp["to_3d"]) not in existing_cp_keys:
                        couplings_2d_to_3d.append(cp)
                        existing_cp_keys.add((cp["from_2d"], cp["to_3d"]))

    # Build reverse index from kernel stem tokens -> repo targets for Trace & Agent candidate grounding
    base_entries_all = list(shared_entries) + list(exclusive_entries)
    entry_by_id = {str(e["id"]): e for e in base_entries_all}
    token_to_entries: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in base_entries_all:
        toks: set[str] = set()
        if e.get("bench_op"):
            toks.add(str(e["bench_op"]).lower())
        for f in e.get("files") or []:
            stem = Path(f).stem.lower()
            if len(stem) >= 4 and stem not in GENERIC_OP_TOKENS:
                toks.add(stem)
                toks.add(stem.replace("_", ""))
            for part in re.split(r"[^a-z0-9]+", stem):
                if len(part) >= 4 and part not in GENERIC_OP_TOKENS:
                    toks.add(part)
        for tok in toks:
            if e not in token_to_entries[tok]:
                token_to_entries[tok].append(e)

    def _ground_trace_kernel_tokens(raw_ops: list[str]) -> tuple[list[str], list[str]]:
        matched_ids: list[str] = []
        matched_models: set[str] = set()
        for raw_op in raw_ops:
            low = str(raw_op).lower()
            if low in entry_by_id:
                if low not in matched_ids:
                    matched_ids.append(low)
                matched_models.update(entry_by_id[low].get("models") or [])
                continue
            cand_hits: list[dict[str, Any]] = []
            for tok, entries in token_to_entries.items():
                if len(tok) >= 4 and (
                    re.search(rf"(?:^|_){re.escape(tok)}(?:_|$)", low)
                    or tok == low.replace("_", "")
                ):
                    cand_hits.extend(entries)
            # Prefer shared_base matches when available
            shared_hits = [e for e in cand_hits if e.get("layer") == "shared_base"]
            chosen = shared_hits or cand_hits
            for e in chosen[:3]:
                eid = str(e["id"])
                if eid not in matched_ids:
                    matched_ids.append(eid)
                matched_models.update(e.get("models") or [])
        ordered_mods = [m for m in models_map if m in matched_models]
        return matched_ids, ordered_mods

    trace_mining: dict[str, Any] | None = None
    if trace_path:
        trace_mining = mine_trace_fusion_candidates(trace_path)
        for mc in trace_mining.get("candidates", []):
            if mc["id"] not in existing_fids:
                raw_ops = list(mc.get("source_ops") or [])
                matched_ids, matched_mods = _ground_trace_kernel_tokens(raw_ops)
                mc["trace_kernels"] = raw_ops
                mc["source_ops"] = matched_ids
                if matched_mods and not mc.get("models"):
                    mc["models"] = matched_mods
                    mc["fan_in"] = len(matched_mods)
                # Never pollute owned_files with trace.json; unfused trace targets get exclusive recommended_file
                mc["files"] = []
                if mc.get("fusion_dim") == "3d":
                    for mid_op in matched_ids:
                        if cat_by_id.get(mid_op) != "comm_3d":
                            cpk = (mid_op, str(mc["id"]))
                            if cpk not in existing_cp_keys:
                                couplings_2d_to_3d.append(
                                    {
                                        "from_2d": mid_op,
                                        "to_3d": str(mc["id"]),
                                        "reason": f"Trace-mined 3D fusion coupling ({mid_op} -> {mc['id']})",
                                        "models": list(mc.get("models") or []),
                                        "evidence": "trace_mined_3d",
                                    }
                                )
                                existing_cp_keys.add(cpk)
                fusion_candidates.append(mc)
                existing_fids.add(mc["id"])
        # U2 Trace auto-promotion: if any small_ref op has standalone GPU share >= 2.0%, promote back to tunable
        hot_kernels = [
            k for k in (trace_mining.get("kernel_shares") or [])
            if float(k.get("share_pct", 0.0) or 0.0) >= 2.0
        ]
        if hot_kernels:
            for entry in shared_entries + exclusive_entries:
                if str(entry.get("base_class") or "").lower() != "small_ref":
                    continue
                tokens = {
                    tok
                    for f in (entry.get("files") or [])
                    for tok in re.split(r"[^a-z0-9]+", Path(f).stem.lower())
                    if len(tok) >= 4 and tok not in GENERIC_OP_TOKENS
                }
                if tokens and any(
                    re.search(rf"(?:^|_){re.escape(tok)}(?:_|$)", str(hk.get("kernel", "")).lower())
                    for tok in tokens
                    for hk in hot_kernels
                ):
                    entry["base_class"] = "shared" if entry.get("layer") == "shared_base" else "model_exclusive"
                    entry["promoted_from_small_ref"] = True

    if extra_candidates_path:
        ep = Path(extra_candidates_path).resolve()
        if not ep.is_file():
            raise FileNotFoundError(f"Extra candidates file not found: {ep}")
        raw_extra = load_structured(ep)
        extra_list = raw_extra.get("candidates", []) if isinstance(raw_extra, dict) else (raw_extra if isinstance(raw_extra, list) else [])
        for raw_c in extra_list:
            if not isinstance(raw_c, dict) or not raw_c.get("id"):
                continue
            cid = str(raw_c["id"]).strip()
            if cid in existing_fids:
                continue
            fdim = str(raw_c.get("fusion_dim") or ("3d" if str(raw_c.get("category") or "") == "comm_3d" else "2d")).lower()
            direction = str(raw_c.get("direction") or ("bwd" if str(raw_c.get("track") or "") == "backward_tol" else "fwd")).lower()
            track = "backward_tol" if direction == "bwd" else str(raw_c.get("track") or "forward_0ulp")
            src_ops = [str(x) for x in (raw_c.get("source_ops") or raw_c.get("depends_targets") or []) if str(x)]
            explicit_models = [m for m in (raw_c.get("models") or []) if m in models_map]
            if not explicit_models and src_ops:
                _, inherited_mods = _ground_trace_kernel_tokens(src_ops)
                explicit_models = inherited_mods
            inferred_bench_op = str(raw_c.get("bench_op") or "")
            if fdim == "3d" and not inferred_bench_op:
                ax = classify_parallel_axes(" ".join([cid] + src_ops))
                if "hier_ep" in ax:
                    inferred_bench_op = "ep_hier"
                elif "ep" in ax:
                    inferred_bench_op = "ep_all2all"
                elif "fsdp2" in ax:
                    inferred_bench_op = "fsdp2"
                elif "cp" in ax:
                    inferred_bench_op = "cp_ring"
                elif "sp" in ax:
                    inferred_bench_op = "sp_allgather"
                elif "tp" in ax:
                    inferred_bench_op = "tp_tree"
            ec: dict[str, Any] = {
                "id": cid,
                "name": str(raw_c.get("name") or cid),
                "fusion_dim": fdim,
                "fusion_kind": str(raw_c.get("fusion_kind") or "cross_layer_agent"),
                "fusion_wave": "r2_trace_agent",
                "selection_tier": str(raw_c.get("selection_tier") or "L3_trace"),
                "direction": direction,
                "min_arch": str(raw_c.get("min_arch") or "sm90").lower(),
                "bucket": "fused_3d" if fdim == "3d" else "fused_2d",
                "precision": str(raw_c.get("precision") or "bf16").lower(),
                "track": track,
                "l2_regime": str(raw_c.get("l2_regime") or "cold_l2").lower(),
                "small_m_latency": bool(raw_c.get("small_m_latency", False)),
                "bench_op": inferred_bench_op,
                "screen": str(raw_c.get("screen") or ("comm_overlap" if fdim == "3d" else "traffic")),
                "priority": str(raw_c.get("priority") or ("P0" if len(explicit_models) >= 2 else "P1")).upper(),
                "source_ops": src_ops,
                "files": list(raw_c.get("files") or []),
                "models": explicit_models,
                "fan_in": len(explicit_models),
                "evidence": str(raw_c.get("evidence") or "agent_trace_proposal"),
                "rationale": str(raw_c.get("rationale") or "Section 4 Proposer Agent trace-driven cross-layer candidate"),
                "status": str(raw_c.get("status") or "candidate"),
            }
            if raw_c.get("est_total_saved_us") is not None:
                ec["est_total_saved_us"] = float(raw_c["est_total_saved_us"])
                ec["est_delta_t_us"] = float(raw_c.get("est_delta_t_us") or raw_c["est_total_saved_us"])
            if fdim == "3d":
                for op_id in src_ops:
                    if cat_by_id.get(op_id) != "comm_3d" and op_id in entry_by_id:
                        cpk = (op_id, cid)
                        if cpk not in existing_cp_keys:
                            couplings_2d_to_3d.append(
                                {
                                    "from_2d": op_id,
                                    "to_3d": cid,
                                    "reason": f"Agent-proposed 3D fusion coupling ({op_id} -> {cid})",
                                    "models": explicit_models,
                                    "evidence": "agent_trace_proposal",
                                }
                            )
                            existing_cp_keys.add(cpk)
            fusion_candidates.append(ec)
            existing_fids.add(cid)

    return {
        "existing_fused_kernels": existing_fused_kernels,
        "static_fusion_mining": static_fusion_mining,
        "parallel_specs": parallel_specs,
        "auto_3d_fusions": auto_3d_fusions,
        "fusion_candidates": fusion_candidates,
        "couplings_2d_to_3d": couplings_2d_to_3d,
        "trace_mining": trace_mining,
    }


def _assemble_and_enforce_dag(
    root: Path,
    pkg_name: str,
    graph: dict[str, Any],
    shared_entries: list[dict[str, Any]],
    exclusive_entries: list[dict[str, Any]],
    fusion_candidates: list[dict[str, Any]],
    couplings_2d_to_3d: list[dict[str, Any]],
    *,
    existing_fused_kernels: list[dict[str, Any]] | None = None,
    total_models: int = 1,
    explicit_prio_ids: set[str] | None = None,
    gpu: str = "b200",
    gpu_spec: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Assemble ordered tunable candidates and enforce strict 4-tier DAG monotonicity."""
    existing_fused_files = {str(e.get("file") or "") for e in (existing_fused_kernels or []) if e.get("file")}

    def _is_tunable(entry: dict[str, Any]) -> bool:
        return entry.get("status") not in ("skip", "cleared", "done") and entry.get("bucket") not in ("utils", "small_ref")

    coupled_2d_by_3d: dict[str, list[str]] = defaultdict(list)
    for cp in couplings_2d_to_3d:
        if cp.get("from_2d") and cp.get("to_3d"):
            coupled_2d_by_3d[str(cp["to_3d"])].append(str(cp["from_2d"]))

    shared_comm_bridges = [
        rel
        for rel in (f"src/{pkg_name}/integrations/vllm/symm_p2p.py", f"src/{pkg_name}/integrations/vllm/copy_all_gather.py")
        if (root / rel).is_file()
    ]
    if shared_comm_bridges:
        p2p_entry = next((e for e in shared_entries if "dist_p2p" in str(e.get("id") or "").lower()), None)
        if p2p_entry is not None:
            p2p_entry["files"] = sorted(set(p2p_entry.get("files") or []) | set(shared_comm_bridges))

    base_2d_by_prefix: dict[str, set[str]] = defaultdict(set)
    base_2d_by_mod: dict[str, str] = {}
    rel_to_mod, fwd_graph = graph["rel_to_mod"], graph["fwd"]
    for s in shared_entries:
        if _is_tunable(s) and s.get("category") != "comm_3d" and str(s.get("bucket") or "base") != "fused_2d":
            sid = str(s["id"])
            for rf in s.get("files") or []:
                m = re.search(r"/kernels/(common/[^/]+)/", rf)
                if m:
                    base_2d_by_prefix[m.group(1)].add(sid)
                if rf in rel_to_mod:
                    base_2d_by_mod[rel_to_mod[rf]] = sid

    all_tunable: list[dict[str, Any]] = []
    for s in shared_entries:
        if not _is_tunable(s):
            continue
        is3, bkt = s.get("category") == "comm_3d", str(s.get("bucket") or "base")
        if is3:
            phase, stage = (5, "fused_3d") if bkt == "fused_3d" else (4, "base_3d")
        elif bkt == "fused_2d":
            phase, stage = 3, "fused_2d"
        else:
            phase, stage = 1, "base_2d"
        if stage == "fused_3d":
            deps = sorted(set(coupled_2d_by_3d.get(str(s["id"]), [])))
        elif stage == "fused_2d":
            parent_deps: set[str] = set()
            for rf in s.get("files") or []:
                mod = rel_to_mod.get(rf)
                if mod:
                    parent_deps.update(base_2d_by_mod[imp] for imp in fwd_graph.get(mod, ()) if imp in base_2d_by_mod)
                m = re.search(r"/kernels/(common/[^/]+)/", rf)
                if m and m.group(1) in base_2d_by_prefix:
                    cands = base_2d_by_prefix[m.group(1)]
                    if m.group(1) == "common/fp8":
                        if "small_m" in rf and "common_fp8_moe" in cands:
                            parent_deps.add("common_fp8_moe")
                        elif "tp_tree" in rf and "common_fp8_linear" in cands:
                            parent_deps.add("common_fp8_linear")
                        if "common_fp8_quant" in cands:
                            parent_deps.add("common_fp8_quant")
                    else:
                        parent_deps |= cands
            deps = sorted(parent_deps)
        else:
            deps = []
        s_files = set(s.get("files") or [])
        s_is_fused = stage in ("fused_2d", "fused_3d") and bool(s_files & existing_fused_files)
        rec_s: dict[str, Any] = {**s, "phase": phase, "layer_stage": stage, "depends_targets": deps, "source_kind": "shared_base"}
        if s_is_fused:
            rec_s["fusion_state"] = "already_fused"
            rec_s["fusion_wave"] = "r1_existing"
            rec_s["selection_tier"] = "L1_existing"
            rec_s.setdefault("direction", "fwd")
        elif stage in ("fused_2d", "fused_3d"):
            rec_s.setdefault("fusion_state", "already_fused")
            rec_s.setdefault("fusion_wave", "r1_existing")
            rec_s.setdefault("selection_tier", "L1_existing")
            rec_s.setdefault("direction", "fwd")
        all_tunable.append(rec_s)

    for fc in fusion_candidates:
        if not _is_tunable(fc):
            continue
        is3 = fc["fusion_dim"] == "3d"
        deps = sorted({str(x) for x in (fc.get("source_ops") or []) if str(x)} | set(coupled_2d_by_3d.get(str(fc["id"]), [])))
        fc_files = set(fc.get("files") or [])
        fc_is_existing = bool(fc.get("already_declared")) or (
            str(fc.get("id")) == "auto_fuse3d_fsdp2_fp8_allgather" and bool(fc_files & existing_fused_files)
        )
        eff_dir = str(fc.get("direction") or ("bwd" if str(fc.get("track") or "") == "backward_tol" else "fwd")).lower()
        eff_track = "backward_tol" if eff_dir == "bwd" else str(fc.get("track") or "forward_0ulp")
        eff_tier = "L1_existing" if fc_is_existing else str(fc.get("selection_tier") or "L2_oss_pattern")
        entry_fc: dict[str, Any] = {
            "id": fc["id"],
            "name": fc["name"],
            "phase": 5 if is3 else 3,
            "layer_stage": "fused_3d" if is3 else "fused_2d",
            "depends_targets": deps,
            "layer": "shared_base" if fc["fan_in"] >= 2 else "model_exclusive",
            "bucket": fc["bucket"],
            "base_class": "fusion_candidate",
            "category": "comm_3d" if is3 else "onchip_coupled",
            "precision": str(fc.get("precision") or "bf16").lower(),
            "track": eff_track,
            "l2_regime": str(fc.get("l2_regime") or "cold_l2").lower(),
            "small_m_latency": bool(fc.get("small_m_latency", False)),
            "bench_op": str(fc.get("bench_op") or ""),
            "priority": fc["priority"],
            "fan_in": fc["fan_in"],
            "models": fc["models"],
            "files": list(fc.get("files") or []),
            "source_ops": list(fc.get("source_ops") or []),
            "gap_note": fc["rationale"],
            "status": fc["status"],
            "source_kind": f"fusion_{fc['fusion_dim']}",
            "fusion_state": "already_fused" if fc_is_existing else "unfused",
            "fusion_wave": "r1_existing" if fc_is_existing else str(fc.get("fusion_wave") or "r1_oss_baseline"),
            "selection_tier": eff_tier,
            "direction": eff_dir,
        }
        for opt_k in (
            "fusion_kind",
            "chain_ops",
            "subsumed_pairs",
            "reuse_kernel",
            "oss_ref",
            "oss_role",
            "native_0ulp",
            "ulp_constraint",
            "min_arch",
            "saving_kind",
            "saved_for_backward",
            "trace_kernels",
        ):
            if fc.get(opt_k) is not None:
                if opt_k == "oss_role" and eff_tier != "L2_oss_pattern":
                    continue
                entry_fc[opt_k] = fc[opt_k]
        if fc.get("pair_share_pct") is not None:
            entry_fc["pair_share_pct"] = float(fc["pair_share_pct"])
        if fc.get("est_total_saved_us") is not None:
            entry_fc["est_delta_t_us"] = float(fc["est_delta_t_us"])
            entry_fc["est_total_saved_us"] = float(fc["est_total_saved_us"])
        if "has_branch" in fc:
            entry_fc["has_branch"] = bool(fc["has_branch"])
            entry_fc["branch_consumers"] = list(fc.get("branch_consumers") or [])
        all_tunable.append(entry_fc)

    for ex in exclusive_entries:
        if not _is_tunable(ex):
            continue
        st = str(ex.get("layer_stage") or ("fused_2d" if ex.get("bucket") == "fused_2d" else "base_2d"))
        deps = list(ex.get("depends_targets") or []) if st == "fused_2d" else []
        rec_ex: dict[str, Any] = {**ex, "phase": 3 if st == "fused_2d" else 2, "layer_stage": st, "depends_targets": deps, "source_kind": "model_exclusive"}
        if st == "fused_2d" and (set(ex.get("files") or []) & existing_fused_files):
            rec_ex["fusion_state"] = "already_fused"
            rec_ex["fusion_wave"] = "r1_existing"
            rec_ex["selection_tier"] = "L1_existing"
            rec_ex["direction"] = "fwd"
        all_tunable.append(rec_ex)

    # Evaluate GPU x precision suitability FIRST so arch-incompatible fused targets are marked status='skip'
    # BEFORE building 3D->2D dependencies and unblocks_count (never hang skipped upstreams on 3D targets).
    for entry in all_tunable:
        if entry.get("layer_stage") in ("fused_2d", "fused_3d"):
            suit = evaluate_gpu_precision_suitability(entry, gpu, gpu_spec)
            entry["gpu_suitability"] = suit
            if not suit.get("arch_compatible", True):
                entry["status"] = "skip"
                entry["skip_reason"] = "arch_incompatible"

    by_id = {str(x["id"]): x for x in all_tunable}
    active_ids = {str(x["id"]) for x in all_tunable if x.get("status") != "skip"}
    fused_2d_entries = [x for x in all_tunable if x["layer_stage"] == "fused_2d" and x.get("status") != "skip"]
    base_3d_entries = [x for x in all_tunable if x["layer_stage"] == "base_3d" and x.get("status") != "skip"]
    for entry in all_tunable:
        st = entry["layer_stage"]
        raw_deps = [d for d in (entry.get("depends_targets") or []) if d in active_ids and d != str(entry["id"])]
        if st in ("base_2d", "base_3d"):
            entry["depends_targets"] = []
        elif st == "fused_2d":
            entry["depends_targets"] = sorted(d for d in raw_deps if by_id[d]["layer_stage"] == "base_2d")
        else:
            allowed = {d for d in raw_deps if by_id[d]["layer_stage"] in ("base_2d", "base_3d", "fused_2d")}
            e_axes = _target_axes(entry)
            allowed.update(str(b3["id"]) for b3 in base_3d_entries if _target_axes(b3) & e_axes)
            coupled_2d_set = {d for d in allowed if by_id[d]["layer_stage"] == "base_2d"}
            e_models = set(entry.get("models") or [])
            e_dir = str(entry.get("direction") or ("bwd" if str(entry.get("track") or "") == "backward_tol" else "fwd")).lower()
            if coupled_2d_set:
                for f2 in fused_2d_entries:
                    # common/ep_tree.py is a single-GPU virtual-TP wrapper (zero torch.distributed, fused_2d);
                    # never bind it as a dependency of pure EP 3D targets that do not use TP.
                    if str(f2.get("id")) == "common_ep_tree" and "tp" not in e_axes:
                        continue
                    f2_dir = str(f2.get("direction") or ("bwd" if str(f2.get("track") or "") == "backward_tol" else "fwd")).lower()
                    if f2_dir != e_dir:
                        continue
                    f2_models = set(f2.get("models") or [])
                    # Never let a single-model 2D fusion block a multi-model 3D target
                    if len(e_models) >= 2 and len(f2_models) == 1:
                        continue
                    f2_deps = {d for d in (f2.get("depends_targets") or []) if d in active_ids}
                    if f2_deps and f2_deps.issubset(coupled_2d_set) and (not e_models or not f2_models or (e_models & f2_models)):
                        allowed.add(str(f2["id"]))
            entry["depends_targets"] = sorted(allowed)

    # Dynamically compute transitive downstream unblocks_count & auto-derive P0/P1/P2 priority
    # (zero predefined priority table: adding any new op/fusion automatically re-ranks critical path).
    rev_deps: dict[str, set[str]] = defaultdict(set)
    for entry in all_tunable:
        if entry.get("status") == "skip":
            continue
        cid = str(entry["id"])
        for dep in entry.get("depends_targets") or []:
            rev_deps[str(dep)].add(cid)

    pinned_prio = explicit_prio_ids or set()
    p0_fan_threshold = max(2, total_models // 2)
    for entry in all_tunable:
        cid = str(entry["id"])
        visited: set[str] = set()
        q: deque[str] = deque(rev_deps.get(cid, ()))
        while q:
            nxt = q.popleft()
            if nxt in visited:
                continue
            visited.add(nxt)
            q.extend(rev_deps.get(nxt, ()))
        unblocks = len(visited)
        entry["unblocks_count"] = unblocks
        if cid not in pinned_prio:
            fan = int(entry.get("fan_in", 0))
            trace_pct = float(entry.get("pair_share_pct") or 0.0)
            if unblocks >= 2 or fan >= p0_fan_threshold or trace_pct >= 5.0:
                entry["priority"] = "P0"
            elif unblocks == 0 and fan <= 1 and entry.get("source_kind") != "shared_base":
                entry["priority"] = "P2"
            else:
                entry["priority"] = "P1"

    dep_files_by_id = {str(x["id"]): list(x.get("files") or []) for x in all_tunable}
    for entry in all_tunable:
        place, place_reason = compute_recommended_placement(entry, pkg_name=pkg_name, dep_files_by_id=dep_files_by_id)
        entry["recommended_placement"] = place
        entry["recommended_file"] = compute_recommended_file(entry, place)
        entry["placement_reason"] = place_reason

    all_tunable.sort(
        key=lambda x: (
            int(x.get("phase", 1)),
            -int(x.get("unblocks_count", 0)),
            -float(x.get("est_total_saved_us", 0.0) or 0.0),
            _PRIO_RANK.get(str(x.get("priority", "P1")), 1),
            -int(x.get("fan_in", 0)),
            str(x.get("id")),
        )
    )
    return all_tunable


def build_dependency_plan(
    repo_root: Path | str,
    *,
    package: str | None = None,
    topology_path: Path | str | None = None,
    gpu: str = "b200",
    gaps_path: Path | str | None = None,
    trace_path: Path | str | None = None,
    extra_candidates_path: Path | str | None = None,
) -> dict[str, Any]:
    """Build AST + parallelism-driven dependency plan and ordered optimization candidates."""
    root = Path(repo_root).resolve()
    canon_gpu, gpu_spec = resolve_gpu_spec(gpu, (load_gpu_specs().get("gpus") or {}))
    topo: dict[str, Any] = {}
    if topology_path:
        tp = Path(topology_path).resolve()
        if not tp.is_file():
            raise FileNotFoundError(f"Topology file not found: {tp}")
        topo = load_structured(tp) or {}

    pkg_dir, pkg_name = _detect_package_root(root, package or topo.get("package"))
    kernels_sub = str(topo.get("kernels_subdir", "kernels")).strip("/")
    kernels_dir = pkg_dir / kernels_sub
    kernels_prefix = f"{pkg_name}.{kernels_sub.replace('/', '.')}."
    shared_roots = set(topo.get("shared_kernel_dirs") or DEFAULT_SHARED_ROOTS)
    skip_dirs = set(topo.get("skip_kernel_dirs") or ["utils"])

    raw_models = topo.get("models")
    if isinstance(raw_models, list) and raw_models:
        models_map = {
            str(m["id"]): {
                "id": str(m["id"]),
                "name": str(m.get("name") or m["id"]),
                "aliases": list(m.get("aliases") or [str(m["id"])]),
                "kernel_dir": m.get("kernel_dir") or str(m["id"]),
                "shared_family_with": list(m.get("shared_family_with") or []),
            }
            for m in raw_models
        }
    else:
        models_map = _auto_discover_models(pkg_dir, kernels_dir, shared_roots, repo_root=root)
    model_aliases = {mid: tuple(str(a) for a in m["aliases"]) for mid, m in models_map.items()}

    graph = _build_package_import_graph(
        root, pkg_dir, pkg_name, kernels_sub=kernels_sub, explicit_hubs_raw=list(topo.get("non_spreading_hubs") or []), model_aliases=model_aliases
    )

    gap_overrides: dict[str, dict[str, Any]] = dict(topo.get("gaps") or {}) if isinstance(topo.get("gaps"), dict) else {}
    if gaps_path:
        gp = Path(gaps_path).resolve()
        if not gp.is_file():
            raise FileNotFoundError(f"Gaps file not found: {gp}")
        raw_g = load_structured(gp) or {}
        if isinstance(raw_g, dict):
            gap_overrides.update(raw_g.get("gaps", raw_g))

    shared_entries, claimed_mods = _discover_shared_modules(
        root, graph, models_map, model_aliases, topo, gap_overrides, kernels_prefix=kernels_prefix, shared_roots=shared_roots, skip_dirs=skip_dirs
    )
    exclusive_entries = _discover_exclusive_modules(
        graph, models_map, topo, gap_overrides, claimed_mods, kernels_prefix=kernels_prefix
    )
    zero_topology_mode = not bool(topology_path)
    mined = _collect_fusions_and_couplings(
        root, pkg_dir, pkg_name, graph, models_map, model_aliases, shared_entries, exclusive_entries, topo, gap_overrides,
        shared_roots=shared_roots, zero_topology_mode=zero_topology_mode, trace_path=trace_path,
        extra_candidates_path=extra_candidates_path,
        target_arch=gpu_arch_family(gpu_spec),
    )
    explicit_prio_ids = {
        str(k) for k, v in gap_overrides.items() if isinstance(v, dict) and v.get("priority")
    }
    for sec in ("shared_modules", "model_exclusive", "fusion_candidates"):
        for item in topo.get(sec) or []:
            if isinstance(item, dict) and item.get("id") and item.get("priority"):
                explicit_prio_ids.add(str(item["id"]))
    all_tunable = _assemble_and_enforce_dag(
        root, pkg_name, graph, shared_entries, exclusive_entries, mined["fusion_candidates"], mined["couplings_2d_to_3d"],
        existing_fused_kernels=mined["existing_fused_kernels"],
        total_models=len(models_map), explicit_prio_ids=explicit_prio_ids,
        gpu=canon_gpu, gpu_spec=gpu_spec,
    )
    comm_boundary_map = _discover_comm_boundary_map(root, pkg_dir, pkg_name, model_aliases)
    coverage_audit = audit_kernel_coverage(root, pkg_dir, pkg_name, all_tunable, mined["trace_mining"], shared_roots=shared_roots)

    return {
        "schema_version": 1,
        "gpu": canon_gpu,
        "repo_root": str(root),
        "package": pkg_name,
        "derivation_mode": "zero_topology_ast_parallel" if zero_topology_mode else "topology_plus_live_ast",
        "explicit_hubs": list(graph.get("explicit_hubs") or []),
        "stats": {
            "total_py_modules": len(graph["known"]),
            "pruned_hubs": len(graph["hubs"]),
            "models": len(models_map),
            "shared_modules": len(shared_entries),
            "model_exclusive_groups": len(exclusive_entries),
            "couplings_2d_to_3d": len(mined["couplings_2d_to_3d"]),
            "fusion_candidates": len(mined["fusion_candidates"]),
            "existing_fused_kernels": len(mined["existing_fused_kernels"]),
            "l1_existing_targets": sum(1 for c in all_tunable if c.get("selection_tier") == "L1_existing"),
            "l2_oss_baseline_targets": sum(1 for c in all_tunable if c.get("selection_tier") == "L2_oss_pattern" and c.get("oss_role") == "baseline"),
            "l2_oss_reference_targets": sum(1 for c in all_tunable if c.get("selection_tier") == "L2_oss_pattern" and c.get("oss_role") == "reference"),
            "l3_self_mined_targets": sum(1 for c in all_tunable if c.get("selection_tier") in ("L3_ast_rule", "L3_trace")),
            "backward_tol_targets": sum(1 for c in all_tunable if c.get("direction") == "bwd" or c.get("track") == "backward_tol"),
            "arch_skipped_targets": sum(1 for c in all_tunable if c.get("skip_reason") == "arch_incompatible"),
            "static_ast_2d_fusions": len(mined["static_fusion_mining"].get("candidates", [])),
            "parallel_derived_3d_fusions": sum(1 for c in mined["auto_3d_fusions"] if c.get("fusion_dim") == "3d"),
            "tunable_candidates": sum(1 for c in all_tunable if c.get("status") != "skip"),
            "uncovered_kernels": len(coverage_audit["uncovered_kernel_files"]) + len(coverage_audit["uncovered_integration_kernels"]),
        },
        "models": list(models_map.values()),
        "parallel_specs": mined["parallel_specs"],
        "shared_modules": shared_entries,
        "model_exclusive": exclusive_entries,
        "existing_fused_kernels": mined["existing_fused_kernels"],
        "couplings_2d_to_3d": mined["couplings_2d_to_3d"],
        "comm_boundary_map": comm_boundary_map,
        "coverage_audit": coverage_audit,
        "fusion_candidates": mined["fusion_candidates"],
        "static_fusion_mining": mined["static_fusion_mining"],
        "trace_mining": mined["trace_mining"],
        "candidates_ordered": all_tunable,
    }
