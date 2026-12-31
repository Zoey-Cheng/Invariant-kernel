# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Top-level dependency plan assembly enforcing strict 4-tier DAG monotonicity."""
from __future__ import annotations

import fnmatch
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from tools.kernel_sol_opt.config import load_structured
from tools.kernel_sol_opt.step2_fusion_plan.fusion_mine import (
    _EXISTING_2D_FUSED_RE,
    _NON_FUSED_HELPER_RE,
    discover_existing_fused_kernels,
    discover_fp8_all_gather_models,
    mine_static_fusion_candidates,
    mine_trace_fusion_candidates,
)
from tools.kernel_sol_opt.step2_fusion_plan.parallel import (
    _discover_comm_boundary_map,
    _discover_model_parallel_specs,
    classify_parallel_axes,
    derive_parallel_3d_candidates,
)
from tools.kernel_sol_opt.step2_fusion_plan.scope import _target_axes, audit_kernel_coverage
from tools.kernel_sol_opt.sol import gpu_arch_family, gpu_ridge_point, load_gpu_specs, resolve_gpu_spec
from tools.kernel_sol_opt.step4_merge.experience import DEFAULT_LEDGER_RELPATH, load_experience_ledger, lookup_fusion_outcome
from tools.kernel_sol_opt.step1_topology.graph import (
    DEFAULT_SHARED_ROOTS,
    GENERIC_OP_TOKENS,
    _auto_discover_models,
    _build_package_import_graph,
    _classify_relpath,
    _detect_package_root,
    _file_uses_distributed_comm,
    affected_models_for_modules,
    compute_unblocks_and_sort,
)

_SMALL_REF_IDS: frozenset[str] = frozenset({"common_fp8_quant", "common_rope_backward", "common_reductions", "excl_gemma4_rope"})
_ARCH_RANK = {"sm90": 90, "sm100": 100}


def _is_pure_bwd_files(files: list[str]) -> bool:
    return bool(files) and all(bool(re.search(r"(?:_bwd|_backward)(?:$|_)", Path(f).stem.lower())) for f in files)


def _infer_precision_from_files(files: list[str], fallback: str = "bf16") -> str:
    blob = " ".join(str(f).lower() for f in files)
    return "nvfp4" if ("nvfp4" in blob or "fp4" in blob) else ("fp8" if ("mxfp8" in blob or "fp8" in blob) else fallback)


def _eff_dir(entry: dict[str, Any]) -> str:
    return str(entry.get("direction") or ("bwd" if str(entry.get("track") or "") == "backward_tol" else "fwd")).lower()


def evaluate_gpu_precision_suitability(entry: dict[str, Any], gpu_key: str, gpu_spec: dict[str, Any] | None) -> dict[str, Any]:
    prec, min_arch = str(entry.get("precision") or "bf16").lower(), str(entry.get("min_arch") or "sm90").lower()
    if not isinstance(gpu_spec, dict):
        return {"gpu": gpu_key, "arch_family": "unknown", "has_tmem": False, "min_arch": min_arch, "arch_compatible": False, "precision": prec, "ridge_point_flops_per_byte": None, "note": f"unknown GPU spec '{gpu_key}'; fail-closed arch_compatible=False"}
    arch_fam = gpu_arch_family(gpu_spec)
    has_tmem = arch_fam == "sm100"
    arch_ok = _ARCH_RANK.get(arch_fam, 90) >= _ARCH_RANK.get(min_arch, 90) and not (prec in ("fp4", "nvfp4") and not has_tmem)
    try:
        ridge: float | None = round(gpu_ridge_point(gpu_spec, prec, practical=True), 1)
    except ValueError:
        ridge, arch_ok = None, False
    note = (
        f"requires {min_arch}/TMEM or unsupported precision '{prec}' on {gpu_key} ({arch_fam}); split or rewrite for SM90"
        if not arch_ok else f"{gpu_key} ({arch_fam}) {prec} ridge={ridge} FLOPs/B" + (" (2x-4x higher compute/BW ratio favors Quant+Epilogue fusion)" if prec in ("fp8", "mxfp8", "fp4", "nvfp4") else "")
    )
    res: dict[str, Any] = {"gpu": gpu_key, "arch_family": arch_fam, "has_tmem": has_tmem, "min_arch": min_arch, "arch_compatible": arch_ok, "precision": prec, "ridge_point_flops_per_byte": ridge, "note": note}
    if str(gpu_spec.get("arch") or "").lower() == "sm_103a":
        res["arch_dispatch_warning"] = "GB300 (sm_103a, cc=(10,3)) may miss strict major==10 and minor==0 guards; check kernels/common/arch.py before tuning."
    return res


def compute_recommended_placement(entry: dict[str, Any], *, pkg_name: str, dep_files_by_id: dict[str, list[str]]) -> tuple[str, str]:
    files = list(entry.get("files") or [])
    if entry.get("reuse_kernel"):
        return str(entry["reuse_kernel"]), "reuse_existing_fused"
    if (str(entry.get("fusion_state") or "") == "already_fused" or entry.get("source_kind") in ("shared_base", "model_exclusive")) and files:
        return files[0], "existing_in_place"
    for p in files:
        if "/integrations/veomni/" in p and "all_gather" in p:
            return f"src/{pkg_name}/integrations/veomni/", "framework_bound_veomni"
        if "/integrations/vllm/" in p and any(k in p for k in ("symm_p2p", "copy_all_gather", "moe_streams")):
            return f"src/{pkg_name}/integrations/vllm/", "framework_bound_vllm"

    all_paths = [p for d in (entry.get("depends_targets") or ()) for p in dep_files_by_id.get(str(d), ())] or files
    model_dirs, common_submods, has_gdn = set(), set(), False
    for p in all_paths:
        if m := re.search(r"/kernels/([^/]+)/", p):
            top = m.group(1)
            if top == "common":
                ms = re.search(r"/kernels/common/([^/]+)/", p)
                common_submods.add(ms.group(1) if ms else "_root")
            elif top == "gdn":
                has_gdn = True
            else:
                model_dirs.add(top)
    models = list(entry.get("models") or [])
    if len(models) == 1:
        return f"src/{pkg_name}/kernels/{next(iter(model_dirs)) if len(model_dirs) == 1 else models[0]}/", "single_model_exclusive"
    if len(model_dirs) == 1 and models and all(m.startswith(next(iter(model_dirs))[:4]) or next(iter(model_dirs)) in m for m in models):
        return f"src/{pkg_name}/kernels/{next(iter(model_dirs))}/", "model_family_exclusive"
    if model_dirs and not common_submods and not has_gdn:
        return f"src/{pkg_name}/kernels/{sorted(model_dirs)[0]}/", "model_exclusive_dep" if len(model_dirs) == 1 else "model_exclusive_multi"
    if has_gdn and not common_submods:
        return f"src/{pkg_name}/kernels/gdn/", "single_module_gdn"
    non_root = {s for s in common_submods if s != "_root"}
    if len(non_root) == 1 and "_root" not in common_submods and not has_gdn:
        sm = next(iter(non_root))
        return f"src/{pkg_name}/kernels/common/{sm}/", f"single_module_{sm}"
    return f"src/{pkg_name}/kernels/common/fused/", "cross_module_shared_fused"


def compute_recommended_file(entry: dict[str, Any], recommended_placement: str) -> str:
    place = str(recommended_placement or "").strip()
    if place.endswith(".py"):
        return place
    place = place if place.endswith("/") else f"{place}/"
    raw_id = str(entry.get("id") or "kernel").lower()
    for pfx in ("auto_fuse2d_oss_", "auto_fuse2d_", "auto_fuse3d_", "trace_fuse3d_", "trace_fuse_", "trace_batch_", "agent_fuse3d_", "agent_fuse2d_", "agent_fuse_"):
        if raw_id.startswith(pfx):
            raw_id = raw_id[len(pfx):]
            break
    slug = re.sub(r"[^a-z0-9]+", "_", raw_id).strip("_")[:48] or "kernel"
    dim = "fused_3d" if (str(entry.get("category") or "") == "comm_3d" or str(entry.get("layer_stage") or "") == "fused_3d") else "fused_2d"
    return f"{place}{dim}_{slug}.py"


def _discover_shared_modules(
    root: Path, graph: dict[str, Any], models_map: dict[str, dict[str, Any]], model_aliases: dict[str, tuple[str, ...]],
    topo: dict[str, Any], gap_overrides: dict[str, dict[str, Any]], *, kernels_prefix: str, shared_roots: set[str], skip_dirs: set[str],
) -> tuple[list[dict[str, Any]], set[str]]:
    mod_to_rel, mod_is_init, known = graph["mod_to_rel"], graph["mod_is_init"], graph["known"]
    model_ids, custom_rules = list(models_map.keys()), topo.get("bucket_rules")
    shared_entries: list[dict[str, Any]] = []
    claimed: set[str] = set()

    def _krel(mname: str) -> str | None:
        return mname[len(kernels_prefix):].replace(".", "/") if mname.startswith(kernels_prefix) else None

    if declared := topo.get("shared_modules") or []:
        for sm in declared:
            sid, pats = str(sm["id"]), list(sm.get("patterns") or [])
            matched = {m for m, r in mod_to_rel.items() if (kr := _krel(m)) is not None and any(fnmatch.fnmatch(kr, p) or fnmatch.fnmatch(r, p) for p in pats)}
            claimed |= matched
            ast_m = affected_models_for_modules(matched, graph, models_map, model_aliases)
            eff_m = [m for m in model_ids if m in (set(ast_m) | {x for x in (sm.get("models") or ()) if x in models_map})]
            dbkt, dcat = _classify_relpath(pats[0] if pats else sid, custom_rules)
            bkt, cat, gap = str(sm.get("bucket") or dbkt), str(sm.get("category") or dcat), gap_overrides.get(sid) or {}
            shared_entries.append({
                "id": sid, "name": str(sm.get("name") or sid), "layer": "shared_base", "bucket": bkt,
                "base_class": str(sm.get("base_class") or ("small_ref" if bkt == "small_ref" else ("utils" if bkt == "utils" else "shared"))),
                "category": cat, "precision": str(sm.get("precision") or "bf16").lower(), "track": str(sm.get("track") or "forward_0ulp"),
                "l2_regime": str(sm.get("l2_regime") or "cold_l2").lower(), "small_m_latency": bool(sm.get("small_m_latency", False)),
                "bench_op": str(sm.get("bench_op") or ""), "priority": str(gap.get("priority") or sm.get("priority") or ("P0" if len(eff_m) >= max(2, len(model_ids) // 2) else "P1")).upper(),
                "fan_in": len(eff_m), "ast_models": ast_m, "models": eff_m, "files": sorted({mod_to_rel[m] for m in matched}),
                "gap_note": str(gap.get("note") or sm.get("gap_note") or ""), "status": str(gap.get("status") or sm.get("status") or ("skip" if bkt in ("utils", "small_ref") else "candidate")),
            })
        return shared_entries, claimed

    grouped: dict[str, set[str]] = defaultdict(set)
    override_bkt: dict[str, tuple[str, str]] = {}
    for mname in sorted(known):
        krel = _krel(mname)
        if not krel or mod_is_init.get(mname):
            continue
        parts = krel.split("/")
        if parts[0] not in shared_roots or parts[0] in skip_dirs or any(p.startswith("_") for p in parts):
            continue
        fbkt, fcat = _classify_relpath(krel, custom_rules)
        if fbkt == "utils":
            continue
        if fcat == "comm_3d" and not _file_uses_distributed_comm(root / mod_to_rel[mname]):
            fbkt, fcat = "fused_2d", "onchip_coupled"
            override_bkt[krel] = (fbkt, fcat)
        if fcat == "comm_3d" or fbkt == "fused_2d":
            gkey = krel
        elif parts[0] == "gdn":
            stem = Path(krel).stem
            if _EXISTING_2D_FUSED_RE.search(stem) and not _NON_FUSED_HELPER_RE.search(stem):
                gkey = "gdn_fused_bwd" if re.search(r"(?:_bwd|_backward)(?:$|_)", stem.lower()) else "gdn_fused"
                override_bkt[gkey] = ("fused_2d", "onchip_coupled")
            else:
                gkey = "gdn"
        elif parts[0] != "common":
            gkey = parts[0]
        elif len(parts) >= 3 and parts[1] == "fp8":
            st = parts[2].lower()
            gkey = "common/fp8/quant" if any(k in st for k in ("quant", "mxfp8", "cast", "convert")) else ("common/fp8/moe" if any(k in st for k in ("moe", "expert")) else "common/fp8/linear")
        else:
            gkey = "/".join(parts[:2]) if len(parts) >= 2 else parts[0]
        grouped[gkey].add(mname)

    for gkey, mods in sorted(grouped.items()):
        claimed |= mods
        ast_m = affected_models_for_modules(mods, graph, models_map, model_aliases)
        bkt, cat = override_bkt.get(gkey) or _classify_relpath(gkey, custom_rules)
        if bkt == "utils":
            continue
        sid = re.sub(r"[^a-zA-Z0-9_]+", "_", gkey).strip("_").lower()
        gap, is_sr, m_files = gap_overrides.get(sid) or {}, sid in _SMALL_REF_IDS, sorted(mod_to_rel[m] for m in mods)
        is_bwd = _is_pure_bwd_files(m_files)
        shared_entries.append({
            "id": sid, "name": gkey, "layer": "shared_base", "bucket": bkt, "base_class": "small_ref" if is_sr else "shared",
            "category": cat, "precision": "fp8" if "fp8" in sid else _infer_precision_from_files(m_files),
            "track": "backward_tol" if is_bwd else "forward_0ulp", "direction": "bwd" if is_bwd else "fwd",
            "priority": str(gap.get("priority") or ("P1" if is_sr else ("P0" if len(ast_m) >= max(2, len(model_ids) // 2) else "P1"))).upper(),
            "fan_in": len(ast_m), "ast_models": ast_m, "models": ast_m, "files": m_files,
            "gap_note": str(gap.get("note") or ("Small-ref lightweight op: lock 0-ULP reference; prefer fusing into adjacent ops (auto-promotes if Trace share >= 2%)" if is_sr else "")),
            "status": str(gap.get("status") or "candidate"),
        })
    return shared_entries, claimed


def _discover_exclusive_modules(
    graph: dict[str, Any], models_map: dict[str, dict[str, Any]], topo: dict[str, Any],
    gap_overrides: dict[str, dict[str, Any]], claimed_mods: set[str], *, kernels_prefix: str,
) -> list[dict[str, Any]]:
    mod_to_rel, mod_is_init = graph["mod_to_rel"], graph["mod_is_init"]
    entries: list[dict[str, Any]] = []
    seen_kdirs: set[str] = set()
    for mid, minfo in models_map.items():
        kdir = str(minfo.get("kernel_dir") or mid)
        if kdir in seen_kdirs:
            continue
        m_files = sorted(rel for m, rel in mod_to_rel.items() if m.startswith(f"{kernels_prefix}{kdir}.") and not mod_is_init.get(m) and m not in claimed_mods)
        if not m_files:
            continue
        seen_kdirs.add(kdir)
        owners = sorted({m for m, oi in models_map.items() if str(oi.get("kernel_dir") or m) == kdir or mid in (oi.get("shared_family_with") or ())})
        sub_groups: dict[str, list[str]] = defaultdict(list)
        for rel in m_files:
            sp = rel.split(f"/kernels/{kdir}/", 1)[-1].split("/")
            sub_groups[sp[0] if len(sp) > 1 else "_root"].append(rel)
        has_sub = any(g != "_root" for g in sub_groups)
        for grp, gfiles in sorted(sub_groups.items()):
            base_f = [r for r in gfiles if not (_EXISTING_2D_FUSED_RE.search(Path(r).stem) and not _NON_FUSED_HELPER_RE.search(Path(r).stem))]
            fused_f = [r for r in gfiles if r not in base_f]
            sfx = "" if (grp == "_root" and not has_sub) else (f"_{grp}" if grp != "_root" else "_core")
            base_eid = f"excl_{kdir}{sfx}"
            for eid, flist, is_fused in ((base_eid, base_f, False), (f"{base_eid}_fused", fused_f, True)):
                if not flist:
                    continue
                gap, is_bwd = gap_overrides.get(eid) or {}, _is_pure_bwd_files(flist)
                rec: dict[str, Any] = {
                    "id": eid, "name": f"{minfo['name']} exclusive{' fused 2D' if is_fused else ''}{f' ({grp})' if sfx else ''}{'' if is_fused else ' kernels'}",
                    "layer": "model_exclusive", "bucket": "fused_2d" if is_fused else "models",
                    "layer_stage": "fused_2d" if is_fused else "base_2d",
                    "base_class": "model_exclusive_fused" if is_fused else ("small_ref" if eid in _SMALL_REF_IDS else "model_exclusive"),
                    "category": "onchip_coupled", "precision": _infer_precision_from_files(flist),
                    "track": "backward_tol" if is_bwd else "forward_0ulp", "direction": "bwd" if is_bwd else "fwd",
                    "priority": str(gap.get("priority") or "P1").upper(), "fan_in": len(owners), "models": owners,
                    "files": flist, "gap_note": str(gap.get("note") or ""), "status": str(gap.get("status") or "candidate"),
                }
                if is_fused:
                    rec["depends_targets"] = [base_eid] if base_f else []
                entries.append(rec)
    return entries


def _collect_fusions_and_couplings(
    root: Path, pkg_dir: Path, pkg_name: str, graph: dict[str, Any], models_map: dict[str, dict[str, Any]],
    model_aliases: dict[str, tuple[str, ...]], shared_entries: list[dict[str, Any]], exclusive_entries: list[dict[str, Any]],
    topo: dict[str, Any], gap_overrides: dict[str, dict[str, Any]], *, shared_roots: set[str], zero_topology_mode: bool,
    trace_path: Path | str | None, extra_candidates_path: Path | str | None = None, target_arch: str = "sm100",
) -> dict[str, Any]:
    couplings = [{"from_2d": str(c["from_2d"]), "to_3d": str(c["to_3d"]), "reason": str(c.get("reason") or "2D->3D SM/TPC or pipeline coupling recheck"), "models": [m for m in (c.get("models") or ()) if m in models_map]} for c in (topo.get("couplings_2d_to_3d") or ())]
    base_all = list(shared_entries) + list(exclusive_entries)
    entry_by_id = {str(e["id"]): e for e in base_all}
    files_by_id = {eid: list(e.get("files") or ()) for eid, e in entry_by_id.items()}
    cat_by_id = {eid: str(e.get("category") or "single_2d") for eid, e in entry_by_id.items()}

    fusions: list[dict[str, Any]] = []
    for fc in topo.get("fusion_candidates") or ():
        fid, fdim, gap = str(fc["id"]), str(fc.get("fusion_dim") or "2d"), gap_overrides.get(str(fc["id"])) or {}
        f_models, src_ops = [m for m in (fc.get("models") or ()) if m in models_map], list(fc.get("source_ops") or ())
        if fdim == "3d":
            inh = sorted({f for op in src_ops if cat_by_id.get(str(op)) == "comm_3d" for f in files_by_id.get(str(op), ())}) or ["tools/kernel_sol_opt/step3_auto_opt/comm_3d.py"]
            couplings.extend({"from_2d": str(op), "to_3d": fid, "reason": f"Declared 3D fusion source_op coupling ({op} -> {fid})", "models": f_models} for op in src_ops if cat_by_id.get(str(op)) != "comm_3d" and str(op) in files_by_id)
        else:
            inh = sorted({f for op in src_ops for f in files_by_id.get(str(op), ())})
        fusions.append({
            "id": fid, "name": str(fc.get("name") or fid), "fusion_dim": fdim, "bucket": "fused_3d" if fdim == "3d" else "fused_2d",
            "precision": str(fc.get("precision") or "bf16").lower(), "track": str(fc.get("track") or "forward_0ulp"),
            "l2_regime": str(fc.get("l2_regime") or "cold_l2").lower(), "small_m_latency": bool(fc.get("small_m_latency", False)),
            "bench_op": str(fc.get("bench_op") or ""), "screen": str(fc.get("screen") or "traffic"),
            "priority": str(gap.get("priority") or fc.get("priority") or "P1").upper(), "source_ops": src_ops,
            "files": inh, "models": f_models, "fan_in": len(f_models), "rationale": str(fc.get("rationale") or ""),
            "status": str(gap.get("status") or fc.get("status") or "candidate"),
        })

    existing_fused = discover_existing_fused_kernels(root, pkg_dir, models_map, graph, shared_roots=shared_roots)
    static_mining = mine_static_fusion_candidates(root, pkg_dir, models_map, shared_entries=shared_entries, exclusive_entries=exclusive_entries, existing_fusions=fusions + existing_fused, target_arch=target_arch)
    pspecs = _discover_model_parallel_specs(root, pkg_dir, models_map)
    fsdp_mod = f"{pkg_name}.integrations.veomni.fp8_all_gather"
    fsdp_models = (affected_models_for_modules({fsdp_mod}, graph, models_map, model_aliases) if fsdp_mod in graph["known"] else []) or discover_fp8_all_gather_models(pkg_dir, model_aliases, list(models_map.keys()))
    auto_3d, auto_cp = derive_parallel_3d_candidates(pspecs, shared_entries, exclusive_entries=exclusive_entries, fsdp_fp8_ag_models=fsdp_models, repo_root=root, pkg_dir=pkg_dir)

    if "common_moe_ep_hier_all2all" in {str(s["id"]) for s in shared_entries if s.get("category") == "comm_3d"}:
        auto_3d = [c for c in auto_3d if str(c.get("id")) != "auto_fuse3d_ep_hier_nvlink_ib"]
        for cp in auto_cp:
            if cp.get("to_3d") == "auto_fuse3d_ep_hier_nvlink_ib":
                cp["to_3d"] = "common_moe_ep_hier_all2all"

    existing_fids = {str(fc["id"]) for fc in fusions}
    existing_cp = {(str(c["from_2d"]), str(c["to_3d"])) for c in couplings}

    def _add_cp(from_2d: str, to_3d: str, reason: str, models: list[str], evidence: str) -> None:
        if (from_2d, to_3d) not in existing_cp:
            couplings.append({"from_2d": from_2d, "to_3d": to_3d, "reason": reason, "models": models, "evidence": evidence})
            existing_cp.add((from_2d, to_3d))

    if zero_topology_mode:
        for sc in list(static_mining.get("candidates", [])) + auto_3d:
            if sc["id"] not in existing_fids:
                fusions.append(sc)
                existing_fids.add(sc["id"])
        for cp in auto_cp:
            _add_cp(cp["from_2d"], cp["to_3d"], cp["reason"], cp["models"], cp.get("evidence", "parallel_spec_derived"))
    else:
        for c3 in auto_3d:
            cid = str(c3["id"])
            if any(t in cid for t in ("_cp_", "_sp_", "_fsdp2_", "_dual_stream_")) and cid not in existing_fids:
                fusions.append(c3)
                existing_fids.add(cid)
                for cp in auto_cp:
                    if cp["to_3d"] == cid:
                        _add_cp(cp["from_2d"], cp["to_3d"], cp["reason"], cp["models"], cp.get("evidence", "parallel_spec_derived"))

    tok_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in base_all:
        toks = ({str(e["bench_op"]).lower()} if e.get("bench_op") else set()) | {
            t for f in (e.get("files") or ()) for s in (Path(f).stem.lower(), Path(f).stem.lower().replace("_", ""), *re.split(r"[^a-z0-9]+", Path(f).stem.lower()))
            if len(s) >= 4 and s not in GENERIC_OP_TOKENS for t in (s,)
        }
        for tok in toks:
            if e not in tok_map[tok]:
                tok_map[tok].append(e)

    def _ground(raw_ops: list[str]) -> tuple[list[str], list[str]]:
        m_ids, m_mods = [], set()
        for raw in raw_ops:
            low = str(raw).lower()
            if low in entry_by_id:
                if low not in m_ids:
                    m_ids.append(low)
                m_mods.update(entry_by_id[low].get("models") or ())
                continue
            hits = [e for tok, es in tok_map.items() if len(tok) >= 4 and (re.search(rf"(?:^|_){re.escape(tok)}(?:_|$)", low) or tok == low.replace("_", "")) for e in es]
            for e in ([x for x in hits if x.get("layer") == "shared_base"] or hits)[:3]:
                if str(e["id"]) not in m_ids:
                    m_ids.append(str(e["id"]))
                m_mods.update(e.get("models") or ())
        return m_ids, [m for m in models_map if m in m_mods]

    trace_mining: dict[str, Any] | None = None
    if trace_path:
        trace_mining = mine_trace_fusion_candidates(trace_path)
        for mc in trace_mining.get("candidates", ()):
            if mc["id"] in existing_fids:
                continue
            raw_ops = list(mc.get("source_ops") or ())
            m_ids, m_mods = _ground(raw_ops)
            mc.update({"trace_kernels": raw_ops, "source_ops": m_ids, "files": []})
            if m_mods and not mc.get("models"):
                mc.update({"models": m_mods, "fan_in": len(m_mods)})
            if mc.get("fusion_dim") == "3d":
                for op in m_ids:
                    if cat_by_id.get(op) != "comm_3d":
                        _add_cp(op, str(mc["id"]), f"Trace-mined 3D fusion coupling ({op} -> {mc['id']})", list(mc.get("models") or ()), "trace_mined_3d")
            fusions.append(mc)
            existing_fids.add(mc["id"])
        hot = [k for k in (trace_mining.get("kernel_shares") or ()) if float(k.get("share_pct", 0.0) or 0.0) >= 2.0]
        if hot:
            for e in base_all:
                if str(e.get("base_class") or "").lower() != "small_ref":
                    continue
                toks = {t for f in (e.get("files") or ()) for t in re.split(r"[^a-z0-9]+", Path(f).stem.lower()) if len(t) >= 4 and t not in GENERIC_OP_TOKENS}
                if toks and any(re.search(rf"(?:^|_){re.escape(t)}(?:_|$)", str(hk.get("kernel", "")).lower()) for t in toks for hk in hot):
                    e["base_class"] = "shared" if e.get("layer") == "shared_base" else "model_exclusive"
                    e["promoted_from_small_ref"] = True

    if extra_candidates_path:
        ep = Path(extra_candidates_path).resolve()
        if not ep.is_file():
            raise FileNotFoundError(f"Extra candidates file not found: {ep}")
        raw_ex = load_structured(ep)
        ex_list = raw_ex.get("candidates", []) if isinstance(raw_ex, dict) else (raw_ex if isinstance(raw_ex, list) else [])
        axis_bench = (("hier_ep", "ep_hier"), ("ep", "ep_all2all"), ("fsdp2", "fsdp2"), ("cp", "cp_ring"), ("sp", "sp_allgather"), ("tp", "tp_tree"))
        for rc in ex_list:
            if not isinstance(rc, dict) or not rc.get("id") or (cid := str(rc["id"]).strip()) in existing_fids:
                continue
            fdim = str(rc.get("fusion_dim") or ("3d" if str(rc.get("category") or "") == "comm_3d" else "2d")).lower()
            direction = _eff_dir(rc)
            src_ops = [str(x) for x in (rc.get("source_ops") or rc.get("depends_targets") or ()) if str(x)]
            mods = [m for m in (rc.get("models") or ()) if m in models_map] or (_ground(src_ops)[1] if src_ops else [])
            bop = str(rc.get("bench_op") or "")
            if fdim == "3d" and not bop:
                ax = classify_parallel_axes(" ".join([cid] + src_ops))
                bop = next((v for k, v in axis_bench if k in ax), "")
            ec: dict[str, Any] = {
                "id": cid, "name": str(rc.get("name") or cid), "fusion_dim": fdim, "fusion_kind": str(rc.get("fusion_kind") or "cross_layer_agent"),
                "fusion_wave": "r2_trace_agent", "selection_tier": str(rc.get("selection_tier") or "L3_trace"),
                "direction": direction, "min_arch": str(rc.get("min_arch") or "sm90").lower(), "bucket": "fused_3d" if fdim == "3d" else "fused_2d",
                "precision": str(rc.get("precision") or "bf16").lower(), "track": "backward_tol" if direction == "bwd" else str(rc.get("track") or "forward_0ulp"),
                "l2_regime": str(rc.get("l2_regime") or "cold_l2").lower(), "small_m_latency": bool(rc.get("small_m_latency", False)),
                "bench_op": bop, "screen": str(rc.get("screen") or ("comm_overlap" if fdim == "3d" else "traffic")),
                "priority": str(rc.get("priority") or ("P0" if len(mods) >= 2 else "P1")).upper(), "source_ops": src_ops,
                "files": list(rc.get("files") or ()), "models": mods, "fan_in": len(mods),
                "evidence": str(rc.get("evidence") or "agent_trace_proposal"),
                "rationale": str(rc.get("rationale") or "Section 4 Proposer Agent trace-driven cross-layer candidate"),
                "status": str(rc.get("status") or "candidate"),
            }
            if rc.get("est_total_saved_us") is not None:
                ec["est_total_saved_us"] = float(rc["est_total_saved_us"])
                ec["est_delta_t_us"] = float(rc.get("est_delta_t_us") or rc["est_total_saved_us"])
            if fdim == "3d":
                for op in src_ops:
                    if cat_by_id.get(op) != "comm_3d" and op in entry_by_id:
                        _add_cp(op, cid, f"Agent-proposed 3D fusion coupling ({op} -> {cid})", mods, "agent_trace_proposal")
            fusions.append(ec)
            existing_fids.add(cid)

    return {
        "existing_fused_kernels": existing_fused, "static_fusion_mining": static_mining, "parallel_specs": pspecs,
        "auto_3d_fusions": auto_3d, "fusion_candidates": fusions, "couplings_2d_to_3d": couplings, "trace_mining": trace_mining,
    }


def _assemble_and_enforce_dag(
    root: Path, pkg_name: str, graph: dict[str, Any], shared_entries: list[dict[str, Any]],
    exclusive_entries: list[dict[str, Any]], fusion_candidates: list[dict[str, Any]], couplings_2d_to_3d: list[dict[str, Any]],
    *, existing_fused_kernels: list[dict[str, Any]] | None = None, total_models: int = 1,
    explicit_prio_ids: set[str] | None = None, gpu: str = "b200", gpu_spec: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    existing_fused_files = {str(e.get("file") or "") for e in (existing_fused_kernels or ()) if e.get("file")}
    _tunable = lambda e: e.get("status") not in ("skip", "cleared", "done") and e.get("bucket") not in ("utils", "small_ref")

    coupled_2d: dict[str, list[str]] = defaultdict(list)
    for cp in couplings_2d_to_3d:
        if cp.get("from_2d") and cp.get("to_3d"):
            coupled_2d[str(cp["to_3d"])].append(str(cp["from_2d"]))

    bridges = [r for r in (f"src/{pkg_name}/integrations/vllm/symm_p2p.py", f"src/{pkg_name}/integrations/vllm/copy_all_gather.py") if (root / r).is_file()]
    if bridges and (p2p := next((e for e in shared_entries if "dist_p2p" in str(e.get("id") or "").lower()), None)):
        p2p["files"] = sorted(set(p2p.get("files") or ()) | set(bridges))

    base_2d_pfx: dict[str, set[str]] = defaultdict(set)
    base_2d_mod: dict[str, str] = {}
    rel_to_mod, fwd_g = graph["rel_to_mod"], graph["fwd"]
    for s in shared_entries:
        if _tunable(s) and s.get("category") != "comm_3d" and str(s.get("bucket") or "base") != "fused_2d":
            for rf in s.get("files") or ():
                if m := re.search(r"/kernels/(common/[^/]+)/", rf):
                    base_2d_pfx[m.group(1)].add(str(s["id"]))
                if rf in rel_to_mod:
                    base_2d_mod[rel_to_mod[rf]] = str(s["id"])

    all_tunable: list[dict[str, Any]] = []
    for s in shared_entries:
        if not _tunable(s):
            continue
        is3, bkt = s.get("category") == "comm_3d", str(s.get("bucket") or "base")
        phase, stage = ((5, "fused_3d") if bkt == "fused_3d" else (4, "base_3d")) if is3 else ((3, "fused_2d") if bkt == "fused_2d" else (1, "base_2d"))
        if stage == "fused_3d":
            deps = sorted(set(coupled_2d.get(str(s["id"]), ())))
        elif stage == "fused_2d":
            pdeps: set[str] = set()
            for rf in s.get("files") or ():
                if mod := rel_to_mod.get(rf):
                    pdeps.update(base_2d_mod[imp] for imp in fwd_g.get(mod, ()) if imp in base_2d_mod)
                if (m := re.search(r"/kernels/(common/[^/]+)/", rf)) and m.group(1) in base_2d_pfx:
                    cands = base_2d_pfx[m.group(1)]
                    if m.group(1) == "common/fp8":
                        if "small_m" in rf and "common_fp8_moe" in cands:
                            pdeps.add("common_fp8_moe")
                        elif "tp_tree" in rf and "common_fp8_linear" in cands:
                            pdeps.add("common_fp8_linear")
                        if "common_fp8_quant" in cands:
                            pdeps.add("common_fp8_quant")
                    else:
                        pdeps |= cands
            deps = sorted(pdeps)
        else:
            deps = []
        rec: dict[str, Any] = {**s, "phase": phase, "layer_stage": stage, "depends_targets": deps, "source_kind": "shared_base"}
        if stage in ("fused_2d", "fused_3d"):
            rec.update({"fusion_state": "already_fused", "fusion_wave": "r1_existing", "selection_tier": "L1_existing"})
            rec.setdefault("direction", "fwd")
        all_tunable.append(rec)

    for fc in fusion_candidates:
        if not _tunable(fc):
            continue
        is3 = fc["fusion_dim"] == "3d"
        fc_exist = bool(fc.get("already_declared")) or (str(fc.get("id")) == "auto_fuse3d_fsdp2_fp8_allgather" and bool(set(fc.get("files") or ()) & existing_fused_files))
        eff_dir = _eff_dir(fc)
        eff_tier = "L1_existing" if fc_exist else str(fc.get("selection_tier") or "L2_oss_pattern")
        entry: dict[str, Any] = {
            "id": fc["id"], "name": fc["name"], "phase": 5 if is3 else 3, "layer_stage": "fused_3d" if is3 else "fused_2d",
            "depends_targets": sorted({str(x) for x in (fc.get("source_ops") or ()) if str(x)} | set(coupled_2d.get(str(fc["id"]), ()))),
            "layer": "shared_base" if fc["fan_in"] >= 2 else "model_exclusive", "bucket": fc["bucket"],
            "base_class": "fusion_candidate", "category": "comm_3d" if is3 else "onchip_coupled",
            "precision": str(fc.get("precision") or "bf16").lower(), "track": "backward_tol" if eff_dir == "bwd" else str(fc.get("track") or "forward_0ulp"),
            "l2_regime": str(fc.get("l2_regime") or "cold_l2").lower(), "small_m_latency": bool(fc.get("small_m_latency", False)),
            "bench_op": str(fc.get("bench_op") or ""), "priority": fc["priority"], "fan_in": fc["fan_in"], "models": fc["models"],
            "files": list(fc.get("files") or ()), "source_ops": list(fc.get("source_ops") or ()), "gap_note": fc["rationale"],
            "status": fc["status"], "source_kind": f"fusion_{fc['fusion_dim']}", "fusion_state": "already_fused" if fc_exist else "unfused",
            "fusion_wave": "r1_existing" if fc_exist else str(fc.get("fusion_wave") or "r1_oss_baseline"),
            "selection_tier": eff_tier, "direction": eff_dir,
        }
        for k in ("fusion_kind", "chain_ops", "subsumed_pairs", "reuse_kernel", "oss_ref", "oss_role", "native_0ulp", "ulp_constraint", "min_arch", "saving_kind", "saved_for_backward", "trace_kernels"):
            if fc.get(k) is not None and not (k == "oss_role" and eff_tier != "L2_oss_pattern"):
                entry[k] = fc[k]
        if fc.get("pair_share_pct") is not None:
            entry["pair_share_pct"] = float(fc["pair_share_pct"])
        if fc.get("est_total_saved_us") is not None:
            entry["est_delta_t_us"], entry["est_total_saved_us"] = float(fc["est_delta_t_us"]), float(fc["est_total_saved_us"])
        if "has_branch" in fc:
            entry["has_branch"], entry["branch_consumers"] = bool(fc["has_branch"]), list(fc.get("branch_consumers") or ())
        all_tunable.append(entry)

    for ex in exclusive_entries:
        if not _tunable(ex):
            continue
        st = str(ex.get("layer_stage") or ("fused_2d" if ex.get("bucket") == "fused_2d" else "base_2d"))
        rec_ex: dict[str, Any] = {**ex, "phase": 3 if st == "fused_2d" else 2, "layer_stage": st, "depends_targets": list(ex.get("depends_targets") or ()) if st == "fused_2d" else [], "source_kind": "model_exclusive"}
        if st == "fused_2d" and (set(ex.get("files") or ()) & existing_fused_files):
            rec_ex.update({"fusion_state": "already_fused", "fusion_wave": "r1_existing", "selection_tier": "L1_existing", "direction": "fwd"})
        all_tunable.append(rec_ex)

    for entry in all_tunable:
        if entry.get("layer_stage") in ("fused_2d", "fused_3d"):
            suit = evaluate_gpu_precision_suitability(entry, gpu, gpu_spec)
            entry["gpu_suitability"] = suit
            if not suit.get("arch_compatible", True):
                entry["status"], entry["skip_reason"] = "skip", "arch_incompatible"

    by_id = {str(x["id"]): x for x in all_tunable}
    active_ids = {cid for cid, x in by_id.items() if x.get("status") != "skip"}
    f2_list = [x for x in all_tunable if x["layer_stage"] == "fused_2d" and x.get("status") != "skip"]
    b3_list = [x for x in all_tunable if x["layer_stage"] == "base_3d" and x.get("status") != "skip"]
    for entry in all_tunable:
        st = entry["layer_stage"]
        raw = [d for d in (entry.get("depends_targets") or ()) if d in active_ids and d != str(entry["id"])]
        if st in ("base_2d", "base_3d"):
            entry["depends_targets"] = []
        elif st == "fused_2d":
            entry["depends_targets"] = sorted(d for d in raw if by_id[d]["layer_stage"] == "base_2d")
        else:
            e_axes, e_mods, e_dir = _target_axes(entry), set(entry.get("models") or ()), _eff_dir(entry)
            allowed = {d for d in raw if by_id[d]["layer_stage"] in ("base_2d", "base_3d", "fused_2d")} | {str(b3["id"]) for b3 in b3_list if _target_axes(b3) & e_axes}
            c2 = {d for d in allowed if by_id[d]["layer_stage"] == "base_2d"}
            if c2:
                for f2 in f2_list:
                    f2_mods = set(f2.get("models") or ())
                    f2_deps = {d for d in (f2.get("depends_targets") or ()) if d in active_ids}
                    if (str(f2["id"]) == "common_ep_tree" and "tp" not in e_axes) or _eff_dir(f2) != e_dir or (len(e_mods) >= 2 and len(f2_mods) == 1):
                        continue
                    if f2_deps and f2_deps.issubset(c2) and (not e_mods or not f2_mods or (e_mods & f2_mods)):
                        allowed.add(str(f2["id"]))
            entry["depends_targets"] = sorted(allowed)

    compute_unblocks_and_sort(all_tunable, skip_excluded=True)
    pinned, p0_fan = explicit_prio_ids or set(), max(2, total_models // 2)
    dep_files = {str(x["id"]): list(x.get("files") or ()) for x in all_tunable}
    for entry in all_tunable:
        if str(entry["id"]) not in pinned:
            unb, fan, tpct = int(entry.get("unblocks_count", 0)), int(entry.get("fan_in", 0)), float(entry.get("pair_share_pct") or 0.0)
            entry["priority"] = "P0" if (unb >= 2 or fan >= p0_fan or tpct >= 5.0) else ("P2" if (unb == 0 and fan <= 1 and entry.get("source_kind") != "shared_base") else "P1")
        place, reason = compute_recommended_placement(entry, pkg_name=pkg_name, dep_files_by_id=dep_files)
        entry.update({"recommended_placement": place, "recommended_file": compute_recommended_file(entry, place), "placement_reason": reason})
    compute_unblocks_and_sort(all_tunable, skip_excluded=True)
    return all_tunable


def build_dependency_plan(
    repo_root: Path | str, *, package: str | None = None, topology_path: Path | str | None = None,
    gpu: str = "b200", gaps_path: Path | str | None = None, trace_path: Path | str | None = None,
    extra_candidates_path: Path | str | None = None, skip_fusion: bool = False,
) -> dict[str, Any]:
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
    kernels_prefix = f"{pkg_name}.{kernels_sub.replace('/', '.')}."
    shared_roots, skip_dirs = set(topo.get("shared_kernel_dirs") or DEFAULT_SHARED_ROOTS), set(topo.get("skip_kernel_dirs") or ["utils"])

    raw_models = topo.get("models")
    models_map = (
        {str(m["id"]): {"id": str(m["id"]), "name": str(m.get("name") or m["id"]), "aliases": list(m.get("aliases") or [str(m["id"])]), "kernel_dir": m.get("kernel_dir") or str(m["id"]), "shared_family_with": list(m.get("shared_family_with") or ())} for m in raw_models}
        if isinstance(raw_models, list) and raw_models
        else _auto_discover_models(pkg_dir, pkg_dir / kernels_sub, shared_roots, repo_root=root)
    )
    aliases = {mid: tuple(str(a) for a in m["aliases"]) for mid, m in models_map.items()}
    graph = _build_package_import_graph(root, pkg_dir, pkg_name, kernels_sub=kernels_sub, explicit_hubs_raw=list(topo.get("non_spreading_hubs") or ()), model_aliases=aliases)

    gaps: dict[str, dict[str, Any]] = dict(topo.get("gaps") or {}) if isinstance(topo.get("gaps"), dict) else {}
    if gaps_path:
        gp = Path(gaps_path).resolve()
        if not gp.is_file():
            raise FileNotFoundError(f"Gaps file not found: {gp}")
        if isinstance(rg := load_structured(gp), dict):
            gaps.update(rg.get("gaps", rg))

    shared, claimed = _discover_shared_modules(root, graph, models_map, aliases, topo, gaps, kernels_prefix=kernels_prefix, shared_roots=shared_roots, skip_dirs=skip_dirs)
    exclusive = _discover_exclusive_modules(graph, models_map, topo, gaps, claimed, kernels_prefix=kernels_prefix)
    zero_topo = not bool(topology_path)
    mined = (
        {
            "fusion_candidates": [], "couplings_2d_to_3d": [], "existing_fused_kernels": [],
            "parallel_specs": [], "static_fusion_mining": {"candidates": []},
            "auto_3d_fusions": [], "trace_mining": None,
        }
        if skip_fusion
        else _collect_fusions_and_couplings(root, pkg_dir, pkg_name, graph, models_map, aliases, shared, exclusive, topo, gaps, shared_roots=shared_roots, zero_topology_mode=zero_topo, trace_path=trace_path, extra_candidates_path=extra_candidates_path, target_arch=gpu_arch_family(gpu_spec))
    )
    pinned = {str(k) for k, v in gaps.items() if isinstance(v, dict) and v.get("priority")} | {str(it["id"]) for sec in ("shared_modules", "model_exclusive", "fusion_candidates") for it in (topo.get(sec) or ()) if isinstance(it, dict) and it.get("id") and it.get("priority")}
    all_tunable = _assemble_and_enforce_dag(root, pkg_name, graph, shared, exclusive, mined["fusion_candidates"], mined["couplings_2d_to_3d"], existing_fused_kernels=mined["existing_fused_kernels"], total_models=len(models_map), explicit_prio_ids=pinned, gpu=canon_gpu, gpu_spec=gpu_spec)
    arch_fam = gpu_arch_family(gpu_spec)
    exp_ledger = load_experience_ledger(root / DEFAULT_LEDGER_RELPATH)
    for entry in all_tunable:
        if entry.get("layer_stage") in ("fused_2d", "fused_3d") and str(entry.get("fusion_state") or "unfused") == "unfused":
            if (exp := lookup_fusion_outcome(exp_ledger, str(entry["id"]), arch_fam)) is not None:
                entry["experience_verdict"] = str(exp["verdict"])
                entry["experience_arch"] = str(exp.get("arch_family") or arch_fam)
                if exp["verdict"] == "rejected_low_roi":
                    entry["experience_note"] = str(exp.get("reason") or f"Previously rejected low ROI on {arch_fam}")
                else:
                    entry["experience_note"] = f"Verified on {arch_fam} ({exp.get('best_speedup', 1.0)}x)"
    cov = audit_kernel_coverage(root, pkg_dir, pkg_name, all_tunable, mined["trace_mining"], shared_roots=shared_roots)

    return {
        "schema_version": 1, "gpu": canon_gpu, "repo_root": str(root), "package": pkg_name,
        "derivation_mode": "zero_topology_ast_parallel" if zero_topo else "topology_plus_live_ast",
        "explicit_hubs": list(graph.get("explicit_hubs") or ()),
        "stats": {
            "total_py_modules": len(graph["known"]), "pruned_hubs": len(graph["hubs"]), "models": len(models_map),
            "shared_modules": len(shared), "model_exclusive_groups": len(exclusive),
            "couplings_2d_to_3d": len(mined["couplings_2d_to_3d"]), "fusion_candidates": len(mined["fusion_candidates"]),
            "existing_fused_kernels": len(mined["existing_fused_kernels"]),
            "l1_existing_targets": sum(1 for c in all_tunable if c.get("selection_tier") == "L1_existing"),
            "l2_oss_baseline_targets": sum(1 for c in all_tunable if c.get("selection_tier") == "L2_oss_pattern" and c.get("oss_role") == "baseline"),
            "l2_oss_reference_targets": sum(1 for c in all_tunable if c.get("selection_tier") == "L2_oss_pattern" and c.get("oss_role") == "reference"),
            "l3_self_mined_targets": sum(1 for c in all_tunable if c.get("selection_tier") in ("L3_ast_rule", "L3_trace")),
            "backward_tol_targets": sum(1 for c in all_tunable if _eff_dir(c) == "bwd"),
            "arch_skipped_targets": sum(1 for c in all_tunable if c.get("skip_reason") == "arch_incompatible"),
            "static_ast_2d_fusions": len(mined["static_fusion_mining"].get("candidates", ())),
            "parallel_derived_3d_fusions": sum(1 for c in mined["auto_3d_fusions"] if c.get("fusion_dim") == "3d"),
            "tunable_candidates": sum(1 for c in all_tunable if c.get("status") != "skip"),
            "uncovered_kernels": len(cov["uncovered_kernel_files"]) + len(cov["uncovered_integration_kernels"]),
        },
        "models": list(models_map.values()), "parallel_specs": mined["parallel_specs"],
        "shared_modules": shared, "model_exclusive": exclusive, "existing_fused_kernels": mined["existing_fused_kernels"],
        "couplings_2d_to_3d": mined["couplings_2d_to_3d"],
        "comm_boundary_map": _discover_comm_boundary_map(root, pkg_dir, pkg_name, aliases),
        "coverage_audit": cov, "fusion_candidates": mined["fusion_candidates"],
        "static_fusion_mining": mined["static_fusion_mining"], "trace_mining": mined["trace_mining"],
        "candidates_ordered": all_tunable,
    }
