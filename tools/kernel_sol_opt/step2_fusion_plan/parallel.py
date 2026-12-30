# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Layer 3: Parallelism-driven 3D comm/fusion derivation and comm-boundary mapping."""
from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

from tools.kernel_sol_opt.step2_fusion_plan.fusion_mine import (
    KNOWN_3D_OSS_PATTERNS,
    _COMM_CALL_RE,
    _call_target_name,
    _classify_call_op,
    resolve_l2_oss_role,
)
from tools.kernel_sol_opt.step1_topology.graph import _infer_models_from_name, _normalize_model_id, _walk_py_files

_YAML_INT_KEYS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("tp", re.compile(r"^\s*tensor_model_parallel_size\s*:\s*(\d+)")),
    ("ep", re.compile(r"^\s*expert_parallel_size\s*:\s*(\d+)")),
    ("nnodes", re.compile(r"^\s*nnodes\s*:\s*(\d+)")),
    ("fsdp", re.compile(r"^\s*fsdp_size\s*:\s*(\d+)")),
    ("cp", re.compile(r"^\s*context_parallel_size\s*:\s*(\d+)")),
    ("sp", re.compile(r"^\s*(?:ulysses_(?:sequence_)?|sequence_)parallel_size\s*:\s*(\d+)")),
    ("pp", re.compile(r"^\s*pipeline_model_parallel_size\s*:\s*(\d+)")),
)
_CODE_PARALLEL_SIGNALS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("tp", re.compile(r"(tp_tree|row_parallel_tree|tp_allreduce)", re.IGNORECASE)),
    ("ep", re.compile(r"(ep_all2all|ep_tree|ep_hier)", re.IGNORECASE)),
    ("cp", re.compile(r"(ring_attn|context_parallel_attn|cp_ring_p2p)", re.IGNORECASE)),
    ("sp", re.compile(r"(ulysses_sp|sequence_parallel_allgather|sp_all_gather)", re.IGNORECASE)),
)
_ARM_REF_RE = re.compile(r"^\s*-\s*arms/([a-zA-Z0-9_.-]+)")


def _parse_impact_selector_specs(repo_root: Path) -> dict[str, dict[str, Any]]:
    sel = repo_root / "tools" / "impact_test_selector.py"
    if not sel.is_file():
        return {}
    try:
        tree = ast.parse(sel.read_text(encoding="utf-8", errors="ignore"))
    except SyntaxError:
        return {}
    for node in tree.body:
        val = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "_MODEL_STANDALONE_SPECS":
            val = node.value
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "_MODEL_STANDALONE_SPECS" for t in node.targets):
            val = node.value
        if val is not None:
            try:
                parsed = ast.literal_eval(val)
                return parsed if isinstance(parsed, dict) else {}
            except Exception:
                return {}
    return {}


def _scan_yaml_axes(fp: Path) -> tuple[dict[str, int], list[str]]:
    axes: dict[str, int] = {}
    parents: list[str] = []
    for raw in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.split("#", 1)[0]
        if not line.strip():
            continue
        if pm := _ARM_REF_RE.match(line):
            parents.append(pm.group(1).removesuffix(".yaml"))
        for ax, pat in _YAML_INT_KEYS:
            if m := pat.match(line):
                v = int(m.group(1))
                if v > axes.get(ax, 1):
                    axes[ax] = v
    return axes, parents


def _discover_model_parallel_specs(repo_root: Path, pkg_dir: Path, models_map: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    aliases = {mid: tuple(str(a) for a in m["aliases"]) for mid, m in models_map.items()}
    zero_axes = ("tp", "ep", "nnodes", "fsdp", "cp", "sp", "pp")
    specs: dict[str, dict[str, Any]] = {
        mid: {**{k: 1 for k in zero_axes}, "active_axes": {k: 1 for k in zero_axes}, "code_capable_axes": {}, "dual_stream_moe": False, "sources": [], "axis_call_sites": {}}
        for mid in models_map
    }

    def _bump(mid: str, key: str, val: int, src: str, *, active: bool = True) -> None:
        if mid not in specs or val <= 1:
            return
        if active:
            specs[mid][key] = max(int(specs[mid][key]), int(val))
            specs[mid]["active_axes"][key] = max(int(specs[mid]["active_axes"][key]), int(val))
        else:
            specs[mid]["code_capable_axes"][key] = max(int(specs[mid]["code_capable_axes"].get(key, 1)), int(val))
        if src not in specs[mid]["sources"]:
            specs[mid]["sources"].append(src)
        sites = specs[mid]["axis_call_sites"].setdefault(key, [])
        if src not in sites:
            sites.append(src)

    raw_arms, arm_parents = {}, {}
    arms_dir = repo_root / "configs" / "rl" / "arms"
    if arms_dir.is_dir():
        for fp in sorted(arms_dir.glob("*.yaml")):
            raw_arms[fp.stem], arm_parents[fp.stem] = _scan_yaml_axes(fp)

    def _resolve_arm(name: str, seen: set[str] | None = None) -> dict[str, int]:
        vis = set(seen or ())
        if name in vis or name not in raw_arms:
            return {}
        vis.add(name)
        merged: dict[str, int] = {}
        for p in arm_parents.get(name, ()):
            for k, v in _resolve_arm(p, vis).items():
                merged[k] = max(merged.get(k, 1), v)
        for k, v in raw_arms[name].items():
            merged[k] = max(merged.get(k, 1), v)
        return merged

    arm_defaults = {name: _resolve_arm(name) for name in raw_arms}

    for raw_mid, row in _parse_impact_selector_specs(repo_root).items():
        mid = _normalize_model_id(str(raw_mid))
        if mid in specs and isinstance(row, dict):
            _bump(mid, "tp", int(row.get("vllm_tp", 1) or 1), "tools/impact_test_selector.py")
            _bump(mid, "nnodes", int(row.get("sft_nnodes", 1) or 1), "tools/impact_test_selector.py")

    for sub in ("models", "recipes"):
        cdir = repo_root / "configs" / "rl" / sub
        if not cdir.is_dir():
            continue
        for fp in sorted(cdir.glob("*.yaml")):
            if not (hits := _infer_models_from_name(fp.stem, aliases)):
                continue
            rel = fp.relative_to(repo_root).as_posix()
            axes, arms = _scan_yaml_axes(fp)
            for arm in arms:
                for ax, val in (arm_defaults.get(arm) or {}).items():
                    for mid in hits:
                        _bump(mid, ax, val, f"configs/rl/arms/{arm}.yaml")
            for ax, val in axes.items():
                for mid in hits:
                    _bump(mid, ax, val, rel)

    for sub in ("transformers", "vllm", "veomni"):
        sdir = pkg_dir / "integrations" / sub
        if not sdir.is_dir():
            continue
        for fp in _walk_py_files(sdir):
            rel = fp.relative_to(repo_root).as_posix()
            if not (hits := _infer_models_from_name(rel, aliases)):
                continue
            try:
                tree = ast.parse(fp.read_text(encoding="utf-8", errors="ignore"))
            except SyntaxError:
                continue
            syms: list[str] = []
            for n in ast.walk(tree):
                if isinstance(n, ast.ImportFrom):
                    if n.module:
                        syms.append(n.module)
                    syms.extend(a.name for a in n.names)
                elif isinstance(n, ast.Import):
                    syms.extend(a.name for a in n.names)
                elif isinstance(n, ast.Call) and (cn := _call_target_name(n)):
                    syms.append(cn)
            blob = " ".join(syms)
            for ax, pat in _CODE_PARALLEL_SIGNALS:
                if pat.search(blob):
                    for mid in hits:
                        _bump(mid, ax, 2, rel, active=False)
            if re.search(r"(moe_streams|run_on_aux_stream|_SharedOverlapCarrier|shared_expert_stream)", blob):
                for mid in hits:
                    specs[mid]["dual_stream_moe"] = True
                    sites = specs[mid]["axis_call_sites"].setdefault("dual_stream_moe", [])
                    if rel not in sites:
                        sites.append(rel)
    return specs


def derive_parallel_3d_candidates(
    parallel_specs: dict[str, dict[str, Any]],
    shared_entries: list[dict[str, Any]],
    *,
    exclusive_entries: list[dict[str, Any]] | None = None,
    fsdp_fp8_ag_models: list[str] | None = None,
    repo_root: Path | None = None,
    pkg_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Derive caller-grounded 3D targets (3D-only ``files[]``) and 2D->3D coupling edges."""
    def _find(pat_str: str, *, is3d: bool) -> list[dict[str, Any]]:
        pat = re.compile(pat_str, re.IGNORECASE)
        return [s for s in shared_entries if (s.get("category") == "comm_3d") is is3d and pat.search(f"{s.get('id', '')} {s.get('name', '')} {' '.join(s.get('files') or ())}")]

    s2_lin, s2_norm, s2_fp8 = _find(r"(linear|sm100_core|\bgemm\b)", is3d=False), _find(r"(rms_?norm)", is3d=False), _find(r"(fp8)", is3d=False)
    s2_fp8q, s2_moe, s2_attn = _find(r"(fp8_quant|mxfp8|fp8/quant)", is3d=False), _find(r"(moe|swiglu)", is3d=False), _find(r"(fa4|attn|mla|qsa)", is3d=False)
    s3_tp, s3_ep, s3_hier = _find(r"(tp_tree|tp_allreduce)", is3d=True), _find(r"(ep_all2all|ep_tree)", is3d=True), _find(r"(ep_hier|rail_ib)", is3d=True)
    excl_list = list(exclusive_entries or [])

    def _ids_files(entries: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
        return [str(e["id"]) for e in entries if e.get("id")], sorted({f for e in entries for f in (e.get("files") or ())})

    fusions: list[dict[str, Any]] = []
    couplings: list[dict[str, Any]] = []

    def _couple(from_entries: list[dict[str, Any]], to_ids: list[str], reason: str, models: list[str], *, to_dir: str = "fwd") -> None:
        for tid in to_ids:
            for fe in from_entries:
                fid = str(fe["id"])
                fe_dir = str(fe.get("direction") or ("bwd" if str(fe.get("track") or "") == "backward_tol" else "fwd")).lower()
                if fe.get("category") == "comm_3d" or fid == tid or (to_dir == "fwd" and fe_dir == "bwd"):
                    continue
                couplings.append({"from_2d": fid, "to_3d": tid, "reason": reason, "models": models, "evidence": "parallel_spec_derived"})

    def _add(
        fid: str, name: str, *, models: list[str], source_ops: list[str], files: list[str], rationale: str,
        bench_op: str = "dist_p2p", precision: str = "bf16", direction: str = "fwd", fusion_dim: str = "3d",
        screen: str = "comm_overlap", priority: str | None = None, evidence: str = "parallel_spec_derived",
        oss_key: str | None = None, tier: str | None = None,
    ) -> str:
        pat = KNOWN_3D_OSS_PATTERNS.get(oss_key or "") if oss_key else None
        eff_tier = tier or ("L2_oss_pattern" if pat else "L3_ast_rule")
        use_pat = pat if (pat and eff_tier == "L2_oss_pattern") else None
        native = bool(use_pat.get("native_0ulp", True)) if use_pat else None
        eff_track = "backward_tol" if direction == "bwd" else "forward_0ulp"
        fusions.append({
            "id": fid, "name": name, "fusion_dim": fusion_dim,
            "fusion_wave": "r1_existing" if eff_tier == "L1_existing" else ("r1_oss_baseline" if eff_tier == "L2_oss_pattern" else "r1_candidate"),
            "selection_tier": eff_tier, "direction": direction, "native_0ulp": native,
            "oss_role": resolve_l2_oss_role(native, direction=direction, track=eff_track)[0] if use_pat else None,
            "oss_ref": (use_pat or {}).get("oss_ref"), "ulp_constraint": (use_pat or {}).get("ulp_constraint"),
            "min_arch": "sm90", "bucket": "fused_3d" if fusion_dim == "3d" else "fused_2d",
            "precision": precision, "track": eff_track, "l2_regime": "cold_l2", "small_m_latency": False,
            "bench_op": bench_op, "screen": screen, "priority": priority or ("P0" if len(models) >= 2 else "P1"),
            "source_ops": sorted(set(source_ops)), "files": sorted(set(files)) or ["tools/kernel_sol_opt/step3_auto_opt/comm_3d.py"],
            "models": models, "fan_in": len(models), "evidence": evidence, "rationale": rationale, "status": "candidate",
        })
        return fid

    if tp_m := [m for m, sp in parallel_specs.items() if int(sp.get("tp", 1)) > 1]:
        lin_ids, _ = _ids_files(s2_lin + s2_norm)
        tp_ids, tp_files = _ids_files(s3_tp)
        f1 = _add("auto_fuse3d_tp_ar_residual_norm", "Parallel-Derived 3D Fuse: TP AllReduce + Residual + RMSNorm", models=tp_m, source_ops=tp_ids + lin_ids[:3], files=tp_files, bench_op="tp_tree", oss_key="tp_ar_res_norm_quant", rationale=f"Derived from TP>1 models ({', '.join(tp_m)}): overlap/fuse TP AllReduce with residual+RMSNorm")
        f2 = _add("auto_fuse3d_tp_gemm_rs_bwd", "L2 OSS 3D Bwd Fuse: TP dW/dX GEMM + ReduceScatter Overlap", models=tp_m, source_ops=tp_ids + lin_ids[:3], files=tp_files, bench_op="tp_tree", direction="bwd", oss_key="gemm_reduce_scatter", rationale=f"Derived from TP>1 models ({', '.join(tp_m)}): backward_tol relaxes 0-ULP so Flux GEMM+RS works directly as baseline")
        tp_base = [str(e["id"]) for e in s3_tp if str(e.get("bucket") or "") == "fused_3d"]
        _couple(s2_lin + s2_norm + s2_fp8q, tp_base + [f1], "TP>1 coupling: 2D linear/norm/quant SM occupancy & epilogue changes shift TP AllReduce overlap", tp_m, to_dir="fwd")
        _couple(s2_lin + s2_norm + s2_fp8q, [f2], "TP>1 coupling: 2D linear/norm/quant SM occupancy & epilogue changes shift TP AllReduce overlap", tp_m, to_dir="bwd")

    if ep_m := [m for m, sp in parallel_specs.items() if int(sp.get("ep", 1)) > 1]:
        fp8_ids, _ = _ids_files(s2_fp8q + s2_moe)
        ep_ids, ep_files = _ids_files(s3_ep)
        f1 = _add("auto_fuse3d_ep_dispatch_fp8_gemm", "Parallel-Derived 3D Fuse: EP All-to-All Dispatch + FP8 Quant/MoE", models=ep_m, source_ops=ep_ids + fp8_ids[:3], files=ep_files, bench_op="ep_all2all", precision="fp8", oss_key="ep_dispatch_fp8_gemm", rationale=f"Derived from EP>1 models ({', '.join(ep_m)}): pipeline/fuse EP dispatch with FP8 quant+MoE GEMM")
        f2 = _add("auto_fuse3d_ep_down_combine", "L2 OSS 3D Fuse: MoE Down + EP All-to-All Combine + Unpermute", models=ep_m, source_ops=ep_ids + fp8_ids[:3], files=ep_files, bench_op="ep_all2all", precision="fp8", oss_key="ep_down_combine", rationale=f"L2 OSS pattern (Flux COMET / DeepEP combine_v2) for EP>1 models ({', '.join(ep_m)}): forward needs fixed top-k slot buffer; backward direct baseline")
        _couple(s2_fp8q + s2_moe, [str(e["id"]) for e in s3_ep if str(e.get("bucket") or "") == "fused_3d"] + [f1, f2], "EP>1 coupling: 2D FP8 quant/MoE kernel changes alter EP All2All compute/comm overlap ratio", ep_m)

    if hier_m := [m for m, sp in parallel_specs.items() if int(sp.get("ep", 1)) > 1 and int(sp.get("nnodes", 1)) > 1]:
        h_ids, h_files = _ids_files(s3_hier + s3_ep)
        fp8_ids, _ = _ids_files(s2_fp8q + s2_moe)
        f1 = _add("auto_fuse3d_ep_hier_nvlink_ib", "Parallel-Derived 3D Fuse: Cross-Node Hierarchical EP (NVLink + IB)", models=hier_m, source_ops=h_ids + fp8_ids[:2], files=h_files, bench_op="ep_hier", precision="fp8", priority="P0", rationale=f"Config-derived multi-node EP ({', '.join(hier_m)}): hierarchical NVLink+IB rail overlap")
        _couple(s2_fp8q + s2_moe, [str(e["id"]) for e in s3_hier] + [f1], "Multi-node EP coupling: 2D FP8 quant/MoE speed changes shift NVLink+IB hierarchical overlap", hier_m)

    if cp_m := [m for m, sp in parallel_specs.items() if int(sp.get("cp", 1)) > 1]:
        f1 = _add("auto_fuse3d_cp_ring_attn", "Parallel-Derived 3D Fuse: CP Ring P2P + Attention Overlap", models=cp_m, source_ops=_ids_files(s2_attn)[0][:3], files=[], oss_key="cp_ring_ulysses_attn", rationale=f"Derived from CP>1 models ({', '.join(cp_m)}): overlap KV ring P2P with Attention")
        _couple(s2_attn, [f1], "CP>1 coupling: 2D Attention latency changes shift KV ring P2P overlap window", cp_m)

    if sp_m := [m for m, sp in parallel_specs.items() if int(sp.get("sp", 1)) > 1]:
        sp_sites = sorted({s for m in sp_m for s in (parallel_specs.get(m, {}).get("axis_call_sites", {}).get("sp") or ())})
        if any(re.search(r"(ple|sconv|conv)", s, re.IGNORECASE) for s in sp_sites):
            ple_ex = [ex for ex in excl_list if any(m in (ex.get("models") or ()) for m in sp_m) or any("ple" in f for f in (ex.get("files") or ()))]
            f1 = _add("auto_fuse3d_sp_allgather_ple_sconv", "Parallel-Derived 3D Fuse: SP AllGather + PLE ShortConv", models=sp_m, source_ops=_ids_files(ple_ex)[0][:2], files=sp_sites, priority="P1", oss_key="allgather_gemm", evidence="parallel_spec_caller_grounded", rationale=f"Grounded at {', '.join(sp_sites)}: sp_all_gather feeds PLE short-conv")
            _couple(ple_ex, [f1], "SP-PLE coupling: PLE short-conv kernel changes alter SP AllGather overlap", sp_m)
        else:
            f1 = _add("auto_fuse3d_sp_allgather_attn", "Parallel-Derived 3D Fuse: SP AllGather + Attention Overlap", models=sp_m, source_ops=_ids_files(s2_attn)[0][:3], files=sp_sites, priority="P1", evidence="parallel_spec_caller_grounded", rationale=f"Derived from SP>1 models ({', '.join(sp_m)})")
            _couple(s2_attn, [f1], "SP>1 coupling: Attention overlap with SP AllGather", sp_m)

    fp8_models = {m for e in s2_fp8 for m in (e.get("models") or ())}
    fsdp_union = set(fsdp_fp8_ag_models or ()) | {m for m, sp in parallel_specs.items() if int(sp.get("fsdp", 1)) > 1 and m in fp8_models}
    if fsdp_m := [m for m in parallel_specs if m in fsdp_union]:
        cand = (pkg_dir / "integrations" / "veomni" / "fp8_all_gather.py") if (pkg_dir and repo_root) else None
        fsdp_files = [cand.relative_to(repo_root).as_posix()] if (cand and cand.is_file() and repo_root) else []
        f1 = _add("auto_fuse3d_fsdp2_fp8_allgather", "Parallel-Derived 3D Fuse: FSDP2 FP8 Weight All-Gather Overlap", models=fsdp_m, source_ops=_ids_files(s2_fp8)[0][:3], files=fsdp_files, precision="fp8", tier="L1_existing" if fsdp_files else "L3_ast_rule", evidence="parallel_spec_caller_grounded" if fsdp_fp8_ag_models else "parallel_spec_derived", rationale=f"AST-grounded 0-ULP veomni/fp8_all_gather models ({', '.join(fsdp_m)}): overlap FP8 weight All-Gather")
        _couple(s2_fp8, [f1], "FSDP2 FP8 coupling: 2D FP8 compute & quant changes alter FSDP2 weight All-Gather hiding ratio", fsdp_m)

    if dual_m := [m for m, sp in parallel_specs.items() if bool(sp.get("dual_stream_moe", False))]:
        dual_files = {s for m in dual_m for s in (parallel_specs.get(m, {}).get("axis_call_sites", {}).get("dual_stream_moe") or ())}
        if pkg_dir and repo_root and (ms := pkg_dir / "integrations" / "vllm" / "moe_streams.py").is_file():
            dual_files.add(ms.relative_to(repo_root).as_posix())
        _add("auto_fuse2d_moe_dual_stream_overlap", "Intra-GPU 2D Stream Overlap: MoE Shared + Routed Dual-Stream", models=dual_m, source_ops=_ids_files(s2_moe)[0][:2], files=sorted(dual_files), bench_op="", fusion_dim="2d", screen="stream_overlap", priority="P1", oss_key="tbo_dbo_overlap", tier="L2_oss_pattern", evidence="parallel_spec_caller_grounded", rationale=f"Single-GPU dual CUDA stream overlap in {', '.join(sorted(dual_files)[:2])} (2D SM scheduling, not cross-GPU 3D comm)")

    dedup: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for c in couplings:
        if (k := (c["from_2d"], c["to_3d"])) not in seen:
            seen.add(k)
            dedup.append(c)
    return fusions, dedup


def classify_parallel_axes(text: str) -> set[str]:
    """Single-source parallel axis classifier shared by 3D boundary mapping and scope slicing."""
    txt = str(text or "").lower()
    if any(k in txt for k in ("fsdp2", "fp8_allgather", "fp8_all_gather", "fsdp", "veomni")):
        return {"fsdp2"}
    if any(k in txt for k in ("ple_sp", "sp_allgather", "seq_parallel", "sp_")):
        return {"sp"}
    if any(k in txt for k in ("cp_ring", "context_parallel", "ring_attn", "cp_")):
        return {"cp"}
    if "ep_tree" in txt:
        return {"ep", "hier_ep"}
    if any(k in txt for k in ("ep_hier", "hier_all2all", "hier_ep", "hier_nvlink")):
        return {"hier_ep"}
    if any(k in txt for k in ("all_to_all", "all2all", "ep_all2all", "ep_dispatch", "ep_down_combine", "ep_combine")) or re.search(r"(?:^|_)ep(?:_|$)", txt):
        return {"ep"}
    if any(k in txt for k in ("dist_p2p", "symm_p2p")):
        return {"tp", "ep", "hier_ep"}
    if any(k in txt for k in ("all_reduce", "allreduce", "reduce_scatter", "reducescatter", "tp_tree", "tp_ar", "tp_gemm_rs", "all_gather", "allgather", "tp.py")) or re.search(r"(?:^|_)tp(?:_|$)", txt):
        return {"tp"}
    return set()


def _discover_comm_boundary_map(repo_root: Path, pkg_dir: Path, pkg_name: str, model_aliases: dict[str, tuple[str, ...]]) -> list[dict[str, Any]]:
    int_dir = pkg_dir / "integrations"
    if not int_dir.is_dir():
        return []
    hits: list[dict[str, Any]] = []
    for py_path in sorted(int_dir.rglob("*.py")):
        if py_path.name == "__init__.py":
            continue
        try:
            src = py_path.read_text(encoding="utf-8", errors="ignore")
            if not _COMM_CALL_RE.search(src):
                continue
            tree = ast.parse(src, filename=str(py_path))
        except (OSError, SyntaxError):
            continue
        rel = py_path.relative_to(repo_root).as_posix()
        models = _infer_models_from_name(rel, model_aliases)
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if not (fn.name == "forward" or fn.name.endswith("_forward") or "all_gather" in fn.name or "all_reduce" in fn.name):
                continue
            seq: list[tuple[int, str, str | None, bool]] = []
            for stmt in fn.body:
                for node in sorted((n for n in ast.walk(stmt) if isinstance(n, ast.Call)), key=lambda n: (getattr(n, "lineno", 0), getattr(n, "col_offset", 0))):
                    if not (cname := _call_target_name(node)):
                        continue
                    is_comm = bool(_COMM_CALL_RE.search(cname))
                    op_fam = None if is_comm else _classify_call_op(cname)
                    if is_comm or op_fam:
                        seq.append((getattr(node, "lineno", 0), cname, op_fam, is_comm))
            for idx, (lineno, cname, _, is_comm) in enumerate(seq):
                if not is_comm:
                    continue
                axes = classify_parallel_axes(f"{cname} {rel}")
                axis = next((p for p in ("hier_ep", "ep", "cp", "sp", "fsdp2", "tp") if p in axes), "other")
                hits.append({
                    "file": rel, "line": lineno, "function": fn.name, "axis": axis, "comm_call": cname,
                    "pre_2d_op": next((seq[j][2] for j in range(idx - 1, -1, -1) if seq[j][2]), None),
                    "post_2d_op": next((seq[j][2] for j in range(idx + 1, len(seq)) if seq[j][2]), None),
                    "models": models,
                })
    return hits
