# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Layer 3: Parallelism-driven 3D comm/fusion derivation and comm-boundary mapping."""
from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

from tools.kernel_sol_opt.fusion_plan.fusion_mine import (
    _COMM_CALL_RE,
    _call_target_name,
    _classify_call_op,
    resolve_l2_oss_role,
)

# L2 3D OSS compute+communication fusion pattern library (Section 3.2/3.3).
KNOWN_3D_OSS_PATTERNS: dict[str, dict[str, Any]] = {
    "tp_ar_res_norm_quant": {
        "oss_ref": "FlashInfer trtllm_allreduce_fusion / vLLM / TokenWeave",
        "native_0ulp": True,
        "direction": "fwd",
        "ulp_constraint": "fixed reduction tree / static NVLS channel",
    },
    "gemm_reduce_scatter": {
        "oss_ref": "ByteDance Flux ATOMIC_GEMM_RS / Triton-Dist / PyTorch SymmMem",
        "native_0ulp": False,
        "direction": "bwd",
        "ulp_constraint": "fwd bans ATOMIC_GEMM_RS & unordered multimem.red; bwd direct baseline via backward_tol",
    },
    "allgather_gemm": {
        "oss_ref": "ByteDance Flux / Triton-Dist / PyTorch SymmMem / TE Userbuffers",
        "native_0ulp": True,
        "direction": "fwd",
        "ulp_constraint": "naturally 0-ULP with fixed GEMM tiles",
    },
    "ep_dispatch_fp8_gemm": {
        "oss_ref": "Flux COMET / DeepEP",
        "native_0ulp": True,
        "direction": "fwd",
        "ulp_constraint": "deterministic token scatter + fixed FP8 GEMM tiles",
    },
    "ep_down_combine": {
        "oss_ref": "Flux COMET / Triton-Dist moe_reduce_rs / DeepEP combine_v2",
        "native_0ulp": False,
        "direction": "fwd",
        "ulp_constraint": "fixed top-k slot buffer in fwd (ban arrival-order add); direct baseline in bwd",
    },
    "cp_ring_ulysses_attn": {
        "oss_ref": "TE FusedAttn / TorchTitan Ring-KV",
        "native_0ulp": True,
        "direction": "fwd",
        "ulp_constraint": "fixed ring step online softmax LSE merge",
    },
    "tbo_dbo_overlap": {
        "oss_ref": "SGLang TBO / vLLM DBO / DualPipe",
        "native_0ulp": True,
        "direction": "fwd",
        "ulp_constraint": "requires batch-invariant 0-ULP kernels",
    },
}
from tools.kernel_sol_opt.topology.graph import (
    _infer_models_from_name,
    _normalize_model_id,
    _walk_py_files,
)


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


def _parse_impact_selector_specs(repo_root: Path) -> dict[str, dict[str, Any]]:
    """Safely AST-parse ``_MODEL_STANDALONE_SPECS`` from ``tools/impact_test_selector.py`` if present."""
    sel = repo_root / "tools" / "impact_test_selector.py"
    if not sel.is_file():
        return {}
    try:
        tree = ast.parse(sel.read_text(encoding="utf-8", errors="ignore"))
    except SyntaxError:
        return {}
    for node in tree.body:
        val_node: ast.AST | None = None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "_MODEL_STANDALONE_SPECS":
            val_node = node.value
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "_MODEL_STANDALONE_SPECS":
                    val_node = node.value
                    break
        if val_node is not None:
            try:
                parsed = ast.literal_eval(val_node)
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                return {}
    return {}


def _discover_model_parallel_specs(
    repo_root: Path,
    pkg_dir: Path,
    models_map: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Extract per-model parallel dimensions splitting ``active_axes`` (YAML+arms) vs ``code_capable_axes`` (AST)."""
    model_aliases: dict[str, tuple[str, ...]] = {
        mid: tuple(str(a) for a in m["aliases"]) for mid, m in models_map.items()
    }
    specs: dict[str, dict[str, Any]] = {
        mid: {
            "tp": 1,
            "ep": 1,
            "nnodes": 1,
            "fsdp": 1,
            "cp": 1,
            "sp": 1,
            "pp": 1,
            "active_axes": {"tp": 1, "ep": 1, "nnodes": 1, "fsdp": 1, "cp": 1, "sp": 1, "pp": 1},
            "code_capable_axes": {},
            "dual_stream_moe": False,
            "sources": [],
            "axis_call_sites": {},
        }
        for mid in models_map
    }

    def _bump(mid: str, key: str, val: int, src: str, *, active: bool = True) -> None:
        if mid not in specs or val <= 1:
            return
        if active:
            if val > int(specs[mid][key]):
                specs[mid][key] = int(val)
            if val > int(specs[mid]["active_axes"][key]):
                specs[mid]["active_axes"][key] = int(val)
        else:
            prev_cc = int(specs[mid]["code_capable_axes"].get(key, 1))
            if val > prev_cc:
                specs[mid]["code_capable_axes"][key] = int(val)
            # Never promote unactivated code-capable branches (e.g. guarded SP/CP compatibility
            # paths) into active parallel specs; only config-declared active_axes trigger 3D targets.
        if src not in specs[mid]["sources"]:
            specs[mid]["sources"].append(src)
        sites = specs[mid]["axis_call_sites"].setdefault(key, [])
        if src not in sites:
            sites.append(src)

    # Pre-parse configs/rl/arms/*.yaml with recursive `extends: - arms/<base>` resolution
    raw_arm_axes: dict[str, dict[str, int]] = {}
    arm_parents: dict[str, list[str]] = {}
    arm_ref_re = re.compile(r"^\s*-\s*arms/([a-zA-Z0-9_.-]+)")
    arms_dir = repo_root / "configs" / "rl" / "arms"
    if arms_dir.is_dir():
        for fp in sorted(arms_dir.glob("*.yaml")):
            ax_vals: dict[str, int] = {}
            parents: list[str] = []
            for raw_line in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = raw_line.split("#", 1)[0]
                if not line.strip():
                    continue
                pm = arm_ref_re.match(line)
                if pm:
                    parents.append(pm.group(1).removesuffix(".yaml"))
                for axis, pat in _YAML_INT_KEYS:
                    m = pat.match(line)
                    if m:
                        v = int(m.group(1))
                        if v > ax_vals.get(axis, 1):
                            ax_vals[axis] = v
            raw_arm_axes[fp.stem] = ax_vals
            arm_parents[fp.stem] = parents

    def _resolve_arm_axes(name: str, seen: set[str] | None = None) -> dict[str, int]:
        vis = set(seen or ())
        if name in vis or name not in raw_arm_axes:
            return {}
        vis.add(name)
        merged: dict[str, int] = {}
        for p in arm_parents.get(name, ()):
            for k, v in _resolve_arm_axes(p, vis).items():
                if v > merged.get(k, 1):
                    merged[k] = v
        for k, v in raw_arm_axes[name].items():
            if v > merged.get(k, 1):
                merged[k] = v
        return merged

    arm_axis_defaults: dict[str, dict[str, int]] = {name: _resolve_arm_axes(name) for name in raw_arm_axes}

    # Source 1: tools/impact_test_selector.py (_MODEL_STANDALONE_SPECS)
    for raw_mid, row in _parse_impact_selector_specs(repo_root).items():
        mid = _normalize_model_id(str(raw_mid))
        if mid not in specs or not isinstance(row, dict):
            continue
        _bump(mid, "tp", int(row.get("vllm_tp", 1) or 1), "tools/impact_test_selector.py", active=True)
        _bump(mid, "nnodes", int(row.get("sft_nnodes", 1) or 1), "tools/impact_test_selector.py", active=True)

    # Source 2: configs/rl/{models,recipes}/*.yaml (incl. inherited `defaults: - arms/<arm>`)
    arm_ref_re = re.compile(r"^\s*-\s*arms/([a-zA-Z0-9_.-]+)")
    for sub in ("models", "recipes"):
        cfg_dir = repo_root / "configs" / "rl" / sub
        if not cfg_dir.is_dir():
            continue
        for fp in sorted(cfg_dir.glob("*.yaml")):
            hits = _infer_models_from_name(fp.stem, model_aliases)
            if not hits:
                continue
            rel = fp.relative_to(repo_root).as_posix()
            for raw_line in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = raw_line.split("#", 1)[0]
                if not line.strip():
                    continue
                am = arm_ref_re.match(line)
                if am:
                    arm_name = am.group(1).removesuffix(".yaml")
                    for axis, val in (arm_axis_defaults.get(arm_name) or {}).items():
                        for mid in hits:
                            _bump(mid, axis, val, f"configs/rl/arms/{arm_name}.yaml", active=True)
                for axis, pat in _YAML_INT_KEYS:
                    m = pat.match(line)
                    if m:
                        val = int(m.group(1))
                        for mid in hits:
                            _bump(mid, axis, val, rel, active=True)

    # Source 3: AST import/call inspection of actual collective primitives in integrations/
    # Recorded as `code_capable_axes` so conditional branches (e.g. qwen35 EP) never fake active config.
    for sub in ("transformers", "vllm", "veomni"):
        sdir = pkg_dir / "integrations" / sub
        if not sdir.is_dir():
            continue
        for fp in _walk_py_files(sdir):
            rel = fp.relative_to(repo_root).as_posix()
            hits = _infer_models_from_name(rel, model_aliases)
            if not hits:
                continue
            try:
                tree = ast.parse(fp.read_text(encoding="utf-8", errors="ignore"))
            except SyntaxError:
                continue
            symbols: list[str] = []
            for n in ast.walk(tree):
                if isinstance(n, ast.ImportFrom):
                    if n.module:
                        symbols.append(n.module)
                    symbols.extend(a.name for a in n.names)
                elif isinstance(n, ast.Import):
                    symbols.extend(a.name for a in n.names)
                elif isinstance(n, ast.Call):
                    cname = _call_target_name(n)
                    if cname:
                        symbols.append(cname)
            sym_blob = " ".join(symbols)
            for axis, pat in _CODE_PARALLEL_SIGNALS:
                if pat.search(sym_blob):
                    for mid in hits:
                        _bump(mid, axis, 2, rel, active=False)
            if re.search(r"(moe_streams|run_on_aux_stream|_SharedOverlapCarrier|shared_expert_stream)", sym_blob):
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
    """Derive caller-grounded 3D targets (3D-only ``files[]``!) and 2D->3D coupling edges."""
    def _find_shared_by_pat(pat_str: str, *, comm_3d_only: bool | None = None) -> list[dict[str, Any]]:
        pat = re.compile(pat_str, re.IGNORECASE)
        out: list[dict[str, Any]] = []
        for s in shared_entries:
            is3 = s.get("category") == "comm_3d"
            if comm_3d_only is True and not is3:
                continue
            if comm_3d_only is False and is3:
                continue
            if pat.search(f"{s.get('id', '')} {s.get('name', '')} {' '.join(s.get('files') or [])}"):
                out.append(s)
        return out

    shared_2d_linear = _find_shared_by_pat(r"(linear|sm100_core|\bgemm\b)", comm_3d_only=False)
    shared_2d_norm = _find_shared_by_pat(r"(rms_?norm)", comm_3d_only=False)
    shared_2d_fp8 = _find_shared_by_pat(r"(fp8)", comm_3d_only=False)
    shared_2d_fp8_quant = _find_shared_by_pat(r"(fp8_quant|mxfp8|fp8/quant)", comm_3d_only=False)
    shared_2d_moe = _find_shared_by_pat(r"(moe|swiglu)", comm_3d_only=False)
    shared_2d_attn = _find_shared_by_pat(r"(fa4|attn|mla|qsa)", comm_3d_only=False)
    shared_3d_tp = _find_shared_by_pat(r"(tp_tree|tp_allreduce)", comm_3d_only=True)
    shared_3d_ep = _find_shared_by_pat(r"(ep_all2all|ep_tree)", comm_3d_only=True)
    shared_3d_hier = _find_shared_by_pat(r"(ep_hier|rail_ib)", comm_3d_only=True)
    excl_list = list(exclusive_entries or [])

    def _ids_and_files(entries: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
        ids = [str(e["id"]) for e in entries if e.get("id")]
        files = sorted({f for e in entries for f in (e.get("files") or [])})
        return ids, files

    tp_models = [m for m, sp in parallel_specs.items() if int(sp.get("tp", 1)) > 1]
    ep_models = [m for m, sp in parallel_specs.items() if int(sp.get("ep", 1)) > 1]
    hier_models = [
        m for m, sp in parallel_specs.items()
        if int(sp.get("ep", 1)) > 1 and int(sp.get("nnodes", 1)) > 1
    ]
    cp_models = [m for m, sp in parallel_specs.items() if int(sp.get("cp", 1)) > 1]
    sp_models = [m for m, sp in parallel_specs.items() if int(sp.get("sp", 1)) > 1]
    # Union AST-grounded veomni/fp8_all_gather callers with all FP8 models running FSDP>1
    fp8_models = {m for e in shared_2d_fp8 for m in (e.get("models") or [])}
    fsdp_union = set(fsdp_fp8_ag_models or []) | {
        m for m, sp in parallel_specs.items() if int(sp.get("fsdp", 1)) > 1 and m in fp8_models
    }
    fsdp_models = [m for m in parallel_specs if m in fsdp_union]
    dual_moe_models = [m for m, sp in parallel_specs.items() if bool(sp.get("dual_stream_moe", False))]

    derived_fusions: list[dict[str, Any]] = []
    derived_couplings: list[dict[str, Any]] = []

    def _add_coupling(
        from_entries: list[dict[str, Any]],
        to_id: str,
        reason: str,
        models: list[str],
        *,
        to_direction: str = "fwd",
    ) -> None:
        want_dir = str(to_direction or "fwd").lower()
        for fe in from_entries:
            fid = str(fe["id"])
            if fe.get("category") == "comm_3d" or fid == to_id:
                continue
            fe_dir = str(fe.get("direction") or ("bwd" if str(fe.get("track") or "") == "backward_tol" else "fwd")).lower()
            if want_dir == "fwd" and fe_dir == "bwd":
                continue
            derived_couplings.append(
                {
                    "from_2d": fid,
                    "to_3d": to_id,
                    "reason": reason,
                    "models": models,
                    "evidence": "parallel_spec_derived",
                }
            )

    def _make_derived_fusion(
        fid: str,
        name: str,
        *,
        models: list[str],
        source_ops: list[str],
        files: list[str],
        rationale: str,
        bench_op: str = "dist_p2p",
        precision: str = "bf16",
        track: str = "forward_0ulp",
        direction: str = "fwd",
        fusion_dim: str = "3d",
        screen: str = "comm_overlap",
        priority: str | None = None,
        evidence: str = "parallel_spec_derived",
        oss_key: str | None = None,
        selection_tier: str | None = None,
    ) -> dict[str, Any]:
        pat = KNOWN_3D_OSS_PATTERNS.get(oss_key or "") if oss_key else None
        tier = selection_tier or ("L2_oss_pattern" if pat else "L3_ast_rule")
        native = bool(pat.get("native_0ulp", True)) if (pat and tier == "L2_oss_pattern") else None
        role = resolve_l2_oss_role(native, direction=direction, track=track)[0] if (pat and tier == "L2_oss_pattern") else None
        eff_track = "backward_tol" if direction == "bwd" else track
        return {
            "id": fid,
            "name": name,
            "fusion_dim": fusion_dim,
            "fusion_wave": "r1_existing" if tier == "L1_existing" else ("r1_oss_baseline" if tier == "L2_oss_pattern" else "r1_candidate"),
            "selection_tier": tier,
            "direction": direction,
            "native_0ulp": native,
            "oss_role": role,
            "oss_ref": pat.get("oss_ref") if (pat and tier == "L2_oss_pattern") else None,
            "ulp_constraint": pat.get("ulp_constraint") if (pat and tier == "L2_oss_pattern") else None,
            "min_arch": "sm90",
            "bucket": "fused_3d" if fusion_dim == "3d" else "fused_2d",
            "precision": precision,
            "track": eff_track,
            "l2_regime": "cold_l2",
            "small_m_latency": False,
            "bench_op": bench_op,
            "screen": screen,
            "priority": priority or ("P0" if len(models) >= 2 else "P1"),
            "source_ops": sorted(set(source_ops)),
            "files": sorted(set(files)) or ["tools/kernel_sol_opt/auto_opt/comm_3d.py"],
            "models": models,
            "fan_in": len(models),
            "evidence": evidence,
            "rationale": rationale,
            "status": "candidate",
        }

    # IMPORTANT: 3D fusion `files[]` must contain ONLY 3D files (never 2D shared base files!)
    # so `emit_config_from_plan` never places 2D kernels into `w2d.forbidden_files`.
    # Coupled 2D files flow strictly via `couplings_2d_to_3d` -> `depends_files`.

    if tp_models:
        tp_fused_ids = [str(e["id"]) for e in shared_3d_tp if str(e.get("bucket") or "") == "fused_3d"]
        lin_ids, _ = _ids_and_files(shared_2d_linear + shared_2d_norm)
        tp_ids, tp_files = _ids_and_files(shared_3d_tp)
        fusion_id = "auto_fuse3d_tp_ar_residual_norm"
        derived_fusions.append(
            _make_derived_fusion(
                fusion_id,
                "Parallel-Derived 3D Fuse: TP AllReduce + Residual + RMSNorm",
                models=tp_models,
                source_ops=tp_ids + lin_ids[:3],
                files=tp_files,
                bench_op="tp_tree",
                oss_key="tp_ar_res_norm_quant",
                rationale=f"Derived from TP>1 models ({', '.join(tp_models)}): overlap/fuse TP AllReduce with residual+RMSNorm",
            )
        )
        bwd_tp_id = "auto_fuse3d_tp_gemm_rs_bwd"
        derived_fusions.append(
            _make_derived_fusion(
                bwd_tp_id,
                "L2 OSS 3D Bwd Fuse: TP dW/dX GEMM + ReduceScatter Overlap",
                models=tp_models,
                source_ops=tp_ids + lin_ids[:3],
                files=tp_files,
                bench_op="tp_tree",
                track="backward_tol",
                direction="bwd",
                oss_key="gemm_reduce_scatter",
                rationale=f"Derived from TP>1 models ({', '.join(tp_models)}): backward_tol relaxes 0-ULP so Flux GEMM+RS works directly as baseline",
            )
        )
        for tid in tp_fused_ids + [fusion_id, bwd_tp_id]:
            _add_coupling(
                shared_2d_linear + shared_2d_norm + shared_2d_fp8_quant,
                tid,
                "TP>1 coupling: 2D linear/norm/quant SM occupancy & epilogue changes shift TP AllReduce overlap",
                tp_models,
                to_direction="bwd" if tid == bwd_tp_id else "fwd",
            )

    if ep_models:
        ep_fused_ids = [str(e["id"]) for e in shared_3d_ep if str(e.get("bucket") or "") == "fused_3d"]
        fp8_ids, _ = _ids_and_files(shared_2d_fp8_quant + shared_2d_moe)
        ep_ids, ep_files = _ids_and_files(shared_3d_ep)
        fusion_id = "auto_fuse3d_ep_dispatch_fp8_gemm"
        derived_fusions.append(
            _make_derived_fusion(
                fusion_id,
                "Parallel-Derived 3D Fuse: EP All-to-All Dispatch + FP8 Quant/MoE",
                models=ep_models,
                source_ops=ep_ids + fp8_ids[:3],
                files=ep_files,
                bench_op="ep_all2all",
                precision="fp8",
                oss_key="ep_dispatch_fp8_gemm",
                rationale=f"Derived from EP>1 models ({', '.join(ep_models)}): pipeline/fuse EP dispatch with FP8 quant+MoE GEMM",
            )
        )
        combine_id = "auto_fuse3d_ep_down_combine"
        derived_fusions.append(
            _make_derived_fusion(
                combine_id,
                "L2 OSS 3D Fuse: MoE Down + EP All-to-All Combine + Unpermute",
                models=ep_models,
                source_ops=ep_ids + fp8_ids[:3],
                files=ep_files,
                bench_op="ep_all2all",
                precision="fp8",
                oss_key="ep_down_combine",
                rationale=f"L2 OSS pattern (Flux COMET / DeepEP combine_v2) for EP>1 models ({', '.join(ep_models)}): forward needs fixed top-k slot buffer; backward direct baseline",
            )
        )
        for tid in ep_fused_ids + [fusion_id, combine_id]:
            _add_coupling(
                shared_2d_fp8_quant + shared_2d_moe,
                tid,
                "EP>1 coupling: 2D FP8 quant/MoE kernel changes alter EP All2All compute/comm overlap ratio",
                ep_models,
            )

    if hier_models:
        h_ids, h_files = _ids_and_files(shared_3d_hier + shared_3d_ep)
        fp8_ids, _ = _ids_and_files(shared_2d_fp8_quant + shared_2d_moe)
        fusion_id = "auto_fuse3d_ep_hier_nvlink_ib"
        derived_fusions.append(
            _make_derived_fusion(
                fusion_id,
                "Parallel-Derived 3D Fuse: Cross-Node Hierarchical EP (NVLink + IB)",
                models=hier_models,
                source_ops=h_ids + fp8_ids[:2],
                files=h_files,
                bench_op="ep_hier",
                precision="fp8",
                priority="P0",
                rationale=f"Config-derived multi-node EP ({', '.join(hier_models)}): hierarchical NVLink+IB rail overlap",
            )
        )
        for tid in [str(e["id"]) for e in shared_3d_hier] + [fusion_id]:
            _add_coupling(
                shared_2d_fp8_quant + shared_2d_moe,
                tid,
                "Multi-node EP coupling: 2D FP8 quant/MoE speed changes shift NVLink+IB hierarchical overlap",
                hier_models,
            )

    if cp_models:
        attn_ids, _ = _ids_and_files(shared_2d_attn)
        fusion_id = "auto_fuse3d_cp_ring_attn"
        derived_fusions.append(
            _make_derived_fusion(
                fusion_id,
                "Parallel-Derived 3D Fuse: CP Ring P2P + Attention Overlap",
                models=cp_models,
                source_ops=attn_ids[:3],
                files=[],
                oss_key="cp_ring_ulysses_attn",
                rationale=f"Derived from CP>1 models ({', '.join(cp_models)}): overlap KV ring P2P with Attention",
            )
        )
        _add_coupling(
            shared_2d_attn,
            fusion_id,
            "CP>1 coupling: 2D Attention latency changes shift KV ring P2P overlap window",
            cp_models,
        )

    if sp_models:
        sp_sites = sorted({
            site
            for m in sp_models
            for site in (parallel_specs.get(m, {}).get("axis_call_sites", {}).get("sp") or [])
        })
        is_ple_conv = any(re.search(r"(ple|sconv|conv)", s, re.IGNORECASE) for s in sp_sites)
        if is_ple_conv:
            ple_excl = [
                ex for ex in excl_list
                if any(m in (ex.get("models") or []) for m in sp_models)
                or any("ple" in f for f in (ex.get("files") or []))
            ]
            ple_ids, _ = _ids_and_files(ple_excl)
            fusion_id = "auto_fuse3d_sp_allgather_ple_sconv"
            derived_fusions.append(
                _make_derived_fusion(
                    fusion_id,
                    "Parallel-Derived 3D Fuse: SP AllGather + PLE ShortConv",
                    models=sp_models,
                    source_ops=ple_ids[:2],
                    files=sp_sites,
                    priority="P1",
                    oss_key="allgather_gemm",
                    evidence="parallel_spec_caller_grounded",
                    rationale=f"Grounded at {', '.join(sp_sites)}: sp_all_gather feeds PLE short-conv (coupled to {', '.join(ple_ids[:2]) or 'PLE'})",
                )
            )
            _add_coupling(
                ple_excl,
                fusion_id,
                "SP-PLE coupling: PLE short-conv kernel changes alter SP AllGather overlap",
                sp_models,
            )
        else:
            attn_ids, _ = _ids_and_files(shared_2d_attn)
            fusion_id = "auto_fuse3d_sp_allgather_attn"
            derived_fusions.append(
                _make_derived_fusion(
                    fusion_id,
                    "Parallel-Derived 3D Fuse: SP AllGather + Attention Overlap",
                    models=sp_models,
                    source_ops=attn_ids[:3],
                    files=sp_sites,
                    priority="P1",
                    evidence="parallel_spec_caller_grounded",
                    rationale=f"Derived from SP>1 models ({', '.join(sp_models)})",
                )
            )
            _add_coupling(shared_2d_attn, fusion_id, "SP>1 coupling: Attention overlap with SP AllGather", sp_models)

    if fsdp_models:
        fp8_ids, _ = _ids_and_files(shared_2d_fp8)
        fsdp_files: list[str] = []
        if pkg_dir is not None and repo_root is not None:
            cand = pkg_dir / "integrations" / "veomni" / "fp8_all_gather.py"
            if cand.is_file():
                fsdp_files.append(cand.relative_to(repo_root).as_posix())
        fusion_id = "auto_fuse3d_fsdp2_fp8_allgather"
        derived_fusions.append(
            _make_derived_fusion(
                fusion_id,
                "Parallel-Derived 3D Fuse: FSDP2 FP8 Weight All-Gather Overlap",
                models=fsdp_models,
                source_ops=fp8_ids[:3],
                files=fsdp_files,
                precision="fp8",
                track="forward_0ulp",
                direction="fwd",
                selection_tier="L1_existing" if fsdp_files else "L3_ast_rule",
                evidence="parallel_spec_caller_grounded" if fsdp_fp8_ag_models else "parallel_spec_derived",
                rationale=f"AST-grounded 0-ULP veomni/fp8_all_gather models ({', '.join(fsdp_models)}): overlap FP8 weight All-Gather",
            )
        )
        _add_coupling(
            shared_2d_fp8,
            fusion_id,
            "FSDP2 FP8 coupling: 2D FP8 compute & quant changes alter FSDP2 weight All-Gather hiding ratio",
            fsdp_models,
        )

    # Single-GPU dual-stream MoE overlap (shared expert + routed experts on aux CUDA stream).
    if dual_moe_models:
        moe_ids, _ = _ids_and_files(shared_2d_moe)
        stream_sites = sorted({
            site
            for m in dual_moe_models
            for site in (parallel_specs.get(m, {}).get("axis_call_sites", {}).get("dual_stream_moe") or [])
        })
        fusion_id = "auto_fuse2d_moe_dual_stream_overlap"
        dual_files = list(stream_sites)
        if pkg_dir is not None and repo_root is not None:
            ms_path = pkg_dir / "integrations" / "vllm" / "moe_streams.py"
            if ms_path.is_file():
                ms_rel = ms_path.relative_to(repo_root).as_posix()
                if ms_rel not in dual_files:
                    dual_files.append(ms_rel)
        dual_files = sorted(set(dual_files))
        derived_fusions.append(
            _make_derived_fusion(
                fusion_id,
                "Intra-GPU 2D Stream Overlap: MoE Shared + Routed Dual-Stream",
                models=dual_moe_models,
                source_ops=moe_ids[:2],
                files=dual_files,
                bench_op="",
                fusion_dim="2d",
                screen="stream_overlap",
                priority="P1",
                oss_key="tbo_dbo_overlap",
                selection_tier="L2_oss_pattern",
                evidence="parallel_spec_caller_grounded",
                rationale=f"Single-GPU dual CUDA stream overlap in {', '.join(dual_files[:2])} (2D SM scheduling, not cross-GPU 3D comm)",
            )
        )

    # Deduplicate couplings by (from_2d, to_3d)
    seen_cp: set[tuple[str, str]] = set()
    dedup_couplings: list[dict[str, Any]] = []
    for c in derived_couplings:
        key = (c["from_2d"], c["to_3d"])
        if key not in seen_cp:
            seen_cp.add(key)
            dedup_couplings.append(c)

    return derived_fusions, dedup_couplings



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


def _infer_comm_axis(call_name: str, rel: str) -> str:
    axes = classify_parallel_axes(f"{call_name} {rel}")
    for pref in ("hier_ep", "ep", "cp", "sp", "fsdp2", "tp"):
        if pref in axes:
            return pref
    return "other"


def _discover_comm_boundary_map(
    repo_root: Path,
    pkg_dir: Path,
    pkg_name: str,
    model_aliases: dict[str, tuple[str, ...]],
) -> list[dict[str, Any]]:
    """Scan integrations/ forward() functions for collective-comm calls and their 1-hop Pre/Post 2D ops."""
    int_dir = pkg_dir / "integrations"
    if not int_dir.is_dir():
        return []
    hits: list[dict[str, Any]] = []
    for py_path in sorted(int_dir.rglob("*.py")):
        if py_path.name == "__init__.py":
            continue
        try:
            src = py_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if not _COMM_CALL_RE.search(src):
            continue
        try:
            tree = ast.parse(src, filename=str(py_path))
        except SyntaxError:
            continue
        rel = py_path.relative_to(repo_root).as_posix()
        models = _infer_models_from_name(rel, model_aliases)
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if not (fn.name == "forward" or fn.name.endswith("_forward") or "all_gather" in fn.name or "all_reduce" in fn.name):
                continue
            seq: list[tuple[int, int, str, str | None, bool]] = []
            for stmt in fn.body:
                stmt_calls = sorted(
                    (n for n in ast.walk(stmt) if isinstance(n, ast.Call)),
                    key=lambda n: (getattr(n, "lineno", 0), getattr(n, "col_offset", 0)),
                )
                for node in stmt_calls:
                    cname = _call_target_name(node)
                    if not cname:
                        continue
                    is_comm = bool(_COMM_CALL_RE.search(cname))
                    op_fam = None if is_comm else _classify_call_op(cname)
                    if is_comm or op_fam:
                        seq.append((getattr(node, "lineno", 0), getattr(node, "col_offset", 0), cname, op_fam, is_comm))
            for idx, (lineno, _col, cname, _, is_comm) in enumerate(seq):
                if not is_comm:
                    continue
                pre = next((seq[j][3] for j in range(idx - 1, -1, -1) if seq[j][3]), None)
                post = next((seq[j][3] for j in range(idx + 1, len(seq)) if seq[j][3]), None)
                hits.append(
                    {
                        "file": rel,
                        "line": lineno,
                        "function": fn.name,
                        "axis": _infer_comm_axis(cname, rel),
                        "comm_call": cname,
                        "pre_2d_op": pre,
                        "post_2d_op": post,
                        "models": models,
                    }
                )
    return hits


