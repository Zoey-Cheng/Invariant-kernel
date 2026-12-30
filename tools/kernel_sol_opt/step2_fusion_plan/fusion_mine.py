# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Layer 2: Existing fused kernel inventory, 2-hop static AST 2D fusion mining, and Trace mining."""
from __future__ import annotations

import ast
import json
import re
import tomllib
from collections import defaultdict
from pathlib import Path
from typing import Any

from tools.kernel_sol_opt.step1_topology.graph import (
    _PRIO_RANK,
    _infer_models_from_name,
    _walk_py_files,
    affected_models_for_modules,
)

_PATTERNS_PATH = Path(__file__).resolve().parent / "patterns.toml"


def _load_pattern_library() -> tuple[tuple[dict[str, Any], ...], dict[str, dict[str, Any]]]:
    raw = tomllib.loads(_PATTERNS_PATH.read_text(encoding="utf-8"))
    p2d = tuple({**p, "ops": tuple(p["ops"])} if "ops" in p else dict(p) for p in raw.get("patterns_2d", ()))
    p3d = {k: dict(v) for k, v in (raw.get("patterns_3d") or {}).items()}
    return p2d, p3d


KNOWN_FUSION_PATTERNS, KNOWN_3D_OSS_PATTERNS = _load_pattern_library()

_PLUMBING_CALLS: frozenset[str] = frozenset({
    "int", "float", "bool", "str", "len", "range", "enumerate", "zip", "list", "tuple", "dict", "set",
    "min", "max", "sum", "abs", "round", "isinstance", "hasattr", "getattr", "setattr", "type",
    "print", "format", "append", "extend", "pop", "get", "items", "keys", "values", "update",
    "view", "reshape", "contiguous", "transpose", "permute", "unsqueeze", "squeeze", "flatten",
    "chunk", "split", "narrow", "slice", "clone", "detach", "to", "type_as", "view_as", "expand",
    "repeat", "cat", "stack", "empty", "empty_like", "zeros", "zeros_like", "ones", "ones_like",
    "full", "arange", "tensor", "as_tensor", "size", "shape", "dim", "numel", "stride", "dtype",
    "device", "is_contiguous", "data_ptr", "untyped_storage", "to_local", "from_local",
    "mark_non_differentiable", "set_materialize_grads", "is_sm100", "require_sm100", "assert",
    "warnings", "warn",
})
_HORIZONTAL_PROJ_GROUPS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("qkv", re.compile(r"(^|\.)(q_proj|k_proj|v_proj|q_a_proj|kv_a_proj)$", re.IGNORECASE), "QKV Projection"),
    ("gate_up", re.compile(r"(^|\.)(gate_proj|up_proj|w1|w3)$", re.IGNORECASE), "Gate+Up Projection"),
)
_COMM_CALL_RE = re.compile(r"(all_?reduce|all_?gather|reduce_?scatter|all_?to_?all|all2all|ep_all2all|tp_tree|ep_tree|ep_hier|p2p|barrier|ring_attn)", re.IGNORECASE)
_HELPER_PREFIX_RE = re.compile(r"^_?(?:match|check|validate|resolve|get|set|extract|make|build|load|is|has|infer|ensure|require|parse|format|init|setup|register|install|bind|wrap|patch)_", re.IGNORECASE)
_OP_FAMILY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("fp8_quant", re.compile(r"(fp8.*quant|quant.*fp8|quantize_act|act_quant|per_token.*quant|per_block.*quant)", re.IGNORECASE)),
    ("kv_cache", re.compile(r"(kv_?cache|paged_?kv|append_?kv|update_?cache|cache_?update|indexer_?k_?quant)", re.IGNORECASE)),
    ("rmsnorm", re.compile(r"(rms_?norm|layer_?norm|input_layernorm|post_attention_layernorm|q_norm|k_norm|kv_norm|attn_norm|ffn_norm|final_norm|\bnorm\b)", re.IGNORECASE)),
    ("rope", re.compile(r"(rotary|rope)", re.IGNORECASE)),
    ("mhc", re.compile(r"(mhc_|sublayer_prepare|residual_mix|hc_)", re.IGNORECASE)),
    ("sconv", re.compile(r"(causal_?conv|short_?conv|sconv|conv1d|gdn_native_conv|_conv\b)", re.IGNORECASE)),
    ("swiglu_act", re.compile(r"(swiglu|silu_?mul|geglu|gelu_?mul|gated_?residual|up_gate|act_fn|\bsilu\b|\bgelu\b)", re.IGNORECASE)),
    ("cross_entropy", re.compile(r"(cross_?entropy|selected_?logprob|log_?softmax|logprob)", re.IGNORECASE)),
    ("lm_head", re.compile(r"(lm_?head|chunked_?output|vocab_?proj)", re.IGNORECASE)),
    ("router", re.compile(r"(router|topk_?router|moe_?gate|gate_?logits|index_?scores)", re.IGNORECASE)),
    ("gdn", re.compile(r"(gated_?delta|chunk_?gated|gdn_|delta_?rule)", re.IGNORECASE)),
    ("moe", re.compile(r"(swiglu_?moe|grouped_?gemm|moe_?forward|complete_?moe|routed_?expert)", re.IGNORECASE)),
    ("attn", re.compile(r"(flash_?attn|fa4|sparse_?mla|mla_?attn|qsa_?attn|\bswa\b|self_?attn|scaled_?dot_product|attention_?forward)", re.IGNORECASE)),
    ("linear", re.compile(r"(linear|\bgemm\b|gemm_|_gemm|matmul|qkv_?proj|q_proj|k_proj|v_proj|o_proj|out_proj|gate_proj|up_proj|down_proj|q_a_proj|q_b_proj|kv_a_proj|kv_b_proj)", re.IGNORECASE)),
)
_HEAVY_COMPUTE_OPS: frozenset[str] = frozenset({"linear", "moe", "attn", "gdn", "lm_head"})
_EXISTING_2D_FUSED_RE = re.compile(r"(fus|tp_tree_cute|norm_rope|small_m_cute|sm100_cute_small_m|gated_residual|up_gate|gated_gelu|mhc|attn_res|prologue|moe_complete)", re.IGNORECASE)
_EXISTING_3D_FUSED_RE = re.compile(r"(tp_tree|ep_all2all|ep_hier|fp8_all_gather)", re.IGNORECASE)
_NON_FUSED_HELPER_RE = re.compile(r"(arch|aot_cache|ptx_|dummy|degradation|checkpoint_frame|^spec$|sleep|cache|copy|glue|runtime|dispatch|_common$|^common$|_base$|^base$|^ops$|^output$|topk|contiguous|^gate$|producer)", re.IGNORECASE)
_COMM_KERNEL_RE = re.compile(r"(nccl|allreduce|all_?reduce|allgather|all_?gather|reducescatter|reduce_?scatter|all2all|all_?to_?all|tp_tree|ep_all2all|ep_tree|ep_hier|p2p)", re.IGNORECASE)
_SYNC_MEM_KERNEL_RE = re.compile(r"(barrier|memcpy|memset)", re.IGNORECASE)
_BARRIER_KERNEL_RE = re.compile(r"(nccl|allreduce|allgather|reducescatter|all2all|all_to_all|barrier|p2p|memcpy|memset)", re.IGNORECASE)


def resolve_l2_oss_role(native_0ulp: bool, *, direction: str = "fwd", track: str = "forward_0ulp") -> tuple[str, str]:
    if str(direction or "fwd").strip().lower() == "bwd" or str(track or "forward_0ulp").strip().lower() == "backward_tol":
        return "baseline", "backward_tol_direct_baseline"
    return ("baseline", "native_0ulp_direct_baseline") if native_0ulp else ("reference", "requires_0ulp_deterministic_rewrite")


def _call_target_name(node: ast.Call) -> str:
    fn = node.func
    if isinstance(fn, ast.Name):
        return fn.id
    if isinstance(fn, ast.Attribute):
        if isinstance(fn.value, ast.Attribute):
            return f"{fn.value.attr}.{fn.attr}"
        return fn.attr
    return ""


def _classify_call_op(call_name: str) -> str | None:
    if not call_name:
        return None
    tail = call_name.rsplit(".", 1)[-1]
    if tail in _PLUMBING_CALLS or tail == "save_for_backward" or tail.startswith("__") or _HELPER_PREFIX_RE.match(tail):
        return None
    if _COMM_CALL_RE.search(call_name):
        return "__comm_barrier__"
    for fam, pat in _OP_FAMILY_PATTERNS:
        if pat.search(call_name):
            return fam
    return None


def _is_fusible_2d_pair(op_a: str, op_b: str) -> bool:
    return op_a != op_b and "__comm_barrier__" not in (op_a, op_b) and not (op_a in _HEAVY_COMPUTE_OPS and op_b in _HEAVY_COMPUTE_OPS)


def _assigned_names(target: ast.AST) -> set[str]:
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        return {n for elt in target.elts for n in _assigned_names(elt)}
    return set()


def _loaded_names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


def _extract_calls_and_nested_pairs(expr: ast.AST) -> tuple[list[tuple[str, str, set[str]]], list[tuple[str, str, str, str]]]:
    calls: list[tuple[str, str, set[str]]] = []
    nested: list[tuple[str, str, str, str]] = []

    def _visit(node: ast.AST) -> tuple[str, str] | None:
        if isinstance(node, ast.Call):
            raw = _call_target_name(node)
            fam = _classify_call_op(raw)
            subs = [c for x in (*node.args, *(kw.value for kw in node.keywords)) if (c := _visit(x))]
            if fam:
                arg_vars = {v for x in (*node.args, *(kw.value for kw in node.keywords)) for v in _loaded_names(x)}
                calls.append((fam, raw, arg_vars))
                nested.extend((cf, cr, fam, raw) for cf, cr in subs)
                return (fam, raw)
            return subs[0] if subs else None
        last: tuple[str, str] | None = None
        for ch in ast.iter_child_nodes(node):
            if c := _visit(ch):
                last = c
        return last

    _visit(expr)
    return calls, nested


def discover_fp8_all_gather_models(pkg_dir: Path, model_aliases: dict[str, tuple[str, ...]], model_ids: list[str]) -> list[str]:
    vdir = pkg_dir / "integrations" / "veomni"
    if not vdir.is_dir():
        return []
    hits: set[str] = set()
    for fp in _walk_py_files(vdir):
        if fp.name.startswith("_") or fp.name == "fp8_all_gather.py":
            continue
        if re.search(r"(register_glm5_fp8_all_gather|run_veomni_fp8_post_parallelize|fp8_all_gather)", fp.read_text(encoding="utf-8", errors="ignore")):
            hits.update(_infer_models_from_name(fp.stem, model_aliases))
    return [m for m in model_ids if m in hits]


def discover_existing_fused_kernels(
    repo_root: Path | str,
    pkg_dir: Path,
    models_map: dict[str, dict[str, Any]],
    graph: dict[str, Any],
    *,
    shared_roots: set[str],
) -> list[dict[str, Any]]:
    root = Path(repo_root).resolve()
    aliases = {mid: tuple(str(a) for a in m["aliases"]) for mid, m in models_map.items()}
    model_ids = list(models_map.keys())
    rel_to_mod = graph["rel_to_mod"]
    entries: list[dict[str, Any]] = []
    kdir = pkg_dir / "kernels"
    for fp in _walk_py_files(kdir):
        if fp.name == "__init__.py" or fp.name.startswith("_") or _NON_FUSED_HELPER_RE.search(fp.stem):
            continue
        is_3d = bool(_EXISTING_3D_FUSED_RE.search(fp.stem)) and "tp_tree_cute" not in fp.stem.lower()
        is_2d = bool(_EXISTING_2D_FUSED_RE.search(fp.stem))
        if not (is_2d or is_3d):
            continue
        rel = fp.relative_to(root).as_posix()
        mod = rel_to_mod.get(rel, "")
        models = affected_models_for_modules({mod} if mod else set(), graph, models_map, aliases, extra_texts=(rel,), strict_model_match=False)
        parts = fp.relative_to(kdir).parts
        entries.append({
            "id": re.sub(r"[^a-zA-Z0-9_]+", "_", fp.relative_to(kdir).as_posix().replace(".py", "")).lower(),
            "name": fp.stem,
            "file": rel,
            "dim": "3d" if is_3d else "2d",
            "scope": "shared" if (parts and parts[0] in shared_roots) else "model_exclusive",
            "models": models,
            "fan_in": len(models),
            "fusion_state": "already_fused",
        })
    fp_ag = pkg_dir / "integrations" / "veomni" / "fp8_all_gather.py"
    if fp_ag.is_file():
        ag_models = discover_fp8_all_gather_models(pkg_dir, aliases, model_ids)
        entries.append({
            "id": "integrations_veomni_fp8_all_gather",
            "name": "fp8_all_gather",
            "file": fp_ag.relative_to(root).as_posix(),
            "dim": "3d",
            "scope": "shared",
            "models": ag_models,
            "fan_in": len(ag_models),
            "fusion_state": "already_fused",
        })
    entries.sort(key=lambda x: (x["dim"], -int(x["fan_in"]), x["file"]))
    return entries


def _build_two_hop_callee_entry_ops(pkg_dir: Path) -> dict[str, set[str]]:
    summary: dict[str, set[str]] = defaultdict(set)
    for sr in (pkg_dir / "kernels" / "common" / "fp8", pkg_dir / "kernels" / "common" / "moe", pkg_dir / "kernels" / "common" / "logprob", pkg_dir / "integrations" / "transformers"):
        if not sr.is_dir():
            continue
        for fp in _walk_py_files(sr):
            if sr.name == "transformers" and not (fp.name.startswith("_") or fp.name in ("chunked_output.py", "fused_head.py", "controlled_linear.py")):
                continue
            try:
                tree = ast.parse(fp.read_text(encoding="utf-8", errors="ignore"))
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or node.name.startswith("__"):
                    continue
                low = node.name.lower()
                ops = {cf for sub in ast.walk(node) if isinstance(sub, ast.Call) and (cf := _classify_call_op(_call_target_name(sub))) and cf != "__comm_barrier__"}
                if "fp8" in low and ("fp8_quant" in ops or "linear" in low or "moe" in low):
                    summary[node.name].add("fp8_quant")
                if any(k in low for k in ("chunked", "selected_logprob", "fused_head")) and ("cross_entropy" in ops or "logprob" in low or "chunked" in low):
                    summary[node.name].add("cross_entropy")
    return summary


def _make_fusion_candidate(
    *,
    fid: str,
    name: str,
    fusion_wave: str,
    selection_tier: str,
    source_ops: list[str],
    chain_ops: list[str],
    rationale: str,
    fusion_dim: str = "2d",
    fusion_kind: str = "vertical_chain",
    direction: str = "fwd",
    bucket: str = "fused_2d",
    screen: str = "traffic",
    priority: str = "P1",
    models: list[str] | None = None,
    subsumed_pairs: list[str] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    mods = list(models or [])
    cand: dict[str, Any] = {
        "id": fid, "name": name, "fusion_dim": fusion_dim, "fusion_kind": fusion_kind,
        "fusion_wave": fusion_wave, "selection_tier": selection_tier, "direction": direction,
        "bucket": bucket, "screen": screen, "priority": priority, "source_ops": source_ops,
        "chain_ops": chain_ops, "subsumed_pairs": list(subsumed_pairs or []),
        "models": mods, "fan_in": len(mods), "rationale": rationale, "status": "candidate",
    }
    if extra:
        cand.update(extra)
    return cand


def _scan_static_forward_ast(
    root: Path,
    scan_files: list[Path],
    model_aliases: dict[str, tuple[str, ...]],
    callee_entry_ops: dict[str, set[str]],
) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[tuple[str, ...], dict[str, Any]], dict[str, dict[str, Any]], int]:
    """Single-pass 2-hop SSA def-use, fan-out, maximal chain, and horizontal-merge scanner."""
    pair_records: dict[tuple[str, str], dict[str, Any]] = {}
    chain_records: dict[tuple[str, ...], dict[str, Any]] = {}
    horiz_records: dict[str, dict[str, Any]] = {}
    scanned_funcs = 0

    def _add_pair(op_a: str, raw_a: str, op_b: str, raw_b: str, rel_models: list[str], rel: str, lineno: int) -> None:
        if not _is_fusible_2d_pair(op_a, op_b):
            return
        rec = pair_records.setdefault((op_a, op_b), {
            "op_a": op_a, "op_b": op_b, "models": set(), "files": set(), "call_sites": [],
            "examples": set(), "has_branch": False, "saved_for_backward": False, "branch_consumers": set(),
        })
        rec["models"].update(rel_models)
        rec["files"].add(rel)
        site = f"{rel}:{lineno}"
        if len(rec["call_sites"]) < 6 and site not in rec["call_sites"]:
            rec["call_sites"].append(site)
        if len(rec["examples"]) < 4:
            rec["examples"].add(f"{raw_a} -> {raw_b}")

    def _add_chain(ops_seq: tuple[str, ...], example: str, rel_models: list[str], rel: str, lineno: int) -> None:
        if len(ops_seq) < 3 or len(set(ops_seq)) < len(ops_seq) or sum(1 for o in ops_seq if o in _HEAVY_COMPUTE_OPS) > 1:
            return
        rec = chain_records.setdefault(ops_seq, {"ops": ops_seq, "models": set(), "files": set(), "call_sites": [], "examples": set()})
        rec["models"].update(rel_models)
        rec["files"].add(rel)
        site = f"{rel}:{lineno}"
        if len(rec["call_sites"]) < 6 and site not in rec["call_sites"]:
            rec["call_sites"].append(site)
        if len(rec["examples"]) < 4:
            rec["examples"].add(example)

    def _is_pure_view(expr: ast.AST) -> bool:
        return all(_call_target_name(n).rsplit(".", 1)[-1] in _PLUMBING_CALLS for n in ast.walk(expr) if isinstance(n, ast.Call))

    for fp in scan_files:
        rel = fp.relative_to(root).as_posix()
        rel_models = _infer_models_from_name(rel, model_aliases)
        if not rel_models:
            continue
        try:
            src_text = fp.read_text(encoding="utf-8", errors="ignore")
            tree = ast.parse(src_text)
        except SyntaxError:
            continue
        target_funcs = [
            n for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            and ("forward" in n.name.lower() or n.name.lower().endswith(("_layer", "_block", "_mlp", "_attn", "_norm", "_moe", "_sconv")))
        ]
        if fp.name in ("chunked_output.py", "fused_head.py"):
            _add_pair("lm_head", "lm_head", "cross_entropy", f"{fp.stem}.selected_logprobs", rel_models, rel, 1)
        if target_funcs and fp.name != "config.py" and re.search(r"(_FP8_LINEAR_SUFFIXES|sm100_fp8_linear|fp8_linear_autograd|fp8_w8a8)", src_text) and re.search(r"(rms_?norm|input_layernorm|attn_norm|ffn_norm)", src_text, re.IGNORECASE):
            _add_pair("rmsnorm", "rms_norm", "fp8_quant", f"{fp.stem}[fp8_linear_policy:fp8_quant]", rel_models, rel, 1)

        for node in target_funcs:
            scanned_funcs += 1
            def_seq = 0
            func_pair_defs: list[tuple[tuple[str, str], int]] = []
            func_saved_defs: set[int] = set()
            func_chain_steps: list[tuple[int, int, str, str, str, int]] = []
            func_def_meta: dict[int, tuple[str, str]] = {}

            def _push_step(p_def: int, p_op: str, c_op: str, c_raw: str, lineno: int) -> int:
                nonlocal def_seq
                def_seq += 1
                func_def_meta[def_seq] = (c_op, c_raw)
                func_chain_steps.append((p_def, def_seq, p_op, c_op, c_raw, lineno))
                return def_seq

            def _walk(stmts: list[ast.stmt], env: dict[str, tuple[str, int, str, int]], cons: dict[int, dict[tuple[int, int, str], str]], base_idx: int = 0) -> None:
                nonlocal def_seq
                vp = dict(env)
                for off, stmt in enumerate(stmts):
                    idx = base_idx + off
                    if isinstance(stmt, ast.If):
                        cb: dict[int, dict[tuple[int, int, str], str]] = defaultdict(dict)
                        ce: dict[int, dict[tuple[int, int, str], str]] = defaultdict(dict)
                        if stmt.body:
                            _walk(list(stmt.body), vp, cb, idx + 1)
                        if stmt.orelse:
                            _walk(list(stmt.orelse), vp, ce, idx + 1)
                        for did in set(cb) | set(ce):
                            cons[did].update(cb[did] if len(cb[did]) >= len(ce[did]) else ce[did])
                        continue
                    if isinstance(stmt, (ast.For, ast.With)):
                        if stmt.body:
                            _walk(list(stmt.body), vp, cons, idx + 1)
                        continue
                    val_expr, lhs = None, set()
                    if isinstance(stmt, ast.Assign):
                        val_expr, lhs = stmt.value, {n for t in stmt.targets for n in _assigned_names(t)}
                    elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                        val_expr, lhs = stmt.value, _assigned_names(stmt.target)
                    elif isinstance(stmt, (ast.Return, ast.Expr)) and stmt.value is not None:
                        val_expr = stmt.value
                    if val_expr is None:
                        continue
                    lineno = int(getattr(stmt, "lineno", 0))
                    if isinstance(val_expr, ast.Call) and _call_target_name(val_expr).rsplit(".", 1)[-1] == "save_for_backward":
                        for u in _loaded_names(val_expr):
                            if u in vp:
                                func_saved_defs.add(vp[u][3])
                                cons[vp[u][3]][(lineno, 0, "save_for_backward")] = f"save_for_backward:{u}"
                        continue
                    calls, nested = _extract_calls_and_nested_pairs(val_expr)
                    if not calls:
                        used = _loaded_names(val_expr)
                        if lhs and _is_pure_view(val_expr):
                            if prod := next((vp[u] for u in used if u in vp), None):
                                for ln in lhs:
                                    vp[ln] = prod
                        else:
                            tag = "return" if isinstance(stmt, ast.Return) else "expr"
                            for u in used:
                                if u in vp:
                                    cons[vp[u][3]][(lineno, 0, tag)] = f"{tag}:{u}"
                            for ln in lhs:
                                vp.pop(ln, None)
                        continue
                    if any(fam == "__comm_barrier__" for fam, _, _ in calls):
                        vp.clear()
                        continue
                    for op_a, raw_a, op_b, raw_b in nested:
                        _add_pair(op_a, raw_a, op_b, raw_b, rel_models, rel, lineno)
                        for hop in callee_entry_ops.get(raw_b.rsplit(".", 1)[-1], ()):
                            _add_pair(op_a, raw_a, hop, f"{raw_b}[2-hop:{hop}]", rel_models, rel, lineno)

                    call_used: set[str] = set()
                    upstream_defs: list[tuple[int, str]] = []
                    for ci, (op_b, raw_b, arg_vars) in enumerate(calls):
                        tail_b = raw_b.rsplit(".", 1)[-1]
                        hops = callee_entry_ops.get(tail_b, ())
                        seen_d: set[int] = set()
                        for v in arg_vars:
                            call_used.add(v)
                            if v not in vp:
                                continue
                            p_op, p_idx, p_raw, p_def = vp[v]
                            if p_def in seen_d:
                                continue
                            seen_d.add(p_def)
                            cons[p_def][(lineno, ci, f"{op_b}:{raw_b}")] = f"{op_b}:{raw_b}"
                            if p_op != "__arg__" and idx - p_idx <= 4:
                                _add_pair(p_op, p_raw, op_b, raw_b, rel_models, rel, lineno)
                                func_pair_defs.append(((p_op, op_b), p_def))
                                upstream_defs.append((p_def, p_op))
                                for hop in hops:
                                    _add_pair(p_op, p_raw, hop, f"{raw_b}[2-hop:{hop}]", rel_models, rel, lineno)
                                    func_pair_defs.append(((p_op, hop), p_def))
                                    if _is_fusible_2d_pair(p_op, hop) and not any(st[0] == p_def and st[3] == hop for st in func_chain_steps):
                                        _push_step(p_def, p_op, hop, f"{raw_b}[2-hop:{hop}]", lineno)
                        low_b = tail_b.lower()
                        if "fp8" in low_b and ("moe" in low_b or "swiglu" in low_b):
                            _add_pair("swiglu_act", f"{raw_b}[swiglu]", "fp8_quant", f"{raw_b}[fp8_requant]", rel_models, rel, lineno)
                            def_seq += 1
                            func_def_meta[def_seq] = ("moe", raw_b)
                            act_d = _push_step(def_seq, "moe", "swiglu_act", f"{raw_b}[swiglu]", lineno)
                            _push_step(act_d, "swiglu_act", "fp8_quant", f"{raw_b}[fp8_requant]", lineno)
                        if "fp8_linear" in low_b or "fp8_gemm" in low_b:
                            for p_op, p_idx, p_raw, p_def in vp.values():
                                if p_op == "rmsnorm" and idx - p_idx <= 4:
                                    _add_pair("rmsnorm", p_raw, "fp8_quant", f"{raw_b}[2-hop:fp8_quant]", rel_models, rel, lineno)
                                    func_pair_defs.append((("rmsnorm", "fp8_quant"), p_def))
                                    if not any(st[0] == p_def and st[3] == "fp8_quant" for st in func_chain_steps):
                                        _push_step(p_def, "rmsnorm", "fp8_quant", f"{raw_b}[2-hop:fp8_quant]", lineno)
                    for v in _loaded_names(val_expr) - call_used:
                        if v in vp:
                            cons[vp[v][3]][(lineno, len(calls), "expr")] = f"expr:{v}"
                    out_op, out_raw, _ = calls[-1]
                    if lhs:
                        def_seq += 1
                        func_def_meta[def_seq] = (out_op, out_raw)
                        for p_def, p_op in upstream_defs:
                            if _is_fusible_2d_pair(p_op, out_op):
                                func_chain_steps.append((p_def, def_seq, p_op, out_op, out_raw, lineno))
                        for ln in lhs:
                            vp[ln] = (out_op, idx, out_raw, def_seq)

            func_cons: dict[int, dict[tuple[int, int, str], str]] = defaultdict(dict)
            init_env: dict[str, tuple[str, int, str, int]] = {}
            for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
                if a.arg not in ("self", "cls"):
                    def_seq += 1
                    init_env[a.arg] = ("__arg__", -10, a.arg, def_seq)
            _walk(list(node.body), init_env, func_cons)

            for pk, did in func_pair_defs:
                if pk in pair_records:
                    cvals = list(func_cons.get(did, {}).values())
                    if len(cvals) > 1:
                        pair_records[pk]["has_branch"] = True
                        pair_records[pk]["branch_consumers"].update(cvals)
                    if did in func_saved_defs:
                        pair_records[pk]["saved_for_backward"] = True

            nxt_map: dict[int, list[tuple[int, str, str, int]]] = defaultdict(list)
            for p_def, c_def, _, c_op, c_raw, ln in func_chain_steps:
                nxt_map[p_def].append((c_def, c_op, c_raw, ln))
            for p_def, c_def, p_op, c_op, c_raw, ln in func_chain_steps:
                if c_op in _HEAVY_COMPUTE_OPS or len(func_cons.get(c_def, {})) > 1 or c_def in func_saved_defs or c_def not in nxt_map:
                    continue
                c_ops, c_raws, cur, cur_ln = [p_op, c_op], [func_def_meta.get(p_def, (p_op, p_op))[1], c_raw], c_def, ln
                while cur in nxt_map and len(c_ops) < 4:
                    nd, nop, nraw, nln = nxt_map[cur][0]
                    if nop in c_ops:
                        break
                    c_ops.append(nop)
                    c_raws.append(nraw)
                    cur_ln = nln
                    if nop in _HEAVY_COMPUTE_OPS or len(func_cons.get(nd, {})) > 1 or nd in func_saved_defs:
                        break
                    cur = nd
                if len(c_ops) >= 3:
                    _add_chain(tuple(c_ops), " -> ".join(c_raws), rel_models, rel, cur_ln)

            for cmap in func_cons.values():
                if len(cmap) < 2:
                    continue
                raws = [v.split(":", 1)[1] for v in cmap.values() if v.startswith("linear:")]
                if len(raws) < 2:
                    continue
                for gkey, gpat, gtitle in _HORIZONTAL_PROJ_GROUPS:
                    matched = sorted({rt for rt in raws if gpat.search(rt)})
                    if len(matched) >= 2:
                        hrec = horiz_records.setdefault(gkey, {"group": gkey, "title": gtitle, "models": set(), "files": set(), "examples": set()})
                        hrec["models"].update(rel_models)
                        hrec["files"].add(rel)
                        if len(hrec["examples"]) < 4:
                            hrec["examples"].add(" || ".join(matched))

    return pair_records, chain_records, horiz_records, scanned_funcs


def _static_extra(
    known: dict[str, Any] | None,
    *,
    already_decl: bool = False,
    precision: str = "bf16",
    direction: str = "fwd",
    track: str = "forward_0ulp",
    files: list[str],
    evidence: str,
    examples: list[str],
    call_sites: list[str] | None = None,
    has_branch: bool = False,
    saved_for_backward: bool = False,
    branch_consumers: list[str] | None = None,
    reuse_kernel: str | None = None,
) -> dict[str, Any]:
    use_known = known if (known and not already_decl) else None
    native = bool(use_known.get("native_0ulp", True)) if use_known else None
    role_info = resolve_l2_oss_role(native, direction=direction, track=track) if use_known else (None, None)
    out: dict[str, Any] = {
        "native_0ulp": native, "oss_role": role_info[0],
        "min_arch": str((use_known or {}).get("min_arch") or "sm90"),
        "ulp_constraint": (use_known or {}).get("ulp_constraint"),
        "precision": precision, "track": track, "l2_regime": "cold_l2",
        "small_m_latency": False, "bench_op": "", "files": sorted(set(files)),
        "evidence": evidence, "call_sites": list(call_sites or []), "examples": examples,
        "has_branch": has_branch, "saved_for_backward": saved_for_backward,
        "branch_consumers": list(branch_consumers or []), "already_declared": already_decl,
        "oss_ref": (use_known or {}).get("oss_ref"),
    }
    if reuse_kernel is not None:
        out["reuse_kernel"] = reuse_kernel
    if role_info[1] and evidence == "l2_oss_pattern_library":
        out["oss_role_reason"] = role_info[1]
    return out


def _assemble_static_ast_candidates(
    pair_records: dict[tuple[str, str], dict[str, Any]],
    chain_records: dict[tuple[str, ...], dict[str, Any]],
    horiz_records: dict[str, dict[str, Any]],
    declared_pairs: dict[tuple[str, str], list[tuple[str, str, set[str]]]],
    known_by_ops: dict[tuple[str, ...], dict[str, Any]],
    known_by_horiz: dict[str, dict[str, Any]],
    expand_models: Any,
    matching_upstreams: Any,
    target_arch: str,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    arch_rank = {"sm90": 90, "sm100": 100}
    tgt_rank = arch_rank.get(str(target_arch or "sm100").lower(), 100)
    subsumed: dict[tuple[str, str], set[str]] = defaultdict(set)

    for ops_seq, crec in chain_records.items():
        mods = expand_models(crec["models"])
        hit_m = set(mods)
        sub_pairs = [(ops_seq[i], ops_seq[i + 1]) for i in range(len(ops_seq) - 1)]
        src_ops, inh_files = set(), set(crec["files"])
        for op in ops_seq:
            oids, ofiles = matching_upstreams(op, hit_m)
            src_ops.update(oids)
            inh_files |= ofiles
        known = known_by_ops.get(ops_seq)
        min_arch = str((known or {}).get("min_arch") or "sm90").lower()
        if tgt_rank >= arch_rank.get(min_arch, 90):
            for sp in sub_pairs:
                subsumed[sp].update(hit_m)
        candidates.append(_make_fusion_candidate(
            fid=f"auto_fuse2d_{'__'.join(ops_seq)}",
            name=f"AST 2D Maximal Chain: {' -> '.join(ops_seq)}",
            fusion_wave="r1_oss_baseline" if known else "r1_candidate",
            selection_tier="L2_oss_pattern" if known else "L3_ast_rule",
            priority="P0" if (len(mods) >= 2 or known) else "P1",
            source_ops=sorted(src_ops), chain_ops=list(ops_seq),
            subsumed_pairs=[f"{a}__{b}" for a, b in sub_pairs], models=mods,
            rationale=f"Maximal unbranched {len(ops_seq)}-op chain across {len(mods)} model(s) (subsumes {', '.join(f'{a}->{b}' for a, b in sub_pairs)}): {', '.join(sorted(crec['examples'])[:2])}",
            extra=_static_extra(known, precision="fp8" if "fp8_quant" in ops_seq else "bf16", files=list(inh_files), evidence="static_forward_ast_chain", examples=sorted(crec["examples"]), call_sites=crec["call_sites"]),
        ))

    for (op_a, op_b), rec in pair_records.items():
        mods = expand_models(rec["models"])
        hit_m = set(mods)
        if hit_m and hit_m.issubset(subsumed.get((op_a, op_b), set())):
            continue
        ids_a, fa = matching_upstreams(op_a, hit_m)
        ids_b, fb = matching_upstreams(op_b, hit_m)
        b_cons = sorted(rec["branch_consumers"])[:6]
        reuse = next((ef for ef, esc, em in declared_pairs.get((op_a, op_b), ()) if esc == "shared" or (hit_m and hit_m.issubset(em))), None)
        already = reuse is not None
        known = known_by_ops.get((op_a, op_b))
        bnote = f" [branched: {', '.join(b_cons[:3])}]" if rec["has_branch"] else ""
        candidates.append(_make_fusion_candidate(
            fid=f"auto_fuse2d_{op_a}__{op_b}",
            name=f"AST 2D Fuse: {op_a} -> {op_b}",
            fusion_wave="r1_existing" if already else ("r1_oss_baseline" if known else "r1_candidate"),
            selection_tier="L1_existing" if already else ("L2_oss_pattern" if known else "L3_ast_rule"),
            priority="P0" if len(mods) >= 2 else "P1",
            source_ops=sorted(set(ids_a + ids_b)), chain_ops=[op_a, op_b], models=mods,
            rationale=f"Auto-derived from {len(mods)} model forward() AST def-use chain(s): {', '.join(sorted(rec['examples'])[:2])}{bnote}",
            extra=_static_extra(known, already_decl=already, precision="fp8" if "fp8_quant" in (op_a, op_b) else "bf16", files=list(set(rec["files"]) | fa | fb), evidence="static_forward_ast", examples=sorted(rec["examples"]), call_sites=rec["call_sites"], has_branch=bool(rec["has_branch"]), saved_for_backward=bool(rec.get("saved_for_backward", False)), branch_consumers=b_cons, reuse_kernel=reuse),
        ))

    for gkey, hrec in horiz_records.items():
        mods = expand_models(hrec["models"])
        lids, lfiles = matching_upstreams("linear", set(mods))
        known = known_by_horiz.get(gkey)
        candidates.append(_make_fusion_candidate(
            fid=f"auto_fuse2d_horizontal_{gkey}_proj",
            name=f"AST 2D Horizontal Fuse: {hrec['title']}",
            fusion_kind="horizontal_fuse", screen="horizontal_merge",
            fusion_wave="r1_oss_baseline" if known else "r1_candidate",
            selection_tier="L2_oss_pattern" if known else "L3_ast_rule",
            priority="P0" if len(mods) >= 2 else "P1",
            source_ops=sorted(lids), chain_ops=[gkey], models=mods,
            rationale=f"Same-input parallel {hrec['title']} across {len(mods)} model(s): {', '.join(sorted(hrec['examples'])[:2])}",
            extra=_static_extra(known, files=list(set(hrec["files"]) | lfiles), evidence="static_forward_ast_horizontal", examples=sorted(hrec["examples"])),
        ))
    return candidates


def _emit_oss_seed_candidates(
    candidates: list[dict[str, Any]],
    all_entries: list[dict[str, Any]],
    family_to_entries: dict[str, list[tuple[str, set[str], set[str], str, str]]],
    known_by_seed: dict[str, dict[str, Any]],
    model_order: list[str],
    expand_models: Any,
    matching_upstreams: Any,
) -> list[dict[str, Any]]:
    emitted = {str(c["id"]) for c in candidates}

    def _emit(seed: str, fid: str, name: str, models: list[str], src_ops: list[str], files: list[str], rationale: str) -> None:
        if not models or not src_ops or fid in emitted:
            return
        pat = known_by_seed.get(seed) or {}
        direction = str(pat.get("direction") or "fwd")
        track = str(pat.get("track") or ("backward_tol" if direction == "bwd" else "forward_0ulp"))
        candidates.append(_make_fusion_candidate(
            fid=fid, name=name, fusion_wave="r1_oss_baseline", selection_tier="L2_oss_pattern",
            direction=direction, priority="P0" if len(models) >= 2 else "P1",
            source_ops=sorted(set(src_ops)), chain_ops=list(pat.get("ops") or []),
            models=models, rationale=rationale,
            extra=_static_extra(pat, precision=str(pat.get("precision") or "bf16"), direction=direction, track=track, files=files, evidence="l2_oss_pattern_library", examples=[str(pat.get("oss_ref") or seed)]),
        ))
        emitted.add(fid)

    moe_entries = [e for e in all_entries if "moe" in str(e.get("id") or "") and e.get("category") != "comm_3d" and e.get("bucket") != "fused_2d"]
    if moe_raw := {m for e in moe_entries for m in (e.get("models") or [])}:
        moe_mods = expand_models(moe_raw)
        ast_r = [c for c in candidates if c["id"] == "auto_fuse2d_router__moe"]
        if ast_r:
            candidates = [c for c in candidates if c["id"] != "auto_fuse2d_router__moe"]
            emitted.discard("auto_fuse2d_router__moe")
        all_r_mods = expand_models(set(moe_mods) | {m for c in ast_r for m in (c.get("models") or [])})
        m_ids, m_files = matching_upstreams("moe", set(all_r_mods))
        _emit("moe_router_topk_permute", "auto_fuse2d_oss_router_topk_permute", "L2 OSS 2D Fuse: MoE Router Top-K + Align + Permute", all_r_mods, sorted(set(m_ids) | {op for c in ast_r for op in (c.get("source_ops") or [])}), sorted(set(m_files) | {f for c in ast_r for f in (c.get("files") or [])}), "L2 OSS pattern (SGLang/vLLM) merged with AST router->moe sites: fuse Router Top-K + token align/permute (forward requires deterministic scan replacing atomicAdd)")
        u_ids, u_files = matching_upstreams("moe", set(moe_mods))
        _emit("moe_unpermute_reduce_add", "auto_fuse2d_oss_moe_unpermute_sum", "L2 OSS 2D Fuse: MoE Unpermute + Top-K Weighted Sum + Residual", moe_mods, u_ids, sorted(u_files), "L2 OSS pattern (vLLM moe_sum / TE MoeCombine): deterministic fixed top-k slot reduction replacing atomicAdd")

    mla_entries = [e for e in all_entries if any(any(k in f for k in ("sparse_mla", "indexer.py")) for f in (e.get("files") or [])) and "deepseek" not in str(e.get("id") or "")]
    if mla_mods := expand_models({m for e in mla_entries for m in (e.get("models") or [])}):
        _emit("mla_concat_k_cache", "auto_fuse2d_oss_mla_concat_cache", "L2 OSS 2D Fuse: MLA K-Concat + Indexer Quant & Cache", mla_mods, [str(e["id"]) for e in mla_entries[:3]], [f for e in mla_entries for f in (e.get("files") or [])][:4], "L2 OSS pattern (SGLang concat_mla_k / vLLM indexer_k_quant_and_cache): native 0-ULP layout/quant fusion")

    swa_entries = [e for e in all_entries if any("attention_cute_sm100.py" in f for f in (e.get("files") or []))]
    if swa_mods := expand_models({m for e in swa_entries for m in (e.get("models") or [])}):
        _emit("fa4_score_mod_swa_skip", "auto_fuse2d_oss_fa4_swa_skip", "L2 OSS 2D Fuse: FA4 CuTe ScoreMod Softcap + SWA Block Skip", swa_mods, [str(e["id"]) for e in swa_entries[:2]], [f for e in swa_entries for f in (e.get("files") or [])][:4], "L2 OSS pattern (FA4 CuTe ScoreMod): in-register softcap and SWA block skip (SM100+ native 0-ULP baseline)")

    norm_ids, norm_files = matching_upstreams("rmsnorm", set(model_order), direction="bwd")
    norm_mods = expand_models({m for _, sm, _, _, _ in family_to_entries.get("rmsnorm", ()) for m in sm})
    if len(norm_mods) >= 2:
        _emit("add_rmsnorm_bwd_wide", "auto_fuse2d_oss_add_rmsnorm_bwd", "L2 OSS 2D Bwd Fuse: Residual Add + Wide RMSNorm Backward", norm_mods, norm_ids, sorted(norm_files), "L2 OSS backward baseline (QuACK/Liger/FlashInfer): backward_tol relaxes 0-ULP, allowing wide CTA/atomic reduction directly")

    if fp8_mods := expand_models({m for c in candidates if c["id"] in ("auto_fuse2d_swiglu_act__fp8_quant", "auto_fuse2d_moe__swiglu_act__fp8_quant") for m in (c.get("models") or [])}):
        f_ids, f_files = matching_upstreams("fp8_quant", set(fp8_mods), direction="bwd")
        mb_ids, mb_files = matching_upstreams("moe", set(fp8_mods), direction="bwd")
        _emit("dswiglu_fp8_quant_bwd", "auto_fuse2d_oss_dswiglu_fp8_bwd", "L2 OSS 2D Bwd Fuse: dSwiGLU + FP8 Dynamic Requant Backward", fp8_mods, sorted(set(f_ids + mb_ids)), sorted(f_files | mb_files), "L2 OSS backward baseline (DeepGEMM/QuACK): backward_tol relaxes 0-ULP for FP8 grad activation requantization")
    return candidates


def mine_static_fusion_candidates(
    repo_root: Path | str,
    pkg_dir: Path,
    models_map: dict[str, dict[str, Any]],
    *,
    shared_entries: list[dict[str, Any]] | None = None,
    exclusive_entries: list[dict[str, Any]] | None = None,
    existing_fusions: list[dict[str, Any]] | None = None,
    target_arch: str = "sm100",
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    aliases = {mid: tuple(str(a) for a in m["aliases"]) for mid, m in models_map.items()}
    scan_files = [fp for sd in (pkg_dir / "integrations" / "transformers", pkg_dir / "integrations" / "vllm", pkg_dir / "kernels") for fp in _walk_py_files(sd)]
    callee_ops = _build_two_hop_callee_entry_ops(pkg_dir)
    all_entries = list(shared_entries or []) + list(exclusive_entries or [])

    fam_entries: dict[str, list[tuple[str, set[str], set[str], str, str]]] = defaultdict(list)
    for se in all_entries:
        if se.get("category") == "comm_3d" or str(se.get("bucket") or "") == "fused_2d":
            continue
        sid, smods, sfiles = str(se.get("id") or ""), set(se.get("models") or []), set(se.get("files") or [])
        slayer = str(se.get("layer") or "shared_base").lower()
        sdir = str(se.get("direction") or ("bwd" if str(se.get("track") or "") == "backward_tol" else "fwd")).lower()
        blob = f"{sid} {se.get('name', '')} {' '.join(sfiles)}"
        for fam, pat in _OP_FAMILY_PATTERNS:
            if (pat.search(blob) or (fam in ("moe", "router") and ("common_moe" in sid or "moe/routing" in blob))) and all(x[0] != sid for x in fam_entries[fam]):
                fam_entries[fam].append((sid, smods, sfiles, slayer, sdir))

    pairs, chains, horiz, scanned_funcs = _scan_static_forward_ast(root, scan_files, aliases, callee_ops)
    decl_pairs: dict[tuple[str, str], list[tuple[str, str, set[str]]]] = defaultdict(list)
    for ef in existing_fusions or ():
        efile = str(ef.get("file") or (ef.get("files") or [""])[0])
        escope = str(ef.get("scope") or ("shared" if "/kernels/common/" in efile or "/kernels/gdn/" in efile else "model_exclusive"))
        emods = {str(m) for m in (ef.get("models") or ())}
        blob = f"{ef.get('id', '')} {ef.get('name', '')} {' '.join(ef.get('source_ops') or ())} {efile}".lower().replace("_", " ")
        hits = [fam for fam, pat in _OP_FAMILY_PATTERNS if pat.search(blob)]
        for i, hi in enumerate(hits):
            for j, hj in enumerate(hits):
                if i != j:
                    decl_pairs[(hi, hj)].append((efile, escope, emods))

    known_ops = {tuple(p["ops"]): p for p in KNOWN_FUSION_PATTERNS if p.get("ops") and str(p.get("direction") or "fwd") != "bwd"}
    known_horiz = {str(p["parallel_group"]): p for p in KNOWN_FUSION_PATTERNS if p.get("parallel_group")}
    known_seed = {str(p["oss_seed"]): p for p in KNOWN_FUSION_PATTERNS if p.get("oss_seed")}
    model_order = list(models_map.keys())

    def _expand_models(raw: set[str]) -> list[str]:
        hit = set(raw) | {mid for mid, info in models_map.items() if any(pm in raw for pm in (info.get("shared_family_with") or ()))}
        return [m for m in model_order if m in hit]

    def _match_upstreams(fam: str, hit_models: set[str], *, direction: str = "fwd") -> tuple[list[str], set[str]]:
        sh_ids, sh_files, sh_mods, ex_rows = [], set(), set(), []
        want_dir = str(direction or "fwd").lower()
        for fkey in ([fam, "linear"] if fam == "lm_head" else [fam]):
            for sid, smods, sfiles, slayer, sdir in fam_entries.get(fkey, ()):
                if (want_dir == "fwd" and sdir == "bwd") or (smods and hit_models and not (smods & hit_models)):
                    continue
                if slayer == "shared_base":
                    if sid not in sh_ids:
                        sh_ids.append(sid)
                    sh_files |= sfiles
                    sh_mods |= smods
                elif all(r[0] != sid for r in ex_rows):
                    ex_rows.append((sid, smods, sfiles))
        uncov = hit_models - sh_mods if hit_models else set()
        if len(hit_models) >= 2 and sh_ids and not uncov:
            return sh_ids[:4], sh_files
        c_ids, c_files = list(sh_ids), set(sh_files)
        for eid, emods, efiles in ex_rows:
            if not sh_ids or not hit_models or (emods & uncov):
                if eid not in c_ids:
                    c_ids.append(eid)
                c_files |= efiles
        return c_ids[:4], c_files

    cands = _assemble_static_ast_candidates(pairs, chains, horiz, decl_pairs, known_ops, known_horiz, _expand_models, _match_upstreams, target_arch)
    cands = _emit_oss_seed_candidates(cands, all_entries, fam_entries, known_seed, model_order, _expand_models, _match_upstreams)
    cands.sort(key=lambda c: (-int(c["fan_in"]), _PRIO_RANK.get(c["priority"], 1), c["id"]))
    return {"files_scanned": len(scan_files), "functions_scanned": scanned_funcs, "candidates": cands}


def _normalize_kernel_name(raw_name: str) -> str:
    s = re.sub(r"<[^>]*>|\([^)]*\)|\b(?:void|__global__|__device__|at::native::|cutlass::)\b", "", raw_name.strip())
    s = re.sub(r"[^a-zA-Z0-9_]+", "_", re.sub(r"^triton_", "", s)).strip("_")
    return "_".join([p for p in s.split("_") if p and not p.isdigit()][:4]).lower() or "kernel"


def mine_trace_fusion_candidates(
    trace_path: Path | str,
    *,
    min_pair_share_pct: float = 0.0,
    max_gap_us: float = 15.0,
    min_occurrences: int = 2,
    top_k: int = 10,
) -> dict[str, Any]:
    """Mine adjacent GPU kernel fusion candidates directly from a real profiler trace JSON."""
    tp = Path(trace_path).resolve()
    if not tp.is_file():
        raise FileNotFoundError(f"Trace file not found: {tp}")
    doc = json.loads(tp.read_text(encoding="utf-8"))
    raw_evs = (doc.get("traceEvents") or doc.get("events") or []) if isinstance(doc, dict) else (doc if isinstance(doc, list) else [])

    gpu_evs: list[dict[str, Any]] = []
    for ev in raw_evs:
        if not isinstance(ev, dict) or str(ev.get("ph", "X")) not in ("X", "complete", ""):
            continue
        name = str(ev.get("name", "")).strip()
        cat = str(ev.get("cat", "")).lower()
        if not name or (cat and not any(k in cat for k in ("kernel", "gpu", "cuda", "triton", "cute")) and "ts_us" not in ev):
            continue
        dur = float(ev.get("dur", ev.get("dur_us", 0.0)) or 0.0)
        if dur <= 0.0:
            continue
        args = ev.get("args") if isinstance(ev.get("args"), dict) else {}
        gpu_evs.append({"name": name, "norm": _normalize_kernel_name(name), "ts": float(ev.get("ts", ev.get("ts_us", 0.0)) or 0.0), "dur": dur, "stream": str(ev.get("stream", args.get("stream", ev.get("tid", "0"))))})

    total_us = sum(e["dur"] for e in gpu_evs)
    if total_us <= 0.0 or len(gpu_evs) < 2:
        return {"trace_path": str(tp), "total_gpu_us": 0.0, "events_parsed": len(gpu_evs), "candidates": []}

    by_stream: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in gpu_evs:
        by_stream[e["stream"]].append(e)

    pairs: dict[tuple[str, str], dict[str, Any]] = {}
    triples: dict[tuple[str, str, str], dict[str, Any]] = {}
    batches: dict[str, dict[str, Any]] = {}
    for evs in by_stream.values():
        evs.sort(key=lambda x: (x["ts"], x["dur"]))
        for a, b in zip(evs, evs[1:]):
            if _SYNC_MEM_KERNEL_RE.search(a["name"]) or _SYNC_MEM_KERNEL_RE.search(b["name"]):
                continue
            ac, bc = bool(_COMM_KERNEL_RE.search(a["name"])), bool(_COMM_KERNEL_RE.search(b["name"]))
            gap = b["ts"] - (a["ts"] + a["dur"])
            if (ac and bc) or gap < -1.0 or gap > max_gap_us:
                continue
            if a["norm"] == b["norm"]:
                if not ac and max(a["dur"], b["dur"]) <= 20.0:
                    st = batches.setdefault(a["norm"], {"count": 0, "sum_dur": 0.0, "sum_gap": 0.0})
                    st["count"] += 1
                    st["sum_dur"] += b["dur"]
                    st["sum_gap"] += max(0.0, gap)
                continue
            st = pairs.setdefault((a["norm"], b["norm"]), {"is_3d": ac or bc, "count": 0, "sum_dur": 0.0, "sum_gap": 0.0, "sum_min": 0.0})
            st["count"] += 1
            st["sum_dur"] += a["dur"] + b["dur"]
            st["sum_gap"] += max(0.0, gap)
            st["sum_min"] += min(a["dur"], b["dur"])
        for a, b, c in zip(evs, evs[1:], evs[2:]):
            if len({a["norm"], b["norm"], c["norm"]}) < 3 or any(_SYNC_MEM_KERNEL_RE.search(x["name"]) for x in (a, b, c)):
                continue
            cflags = [bool(_COMM_KERNEL_RE.search(x["name"])) for x in (a, b, c)]
            g1, g2 = b["ts"] - (a["ts"] + a["dur"]), c["ts"] - (b["ts"] + b["dur"])
            if all(cflags) or not (-1.0 <= g1 <= max_gap_us and -1.0 <= g2 <= max_gap_us):
                continue
            tst = triples.setdefault((a["norm"], b["norm"], c["norm"]), {"is_3d": any(cflags), "count": 0, "sum_dur": 0.0, "sum_gap": 0.0, "sum_saved": 0.0})
            tst["count"] += 1
            tst["sum_dur"] += a["dur"] + b["dur"] + c["dur"]
            tst["sum_gap"] += max(0.0, g1) + max(0.0, g2)
            tst["sum_saved"] += (a["dur"] + b["dur"] + c["dur"]) - max(a["dur"], b["dur"], c["dur"])

    def _trace_extra(cnt: int, sum_dur: float, sum_gap: float, est_total: float, share_pct: float) -> dict[str, Any]:
        return {
            "saving_kind": "upper_bound_unverified", "occurrences": cnt,
            "pair_share_pct": round(share_pct, 2), "avg_pair_us": round(sum_dur / max(1, cnt), 2),
            "avg_gap_us": round(sum_gap / max(1, cnt), 2), "est_delta_t_us": round(est_total / max(1, cnt), 2),
            "est_total_saved_us": round(est_total, 2),
        }

    mined: list[dict[str, Any]] = []
    subsumed: set[tuple[str, str]] = set()
    for (oa, ob, oc), tst in triples.items():
        if tst["count"] < min_occurrences:
            continue
        p1, p2 = pairs.get((oa, ob), {}).get("count", 0), pairs.get((ob, oc), {}).get("count", 0)
        share, est = (tst["sum_dur"] / total_us) * 100.0, tst["sum_gap"] + tst["sum_saved"]
        if p1 > 0 and p2 > 0 and tst["count"] >= 0.8 * max(p1, p2) and est > 0.0 and (min_pair_share_pct <= 0.0 or share >= min_pair_share_pct):
            subsumed.update(((oa, ob), (ob, oc)))
            is3 = bool(tst["is_3d"])
            mined.append(_make_fusion_candidate(
                fid=(f"trace_fuse3d_{oa}__{ob}__{oc}" if is3 else f"trace_fuse_{oa}__{ob}__{oc}")[:56],
                name=f"Trace {'3D ' if is3 else ''}Maximal Chain: {oa} -> {ob} -> {oc}",
                fusion_dim="3d" if is3 else "2d", fusion_wave="r2_trace_agent", selection_tier="L3_trace",
                bucket="fused_3d" if is3 else "fused_2d", screen="comm_overlap" if is3 else "traffic",
                priority="P0" if share >= 5.0 else "P1", source_ops=[oa, ob, oc], chain_ops=[oa, ob, oc],
                subsumed_pairs=[f"{oa}__{ob}", f"{ob}__{oc}"],
                rationale=f"Maximal 3-op {'3D comm+compute' if is3 else '2D'} trace chain ({tst['count']}x, upper-bound est_saved {est:.1f}us, subsumes {oa}->{ob} & {ob}->{oc})",
                extra=_trace_extra(tst["count"], tst["sum_dur"], tst["sum_gap"], est, share),
            ))
    for (oa, ob), st in pairs.items():
        if (oa, ob) in subsumed or st["count"] < min_occurrences:
            continue
        share, est = (st["sum_dur"] / total_us) * 100.0, st["sum_gap"] + st["sum_min"]
        if est <= 0.0 or (min_pair_share_pct > 0.0 and share < min_pair_share_pct):
            continue
        is3, avg_p = bool(st["is_3d"]), st["sum_dur"] / max(1, st["count"])
        mined.append(_make_fusion_candidate(
            fid=(f"trace_fuse3d_{oa}__{ob}" if is3 else f"trace_fuse_{oa}__{ob}")[:56],
            name=f"Trace {'3D ' if is3 else ''}Fuse: {oa} -> {ob}",
            fusion_dim="3d" if is3 else "2d", fusion_wave="r2_trace_agent", selection_tier="L3_trace",
            bucket="fused_3d" if is3 else "fused_2d", screen="comm_overlap" if is3 else ("launch" if avg_p <= 20.0 else "traffic"),
            priority="P0" if share >= 5.0 else "P1", source_ops=[oa, ob], chain_ops=[oa, ob],
            rationale=f"Auto-mined {'3D comm+compute ' if is3 else ''}from real trace ({st['count']}x adjacent, est_saved {est:.1f}us, {share:.2f}% GPU time)",
            extra=_trace_extra(st["count"], st["sum_dur"], st["sum_gap"], est, share),
        ))
    for op, bst in batches.items():
        share, est = (bst["sum_dur"] / total_us) * 100.0, bst["sum_gap"] + 0.5 * bst["sum_dur"]
        if bst["count"] < min_occurrences or est <= 0.0 or (min_pair_share_pct > 0.0 and share < min_pair_share_pct):
            continue
        mined.append(_make_fusion_candidate(
            fid=f"trace_batch_{op}"[:56], name=f"Trace Horizontal Batch: {op} x{bst['count'] + 1}",
            fusion_kind="horizontal_batch", fusion_wave="r2_trace_agent", selection_tier="L3_trace",
            screen="launch", priority="P0" if share >= 5.0 else "P1", source_ops=[op], chain_ops=[op],
            rationale=f"Repeated adjacent short {op} kernels ({bst['count'] + 1}x); candidate for horizontal batch/grouped kernel",
            extra=_trace_extra(bst["count"], bst["sum_dur"], bst["sum_gap"], est, share),
        ))
    mined.sort(key=lambda x: (-x["est_total_saved_us"], -x["pair_share_pct"], -x["occurrences"], x["id"]))
    per_k: dict[str, dict[str, Any]] = {}
    for e in gpu_evs:
        rec = per_k.setdefault(e["norm"], {"kernel": e["norm"], "raw_sample": e["name"], "sum_dur_us": 0.0, "count": 0})
        rec["sum_dur_us"] += e["dur"]
        rec["count"] += 1
    kshares = sorted(({**r, "sum_dur_us": round(r["sum_dur_us"], 2), "share_pct": round((r["sum_dur_us"] / total_us) * 100.0, 2)} for r in per_k.values()), key=lambda x: (-x["share_pct"], x["kernel"]))
    return {"trace_path": str(tp), "total_gpu_us": round(total_us, 2), "events_parsed": len(gpu_evs), "candidates": mined[:top_k], "kernel_shares": kshares}
