# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Layer 2: Existing fused kernel inventory, 2-hop static AST 2D fusion mining, and Trace mining."""
from __future__ import annotations

import ast
import json
import re
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from tools.kernel_sol_opt.planner.graph import (
    _PRIO_RANK,
    _infer_models_from_name,
    _walk_py_files,
)

_PLUMBING_CALLS: frozenset[str] = frozenset(
    {
        "int", "float", "bool", "str", "len", "range", "enumerate", "zip", "list", "tuple", "dict", "set",
        "min", "max", "sum", "abs", "round", "isinstance", "hasattr", "getattr", "setattr", "type",
        "print", "format", "append", "extend", "pop", "get", "items", "keys", "values", "update",
        "view", "reshape", "contiguous", "transpose", "permute", "unsqueeze", "squeeze", "flatten",
        "chunk", "split", "narrow", "slice", "clone", "detach", "to", "type_as", "view_as", "expand",
        "repeat", "cat", "stack", "empty", "empty_like", "zeros", "zeros_like", "ones", "ones_like",
        "full", "arange", "tensor", "as_tensor", "size", "shape", "dim", "numel", "stride", "dtype",
        "device", "is_contiguous", "data_ptr", "untyped_storage", "save_for_backward", "mark_non_differentiable",
        "set_materialize_grads", "is_sm100", "require_sm100", "assert", "warnings", "warn",
    }
)

_COMM_CALL_RE = re.compile(
    r"(all_?reduce|all_?gather|reduce_?scatter|all_?to_?all|all2all|ep_all2all|tp_tree|ep_tree|ep_hier|p2p|barrier|ring_attn)",
    re.IGNORECASE,
)

# Ordered specificity: earlier patterns match before generic fallbacks.
_OP_FAMILY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("fp8_quant", re.compile(r"(fp8.*quant|quant.*fp8|quantize_act|act_quant|per_token.*quant|per_block.*quant)", re.IGNORECASE)),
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
    ("attn", re.compile(r"(flash_?attn|fa4|sparse_?mla|mla_?attn|qsa_?attn|\bswa\b|self_?attn|scaled_?dot_?product|attention_?forward)", re.IGNORECASE)),
    ("linear", re.compile(r"(linear|\bgemm\b|gemm_|_gemm|matmul|qkv_?proj|q_proj|k_proj|v_proj|o_proj|out_proj|gate_proj|up_proj|down_proj|q_a_proj|q_b_proj|kv_a_proj|kv_b_proj)", re.IGNORECASE)),
)

_LIGHT_FUSIBLE_OPS: frozenset[str] = frozenset({"rmsnorm", "rope", "fp8_quant", "mhc", "sconv", "swiglu_act", "router"})
_HEAVY_COMPUTE_OPS: frozenset[str] = frozenset({"linear", "moe", "attn", "gdn", "lm_head"})
_FUSIBLE_EXPLICIT_PAIRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("lm_head", "cross_entropy"),
        ("fp8_quant", "linear"),
        ("fp8_quant", "moe"),
        ("rmsnorm", "fp8_quant"),
        ("rmsnorm", "rope"),
        ("rmsnorm", "linear"),
        ("mhc", "rmsnorm"),
        ("mhc", "fp8_quant"),
        ("rope", "attn"),
        ("sconv", "gdn"),
        ("linear", "swiglu_act"),
        ("swiglu_act", "fp8_quant"),
        ("swiglu_act", "linear"),
        ("router", "moe"),
        ("linear", "rmsnorm"),
        ("attn", "rmsnorm"),
    }
)


def _call_target_name(node: ast.Call) -> str:
    fn = node.func
    if isinstance(fn, ast.Name):
        return fn.id
    if isinstance(fn, ast.Attribute):
        if isinstance(fn.value, ast.Name) and fn.value.id in ("self", "module", "mod", "layer", "F"):
            return fn.attr
        if isinstance(fn.value, ast.Attribute):
            return f"{fn.value.attr}.{fn.attr}"
        return fn.attr
    return ""


_HELPER_PREFIX_RE = re.compile(
    r"^_?(?:match|check|validate|resolve|get|set|extract|make|build|load|is|has|infer|ensure|require|parse|format|init|setup|register|install|bind|wrap|patch)_",
    re.IGNORECASE,
)


def _classify_call_op(call_name: str) -> str | None:
    if not call_name:
        return None
    tail = call_name.rsplit(".", 1)[-1]
    if tail in _PLUMBING_CALLS or tail.startswith("__") or _HELPER_PREFIX_RE.match(tail):
        return None
    if _COMM_CALL_RE.search(call_name):
        return "__comm_barrier__"
    for family, pat in _OP_FAMILY_PATTERNS:
        if pat.search(call_name):
            return family
    return None


def _is_fusible_2d_pair(op_a: str, op_b: str) -> bool:
    if op_a == op_b or "__comm_barrier__" in (op_a, op_b):
        return False
    if (op_a, op_b) in _FUSIBLE_EXPLICIT_PAIRS:
        return True
    if op_a in _HEAVY_COMPUTE_OPS and op_b in _HEAVY_COMPUTE_OPS:
        return False
    if op_a in _LIGHT_FUSIBLE_OPS and op_b in _LIGHT_FUSIBLE_OPS:
        return True
    return False


def _assigned_names(target: ast.AST) -> set[str]:
    names: set[str] = set()
    if isinstance(target, ast.Name):
        names.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            names.update(_assigned_names(elt))
    return names


def _loaded_names(node: ast.AST) -> set[str]:
    return {
        n.id
        for n in ast.walk(node)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }


def _extract_calls_and_nested_pairs(expr: ast.AST) -> tuple[list[tuple[str, str, set[str]]], list[tuple[str, str, str, str]]]:
    """Return ``(calls, nested_pairs)`` where nested pairs represent direct ``op_b(op_a(...))`` dataflow."""
    calls: list[tuple[str, str, set[str]]] = []
    nested: list[tuple[str, str, str, str]] = []

    def _visit(node: ast.AST) -> tuple[str, str] | None:
        if isinstance(node, ast.Call):
            raw = _call_target_name(node)
            fam = _classify_call_op(raw)
            child_ops: list[tuple[str, str]] = []
            for a in node.args:
                c = _visit(a)
                if c:
                    child_ops.append(c)
            for kw in node.keywords:
                c = _visit(kw.value)
                if c:
                    child_ops.append(c)
            if fam:
                arg_vars: set[str] = set()
                for a in node.args:
                    arg_vars.update(_loaded_names(a))
                for kw in node.keywords:
                    arg_vars.update(_loaded_names(kw.value))
                calls.append((fam, raw, arg_vars))
                for c_fam, c_raw in child_ops:
                    nested.append((c_fam, c_raw, fam, raw))
                return (fam, raw)
            return child_ops[0] if child_ops else None
        last_op: tuple[str, str] | None = None
        for child in ast.iter_child_nodes(node):
            c = _visit(child)
            if c:
                last_op = c
        return last_op

    _visit(expr)
    return calls, nested


_EXISTING_2D_FUSED_RE = re.compile(
    r"(fus|tp_tree_cute|norm_rope|small_m_cute|sm100_cute_small_m|gated_residual|up_gate|gated_gelu|mhc|attn_res|prologue|moe_complete)",
    re.IGNORECASE,
)
_EXISTING_3D_FUSED_RE = re.compile(
    r"(tp_tree|ep_all2all|ep_hier|fp8_all_gather)",
    re.IGNORECASE,
)
_NON_FUSED_HELPER_RE = re.compile(
    r"(arch|aot_cache|ptx_|dummy|degradation|checkpoint_frame|^spec$|sleep|cache|copy|glue|runtime|dispatch|_common$|^common$|_base$|^base$|^ops$|^output$|topk|contiguous|^gate$|producer)",
    re.IGNORECASE,
)


def discover_existing_fused_kernels(
    repo_root: Path | str,
    pkg_dir: Path,
    models_map: dict[str, dict[str, Any]],
    graph: dict[str, Any],
    *,
    shared_roots: set[str],
) -> list[dict[str, Any]]:
    """Inventory strictly true 2D cross-op fused kernels and 3D compute+comm fused kernels.

    Excludes pure 2D base attention ops (``fa4``, ``vit_fa4``, ``gdn`` non-fused files),
    pure 3D comm primitives (``dist_p2p``, ``ep_tree``, ``symm_p2p``), single-GPU stream
    schedulers (``moe_streams``), and integration glue.
    """
    root = Path(repo_root).resolve()
    model_aliases: dict[str, tuple[str, ...]] = {
        mid: tuple(str(a) for a in m["aliases"]) for mid, m in models_map.items()
    }
    model_ids = list(models_map.keys())
    rel_to_mod: dict[str, str] = graph["rel_to_mod"]
    rev: dict[str, set[str]] = graph["rev"]
    hubs: set[str] = graph["hubs"]

    def _reach_models(seed_mod: str, rel: str) -> list[str]:
        hits: set[str] = set(_infer_models_from_name(rel, model_aliases))
        if seed_mod:
            visited: set[str] = {seed_mod}
            q: deque[str] = deque([seed_mod])
            while q:
                cur = q.popleft()
                cur_m = _infer_models_from_name(cur, model_aliases)
                hits.update(cur_m)
                for caller in rev.get(cur, ()):
                    if caller in visited or caller in hubs:
                        continue
                    # Never bounce out of a model-owned file into a cross-model file
                    if cur_m and not _infer_models_from_name(caller, model_aliases):
                        continue
                    visited.add(caller)
                    q.append(caller)
        extra: set[str] = set()
        for mid, minfo in models_map.items():
            for pm in minfo.get("shared_family_with", []):
                if pm in hits:
                    extra.add(mid)
        hits |= extra
        return [m for m in model_ids if m in hits]

    entries: list[dict[str, Any]] = []
    # 1. Scan real fused kernel implementations under kernels/
    kernels_dir = pkg_dir / "kernels"
    for fp in _walk_py_files(kernels_dir):
        if fp.name == "__init__.py" or fp.name.startswith("_"):
            continue
        krel = fp.relative_to(kernels_dir).as_posix()
        if _NON_FUSED_HELPER_RE.search(fp.stem):
            continue
        is_3d = bool(_EXISTING_3D_FUSED_RE.search(fp.stem)) and "tp_tree_cute" not in fp.stem.lower()
        is_2d = bool(_EXISTING_2D_FUSED_RE.search(fp.stem))
        if not (is_2d or is_3d):
            continue
        rel = fp.relative_to(root).as_posix()
        mod = rel_to_mod.get(rel, "")
        models = _reach_models(mod, rel)
        parts = fp.relative_to(kernels_dir).parts
        # Scope is determined by directory placement (shared_roots -> shared; kernels/<model>/ -> model_exclusive)
        is_shared = len(parts) >= 1 and parts[0] in shared_roots
        entries.append(
            {
                "id": re.sub(r"[^a-zA-Z0-9_]+", "_", krel.replace(".py", "")).lower(),
                "name": fp.stem,
                "file": rel,
                "dim": "3d" if is_3d else "2d",
                "scope": "shared" if is_shared else "model_exclusive",
                "models": models,
                "fan_in": len(models),
                "fusion_state": "already_fused",
            }
        )

    # 2. Include verified 3D training compute+comm overlap kernel bridge (veomni/fp8_all_gather.py)
    fp_ag = pkg_dir / "integrations" / "veomni" / "fp8_all_gather.py"
    if fp_ag.is_file():
        rel = fp_ag.relative_to(root).as_posix()
        veomni_dir = pkg_dir / "integrations" / "veomni"
        ag_hits: set[str] = set()
        for vfp in _walk_py_files(veomni_dir):
            if vfp.name.startswith("_") or vfp.name == "fp8_all_gather.py":
                continue
            vtxt = vfp.read_text(encoding="utf-8", errors="ignore")
            if re.search(r"(register_glm5_fp8_all_gather|run_veomni_fp8_post_parallelize|fp8_all_gather)", vtxt):
                ag_hits.update(_infer_models_from_name(vfp.stem, model_aliases))
        models = [m for m in model_ids if m in ag_hits]
        entries.append(
            {
                "id": "integrations_veomni_fp8_all_gather",
                "name": "fp8_all_gather",
                "file": rel,
                "dim": "3d",
                "scope": "shared",
                "models": models,
                "fan_in": len(models),
                "fusion_state": "already_fused",
            }
        )

    entries.sort(key=lambda x: (x["dim"], -int(x["fan_in"]), x["file"]))
    return entries


def _build_two_hop_callee_entry_ops(pkg_dir: Path) -> dict[str, set[str]]:
    """Summarize internal entry ops of wrapper functions (e.g. ``sm100_fp8_linear_autograd`` -> ``fp8_quant``).

    Fixes single-function AST blind spots where ``modeling.py`` calls a high-level wrapper
    whose internal first step is ``fp8_quant`` or ``cross_entropy``/``selected_logprob``.
    """
    summary: dict[str, set[str]] = defaultdict(set)
    scan_roots = [
        pkg_dir / "kernels" / "common" / "fp8",
        pkg_dir / "kernels" / "common" / "moe",
        pkg_dir / "kernels" / "common" / "logprob",
        pkg_dir / "integrations" / "transformers",
    ]
    for sr in scan_roots:
        if not sr.is_dir():
            continue
        for fp in _walk_py_files(sr):
            # Limit to shared kernel wrappers and base helper modules to keep signal sharp
            if sr.name == "transformers" and not (
                fp.name.startswith("_") or fp.name in ("chunked_output.py", "fused_head.py", "controlled_linear.py")
            ):
                continue
            try:
                tree = ast.parse(fp.read_text(encoding="utf-8", errors="ignore"))
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                fname = node.name
                if fname.startswith("__"):
                    continue
                low = fname.lower()
                ops_inside: set[str] = set()
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call):
                        cfam = _classify_call_op(_call_target_name(sub))
                        if cfam and cfam != "__comm_barrier__":
                            ops_inside.add(cfam)
                # Record entry/internal op hints for FP8 wrappers and chunked head wrappers
                if "fp8" in low and ("fp8_quant" in ops_inside or "linear" in low or "moe" in low):
                    summary[fname].add("fp8_quant")
                if ("chunked" in low or "selected_logprob" in low or "fused_head" in low) and (
                    "cross_entropy" in ops_inside or "logprob" in low or "chunked" in low
                ):
                    summary[fname].add("cross_entropy")
    return summary


def mine_static_fusion_candidates(
    repo_root: Path | str,
    pkg_dir: Path,
    models_map: dict[str, dict[str, Any]],
    *,
    shared_entries: list[dict[str, Any]] | None = None,
    exclusive_entries: list[dict[str, Any]] | None = None,
    existing_fusions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Mine 2D fusion candidates via 2-hop inter-procedural AST def-use scanning."""
    root = Path(repo_root).resolve()
    model_aliases: dict[str, tuple[str, ...]] = {
        mid: tuple(str(a) for a in m["aliases"]) for mid, m in models_map.items()
    }
    search_dirs = [
        pkg_dir / "integrations" / "transformers",
        pkg_dir / "integrations" / "vllm",
        pkg_dir / "kernels",
    ]
    scan_files: list[Path] = []
    for sd in search_dirs:
        scan_files.extend(_walk_py_files(sd))

    callee_entry_ops = _build_two_hop_callee_entry_ops(pkg_dir)

    # Index Phase-1 shared & Phase-2 exclusive base_2d targets by op family with their model sets
    # so mined fused_2d edges only bind upstream targets that share at least one model.
    family_to_entries: dict[str, list[tuple[str, set[str], set[str]]]] = defaultdict(list)
    for se in list(shared_entries or []) + list(exclusive_entries or []):
        if se.get("category") == "comm_3d" or str(se.get("bucket") or "") == "fused_2d":
            continue
        sid = str(se.get("id") or "")
        smodels = set(se.get("models") or [])
        sfiles = set(se.get("files") or [])
        sblob = f"{sid} {se.get('name', '')} {' '.join(sfiles)}"
        for fam, pat in _OP_FAMILY_PATTERNS:
            if pat.search(sblob) or (fam in ("moe", "router") and ("common_moe" in sid or "moe/routing" in sblob)):
                if all(existing_id != sid for existing_id, _, _ in family_to_entries[fam]):
                    family_to_entries[fam].append((sid, smodels, sfiles))

    pair_records: dict[tuple[str, str], dict[str, Any]] = {}
    scanned_funcs = 0

    def _add_pair_hit(
        op_a: str,
        raw_a: str,
        op_b: str,
        raw_b: str,
        rel_models: list[str],
        rel: str,
        lineno: int,
    ) -> None:
        if not _is_fusible_2d_pair(op_a, op_b):
            return
        key = (op_a, op_b)
        rec = pair_records.setdefault(
            key,
            {
                "op_a": op_a,
                "op_b": op_b,
                "models": set(),
                "files": set(),
                "call_sites": [],
                "examples": set(),
            },
        )
        rec["models"].update(rel_models)
        rec["files"].add(rel)
        site = f"{rel}:{lineno}"
        if len(rec["call_sites"]) < 6 and site not in rec["call_sites"]:
            rec["call_sites"].append(site)
        if len(rec["examples"]) < 4:
            rec["examples"].add(f"{raw_a} -> {raw_b}")

    for fp in scan_files:
        rel = fp.relative_to(root).as_posix()
        rel_models = _infer_models_from_name(rel, model_aliases)
        if not rel_models:
            continue
        try:
            tree = ast.parse(fp.read_text(encoding="utf-8", errors="ignore"))
        except SyntaxError:
            continue

        # File-level two-hop signals for chunked lm_head -> selected_logprob/cross_entropy
        if fp.name in ("chunked_output.py", "fused_head.py"):
            _add_pair_hit(
                "lm_head",
                "lm_head",
                "cross_entropy",
                f"{fp.stem}.selected_logprobs",
                rel_models,
                rel,
                1,
            )

        # File-level two-hop signal for FP8-policy models (where RMSNorm output feeds
        # runtime-injected FP8 linear projections like _FP8_LINEAR_SUFFIXES / sm100_fp8_linear)
        src_text = fp.read_text(encoding="utf-8", errors="ignore")
        if (
            re.search(r"(_FP8_LINEAR_SUFFIXES|sm100_fp8_linear|fp8_linear_autograd|fp8_w8a8)", src_text)
            and re.search(r"(rms_?norm|input_layernorm|attn_norm|ffn_norm)", src_text, re.IGNORECASE)
        ):
            _add_pair_hit(
                "rmsnorm",
                "rms_norm",
                "fp8_quant",
                f"{fp.stem}[fp8_linear_policy:fp8_quant]",
                rel_models,
                rel,
                1,
            )

        def _is_pure_view_expr(expr: ast.AST) -> bool:
            """Only propagate SSA producer across pure tensor plumbing (never across unknown sublayers like self.ffn)."""
            for n in ast.walk(expr):
                if isinstance(n, ast.Call):
                    cname = _call_target_name(n)
                    tail = cname.rsplit(".", 1)[-1]
                    if tail not in _PLUMBING_CALLS:
                        return False
            return True

        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            fname = node.name.lower()
            if not (
                fname == "forward"
                or fname.endswith("_forward")
                or "forward" in fname
                or fname.endswith(("_layer", "_block", "_mlp", "_attn", "_norm", "_moe", "_sconv"))
            ):
                continue
            scanned_funcs += 1

            # Walk statements propagating outer var_producer into nested if/for/with blocks (shallow copy)
            def _walk_stmts(
                stmts: list[ast.stmt],
                init_env: dict[str, tuple[str, int, str]],
                base_idx: int = 0,
            ) -> None:
                var_producer = dict(init_env)
                for offset, stmt in enumerate(stmts):
                    idx = base_idx + offset
                    if isinstance(stmt, (ast.If, ast.For, ast.With)):
                        if stmt.body:
                            _walk_stmts(list(stmt.body), var_producer, idx + 1)
                        if isinstance(stmt, ast.If) and stmt.orelse:
                            _walk_stmts(list(stmt.orelse), var_producer, idx + 1)
                        continue
                    val_expr: ast.AST | None = None
                    lhs: set[str] = set()
                    if isinstance(stmt, ast.Assign):
                        val_expr = stmt.value
                        for t in stmt.targets:
                            lhs.update(_assigned_names(t))
                    elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                        val_expr = stmt.value
                        lhs.update(_assigned_names(stmt.target))
                    elif isinstance(stmt, ast.Return) and stmt.value is not None:
                        val_expr = stmt.value
                    elif isinstance(stmt, ast.Expr):
                        val_expr = stmt.value
                    if val_expr is None:
                        continue

                    calls, nested_pairs = _extract_calls_and_nested_pairs(val_expr)
                    if not calls:
                        if lhs:
                            if _is_pure_view_expr(val_expr):
                                used = _loaded_names(val_expr)
                                for u in used:
                                    if u in var_producer:
                                        for ln in lhs:
                                            var_producer[ln] = var_producer[u]
                                        break
                            else:
                                # Unknown sublayer call (e.g. self.ffn(x)) kills prior producer on reassigned vars
                                for ln in lhs:
                                    var_producer.pop(ln, None)
                        continue

                    if any(fam == "__comm_barrier__" for fam, _, _ in calls):
                        var_producer.clear()
                        continue

                    lineno = int(getattr(stmt, "lineno", 0))

                    # Edge type B: Direct nested expression dataflow `op_b(op_a(...))`
                    for op_a, raw_a, op_b, raw_b in nested_pairs:
                        _add_pair_hit(op_a, raw_a, op_b, raw_b, rel_models, rel, lineno)
                        tail_b = raw_b.rsplit(".", 1)[-1]
                        for hop_op in callee_entry_ops.get(tail_b, ()):
                            _add_pair_hit(op_a, raw_a, hop_op, f"{raw_b}[2-hop:{hop_op}]", rel_models, rel, lineno)

                    # Edge type A: True SSA def-use chain `x = op_a(...); op_b(..., x, ...)`
                    for op_b, raw_b, arg_vars in calls:
                        tail_b = raw_b.rsplit(".", 1)[-1]
                        hop_ops = callee_entry_ops.get(tail_b, ())
                        for v in arg_vars:
                            if v in var_producer:
                                p_op, p_idx, p_raw = var_producer[v]
                                if idx - p_idx <= 4:
                                    _add_pair_hit(p_op, p_raw, op_b, raw_b, rel_models, rel, lineno)
                                    for hop_op in hop_ops:
                                        _add_pair_hit(p_op, p_raw, hop_op, f"{raw_b}[2-hop:{hop_op}]", rel_models, rel, lineno)
                        # Two-hop FP8 MoE internal SwiGLU -> FP8 requant pattern
                        if "fp8" in tail_b.lower() and ("moe" in tail_b.lower() or "swiglu" in tail_b.lower()):
                            _add_pair_hit("swiglu_act", f"{raw_b}[swiglu]", "fp8_quant", f"{raw_b}[fp8_requant]", rel_models, rel, lineno)
                        # Two-hop FP8 Linear prologue RMSNorm -> FP8 quant when file uses both rmsnorm & fp8_linear
                        if "fp8_linear" in tail_b.lower() or "fp8_gemm" in tail_b.lower():
                            for p_op, p_idx, p_raw in var_producer.values():
                                if p_op == "rmsnorm" and idx - p_idx <= 4:
                                    _add_pair_hit("rmsnorm", p_raw, "fp8_quant", f"{raw_b}[2-hop:fp8_quant]", rel_models, rel, lineno)

                    # Outermost call produces LHS variables
                    out_op, out_raw, _ = calls[-1]
                    for ln in lhs:
                        var_producer[ln] = (out_op, idx, out_raw)

            _walk_stmts(list(node.body), {})

    # Check which pairs are already covered by declared topology fusions
    declared_pairs: set[tuple[str, str]] = set()
    for ef in existing_fusions or []:
        eid = str(ef.get("id") or "").lower()
        ename = str(ef.get("name") or "").lower()
        blob = f"{eid} {ename} {' '.join(ef.get('source_ops') or [])}"
        hits = [fam for fam, pat in _OP_FAMILY_PATTERNS if pat.search(blob)]
        for i in range(len(hits)):
            for j in range(len(hits)):
                if i != j:
                    declared_pairs.add((hits[i], hits[j]))

    model_order = list(models_map.keys())
    candidates: list[dict[str, Any]] = []

    def _matching_upstreams(fam: str, hit_models: set[str]) -> tuple[list[str], set[str]]:
        fams = [fam, "linear"] if fam == "lm_head" else [fam]
        ids: list[str] = []
        files: set[str] = set()
        for fkey in fams:
            for sid, smodels, sfiles in family_to_entries.get(fkey, ()):
                if smodels and hit_models and not (smodels & hit_models):
                    continue
                if sid not in ids:
                    ids.append(sid)
                files |= sfiles
        return ids[:4], files

    for (op_a, op_b), rec in pair_records.items():
        # Propagate shared_family_with (e.g. qwen4 inherits qwen38 integration fusion pairs)
        hit_models = set(rec["models"])
        for mid, minfo in models_map.items():
            if any(pm in hit_models for pm in (minfo.get("shared_family_with") or [])):
                hit_models.add(mid)
        mods = [m for m in model_order if m in hit_models]
        ids_a, files_a = _matching_upstreams(op_a, hit_models)
        ids_b, files_b = _matching_upstreams(op_b, hit_models)
        src_ops = sorted(set(ids_a + ids_b))
        inherited = sorted(set(rec["files"]) | files_a | files_b)
        fid = f"auto_fuse2d_{op_a}__{op_b}"
        precision = "fp8" if "fp8_quant" in (op_a, op_b) else "bf16"
        prio = "P0" if len(mods) >= 2 else "P1"
        candidates.append(
            {
                "id": fid,
                "name": f"AST 2D Fuse: {op_a} -> {op_b}",
                "fusion_dim": "2d",
                "bucket": "fused_2d",
                "precision": precision,
                "track": "forward_0ulp",
                "l2_regime": "cold_l2",
                "small_m_latency": False,
                "bench_op": "",
                "screen": "traffic",
                "priority": prio,
                "source_ops": src_ops,
                "files": inherited,
                "models": mods,
                "fan_in": len(mods),
                "evidence": "static_forward_ast",
                "call_sites": rec["call_sites"],
                "examples": sorted(rec["examples"]),
                "already_declared": (op_a, op_b) in declared_pairs,
                "rationale": (
                    f"Auto-derived from {len(mods)} model forward() AST def-use chain(s): "
                    f"{', '.join(sorted(rec['examples'])[:2])}"
                ),
                "status": "candidate",
            }
        )
    candidates.sort(key=lambda c: (-int(c["fan_in"]), _PRIO_RANK.get(c["priority"], 1), c["id"]))
    return {
        "files_scanned": len(scan_files),
        "functions_scanned": scanned_funcs,
        "candidates": candidates,
    }


# --- Layer 3: Parallelism-driven 3D comm/fusion & 2D->3D coupling -----------

_BARRIER_KERNEL_RE = re.compile(
    r"(nccl|allreduce|allgather|reducescatter|all2all|all_to_all|barrier|p2p|memcpy|memset)",
    re.IGNORECASE,
)


def _normalize_kernel_name(raw_name: str) -> str:
    """Collapse templated C++/Triton kernel names into a clean op family token."""
    s = raw_name.strip()
    s = re.sub(r"<[^>]*>", "", s)
    s = re.sub(r"\([^)]*\)", "", s)
    s = re.sub(r"\b(?:void|__global__|__device__|at::native::|cutlass::)\b", "", s)
    s = re.sub(r"^triton_", "", s)
    s = re.sub(r"[^a-zA-Z0-9_]+", "_", s).strip("_")
    parts = [p for p in s.split("_") if p and not p.isdigit()]
    return "_".join(parts[:4]).lower() or "kernel"


def mine_trace_fusion_candidates(
    trace_path: Path | str,
    *,
    min_pair_share_pct: float = 1.0,
    max_gap_us: float = 15.0,
    min_occurrences: int = 2,
    top_k: int = 10,
) -> dict[str, Any]:
    """Mine adjacent GPU kernel fusion candidates directly from a real profiler trace JSON.

    Supports Chrome Trace / PyTorch Profiler (`traceEvents[]`) and simplified event lists
    (`events[]` with `{name, ts_us, dur_us, stream}`). Filters out global sync / collective
    barriers (`nccl`, `allreduce`, `all2all`, `barrier`, `memcpy`) and ranks adjacent
    same-stream kernel pairs by combined runtime share and launch gap.
    """
    tp = Path(trace_path).resolve()
    if not tp.is_file():
        raise FileNotFoundError(f"Trace file not found: {tp}")
    doc = json.loads(tp.read_text(encoding="utf-8"))
    raw_events = doc.get("traceEvents") if isinstance(doc, dict) else (doc if isinstance(doc, list) else [])
    if isinstance(doc, dict) and not raw_events:
        raw_events = doc.get("events") or []

    gpu_events: list[dict[str, Any]] = []
    for ev in raw_events:
        if not isinstance(ev, dict):
            continue
        ph = str(ev.get("ph", "X"))
        if ph not in ("X", "complete", ""):
            continue
        cat = str(ev.get("cat", "")).lower()
        name = str(ev.get("name", "")).strip()
        if not name:
            continue
        if cat and not any(k in cat for k in ("kernel", "gpu", "cuda", "triton", "cute")):
            if "ts_us" not in ev:
                continue
        ts = float(ev.get("ts", ev.get("ts_us", 0.0)) or 0.0)
        dur = float(ev.get("dur", ev.get("dur_us", 0.0)) or 0.0)
        if dur <= 0.0:
            continue
        args = ev.get("args") if isinstance(ev.get("args"), dict) else {}
        stream = str(ev.get("stream", args.get("stream", ev.get("tid", "0"))))
        gpu_events.append({"name": name, "norm": _normalize_kernel_name(name), "ts": ts, "dur": dur, "stream": stream})

    total_gpu_us = sum(e["dur"] for e in gpu_events)
    if total_gpu_us <= 0.0 or len(gpu_events) < 2:
        return {"trace_path": str(tp), "total_gpu_us": 0.0, "events_parsed": len(gpu_events), "candidates": []}

    by_stream: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in gpu_events:
        by_stream[e["stream"]].append(e)

    pair_stats: dict[tuple[str, str], dict[str, Any]] = {}
    for stream, evs in by_stream.items():
        evs.sort(key=lambda x: (x["ts"], x["dur"]))
        for a, b in zip(evs, evs[1:]):
            if a["norm"] == b["norm"]:
                continue
            if _BARRIER_KERNEL_RE.search(a["name"]) or _BARRIER_KERNEL_RE.search(b["name"]):
                continue
            gap = b["ts"] - (a["ts"] + a["dur"])
            if gap < -1.0 or gap > max_gap_us:
                continue
            key = (a["norm"], b["norm"])
            st = pair_stats.setdefault(
                key,
                {
                    "op_a": a["norm"],
                    "op_b": b["norm"],
                    "raw_a": a["name"],
                    "raw_b": b["name"],
                    "count": 0,
                    "sum_dur_us": 0.0,
                    "sum_gap_us": 0.0,
                },
            )
            st["count"] += 1
            st["sum_dur_us"] += a["dur"] + b["dur"]
            st["sum_gap_us"] += max(0.0, gap)

    mined: list[dict[str, Any]] = []
    for (op_a, op_b), st in pair_stats.items():
        share_pct = (st["sum_dur_us"] / total_gpu_us) * 100.0
        if st["count"] < min_occurrences or share_pct < min_pair_share_pct:
            continue
        avg_gap = st["sum_gap_us"] / max(1, st["count"])
        avg_pair = st["sum_dur_us"] / max(1, st["count"])
        screen = "launch" if avg_pair <= 20.0 else "traffic"
        fid = f"trace_fuse_{op_a}__{op_b}"[:56]
        mined.append(
            {
                "id": fid,
                "name": f"Trace Fuse: {op_a} -> {op_b}",
                "fusion_dim": "2d",
                "bucket": "fused_2d",
                "screen": screen,
                "priority": "P0" if share_pct >= 5.0 else "P1",
                "source_ops": [op_a, op_b],
                "models": [],
                "fan_in": 0,
                "occurrences": st["count"],
                "pair_share_pct": round(share_pct, 2),
                "avg_pair_us": round(avg_pair, 2),
                "avg_gap_us": round(avg_gap, 2),
                "rationale": (
                    f"Auto-mined from real trace ({st['count']}x adjacent, {share_pct:.1f}% GPU time, "
                    f"avg {avg_pair:.1f}us + {avg_gap:.1f}us gap)"
                ),
                "status": "candidate",
            }
        )
    mined.sort(key=lambda x: (-x["pair_share_pct"], -x["occurrences"], x["id"]))
    per_kernel: dict[str, dict[str, Any]] = {}
    for e in gpu_events:
        k = e["norm"]
        rec = per_kernel.setdefault(k, {"kernel": k, "raw_sample": e["name"], "sum_dur_us": 0.0, "count": 0})
        rec["sum_dur_us"] += e["dur"]
        rec["count"] += 1
    kernel_shares = sorted(
        (
            {
                "kernel": rec["kernel"],
                "raw_sample": rec["raw_sample"],
                "count": rec["count"],
                "sum_dur_us": round(rec["sum_dur_us"], 2),
                "share_pct": round((rec["sum_dur_us"] / total_gpu_us) * 100.0, 2),
            }
            for rec in per_kernel.values()
        ),
        key=lambda x: (-x["share_pct"], x["kernel"]),
    )
    return {
        "trace_path": str(tp),
        "total_gpu_us": round(total_gpu_us, 2),
        "events_parsed": len(gpu_events),
        "candidates": mined[:top_k],
        "kernel_shares": kernel_shares,
    }


