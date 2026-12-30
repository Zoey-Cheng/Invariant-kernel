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

from tools.kernel_sol_opt.topology.graph import (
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
        "device", "is_contiguous", "data_ptr", "untyped_storage", "to_local", "from_local",
        "mark_non_differentiable", "set_materialize_grads", "is_sm100", "require_sm100", "assert",
        "warnings", "warn",
    }
)

def resolve_l2_oss_role(
    native_0ulp: bool,
    *,
    direction: str = "fwd",
    track: str = "forward_0ulp",
) -> tuple[str, str]:
    """L2 OSS 0-ULP split: backward relaxes 0-ULP to direct baseline; forward splits baseline vs reference."""
    dir_norm = str(direction or "fwd").strip().lower()
    trk_norm = str(track or "forward_0ulp").strip().lower()
    if dir_norm == "bwd" or trk_norm == "backward_tol":
        return "baseline", "backward_tol_direct_baseline"
    if native_0ulp:
        return "baseline", "native_0ulp_direct_baseline"
    return "reference", "requires_0ulp_deterministic_rewrite"


# Built-in L2 OSS fusion pattern library (maximal patterns + newly researched 2D OSS baselines/references).
# Forward enforces native 0-ULP split (True -> Baseline, False -> Reference rewrite); backward relaxes to tolerance.
KNOWN_FUSION_PATTERNS: tuple[dict[str, Any], ...] = (
    {
        "id": "mhc__rmsnorm__fp8_quant",
        "ops": ("mhc", "rmsnorm", "fp8_quant"),
        "oss_ref": "DeepSeek mHC+Norm+FP8",
        "native_0ulp": True,
        "direction": "fwd",
        "precision": "fp8",
        "min_arch": "sm90",
        "ulp_constraint": "fixed hidden_dim reduction tree",
    },
    {
        "id": "rmsnorm__fp8_quant",
        "ops": ("rmsnorm", "fp8_quant"),
        "oss_ref": "FlashInfer/TransformerEngine/vLLM",
        "native_0ulp": True,
        "direction": "fwd",
        "precision": "fp8",
        "min_arch": "sm90",
        "ulp_constraint": "fixed hidden_dim reduction tree",
    },
    {
        "id": "swiglu_act__fp8_quant",
        "ops": ("swiglu_act", "fp8_quant"),
        "oss_ref": "DeepGEMM/QuACK/vLLM",
        "native_0ulp": True,
        "direction": "fwd",
        "precision": "fp8",
        "min_arch": "sm90",
        "ulp_constraint": "elementwise deterministic scale",
    },
    {
        "id": "rmsnorm__rope",
        "ops": ("rmsnorm", "rope"),
        "oss_ref": "vLLM/FlashInfer",
        "native_0ulp": True,
        "direction": "fwd",
        "precision": "bf16",
        "min_arch": "sm90",
        "ulp_constraint": "per-head fixed reduction order",
    },
    {
        "id": "lm_head__cross_entropy",
        "ops": ("lm_head", "cross_entropy"),
        "oss_ref": "Liger-Kernel/Apple CCE",
        "native_0ulp": True,
        "direction": "both",
        "precision": "bf16",
        "min_arch": "sm90",
        "ulp_constraint": "fixed vocab chunk online softmax",
    },
    {
        "id": "sconv__gdn",
        "ops": ("sconv", "gdn"),
        "oss_ref": "FLA/GDN",
        "native_0ulp": True,
        "direction": "fwd",
        "precision": "bf16",
        "min_arch": "sm90",
        "ulp_constraint": "fixed causal window accumulation",
    },
    {
        "id": "linear__swiglu_act",
        "ops": ("linear", "swiglu_act"),
        "oss_ref": "QuACK/CUTLASS/TRTLLM-Gen",
        "native_0ulp": True,
        "direction": "fwd",
        "precision": "bf16",
        "min_arch": "sm90",
        "ulp_constraint": "ban unordered Split-K atomicAdd",
    },
    {
        "id": "horizontal_qkv_proj",
        "parallel_group": "qkv",
        "oss_ref": "vLLM/FlashInfer QKVPacked",
        "native_0ulp": True,
        "direction": "fwd",
        "precision": "bf16",
        "min_arch": "sm90",
        "ulp_constraint": "identical GEMM K-tiling per output slice",
    },
    {
        "id": "horizontal_gate_up_proj",
        "parallel_group": "gate_up",
        "oss_ref": "vLLM/QuACK GateUpProj",
        "native_0ulp": True,
        "direction": "fwd",
        "precision": "bf16",
        "min_arch": "sm90",
        "ulp_constraint": "identical GEMM K-tiling per output slice",
    },
    # Newly researched 2D OSS patterns (Section 3.2/3.3 L2 library expansion)
    {
        "id": "moe_router_topk_permute",
        "oss_seed": "moe_router_topk_permute",
        "ops": ("router", "moe"),
        "oss_ref": "SGLang sgl-kernel / vLLM moe_align",
        "native_0ulp": False,
        "direction": "fwd",
        "precision": "bf16",
        "min_arch": "sm90",
        "ulp_constraint": "replace slot atomicAdd with deterministic prefix scan",
    },
    {
        "id": "moe_unpermute_reduce_add",
        "oss_seed": "moe_unpermute_reduce_add",
        "ops": ("moe", "unpermute_sum"),
        "oss_ref": "vLLM moe_sum / FlashInfer / TE MoeCombine",
        "native_0ulp": False,
        "direction": "fwd",
        "precision": "bf16",
        "min_arch": "sm90",
        "ulp_constraint": "ban atomicAdd; fixed top-k slot reduction order",
    },
    {
        "id": "grouped_gemm_act_quant_epilogue",
        "ops": ("moe", "swiglu_act", "fp8_quant"),
        "oss_ref": "CUTLASS SM100 tcgen05 / FlashInfer CuTe-DSL / QuACK",
        "native_0ulp": False,
        "direction": "fwd",
        "precision": "fp8",
        "min_arch": "sm100",
        "ulp_constraint": "ban unordered Split-K atomicAdd; requires SM100 TMEM",
    },
    {
        "id": "qk_norm_rope_kv_quant",
        "ops": ("rmsnorm", "rope", "kv_cache"),
        "oss_ref": "FlashInfer rope_quantize_fp8_append_paged_kv_cache / vLLM",
        "native_0ulp": True,
        "direction": "fwd",
        "precision": "fp8",
        "min_arch": "sm90",
        "ulp_constraint": "per-head deterministic norm+rope+quant",
    },
    {
        "id": "mla_concat_k_cache",
        "oss_seed": "mla_concat_k_cache",
        "ops": ("linear", "mla_cache"),
        "oss_ref": "SGLang concat_mla_k / vLLM indexer_k_quant_and_cache",
        "native_0ulp": True,
        "direction": "fwd",
        "precision": "fp8",
        "min_arch": "sm90",
        "ulp_constraint": "exact layout copy + deterministic scale",
    },
    {
        "id": "fa4_score_mod_swa_skip",
        "oss_seed": "fa4_score_mod_swa_skip",
        "ops": ("attn", "score_mod"),
        "oss_ref": "FA4 CuTe ScoreMod (Softcap + SWA Block Skip)",
        "native_0ulp": True,
        "direction": "fwd",
        "precision": "bf16",
        "min_arch": "sm100",
        "ulp_constraint": "in-register softcap preserves exact softmax tile order",
    },
    {
        "id": "add_rmsnorm_bwd_wide",
        "oss_seed": "add_rmsnorm_bwd_wide",
        "ops": ("rmsnorm", "residual_bwd"),
        "oss_ref": "QuACK / Liger-Kernel / FlashInfer Add+RMSNorm Bwd",
        "native_0ulp": False,
        "direction": "bwd",
        "track": "backward_tol",
        "precision": "bf16",
        "min_arch": "sm90",
        "ulp_constraint": "backward_tol relaxes 0-ULP (atomicAdd / wide CTA reduction direct baseline)",
    },
    {
        "id": "dswiglu_fp8_quant_bwd",
        "oss_seed": "dswiglu_fp8_quant_bwd",
        "ops": ("swiglu_act", "fp8_quant"),
        "oss_ref": "DeepGEMM / QuACK dSwiGLU + FP8 Requant Bwd",
        "native_0ulp": False,
        "direction": "bwd",
        "track": "backward_tol",
        "precision": "fp8",
        "min_arch": "sm90",
        "ulp_constraint": "backward_tol relaxes 0-ULP (direct baseline for FP8 grad requant)",
    },
)

_HORIZONTAL_PROJ_GROUPS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("qkv", re.compile(r"(^|\.)(q_proj|k_proj|v_proj|q_a_proj|kv_a_proj)$", re.IGNORECASE), "QKV Projection"),
    ("gate_up", re.compile(r"(^|\.)(gate_proj|up_proj|w1|w3)$", re.IGNORECASE), "Gate+Up Projection"),
)

_COMM_CALL_RE = re.compile(
    r"(all_?reduce|all_?gather|reduce_?scatter|all_?to_?all|all2all|ep_all2all|tp_tree|ep_tree|ep_hier|p2p|barrier|ring_attn)",
    re.IGNORECASE,
)

# Ordered specificity: earlier patterns match before generic fallbacks.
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
    ("attn", re.compile(r"(flash_?attn|fa4|sparse_?mla|mla_?attn|qsa_?attn|\bswa\b|self_?attn|scaled_?dot_?product|attention_?forward)", re.IGNORECASE)),
    ("linear", re.compile(r"(linear|\bgemm\b|gemm_|_gemm|matmul|qkv_?proj|q_proj|k_proj|v_proj|o_proj|out_proj|gate_proj|up_proj|down_proj|q_a_proj|q_b_proj|kv_a_proj|kv_b_proj)", re.IGNORECASE)),
)

_HEAVY_COMPUTE_OPS: frozenset[str] = frozenset({"linear", "moe", "attn", "gdn", "lm_head"})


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
    if tail in _PLUMBING_CALLS or tail == "save_for_backward" or tail.startswith("__") or _HELPER_PREFIX_RE.match(tail):
        return None
    if _COMM_CALL_RE.search(call_name):
        return "__comm_barrier__"
    for family, pat in _OP_FAMILY_PATTERNS:
        if pat.search(call_name):
            return family
    return None


def _is_fusible_2d_pair(op_a: str, op_b: str) -> bool:
    """3-label fusion rule: block comm barriers and HEAVY+HEAVY; allow LIGHT+LIGHT and HEAVY<->LIGHT."""
    if op_a == op_b or "__comm_barrier__" in (op_a, op_b):
        return False
    if op_a in _HEAVY_COMPUTE_OPS and op_b in _HEAVY_COMPUTE_OPS:
        return False
    return True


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


def discover_fp8_all_gather_models(
    pkg_dir: Path,
    model_aliases: dict[str, tuple[str, ...]],
    model_ids: list[str],
) -> list[str]:
    """Return ordered model IDs whose veomni integration hooks wire fp8_all_gather."""
    veomni_dir = pkg_dir / "integrations" / "veomni"
    if not veomni_dir.is_dir():
        return []
    ag_hits: set[str] = set()
    for vfp in _walk_py_files(veomni_dir):
        if vfp.name.startswith("_") or vfp.name == "fp8_all_gather.py":
            continue
        vtxt = vfp.read_text(encoding="utf-8", errors="ignore")
        if re.search(r"(register_glm5_fp8_all_gather|run_veomni_fp8_post_parallelize|fp8_all_gather)", vtxt):
            ag_hits.update(_infer_models_from_name(vfp.stem, model_aliases))
    return [m for m in model_ids if m in ag_hits]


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
        models = discover_fp8_all_gather_models(pkg_dir, model_aliases, model_ids)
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
    target_arch: str = "sm100",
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

    # Index Phase-1 shared & Phase-2 exclusive base_2d targets by op family with layer & direction
    # so mined fused_2d edges never bind cross-model exclusives or opposite-direction bases.
    family_to_entries: dict[str, list[tuple[str, set[str], set[str], str, str]]] = defaultdict(list)
    for se in list(shared_entries or []) + list(exclusive_entries or []):
        if se.get("category") == "comm_3d" or str(se.get("bucket") or "") == "fused_2d":
            continue
        sid = str(se.get("id") or "")
        smodels = set(se.get("models") or [])
        sfiles = set(se.get("files") or [])
        slayer = str(se.get("layer") or "shared_base").lower()
        sdir = str(se.get("direction") or ("bwd" if str(se.get("track") or "") == "backward_tol" else "fwd")).lower()
        sblob = f"{sid} {se.get('name', '')} {' '.join(sfiles)}"
        for fam, pat in _OP_FAMILY_PATTERNS:
            if pat.search(sblob) or (fam in ("moe", "router") and ("common_moe" in sid or "moe/routing" in sblob)):
                if all(existing_id != sid for existing_id, *_ in family_to_entries[fam]):
                    family_to_entries[fam].append((sid, smodels, sfiles, slayer, sdir))

    pair_records: dict[tuple[str, str], dict[str, Any]] = {}
    chain_records: dict[tuple[str, ...], dict[str, Any]] = {}
    horiz_records: dict[str, dict[str, Any]] = {}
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
                "has_branch": False,
                "saved_for_backward": False,
                "branch_consumers": set(),
            },
        )
        rec["models"].update(rel_models)
        rec["files"].add(rel)
        site = f"{rel}:{lineno}"
        if len(rec["call_sites"]) < 6 and site not in rec["call_sites"]:
            rec["call_sites"].append(site)
        if len(rec["examples"]) < 4:
            rec["examples"].add(f"{raw_a} -> {raw_b}")

    def _add_chain_hit(ops_seq: tuple[str, ...], example: str, rel_models: list[str], rel: str, lineno: int) -> None:
        if len(ops_seq) < 3 or len(set(ops_seq)) < len(ops_seq):
            return
        if sum(1 for op in ops_seq if op in _HEAVY_COMPUTE_OPS) > 1:
            return
        rec = chain_records.setdefault(
            ops_seq,
            {"ops": ops_seq, "models": set(), "files": set(), "call_sites": [], "examples": set()},
        )
        rec["models"].update(rel_models)
        rec["files"].add(rel)
        site = f"{rel}:{lineno}"
        if len(rec["call_sites"]) < 6 and site not in rec["call_sites"]:
            rec["call_sites"].append(site)
        if len(rec["examples"]) < 4:
            rec["examples"].add(example)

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
            and (
                n.name.lower() == "forward"
                or n.name.lower().endswith("_forward")
                or "forward" in n.name.lower()
                or n.name.lower().endswith(("_layer", "_block", "_mlp", "_attn", "_norm", "_moe", "_sconv"))
            )
        ]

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

        # File-level two-hop signal for FP8-policy models (guarded to files with forward/layer funcs, never config.py)
        if (
            target_funcs
            and fp.name != "config.py"
            and re.search(r"(_FP8_LINEAR_SUFFIXES|sm100_fp8_linear|fp8_linear_autograd|fp8_w8a8)", src_text)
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

        for node in target_funcs:
            scanned_funcs += 1
            def_seq = 0
            func_pair_defs: list[tuple[tuple[str, str], int]] = []
            func_saved_defs: set[int] = set()
            func_chain_steps: list[tuple[int, int, str, str, str, int, int]] = []  # (prev_def, cur_def, prev_op, cur_op, raw_cur, lineno, prev_raw_idx)
            func_def_meta: dict[int, tuple[str, str]] = {}

            def _merge_alt_consumers(
                base: dict[int, dict[tuple[int, int, str], str]],
                branch_a: dict[int, dict[tuple[int, int, str], str]],
                branch_b: dict[int, dict[tuple[int, int, str], str]],
            ) -> None:
                # Take max-consumption arm across mutually exclusive if/else branches to avoid false splits.
                for did in set(branch_a) | set(branch_b):
                    ca, cb = branch_a.get(did, {}), branch_b.get(did, {})
                    base[did].update(ca if len(ca) >= len(cb) else cb)

            # Walk statements propagating outer var_producer into nested if/for/with blocks (shallow copy)
            def _walk_stmts(
                stmts: list[ast.stmt],
                init_env: dict[str, tuple[str, int, str, int]],
                consumers: dict[int, dict[tuple[int, int, str], str]],
                base_idx: int = 0,
            ) -> None:
                nonlocal def_seq
                var_producer = dict(init_env)
                for offset, stmt in enumerate(stmts):
                    idx = base_idx + offset
                    if isinstance(stmt, ast.If):
                        c_body: dict[int, dict[tuple[int, int, str], str]] = defaultdict(dict)
                        c_else: dict[int, dict[tuple[int, int, str], str]] = defaultdict(dict)
                        if stmt.body:
                            _walk_stmts(list(stmt.body), var_producer, c_body, idx + 1)
                        if stmt.orelse:
                            _walk_stmts(list(stmt.orelse), var_producer, c_else, idx + 1)
                        _merge_alt_consumers(consumers, c_body, c_else)
                        continue
                    if isinstance(stmt, (ast.For, ast.With)):
                        if stmt.body:
                            _walk_stmts(list(stmt.body), var_producer, consumers, idx + 1)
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

                    lineno = int(getattr(stmt, "lineno", 0))
                    # Explicit save_for_backward retention check (never treat as plumbing or op)
                    if isinstance(val_expr, ast.Call) and _call_target_name(val_expr).rsplit(".", 1)[-1] == "save_for_backward":
                        for u in _loaded_names(val_expr):
                            if u in var_producer:
                                p_def = var_producer[u][3]
                                func_saved_defs.add(p_def)
                                consumers[p_def][(lineno, 0, "save_for_backward")] = f"save_for_backward:{u}"
                        continue

                    calls, nested_pairs = _extract_calls_and_nested_pairs(val_expr)
                    if not calls:
                        used = _loaded_names(val_expr)
                        if lhs and _is_pure_view_expr(val_expr):
                            for u in used:
                                if u in var_producer:
                                    for ln in lhs:
                                        var_producer[ln] = var_producer[u]
                                    break
                        else:
                            tag = "return" if isinstance(stmt, ast.Return) else "expr"
                            for u in used:
                                if u in var_producer:
                                    consumers[var_producer[u][3]][(lineno, 0, tag)] = f"{tag}:{u}"
                            for ln in lhs:
                                var_producer.pop(ln, None)
                        continue

                    if any(fam == "__comm_barrier__" for fam, _, _ in calls):
                        var_producer.clear()
                        continue

                    # Edge type B: Direct nested expression dataflow `op_b(op_a(...))`
                    for op_a, raw_a, op_b, raw_b in nested_pairs:
                        _add_pair_hit(op_a, raw_a, op_b, raw_b, rel_models, rel, lineno)
                        tail_b = raw_b.rsplit(".", 1)[-1]
                        for hop_op in callee_entry_ops.get(tail_b, ()):
                            _add_pair_hit(op_a, raw_a, hop_op, f"{raw_b}[2-hop:{hop_op}]", rel_models, rel, lineno)

                    # Edge type A: True SSA def-use chain `x = op_a(...); op_b(..., x, ...)`
                    # Dedup consumers by (lineno, call_idx, tag) so tuple args `(act_fp8, act_scale)` count once.
                    call_used_vars: set[str] = set()
                    stmt_upstream_defs: list[tuple[int, str, str]] = []
                    for call_idx, (op_b, raw_b, arg_vars) in enumerate(calls):
                        tail_b = raw_b.rsplit(".", 1)[-1]
                        hop_ops = callee_entry_ops.get(tail_b, ())
                        seen_defs_in_call: set[int] = set()
                        for v in arg_vars:
                            call_used_vars.add(v)
                            if v in var_producer:
                                p_op, p_idx, p_raw, p_def = var_producer[v]
                                if p_def in seen_defs_in_call:
                                    continue
                                seen_defs_in_call.add(p_def)
                                consumers[p_def][(lineno, call_idx, f"{op_b}:{raw_b}")] = f"{op_b}:{raw_b}"
                                if p_op != "__arg__" and idx - p_idx <= 4:
                                    _add_pair_hit(p_op, p_raw, op_b, raw_b, rel_models, rel, lineno)
                                    func_pair_defs.append(((p_op, op_b), p_def))
                                    stmt_upstream_defs.append((p_def, p_op, p_raw))
                                    for hop_op in hop_ops:
                                        _add_pair_hit(p_op, p_raw, hop_op, f"{raw_b}[2-hop:{hop_op}]", rel_models, rel, lineno)
                                        func_pair_defs.append(((p_op, hop_op), p_def))
                                        if _is_fusible_2d_pair(p_op, hop_op) and not any(
                                            st[0] == p_def and st[3] == hop_op for st in func_chain_steps
                                        ):
                                            def_seq += 1
                                            hop_raw = f"{raw_b}[2-hop:{hop_op}]"
                                            func_def_meta[def_seq] = (hop_op, hop_raw)
                                            func_chain_steps.append((p_def, def_seq, p_op, hop_op, hop_raw, lineno, 0))
                        # Two-hop FP8 MoE internal SwiGLU -> FP8 requant pattern
                        if "fp8" in tail_b.lower() and ("moe" in tail_b.lower() or "swiglu" in tail_b.lower()):
                            _add_pair_hit("swiglu_act", f"{raw_b}[swiglu]", "fp8_quant", f"{raw_b}[fp8_requant]", rel_models, rel, lineno)
                            # Extend into 3-op moe -> swiglu_act -> fp8_quant chain when inside FP8 MoE
                            def_seq += 1
                            moe_def = def_seq
                            func_def_meta[moe_def] = ("moe", raw_b)
                            def_seq += 1
                            act_def = def_seq
                            func_def_meta[act_def] = ("swiglu_act", f"{raw_b}[swiglu]")
                            def_seq += 1
                            q_def = def_seq
                            func_def_meta[q_def] = ("fp8_quant", f"{raw_b}[fp8_requant]")
                            func_chain_steps.append((moe_def, act_def, "moe", "swiglu_act", f"{raw_b}[swiglu]", lineno, 0))
                            func_chain_steps.append((act_def, q_def, "swiglu_act", "fp8_quant", f"{raw_b}[fp8_requant]", lineno, 0))
                        # Two-hop FP8 Linear prologue RMSNorm -> FP8 quant when file uses both rmsnorm & fp8_linear
                        if "fp8_linear" in tail_b.lower() or "fp8_gemm" in tail_b.lower():
                            for p_op, p_idx, p_raw, p_def in var_producer.values():
                                if p_op == "rmsnorm" and idx - p_idx <= 4:
                                    _add_pair_hit("rmsnorm", p_raw, "fp8_quant", f"{raw_b}[2-hop:fp8_quant]", rel_models, rel, lineno)
                                    func_pair_defs.append((("rmsnorm", "fp8_quant"), p_def))
                                    if not any(st[0] == p_def and st[3] == "fp8_quant" for st in func_chain_steps):
                                        def_seq += 1
                                        hop_raw = f"{raw_b}[2-hop:fp8_quant]"
                                        func_def_meta[def_seq] = ("fp8_quant", hop_raw)
                                        func_chain_steps.append((p_def, def_seq, "rmsnorm", "fp8_quant", hop_raw, lineno, 0))

                    # Also count extra loads in same statement outside call args (e.g. `out = attn(h) + h`).
                    for v in _loaded_names(val_expr) - call_used_vars:
                        if v in var_producer:
                            consumers[var_producer[v][3]][(lineno, len(calls), "expr")] = f"expr:{v}"

                    # Outermost call produces LHS variables under a fresh SSA def id
                    out_op, out_raw, _ = calls[-1]
                    if lhs:
                        def_seq += 1
                        func_def_meta[def_seq] = (out_op, out_raw)
                        for p_def, p_op, _p_raw in stmt_upstream_defs:
                            if _is_fusible_2d_pair(p_op, out_op):
                                func_chain_steps.append((p_def, def_seq, p_op, out_op, out_raw, lineno, 0))
                        for ln in lhs:
                            var_producer[ln] = (out_op, idx, out_raw, def_seq)

            func_consumers: dict[int, dict[tuple[int, int, str], str]] = defaultdict(dict)
            # Seed function parameters as SSA inputs so same-input horizontal projections (QKV / GateUp) are detected.
            init_arg_env: dict[str, tuple[str, int, str, int]] = {}
            for a_node in list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs):
                if a_node.arg not in ("self", "cls"):
                    def_seq += 1
                    init_arg_env[a_node.arg] = ("__arg__", -10, a_node.arg, def_seq)
            _walk_stmts(list(node.body), init_arg_env, func_consumers)

            # 1. Propagate branch / save_for_backward flags onto pair records
            for pair_key, def_id in func_pair_defs:
                cons_vals = list(func_consumers.get(def_id, {}).values())
                if pair_key in pair_records:
                    if len(cons_vals) > 1:
                        pair_records[pair_key]["has_branch"] = True
                        pair_records[pair_key]["branch_consumers"].update(cons_vals)
                    if def_id in func_saved_defs:
                        pair_records[pair_key]["saved_for_backward"] = True

            # 2. Detect unbranched 3+ op maximal chains (A -> B -> C where intermediate B is light & unbranched)
            next_by_def: dict[int, list[tuple[int, str, str, int]]] = defaultdict(list)
            for p_def, c_def, _p_op, c_op, c_raw, lineno, _ in func_chain_steps:
                next_by_def[p_def].append((c_def, c_op, c_raw, lineno))
            for p_def, c_def, p_op, c_op, c_raw, lineno, _ in func_chain_steps:
                # Only extend through unbranched light intermediate node c_def (not saved for backward)
                if c_op in _HEAVY_COMPUTE_OPS or len(func_consumers.get(c_def, {})) > 1 or c_def in func_saved_defs:
                    continue
                if c_def not in next_by_def:
                    continue
                p_raw = func_def_meta.get(p_def, (p_op, p_op))[1]
                chain_ops = [p_op, c_op]
                chain_raws = [p_raw, c_raw]
                cur = c_def
                cur_line = lineno
                while cur in next_by_def and len(chain_ops) < 4:
                    nxt_def, nxt_op, nxt_raw, nxt_line = next_by_def[cur][0]
                    if nxt_op in chain_ops:
                        break
                    chain_ops.append(nxt_op)
                    chain_raws.append(nxt_raw)
                    cur_line = nxt_line
                    if nxt_op in _HEAVY_COMPUTE_OPS or len(func_consumers.get(nxt_def, {})) > 1 or nxt_def in func_saved_defs:
                        break
                    cur = nxt_def
                if len(chain_ops) >= 3:
                    _add_chain_hit(tuple(chain_ops), " -> ".join(chain_raws), rel_models, rel, cur_line)

            # 3. Detect horizontal parallel merge (same SSA input feeding >=2 same-group projections, e.g. QKV / GateUp)
            for def_id, cons_map in func_consumers.items():
                if len(cons_map) < 2:
                    continue
                raw_targets = [v.split(":", 1)[1] for v in cons_map.values() if ":" in v and v.startswith("linear:")]
                if len(raw_targets) < 2:
                    continue
                for grp_key, grp_pat, grp_title in _HORIZONTAL_PROJ_GROUPS:
                    matched = sorted({rt for rt in raw_targets if grp_pat.search(rt)})
                    if len(matched) >= 2:
                        hrec = horiz_records.setdefault(
                            grp_key,
                            {"group": grp_key, "title": grp_title, "models": set(), "files": set(), "examples": set()},
                        )
                        hrec["models"].update(rel_models)
                        hrec["files"].add(rel)
                        if len(hrec["examples"]) < 4:
                            hrec["examples"].add(" || ".join(matched))

    # Index existing declared/repo fused kernels with scope & model coverage to prevent cross-model false already_fused
    declared_pairs: dict[tuple[str, str], list[tuple[str, str, set[str]]]] = defaultdict(list)
    for ef in existing_fusions or []:
        eid = str(ef.get("id") or "").lower()
        ename = str(ef.get("name") or "").lower()
        efile = str(ef.get("file") or (ef.get("files") or [""])[0])
        escope = str(ef.get("scope") or ("shared" if "/kernels/common/" in efile or "/kernels/gdn/" in efile else "model_exclusive"))
        emodels = set(str(m) for m in (ef.get("models") or []))
        blob = f"{eid} {ename} {' '.join(ef.get('source_ops') or [])} {efile}".replace("_", " ")
        hits = [fam for fam, pat in _OP_FAMILY_PATTERNS if pat.search(blob)]
        for i in range(len(hits)):
            for j in range(len(hits)):
                if i != j:
                    declared_pairs[(hits[i], hits[j])].append((efile, escope, emodels))

    known_by_ops: dict[tuple[str, ...], dict[str, Any]] = {
        tuple(p["ops"]): p
        for p in KNOWN_FUSION_PATTERNS
        if p.get("ops") and str(p.get("direction") or "fwd") != "bwd"
    }
    known_by_horiz: dict[str, dict[str, Any]] = {
        str(p["parallel_group"]): p for p in KNOWN_FUSION_PATTERNS if p.get("parallel_group")
    }
    known_by_seed: dict[str, dict[str, Any]] = {
        str(p["oss_seed"]): p for p in KNOWN_FUSION_PATTERNS if p.get("oss_seed")
    }

    model_order = list(models_map.keys())
    candidates: list[dict[str, Any]] = []

    def _expand_models(raw_models: set[str]) -> list[str]:
        hit = set(raw_models)
        for mid, minfo in models_map.items():
            if any(pm in hit for pm in (minfo.get("shared_family_with") or [])):
                hit.add(mid)
        return [m for m in model_order if m in hit]

    def _matching_upstreams(fam: str, hit_models: set[str], *, direction: str = "fwd") -> tuple[list[str], set[str]]:
        fams = [fam, "linear"] if fam == "lm_head" else [fam]
        shared_ids: list[str] = []
        shared_files: set[str] = set()
        shared_models: set[str] = set()
        excl_rows: list[tuple[str, set[str], set[str]]] = []
        want_dir = str(direction or "fwd").lower()
        for fkey in fams:
            for sid, smodels, sfiles, slayer, sdir in family_to_entries.get(fkey, ()):
                # Forward fusions must never depend on pure backward bases
                if want_dir == "fwd" and sdir == "bwd":
                    continue
                if smodels and hit_models and not (smodels & hit_models):
                    continue
                if slayer == "shared_base":
                    if sid not in shared_ids:
                        shared_ids.append(sid)
                    shared_files |= sfiles
                    shared_models |= smodels
                else:
                    if all(eid != sid for eid, _, _ in excl_rows):
                        excl_rows.append((sid, smodels, sfiles))
        # Only pull in model-exclusive bases for models NOT already covered by shared_base!
        uncovered_models = hit_models - shared_models if hit_models else set()
        if len(hit_models) >= 2 and shared_ids and not uncovered_models:
            return shared_ids[:4], shared_files
        chosen_ids = list(shared_ids)
        chosen_files = set(shared_files)
        for eid, emodels, efiles in excl_rows:
            if not shared_ids or not hit_models or (emodels & uncovered_models):
                if eid not in chosen_ids:
                    chosen_ids.append(eid)
                chosen_files |= efiles
        return chosen_ids[:4], chosen_files

    # Maximal-chain subsumption: emit 3+ op chains first and ONLY subsume constituent 2-op pairs
    # when the 3-op chain is arch-compatible with target_arch (so SM100-only 3-op chains never swallow SM90 2-op baselines).
    arch_rank = {"sm90": 90, "sm100": 100}
    tgt_rank = arch_rank.get(str(target_arch or "sm100").lower(), 100)
    subsumed_models_by_pair: dict[tuple[str, str], set[str]] = defaultdict(set)
    for ops_seq, crec in chain_records.items():
        mods = _expand_models(crec["models"])
        hit_models = set(mods)
        sub_pairs = [(ops_seq[i], ops_seq[i + 1]) for i in range(len(ops_seq) - 1)]
        src_ops_all: set[str] = set()
        inherited = set(crec["files"])
        for op in ops_seq:
            o_ids, o_files = _matching_upstreams(op, hit_models)
            src_ops_all.update(o_ids)
            inherited |= o_files
        fid = f"auto_fuse2d_{'__'.join(ops_seq)}"
        known = known_by_ops.get(ops_seq)
        min_arch = str(known.get("min_arch") or "sm90").lower() if known else "sm90"
        if tgt_rank >= arch_rank.get(min_arch, 90):
            for sp in sub_pairs:
                subsumed_models_by_pair[sp].update(hit_models)
        wave = "r1_oss_baseline" if known else "r1_candidate"
        native_0ulp = bool(known.get("native_0ulp", True)) if known else None
        oss_role = resolve_l2_oss_role(native_0ulp, direction="fwd", track="forward_0ulp")[0] if known else None
        candidates.append(
            {
                "id": fid,
                "name": f"AST 2D Maximal Chain: {' -> '.join(ops_seq)}",
                "fusion_dim": "2d",
                "fusion_kind": "vertical_chain",
                "fusion_wave": wave,
                "selection_tier": "L2_oss_pattern" if known else "L3_ast_rule",
                "direction": "fwd",
                "native_0ulp": native_0ulp,
                "oss_role": oss_role,
                "min_arch": min_arch,
                "ulp_constraint": known.get("ulp_constraint") if known else None,
                "bucket": "fused_2d",
                "precision": "fp8" if "fp8_quant" in ops_seq else "bf16",
                "track": "forward_0ulp",
                "l2_regime": "cold_l2",
                "small_m_latency": False,
                "bench_op": "",
                "screen": "traffic",
                "priority": "P0" if (len(mods) >= 2 or known) else "P1",
                "source_ops": sorted(src_ops_all),
                "chain_ops": list(ops_seq),
                "subsumed_pairs": [f"{a}__{b}" for a, b in sub_pairs],
                "files": sorted(inherited),
                "models": mods,
                "fan_in": len(mods),
                "evidence": "static_forward_ast_chain",
                "call_sites": crec["call_sites"],
                "examples": sorted(crec["examples"]),
                "has_branch": False,
                "saved_for_backward": False,
                "branch_consumers": [],
                "already_declared": False,
                "oss_ref": known.get("oss_ref") if known else None,
                "rationale": (
                    f"Maximal unbranched {len(ops_seq)}-op chain across {len(mods)} model(s) "
                    f"(subsumes {', '.join(f'{a}->{b}' for a, b in sub_pairs)}): {', '.join(sorted(crec['examples'])[:2])}"
                ),
                "status": "candidate",
            }
        )

    for (op_a, op_b), rec in pair_records.items():
        mods = _expand_models(rec["models"])
        hit_models = set(mods)
        # Per-model subsumption: suppress 2-op pair if EVERY model where it occurs is covered by a longer maximal chain
        covered_mods = subsumed_models_by_pair.get((op_a, op_b), set())
        if hit_models and hit_models.issubset(covered_mods):
            continue
        ids_a, files_a = _matching_upstreams(op_a, hit_models)
        ids_b, files_b = _matching_upstreams(op_b, hit_models)
        src_ops = sorted(set(ids_a + ids_b))
        inherited = sorted(set(rec["files"]) | files_a | files_b)
        fid = f"auto_fuse2d_{op_a}__{op_b}"
        precision = "fp8" if "fp8_quant" in (op_a, op_b) else "bf16"
        prio = "P0" if len(mods) >= 2 else "P1"
        branch_consumers = sorted(rec["branch_consumers"])[:6]
        has_branch = bool(rec["has_branch"])
        saved_bwd = bool(rec.get("saved_for_backward", False))
        reuse_kernel: str | None = None
        for efile, escope, emodels in declared_pairs.get((op_a, op_b), ()):
            if escope == "shared" or (hit_models and hit_models.issubset(emodels)):
                reuse_kernel = efile
                break
        already_decl = reuse_kernel is not None
        known = known_by_ops.get((op_a, op_b))
        wave = "r1_existing" if already_decl else ("r1_oss_baseline" if known else "r1_candidate")
        tier = "L1_existing" if already_decl else ("L2_oss_pattern" if known else "L3_ast_rule")
        native_0ulp = bool(known.get("native_0ulp", True)) if (known and not already_decl) else None
        oss_role = resolve_l2_oss_role(native_0ulp, direction="fwd", track="forward_0ulp")[0] if (known and not already_decl) else None
        branch_note = f" [branched: {', '.join(branch_consumers[:3])}]" if has_branch else ""
        candidates.append(
            {
                "id": fid,
                "name": f"AST 2D Fuse: {op_a} -> {op_b}",
                "fusion_dim": "2d",
                "fusion_kind": "vertical_chain",
                "fusion_wave": wave,
                "selection_tier": tier,
                "direction": "fwd",
                "native_0ulp": native_0ulp,
                "oss_role": oss_role,
                "min_arch": str(known.get("min_arch") or "sm90") if known else "sm90",
                "ulp_constraint": known.get("ulp_constraint") if known else None,
                "bucket": "fused_2d",
                "precision": precision,
                "track": "forward_0ulp",
                "l2_regime": "cold_l2",
                "small_m_latency": False,
                "bench_op": "",
                "screen": "traffic",
                "priority": prio,
                "source_ops": src_ops,
                "chain_ops": [op_a, op_b],
                "subsumed_pairs": [],
                "files": inherited,
                "models": mods,
                "fan_in": len(mods),
                "evidence": "static_forward_ast",
                "call_sites": rec["call_sites"],
                "examples": sorted(rec["examples"]),
                "has_branch": has_branch,
                "saved_for_backward": saved_bwd,
                "branch_consumers": branch_consumers,
                "already_declared": already_decl,
                "reuse_kernel": reuse_kernel,
                "oss_ref": known.get("oss_ref") if known else None,
                "rationale": (
                    f"Auto-derived from {len(mods)} model forward() AST def-use chain(s): "
                    f"{', '.join(sorted(rec['examples'])[:2])}{branch_note}"
                ),
                "status": "candidate",
            }
        )

    for grp_key, hrec in horiz_records.items():
        mods = _expand_models(hrec["models"])
        hit_models = set(mods)
        lin_ids, lin_files = _matching_upstreams("linear", hit_models)
        known = known_by_horiz.get(grp_key)
        fid = f"auto_fuse2d_horizontal_{grp_key}_proj"
        native_0ulp = bool(known.get("native_0ulp", True)) if known else None
        oss_role = resolve_l2_oss_role(native_0ulp, direction="fwd", track="forward_0ulp")[0] if known else None
        candidates.append(
            {
                "id": fid,
                "name": f"AST 2D Horizontal Fuse: {hrec['title']}",
                "fusion_dim": "2d",
                "fusion_kind": "horizontal_fuse",
                "fusion_wave": "r1_oss_baseline" if known else "r1_candidate",
                "selection_tier": "L2_oss_pattern" if known else "L3_ast_rule",
                "direction": "fwd",
                "native_0ulp": native_0ulp,
                "oss_role": oss_role,
                "min_arch": str(known.get("min_arch") or "sm90") if known else "sm90",
                "ulp_constraint": known.get("ulp_constraint") if known else None,
                "bucket": "fused_2d",
                "precision": "bf16",
                "track": "forward_0ulp",
                "l2_regime": "cold_l2",
                "small_m_latency": False,
                "bench_op": "",
                "screen": "horizontal_merge",
                "priority": "P0" if len(mods) >= 2 else "P1",
                "source_ops": sorted(lin_ids),
                "chain_ops": [grp_key],
                "subsumed_pairs": [],
                "files": sorted(set(hrec["files"]) | lin_files),
                "models": mods,
                "fan_in": len(mods),
                "evidence": "static_forward_ast_horizontal",
                "call_sites": [],
                "examples": sorted(hrec["examples"]),
                "has_branch": False,
                "saved_for_backward": False,
                "branch_consumers": [],
                "already_declared": False,
                "oss_ref": known.get("oss_ref") if known else None,
                "rationale": (
                    f"Same-input parallel {hrec['title']} across {len(mods)} model(s): "
                    f"{', '.join(sorted(hrec['examples'])[:2])}"
                ),
                "status": "candidate",
            }
        )
    # L2 OSS Pattern Seeding: surface architecture-grounded OSS 2D patterns missed by 2-hop forward AST
    # (only fires when real matching kernel families exist in this repo; zero hardcoded fake models).
    emitted_ids = {str(c["id"]) for c in candidates}
    all_entries = list(shared_entries or []) + list(exclusive_entries or [])

    def _emit_oss_seed(
        seed_key: str,
        fid: str,
        name: str,
        *,
        models: list[str],
        source_ops: list[str],
        files: list[str],
        fusion_kind: str = "vertical_chain",
        screen: str = "traffic",
        rationale: str,
    ) -> None:
        if not models or fid in emitted_ids:
            return
        pat = known_by_seed.get(seed_key) or {}
        direction = str(pat.get("direction") or "fwd")
        track = str(pat.get("track") or ("backward_tol" if direction == "bwd" else "forward_0ulp"))
        prec = str(pat.get("precision") or "bf16")
        native = bool(pat.get("native_0ulp", True))
        role, role_reason = resolve_l2_oss_role(native, direction=direction, track=track)
        candidates.append(
            {
                "id": fid,
                "name": name,
                "fusion_dim": "2d",
                "fusion_kind": fusion_kind,
                "fusion_wave": "r1_oss_baseline",
                "selection_tier": "L2_oss_pattern",
                "direction": direction,
                "native_0ulp": native,
                "oss_role": role,
                "oss_role_reason": role_reason,
                "min_arch": str(pat.get("min_arch") or "sm90"),
                "ulp_constraint": pat.get("ulp_constraint"),
                "bucket": "fused_2d",
                "precision": prec,
                "track": track,
                "l2_regime": "cold_l2",
                "small_m_latency": False,
                "bench_op": "",
                "screen": screen,
                "priority": "P0" if len(models) >= 2 else "P1",
                "source_ops": sorted(set(source_ops)),
                "chain_ops": list(pat.get("ops") or []),
                "subsumed_pairs": [],
                "files": sorted(set(files)),
                "models": models,
                "fan_in": len(models),
                "evidence": "l2_oss_pattern_library",
                "call_sites": [],
                "examples": [str(pat.get("oss_ref") or seed_key)],
                "has_branch": False,
                "saved_for_backward": False,
                "branch_consumers": [],
                "already_declared": False,
                "oss_ref": pat.get("oss_ref"),
                "rationale": rationale,
                "status": "candidate",
            }
        )
        emitted_ids.add(fid)

    # 1) MoE Router Top-K + Permute & Unpermute + Sum across actual MoE-using models
    # Merge AST-mined `auto_fuse2d_router__moe` into canonical `auto_fuse2d_oss_router_topk_permute` (no duplicate target)
    moe_entries = [e for e in all_entries if "moe" in str(e.get("id") or "") and e.get("category") != "comm_3d" and e.get("bucket") != "fused_2d"]
    moe_models_raw = {m for e in moe_entries for m in (e.get("models") or [])}
    if moe_models_raw:
        moe_mods = _expand_models(moe_models_raw)
        ast_router_cands = [c for c in candidates if c["id"] == "auto_fuse2d_router__moe"]
        extra_router_mods = {m for c in ast_router_cands for m in (c.get("models") or [])}
        extra_router_files = {f for c in ast_router_cands for f in (c.get("files") or [])}
        extra_router_ops = {op for c in ast_router_cands for op in (c.get("source_ops") or [])}
        if ast_router_cands:
            candidates = [c for c in candidates if c["id"] != "auto_fuse2d_router__moe"]
            emitted_ids.discard("auto_fuse2d_router__moe")
        all_router_mods = _expand_models(set(moe_mods) | extra_router_mods)
        moe_ids, moe_files = _matching_upstreams("moe", set(all_router_mods))
        merged_r_ops = sorted(set(moe_ids) | extra_router_ops)
        merged_r_files = sorted(set(moe_files) | extra_router_files)
        if all_router_mods and merged_r_ops:
            _emit_oss_seed(
                "moe_router_topk_permute",
                "auto_fuse2d_oss_router_topk_permute",
                "L2 OSS 2D Fuse: MoE Router Top-K + Align + Permute",
                models=all_router_mods,
                source_ops=merged_r_ops,
                files=merged_r_files,
                rationale="L2 OSS pattern (SGLang/vLLM) merged with AST router->moe sites: fuse Router Top-K + token align/permute (forward requires deterministic scan replacing atomicAdd)",
            )
        u_ids, u_files = _matching_upstreams("moe", set(moe_mods))
        if moe_mods and u_ids:
            _emit_oss_seed(
                "moe_unpermute_reduce_add",
                "auto_fuse2d_oss_moe_unpermute_sum",
                "L2 OSS 2D Fuse: MoE Unpermute + Top-K Weighted Sum + Residual",
                models=moe_mods,
                source_ops=u_ids,
                files=sorted(u_files),
                rationale="L2 OSS pattern (vLLM moe_sum / TE MoeCombine): deterministic fixed top-k slot reduction replacing atomicAdd",
            )

    # 2) MLA Concat+Cache for models with actual sparse_mla / indexer kernels
    mla_entries = [
        e for e in all_entries
        if any(any(k in f for k in ("sparse_mla", "indexer.py")) for f in (e.get("files") or []))
        and "deepseek" not in str(e.get("id") or "")
    ]
    mla_mods = _expand_models({m for e in mla_entries for m in (e.get("models") or [])})
    if mla_mods:
        _emit_oss_seed(
            "mla_concat_k_cache",
            "auto_fuse2d_oss_mla_concat_cache",
            "L2 OSS 2D Fuse: MLA K-Concat + Indexer Quant & Cache",
            models=mla_mods,
            source_ops=[str(e["id"]) for e in mla_entries[:3]],
            files=[f for e in mla_entries for f in (e.get("files") or [])][:4],
            rationale="L2 OSS pattern (SGLang concat_mla_k / vLLM indexer_k_quant_and_cache): native 0-ULP layout/quant fusion",
        )

    # 3) FA4 CuTe ScoreMod SWA Block Skip for SM100 SWA models without paged_fused
    swa_sm100_entries = [
        e for e in all_entries
        if any("attention_cute_sm100.py" in f for f in (e.get("files") or []))
    ]
    swa_mods = _expand_models({m for e in swa_sm100_entries for m in (e.get("models") or [])})
    if swa_mods:
        _emit_oss_seed(
            "fa4_score_mod_swa_skip",
            "auto_fuse2d_oss_fa4_swa_skip",
            "L2 OSS 2D Fuse: FA4 CuTe ScoreMod Softcap + SWA Block Skip",
            models=swa_mods,
            source_ops=[str(e["id"]) for e in swa_sm100_entries[:2]],
            files=[f for e in swa_sm100_entries for f in (e.get("files") or [])][:4],
            rationale="L2 OSS pattern (FA4 CuTe ScoreMod): in-register softcap and SWA block skip (SM100+ native 0-ULP baseline)",
        )

    # 4) Backward-only L2 OSS direct baselines (0-ULP relaxed -> backward_tol!)
    norm_ids, norm_files = _matching_upstreams("rmsnorm", set(model_order), direction="bwd")
    norm_mods = _expand_models({m for _, sm, _, _, _ in family_to_entries.get("rmsnorm", ()) for m in sm})
    if len(norm_mods) >= 2 and norm_ids:
        _emit_oss_seed(
            "add_rmsnorm_bwd_wide",
            "auto_fuse2d_oss_add_rmsnorm_bwd",
            "L2 OSS 2D Bwd Fuse: Residual Add + Wide RMSNorm Backward",
            models=norm_mods,
            source_ops=norm_ids,
            files=sorted(norm_files),
            rationale="L2 OSS backward baseline (QuACK/Liger/FlashInfer): backward_tol relaxes 0-ULP, allowing wide CTA/atomic reduction directly",
        )

    fp8_act_mods = _expand_models(
        {
            m
            for c in candidates
            if c["id"] in ("auto_fuse2d_swiglu_act__fp8_quant", "auto_fuse2d_moe__swiglu_act__fp8_quant")
            for m in (c.get("models") or [])
        }
    )
    if fp8_act_mods:
        fp8_ids, fp8_files = _matching_upstreams("fp8_quant", set(fp8_act_mods), direction="bwd")
        moe_bwd_ids, moe_bwd_files = _matching_upstreams("moe", set(fp8_act_mods), direction="bwd")
        bwd_src = sorted(set(fp8_ids + moe_bwd_ids))
        if bwd_src:
            _emit_oss_seed(
                "dswiglu_fp8_quant_bwd",
                "auto_fuse2d_oss_dswiglu_fp8_bwd",
                "L2 OSS 2D Bwd Fuse: dSwiGLU + FP8 Dynamic Requant Backward",
                models=fp8_act_mods,
                source_ops=bwd_src,
                files=sorted(fp8_files | moe_bwd_files),
                rationale="L2 OSS backward baseline (DeepGEMM/QuACK): backward_tol relaxes 0-ULP for FP8 grad activation requantization",
            )

    candidates.sort(key=lambda c: (-int(c["fan_in"]), _PRIO_RANK.get(c["priority"], 1), c["id"]))
    return {
        "files_scanned": len(scan_files),
        "functions_scanned": scanned_funcs,
        "candidates": candidates,
    }


# --- Layer 3: Parallelism-driven 3D comm/fusion & 2D->3D coupling -----------

_COMM_KERNEL_RE = re.compile(
    r"(nccl|allreduce|all_?reduce|allgather|all_?gather|reducescatter|reduce_?scatter|all2all|all_?to_?all|tp_tree|ep_all2all|ep_tree|ep_hier|p2p)",
    re.IGNORECASE,
)
_SYNC_MEM_KERNEL_RE = re.compile(r"(barrier|memcpy|memset)", re.IGNORECASE)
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
    min_pair_share_pct: float = 0.0,
    max_gap_us: float = 15.0,
    min_occurrences: int = 2,
    top_k: int = 10,
) -> dict[str, Any]:
    """Mine adjacent GPU kernel fusion candidates directly from a real profiler trace JSON.

    Supports Chrome Trace / PyTorch Profiler (`traceEvents[]`) and simplified event lists
    (`events[]` with `{name, ts_us, dur_us, stream}`). Filters out collective barriers and
    ranks pairs by step-level estimated saving (`est_total_saved_us = occurrences * delta_t_ub`,
    where `delta_t_ub = avg_gap_us + avg_min_op_us`). `min_pair_share_pct` defaults to `0.0`
    so sub-1% repeated small-op chains are preserved; set it explicitly only for noise filtering.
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
    batch_stats: dict[str, dict[str, Any]] = {}
    triple_stats: dict[tuple[str, str, str], dict[str, Any]] = {}
    for stream, evs in by_stream.items():
        evs.sort(key=lambda x: (x["ts"], x["dur"]))
        for a, b in zip(evs, evs[1:]):
            if _SYNC_MEM_KERNEL_RE.search(a["name"]) or _SYNC_MEM_KERNEL_RE.search(b["name"]):
                continue
            a_comm = bool(_COMM_KERNEL_RE.search(a["name"]))
            b_comm = bool(_COMM_KERNEL_RE.search(b["name"]))
            # Skip comm->comm barriers; keep comm<->compute pairs as 3D trace fusion candidates!
            if a_comm and b_comm:
                continue
            gap = b["ts"] - (a["ts"] + a["dur"])
            if gap < -1.0 or gap > max_gap_us:
                continue
            if a["norm"] == b["norm"]:
                # Repeated adjacent short same-name kernels -> horizontal_batch (e.g. Grouped GEMM / batched experts)
                if not a_comm and max(a["dur"], b["dur"]) <= 20.0:
                    bst = batch_stats.setdefault(
                        a["norm"],
                        {"op": a["norm"], "raw": a["name"], "count": 0, "sum_dur_us": 0.0, "sum_gap_us": 0.0},
                    )
                    bst["count"] += 1
                    bst["sum_dur_us"] += b["dur"]
                    bst["sum_gap_us"] += max(0.0, gap)
                continue
            key = (a["norm"], b["norm"])
            st = pair_stats.setdefault(
                key,
                {
                    "op_a": a["norm"],
                    "op_b": b["norm"],
                    "raw_a": a["name"],
                    "raw_b": b["name"],
                    "is_3d": a_comm or b_comm,
                    "count": 0,
                    "sum_dur_us": 0.0,
                    "sum_gap_us": 0.0,
                    "sum_min_op_us": 0.0,
                },
            )
            st["count"] += 1
            st["sum_dur_us"] += a["dur"] + b["dur"]
            st["sum_gap_us"] += max(0.0, gap)
            st["sum_min_op_us"] += min(a["dur"], b["dur"])
        # 3-op maximal Trace chains for subsumption of redundant 2-op pairs (supports cross-layer 2D & 3D comm+compute)
        for a, b, c in zip(evs, evs[1:], evs[2:]):
            if len({a["norm"], b["norm"], c["norm"]}) < 3:
                continue
            if any(_SYNC_MEM_KERNEL_RE.search(x["name"]) for x in (a, b, c)):
                continue
            comm_flags = [bool(_COMM_KERNEL_RE.search(x["name"])) for x in (a, b, c)]
            if all(comm_flags):
                continue
            g1 = b["ts"] - (a["ts"] + a["dur"])
            g2 = c["ts"] - (b["ts"] + b["dur"])
            if g1 < -1.0 or g1 > max_gap_us or g2 < -1.0 or g2 > max_gap_us:
                continue
            tkey = (a["norm"], b["norm"], c["norm"])
            tst = triple_stats.setdefault(
                tkey,
                {"ops": tkey, "is_3d": any(comm_flags), "count": 0, "sum_dur_us": 0.0, "sum_gap_us": 0.0, "sum_saved_ops_us": 0.0},
            )
            tst["count"] += 1
            tst["sum_dur_us"] += a["dur"] + b["dur"] + c["dur"]
            tst["sum_gap_us"] += max(0.0, g1) + max(0.0, g2)
            tst["sum_saved_ops_us"] += (a["dur"] + b["dur"] + c["dur"]) - max(a["dur"], b["dur"], c["dur"])

    mined: list[dict[str, Any]] = []
    subsumed_trace_pairs: set[tuple[str, str]] = set()
    for (op_a, op_b, op_c), tst in triple_stats.items():
        if tst["count"] < min_occurrences:
            continue
        p1 = pair_stats.get((op_a, op_b), {}).get("count", 0)
        p2 = pair_stats.get((op_b, op_c), {}).get("count", 0)
        # Only subsume when the 3-op chain accounts for >=80% of both constituent 2-op occurrences
        if p1 > 0 and p2 > 0 and tst["count"] >= 0.8 * max(p1, p2):
            share_pct = (tst["sum_dur_us"] / total_gpu_us) * 100.0
            est_total = tst["sum_gap_us"] + tst["sum_saved_ops_us"]
            if est_total <= 0.0 or (min_pair_share_pct > 0.0 and share_pct < min_pair_share_pct):
                continue
            subsumed_trace_pairs.add((op_a, op_b))
            subsumed_trace_pairs.add((op_b, op_c))
            est_dt = est_total / max(1, tst["count"])
            is3 = bool(tst.get("is_3d", False))
            fid = (f"trace_fuse3d_{op_a}__{op_b}__{op_c}" if is3 else f"trace_fuse_{op_a}__{op_b}__{op_c}")[:56]
            mined.append(
                {
                    "id": fid,
                    "name": f"Trace {'3D ' if is3 else ''}Maximal Chain: {op_a} -> {op_b} -> {op_c}",
                    "fusion_dim": "3d" if is3 else "2d",
                    "fusion_kind": "vertical_chain",
                    "fusion_wave": "r2_trace_agent",
                    "selection_tier": "L3_trace",
                    "direction": "fwd",
                    "saving_kind": "upper_bound_unverified",
                    "bucket": "fused_3d" if is3 else "fused_2d",
                    "screen": "comm_overlap" if is3 else "traffic",
                    "priority": "P0" if share_pct >= 5.0 else "P1",
                    "source_ops": [op_a, op_b, op_c],
                    "chain_ops": [op_a, op_b, op_c],
                    "subsumed_pairs": [f"{op_a}__{op_b}", f"{op_b}__{op_c}"],
                    "models": [],
                    "fan_in": 0,
                    "occurrences": tst["count"],
                    "pair_share_pct": round(share_pct, 2),
                    "avg_pair_us": round(tst["sum_dur_us"] / max(1, tst["count"]), 2),
                    "avg_gap_us": round(tst["sum_gap_us"] / max(1, tst["count"]), 2),
                    "est_delta_t_us": round(est_dt, 2),
                    "est_total_saved_us": round(est_total, 2),
                    "rationale": (
                        f"Maximal 3-op {'3D comm+compute' if is3 else '2D'} trace chain ({tst['count']}x, "
                        f"upper-bound est_saved {est_total:.1f}us, subsumes {op_a}->{op_b} & {op_b}->{op_c})"
                    ),
                    "status": "candidate",
                }
            )

    for (op_a, op_b), st in pair_stats.items():
        if (op_a, op_b) in subsumed_trace_pairs:
            continue
        share_pct = (st["sum_dur_us"] / total_gpu_us) * 100.0
        est_total_saved_us = st["sum_gap_us"] + st["sum_min_op_us"]
        if st["count"] < min_occurrences or est_total_saved_us <= 0.0:
            continue
        if min_pair_share_pct > 0.0 and share_pct < min_pair_share_pct:
            continue
        avg_gap = st["sum_gap_us"] / max(1, st["count"])
        avg_pair = st["sum_dur_us"] / max(1, st["count"])
        est_delta_t_us = est_total_saved_us / max(1, st["count"])
        is3 = bool(st.get("is_3d", False))
        screen = "comm_overlap" if is3 else ("launch" if avg_pair <= 20.0 else "traffic")
        fid = (f"trace_fuse3d_{op_a}__{op_b}" if is3 else f"trace_fuse_{op_a}__{op_b}")[:56]
        mined.append(
            {
                "id": fid,
                "name": f"Trace {'3D ' if is3 else ''}Fuse: {op_a} -> {op_b}",
                "fusion_dim": "3d" if is3 else "2d",
                "fusion_kind": "vertical_chain",
                "fusion_wave": "r2_trace_agent",
                "selection_tier": "L3_trace",
                "direction": "fwd",
                "saving_kind": "upper_bound_unverified",
                "bucket": "fused_3d" if is3 else "fused_2d",
                "screen": screen,
                "priority": "P0" if share_pct >= 5.0 else "P1",
                "source_ops": [op_a, op_b],
                "chain_ops": [op_a, op_b],
                "subsumed_pairs": [],
                "models": [],
                "fan_in": 0,
                "occurrences": st["count"],
                "pair_share_pct": round(share_pct, 2),
                "avg_pair_us": round(avg_pair, 2),
                "avg_gap_us": round(avg_gap, 2),
                "est_delta_t_us": round(est_delta_t_us, 2),
                "est_total_saved_us": round(est_total_saved_us, 2),
                "rationale": (
                    f"Auto-mined {'3D comm+compute ' if is3 else ''}from real trace ({st['count']}x adjacent, "
                    f"est_saved {est_total_saved_us:.1f}us = {st['count']}x{est_delta_t_us:.1f}us, "
                    f"{share_pct:.2f}% GPU time, avg {avg_pair:.1f}us + {avg_gap:.1f}us gap)"
                ),
                "status": "candidate",
            }
        )

    for op_name, bst in batch_stats.items():
        if bst["count"] < min_occurrences:
            continue
        share_pct = (bst["sum_dur_us"] / total_gpu_us) * 100.0
        est_total = bst["sum_gap_us"] + 0.5 * bst["sum_dur_us"]
        if est_total <= 0.0 or (min_pair_share_pct > 0.0 and share_pct < min_pair_share_pct):
            continue
        fid = f"trace_batch_{op_name}"[:56]
        mined.append(
            {
                "id": fid,
                "name": f"Trace Horizontal Batch: {op_name} x{bst['count'] + 1}",
                "fusion_dim": "2d",
                "fusion_kind": "horizontal_batch",
                "fusion_wave": "r2_trace_agent",
                "selection_tier": "L3_trace",
                "direction": "fwd",
                "saving_kind": "upper_bound_unverified",
                "bucket": "fused_2d",
                "screen": "launch",
                "priority": "P0" if share_pct >= 5.0 else "P1",
                "source_ops": [op_name],
                "chain_ops": [op_name],
                "subsumed_pairs": [],
                "models": [],
                "fan_in": 0,
                "occurrences": bst["count"],
                "pair_share_pct": round(share_pct, 2),
                "avg_pair_us": round(bst["sum_dur_us"] / max(1, bst["count"]), 2),
                "avg_gap_us": round(bst["sum_gap_us"] / max(1, bst["count"]), 2),
                "est_delta_t_us": round(est_total / max(1, bst["count"]), 2),
                "est_total_saved_us": round(est_total, 2),
                "rationale": f"Repeated adjacent short {op_name} kernels ({bst['count'] + 1}x); candidate for horizontal batch/grouped kernel",
                "status": "candidate",
            }
        )
    mined.sort(key=lambda x: (-x["est_total_saved_us"], -x["pair_share_pct"], -x["occurrences"], x["id"]))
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


