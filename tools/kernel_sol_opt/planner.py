# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Live AST + parallelism-driven optimization planner (``python -m tools.kernel_sol_opt plan``).

Derives a complete 5-phase 2D/3D/Fusion optimization plan directly from live
repository source code — with ``topology.toml`` strictly optional (override-only):

1. **Layer 1 (Live AST Dependency Graph)**: Parses ``src/<pkg>/**/*.py`` imports
   with barrel-``__init__`` hub pruning to compute exact ``kernel <-> model`` fan-in
   and live reverse-impact closure (also reused by ``reopen-affected`` so newly
   added/changed imports immediately invalidate stale locked targets).
2. **Layer 2 (2D Fusion Derivation — Static AST + Dynamic Trace)**:
   - Static ``forward()`` AST dataflow mining over ``integrations/`` and ``kernels/``
     to detect adjacent fusible op pairs (e.g. ``fp8_quant -> linear``,
     ``rmsnorm -> rope``, ``lm_head -> cross_entropy``) and wire their ``source_ops``.
   - Optional real profiler trace mining (``--trace``) for post-speedup / new-GPU
     hotspot discovery.
3. **Layer 3 (Parallelism-Driven 3D Comm/Fusion & 2D->3D Coupling)**:
   Extracts per-model parallelism (``tp``, ``ep``, ``nnodes``, ``cp``, ``sp``, ``fsdp``)
   from ``configs/rl/models/*.yaml``, ``tools/impact_test_selector.py``, and
   ``integrations/`` AST signals to derive 3D comm/fusion targets and 2D->3D
   coupling edges automatically whenever a model enables a new parallel axis.

Pure Python stdlib; completely repository-agnostic.
"""
from __future__ import annotations

import ast
import fnmatch
import json
import os
import re
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

from tools.kernel_sol_opt._io import load_structured

_SKIP_DIRS: frozenset[str] = frozenset(
    {"__pycache__", ".git", ".pytest_cache", ".venv", ".mypy_cache", ".ruff_cache", "build", "dist"}
)

_DEFAULT_BUCKETS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("utils", "skip", ("*arch*", "*aot_cache*", "*ptx_*", "*dummy*", "*degradation*", "*autotune*", "*checkpoint_frame*", "*utils/*")),
    # True 2D cross-op & single-GPU virtual-TP fused kernels (Phase 3, zero cross-GPU comm)
    ("fused_2d", "onchip_coupled", ("*tp_tree_cute*", "*small_m*", "*norm_rope*", "*gated_residual*", "*fused_2d/*")),
    # Cross-GPU 3D compute+comm fused kernels (Phase 5)
    ("fused_3d", "comm_3d", ("*tp_tree*", "*ep_all2all*", "*ep_hier*", "*fused_3d/*", "*comm_fused*")),
    ("comm", "comm_3d", ("*dist_p2p*", "*ep_tree*", "*rail_ib*", "*comm/*")),
    # 2D on-chip base ops (Phase 1 base ops whose SOL accounting is SRAM-resident onchip_coupled)
    ("base", "onchip_coupled", ("*fa4*", "*gdn*", "*logprob*", "*vit_fa4*")),
    ("base", "single_2d", ("*linear*", "*rms_norm*", "*rope*", "*fp8/*", "*moe/*", "*swiglu*", "*routing*", "*training_vision*", "*base/*")),
)

_PRIO_RANK: dict[str, int] = {"P0": 0, "P1": 1, "P2": 2}


def _walk_py_files(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    out: list[Path] = []
    stack: list[Path] = [root]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    if entry.is_dir(follow_symlinks=False):
                        if entry.name not in _SKIP_DIRS:
                            stack.append(Path(entry.path))
                    elif entry.is_file(follow_symlinks=True) and entry.name.endswith(".py"):
                        out.append(Path(entry.path))
        except OSError:
            continue
    out.sort()
    return out


def _detect_package_root(repo_root: Path, package: str | None = None) -> tuple[Path, str]:
    src_dir = repo_root / "src"
    search_root = src_dir if src_dir.is_dir() else repo_root
    if package:
        cand = search_root / package
        if cand.is_dir():
            return cand, package
        cand2 = repo_root / package
        if cand2.is_dir():
            return cand2, package
        raise FileNotFoundError(f"Package directory '{package}' not found under {repo_root}")
    for entry in sorted(search_root.iterdir()):
        if entry.is_dir() and not entry.name.startswith((".", "_")) and (entry / "__init__.py").is_file():
            if (entry / "kernels").is_dir():
                return entry, entry.name
    for entry in sorted(search_root.iterdir()):
        if entry.is_dir() and not entry.name.startswith((".", "_")) and (entry / "__init__.py").is_file():
            return entry, entry.name
    raise FileNotFoundError(f"Could not auto-detect Python package under {repo_root}; pass --package")


def _file_to_module(fp: Path, pkg_parent: Path) -> tuple[str, bool]:
    rel = fp.relative_to(pkg_parent).with_suffix("")
    parts = list(rel.parts)
    is_init = parts[-1] == "__init__"
    if is_init:
        parts = parts[:-1]
    return ".".join(parts), is_init


def _resolve_known(name: str, pkg_prefix: str, known: set[str]) -> str | None:
    if not name or (name != pkg_prefix and not name.startswith(pkg_prefix + ".")):
        return None
    cur = name
    while cur:
        if cur in known:
            return cur
        if "." not in cur:
            break
        cur = cur.rsplit(".", 1)[0]
    return None


def _extract_imports(
    source: str,
    *,
    pkg_prefix: str,
    current_module: str,
    is_init: bool,
    known: set[str],
) -> set[str]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    pkg_parts = current_module.split(".") if is_init else current_module.split(".")[:-1]
    targets: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                res = _resolve_known(alias.name, pkg_prefix, known)
                if res:
                    targets.add(res)
        elif isinstance(node, ast.ImportFrom):
            base: str | None = None
            if node.level > 0:
                if pkg_parts:
                    up = node.level - 1
                    prefix = pkg_parts[: len(pkg_parts) - up] if up <= len(pkg_parts) else []
                    base = ".".join((*prefix, node.module)) if node.module else ".".join(prefix)
            else:
                base = node.module or ""
            if not base or (base != pkg_prefix and not base.startswith(pkg_prefix + ".")):
                continue
            matched_sub = False
            for alias in node.names:
                if alias.name == "*":
                    continue
                cand = f"{base}.{alias.name}"
                if cand in known:
                    targets.add(cand)
                    matched_sub = True
            if not matched_sub:
                res = _resolve_known(base, pkg_prefix, known)
                if res:
                    targets.add(res)
        elif isinstance(node, ast.Call) and node.args:
            func = node.func
            is_imp = (
                (isinstance(func, ast.Attribute) and func.attr == "import_module")
                or (isinstance(func, ast.Name) and func.id == "import_module")
            )
            if is_imp and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                res = _resolve_known(node.args[0].value, pkg_prefix, known)
                if res:
                    targets.add(res)
    return targets


def _infer_models_from_name(text: str, model_aliases: dict[str, tuple[str, ...]]) -> list[str]:
    low = text.lower()
    hits: list[str] = []
    for mid, aliases in model_aliases.items():
        for a in aliases:
            if re.search(rf"(?<![a-z0-9]){re.escape(a.lower())}(?![a-z0-9])", low):
                hits.append(mid)
                break
    return hits


def _classify_relpath(rel_kernel: str, custom_rules: list[dict[str, Any]] | None = None) -> tuple[str, str]:
    """Return `(bucket, default_kso_category)` for a path relative to `kernels/`."""
    norm = rel_kernel.replace("\\", "/")
    if custom_rules:
        for rule in custom_rules:
            pats = rule.get("patterns") or []
            if any(fnmatch.fnmatch(norm, p) for p in pats):
                return str(rule.get("bucket", "base")), str(rule.get("category", "single_2d"))
    for bucket, cat, pats in _DEFAULT_BUCKETS:
        if any(fnmatch.fnmatch(norm, p) for p in pats):
            return bucket, cat
    return "base", "single_2d"


_DIST_IMPORT_RE = re.compile(
    r"(torch\.distributed|\bdist_p2p\b|\bsymm_p2p\b|\bcopy_all_gather\b|\bnvshmem\b)",
    re.IGNORECASE,
)


def _file_uses_distributed_comm(fp: Path) -> bool:
    """AST-gate for ``comm_3d``: return True only if the file actually imports distributed comm."""
    if not fp.is_file():
        return True
    try:
        tree = ast.parse(fp.read_text(encoding="utf-8", errors="ignore"))
    except SyntaxError:
        return True
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _DIST_IMPORT_RE.search(alias.name):
                    return True
        elif isinstance(node, ast.ImportFrom):
            blob = f"{node.module or ''} {' '.join(a.name for a in node.names)}"
            if _DIST_IMPORT_RE.search(blob):
                return True
    return False


def _normalize_model_id(raw: str) -> str:
    """Normalize directory/config variants (e.g. ``qwen3_5`` -> ``qwen35``, ``qwen4_35b`` -> ``qwen4``)."""
    s = raw.strip().lower().replace("-", "_")
    s = re.sub(r"^qwen3_(\d+)$", r"qwen3\1", s)
    if s.startswith("qwen4_"):
        return "qwen4"
    return s


def _auto_discover_models(
    pkg_dir: Path,
    kernels_dir: Path,
    shared_roots: set[str],
    repo_root: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Auto-discover models across ``kernels/``, ``integrations/{transformers,vllm}/``, and ``configs/rl/models/``."""
    models: dict[str, dict[str, Any]] = {}

    def _register(raw_name: str, *, kernel_dir: str | None = None) -> None:
        mid = _normalize_model_id(raw_name)
        entry = models.setdefault(
            mid,
            {
                "id": mid,
                "name": mid,
                "aliases": [],
                "kernel_dir": kernel_dir or mid,
                "shared_family_with": [],
            },
        )
        for alias in (mid, raw_name.lower()):
            if alias and alias not in entry["aliases"]:
                entry["aliases"].append(alias)
        if mid == "deepseek_v41" and "dsv41" not in entry["aliases"]:
            entry["aliases"].append("dsv41")
        if kernel_dir and not (kernels_dir / str(entry["kernel_dir"])).is_dir():
            entry["kernel_dir"] = kernel_dir

    if kernels_dir.is_dir():
        for d in sorted(kernels_dir.iterdir()):
            if d.is_dir() and not d.name.startswith((".", "_")) and d.name not in shared_roots:
                _register(d.name, kernel_dir=d.name)

    integ_root = pkg_dir / "integrations"
    for sub in ("transformers", "vllm"):
        sdir = integ_root / sub
        if not sdir.is_dir():
            continue
        for d in sorted(sdir.iterdir()):
            if d.is_dir() and not d.name.startswith((".", "_")) and d.name not in ("backends", "common", "utils"):
                _register(d.name)

    if repo_root is not None:
        rl_models_dir = repo_root / "configs" / "rl" / "models"
        if rl_models_dir.is_dir():
            for fp in sorted(rl_models_dir.glob("*.yaml")):
                if not fp.name.startswith((".", "_")):
                    _register(fp.stem)

    # Link family sharing when a model has no dedicated kernels/<mid> dir (e.g. qwen4 shares qwen38)
    for mid, info in models.items():
        if not (kernels_dir / str(info["kernel_dir"])).is_dir():
            if mid.startswith("qwen4") and "qwen38" in models:
                info["kernel_dir"] = "qwen38"
                if "qwen38" not in info["shared_family_with"]:
                    info["shared_family_with"].append("qwen38")
    return models


def _build_package_import_graph(
    root: Path,
    pkg_dir: Path,
    pkg_name: str,
    kernels_sub: str = "kernels",
    explicit_hubs_raw: list[str] | None = None,
    model_aliases: dict[str, tuple[str, ...]] | None = None,
) -> dict[str, Any]:
    """Build live forward/reverse Python AST import graph with model-preserving hub pruning."""
    pkg_parent = pkg_dir.parent
    kernels_prefix = f"{pkg_name}.{kernels_sub.replace('/', '.')}."
    py_files = _walk_py_files(pkg_dir)
    mod_to_rel: dict[str, str] = {}
    rel_to_mod: dict[str, str] = {}
    mod_is_init: dict[str, bool] = {}
    for fp in py_files:
        mname, is_init = _file_to_module(fp, pkg_parent)
        rel = fp.relative_to(root).as_posix()
        mod_to_rel[mname] = rel
        rel_to_mod[rel] = mname
        mod_is_init[mname] = is_init
    known = set(mod_to_rel)

    fwd: dict[str, set[str]] = defaultdict(set)
    rev: dict[str, set[str]] = defaultdict(set)
    for mname, rel in mod_to_rel.items():
        src = (root / rel).read_text(encoding="utf-8", errors="ignore")
        for tgt in _extract_imports(
            src, pkg_prefix=pkg_name, current_module=mname, is_init=mod_is_init[mname], known=known
        ):
            if tgt != mname:
                fwd[mname].add(tgt)
                rev[tgt].add(mname)

    explicit_hubs = {
        (h if h.startswith(pkg_name) else f"{pkg_name}.{h}")
        for h in (explicit_hubs_raw or [])
    }
    aliases = model_aliases or {}
    # Never degree-prune model-owned files (e.g. transformers/<model>/modeling.py) or core 3D comm bridges;
    # DO prune top-level public facade modules (`ops.*`, `nn.*`, top-level `transformers`/`veomni`/`vllm`/`verl`).
    _NEVER_PRUNE_SUFFIXES = (".symm_p2p", ".fp8_all_gather", ".moe_streams", ".modeling")
    _FACADE_PREFIXES = (f"{pkg_name}.ops.", f"{pkg_name}.nn.")
    _FACADE_EXACT = {
        f"{pkg_name}.ops",
        f"{pkg_name}.nn",
        f"{pkg_name}.transformers",
        f"{pkg_name}.veomni",
        f"{pkg_name}.vllm",
        f"{pkg_name}.verl",
    }
    auto_hubs: set[str] = {pkg_name, f"{pkg_name}.{kernels_sub.replace('/', '.')}"} | (_FACADE_EXACT & known)
    for mname in known:
        if mname.startswith(_FACADE_PREFIXES):
            auto_hubs.add(mname)
            continue
        if mod_is_init.get(mname) and mname.count(".") <= 2:
            auto_hubs.add(mname)
        elif not mname.startswith(kernels_prefix):
            if mod_is_init.get(mname) and len(fwd.get(mname, ())) >= 3:
                auto_hubs.add(mname)
            elif len(rev.get(mname, ())) >= 5 and len(fwd.get(mname, ())) >= 5:
                if any(mname.endswith(sfx) for sfx in _NEVER_PRUNE_SUFFIXES):
                    continue
                if aliases and _infer_models_from_name(mname, aliases):
                    continue
                auto_hubs.add(mname)
    hubs = auto_hubs | explicit_hubs
    return {
        "pkg_name": pkg_name,
        "kernels_prefix": kernels_prefix,
        "mod_to_rel": mod_to_rel,
        "rel_to_mod": rel_to_mod,
        "mod_is_init": mod_is_init,
        "known": known,
        "fwd": fwd,
        "rev": rev,
        "hubs": hubs,
        "explicit_hubs": sorted(explicit_hubs),
    }


def compute_live_impact_files(
    repo_root: Path | str,
    changed_files: list[str],
    *,
    package: str | None = None,
    explicit_hubs_raw: list[str] | None = None,
) -> list[str]:
    """Compute live reverse-import closure from ``changed_files`` on the current worktree AST.

    Used by ``reopen-affected`` so that newly added or refactored Python imports
    automatically invalidate downstream locked targets even when ``sol_opt.json``
    ``depends_files`` has not been regenerated yet.
    """
    if not changed_files:
        return []
    root = Path(repo_root).resolve()
    try:
        pkg_dir, pkg_name = _detect_package_root(root, package)
    except FileNotFoundError:
        return sorted({c.replace("\\", "/").lstrip("./") for c in changed_files if c})

    kernels_dir = pkg_dir / "kernels"
    auto_models = _auto_discover_models(
        pkg_dir, kernels_dir, {"common", "gdn", "base", "fused_2d", "comm", "fused_3d", "utils"}, repo_root=root
    )
    aliases = {mid: tuple(str(a) for a in m["aliases"]) for mid, m in auto_models.items()}
    graph = _build_package_import_graph(
        root, pkg_dir, pkg_name, explicit_hubs_raw=explicit_hubs_raw, model_aliases=aliases
    )
    rel_to_mod: dict[str, str] = graph["rel_to_mod"]
    mod_to_rel: dict[str, str] = graph["mod_to_rel"]
    fwd: dict[str, set[str]] = graph["fwd"]
    rev: dict[str, set[str]] = graph["rev"]
    hubs: set[str] = graph["hubs"]

    norm_changed = [c.replace("\\", "/").lstrip("./") for c in changed_files if c]
    seeds: set[str] = set()
    for cf in norm_changed:
        if cf in rel_to_mod:
            seeds.add(rel_to_mod[cf])
        else:
            for rel, mod in rel_to_mod.items():
                if rel.endswith("/" + cf) or fnmatch.fnmatch(rel, cf):
                    seeds.add(mod)

    # Mirror impact_test_selector: editing public ops/ or nn/ facades seeds their underlying kernels/*.
    facade_prefixes = (f"{pkg_name}.ops.", f"{pkg_name}.nn.")
    kernel_prefix = f"{pkg_name}.kernels."
    for mod in list(seeds):
        if mod.startswith(facade_prefixes):
            for tgt in fwd.get(mod, ()):
                if tgt.startswith(kernel_prefix):
                    seeds.add(tgt)

    # One-way model isolation: once BFS enters a model-specific module, never cross-infect sibling models
    # through a model-agnostic integration bridge.
    visited: set[tuple[str, bool]] = set()
    q: deque[tuple[str, bool]] = deque()
    for s in seeds:
        in_model = bool(_infer_models_from_name(s, aliases))
        visited.add((s, in_model))
        q.append((s, in_model))

    reached_mods: set[str] = set(seeds)
    while q:
        cur, in_model = q.popleft()
        for caller in rev.get(cur, ()):
            if caller in hubs:
                continue
            caller_models = _infer_models_from_name(caller, aliases)
            if in_model and not caller_models:
                continue
            nxt_in = in_model or bool(caller_models)
            reached_mods.add(caller)
            if (caller, nxt_in) not in visited:
                visited.add((caller, nxt_in))
                q.append((caller, nxt_in))

    impacted = set(norm_changed)
    for mod in reached_mods:
        if mod in mod_to_rel:
            impacted.add(mod_to_rel[mod])
    return sorted(impacted)


# --- Layer 2: Static forward() AST dataflow 2D fusion miner -----------------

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

    def _add_coupling(from_entries: list[dict[str, Any]], to_id: str, reason: str, models: list[str]) -> None:
        for fe in from_entries:
            fid = str(fe["id"])
            if fe.get("category") == "comm_3d" or fid == to_id:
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

    # IMPORTANT: 3D fusion `files[]` must contain ONLY 3D files (never 2D shared base files!)
    # so `emit_config_from_plan` never places 2D kernels into `w2d.forbidden_files`.
    # Coupled 2D files flow strictly via `couplings_2d_to_3d` -> `depends_files`.

    if tp_models:
        tp_fused_ids = [str(e["id"]) for e in shared_3d_tp if str(e.get("bucket") or "") == "fused_3d"]
        lin_ids, _ = _ids_and_files(shared_2d_linear + shared_2d_norm)
        tp_ids, tp_files = _ids_and_files(shared_3d_tp)
        fusion_id = "auto_fuse3d_tp_ar_residual_norm"
        derived_fusions.append(
            {
                "id": fusion_id,
                "name": "Parallel-Derived 3D Fuse: TP AllReduce + Residual + RMSNorm",
                "fusion_dim": "3d",
                "bucket": "fused_3d",
                "precision": "bf16",
                "track": "forward_0ulp",
                "l2_regime": "cold_l2",
                "small_m_latency": False,
                "bench_op": "tp_tree",
                "screen": "comm_overlap",
                "priority": "P0" if len(tp_models) >= 2 else "P1",
                "source_ops": sorted(set(tp_ids + lin_ids[:3])),
                "files": sorted(set(tp_files)) or ["tools/kernel_benchmark_3d/runner.py"],
                "models": tp_models,
                "fan_in": len(tp_models),
                "evidence": "parallel_spec_derived",
                "rationale": f"Derived from TP>1 models ({', '.join(tp_models)}): overlap/fuse TP AllReduce with residual+RMSNorm",
                "status": "candidate",
            }
        )
        # Only couple 2D ops to 3D *fusion* targets (P5); pure 3D comm bases (P4) run in parallel with 2D base.
        for tid in tp_fused_ids + [fusion_id]:
            _add_coupling(
                shared_2d_linear + shared_2d_norm + shared_2d_fp8_quant,
                tid,
                "TP>1 coupling: 2D linear/norm/quant SM occupancy & epilogue changes shift TP AllReduce overlap",
                tp_models,
            )

    if ep_models:
        ep_fused_ids = [str(e["id"]) for e in shared_3d_ep if str(e.get("bucket") or "") == "fused_3d"]
        fp8_ids, _ = _ids_and_files(shared_2d_fp8_quant + shared_2d_moe)
        ep_ids, ep_files = _ids_and_files(shared_3d_ep)
        fusion_id = "auto_fuse3d_ep_dispatch_fp8_gemm"
        derived_fusions.append(
            {
                "id": fusion_id,
                "name": "Parallel-Derived 3D Fuse: EP All-to-All Dispatch + FP8 Quant/MoE",
                "fusion_dim": "3d",
                "bucket": "fused_3d",
                "precision": "fp8",
                "track": "forward_0ulp",
                "l2_regime": "cold_l2",
                "small_m_latency": False,
                "bench_op": "ep_all2all",
                "screen": "comm_overlap",
                "priority": "P0" if len(ep_models) >= 2 else "P1",
                "source_ops": sorted(set(ep_ids + fp8_ids[:3])),
                "files": sorted(set(ep_files)) or ["tools/kernel_benchmark_3d/runner.py"],
                "models": ep_models,
                "fan_in": len(ep_models),
                "evidence": "parallel_spec_derived",
                "rationale": f"Derived from EP>1 models ({', '.join(ep_models)}): pipeline/fuse EP dispatch with FP8 quant+MoE GEMM",
                "status": "candidate",
            }
        )
        for tid in ep_fused_ids + [fusion_id]:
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
            {
                "id": fusion_id,
                "name": "Parallel-Derived 3D Fuse: Cross-Node Hierarchical EP (NVLink + IB)",
                "fusion_dim": "3d",
                "bucket": "fused_3d",
                "precision": "fp8",
                "track": "forward_0ulp",
                "l2_regime": "cold_l2",
                "small_m_latency": False,
                "bench_op": "ep_hier",
                "screen": "comm_overlap",
                "priority": "P0",
                "source_ops": sorted(set(h_ids + fp8_ids[:2])),
                "files": sorted(set(h_files)) or ["tools/kernel_benchmark_3d/runner.py"],
                "models": hier_models,
                "fan_in": len(hier_models),
                "evidence": "parallel_spec_derived",
                "rationale": f"Config-derived multi-node EP ({', '.join(hier_models)}): hierarchical NVLink+IB rail overlap",
                "status": "candidate",
            }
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
            {
                "id": fusion_id,
                "name": "Parallel-Derived 3D Fuse: CP Ring P2P + Attention Overlap",
                "fusion_dim": "3d",
                "bucket": "fused_3d",
                "precision": "bf16",
                "track": "forward_0ulp",
                "l2_regime": "cold_l2",
                "small_m_latency": False,
                "bench_op": "dist_p2p",
                "screen": "comm_overlap",
                "priority": "P0" if len(cp_models) >= 2 else "P1",
                "source_ops": sorted(set(attn_ids[:3])),
                "files": ["tools/kernel_benchmark_3d/runner.py"],
                "models": cp_models,
                "fan_in": len(cp_models),
                "evidence": "parallel_spec_derived",
                "rationale": f"Derived from CP>1 models ({', '.join(cp_models)}): overlap KV ring P2P with Attention",
                "status": "candidate",
            }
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
                {
                    "id": fusion_id,
                    "name": "Parallel-Derived 3D Fuse: SP AllGather + PLE ShortConv",
                    "fusion_dim": "3d",
                    "bucket": "fused_3d",
                    "precision": "bf16",
                    "track": "forward_0ulp",
                    "l2_regime": "cold_l2",
                    "small_m_latency": False,
                    "bench_op": "dist_p2p",
                    "screen": "comm_overlap",
                    "priority": "P1",
                    "source_ops": ple_ids[:2],
                    "files": sp_sites or ["tools/kernel_benchmark_3d/runner.py"],
                    "models": sp_models,
                    "fan_in": len(sp_models),
                    "evidence": "parallel_spec_caller_grounded",
                    "rationale": f"Grounded at {', '.join(sp_sites)}: sp_all_gather feeds PLE short-conv (coupled to {', '.join(ple_ids[:2]) or 'PLE'})",
                    "status": "candidate",
                }
            )
            _add_coupling(
                ple_excl,
                fusion_id,
                "SP-PLE coupling: Qwen3.8 PLE short-conv kernel changes alter SP AllGather overlap",
                sp_models,
            )
        else:
            attn_ids, _ = _ids_and_files(shared_2d_attn)
            fusion_id = "auto_fuse3d_sp_allgather_attn"
            derived_fusions.append(
                {
                    "id": fusion_id,
                    "name": "Parallel-Derived 3D Fuse: SP AllGather + Attention Overlap",
                    "fusion_dim": "3d",
                    "bucket": "fused_3d",
                    "precision": "bf16",
                    "track": "forward_0ulp",
                    "l2_regime": "cold_l2",
                    "small_m_latency": False,
                    "bench_op": "dist_p2p",
                    "screen": "comm_overlap",
                    "priority": "P1",
                    "source_ops": sorted(set(attn_ids[:3])),
                    "files": sorted(set(sp_sites)) or ["tools/kernel_benchmark_3d/runner.py"],
                    "models": sp_models,
                    "fan_in": len(sp_models),
                    "evidence": "parallel_spec_caller_grounded",
                    "rationale": f"Derived from SP>1 models ({', '.join(sp_models)})",
                    "status": "candidate",
                }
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
            {
                "id": fusion_id,
                "name": "Parallel-Derived 3D Fuse: FSDP2 FP8 Weight All-Gather Overlap",
                "fusion_dim": "3d",
                "bucket": "fused_3d",
                "precision": "fp8",
                "track": "backward_tol",
                "l2_regime": "cold_l2",
                "small_m_latency": False,
                "bench_op": "dist_p2p",
                "screen": "comm_overlap",
                "priority": "P0" if len(fsdp_models) >= 2 else "P1",
                "source_ops": sorted(set(fp8_ids[:3])),
                "files": sorted(set(fsdp_files)) or ["tools/kernel_benchmark_3d/runner.py"],
                "models": fsdp_models,
                "fan_in": len(fsdp_models),
                "evidence": "parallel_spec_caller_grounded" if fsdp_fp8_ag_models else "parallel_spec_derived",
                "rationale": f"AST-grounded veomni/fp8_all_gather models ({', '.join(fsdp_models)}): overlap FP8 weight All-Gather",
                "status": "candidate",
            }
        )
        _add_coupling(
            shared_2d_fp8,
            fusion_id,
            "FSDP2 FP8 coupling: 2D FP8 compute & quant changes alter FSDP2 weight All-Gather hiding ratio",
            fsdp_models,
        )

    # Single-GPU dual-stream MoE overlap (shared expert + routed experts on aux CUDA stream).
    # Classified as 2D stream-overlap (Phase 3), NOT cross-GPU 3D communication!
    if dual_moe_models:
        moe_ids, _ = _ids_and_files(shared_2d_moe)
        stream_sites = sorted({
            site
            for m in dual_moe_models
            for site in (parallel_specs.get(m, {}).get("axis_call_sites", {}).get("dual_stream_moe") or [])
        })
        fusion_id = "auto_fuse2d_moe_dual_stream_overlap"
        derived_fusions.append(
            {
                "id": fusion_id,
                "name": "Intra-GPU 2D Stream Overlap: MoE Shared + Routed Dual-Stream",
                "fusion_dim": "2d",
                "bucket": "fused_2d",
                "precision": "bf16",
                "track": "forward_0ulp",
                "l2_regime": "cold_l2",
                "small_m_latency": False,
                "bench_op": "",
                "screen": "stream_overlap",
                "priority": "P1",
                "source_ops": sorted(set(moe_ids[:2])),
                "files": sorted(set(stream_sites)) or ["src/invariant_kernel/integrations/vllm/moe_streams.py"],
                "models": dual_moe_models,
                "fan_in": len(dual_moe_models),
                "evidence": "parallel_spec_caller_grounded",
                "rationale": f"Single-GPU dual CUDA stream overlap in {', '.join(stream_sites[:2])} (2D SM scheduling, not cross-GPU 3D comm)",
                "status": "candidate",
            }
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


def build_dependency_plan(
    repo_root: Path | str,
    *,
    package: str | None = None,
    topology_path: Path | str | None = None,
    gpu: str = "b200",
    gaps_path: Path | str | None = None,
    trace_path: Path | str | None = None,
) -> dict[str, Any]:
    """Build AST + declarative topology plan and ordered optimization candidates."""
    root = Path(repo_root).resolve()
    topo: dict[str, Any] = {}
    if topology_path:
        tp = Path(topology_path).resolve()
        if not tp.is_file():
            raise FileNotFoundError(f"Topology file not found: {tp}")
        topo = load_structured(tp) or {}

    pkg_dir, pkg_name = _detect_package_root(root, package or topo.get("package"))
    pkg_parent = pkg_dir.parent
    kernels_sub = str(topo.get("kernels_subdir", "kernels")).strip("/")
    kernels_dir = pkg_dir / kernels_sub
    kernels_prefix = f"{pkg_name}.{kernels_sub.replace('/', '.')}."

    shared_roots = set(topo.get("shared_kernel_dirs") or ["common", "gdn", "base", "fused_2d", "comm", "fused_3d", "utils"])
    skip_dirs = set(topo.get("skip_kernel_dirs") or ["utils"])

    # 1. Resolve model registry (from topology.yaml or auto-discovered from kernels/)
    raw_models = topo.get("models")
    models_map: dict[str, dict[str, Any]] = {}
    if isinstance(raw_models, list) and raw_models:
        for m in raw_models:
            mid = str(m["id"])
            aliases = list(m.get("aliases") or [mid])
            models_map[mid] = {
                "id": mid,
                "name": str(m.get("name") or mid),
                "aliases": aliases,
                "kernel_dir": m.get("kernel_dir") or mid,
                "shared_family_with": list(m.get("shared_family_with") or []),
            }
    else:
        models_map = _auto_discover_models(pkg_dir, kernels_dir, shared_roots, repo_root=root)
    model_aliases: dict[str, tuple[str, ...]] = {
        mid: tuple(str(a) for a in m["aliases"]) for mid, m in models_map.items()
    }
    model_ids = list(models_map.keys())

    # 2. Index every .py module in package & build forward/reverse AST graphs (model-preserving hub pruning)
    graph = _build_package_import_graph(
        root,
        pkg_dir,
        pkg_name,
        kernels_sub=kernels_sub,
        explicit_hubs_raw=list(topo.get("non_spreading_hubs") or []),
        model_aliases=model_aliases,
    )
    mod_to_rel: dict[str, str] = graph["mod_to_rel"]
    mod_is_init: dict[str, bool] = graph["mod_is_init"]
    known: set[str] = graph["known"]
    rev: dict[str, set[str]] = graph["rev"]
    hubs: set[str] = graph["hubs"]

    # 4. Identify shared kernel modules vs model-exclusive kernel modules
    def _kernel_rel(mname: str) -> str | None:
        if not mname.startswith(kernels_prefix):
            return None
        return mname[len(kernels_prefix) :].replace(".", "/")

    # Reverse-BFS from a set of seed kernel modules -> affected models (pruning hubs &
    # stopping cross-model leaks once a module belongs to a specific model)
    def _affected_models_for_modules(seed_mods: set[str]) -> list[str]:
        visited: set[str] = set(seed_mods)
        q: deque[str] = deque(seed_mods)
        hits: set[str] = set()
        while q:
            cur = q.popleft()
            cur_models = _infer_models_from_name(cur, model_aliases)
            for m in cur_models:
                hits.add(m)
            for caller in rev.get(cur, ()):
                if caller in visited or caller in hubs:
                    continue
                # Prevent model-specific files (e.g. glm5.modeling) from leaking out through
                # shared integration bridges (e.g. veomni.fp8_all_gather) into unrelated models.
                if cur_models:
                    caller_models = _infer_models_from_name(caller, model_aliases)
                    if not caller_models or not (set(caller_models) & set(cur_models)):
                        continue
                visited.add(caller)
                q.append(caller)
        # Propagate declared spec.py family sharing (e.g. model B reuses model A's kernel dir)
        extra: set[str] = set()
        for mid, minfo in models_map.items():
            for parent_m in minfo.get("shared_family_with", []):
                if parent_m in hits:
                    extra.add(mid)
        hits |= extra
        return [m for m in model_ids if m in hits]

    # 5. Load optional gap overrides (e.g. from benchmark reports)
    gap_overrides: dict[str, dict[str, Any]] = {}
    if isinstance(topo.get("gaps"), dict):
        gap_overrides.update(topo["gaps"])
    if gaps_path:
        gp = Path(gaps_path).resolve()
        if not gp.is_file():
            raise FileNotFoundError(f"Gaps file not found: {gp}")
        raw_g = load_structured(gp) or {}
        if isinstance(raw_g, dict):
            gap_overrides.update(raw_g.get("gaps", raw_g))

    # 6. Group shared kernel files into logical modules (from topology.yaml:shared_modules or auto by subdir/stem)
    custom_rules = topo.get("bucket_rules")
    declared_shared = topo.get("shared_modules") or []
    shared_entries: list[dict[str, Any]] = []
    claimed_mods: set[str] = set()

    if declared_shared:
        for sm in declared_shared:
            sid = str(sm["id"])
            pats = list(sm.get("patterns") or [])
            matched: set[str] = set()
            matched_files: list[str] = []
            for mname, rel in mod_to_rel.items():
                krel = _kernel_rel(mname)
                if krel is None:
                    continue
                if any(fnmatch.fnmatch(krel, p) or fnmatch.fnmatch(rel, p) for p in pats):
                    matched.add(mname)
                    matched_files.append(rel)
            claimed_mods |= matched
            ast_models = _affected_models_for_modules(matched)
            # Optional explicit extra_models when indirect dispatch crosses runtime registry
            explicit_models = [m for m in (sm.get("models") or []) if m in models_map]
            eff_models = [m for m in model_ids if m in (set(ast_models) | set(explicit_models))]
            bucket = str(sm.get("bucket") or _classify_relpath(pats[0] if pats else sid, custom_rules)[0])
            cat = str(sm.get("category") or _classify_relpath(pats[0] if pats else sid, custom_rules)[1])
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
    else:
        # Pure AST auto-grouping: skip private `_*` helpers, aggregate non-`common`
        # shared roots (e.g. `gdn`) at root level, and isolate 3D comm/fused_3d files.
        # AST-gate comm_3d: files with zero distributed comm (e.g. common/ep_tree.py) demote to fused_2d.
        grouped: dict[str, set[str]] = defaultdict(set)
        gkey_override_bucket: dict[str, tuple[str, str]] = {}
        for mname in sorted(known):
            krel = _kernel_rel(mname)
            if not krel or mod_is_init.get(mname):
                continue
            parts = krel.split("/")
            if parts[0] not in shared_roots or parts[0] in skip_dirs:
                continue
            if any(p.startswith("_") for p in parts):
                continue
            fbucket, fcat = _classify_relpath(krel, custom_rules)
            if fbucket == "utils":
                continue
            if fcat == "comm_3d" and not _file_uses_distributed_comm(root / mod_to_rel[mname]):
                fbucket, fcat = "fused_2d", "onchip_coupled"
                gkey_override_bucket[krel] = (fbucket, fcat)
            if fcat == "comm_3d" or fbucket == "fused_2d":
                gkey = krel
            elif parts[0] != "common":
                gkey = parts[0]
            elif len(parts) >= 3 and parts[1] == "fp8":
                # Separate precision conversion primitives from FP8 linear (TP) and FP8 MoE (EP)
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
            ast_models = _affected_models_for_modules(mods)
            bucket, cat = gkey_override_bucket.get(gkey) or _classify_relpath(gkey, custom_rules)
            if bucket == "utils":
                continue
            sid = re.sub(r"[^a-zA-Z0-9_]+", "_", gkey).strip("_").lower()
            gap_info = gap_overrides.get(sid) or {}
            is_quant_convert = sid == "common_fp8_quant"
            prio = str(gap_info.get("priority") or ("P1" if is_quant_convert else ("P0" if len(ast_models) >= max(2, len(model_ids) // 2) else "P1"))).upper()
            default_note = (
                "Precision converter: lock 0-ULP scale first; prefer fusing into adjacent 2D/3D ops rather than standalone tuning unless >1% hotspot in trace"
                if is_quant_convert
                else ""
            )
            shared_entries.append(
                {
                    "id": sid,
                    "name": gkey,
                    "layer": "shared_base",
                    "bucket": bucket,
                    "base_class": "precision_convert" if is_quant_convert else "shared",
                    "category": cat,
                    "precision": "fp8" if "fp8" in sid else "bf16",
                    "track": "forward_0ulp",
                    "priority": prio,
                    "fan_in": len(ast_models),
                    "ast_models": ast_models,
                    "models": ast_models,
                    "files": sorted(mod_to_rel[m] for m in mods),
                    "gap_note": str(gap_info.get("note") or default_note),
                    "status": str(gap_info.get("status") or "candidate"),
                }
            )

    # 7. Discover Layer-2 model-exclusive kernels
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
                    if (krel := _kernel_rel(mname)) is not None
                    and any(fnmatch.fnmatch(krel, p) or fnmatch.fnmatch(rel, p) for p in pats)
                }
            )
            owners = [m for m in (ex.get("models") or []) if m in models_map]
            gap_info = gap_overrides.get(eid) or {}
            prio = str(gap_info.get("priority") or ex.get("priority") or "P1").upper()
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
                    "priority": prio,
                    "fan_in": len(owners),
                    "models": owners,
                    "files": matched_files,
                    "gap_note": str(gap_info.get("note") or ex.get("gap_note") or ""),
                    "status": str(gap_info.get("status") or ex.get("status") or "candidate"),
                }
            )
    else:
        # Deduplicate shared kernel_dirs (e.g. qwen4 shares qwen38), split multi-subdir models
        # by 1st-level sub-op, and promote existing model-exclusive fused 2D files into fused_2d.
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
                    if str(oi.get("kernel_dir") or m) == kdir
                    or mid in (oi.get("shared_family_with") or [])
                }
            )
            # Group by 1st-level subdir under kernels/<kdir>/
            sub_groups: dict[str, list[str]] = defaultdict(list)
            for rel in m_files:
                sub_rel = rel.split(f"/kernels/{kdir}/", 1)[-1]
                sparts = sub_rel.split("/")
                grp = sparts[0] if len(sparts) > 1 else "_root"
                sub_groups[grp].append(rel)
            has_subdirs = any(g != "_root" for g in sub_groups)

            for grp, gfiles in sorted(sub_groups.items()):
                base_files: list[str] = []
                fused_files: list[str] = []
                for rel in gfiles:
                    stem = Path(rel).stem
                    is_f2 = bool(_EXISTING_2D_FUSED_RE.search(stem)) and not bool(_NON_FUSED_HELPER_RE.search(stem))
                    if is_f2:
                        fused_files.append(rel)
                    else:
                        base_files.append(rel)
                suffix = "" if (grp == "_root" and not has_subdirs) else (f"_{grp}" if grp != "_root" else "_core")
                base_eid = f"excl_{kdir}{suffix}"
                if base_files:
                    gap_info = gap_overrides.get(base_eid) or {}
                    exclusive_entries.append(
                        {
                            "id": base_eid,
                            "name": f"{minfo['name']} exclusive{f' ({grp})' if suffix else ''} kernels",
                            "layer": "model_exclusive",
                            "bucket": "models",
                            "layer_stage": "base_2d",
                            "base_class": "model_exclusive",
                            "category": "onchip_coupled",
                            "track": "forward_0ulp",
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
                            "track": "forward_0ulp",
                            "priority": str(gap_info.get("priority") or "P1").upper(),
                            "fan_in": len(owners),
                            "models": owners,
                            "files": fused_files,
                            "gap_note": str(gap_info.get("note") or ""),
                            "status": str(gap_info.get("status") or "candidate"),
                        }
                    )

    # 8. Declarative 2D->3D coupling edges & fusion candidates
    couplings_2d_to_3d: list[dict[str, Any]] = []
    for c in topo.get("couplings_2d_to_3d") or []:
        couplings_2d_to_3d.append(
            {
                "from_2d": str(c["from_2d"]),
                "to_3d": str(c["to_3d"]),
                "reason": str(c.get("reason") or "2D->3D SM/TPC or pipeline coupling recheck"),
                "models": [m for m in (c.get("models") or []) if m in models_map],
            }
        )

    # Index discovered files & categories by id so 3D fusion targets NEVER own 2D base files
    files_by_id: dict[str, list[str]] = {}
    cat_by_id: dict[str, str] = {}
    for entry in shared_entries + exclusive_entries:
        eid_k = str(entry["id"])
        files_by_id[eid_k] = list(entry.get("files") or [])
        cat_by_id[eid_k] = str(entry.get("category") or "single_2d")

    fusion_candidates: list[dict[str, Any]] = []
    for fc in topo.get("fusion_candidates") or []:
        fid = str(fc["id"])
        fdim = str(fc.get("fusion_dim") or "2d")
        gap_info = gap_overrides.get(fid) or {}
        f_models = [m for m in (fc.get("models") or []) if m in models_map]
        src_ops = list(fc.get("source_ops") or [])
        if fdim == "3d":
            # Own ONLY 3D source_op files; route 2D source_op files via couplings_2d_to_3d
            inherited_files = sorted(
                {f for op_id in src_ops if cat_by_id.get(str(op_id)) == "comm_3d" for f in files_by_id.get(str(op_id), [])}
            )
            if not inherited_files:
                inherited_files = ["tools/kernel_benchmark_3d/runner.py"]
            for op_id in src_ops:
                if cat_by_id.get(str(op_id)) != "comm_3d" and str(op_id) in files_by_id:
                    couplings_2d_to_3d.append(
                        {
                            "from_2d": str(op_id),
                            "to_3d": fid,
                            "reason": f"Declared 3D fusion source_op coupling ({op_id} -> {fid})",
                            "models": f_models,
                        }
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

    # 8a. Layer 2 (existing fused inventory + 2-hop static forward() AST 2D fusion mining)
    #     & Layer 3 (caller-grounded parallelism -> 3D + FSDP2 + 2D->3D)
    existing_fused_kernels = discover_existing_fused_kernels(
        root,
        pkg_dir,
        models_map,
        graph,
        shared_roots=shared_roots,
    )
    static_fusion_mining = mine_static_fusion_candidates(
        root,
        pkg_dir,
        models_map,
        shared_entries=shared_entries,
        exclusive_entries=exclusive_entries,
        existing_fusions=fusion_candidates,
    )
    parallel_specs = _discover_model_parallel_specs(root, pkg_dir, models_map)
    # AST-ground veomni/fp8_all_gather.py models (including via veomni/_common.py's run_veomni_fp8_post_parallelize)
    fsdp_ag_mod = f"{pkg_name}.integrations.veomni.fp8_all_gather"
    fsdp_fp8_ag_models = _affected_models_for_modules({fsdp_ag_mod}) if fsdp_ag_mod in known else []
    if not fsdp_fp8_ag_models:
        veomni_dir = pkg_dir / "integrations" / "veomni"
        if veomni_dir.is_dir():
            ag_hits: set[str] = set()
            for vfp in _walk_py_files(veomni_dir):
                if vfp.name.startswith("_") or vfp.name == "fp8_all_gather.py":
                    continue
                vtxt = vfp.read_text(encoding="utf-8", errors="ignore")
                if re.search(r"(register_glm5_fp8_all_gather|run_veomni_fp8_post_parallelize|fp8_all_gather)", vtxt):
                    ag_hits.update(_infer_models_from_name(vfp.stem, model_aliases))
            fsdp_fp8_ag_models = [m for m in model_ids if m in ag_hits]
    auto_3d_fusions, auto_3d_couplings = derive_parallel_3d_candidates(
        parallel_specs,
        shared_entries,
        exclusive_entries=exclusive_entries,
        fsdp_fp8_ag_models=fsdp_fp8_ag_models,
        repo_root=root,
        pkg_dir=pkg_dir,
    )

    # Zero-topology mode auto-populates fusion_candidates and couplings_2d_to_3d;
    # when topology.toml IS passed, keep declared entries authoritative and only
    # add newly discovered CP/SP/FSDP/Dual-Stream axes not already represented.
    zero_topology_mode = not bool(topology_path)
    existing_fids = {str(fc["id"]) for fc in fusion_candidates}
    existing_cp_keys = {(str(c["from_2d"]), str(c["to_3d"])) for c in couplings_2d_to_3d}

    if zero_topology_mode:
        for sc in static_fusion_mining.get("candidates", []):
            if sc["id"] not in existing_fids:
                fusion_candidates.append(sc)
                existing_fids.add(sc["id"])
        for c3 in auto_3d_fusions:
            if c3["id"] not in existing_fids:
                fusion_candidates.append(c3)
                existing_fids.add(c3["id"])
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

    # 8b. Optional real profiler trace fusion mining (merges newly mined adjacent pairs)
    trace_mining: dict[str, Any] | None = None
    if trace_path:
        trace_mining = mine_trace_fusion_candidates(trace_path)
        for mc in trace_mining.get("candidates", []):
            if mc["id"] not in existing_fids:
                if not mc.get("files"):
                    mc["files"] = [str(trace_mining["trace_path"])]
                fusion_candidates.append(mc)
                existing_fids.add(mc["id"])

    # 9. Build ordered candidate queue (exclude utils / small_ref / cleared)
    def _is_tunable(entry: dict[str, Any]) -> bool:
        return entry.get("status") not in ("skip", "cleared", "done") and entry.get("bucket") not in ("utils", "small_ref")

    coupled_2d_by_3d: dict[str, list[str]] = defaultdict(list)
    for cp in couplings_2d_to_3d:
        if cp.get("from_2d") and cp.get("to_3d"):
            coupled_2d_by_3d[str(cp["to_3d"])].append(str(cp["from_2d"]))

    # Attach shared vLLM 3D P2P/AllGather transport bridges to comm_dist_p2p so zero shared comm
    # implementations under integrations/vllm/ are orphaned from the optimization plan.
    shared_comm_bridges = [
        rel
        for rel in (
            f"src/{pkg_name}/integrations/vllm/symm_p2p.py",
            f"src/{pkg_name}/integrations/vllm/copy_all_gather.py",
        )
        if (root / rel).is_file()
    ]
    if shared_comm_bridges:
        p2p_entry = next(
            (e for e in shared_entries if "dist_p2p" in str(e.get("id") or "").lower()),
            None,
        )
        if p2p_entry is not None:
            p2p_entry["files"] = sorted(set(p2p_entry.get("files") or []) | set(shared_comm_bridges))

    all_tunable: list[dict[str, Any]] = []
    # Map common/<subdir> -> base_2d ids and direct AST forward imports so existing shared fused_2d
    # kernels (e.g. common/fp8/tp_tree_cute.py, common/fp8/small_m_cute.py) link to exact base_2d parents.
    base_2d_by_prefix: dict[str, set[str]] = defaultdict(set)
    base_2d_by_mod: dict[str, str] = {}
    rel_to_mod: dict[str, str] = graph["rel_to_mod"]
    fwd_graph: dict[str, set[str]] = graph["fwd"]
    for s in shared_entries:
        if _is_tunable(s) and s.get("category") != "comm_3d" and str(s.get("bucket") or "base") != "fused_2d":
            sid = str(s["id"])
            for rf in s.get("files") or []:
                m = re.search(r"/kernels/(common/[^/]+)/", rf)
                if m:
                    base_2d_by_prefix[m.group(1)].add(sid)
                if rf in rel_to_mod:
                    base_2d_by_mod[rel_to_mod[rf]] = sid

    for s in shared_entries:
        if _is_tunable(s):
            is3 = s.get("category") == "comm_3d"
            bkt = str(s.get("bucket") or "base")
            if is3:
                phase = 5 if bkt == "fused_3d" else 4
                stage = "fused_3d" if bkt == "fused_3d" else "base_3d"
            elif bkt == "fused_2d":
                phase = 3
                stage = "fused_2d"
            else:
                phase = 1
                stage = "base_2d"
            if stage == "fused_3d":
                deps = sorted(set(coupled_2d_by_3d.get(str(s["id"]), [])))
            elif stage == "fused_2d":
                parent_deps: set[str] = set()
                for rf in s.get("files") or []:
                    mod = rel_to_mod.get(rf)
                    if mod:
                        for imp in fwd_graph.get(mod, ()):
                            if imp in base_2d_by_mod:
                                parent_deps.add(base_2d_by_mod[imp])
                    # Also bind to role-matching sibling base_2d under common/fp8/ or common/<dir>/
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
            all_tunable.append(
                {**s, "phase": phase, "layer_stage": stage, "depends_targets": deps, "source_kind": "shared_base"}
            )
    for fc in fusion_candidates:
        if _is_tunable(fc):
            is3 = fc["fusion_dim"] == "3d"
            stage = "fused_3d" if is3 else "fused_2d"
            deps = sorted(set(str(x) for x in (fc.get("source_ops") or []) if str(x)) | set(coupled_2d_by_3d.get(str(fc["id"]), [])))
            all_tunable.append(
                {
                    "id": fc["id"],
                    "name": fc["name"],
                    "phase": 5 if is3 else 3,
                    "layer_stage": stage,
                    "depends_targets": deps,
                    "layer": "shared_base" if fc["fan_in"] >= 2 else "model_exclusive",
                    "bucket": fc["bucket"],
                    "base_class": "fusion_candidate",
                    "category": "comm_3d" if is3 else "onchip_coupled",
                    "precision": str(fc.get("precision") or "bf16").lower(),
                    "track": str(fc.get("track") or "forward_0ulp"),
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
                }
            )
    for ex in exclusive_entries:
        if _is_tunable(ex):
            st = str(ex.get("layer_stage") or ("fused_2d" if ex.get("bucket") == "fused_2d" else "base_2d"))
            ph = 3 if st == "fused_2d" else 2
            deps = list(ex.get("depends_targets") or []) if st == "fused_2d" else []
            all_tunable.append(
                {**ex, "phase": ph, "layer_stage": st, "depends_targets": deps, "source_kind": "model_exclusive"}
            )

    # Enforce strict 4-tier DAG monotonicity:
    #   base_2d || base_3d  ->  fused_2d (depends only on base_2d)  ->  fused_3d (depends on base_2d + fused_2d + base_3d)
    by_id = {str(x["id"]): x for x in all_tunable}
    fused_2d_entries = [x for x in all_tunable if x["layer_stage"] == "fused_2d"]
    base_3d_entries = [x for x in all_tunable if x["layer_stage"] == "base_3d"]
    for entry in all_tunable:
        st = entry["layer_stage"]
        raw_deps = [d for d in (entry.get("depends_targets") or []) if d in by_id and d != str(entry["id"])]
        if st in ("base_2d", "base_3d"):
            entry["depends_targets"] = []
        elif st == "fused_2d":
            entry["depends_targets"] = sorted(d for d in raw_deps if by_id[d]["layer_stage"] == "base_2d")
        else:
            # fused_3d depends on its same-axis base_3d + coupled base_2d + subset-matching fused_2d
            allowed = {d for d in raw_deps if by_id[d]["layer_stage"] in ("base_2d", "base_3d", "fused_2d")}
            e_axes = _target_axes(entry)
            for b3 in base_3d_entries:
                if _target_axes(b3) & e_axes:
                    allowed.add(str(b3["id"]))
            coupled_2d_set = {d for d in allowed if by_id[d]["layer_stage"] == "base_2d"}
            e_models = set(entry.get("models") or [])
            if coupled_2d_set:
                for f2 in fused_2d_entries:
                    f2_deps = {d for d in (f2.get("depends_targets") or []) if d in by_id}
                    f2_models = set(f2.get("models") or [])
                    if f2_deps and f2_deps.issubset(coupled_2d_set) and (not e_models or not f2_models or (e_models & f2_models)):
                        allowed.add(str(f2["id"]))
            entry["depends_targets"] = sorted(allowed)

    all_tunable.sort(
        key=lambda x: (
            int(x.get("phase", 1)),
            _PRIO_RANK.get(str(x.get("priority", "P1")), 1),
            -int(x.get("fan_in", 0)),
            str(x.get("id")),
        )
    )

    comm_boundary_map = _discover_comm_boundary_map(root, pkg_dir, pkg_name, model_aliases)
    coverage_audit = audit_kernel_coverage(root, pkg_dir, pkg_name, all_tunable, trace_mining, shared_roots=shared_roots)

    return {
        "schema_version": 1,
        "gpu": gpu,
        "repo_root": str(root),
        "package": pkg_name,
        "derivation_mode": "zero_topology_ast_parallel" if zero_topology_mode else "topology_plus_live_ast",
        "explicit_hubs": list(graph.get("explicit_hubs") or []),
        "stats": {
            "total_py_modules": len(known),
            "pruned_hubs": len(hubs),
            "models": len(model_ids),
            "shared_modules": len(shared_entries),
            "model_exclusive_groups": len(exclusive_entries),
            "couplings_2d_to_3d": len(couplings_2d_to_3d),
            "fusion_candidates": len(fusion_candidates),
            "existing_fused_kernels": len(existing_fused_kernels),
            "static_ast_2d_fusions": len(static_fusion_mining.get("candidates", [])),
            "parallel_derived_3d_fusions": sum(1 for c in auto_3d_fusions if c.get("fusion_dim") == "3d"),
            "tunable_candidates": len(all_tunable),
            "uncovered_kernels": len(coverage_audit["uncovered_kernel_files"]) + len(coverage_audit["uncovered_integration_kernels"]),
        },
        "models": [models_map[m] for m in model_ids],
        "parallel_specs": parallel_specs,
        "shared_modules": shared_entries,
        "model_exclusive": exclusive_entries,
        "existing_fused_kernels": existing_fused_kernels,
        "couplings_2d_to_3d": couplings_2d_to_3d,
        "comm_boundary_map": comm_boundary_map,
        "coverage_audit": coverage_audit,
        "fusion_candidates": fusion_candidates,
        "static_fusion_mining": static_fusion_mining,
        "trace_mining": trace_mining,
        "candidates_ordered": all_tunable,
    }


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


def _infer_comm_axis(call_name: str, rel: str) -> str:
    txt = f"{call_name} {rel}".lower()
    if any(k in txt for k in ("ep_hier", "hier_all2all", "hier_ep")):
        return "hier_ep"
    if any(k in txt for k in ("all_to_all", "all2all", "ep_all2all", "ep_tree")):
        return "ep"
    if any(k in txt for k in ("ring_attn", "context_parallel", "cp_")):
        return "cp"
    if any(k in txt for k in ("ple", "seq_parallel", "sp_")):
        return "sp"
    if any(k in txt for k in ("fp8_all_gather", "fsdp", "veomni")):
        return "fsdp2"
    if any(k in txt for k in ("all_reduce", "reduce_scatter", "tp_tree", "symm_p2p", "all_gather", "tp.py")):
        return "tp"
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
            seq: list[tuple[int, str, str | None, bool]] = []
            for stmt in fn.body:
                for node in ast.walk(stmt):
                    if not isinstance(node, ast.Call):
                        continue
                    cname = _call_target_name(node)
                    if not cname:
                        continue
                    is_comm = bool(_COMM_CALL_RE.search(cname))
                    op_fam = None if is_comm else _classify_call_op(cname)
                    if is_comm or op_fam:
                        seq.append((getattr(node, "lineno", 0), cname, op_fam, is_comm))
            for idx, (lineno, cname, _, is_comm) in enumerate(seq):
                if not is_comm:
                    continue
                pre = next((seq[j][2] for j in range(idx - 1, -1, -1) if seq[j][2]), None)
                post = next((seq[j][2] for j in range(idx + 1, len(seq)) if seq[j][2]), None)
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
    if any(k in key for k in ("ep_all2all", "ep_dispatch")):
        return {"ep"}
    if any(k in key for k in ("tp_tree", "tp_ar", "dist_p2p", "symm_p2p")):
        return {"tp"}
    return set()


def _target_matches_axis(entry: dict[str, Any], axes: set[str]) -> bool:
    norm = {"fsdp2" if a == "fsdp" else ("hier_ep" if a == "multinode_ep" else a) for a in axes}
    return bool(_target_axes(entry) & norm)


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
    selected: list[dict[str, Any]] = []
    boundary_2d_refs: list[str] = []
    impacted_files: list[str] = []
    warnings_list: list[str] = []
    rationale = ""

    if scope_norm == "arch":
        selected = [{**c, "trigger_action": "optimize_full"} for c in all_cands]
        rationale = "Trigger A (new architecture): full 4-tier DAG (base_2d || base_3d -> fused_2d -> fused_3d)"

    elif scope_norm == "model":
        req = {_normalize_model_id(m) for m in (models or []) if m.strip()}
        if not req:
            raise ValueError("--models is required when --scope model")

        # Determine active parallel axes for requested model(s) from plan parallel_specs
        pspecs = plan.get("parallel_specs") or {}
        req_active_axes: set[str] = set()
        for rm in req:
            sp = pspecs.get(rm) or {}
            act = sp.get("active_axes") or sp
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

        if not req_active_axes:
            warnings_list.append(
                f"No active parallel axes found in configs for {sorted(req)}; 3D targets blocked (fail-closed)."
            )

        # Stage 1 (Model -> Base): resolve all base_2d and active base_3d used by target model(s)
        base_2d_sel: list[dict[str, Any]] = []
        base_3d_sel: list[dict[str, Any]] = []
        for c in all_cands:
            st = c.get("layer_stage")
            if st not in ("base_2d", "base_3d"):
                continue
            c_models = {_normalize_model_id(m) for m in (c.get("models") or [])}
            if not (c_models & req):
                continue
            if st == "base_2d":
                act = "verify_new_shapes_only" if (int(c.get("phase", 1)) == 1 and int(c.get("fan_in", 0)) >= 2) else "optimize_new"
                base_2d_sel.append({**c, "trigger_action": act})
            else:
                if not (_target_axes(c) & req_active_axes):
                    continue
                base_3d_sel.append({**c, "trigger_action": "optimize_for_model_axes"})

        base_2d_ids = {str(c["id"]) for c in base_2d_sel}
        base_3d_ids = {str(c["id"]) for c in base_3d_sel}

        # Stage 2 (Base_2D -> climb Fused_2D): require base grounding + model evidence, then prune deps to subgraph
        fused_2d_sel: list[dict[str, Any]] = []
        for c in all_cands:
            if c.get("layer_stage") != "fused_2d":
                continue
            c_models = {_normalize_model_id(m) for m in (c.get("models") or [])}
            if not (c_models & req):
                continue
            deps = [d for d in (c.get("depends_targets") or []) if d in base_2d_ids]
            if (c.get("depends_targets") or []) and not deps:
                continue
            fused_2d_sel.append({**c, "depends_targets": deps, "trigger_action": "optimize_new"})
        fused_2d_ids = {str(c["id"]) for c in fused_2d_sel}

        # Stage 3 (Base_2D U Fused_2D U Base_3D -> climb Fused_3D): fail-closed on active axes + base grounding
        upstream_ids = base_2d_ids | base_3d_ids | fused_2d_ids
        fused_3d_sel: list[dict[str, Any]] = []
        for c in all_cands:
            if c.get("layer_stage") != "fused_3d":
                continue
            c_models = {_normalize_model_id(m) for m in (c.get("models") or [])}
            if not (c_models & req):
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

    elif scope_norm == "parallel":
        axes = {a.strip().lower() for a in (axis or []) if a.strip()}
        if not axes:
            raise ValueError("--axis is required when --scope parallel")
        req_models = {_normalize_model_id(m) for m in (models or []) if m.strip()}
        refs: set[str] = set()
        for c in all_cands:
            if c.get("layer_stage") not in ("base_3d", "fused_3d"):
                continue
            if not _target_matches_axis(c, axes):
                continue
            if req_models:
                c_models = {_normalize_model_id(m) for m in (c.get("models") or [])}
                if c_models and not (c_models & req_models):
                    continue
            selected.append({**c, "trigger_action": "optimize_parallel_axis"})
            for dep in c.get("depends_targets") or []:
                if dep in by_id and by_id[dep].get("layer_stage") in ("base_2d", "fused_2d"):
                    refs.add(dep)
        boundary_2d_refs = sorted(refs)
        rationale = f"Trigger C (new parallel axis {sorted(axes)}): only matching P4/P5 3D targets; unrelated 2D skipped, boundary 2D listed as read-only refs"

    else:  # diff (Trigger D)
        norm_changed = [f.replace("\\", "/").lstrip("./") for f in (changed_files or []) if f.strip()]
        if not norm_changed:
            raise ValueError("--changed-files is required when --scope diff")
        impacted_files = compute_live_impact_files(
            plan["repo_root"],
            norm_changed,
            package=plan.get("package"),
            explicit_hubs_raw=plan.get("explicit_hubs"),
        )
        imp_set = set(impacted_files)
        changed_set = set(norm_changed)
        # Only match transitive impacts on implementation files (kernels/ or concrete comm/stream bridges);
        # whole-model modeling.py callers only seed targets when modeling.py itself was directly edited.
        impl_imp_set = {
            f
            for f in imp_set
            if (f in changed_set)
            or ("/kernels/" in f)
            or (Path(f).stem in _SHARED_COMM_BRIDGE_STEMS)
            or f.endswith(("/moe_streams.py", "/ple.py"))
        }
        # Determine whether changed_files only touch 3D targets (so 3D edits never leak backward into 2D ops).
        direct_3d_only = False
        direct_hits = [
            c
            for c in all_cands
            if {str(f).replace("\\", "/").lstrip("./") for f in (c.get("files") or [])} & changed_set
        ]
        if direct_hits and all(c.get("layer_stage") in ("base_3d", "fused_3d") for c in direct_hits):
            direct_3d_only = True

        seed_ids: set[str] = set()
        for c in all_cands:
            c_files = {str(f).replace("\\", "/").lstrip("./") for f in (c.get("files") or [])}
            if c_files & impl_imp_set:
                st = c.get("layer_stage")
                # Never pull unrelated base_3d unless its own 3D file was directly modified
                if st == "base_3d" and not (c_files & changed_set):
                    continue
                # Pure 3D edits never flow backward into 2D targets via model wrapper imports
                if direct_3d_only and st in ("base_2d", "fused_2d"):
                    continue
                seed_ids.add(str(c["id"]))

        # Controlled 1-hop forward fallback when an integrations/ hook (e.g. vllm/qwen3_8/tp.py)
        # had no direct candidate match: seed only directly imported model-exclusive or comm_3d targets
        # (never exploding from modeling.py into unrelated shared common_* bases).
        if not seed_ids and any("/integrations/" in cf for cf in changed_set):
            try:
                pkg_dir, pkg_name = _detect_package_root(Path(plan["repo_root"]), plan.get("package"))
                g = _build_package_import_graph(Path(plan["repo_root"]), pkg_dir, pkg_name)
                rel_to_mod = g["rel_to_mod"]
                mod_to_rel = g["mod_to_rel"]
                fwd = g["fwd"]
                direct_imp_files: set[str] = set()
                for cf in changed_set:
                    mod = rel_to_mod.get(cf)
                    if not mod:
                        continue
                    for tgt in fwd.get(mod, ()):
                        if tgt in mod_to_rel:
                            direct_imp_files.add(mod_to_rel[tgt])
                if direct_imp_files:
                    for c in all_cands:
                        c_files = {str(f).replace("\\", "/").lstrip("./") for f in (c.get("files") or [])}
                        if (c_files & direct_imp_files) and (
                            c.get("source_kind") == "model_exclusive" or c.get("category") == "comm_3d"
                        ):
                            seed_ids.add(str(c["id"]))
            except FileNotFoundError:
                pass

        # Forward DAG cascade: base_2d -> fused_2d -> fused_3d via depends_targets
        rev_deps: dict[str, set[str]] = defaultdict(set)
        for c in all_cands:
            cid = str(c["id"])
            for dep in c.get("depends_targets") or []:
                rev_deps[str(dep)].add(cid)
        closure: set[str] = set(seed_ids)
        q: deque[str] = deque(seed_ids)
        while q:
            cur = q.popleft()
            for nxt in rev_deps.get(cur, ()):
                if nxt not in closure:
                    closure.add(nxt)
                    q.append(nxt)
        for c in all_cands:
            cid = str(c["id"])
            if cid in closure:
                act = "reopen_changed" if cid in seed_ids else "reopen_downstream_cascade"
                selected.append({**c, "trigger_action": act})
        rationale = f"Trigger D (diff {norm_changed}): Live AST impact + forward DAG cascade (base_2d -> fused_2d -> fused_3d)"

    sel_ids = [str(c["id"]) for c in selected]
    sel_set = set(sel_ids)
    skipped_ids = [str(c["id"]) for c in all_cands if str(c["id"]) not in sel_set]

    # Prune depends_targets strictly to sel_set across ALL non-arch scopes so state.select_next
    # never deadlocks on out-of-slice upstream targets; preserve stripped deps as read-only refs.
    ext_dep_refs: set[str] = set()
    if scope_norm != "arch":
        pruned_selected: list[dict[str, Any]] = []
        for c in selected:
            orig_deps = list(c.get("depends_targets") or [])
            in_deps = [d for d in orig_deps if d in sel_set]
            for d in orig_deps:
                if d not in sel_set:
                    ext_dep_refs.add(d)
            pruned_selected.append({**c, "depends_targets": in_deps})
        selected = pruned_selected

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
            "e2e_share": round(max(0.05, min(0.35, 0.05 * max(1, int(c.get("fan_in", 1))))), 3),
            "budget_accept_rounds": 6 if c.get("priority") == "P0" else 4,
            "depends_files": sorted(dep_files),
        }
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
