# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Layer 1: Live Python AST import graph, model auto-discovery, and impact closure."""
from __future__ import annotations

import ast
import fnmatch
import os
import re
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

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

DEFAULT_SHARED_ROOTS: frozenset[str] = frozenset({"common", "gdn", "base", "fused_2d", "comm", "fused_3d", "utils"})

GENERIC_OP_TOKENS: frozenset[str] = frozenset(
    {
        "kernel", "kernels", "fwd", "bwd", "forward", "backward", "sm100", "sm90",
        "cute", "triton", "torch", "cuda", "fused", "common", "ops", "core", "base",
        "gemm", "linear", "norm", "moe", "attn", "decode", "prefill", "quant",
        "tree", "role", "barrier", "bar", "foo", "test", "head", "vision", "model",
        "models", "shared", "auto", "fuse", "fuse2d", "fuse3d", "excl", "small",
        "utils", "direct", "cached", "pair",
    }
)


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

