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
    ("fused_2d", "onchip_coupled", ("*tp_tree_cute*", "*small_m*", "*norm_rope*", "*gated_residual*", "*fused_2d/*")),
    ("fused_3d", "comm_3d", ("*tp_tree*", "*ep_all2all*", "*ep_hier*", "*fused_3d/*", "*comm_fused*")),
    ("comm", "comm_3d", ("*dist_p2p*", "*ep_tree*", "*rail_ib*", "*comm/*")),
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
_DIST_IMPORT_RE = re.compile(r"(torch\.distributed|\bdist_p2p\b|\bsymm_p2p\b|\bcopy_all_gather\b|\bnvshmem\b)", re.IGNORECASE)


def _walk_py_files(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    out: list[Path] = []
    stack: list[Path] = [root]
    while stack:
        try:
            with os.scandir(stack.pop()) as it:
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
        for base in (search_root, repo_root):
            if (base / package).is_dir():
                return base / package, package
        raise FileNotFoundError(f"Package directory '{package}' not found under {repo_root}")
    pkgs = [e for e in sorted(search_root.iterdir()) if e.is_dir() and not e.name.startswith((".", "_")) and (e / "__init__.py").is_file()]
    for e in pkgs:
        if (e / "kernels").is_dir():
            return e, e.name
    if pkgs:
        return pkgs[0], pkgs[0].name
    raise FileNotFoundError(f"Could not auto-detect Python package under {repo_root}; pass --package")


def _file_to_module(fp: Path, pkg_parent: Path) -> tuple[str, bool]:
    parts = list(fp.relative_to(pkg_parent).with_suffix("").parts)
    is_init = parts[-1] == "__init__"
    return ".".join(parts[:-1] if is_init else parts), is_init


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


def _extract_imports(source: str, *, pkg_prefix: str, current_module: str, is_init: bool, known: set[str]) -> set[str]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    pkg_parts = current_module.split(".") if is_init else current_module.split(".")[:-1]
    targets: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if res := _resolve_known(alias.name, pkg_prefix, known):
                    targets.add(res)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                up = node.level - 1
                prefix = pkg_parts[: len(pkg_parts) - up] if pkg_parts and up <= len(pkg_parts) else []
                base = ".".join((*prefix, node.module)) if node.module else ".".join(prefix)
            else:
                base = node.module or ""
            if not base or (base != pkg_prefix and not base.startswith(pkg_prefix + ".")):
                continue
            matched = [f"{base}.{a.name}" for a in node.names if a.name != "*" and f"{base}.{a.name}" in known]
            if matched:
                targets.update(matched)
            elif res := _resolve_known(base, pkg_prefix, known):
                targets.add(res)
        elif isinstance(node, ast.Call) and node.args:
            fn = node.func
            if ((isinstance(fn, ast.Attribute) and fn.attr == "import_module") or (isinstance(fn, ast.Name) and fn.id == "import_module")) and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                if res := _resolve_known(node.args[0].value, pkg_prefix, known):
                    targets.add(res)
    return targets


def _infer_models_from_name(text: str, model_aliases: dict[str, tuple[str, ...]]) -> list[str]:
    low = text.lower()
    return [
        mid for mid, aliases in model_aliases.items()
        if any(re.search(rf"(?<![a-z0-9]){re.escape(a.lower())}(?![a-z0-9])", low) for a in aliases)
    ]


def _classify_relpath(rel_kernel: str, custom_rules: list[dict[str, Any]] | None = None) -> tuple[str, str]:
    norm = rel_kernel.replace("\\", "/")
    for rule in custom_rules or ():
        if any(fnmatch.fnmatch(norm, p) for p in (rule.get("patterns") or ())):
            return str(rule.get("bucket", "base")), str(rule.get("category", "single_2d"))
    for bucket, cat, pats in _DEFAULT_BUCKETS:
        if any(fnmatch.fnmatch(norm, p) for p in pats):
            return bucket, cat
    return "base", "single_2d"


def _file_uses_distributed_comm(fp: Path) -> bool:
    if not fp.is_file():
        return True
    try:
        tree = ast.parse(fp.read_text(encoding="utf-8", errors="ignore"))
    except SyntaxError:
        return True
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(_DIST_IMPORT_RE.search(a.name) for a in node.names):
            return True
        if isinstance(node, ast.ImportFrom) and _DIST_IMPORT_RE.search(f"{node.module or ''} {' '.join(a.name for a in node.names)}"):
            return True
    return False


def _normalize_model_id(raw: str) -> str:
    s = re.sub(r"^qwen3_(\d+)$", r"qwen3\1", raw.strip().lower().replace("-", "_"))
    return "qwen4" if s.startswith("qwen4_") else s


def _auto_discover_models(pkg_dir: Path, kernels_dir: Path, shared_roots: set[str], repo_root: Path | None = None) -> dict[str, dict[str, Any]]:
    models: dict[str, dict[str, Any]] = {}

    def _reg(raw_name: str, *, kernel_dir: str | None = None) -> None:
        mid = _normalize_model_id(raw_name)
        entry = models.setdefault(mid, {"id": mid, "name": mid, "aliases": [], "kernel_dir": kernel_dir or mid, "shared_family_with": []})
        for alias in (mid, raw_name.lower(), "dsv41" if mid == "deepseek_v41" else ""):
            if alias and alias not in entry["aliases"]:
                entry["aliases"].append(alias)
        if kernel_dir and not (kernels_dir / str(entry["kernel_dir"])).is_dir():
            entry["kernel_dir"] = kernel_dir

    if kernels_dir.is_dir():
        for d in sorted(kernels_dir.iterdir()):
            if d.is_dir() and not d.name.startswith((".", "_")) and d.name not in shared_roots:
                _reg(d.name, kernel_dir=d.name)
    for sub in ("transformers", "vllm"):
        sdir = pkg_dir / "integrations" / sub
        if sdir.is_dir():
            for d in sorted(sdir.iterdir()):
                if d.is_dir() and not d.name.startswith((".", "_")) and d.name not in ("backends", "common", "utils"):
                    _reg(d.name)
    if repo_root and (rl_dir := repo_root / "configs" / "rl" / "models").is_dir():
        for fp in sorted(rl_dir.glob("*.yaml")):
            if not fp.name.startswith((".", "_")):
                _reg(fp.stem)
    for mid, info in models.items():
        if not (kernels_dir / str(info["kernel_dir"])).is_dir() and mid.startswith("qwen4") and "qwen38" in models:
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
    pkg_parent = pkg_dir.parent
    kernels_prefix = f"{pkg_name}.{kernels_sub.replace('/', '.')}."
    mod_to_rel: dict[str, str] = {}
    rel_to_mod: dict[str, str] = {}
    mod_is_init: dict[str, bool] = {}
    for fp in _walk_py_files(pkg_dir):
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
        for tgt in _extract_imports(src, pkg_prefix=pkg_name, current_module=mname, is_init=mod_is_init[mname], known=known):
            if tgt != mname:
                fwd[mname].add(tgt)
                rev[tgt].add(mname)

    explicit_hubs = {h if h.startswith(pkg_name) else f"{pkg_name}.{h}" for h in (explicit_hubs_raw or ())}
    aliases = model_aliases or {}
    never_prune = (".symm_p2p", ".fp8_all_gather", ".moe_streams", ".modeling")
    facade_pfx = (f"{pkg_name}.ops.", f"{pkg_name}.nn.")
    auto_hubs = {pkg_name, f"{pkg_name}.{kernels_sub.replace('/', '.')}"} | (
        {f"{pkg_name}.{s}" for s in ("ops", "nn", "transformers", "veomni", "vllm", "verl")} & known
    )
    for mname in known:
        if mname.startswith(facade_pfx) or (mod_is_init.get(mname) and mname.count(".") <= 2):
            auto_hubs.add(mname)
        elif not mname.startswith(kernels_prefix):
            if mod_is_init.get(mname) and len(fwd.get(mname, ())) >= 3:
                auto_hubs.add(mname)
            elif len(rev.get(mname, ())) >= 5 and len(fwd.get(mname, ())) >= 5:
                if not any(mname.endswith(s) for s in never_prune) and not (aliases and _infer_models_from_name(mname, aliases)):
                    auto_hubs.add(mname)
    return {
        "pkg_name": pkg_name,
        "kernels_prefix": kernels_prefix,
        "mod_to_rel": mod_to_rel,
        "rel_to_mod": rel_to_mod,
        "mod_is_init": mod_is_init,
        "known": known,
        "fwd": fwd,
        "rev": rev,
        "hubs": auto_hubs | explicit_hubs,
        "explicit_hubs": sorted(explicit_hubs),
    }


def affected_models_for_modules(
    seed_mods: set[str],
    graph: dict[str, Any],
    models_map: dict[str, dict[str, Any]],
    model_aliases: dict[str, tuple[str, ...]],
    *,
    extra_texts: tuple[str, ...] = (),
    strict_model_match: bool = True,
) -> list[str]:
    """Reverse-BFS from kernel modules to affected models with hub & cross-model leak pruning."""
    rev, hubs = graph["rev"], graph["hubs"]
    hits: set[str] = set()
    for t in extra_texts:
        hits.update(_infer_models_from_name(t, model_aliases))
    visited, q = set(seed_mods), deque(seed_mods)
    while q:
        cur = q.popleft()
        cur_m = _infer_models_from_name(cur, model_aliases)
        hits.update(cur_m)
        for caller in rev.get(cur, ()):
            if caller in visited or caller in hubs:
                continue
            if cur_m:
                caller_m = _infer_models_from_name(caller, model_aliases)
                if not caller_m or (strict_model_match and not (set(caller_m) & set(cur_m))):
                    continue
            visited.add(caller)
            q.append(caller)
    hits |= {mid for mid, info in models_map.items() if any(pm in hits for pm in info.get("shared_family_with", []))}
    return [m for m in models_map if m in hits]


def compute_unblocks_and_sort(entries: list[dict[str, Any]], *, skip_excluded: bool = False) -> None:
    """Compute transitive downstream unblocks_count and sort entries by critical-path order in-place."""
    rev_deps: dict[str, set[str]] = defaultdict(set)
    for e in entries:
        if skip_excluded and e.get("status") == "skip":
            continue
        cid = str(e["id"])
        for dep in e.get("depends_targets") or ():
            rev_deps[str(dep)].add(cid)
    for e in entries:
        vis: set[str] = set()
        q: deque[str] = deque(rev_deps.get(str(e["id"]), ()))
        while q:
            nxt = q.popleft()
            if nxt not in vis:
                vis.add(nxt)
                q.extend(rev_deps.get(nxt, ()))
        e["unblocks_count"] = len(vis)
    entries.sort(
        key=lambda x: (
            int(x.get("phase", 1)),
            -int(x.get("unblocks_count", 0)),
            -float(x.get("est_total_saved_us", 0.0) or 0.0),
            _PRIO_RANK.get(str(x.get("priority", "P1")), 1),
            -int(x.get("fan_in", 0)),
            str(x.get("id")),
        )
    )


def compute_live_impact_files(
    repo_root: Path | str,
    changed_files: list[str],
    *,
    package: str | None = None,
    explicit_hubs_raw: list[str] | None = None,
) -> list[str]:
    """Compute live reverse-import closure from ``changed_files`` on the current worktree AST."""
    if not changed_files:
        return []
    root = Path(repo_root).resolve()
    try:
        pkg_dir, pkg_name = _detect_package_root(root, package)
    except FileNotFoundError:
        return sorted({c.replace("\\", "/").lstrip("./") for c in changed_files if c})
    auto_models = _auto_discover_models(pkg_dir, pkg_dir / "kernels", set(DEFAULT_SHARED_ROOTS), repo_root=root)
    aliases = {mid: tuple(str(a) for a in m["aliases"]) for mid, m in auto_models.items()}
    graph = _build_package_import_graph(root, pkg_dir, pkg_name, explicit_hubs_raw=explicit_hubs_raw, model_aliases=aliases)
    rel_to_mod, mod_to_rel, fwd, rev, hubs = graph["rel_to_mod"], graph["mod_to_rel"], graph["fwd"], graph["rev"], graph["hubs"]
    norm_changed = [c.replace("\\", "/").lstrip("./") for c in changed_files if c]
    seeds: set[str] = set()
    for cf in norm_changed:
        if cf in rel_to_mod:
            seeds.add(rel_to_mod[cf])
        else:
            seeds.update(mod for rel, mod in rel_to_mod.items() if rel.endswith("/" + cf) or fnmatch.fnmatch(rel, cf))
    facade_pfx, kernel_pfx = (f"{pkg_name}.ops.", f"{pkg_name}.nn."), f"{pkg_name}.kernels."
    for mod in list(seeds):
        if mod.startswith(facade_pfx):
            seeds.update(tgt for tgt in fwd.get(mod, ()) if tgt.startswith(kernel_pfx))

    visited: set[tuple[str, bool]] = set()
    q: deque[tuple[str, bool]] = deque()
    for s in seeds:
        in_m = bool(_infer_models_from_name(s, aliases))
        visited.add((s, in_m))
        q.append((s, in_m))
    reached: set[str] = set(seeds)
    while q:
        cur, in_m = q.popleft()
        for caller in rev.get(cur, ()):
            if caller in hubs:
                continue
            caller_m = _infer_models_from_name(caller, aliases)
            if in_m and not caller_m:
                continue
            nxt = (caller, in_m or bool(caller_m))
            reached.add(caller)
            if nxt not in visited:
                visited.add(nxt)
                q.append(nxt)
    return sorted(set(norm_changed) | {mod_to_rel[m] for m in reached if m in mod_to_rel})
