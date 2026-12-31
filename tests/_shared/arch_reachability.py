# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared dynamic architecture reachability edges for static AST contract gates."""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterable
from pathlib import Path
import re

ARCH_PROFILES_PKG = "invariant_kernel.kernels.common.arch_profiles"
_CONV_PREFIX_RE = re.compile(r"^_?(?:cute_)?sm\d+_(.+)$")
_CONV_SUFFIX_RE = re.compile(r"^(.+)_sm\d+$")


def find_sm100_hardcodes_in_source(source: str, rel_path: str) -> list[str]:
    """Scan Python source for hardcoded ``sm_100a`` literals or ``(10, 0)`` capability compares."""
    tree = ast.parse(source, filename=rel_path)
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value == "sm_100a" or "--gpu-arch sm_100a" in node.value or "--gpu-arch=sm_100a" in node.value:
                hits.append(f"{rel_path}:{node.lineno}: hardcoded sm_100a")
        elif isinstance(node, ast.Compare):
            for side in (node.left, *node.comparators):
                if (
                    isinstance(side, ast.Tuple)
                    and len(side.elts) == 2
                    and all(isinstance(e, ast.Constant) for e in side.elts)
                    and (side.elts[0].value, side.elts[1].value) == (10, 0)
                ):
                    hits.append(f"{rel_path}:{node.lineno}: hardcoded (10, 0) capability compare")
    return hits


def find_sm100_hardcodes_in_paths(paths: tuple[Path, ...], *, rel_base: Path) -> list[str]:
    """Scan files or directories recursively for SM100-only hardcodes."""
    hits: list[str] = []
    for root in paths:
        py_files = [root] if root.is_file() else (sorted(root.rglob("*.py")) if root.is_dir() else [])
        for py in py_files:
            rel = py.relative_to(rel_base).as_posix()
            hits.extend(find_sm100_hardcodes_in_source(py.read_text(encoding="utf-8"), rel))
    return hits


def _is_sm103_call(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    fn = node.func
    return (isinstance(fn, ast.Name) and fn.id == "is_sm103") or (
        isinstance(fn, ast.Attribute) and fn.attr == "is_sm103"
    )


def _cond_is_sm103_true(test: ast.AST) -> bool:
    """Return True if ``test`` is ``is_sm103(...)`` or a conjunction containing ``is_sm103(...)``."""
    if _is_sm103_call(test):
        return True
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return any(_cond_is_sm103_true(v) for v in test.values)
    return False


def _cond_is_sm103_false(test: ast.AST) -> bool:
    """Return True if ``test`` is ``not is_sm103(...)`` (negative SM103 guard)."""
    return isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not) and _is_sm103_call(test.operand)


def _body_always_exits(stmts: list[ast.stmt]) -> bool:
    return any(isinstance(s, (ast.Return, ast.Raise)) for s in stmts)


def _expr_gets_bf16_gemm_nt(expr: ast.AST) -> bool:
    if isinstance(expr, ast.Attribute) and expr.attr == "bf16_gemm_nt":
        return True
    if isinstance(expr, ast.Call):
        fn = expr.func
        if isinstance(fn, ast.Name) and "bf16_gemm_nt" in fn.id:
            return True
        if isinstance(fn, ast.Attribute) and "bf16_gemm_nt" in fn.attr:
            return True
    return False


def _is_bf16_gemm_nt_call(call: ast.Call, bound_names: set[str]) -> bool:
    fn = call.func
    if isinstance(fn, ast.Attribute) and fn.attr == "bf16_gemm_nt":
        return True
    if isinstance(fn, ast.Name) and fn.id in bound_names:
        return True
    if isinstance(fn, ast.Call) and _expr_gets_bf16_gemm_nt(fn):
        return True
    return False


def _collect_sm100_only_dispatcher_targets(tree: ast.Module) -> set[str]:
    """Return function names exclusively bound to SM100 inside an ``ArchDispatcher`` that overrides SM103."""
    candidates: set[str] = set()
    sm103_targets: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        is_disp = (isinstance(fn, ast.Name) and fn.id == "ArchDispatcher") or (
            isinstance(fn, ast.Attribute) and fn.attr == "ArchDispatcher"
        )
        if not is_disp:
            continue
        by_sm_node: ast.Dict | None = None
        for kw in node.keywords:
            if kw.arg == "by_sm" and isinstance(kw.value, ast.Dict):
                by_sm_node = kw.value
                break
        if by_sm_node is None and len(node.args) >= 2 and isinstance(node.args[1], ast.Dict):
            by_sm_node = node.args[1]
        if by_sm_node is None:
            continue
        entries: dict[int, ast.AST] = {}
        for k, v in zip(by_sm_node.keys, by_sm_node.values):
            if isinstance(k, ast.Constant) and isinstance(k.value, int):
                entries[int(k.value)] = v
        t100 = entries.get(100)
        t103 = entries.get(103)
        fallback_node = next((kw.value for kw in node.keywords if kw.arg == "fallback"), None)
        if isinstance(t100, ast.Name) and t103 is not None:
            # Reject fallback escaping back to the SM100-only target on unsupported CUDA SMs.
            if isinstance(fallback_node, ast.Name) and fallback_node.id == t100.id:
                continue
            # Must override 103 with a different target (callable name or lazy ref string).
            if isinstance(t103, ast.Name):
                if t103.id == t100.id:
                    continue
                sm103_targets.add(t103.id)
            elif not (isinstance(t103, ast.Constant) and isinstance(t103.value, str) and ":" in t103.value):
                continue
            candidates.add(t100.id)

    candidates -= sm103_targets
    if not candidates:
        return set()
    # Reject any candidate that is called directly anywhere in the module (bypassing ArchDispatcher).
    directly_called: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in candidates:
                directly_called.add(node.func.id)
    return candidates - directly_called


def find_unguarded_bf16_gemm_nt_in_source(source: str, rel_path: str) -> list[str]:
    """Find calls to DeepGEMM ``bf16_gemm_nt`` not guarded away from SM103 via ``is_sm103`` or ``ArchDispatcher``."""
    tree = ast.parse(source, filename=rel_path)
    sm100_only_fns = _collect_sm100_only_dispatcher_targets(tree)
    hits: list[str] = []

    def _check_expr(expr: ast.AST | None, *, excluded: bool, bound_names: set[str]) -> None:
        if excluded or expr is None:
            return
        for sub in ast.walk(expr):
            if isinstance(sub, ast.Call) and _is_bf16_gemm_nt_call(sub, bound_names):
                hits.append(f"{rel_path}:{sub.lineno}: unguarded bf16_gemm_nt call")

    def _scan_stmts(stmts: list[ast.stmt], *, sm103_excluded: bool, bound_names: set[str]) -> None:
        excluded = sm103_excluded
        for stmt in stmts:
            if isinstance(stmt, ast.Assign) and _expr_gets_bf16_gemm_nt(stmt.value):
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        bound_names.add(tgt.id)
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None and _expr_gets_bf16_gemm_nt(stmt.value):
                if isinstance(stmt.target, ast.Name):
                    bound_names.add(stmt.target.id)

            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_excluded = stmt.name in sm100_only_fns
                _scan_stmts(stmt.body, sm103_excluded=fn_excluded, bound_names=set(bound_names))
                continue
            if isinstance(stmt, ast.ClassDef):
                _scan_stmts(stmt.body, sm103_excluded=False, bound_names=set(bound_names))
                continue
            if isinstance(stmt, ast.If):
                _check_expr(stmt.test, excluded=excluded, bound_names=bound_names)
                if _cond_is_sm103_true(stmt.test):
                    _scan_stmts(stmt.body, sm103_excluded=False, bound_names=bound_names)
                    # Only bare `is_sm103(...)` guarantees else / post-exit statements are non-SM103;
                    # conjunctions like `a and is_sm103(...)` can fall through when `a` is False on SM103.
                    is_bare_sm103 = _is_sm103_call(stmt.test)
                    else_excl = is_bare_sm103 or excluded
                    _scan_stmts(stmt.orelse, sm103_excluded=else_excl, bound_names=bound_names)
                    if is_bare_sm103 and _body_always_exits(stmt.body):
                        excluded = True
                elif _cond_is_sm103_false(stmt.test):
                    _scan_stmts(stmt.body, sm103_excluded=True, bound_names=bound_names)
                    _scan_stmts(stmt.orelse, sm103_excluded=excluded, bound_names=bound_names)
                else:
                    _scan_stmts(stmt.body, sm103_excluded=excluded, bound_names=bound_names)
                    _scan_stmts(stmt.orelse, sm103_excluded=excluded, bound_names=bound_names)
                continue
            if isinstance(stmt, (ast.With, ast.AsyncWith)):
                for item in stmt.items:
                    _check_expr(item.context_expr, excluded=excluded, bound_names=bound_names)
                _scan_stmts(stmt.body, sm103_excluded=excluded, bound_names=bound_names)
                continue
            if isinstance(stmt, (ast.For, ast.AsyncFor)):
                _check_expr(stmt.iter, excluded=excluded, bound_names=bound_names)
                _scan_stmts(stmt.body, sm103_excluded=excluded, bound_names=bound_names)
                _scan_stmts(stmt.orelse, sm103_excluded=excluded, bound_names=bound_names)
                continue
            if isinstance(stmt, ast.While):
                _check_expr(stmt.test, excluded=excluded, bound_names=bound_names)
                _scan_stmts(stmt.body, sm103_excluded=excluded, bound_names=bound_names)
                _scan_stmts(stmt.orelse, sm103_excluded=excluded, bound_names=bound_names)
                continue
            if isinstance(stmt, ast.Try):
                _scan_stmts(stmt.body, sm103_excluded=excluded, bound_names=bound_names)
                for h in stmt.handlers:
                    _scan_stmts(h.body, sm103_excluded=excluded, bound_names=bound_names)
                _scan_stmts(stmt.orelse, sm103_excluded=excluded, bound_names=bound_names)
                _scan_stmts(stmt.finalbody, sm103_excluded=excluded, bound_names=bound_names)
                continue

            _check_expr(stmt, excluded=excluded, bound_names=bound_names)

    _scan_stmts(tree.body, sm103_excluded=False, bound_names=set())
    return hits


def find_unguarded_bf16_gemm_nt_in_paths(paths: tuple[Path, ...], *, rel_base: Path) -> list[str]:
    """Scan files or directories recursively for unguarded ``bf16_gemm_nt`` calls."""
    hits: list[str] = []
    for root in paths:
        py_files = [root] if root.is_file() else (sorted(root.rglob("*.py")) if root.is_dir() else [])
        for py in py_files:
            rel = py.relative_to(rel_base).as_posix()
            hits.extend(find_unguarded_bf16_gemm_nt_in_source(py.read_text(encoding="utf-8"), rel))
    return hits


_LAZY_TARGET_RE = re.compile(r"^(invariant_kernel(?:\.[A-Za-z_][A-Za-z0-9_]*)+):[A-Za-z_][A-Za-z0-9_.]*$")


def extract_lazy_arch_module_refs(source: str) -> set[str]:
    """Extract lazy ``'invariant_kernel.<mod>:<attr>'`` backend module targets from Python source."""
    if "invariant_kernel." not in source or ":" not in source:
        return set()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    refs: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            m = _LAZY_TARGET_RE.match(node.value)
            if m:
                refs.add(m.group(1))
    return refs


def iter_dynamic_arch_edges(
    known_modules: Iterable[str],
    *,
    get_source: Callable[[str], str] | None = None,
    require_resolve_backend: bool = True,
) -> list[tuple[str, str]]:
    """Return ``(parent_mod, child_mod)`` edges for self-registered arch plugins and routed backends.

    Covers:
    1. ``arch_profiles`` -> ``arch_profiles.sm*`` (discovered via ``pkgutil.iter_modules``).
    2. ``<pkg>.<op>`` -> ``<pkg>.<op>_sm<XX>`` / legacy ``<pkg>.sm<XX>_<op>`` / ``cute_sm<XX>_<op>``
       (loaded via ``resolve_backend`` or ``ArchDispatcher``).
    3. Lazy ``'invariant_kernel.<mod>:<attr>'`` string targets referenced by ``ArchDispatcher``.
    """
    mod_set = set(known_modules)
    edge_set: set[tuple[str, str]] = set()

    if ARCH_PROFILES_PKG in mod_set:
        prefix = f"{ARCH_PROFILES_PKG}.sm"
        for mod in sorted(mod_set):
            if mod.startswith(prefix):
                edge_set.add((ARCH_PROFILES_PKG, mod))

    for mod in sorted(mod_set):
        if get_source is not None:
            src_text = get_source(mod)
            for lazy_mod in extract_lazy_arch_module_refs(src_text):
                if lazy_mod in mod_set and lazy_mod != mod:
                    edge_set.add((mod, lazy_mod))
        if "." not in mod:
            continue
        pkg, leaf = mod.rsplit(".", 1)
        match = _CONV_SUFFIX_RE.match(leaf) or _CONV_PREFIX_RE.match(leaf)
        if not match:
            continue
        parent_op = f"{pkg}.{match.group(1)}"
        if parent_op not in mod_set or parent_op == mod:
            continue
        if require_resolve_backend and get_source is not None:
            parent_src = get_source(parent_op)
            if "resolve_backend" not in parent_src and "ArchDispatcher" not in parent_src:
                continue
        edge_set.add((parent_op, mod))

    return sorted(edge_set)
