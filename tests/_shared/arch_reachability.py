# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared dynamic architecture reachability edges for static AST contract gates."""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterable
import re

ARCH_PROFILES_PKG = "invariant_kernel.kernels.common.arch_profiles"
_CONV_PREFIX_RE = re.compile(r"^sm\d+_(.+)$")
_CONV_SUFFIX_RE = re.compile(r"^(.+)_sm\d+$")
_LAZY_TARGET_RE = re.compile(r"^(invariant_kernel(?:\.[A-Za-z_][A-Za-z0-9_]*)+):[A-Za-z_][A-Za-z0-9_.]*$")


def _resolve_pkg_expr(node: ast.AST, caller_mod: str, is_pkg: bool) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name) and node.id == "__package__":
        return caller_mod if is_pkg else (caller_mod.rsplit(".", 1)[0] if "." in caller_mod else caller_mod)
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
        for val in node.values:
            if isinstance(val, ast.Constant) and isinstance(val.value, str):
                return val.value
        for val in node.values:
            resolved = _resolve_pkg_expr(val, caller_mod, is_pkg)
            if resolved:
                return resolved
    return None


def _extract_arch_ast_refs(source: str, caller_mod: str, is_pkg: bool) -> tuple[set[str], list[tuple[str, str]]]:
    """Single-pass AST extraction of lazy ``mod:attr`` targets and ``from_convention(pkg, op, ...)`` calls."""
    want_lazy = "invariant_kernel." in source and ":" in source
    want_conv = "from_convention" in source
    if not want_lazy and not want_conv:
        return set(), []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set(), []
    lazy_refs: set[str] = set()
    conv_specs: list[tuple[str, str]] = []
    for node in ast.walk(tree):
        if want_lazy and isinstance(node, ast.Constant) and isinstance(node.value, str):
            m = _LAZY_TARGET_RE.match(node.value)
            if m:
                lazy_refs.add(m.group(1))
        elif want_conv and isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute) and fn.attr == "from_convention":
                pkg_node = node.args[0] if len(node.args) >= 1 else None
                op_node = node.args[1] if len(node.args) >= 2 else None
                for kw in node.keywords:
                    if kw.arg == "package":
                        pkg_node = kw.value
                    elif kw.arg in ("op_name", "op"):
                        op_node = kw.value
                pkg = _resolve_pkg_expr(pkg_node, caller_mod, is_pkg) if pkg_node is not None else None
                op = op_node.value if isinstance(op_node, ast.Constant) and isinstance(op_node.value, str) else None
                if pkg and op:
                    conv_specs.append((pkg, op))
    return lazy_refs, conv_specs


def extract_lazy_arch_module_refs(source: str) -> set[str]:
    """Extract lazy ``'invariant_kernel.<mod>:<attr>'`` backend module targets from Python source."""
    return _extract_arch_ast_refs(source, "", False)[0]


def iter_dynamic_arch_edges(
    known_modules: Iterable[str],
    *,
    get_source: Callable[[str], str] | None = None,
    require_resolve_backend: bool = True,
) -> list[tuple[str, str]]:
    """Return ``(parent_mod, child_mod)`` edges for self-registered arch plugins and routed backends.

    Covers:
    1. ``arch_profiles`` -> ``arch_profiles.sm*`` (discovered via ``pkgutil.iter_modules``).
    2. ``ArchDispatcher.from_convention(pkg, op, ...)`` -> ``<pkg>.<op>_sm<XX>`` (and legacy ``<pkg>.sm<XX>_<op>``),
       even when the caller module name differs from ``op`` (e.g. ``dispatch.py`` or ``__init__.py``).
    3. Lazy ``'invariant_kernel.<mod>:<attr>'`` string targets referenced by ``ArchDispatcher``.
    """
    mod_set = set(known_modules)
    edge_set: set[tuple[str, str]] = set()
    pkg_children: dict[str, list[tuple[str, str]]] = {}
    for mod in mod_set:
        if "." in mod:
            pkg, leaf = mod.rsplit(".", 1)
            pkg_children.setdefault(pkg, []).append((leaf, mod))

    if ARCH_PROFILES_PKG in mod_set:
        prefix = f"{ARCH_PROFILES_PKG}.sm"
        for mod in sorted(mod_set):
            if mod.startswith(prefix):
                edge_set.add((ARCH_PROFILES_PKG, mod))

    if get_source is not None and require_resolve_backend:
        for mod in sorted(mod_set):
            src_text = get_source(mod)
            lazy_refs, conv_specs = _extract_arch_ast_refs(src_text, mod, mod in pkg_children)
            for lazy_mod in lazy_refs:
                if lazy_mod in mod_set and lazy_mod != mod:
                    edge_set.add((mod, lazy_mod))
            for pkg, op in conv_specs:
                for leaf, child_mod in pkg_children.get(pkg, ()):
                    if child_mod == mod:
                        continue
                    m = _CONV_SUFFIX_RE.match(leaf) or _CONV_PREFIX_RE.match(leaf)
                    if m and m.group(1) == op:
                        edge_set.add((mod, child_mod))
        return sorted(edge_set)

    for mod in sorted(mod_set):
        if get_source is not None:
            for lazy_mod in extract_lazy_arch_module_refs(get_source(mod)):
                if lazy_mod in mod_set and lazy_mod != mod:
                    edge_set.add((mod, lazy_mod))
        if "." not in mod:
            continue
        pkg, leaf = mod.rsplit(".", 1)
        match = _CONV_SUFFIX_RE.match(leaf) or _CONV_PREFIX_RE.match(leaf)
        if not match:
            continue
        parent_op = f"{pkg}.{match.group(1)}"
        if parent_op in mod_set and parent_op != mod:
            edge_set.add((parent_op, mod))

    return sorted(edge_set)
