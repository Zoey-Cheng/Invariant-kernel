# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared dynamic architecture reachability edges for static AST contract gates."""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterable
import re

ARCH_PROFILES_PKG = "invariant_kernel.kernels.common.arch_profiles"
_CONV_PREFIX_RE = re.compile(r"^_?(?:cute_)?sm\d+_(.+)$")
_CONV_SUFFIX_RE = re.compile(r"^(.+)_sm\d+$")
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
