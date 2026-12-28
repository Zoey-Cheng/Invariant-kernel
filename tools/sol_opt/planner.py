# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Topology-driven optimization candidate planner (``python -m tools.sol_opt plan``).

Combines live Python AST import analysis (with hub pruning so top-level barrel
``__init__.py`` or registry modules never collapse the graph into a clique) with
an optional thin declarative ``topology.toml`` (logical 2D->3D couplings,
fusion candidates, skip-list classes, and optional benchmark gaps) to derive:

1. Exact shared-base -> model fan-in dependency graph and matrix.
2. Layer-1 shared-base vs Layer-2 model-exclusive candidate ordering
   (priority -> layer -> fan-in descending, excluding ``small_ref`` and ``utils``).
3. 2D->3D coupling recheck edges and 2D/3D fusion candidate inventory.
4. Optional ``sol_opt.json`` v3 campaign skeleton (``--emit-config``).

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

from tools.sol_opt._io import load_structured

_SKIP_DIRS: frozenset[str] = frozenset(
    {"__pycache__", ".git", ".pytest_cache", ".venv", ".mypy_cache", ".ruff_cache", "build", "dist"}
)

_DEFAULT_BUCKETS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("utils", "skip", ("*arch*", "*aot_cache*", "*ptx_*", "*dummy*", "*degradation*", "*autotune*", "*checkpoint_frame*", "*utils/*")),
    ("fused_3d", "comm_3d", ("*tp_tree*", "*ep_all2all*", "*ep_hier*", "*fused_3d/*", "*comm_fused*")),
    ("comm", "comm_3d", ("*dist_p2p*", "*ep_tree*", "*rail_ib*", "*comm/*")),
    ("fused_2d", "onchip_coupled", ("*fa4*", "*gdn/*", "*logprob*", "*small_m*", "*vit_fa4*", "*fused_2d/*")),
    ("base", "single_2d", ("*linear*", "*rms_norm*", "*rope*", "*fp8/*", "*moe/*", "*swiglu*", "*routing*", "*base/*")),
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


def _auto_discover_models(kernels_dir: Path, shared_roots: set[str]) -> dict[str, dict[str, Any]]:
    models: dict[str, dict[str, Any]] = {}
    if not kernels_dir.is_dir():
        return models
    for d in sorted(kernels_dir.iterdir()):
        if d.is_dir() and not d.name.startswith((".", "_")) and d.name not in shared_roots:
            models[d.name] = {"id": d.name, "name": d.name, "aliases": [d.name]}
    return models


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
    return {
        "trace_path": str(tp),
        "total_gpu_us": round(total_gpu_us, 2),
        "events_parsed": len(gpu_events),
        "candidates": mined[:top_k],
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
        models_map = _auto_discover_models(kernels_dir, shared_roots)
    model_aliases: dict[str, tuple[str, ...]] = {
        mid: tuple(str(a) for a in m["aliases"]) for mid, m in models_map.items()
    }
    model_ids = list(models_map.keys())

    # 2. Index every .py module in package & build forward/reverse AST graphs
    py_files = _walk_py_files(pkg_dir)
    mod_to_rel: dict[str, str] = {}
    mod_is_init: dict[str, bool] = {}
    for fp in py_files:
        mname, is_init = _file_to_module(fp, pkg_parent)
        mod_to_rel[mname] = fp.relative_to(root).as_posix()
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

    # 3. Automatic + declared hub pruning:
    #    - Any barrel __init__.py at package/top-level or importing >=3 distinct subpackages
    #    - Any module explicitly listed in topology.yaml:non_spreading_hubs
    #    - Any non-kernel module with fan-in >=4 AND out-degree >=4 that mentions >=3 models
    explicit_hubs = {
        (h if h.startswith(pkg_name) else f"{pkg_name}.{h}")
        for h in (topo.get("non_spreading_hubs") or [])
    }
    auto_hubs: set[str] = {pkg_name, f"{pkg_name}.{kernels_sub.replace('/', '.')}"}
    for mname in known:
        if mod_is_init.get(mname) and mname.count(".") <= 2:
            auto_hubs.add(mname)
        elif not mname.startswith(kernels_prefix):
            if mod_is_init.get(mname) and len(fwd.get(mname, ())) >= 3:
                auto_hubs.add(mname)
            elif len(rev.get(mname, ())) >= 5 and len(fwd.get(mname, ())) >= 5:
                auto_hubs.add(mname)
    hubs = auto_hubs | explicit_hubs

    # 4. Identify shared kernel modules vs model-exclusive kernel modules
    def _kernel_rel(mname: str) -> str | None:
        if not mname.startswith(kernels_prefix):
            return None
        return mname[len(kernels_prefix) :].replace(".", "/")

    # Reverse-BFS from a set of seed kernel modules -> affected models (pruning hubs)
    def _affected_models_for_modules(seed_mods: set[str]) -> list[str]:
        visited: set[str] = set(seed_mods)
        q: deque[str] = deque(seed_mods)
        hits: set[str] = set()
        while q:
            cur = q.popleft()
            for m in _infer_models_from_name(cur, model_aliases):
                hits.add(m)
            for caller in rev.get(cur, ()):
                if caller in visited:
                    continue
                if caller in hubs:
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
        # Pure AST auto-grouping: group by <shared_root>/<sub_or_stem>
        grouped: dict[str, set[str]] = defaultdict(set)
        for mname in sorted(known):
            krel = _kernel_rel(mname)
            if not krel or mod_is_init.get(mname):
                continue
            parts = krel.split("/")
            if parts[0] not in shared_roots:
                continue
            if parts[0] in skip_dirs:
                continue
            gkey = "/".join(parts[:2]) if len(parts) >= 2 else parts[0]
            grouped[gkey].add(mname)
        for gkey, mods in sorted(grouped.items()):
            claimed_mods |= mods
            ast_models = _affected_models_for_modules(mods)
            bucket, cat = _classify_relpath(gkey, custom_rules)
            if bucket == "utils":
                continue
            sid = re.sub(r"[^a-zA-Z0-9_]+", "_", gkey).strip("_").lower()
            gap_info = gap_overrides.get(sid) or {}
            prio = str(gap_info.get("priority") or ("P0" if len(ast_models) >= max(2, len(model_ids) // 2) else "P1")).upper()
            shared_entries.append(
                {
                    "id": sid,
                    "name": gkey,
                    "layer": "shared_base",
                    "bucket": bucket,
                    "base_class": "shared",
                    "category": cat,
                    "track": "forward_0ulp",
                    "priority": prio,
                    "fan_in": len(ast_models),
                    "ast_models": ast_models,
                    "models": ast_models,
                    "files": sorted(mod_to_rel[m] for m in mods),
                    "gap_note": str(gap_info.get("note") or ""),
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
        for mid, minfo in models_map.items():
            kdir = str(minfo.get("kernel_dir") or mid)
            prefix = f"{kernels_prefix}{kdir}."
            m_files = sorted(
                rel
                for mname, rel in mod_to_rel.items()
                if mname.startswith(prefix) and not mod_is_init.get(mname) and mname not in claimed_mods
            )
            if not m_files:
                continue
            owners = [mid] + [
                other for other, oi in models_map.items() if mid in oi.get("shared_family_with", [])
            ]
            eid = f"excl_{mid}"
            gap_info = gap_overrides.get(eid) or {}
            exclusive_entries.append(
                {
                    "id": eid,
                    "name": f"{minfo['name']} exclusive kernels",
                    "layer": "model_exclusive",
                    "bucket": "models",
                    "base_class": "model_exclusive",
                    "category": "onchip_coupled",
                    "track": "forward_0ulp",
                    "priority": str(gap_info.get("priority") or "P1").upper(),
                    "fan_in": len(owners),
                    "models": owners,
                    "files": m_files,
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

    # Index discovered files by module/exclusive id so fusion candidates inherit real depends_files
    files_by_id: dict[str, list[str]] = {}
    for entry in shared_entries + exclusive_entries:
        files_by_id[str(entry["id"])] = list(entry.get("files") or [])

    fusion_candidates: list[dict[str, Any]] = []
    for fc in topo.get("fusion_candidates") or []:
        fid = str(fc["id"])
        gap_info = gap_overrides.get(fid) or {}
        f_models = [m for m in (fc.get("models") or []) if m in models_map]
        src_ops = list(fc.get("source_ops") or [])
        inherited_files = sorted({f for op_id in src_ops for f in files_by_id.get(str(op_id), [])})
        fusion_candidates.append(
            {
                "id": fid,
                "name": str(fc.get("name") or fid),
                "fusion_dim": str(fc.get("fusion_dim") or "2d"),
                "bucket": "fused_3d" if str(fc.get("fusion_dim") or "2d") == "3d" else "fused_2d",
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

    # 8b. Optional real profiler trace fusion mining (merges newly mined adjacent pairs)
    trace_mining: dict[str, Any] | None = None
    if trace_path:
        trace_mining = mine_trace_fusion_candidates(trace_path)
        existing_fids = {fc["id"] for fc in fusion_candidates}
        for mc in trace_mining.get("candidates", []):
            if mc["id"] not in existing_fids:
                fusion_candidates.append(mc)

    # 9. Build ordered candidate queue (exclude utils / small_ref / cleared)
    def _is_tunable(entry: dict[str, Any]) -> bool:
        return entry.get("status") not in ("skip", "cleared", "done") and entry.get("bucket") not in ("utils", "small_ref")

    coupled_2d_by_3d: dict[str, list[str]] = defaultdict(list)
    for cp in couplings_2d_to_3d:
        if cp.get("from_2d") and cp.get("to_3d"):
            coupled_2d_by_3d[str(cp["to_3d"])].append(str(cp["from_2d"]))

    all_tunable: list[dict[str, Any]] = []
    for s in shared_entries:
        if _is_tunable(s):
            is3 = s.get("category") == "comm_3d"
            phase = 5 if (is3 and s.get("bucket") == "fused_3d") else (4 if is3 else 1)
            deps = sorted(set(coupled_2d_by_3d.get(str(s["id"]), [])))
            all_tunable.append({**s, "phase": phase, "depends_targets": deps, "source_kind": "shared_base"})
    for fc in fusion_candidates:
        if _is_tunable(fc):
            is3 = fc["fusion_dim"] == "3d"
            deps = sorted(set(str(x) for x in (fc.get("source_ops") or []) if str(x)) | set(coupled_2d_by_3d.get(str(fc["id"]), [])))
            all_tunable.append(
                {
                    "id": fc["id"],
                    "name": fc["name"],
                    "phase": 5 if is3 else 3,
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
            all_tunable.append({**ex, "phase": 2, "depends_targets": [], "source_kind": "model_exclusive"})

    tunable_ids = {str(x["id"]) for x in all_tunable}
    for entry in all_tunable:
        entry["depends_targets"] = [d for d in (entry.get("depends_targets") or []) if d in tunable_ids and d != str(entry["id"])]

    all_tunable.sort(
        key=lambda x: (
            int(x.get("phase", 1)),
            _PRIO_RANK.get(str(x.get("priority", "P1")), 1),
            -int(x.get("fan_in", 0)),
            str(x.get("id")),
        )
    )

    return {
        "schema_version": 1,
        "gpu": gpu,
        "repo_root": str(root),
        "package": pkg_name,
        "stats": {
            "total_py_modules": len(known),
            "pruned_hubs": len(hubs),
            "models": len(model_ids),
            "shared_modules": len(shared_entries),
            "model_exclusive_groups": len(exclusive_entries),
            "couplings_2d_to_3d": len(couplings_2d_to_3d),
            "fusion_candidates": len(fusion_candidates),
            "tunable_candidates": len(all_tunable),
        },
        "models": [models_map[m] for m in model_ids],
        "shared_modules": shared_entries,
        "model_exclusive": exclusive_entries,
        "couplings_2d_to_3d": couplings_2d_to_3d,
        "fusion_candidates": fusion_candidates,
        "trace_mining": trace_mining,
        "candidates_ordered": all_tunable,
    }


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
                "cmd": "python -m tools.kernel_benchmark.campaign --help",
                "required_for_s3": bool(targets_2d),
            },
            "L2_OP_3D": {
                "cmd": f"python -m tools.bench_comm_3d --op {first_3d_op} --gpu {gpu} --validate-only",
                "required_for_s3": bool(targets_3d),
            },
        },
    }
    return json.dumps(doc, indent=2) + "\n"


emit_kso_yaml_from_plan = emit_config_from_plan
