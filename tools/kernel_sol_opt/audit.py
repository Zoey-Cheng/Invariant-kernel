# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Config-driven red-line auditor (`python -m tools.kernel_sol_opt audit`) with real non-zero exit enforcement [F1, R2-3]."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

from tools.kernel_sol_opt.config import get_window, resolve_cfg_path

_SYNTHETIC_PATTERNS = [
    re.compile(r"\b(synthetic_data|fake_data|dummy_input)\b", re.IGNORECASE),
    re.compile(r"fallback.*randn|randn.*fallback", re.IGNORECASE),
]
_BENCH_RANDN_RE = re.compile(r"\btorch\.randn\s*\(")


def path_matches_rule(file_path: str, rule: str) -> bool:
    """Segment-safe path matching via Path.parts (never substring endswith like norm.py vs rmsnorm.py [R2-3])."""
    fp_parts = [p for p in Path(file_path).as_posix().strip("/").split("/") if p and p != "."]
    rl_parts = [p for p in Path(rule).as_posix().strip("/").split("/") if p and p != "."]
    if not fp_parts or not rl_parts or len(rl_parts) > len(fp_parts):
        return False
    # Directory/prefix match from repo root OR exact trailing path-segment match
    if fp_parts[: len(rl_parts)] == rl_parts:
        return True
    if fp_parts[-len(rl_parts) :] == rl_parts:
        return True
    return False


def _git_changed_files(wt: Path, base_ref: str) -> tuple[list[str], str]:
    changed: set[str] = set()
    head = "NO_GIT"
    if not (wt / ".git").exists():
        return [], head
    r_head = subprocess.run(["git", "-C", str(wt), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    if r_head.returncode == 0:
        head = r_head.stdout.strip()
    # Uncommitted & untracked changes
    r_st = subprocess.run(["git", "-C", str(wt), "status", "--porcelain"], capture_output=True, text=True)
    if r_st.returncode == 0:
        for line in r_st.stdout.splitlines():
            if len(line) >= 4:
                path_part = line[3:].strip().split(" -> ")[-1].strip()
                if path_part:
                    changed.add(path_part)
    # Committed diff against base_ref if base_ref exists
    r_ref = subprocess.run(["git", "-C", str(wt), "rev-parse", "--verify", base_ref], capture_output=True, text=True)
    if r_ref.returncode == 0:
        r_diff = subprocess.run(
            ["git", "-C", str(wt), "diff", "--name-only", f"{base_ref}...HEAD"],
            capture_output=True,
            text=True,
        )
        if r_diff.returncode == 0:
            for line in r_diff.stdout.splitlines():
                if line.strip():
                    changed.add(line.strip())
    return sorted(changed), head


def audit_window(cfg: dict[str, Any], window_tag: str | None = None, worktree_override: Path | str | None = None) -> dict[str, Any]:
    """Audit one or all windows in sol_opt config; returns violations list and non-zero exit if any fail."""
    proj = cfg.get("project", {})
    default_base_ref = str(proj.get("base_ref") or "main")
    src_paths = [str(x) for x in proj.get("source_paths") or ["src/"]]
    forbid_envs = [str(x) for x in proj.get("forbid_env_prefixes") or []]
    windows = [get_window(cfg, window_tag)] if window_tag else list(cfg.get("windows", []))

    results = []
    all_violations: list[dict[str, str]] = []

    for w in windows:
        tag = str(w["tag"])
        base_ref = str(w.get("base_ref") or default_base_ref)
        wt = Path(worktree_override).resolve() if worktree_override else resolve_cfg_path(cfg, w.get("worktree"))
        if wt is None or not wt.exists():
            wt = Path(cfg.get("_base_dir", ".")).resolve()

        changed, head = _git_changed_files(wt, base_ref)
        is_git = head != "NO_GIT"
        owned = [str(x) for x in w.get("owned_files") or []]
        forbidden = [str(x) for x in w.get("forbidden_files") or []]
        w_violations: list[dict[str, str]] = []

        for cf in changed:
            if any(path_matches_rule(cf, fb) for fb in forbidden):
                # Exempt read-only upstream baseline restores absent in base_ref and byte-identical to upstream_ref.
                upstream_ref = str(w.get("upstream_ref") or proj.get("upstream_ref") or "origin/main")
                in_base = subprocess.run(["git", "-C", str(wt), "cat-file", "-e", f"{base_ref}:{cf}"], capture_output=True).returncode == 0
                if not in_base and (wt / cf).is_file():
                    r_up = subprocess.run(["git", "-C", str(wt), "show", f"{upstream_ref}:{cf}"], capture_output=True)
                    if r_up.returncode == 0 and (wt / cf).read_bytes() == r_up.stdout:
                        continue
                w_violations.append({"window": tag, "rule": "forbidden_file", "file": cf, "detail": "Modified forbidden file"})
            elif owned and not any(path_matches_rule(cf, ow) for ow in owned):
                # Only enforce owned_files on source_paths (allow runs/reports outside source_paths)
                if any(path_matches_rule(cf, sp) for sp in src_paths):
                    w_violations.append({"window": tag, "rule": "out_of_owned_scope", "file": cf, "detail": "Modified source outside owned_files"})

        # Scan changed source files (or all files under source_paths only when not a git checkout)
        cfg_file = Path(str(cfg.get("_config_path", ""))).resolve() if cfg.get("_config_path") else None
        runs_dir = resolve_cfg_path(cfg, cfg.get("paths", {}).get("runs_dir", "./sol_opt_runs"))
        scan_files: list[Path] = []
        if changed:
            for cf in changed:
                p = (wt / cf).resolve()
                if cfg_file and p == cfg_file:
                    continue
                if runs_dir and p.is_relative_to(runs_dir):
                    continue
                if p.is_file() and p.suffix in (".py", ".cu", ".cuh", ".cpp", ".h", ".sh", ".yaml", ".yml"):
                    scan_files.append(p)
        elif not is_git:
            for sp in src_paths:
                root = wt / sp
                if root.is_file():
                    scan_files.append(root)
                elif root.is_dir():
                    for p in sorted(root.rglob("*")):
                        if p.is_file() and p.suffix in (".py", ".cu", ".cuh", ".cpp", ".h"):
                            scan_files.append(p)

        for sf in scan_files:
            try:
                text = sf.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            rel = str(sf.relative_to(wt)) if sf.is_relative_to(wt) else str(sf)
            for pref in forbid_envs:
                if pref and re.search(rf"\b{re.escape(pref)}[A-Z0-9_]*", text):
                    w_violations.append({"window": tag, "rule": "forbidden_env_prefix", "file": rel, "detail": f"Contains forbidden prefix '{pref}'"})
            for pat in _SYNTHETIC_PATTERNS:
                if pat.search(text):
                    w_violations.append({"window": tag, "rule": "synthetic_data_marker", "file": rel, "detail": f"Matched '{pat.pattern}'"})
            if ("bench" in rel.lower() or rel.startswith("tools/")) and not rel.startswith("tests/") and _BENCH_RANDN_RE.search(text):
                if "real_data_manifest" not in text and "load_real" not in text:
                    w_violations.append(
                        {
                            "window": tag,
                            "rule": "synthetic_bench_randn",
                            "file": rel,
                            "detail": "Benchmark script calls torch.randn() without real_data_manifest provenance",
                        }
                    )

        all_violations.extend(w_violations)
        results.append(
            {
                "window": tag,
                "worktree": str(wt),
                "git_head": head,
                "changed_files": changed,
                "violations": w_violations,
                "clean": len(w_violations) == 0,
            }
        )

    # Cross-window actual changed-file conflict check (distinct worktrees only; hard violation if forbid_cross_window_overlap=true)
    cross_conflicts: list[dict[str, Any]] = []
    forbid_cross = bool(proj.get("forbid_cross_window_overlap", False))
    if len(results) > 1:
        file_owners: dict[str, dict[str, str]] = {}
        for r in results:
            for cf in r["changed_files"]:
                if any(path_matches_rule(cf, sp) for sp in src_paths):
                    file_owners.setdefault(cf, {})[r["worktree"]] = r["window"]
        for cf, wt_map in sorted(file_owners.items()):
            if len(wt_map) > 1:
                uniq = sorted(set(wt_map.values()))
                v = {
                    "window": ",".join(uniq),
                    "rule": "cross_window_file_conflict",
                    "file": cf,
                    "detail": f"Source file modified concurrently across windows {uniq}",
                }
                cross_conflicts.append(v)
                if forbid_cross:
                    all_violations.append(v)

    return {
        "passed": len(all_violations) == 0,
        "violation_count": len(all_violations),
        "cross_window_conflicts": cross_conflicts,
        "windows": results,
    }
