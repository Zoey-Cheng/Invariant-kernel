# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Real-data manifest verification, paired CI, L0-L4 gate runner, and red-line auditor."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import subprocess
import time
from typing import Any

from tools._common import sha256_file
from tools.kernel_sol_opt.config import get_window, resolve_cfg_path

_SYNTHETIC_RE = re.compile(r"(synthetic|dummy|randn|random_tensor|fake_data|\bmock\b)", re.IGNORECASE)
_SYNTHETIC_CODE_PATTERNS = (
    re.compile(r"\b(synthetic_data|fake_data|dummy_input)\b", re.IGNORECASE),
    re.compile(r"fallback.*randn|randn.*fallback", re.IGNORECASE),
)
_BENCH_RANDN_RE = re.compile(r"\btorch\.randn\s*\(")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
VALID_PROF_TOOLS = ("ncu", "nsys", "nsight")
_T_CRIT_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
    9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086, 25: 2.060, 30: 2.042, 40: 2.021, 60: 2.000, 120: 1.980,
}
NON_FUSIBLE_REASON_CODES = {
    "smem_tmem_reg_overflow", "global_cross_cta_barrier", "forward_0ulp_reduction_order",
    "fused_prototype_slower", "comm_dependency_serialization", "shared_base_reuse_boundary", "single_kernel_already_fused",
}
OVERLAP_MECHANISMS = {
    "warp_specialized_tma_mma", "multistage_async_cp", "pingpong_sfu_mma", "comm_compute_stream_overlap", "persistent_cta_pipeline",
}
FORBIDDEN_EVIDENCE_PHRASES = {"todo", "tbd", "placeholder", "n/a", "none", "null"}


def path_matches_rule(file_path: str, rule: str) -> bool:
    fp = [p for p in Path(file_path).as_posix().strip("/").split("/") if p and p != "."]
    rl = [p for p in Path(rule).as_posix().strip("/").split("/") if p and p != "."]
    return bool(fp and rl and len(rl) <= len(fp) and (fp[: len(rl)] == rl or fp[-len(rl) :] == rl))


def is_valid_audit_text(text: Any, min_len: int = 8) -> bool:
    s = str(text or "").strip()
    return len(s) >= min_len and s.lower() not in FORBIDDEN_EVIDENCE_PHRASES


def extract_profiler_evidence(item: dict[str, Any], strict: bool = True) -> tuple[bool, str, str, str | None]:
    """Fail-closed validation of local ncu/nsys profiler artifacts."""
    art = item.get("profiler_artifact")
    if not isinstance(art, dict) and item.get("artifact_path"):
        art = {"tool": item.get("tool") or item.get("profiler_tool") or "", "path": item.get("artifact_path"), "sha256": item.get("artifact_sha256") or item.get("sha256") or "", "summary": item.get("summary") or ""}
    if isinstance(art, dict):
        tool, path_s, sha = str(art.get("tool", "")).strip().lower(), str(art.get("path", "")).strip(), str(art.get("sha256", "")).strip()
        if any(k in tool for k in VALID_PROF_TOOLS) and "compute-sanitizer" not in tool:
            p = Path(path_s) if path_s else None
            if p and p.is_file():
                if p.stat().st_size <= 0:
                    return False, tool, f"empty profiler artifact (0 bytes): {path_s}", None
                if strict and p.suffix.lower() in (".csv", ".txt", ".log", ".json") and len(p.read_bytes()[:4096].decode("utf-8", errors="ignore").strip()) < 16:
                    return False, tool, f"profiler artifact content too short (<16 chars): {path_s}", None
                real_sha = sha256_file(p)
                if sha and real_sha.lower() != sha.lower():
                    return False, tool, f"artifact sha256 mismatch for {path_s}", None
                return True, tool, str(art.get("summary") or f"{tool} {p.name} sha={real_sha[:12]}"), real_sha
            if not strict and _SHA256_RE.match(sha) and path_s:
                return True, tool, str(art.get("summary") or f"{tool} {path_s} sha={sha[:12]}"), sha
        return False, tool or "none", "invalid or missing profiler_artifact", None
    if strict:
        return False, "none", "fail-closed mode requires profiler_artifact pointing to an existing local file", None
    tool, ev = str(item.get("profiler_tool", "")).strip().lower(), str(item.get("profiler_evidence") or "").strip()
    if "compute-sanitizer" in (tool + ev.lower()):
        return False, "compute-sanitizer", "compute-sanitizer is not a performance profiler", None
    return any(k in (tool + " " + ev.lower()) for k in VALID_PROF_TOOLS) and len(ev) >= 16, (tool or "ncu/nsys"), ev, None


def _t_critical_95(df: int) -> float:
    if df <= 0 or df > 120:
        return 1.96
    if df in _T_CRIT_95:
        return _T_CRIT_95[df]
    keys = sorted(_T_CRIT_95)
    for lo, hi in zip(keys, keys[1:]):
        if lo < df < hi:
            return _T_CRIT_95[lo] + (_T_CRIT_95[hi] - _T_CRIT_95[lo]) * (df - lo) / (hi - lo)
    return 1.96


def compute_paired_ci(base_samples_us: list[float], cand_samples_us: list[float]) -> dict[str, float]:
    """Paired 95% Student-t CI on log speedup ratios (ratio = base / cand > 1 means faster)."""
    n = min(len(base_samples_us), len(cand_samples_us))
    if n < 2:
        r = (float(base_samples_us[0]) if base_samples_us else 1.0) / max(float(cand_samples_us[0]) if cand_samples_us else 1.0, 1e-9)
        return {"speedup": r, "ci_lo": r, "ci_hi": r, "n_pairs": float(n)}
    logs = [math.log(max(float(b), 1e-9) / max(float(c), 1e-9)) for b, c in zip(base_samples_us[:n], cand_samples_us[:n])]
    mean_l = sum(logs) / n
    se_l = math.sqrt(sum((x - mean_l) ** 2 for x in logs) / ((n - 1) * n))
    tc = _t_critical_95(n - 1)
    return {"speedup": math.exp(mean_l), "ci_lo": math.exp(mean_l - tc * se_l), "ci_hi": math.exp(mean_l + tc * se_l), "n_pairs": float(n)}


def verify_real_data_manifest(manifest_path: Path | str, verify_files: bool = True) -> dict[str, Any]:
    """Fail-closed validation of real_data_manifest.json (disk existence + real SHA-256)."""
    p = Path(manifest_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Real-data manifest not found: {p}")
    raw = p.read_text(encoding="utf-8")
    if _SYNTHETIC_RE.search(raw):
        raise ValueError(f"Manifest {p} contains forbidden synthetic/mock data markers")
    doc = json.loads(raw)
    items = (doc.get("files") or doc.get("tensors") or doc.get("datasets")) if isinstance(doc, dict) else None
    if not isinstance(items, list) or not items:
        raise ValueError(f"Manifest {p} must include a non-empty 'files'/'tensors'/'datasets' list")
    verified = 0
    for idx, entry in enumerate(items):
        if not isinstance(entry, dict):
            raise ValueError(f"Manifest {p} entry[{idx}] must be an object")
        fpath_raw, sha, src = str(entry.get("path") or entry.get("uri") or "").strip(), str(entry.get("sha256") or "").strip(), str(entry.get("source") or "").strip()
        if not fpath_raw or not _SHA256_RE.match(sha):
            raise ValueError(f"Manifest {p} entry[{idx}] missing valid path or 64-hex sha256")
        if _SYNTHETIC_RE.search(f"{fpath_raw} {src}"):
            raise ValueError(f"Manifest {p} entry[{idx}] references synthetic/mock data")
        if verify_files:
            fp = Path(fpath_raw)
            fp = fp if fp.is_absolute() else (p.parent / fp).resolve()
            if not fp.is_file():
                raise FileNotFoundError(f"Manifest {p} entry[{idx}] file missing on disk: {fp}")
            if (actual := sha256_file(fp)).lower() != sha.lower():
                raise ValueError(f"Manifest {p} entry[{idx}] sha256 mismatch for {fp}: expected {sha[:12]}, got {actual[:12]}")
            verified += 1
    return {"path": str(p), "sha256": sha256_file(p), "entries": len(items), "verified_on_disk": verified}


def run_declared_gate(cfg: dict[str, Any], level: str, cwd: Path | str | None = None, dry_run: bool = False) -> dict[str, Any]:
    gates = cfg.get("gates", {})
    if level not in gates:
        raise KeyError(f"Gate level '{level}' not declared in sol_opt config (available: {list(gates)})")
    cmd = str(gates[level]["cmd"]).strip()
    manifest_info = None
    if (m_cfg := cfg.get("project", {}).get("real_data_manifest")) and level != "L0_STATIC":
        mpath = resolve_cfg_path(cfg, str(m_cfg))
        assert mpath is not None
        manifest_info = verify_real_data_manifest(mpath, verify_files=True)
    run_dir = Path(cwd).resolve() if cwd else Path(cfg.get("_base_dir", ".")).resolve()
    if dry_run:
        return {"level": level, "cmd": cmd, "cwd": str(run_dir), "dry_run": True, "manifest": manifest_info, "exit_code": 0, "passed": True}
    t0 = time.monotonic()
    proc = subprocess.run(cmd, shell=True, cwd=str(run_dir), capture_output=True, text=True)
    return {
        "level": level, "cmd": cmd, "cwd": str(run_dir), "dry_run": False, "manifest": manifest_info,
        "exit_code": int(proc.returncode), "passed": proc.returncode == 0, "duration_sec": round(time.monotonic() - t0, 3),
        "stdout_tail": "\n".join(proc.stdout.splitlines()[-20:]), "stderr_tail": "\n".join(proc.stderr.splitlines()[-20:]),
    }


def _git_changed_files(wt: Path, base_ref: str) -> tuple[list[str], str, Path]:
    if not wt.exists():
        return [], "NO_GIT", wt
    r_top = subprocess.run(["git", "-C", str(wt), "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    if r_top.returncode != 0 or not r_top.stdout.strip():
        return [], "NO_GIT", wt
    top = Path(r_top.stdout.strip()).resolve()
    r_head = subprocess.run(["git", "-C", str(top), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    head = r_head.stdout.strip() if r_head.returncode == 0 else "NO_GIT"
    changed: set[str] = set()
    r_st = subprocess.run(["git", "-C", str(top), "status", "--porcelain"], capture_output=True, text=True)
    if r_st.returncode == 0:
        changed.update(p for ln in r_st.stdout.splitlines() if len(ln) >= 4 and (p := ln[3:].strip().split(" -> ")[-1].strip()))
    if subprocess.run(["git", "-C", str(top), "rev-parse", "--verify", base_ref], capture_output=True, text=True).returncode == 0:
        r_diff = subprocess.run(["git", "-C", str(top), "diff", "--name-only", f"{base_ref}...HEAD"], capture_output=True, text=True)
        if r_diff.returncode == 0:
            changed.update(ln.strip() for ln in r_diff.stdout.splitlines() if ln.strip())
    return sorted(changed), head, top


def audit_window(cfg: dict[str, Any], window_tag: str | None = None, worktree_override: Path | str | None = None) -> dict[str, Any]:
    """Audit owned/forbidden files, env prefixes, anti-synthetic rules, and cross-window overlaps."""
    proj = cfg.get("project", {})
    default_ref, src_paths = str(proj.get("base_ref") or "main"), [str(x) for x in proj.get("source_paths") or ["src/"]]
    forbid_envs = [str(x) for x in proj.get("forbid_env_prefixes") or ()]
    windows = [get_window(cfg, window_tag)] if window_tag else list(cfg.get("windows", ()))
    cfg_file = Path(str(cfg.get("_config_path", ""))).resolve() if cfg.get("_config_path") else None
    runs_dir = resolve_cfg_path(cfg, cfg.get("paths", {}).get("runs_dir", "./sol_opt_runs"))
    results, all_viols = [], []

    for w in windows:
        tag, base_ref = str(w["tag"]), str(w.get("base_ref") or default_ref)
        wt = Path(worktree_override).resolve() if worktree_override else resolve_cfg_path(cfg, w.get("worktree"))
        wt = wt if (wt and wt.exists()) else Path(cfg.get("_base_dir", ".")).resolve()
        changed, head, wt = _git_changed_files(wt, base_ref)
        owned, forbidden, w_viols = [str(x) for x in w.get("owned_files") or ()], [str(x) for x in w.get("forbidden_files") or ()], []

        for cf in changed:
            if any(path_matches_rule(cf, fb) for fb in forbidden):
                up_ref = str(w.get("upstream_ref") or proj.get("upstream_ref") or "origin/main")
                in_base = subprocess.run(["git", "-C", str(wt), "cat-file", "-e", f"{base_ref}:{cf}"], capture_output=True).returncode == 0
                if not in_base and (wt / cf).is_file():
                    r_up = subprocess.run(["git", "-C", str(wt), "show", f"{up_ref}:{cf}"], capture_output=True)
                    if r_up.returncode == 0 and (wt / cf).read_bytes() == r_up.stdout:
                        continue
                w_viols.append({"window": tag, "rule": "forbidden_file", "file": cf, "detail": "Modified forbidden file"})
            elif owned and not any(path_matches_rule(cf, ow) for ow in owned) and any(path_matches_rule(cf, sp) for sp in src_paths):
                w_viols.append({"window": tag, "rule": "out_of_owned_scope", "file": cf, "detail": "Modified source outside owned_files"})

        scan_files: list[Path] = []
        if changed:
            for cf in changed:
                p = (wt / cf).resolve()
                if p.is_file() and p.suffix in (".py", ".cu", ".cuh", ".cpp", ".h", ".sh", ".yaml", ".yml") and not ((cfg_file and p == cfg_file) or (runs_dir and p.is_relative_to(runs_dir))):
                    scan_files.append(p)
        elif head == "NO_GIT":
            for sp in src_paths:
                rp = wt / sp
                scan_files.extend([rp] if rp.is_file() else ([p for p in sorted(rp.rglob("*")) if p.is_file() and p.suffix in (".py", ".cu", ".cuh", ".cpp", ".h")] if rp.is_dir() else []))

        for sf in scan_files:
            try:
                text = sf.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            rel = str(sf.relative_to(wt)) if sf.is_relative_to(wt) else str(sf)
            for pref in forbid_envs:
                if pref and re.search(rf"\b{re.escape(pref)}[A-Z0-9_]*", text):
                    w_viols.append({"window": tag, "rule": "forbidden_env_prefix", "file": rel, "detail": f"Contains forbidden prefix '{pref}'"})
            if not rel.startswith("tests/") and rel != "tools/kernel_sol_opt/step4_merge/gate.py":
                for pat in _SYNTHETIC_CODE_PATTERNS:
                    if pat.search(text):
                        w_viols.append({"window": tag, "rule": "synthetic_data_marker", "file": rel, "detail": f"Matched '{pat.pattern}'"})
            if ("bench" in rel.lower() or rel.startswith("tools/")) and not rel.startswith("tests/") and _BENCH_RANDN_RE.search(text) and "real_data_manifest" not in text and "load_real" not in text:
                w_viols.append({"window": tag, "rule": "synthetic_bench_randn", "file": rel, "detail": "Benchmark calls torch.randn() without real_data_manifest"})

        all_viols.extend(w_viols)
        results.append({"window": tag, "worktree": str(wt), "git_head": head, "changed_files": changed, "violations": w_viols, "clean": not w_viols})

    cross_conflicts: list[dict[str, Any]] = []
    if len(results) > 1:
        owners: dict[str, dict[str, str]] = {}
        for r in results:
            for cf in r["changed_files"]:
                if any(path_matches_rule(cf, sp) for sp in src_paths):
                    owners.setdefault(cf, {})[r["worktree"]] = r["window"]
        for cf, wm in sorted(owners.items()):
            if len(wm) > 1:
                uniq = sorted(set(wm.values()))
                v = {"window": ",".join(uniq), "rule": "cross_window_file_conflict", "file": cf, "detail": f"Source file modified concurrently across windows {uniq}"}
                cross_conflicts.append(v)
                if bool(proj.get("forbid_cross_window_overlap", False)):
                    all_viols.append(v)
    return {"passed": not all_viols, "violation_count": len(all_viols), "cross_window_conflicts": cross_conflicts, "windows": results}


def verify_fusion_audit(
    item: dict[str, Any], signoff_doc: dict[str, Any] | None, dead_ends: list[dict[str, Any]],
    strict: bool = True, known_target_ids: set[str] | None = None,
) -> tuple[bool, str, dict[str, Any]]:
    """Structural fail-closed audit proving non-fusibility + overlap profiler artifact before DONE_WALL."""
    doc: dict[str, Any] | None = None
    if ap := item.get("fusion_audit_path"):
        p = Path(str(ap))
        if not p.is_file():
            return False, f"fusion_audit_path not found: {ap}", {}
        try:
            loaded = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            return False, f"corrupt fusion_audit_path JSON: {exc}", {}
        doc = loaded if isinstance(loaded, dict) else None
    elif isinstance(item.get("fusion_audit"), dict):
        doc = dict(item["fusion_audit"])
    elif isinstance(signoff_doc, dict) and isinstance(signoff_doc.get("fusion_audit"), dict):
        doc = dict(signoff_doc["fusion_audit"])
    if not isinstance(doc, dict):
        return False, "missing fusion_audit", {}

    errs: list[str] = []
    if strict and signoff_doc is not None and not (isinstance(signoff_doc, dict) and (signoff_doc.get("fusion_audit_verified") is True or isinstance(signoff_doc.get("fusion_audit"), dict))):
        errs.append("judge_signoff must attest fusion_audit")
    reason_code = str(doc.get("non_fusible_reason_code") or "").strip().lower()
    if reason_code not in NON_FUSIBLE_REASON_CODES:
        errs.append(f"invalid non_fusible_reason_code='{reason_code}'")
    if not is_valid_audit_text(doc.get("non_fusible_evidence")):
        errs.append("missing non_fusible_evidence")
    proto_sha: str | None = None
    if reason_code == "fused_prototype_slower":
        part, phyp = doc.get("prototype_profiler_artifact"), str(doc.get("prototype_hypothesis_id") or "").strip()
        if isinstance(part, dict):
            ok, _, det, proto_sha = extract_profiler_evidence({"profiler_artifact": part}, strict=strict)
            if not ok:
                errs.append(f"prototype_profiler_artifact rejected: {det}")
        elif not any(str(de.get("hypothesis_id")) == phyp and bool(de.get("fused_prototype")) and float(de.get("gain_ub", 1.0)) <= 0.0 for de in dead_ends):
            errs.append("fused_prototype_slower requires prototype_profiler_artifact or fused_prototype dead_end")

    ov_mech = str(doc.get("overlap_mechanism") or "").strip().lower()
    if doc.get("overlap_attempted") is not True or ov_mech not in OVERLAP_MECHANISMS:
        errs.append(f"invalid overlap_attempted/overlap_mechanism='{ov_mech}'")
    ov_sha: str | None = None
    if isinstance(ov_art := doc.get("overlap_profiler_artifact"), dict):
        ok, _, det, ov_sha = extract_profiler_evidence({"profiler_artifact": ov_art}, strict=strict)
        if not ok:
            errs.append(f"overlap_profiler_artifact rejected: {det}")
    elif strict:
        errs.append("strict mode requires overlap_profiler_artifact")

    meta = {"non_fusible_reason_code": reason_code or None, "overlap_mechanism": ov_mech or None, "overlap_profiler_sha": ov_sha, "prototype_profiler_sha": proto_sha}
    return (not errs), ("verified" if not errs else "; ".join(errs)), meta
