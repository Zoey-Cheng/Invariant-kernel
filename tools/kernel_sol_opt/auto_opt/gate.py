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
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
    8: 2.306, 9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086,
    25: 2.060, 30: 2.042, 40: 2.021, 60: 2.000, 120: 1.980,
}


def path_matches_rule(file_path: str, rule: str) -> bool:
    """Segment-safe path matching via Path.parts (never substring endswith)."""
    fp_parts = [p for p in Path(file_path).as_posix().strip("/").split("/") if p and p != "."]
    rl_parts = [p for p in Path(rule).as_posix().strip("/").split("/") if p and p != "."]
    if not fp_parts or not rl_parts or len(rl_parts) > len(fp_parts):
        return False
    return fp_parts[: len(rl_parts)] == rl_parts or fp_parts[-len(rl_parts) :] == rl_parts


def extract_profiler_evidence(item: dict[str, Any], strict: bool = True) -> tuple[bool, str, str, str | None]:
    """Fail-closed validation of local ncu/nsys profiler artifacts."""
    art = item.get("profiler_artifact")
    if not isinstance(art, dict) and item.get("artifact_path"):
        art = {
            "tool": item.get("tool") or item.get("profiler_tool") or "",
            "path": item.get("artifact_path"),
            "sha256": item.get("artifact_sha256") or item.get("sha256") or "",
            "summary": item.get("summary") or "",
        }
    if isinstance(art, dict):
        tool = str(art.get("tool", "")).strip().lower()
        path_s = str(art.get("path", "")).strip()
        sha = str(art.get("sha256", "")).strip()
        if any(k in tool for k in VALID_PROF_TOOLS) and "compute-sanitizer" not in tool:
            p = Path(path_s) if path_s else None
            if p and p.is_file():
                if p.stat().st_size <= 0:
                    return False, tool, f"empty profiler artifact (0 bytes): {path_s}", None
                if strict and p.suffix.lower() in (".csv", ".txt", ".log", ".json"):
                    sample = p.read_bytes()[:4096].decode("utf-8", errors="ignore").strip()
                    if len(sample) < 16:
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

    tool = str(item.get("profiler_tool", "")).strip().lower()
    ev = str(item.get("profiler_evidence") or "").strip()
    if "compute-sanitizer" in tool or "compute-sanitizer" in ev.lower():
        return False, "compute-sanitizer", "compute-sanitizer is not a performance profiler", None
    ok = any(k in (tool + " " + ev.lower()) for k in VALID_PROF_TOOLS) and len(ev) >= 16
    return ok, (tool or "ncu/nsys"), ev, None


def _t_critical_95(df: int) -> float:
    if df <= 0:
        return 1.96
    if df in _T_CRIT_95:
        return _T_CRIT_95[df]
    keys = sorted(_T_CRIT_95)
    if df > keys[-1]:
        return 1.96
    for lo, hi in zip(keys, keys[1:]):
        if lo < df < hi:
            frac = (df - lo) / (hi - lo)
            return _T_CRIT_95[lo] * (1.0 - frac) + _T_CRIT_95[hi] * frac
    return 1.96


def compute_paired_ci(base_samples_us: list[float], cand_samples_us: list[float]) -> dict[str, float]:
    """Paired 95% Student-t CI on log speedup ratios (ratio = base / cand > 1 means faster)."""
    n = min(len(base_samples_us), len(cand_samples_us))
    if n < 2:
        b = float(base_samples_us[0]) if base_samples_us else 1.0
        c = float(cand_samples_us[0]) if cand_samples_us else 1.0
        r = b / max(c, 1e-9)
        return {"speedup": r, "ci_lo": r, "ci_hi": r, "n_pairs": float(n)}
    logs = [math.log(max(float(b), 1e-9) / max(float(c), 1e-9)) for b, c in zip(base_samples_us[:n], cand_samples_us[:n])]
    mean_l = sum(logs) / n
    var_l = sum((x - mean_l) ** 2 for x in logs) / (n - 1)
    se_l = math.sqrt(var_l / n)
    t_crit = _t_critical_95(n - 1)
    return {
        "speedup": math.exp(mean_l),
        "ci_lo": math.exp(mean_l - t_crit * se_l),
        "ci_hi": math.exp(mean_l + t_crit * se_l),
        "n_pairs": float(n),
    }


def verify_real_data_manifest(manifest_path: Path | str, verify_files: bool = True) -> dict[str, Any]:
    """Fail-closed validation of real_data_manifest.json (disk existence + real SHA-256)."""
    p = Path(manifest_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Real-data manifest not found: {p}")
    raw = p.read_text(encoding="utf-8")
    if _SYNTHETIC_RE.search(raw):
        raise ValueError(f"Manifest {p} contains forbidden synthetic/mock data markers")
    doc = json.loads(raw)
    if not isinstance(doc, dict):
        raise ValueError(f"Manifest {p} must be a JSON object")
    items = doc.get("files") or doc.get("tensors") or doc.get("datasets")
    if not isinstance(items, list) or not items:
        raise ValueError(f"Manifest {p} must include a non-empty 'files'/'tensors'/'datasets' list")

    verified = 0
    for idx, entry in enumerate(items):
        if not isinstance(entry, dict):
            raise ValueError(f"Manifest {p} entry[{idx}] must be an object")
        fpath_raw = str(entry.get("path") or entry.get("uri") or "").strip()
        sha = str(entry.get("sha256") or "").strip()
        src = str(entry.get("source") or "").strip()
        if not fpath_raw or not _SHA256_RE.match(sha):
            raise ValueError(f"Manifest {p} entry[{idx}] missing valid path or 64-hex sha256")
        if _SYNTHETIC_RE.search(f"{fpath_raw} {src}"):
            raise ValueError(f"Manifest {p} entry[{idx}] references synthetic/mock data")
        if verify_files:
            fp = Path(fpath_raw)
            if not fp.is_absolute():
                fp = (p.parent / fp).resolve()
            if not fp.is_file():
                raise FileNotFoundError(f"Manifest {p} entry[{idx}] file missing on disk: {fp}")
            actual_sha = sha256_file(fp)
            if actual_sha.lower() != sha.lower():
                raise ValueError(
                    f"Manifest {p} entry[{idx}] sha256 mismatch for {fp}: expected {sha[:12]}, got {actual_sha[:12]}"
                )
            verified += 1
    return {"path": str(p), "sha256": sha256_file(p), "entries": len(items), "verified_on_disk": verified}


def run_declared_gate(
    cfg: dict[str, Any],
    level: str,
    cwd: Path | str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Verify real_data_manifest (always fail-closed) and run gates[level].cmd."""
    gates = cfg.get("gates", {})
    if level not in gates:
        raise KeyError(f"Gate level '{level}' not declared in sol_opt config (available: {list(gates)})")
    cmd = str(gates[level]["cmd"]).strip()
    manifest_info = None
    manifest_cfg = cfg.get("project", {}).get("real_data_manifest")
    # L0_STATIC runs pure CPU static/contract checks; real_data_manifest is enforced fail-closed for L1+ gates.
    if manifest_cfg and level != "L0_STATIC":
        mpath = resolve_cfg_path(cfg, str(manifest_cfg))
        assert mpath is not None
        manifest_info = verify_real_data_manifest(mpath, verify_files=True)

    run_dir = Path(cwd).resolve() if cwd else Path(cfg.get("_base_dir", ".")).resolve()
    if dry_run:
        return {"level": level, "cmd": cmd, "cwd": str(run_dir), "dry_run": True, "manifest": manifest_info, "exit_code": 0, "passed": True}

    t0 = time.monotonic()
    proc = subprocess.run(cmd, shell=True, cwd=str(run_dir), capture_output=True, text=True)
    return {
        "level": level,
        "cmd": cmd,
        "cwd": str(run_dir),
        "dry_run": False,
        "manifest": manifest_info,
        "exit_code": int(proc.returncode),
        "passed": proc.returncode == 0,
        "duration_sec": round(time.monotonic() - t0, 3),
        "stdout_tail": "\n".join(proc.stdout.splitlines()[-20:]),
        "stderr_tail": "\n".join(proc.stderr.splitlines()[-20:]),
    }


def _git_changed_files(wt: Path, base_ref: str) -> tuple[list[str], str, Path]:
    changed: set[str] = set()
    head = "NO_GIT"
    if not wt.exists():
        return [], head, wt
    r_top = subprocess.run(["git", "-C", str(wt), "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    if r_top.returncode != 0 or not r_top.stdout.strip():
        return [], head, wt
    repo_top = Path(r_top.stdout.strip()).resolve()
    r_head = subprocess.run(["git", "-C", str(repo_top), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    if r_head.returncode == 0:
        head = r_head.stdout.strip()
    r_st = subprocess.run(["git", "-C", str(repo_top), "status", "--porcelain"], capture_output=True, text=True)
    if r_st.returncode == 0:
        for line in r_st.stdout.splitlines():
            if len(line) >= 4:
                path_part = line[3:].strip().split(" -> ")[-1].strip()
                if path_part:
                    changed.add(path_part)
    if subprocess.run(["git", "-C", str(repo_top), "rev-parse", "--verify", base_ref], capture_output=True, text=True).returncode == 0:
        r_diff = subprocess.run(["git", "-C", str(repo_top), "diff", "--name-only", f"{base_ref}...HEAD"], capture_output=True, text=True)
        if r_diff.returncode == 0:
            changed.update(line.strip() for line in r_diff.stdout.splitlines() if line.strip())
    return sorted(changed), head, repo_top


def audit_window(cfg: dict[str, Any], window_tag: str | None = None, worktree_override: Path | str | None = None) -> dict[str, Any]:
    """Audit owned/forbidden files, env prefixes, anti-synthetic rules, and cross-window overlaps."""
    proj = cfg.get("project", {})
    default_base_ref = str(proj.get("base_ref") or "main")
    src_paths = [str(x) for x in proj.get("source_paths") or ["src/"]]
    forbid_envs = [str(x) for x in proj.get("forbid_env_prefixes") or []]
    windows = [get_window(cfg, window_tag)] if window_tag else list(cfg.get("windows", []))

    results: list[dict[str, Any]] = []
    all_violations: list[dict[str, str]] = []

    for w in windows:
        tag = str(w["tag"])
        base_ref = str(w.get("base_ref") or default_base_ref)
        wt = Path(worktree_override).resolve() if worktree_override else resolve_cfg_path(cfg, w.get("worktree"))
        if wt is None or not wt.exists():
            wt = Path(cfg.get("_base_dir", ".")).resolve()

        changed, head, wt = _git_changed_files(wt, base_ref)
        owned = [str(x) for x in w.get("owned_files") or []]
        forbidden = [str(x) for x in w.get("forbidden_files") or []]
        w_violations: list[dict[str, str]] = []

        for cf in changed:
            if any(path_matches_rule(cf, fb) for fb in forbidden):
                upstream_ref = str(w.get("upstream_ref") or proj.get("upstream_ref") or "origin/main")
                in_base = subprocess.run(["git", "-C", str(wt), "cat-file", "-e", f"{base_ref}:{cf}"], capture_output=True).returncode == 0
                if not in_base and (wt / cf).is_file():
                    r_up = subprocess.run(["git", "-C", str(wt), "show", f"{upstream_ref}:{cf}"], capture_output=True)
                    if r_up.returncode == 0 and (wt / cf).read_bytes() == r_up.stdout:
                        continue
                w_violations.append({"window": tag, "rule": "forbidden_file", "file": cf, "detail": "Modified forbidden file"})
            elif owned and not any(path_matches_rule(cf, ow) for ow in owned) and any(path_matches_rule(cf, sp) for sp in src_paths):
                w_violations.append({"window": tag, "rule": "out_of_owned_scope", "file": cf, "detail": "Modified source outside owned_files"})

        cfg_file = Path(str(cfg.get("_config_path", ""))).resolve() if cfg.get("_config_path") else None
        runs_dir = resolve_cfg_path(cfg, cfg.get("paths", {}).get("runs_dir", "./sol_opt_runs"))
        scan_files: list[Path] = []
        if changed:
            for cf in changed:
                p = (wt / cf).resolve()
                if (cfg_file and p == cfg_file) or (runs_dir and p.is_relative_to(runs_dir)):
                    continue
                if p.is_file() and p.suffix in (".py", ".cu", ".cuh", ".cpp", ".h", ".sh", ".yaml", ".yml"):
                    scan_files.append(p)
        elif head == "NO_GIT":
            for sp in src_paths:
                root_p = wt / sp
                if root_p.is_file():
                    scan_files.append(root_p)
                elif root_p.is_dir():
                    scan_files.extend(p for p in sorted(root_p.rglob("*")) if p.is_file() and p.suffix in (".py", ".cu", ".cuh", ".cpp", ".h"))

        for sf in scan_files:
            try:
                text = sf.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            rel = str(sf.relative_to(wt)) if sf.is_relative_to(wt) else str(sf)
            for pref in forbid_envs:
                if pref and re.search(rf"\b{re.escape(pref)}[A-Z0-9_]*", text):
                    w_violations.append({"window": tag, "rule": "forbidden_env_prefix", "file": rel, "detail": f"Contains forbidden prefix '{pref}'"})
            if not rel.startswith("tests/") and rel != "tools/kernel_sol_opt/auto_opt/gate.py":
                for pat in _SYNTHETIC_CODE_PATTERNS:
                    if pat.search(text):
                        w_violations.append({"window": tag, "rule": "synthetic_data_marker", "file": rel, "detail": f"Matched '{pat.pattern}'"})
            if ("bench" in rel.lower() or rel.startswith("tools/")) and not rel.startswith("tests/") and _BENCH_RANDN_RE.search(text):
                if "real_data_manifest" not in text and "load_real" not in text:
                    w_violations.append({"window": tag, "rule": "synthetic_bench_randn", "file": rel, "detail": "Benchmark calls torch.randn() without real_data_manifest"})

        all_violations.extend(w_violations)
        results.append({"window": tag, "worktree": str(wt), "git_head": head, "changed_files": changed, "violations": w_violations, "clean": not w_violations})

    cross_conflicts: list[dict[str, Any]] = []
    if len(results) > 1:
        file_owners: dict[str, dict[str, str]] = {}
        for r in results:
            for cf in r["changed_files"]:
                if any(path_matches_rule(cf, sp) for sp in src_paths):
                    file_owners.setdefault(cf, {})[r["worktree"]] = r["window"]
        for cf, wt_map in sorted(file_owners.items()):
            if len(wt_map) > 1:
                uniq = sorted(set(wt_map.values()))
                v = {"window": ",".join(uniq), "rule": "cross_window_file_conflict", "file": cf, "detail": f"Source file modified concurrently across windows {uniq}"}
                cross_conflicts.append(v)
                if bool(proj.get("forbid_cross_window_overlap", False)):
                    all_violations.append(v)

    return {"passed": not all_violations, "violation_count": len(all_violations), "cross_window_conflicts": cross_conflicts, "windows": results}


NON_FUSIBLE_REASON_CODES = {
    "smem_tmem_reg_overflow",
    "global_cross_cta_barrier",
    "forward_0ulp_reduction_order",
    "fused_prototype_slower",
    "comm_dependency_serialization",
    "shared_base_reuse_boundary",
    "single_kernel_already_fused",
}

OVERLAP_MECHANISMS = {
    "warp_specialized_tma_mma",
    "multistage_async_cp",
    "pingpong_sfu_mma",
    "comm_compute_stream_overlap",
    "persistent_cta_pipeline",
}

FORBIDDEN_EVIDENCE_PHRASES = {"todo", "tbd", "placeholder", "n/a", "none", "null", "same as above"}


def is_valid_audit_text(text: Any, min_len: int = 24) -> bool:
    s = str(text or "").strip()
    if len(s) < min_len:
        return False
    low = s.lower()
    if low in FORBIDDEN_EVIDENCE_PHRASES:
        return False
    if any(tok in low for tok in ("placeholder", "todo", "tbd")):
        return False
    return True


def verify_fusion_audit(
    item: dict[str, Any],
    signoff_doc: dict[str, Any] | None,
    dead_ends: list[dict[str, Any]],
    strict: bool = True,
    known_target_ids: set[str] | None = None,
) -> tuple[bool, str, dict[str, Any]]:
    """Fail-closed audit proving non-fusibility + intra/inter-kernel overlap before DONE_WALL."""
    audit_doc: dict[str, Any] | None = None
    audit_path = item.get("fusion_audit_path")
    if audit_path:
        p = Path(str(audit_path))
        if not p.is_file():
            return False, f"fusion_audit_path not found: {audit_path}", {}
        try:
            loaded = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            return False, f"corrupt fusion_audit_path JSON: {exc}", {}
        if not isinstance(loaded, dict):
            return False, "fusion_audit_path JSON must be an object", {}
        audit_doc = loaded
    elif isinstance(item.get("fusion_audit"), dict):
        audit_doc = dict(item["fusion_audit"])
    elif isinstance(signoff_doc, dict) and isinstance(signoff_doc.get("fusion_audit"), dict):
        audit_doc = dict(signoff_doc["fusion_audit"])

    if not isinstance(audit_doc, dict):
        return False, "missing fusion_audit (supply fusion_audit, fusion_audit_path, or embed in judge_signoff)", {}

    errs: list[str] = []

    if strict:
        signoff_attested = isinstance(signoff_doc, dict) and (
            signoff_doc.get("fusion_audit_verified") is True or isinstance(signoff_doc.get("fusion_audit"), dict)
        )
        if not signoff_attested:
            errs.append("judge_signoff must set fusion_audit_verified=true or embed fusion_audit")

    # Part 1: Non-fusibility proof (Default-Fusible unless vetoed or backed by shared base reuse)
    reason_code = str(audit_doc.get("non_fusible_reason_code") or "").strip().lower()
    if reason_code not in NON_FUSIBLE_REASON_CODES:
        errs.append(f"invalid non_fusible_reason_code='{reason_code}' (allowed: {sorted(NON_FUSIBLE_REASON_CODES)})")
    if not is_valid_audit_text(audit_doc.get("non_fusible_evidence")):
        errs.append("non_fusible_evidence must be >=24 chars of non-placeholder proof")

    sb_tid = str(audit_doc.get("shared_base_target_id") or "").strip()
    sb_mod = str(audit_doc.get("shared_base_module") or "").strip()
    shared_base_ref = sb_tid or sb_mod
    if reason_code == "shared_base_reuse_boundary":
        if not is_valid_audit_text(shared_base_ref, min_len=3):
            errs.append(
                "shared_base_reuse_boundary requires non-placeholder shared_base_target_id or shared_base_module"
            )
        elif sb_tid and known_target_ids and sb_tid not in known_target_ids:
            errs.append(
                f"shared_base_target_id='{sb_tid}' not found in known contract targets (or supply shared_base_module path)"
            )
        elif sb_mod and not sb_tid and ("/" not in sb_mod and "." not in sb_mod):
            errs.append(
                f"shared_base_module='{sb_mod}' must be a valid module or file path containing '.' or '/'"
            )

    proto_sha: str | None = None
    if reason_code == "fused_prototype_slower":
        proto_art = audit_doc.get("prototype_profiler_artifact")
        proto_hyp = str(audit_doc.get("prototype_hypothesis_id") or "").strip()
        proto_ok = False
        if isinstance(proto_art, dict):
            p_ok, _, p_det, p_sha = extract_profiler_evidence({"profiler_artifact": proto_art}, strict=strict)
            if p_ok:
                proto_ok = True
                proto_sha = p_sha
            else:
                errs.append(f"prototype_profiler_artifact rejected: {p_det}")
        elif proto_hyp:
            matched = [
                de
                for de in dead_ends
                if str(de.get("hypothesis_id")) == proto_hyp
                and bool(de.get("fused_prototype", False))
                and float(de.get("gain_ub", 1.0)) <= 0.0
            ]
            if matched:
                proto_ok = True
            else:
                errs.append(
                    f"prototype_hypothesis_id='{proto_hyp}' not found in verified dead_ends with fused_prototype=true and gain_ub<=0"
                )
        if not proto_ok and not any("prototype_" in e for e in errs):
            errs.append("fused_prototype_slower requires verified prototype_profiler_artifact or fused_prototype dead_end")

    # Part 2: Intra-kernel (TMA/MMA/SFU) or inter-kernel (compute/comm) overlap proof
    if audit_doc.get("overlap_attempted") is not True:
        errs.append("overlap_attempted must be true")
    ov_mech = str(audit_doc.get("overlap_mechanism") or "").strip().lower()
    if ov_mech not in OVERLAP_MECHANISMS:
        errs.append(f"invalid overlap_mechanism='{ov_mech}' (allowed: {sorted(OVERLAP_MECHANISMS)})")
    if not is_valid_audit_text(audit_doc.get("overlap_evidence")):
        errs.append("overlap_evidence must be >=24 chars of non-placeholder ncu/nsys proof")

    ov_sha: str | None = None
    ov_art = audit_doc.get("overlap_profiler_artifact")
    if strict:
        if not isinstance(ov_art, dict):
            errs.append("strict mode requires overlap_profiler_artifact (verified local ncu/nsys file)")
        else:
            o_ok, _, o_det, o_sha = extract_profiler_evidence({"profiler_artifact": ov_art}, strict=True)
            if not o_ok:
                errs.append(f"overlap_profiler_artifact rejected: {o_det}")
            else:
                ov_sha = o_sha
    elif isinstance(ov_art, dict):
        o_ok, _, o_det, o_sha = extract_profiler_evidence({"profiler_artifact": ov_art}, strict=False)
        if not o_ok:
            errs.append(f"overlap_profiler_artifact rejected: {o_det}")
        else:
            ov_sha = o_sha

    meta = {
        "non_fusible_reason_code": reason_code or None,
        "shared_base_target_id": shared_base_ref or None,
        "overlap_mechanism": ov_mech or None,
        "overlap_profiler_sha": ov_sha,
        "prototype_profiler_sha": proto_sha,
    }
    if errs:
        return False, "; ".join(errs), meta
    return True, "verified", meta
