# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Operator accuracy/timing SDK + declarative L0-L4 gate runner.

SDK functions (import directly in external kernel repo benchmarks/tests):
  - verify_real_data_manifest (strict disk existence + SHA-256 verification [B2])
  - check_forward_0ulp_tensors
  - check_backward_tolerance
  - compute_paired_ci (pure-stdlib 95% Student-t CI on log speedup ratios)
  - abba_paired_benchmark_us (real cold-L2 flush + ABBA alternating timing)

CLI runner (`python -m tools.kernel_sol_opt gate`):
  - run_declared_gate(cfg, level, cwd) executes gates[level].cmd after verifying real_data_manifest.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from tools.kernel_sol_opt.config import resolve_cfg_path

_SYNTHETIC_RE = re.compile(r"(synthetic|dummy|randn|random_tensor|fake_data|\bmock\b)", re.IGNORECASE)
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
VALID_PROF_TOOLS = ("ncu", "nsys", "nsight")


def extract_profiler_evidence(item: dict[str, Any], strict: bool = True) -> tuple[bool, str, str, str | None]:
    """Fail-closed validation of local ncu/nsys profiler artifacts (shared by judge & fusion_audit)."""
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
                fsize = p.stat().st_size
                if fsize <= 0:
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

_T_CRIT_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
    8: 2.306, 9: 2.262, 10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086,
    25: 2.060, 30: 2.042, 40: 2.021, 60: 2.000, 120: 1.980,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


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


@dataclass
class GateResult:
    passed: bool
    track: str
    diff_bits: int = 0
    max_abs: float = 0.0
    max_rel: float = 0.0
    cosine: float = 1.0
    detail: str = ""


def verify_real_data_manifest(manifest_path: Path | str, verify_files: bool = True) -> dict[str, Any]:
    """Fail-closed validation of real_data_manifest.json (disk existence + real SHA-256 [B2])."""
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


def check_forward_0ulp_tensors(ref_tensor: Any, cand_tensor: Any) -> GateResult:
    """Strict bitwise 0-ULP equality check for forward/forward-comm tracks."""
    import torch

    if ref_tensor.shape != cand_tensor.shape or ref_tensor.dtype != cand_tensor.dtype:
        return GateResult(
            passed=False,
            track="forward_0ulp",
            diff_bits=-1,
            detail=f"shape/dtype mismatch: {ref_tensor.shape}/{ref_tensor.dtype} vs {cand_tensor.shape}/{cand_tensor.dtype}",
        )
    r_bytes = ref_tensor.contiguous().view(torch.uint8)
    c_bytes = cand_tensor.contiguous().view(torch.uint8)
    xor = torch.bitwise_xor(r_bytes, c_bytes)
    diff_bytes = int((xor != 0).sum().item())
    if diff_bytes == 0:
        return GateResult(passed=True, track="forward_0ulp", diff_bits=0, detail="0-ULP bitwise identical")
    diff_f = (ref_tensor.float() - cand_tensor.float()).abs()
    return GateResult(
        passed=False,
        track="forward_0ulp",
        diff_bits=diff_bytes * 8,
        max_abs=float(diff_f.max().item()),
        detail=f"0-ULP VIOLATION: {diff_bytes} differing bytes, max_abs={float(diff_f.max().item()):.3e}",
    )


def check_backward_tolerance(
    ref_tensor: Any,
    cand_tensor: Any,
    rtol: float = 1e-2,
    atol: float = 1e-2,
    min_cosine: float = 0.9999,
) -> GateResult:
    """Numerical tolerance gate for backward/training-only tracks."""
    import torch

    r = ref_tensor.float().reshape(-1)
    c = cand_tensor.float().reshape(-1)
    diff = (r - c).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    denom = r.abs().clamp_min(1e-8)
    max_rel = float((diff / denom).max().item()) if diff.numel() else 0.0
    cos = float(torch.nn.functional.cosine_similarity(r.unsqueeze(0), c.unsqueeze(0)).item()) if r.numel() else 1.0
    ok = bool(torch.allclose(r, c, rtol=rtol, atol=atol) and cos >= min_cosine)
    return GateResult(
        passed=ok,
        track="backward_tol",
        max_abs=max_abs,
        max_rel=max_rel,
        cosine=cos,
        detail=f"max_abs={max_abs:.3e}, max_rel={max_rel:.3e}, cos={cos:.6f}",
    )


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


def abba_paired_benchmark_us(
    fn_base: Callable[[], Any],
    fn_cand: Callable[[], Any],
    warmup: int = 20,
    iters: int = 100,
    l2_flush_mb: int = 256,
) -> dict[str, float]:
    """Same-GPU cold-L2 ABBA paired timing returning median latencies and paired 95% CI."""
    import statistics
    import torch

    flush_buf = (
        torch.empty(int(l2_flush_mb * 1024 * 1024 // 4), dtype=torch.int32, device="cuda")
        if l2_flush_mb > 0
        else None
    )

    def _measure_once(fn: Callable[[], Any]) -> float:
        if flush_buf is not None:
            flush_buf.zero_()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        return s.elapsed_time(e) * 1000.0

    for _ in range(warmup):
        fn_base()
        fn_cand()
    torch.cuda.synchronize()

    base_t: list[float] = []
    cand_t: list[float] = []
    for i in range(iters):
        if i % 2 == 0:
            base_t.append(_measure_once(fn_base))
            cand_t.append(_measure_once(fn_cand))
        else:
            cand_t.append(_measure_once(fn_cand))
            base_t.append(_measure_once(fn_base))

    b_med = statistics.median(base_t)
    c_med = statistics.median(cand_t)
    ci = compute_paired_ci(base_t, cand_t)
    return {
        "base_us": b_med,
        "cand_us": c_med,
        "speedup": b_med / max(c_med, 1e-9),
        "ci_lo": ci["ci_lo"],
        "ci_hi": ci["ci_hi"],
        "n_pairs": ci["n_pairs"],
    }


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
    g = gates[level]
    cmd = str(g["cmd"]).strip()
    manifest_info = None
    manifest_cfg = cfg.get("project", {}).get("real_data_manifest")
    if manifest_cfg:
        mpath = resolve_cfg_path(cfg, str(manifest_cfg))
        assert mpath is not None
        manifest_info = verify_real_data_manifest(mpath, verify_files=True)

    run_dir = Path(cwd).resolve() if cwd else Path(cfg.get("_base_dir", ".")).resolve()
    if dry_run:
        return {
            "level": level,
            "cmd": cmd,
            "cwd": str(run_dir),
            "dry_run": True,
            "manifest": manifest_info,
            "exit_code": 0,
            "passed": True,
        }

    t0 = time.monotonic()
    proc = subprocess.run(cmd, shell=True, cwd=str(run_dir), capture_output=True, text=True)
    dt = round(time.monotonic() - t0, 3)
    return {
        "level": level,
        "cmd": cmd,
        "cwd": str(run_dir),
        "dry_run": False,
        "manifest": manifest_info,
        "exit_code": int(proc.returncode),
        "passed": proc.returncode == 0,
        "duration_sec": dt,
        "stdout_tail": "\n".join(proc.stdout.splitlines()[-20:]),
        "stderr_tail": "\n".join(proc.stderr.splitlines()[-20:]),
    }
