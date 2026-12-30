# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Single-source `sol_opt` v3 schema loader, validator, and contract hasher."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import tomllib
from typing import Any

CLEARED_STATUSES: frozenset[str] = frozenset({"DONE_SOL", "DONE_WALL", "DONE_LATENCY_FLOOR", "DONE_BUDGET", "DONE_HEADROOM"})
VALID_CATEGORIES = ("single_2d", "multi_serial", "onchip_coupled", "comm_3d")
VALID_TRACKS = ("forward_0ulp", "backward_tol")
VALID_PRIORITIES = ("P0", "P1", "P2")
VALID_GATE_LEVELS = ("L0_STATIC", "L1_OP_2D", "L2_OP_3D", "L3_ENGINE_INFER", "L3_ENGINE_TRAIN", "L4_E2E")


def load_structured(path: Path | str) -> dict[str, Any]:
    """Load a `.toml` or `.json` mapping using Python stdlib only."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Structured file not found: {p}")
    suf = p.suffix.lower()
    if suf in (".yaml", ".yml"):
        raise ValueError(f"YAML input {p} is not supported in pure-stdlib tools.kernel_sol_opt; use .toml or .json.")
    if suf == ".toml":
        data = tomllib.loads(p.read_text(encoding="utf-8"))
    elif suf == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
    else:
        raw = p.read_text(encoding="utf-8").strip()
        data = json.loads(raw) if raw.startswith("{") else tomllib.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"Expected top-level mapping in {p}, got {type(data).__name__}")
    return data


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def load_kso_config(path: Path | str) -> dict[str, Any]:
    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"sol_opt config not found: {p}")
    cfg = load_structured(p)
    validate_kso_config(cfg)
    cfg["_config_path"], cfg["_base_dir"] = str(p), str(p.parent)
    return cfg


def resolve_cfg_path(cfg: dict[str, Any], rel_or_abs: str | None) -> Path | None:
    if not rel_or_abs:
        return None
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (Path(cfg.get("_base_dir", ".")) / p).resolve()


def validate_kso_config(cfg: dict[str, Any]) -> None:
    if int(cfg.get("schema_version", 0)) != 3:
        raise ValueError("sol_opt config requires schema_version: 3")
    proj, windows = cfg.get("project"), cfg.get("windows")
    if not isinstance(proj, dict) or not proj.get("name"):
        raise ValueError("sol_opt config requires project.name")
    if not isinstance(windows, list) or not windows:
        raise ValueError("sol_opt config requires at least one window in windows[]")

    seen_tags: set[str] = set()
    for w in windows:
        if not isinstance(w, dict) or not w.get("tag"):
            raise ValueError("Each window requires a non-empty tag")
        tag = str(w["tag"])
        if tag in seen_tags:
            raise ValueError(f"Duplicate window tag: {tag}")
        seen_tags.add(tag)
        targets = w.get("targets")
        if not isinstance(targets, list) or not targets:
            raise ValueError(f"Window '{tag}' requires non-empty targets[]")
        seen_tids: set[str] = set()
        for t in targets:
            if not isinstance(t, dict) or not t.get("id"):
                raise ValueError(f"Window '{tag}' target missing id")
            tid = str(t["id"])
            if tid in seen_tids:
                raise ValueError(f"Duplicate target id '{tid}' in window '{tag}'")
            seen_tids.add(tid)
            if str(t.get("category", "single_2d")) not in VALID_CATEGORIES:
                raise ValueError(f"Target '{tid}' invalid category")
            track = str(t.get("track", "forward_0ulp"))
            if track not in VALID_TRACKS:
                raise ValueError(f"Target '{tid}' invalid track '{track}'")
            direction = str(t.get("direction") or "").strip().lower()
            if (direction == "bwd" and track != "backward_tol") or (direction and direction not in ("fwd", "bwd")):
                raise ValueError(f"Target '{tid}' invalid direction/track ({direction}/{track})")
            if str(t.get("priority", "P1")).upper() not in VALID_PRIORITIES:
                raise ValueError(f"Target '{tid}' invalid priority")
            gpus = t.get("gpus") or w.get("gpus") or []
            if not isinstance(gpus, list) or not gpus:
                raise ValueError(f"Target '{tid}' in window '{tag}' requires non-empty gpus[]")

    gates = cfg.get("gates")
    if not isinstance(gates, dict) or not gates or not required_s3_gates(cfg):
        raise ValueError("sol_opt config requires gates{} with at least one required_for_s3 gate")
    for lvl, g in gates.items():
        if lvl not in VALID_GATE_LEVELS or not isinstance(g, dict) or not str(g.get("cmd", "")).strip():
            raise ValueError(f"Invalid gate declaration for '{lvl}'")

    if bool(proj.get("forbid_cross_window_overlap", False)) and len(windows) > 1:
        _parts = lambda r: [p for p in Path(r).as_posix().strip("/").split("/") if p and p != "."]
        _ov = lambda a, b: bool((pa := _parts(a)) and (pb := _parts(b)) and pa[: min(len(pa), len(pb))] == pb[: min(len(pa), len(pb))])
        _ex = lambda r, fs: any((pf := _parts(fb)) and len(pf) <= len(pr := _parts(r)) and pr[: len(pf)] == pf for fb in fs)
        for i, wa in enumerate(windows):
            oa, fa = [str(x) for x in (wa.get("owned_files") or ()) if str(x).strip()], [str(x) for x in (wa.get("forbidden_files") or ()) if str(x).strip()]
            for wb in windows[i + 1 :]:
                ob, fb = [str(x) for x in (wb.get("owned_files") or ()) if str(x).strip()], [str(x) for x in (wb.get("forbidden_files") or ()) if str(x).strip()]
                for ra in oa:
                    for rb in ob:
                        if _ov(ra, rb) and not (_ex(rb, fa) or _ex(ra, fb)):
                            raise ValueError(f"CROSS_WINDOW_OWNED_OVERLAP: '{wa['tag']}' ({ra}) and '{wb['tag']}' ({rb}) overlap without mutual forbidden_files exclusion")


def get_window(cfg: dict[str, Any], tag: str) -> dict[str, Any]:
    for w in cfg.get("windows", ()):
        if str(w.get("tag")) == tag:
            return w
    raise KeyError(f"Window tag '{tag}' not found in sol_opt config")


def required_s3_gates(cfg: dict[str, Any], window_tag: str | None = None) -> list[str]:
    if window_tag and (w_req := get_window(cfg, window_tag).get("required_s3_gates")):
        return [str(x) for x in w_req]
    return sorted(lvl for lvl, g in (cfg.get("gates") or {}).items() if isinstance(g, dict) and bool(g.get("required_for_s3", False)))


def compute_contract_sha256(cfg: dict[str, Any], window_tag: str) -> str:
    """Hash ONLY the immutable optimization contract for a window."""
    w = get_window(cfg, window_tag)
    norm_targets = []
    str_opts = ("layer", "base_class", "l2_regime", "latency_floor_class", "sota_exempt_reason", "fusion_state", "selection_tier", "oss_role", "direction", "recommended_file", "collective_op", "trigger_action", "e2e_share_source")
    bool_opts = ("require_unfused_accounting", "sota_required", "sota_require_provenance", "require_benchmark_receipt", "require_strict_hygiene")
    for t in w.get("targets", ()):
        e: dict[str, Any] = {
            "id": str(t["id"]), "name": str(t.get("name") or t["id"]), "category": str(t.get("category", "single_2d")),
            "op_subtype": str(t.get("op_subtype", "")), "precision": str(t.get("precision", "bf16")),
            "track": str(t.get("track", "forward_0ulp")), "gpus": sorted(str(g).lower() for g in (t.get("gpus") or w.get("gpus") or ())),
            "priority": str(t.get("priority", "P1")).upper(), "e2e_share": round(float(t.get("e2e_share", 0.1)), 6),
            "budget_accept_rounds": int(t.get("budget_accept_rounds", 6)), "comm_mode": str(t.get("comm_mode", "ce_sharp")).lower(),
            "small_m_latency": bool(t.get("small_m_latency", False)), "needs_r0_bringup": bool(t.get("needs_r0_bringup", False)),
            "depends_files": sorted(str(f) for f in t.get("depends_files", ())),
        }
        for k in str_opts:
            if t.get(k) is not None:
                e[k] = str(t[k]).strip() if k == "sota_exempt_reason" else str(t[k]).strip().lower()
        for k in ("small_m_floor_us", "physical_sol_practical_pct", "t_floor_empirical_us", "wall_clock_sec"):
            if t.get(k) is not None:
                e[k] = round(float(t[k]), 6)
        for k in ("num_launches", "phase", "world_size", "min_ci_pairs", "max_total_attempts", "max_consecutive_failures"):
            if t.get(k) is not None:
                e[k] = int(t[k])
        if t.get("depends_targets"):
            e["depends_targets"] = sorted(str(x) for x in t["depends_targets"] if str(x).strip())
        for k in bool_opts:
            if k in t:
                e[k] = bool(t[k])
        norm_targets.append(e)
    norm_targets.sort(key=lambda x: x["id"])
    req_gates = required_s3_gates(cfg, window_tag)
    gcfg = cfg.get("gates", {}) if isinstance(cfg.get("gates"), dict) else {}
    contract: dict[str, Any] = {
        "schema_version": 3, "window_tag": window_tag,
        "e2e_gain_floor_pct": round(float(w.get("e2e_gain_floor_pct", 0.3)), 6),
        "owned_files": sorted(str(f) for f in w.get("owned_files", ())),
        "forbidden_files": sorted(str(f) for f in w.get("forbidden_files", ())),
        "required_s3_gates": req_gates, "targets": norm_targets,
    }
    if req_cmds := {lvl: str((gcfg.get(lvl) or {}).get("cmd", "")).strip() for lvl in req_gates if isinstance(gcfg.get(lvl), dict)}:
        contract["required_s3_gate_cmds"] = req_cmds
    if ov_raw := (cfg.get("hardware") or {}).get("specs_overlay"):
        ovp = resolve_cfg_path(cfg, str(ov_raw))
        contract["specs_overlay"] = {"path": str(ov_raw), "sha256": hashlib.sha256(ovp.read_bytes()).hexdigest() if (ovp and ovp.is_file()) else f"missing:{ov_raw}"}
    for k in bool_opts:
        if k in w:
            contract[k] = bool(w[k])
    if dep_wins := sorted(str(x) for x in (w.get("depends_windows") or ()) if str(x)):
        contract["depends_windows"] = dep_wins
    return _canonical_sha256(contract)


def generate_template_json(project_name: str = "invariant_kernel") -> str:
    doc = {
        "schema_version": 3,
        "project": {"name": project_name, "source_paths": ["src/"], "base_ref": "main", "real_data_manifest": "./sol_opt_runs/real_data_manifest.json", "forbid_env_prefixes": [], "forbid_cross_window_overlap": True},
        "paths": {"runs_dir": "./sol_opt_runs", "plan_path": "./sol_opt_runs/plan.json", "dead_ends_file": "./sol_opt_runs/dead_ends.jsonl", "board_json": "./sol_opt_runs/board.json", "board_html": "./sol_opt_runs/board_live.html"},
        "windows": [{
            "tag": "b200_2d", "title": "Window 1 · 2D Single-GPU (Compute & Fused)", "state_file": "./sol_opt_runs/state_b200_2d.json",
            "gpus": ["b200"], "e2e_gain_floor_pct": 0.3, "require_unfused_accounting": True, "sota_required": True,
            "sota_require_provenance": True, "require_benchmark_receipt": True, "require_strict_hygiene": True,
            "owned_files": ["src/invariant_kernel/kernels/"], "forbidden_files": ["src/invariant_kernel/kernels/common/dist_p2p.py"],
            "targets": [{"id": "fp8_compute", "name": "FP8 Linear/MoE (Fwd)", "phase": 1, "depends_targets": [], "category": "single_2d", "precision": "fp8", "track": "forward_0ulp", "l2_regime": "cold_l2", "small_m_latency": False, "gpus": ["b200"], "priority": "P0", "e2e_share": 0.25, "budget_accept_rounds": 6, "depends_files": ["src/invariant_kernel/kernels/common/fp8/linear.py"]}],
        }],
        "gates": {
            "L0_STATIC": {"gpus": 0, "required_for_s3": True, "cmd": "pytest --contract -q"},
            "L1_OP_2D": {"gpus": 1, "required_for_s3": True, "cmd": "python -m tools.kernel_sol_opt verify audit --config sol_opt.json"},
            "L2_OP_3D": {"gpus": 8, "required_for_s3": False, "cmd": "python -m tools.kernel_sol_opt.step3_auto_opt.comm_3d --op ep_all2all --validate-only"},
        },
    }
    return json.dumps(doc, indent=2) + "\n"
