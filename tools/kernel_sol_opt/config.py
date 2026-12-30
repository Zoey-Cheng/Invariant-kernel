# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Single-source `sol_opt` v3 schema loader, validator, and partitioned contract hasher."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import os
import tempfile
import tomllib

CLEARED_STATUSES: frozenset[str] = frozenset({"DONE_SOL", "DONE_WALL", "DONE_LATENCY_FLOOR", "DONE_BUDGET"})


def load_structured(path: Path | str) -> dict[str, Any]:
    """Load a `.toml` or `.json` mapping using Python stdlib only."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Structured file not found: {p}")
    suf = p.suffix.lower()
    if suf == ".toml":
        with p.open("rb") as fh:
            data = tomllib.load(fh)
    elif suf == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
    elif suf in (".yaml", ".yml"):
        raise ValueError(
            f"YAML input {p} is not supported in pure-stdlib tools.kernel_sol_opt; use .toml or .json."
        )
    else:
        raw = p.read_text(encoding="utf-8").strip()
        data = json.loads(raw) if raw.startswith("{") else tomllib.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"Expected top-level mapping in {p}, got {type(data).__name__}")
    return data


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text to ``path`` via sibling temp file + ``os.replace``."""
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


VALID_CATEGORIES = ("single_2d", "multi_serial", "onchip_coupled", "comm_3d")
VALID_TRACKS = ("forward_0ulp", "backward_tol")
VALID_PRIORITIES = ("P0", "P1", "P2")
VALID_COMM_MODES = ("ce_sharp", "sm_only")
VALID_L2_REGIMES = ("cold_l2", "hot_l2")
VALID_GATE_LEVELS = ("L0_STATIC", "L1_OP_2D", "L2_OP_3D", "L3_ENGINE_INFER", "L3_ENGINE_TRAIN", "L4_E2E")


def _canonical_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def load_kso_config(path: Path | str) -> dict[str, Any]:
    p = Path(path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"sol_opt config not found: {p}")
    cfg = load_structured(p)
    validate_kso_config(cfg)
    cfg["_config_path"] = str(p)
    cfg["_base_dir"] = str(p.parent)
    return cfg


def resolve_cfg_path(cfg: dict[str, Any], rel_or_abs: str | None) -> Path | None:
    if not rel_or_abs:
        return None
    p = Path(rel_or_abs)
    if p.is_absolute():
        return p
    return (Path(cfg.get("_base_dir", ".")) / p).resolve()


def validate_kso_config(cfg: dict[str, Any]) -> None:
    if int(cfg.get("schema_version", 0)) != 3:
        raise ValueError("sol_opt config requires schema_version: 3")
    proj = cfg.get("project")
    if not isinstance(proj, dict) or not proj.get("name"):
        raise ValueError("sol_opt config requires project.name")
    windows = cfg.get("windows")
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
            cat = str(t.get("category", "single_2d"))
            if cat not in VALID_CATEGORIES:
                raise ValueError(f"Target '{tid}' invalid category '{cat}'; expected one of {VALID_CATEGORIES}")
            track = str(t.get("track", "forward_0ulp"))
            if track not in VALID_TRACKS:
                raise ValueError(f"Target '{tid}' invalid track '{track}'; expected one of {VALID_TRACKS}")
            direction = str(t.get("direction") or "").strip().lower()
            if direction == "bwd" and track != "backward_tol":
                raise ValueError(f"Target '{tid}' has direction='bwd' but track='{track}'; expected 'backward_tol'")
            if direction and direction not in ("fwd", "bwd"):
                raise ValueError(f"Target '{tid}' invalid direction '{direction}'; expected 'fwd' or 'bwd'")
            prio = str(t.get("priority", "P1")).upper()
            if prio not in VALID_PRIORITIES:
                raise ValueError(f"Target '{tid}' invalid priority '{prio}'")
            gpus = t.get("gpus") or w.get("gpus") or []
            if not isinstance(gpus, list) or not gpus:
                raise ValueError(f"Target '{tid}' in window '{tag}' requires non-empty gpus[]")

    gates = cfg.get("gates")
    if not isinstance(gates, dict) or not gates:
        raise ValueError("sol_opt config requires gates{} with at least one required_for_s3 gate")
    req_gates = required_s3_gates(cfg)
    if not req_gates:
        raise ValueError("sol_opt config must mark at least one gate with required_for_s3: true")
    for lvl, g in gates.items():
        if lvl not in VALID_GATE_LEVELS:
            raise ValueError(f"Unknown gate level '{lvl}'; expected one of {VALID_GATE_LEVELS}")
        if not isinstance(g, dict) or not str(g.get("cmd", "")).strip():
            raise ValueError(f"Gate '{lvl}' requires a non-empty cmd")

    if bool(proj.get("forbid_cross_window_overlap", False)) and len(windows) > 1:
        def _parts(rule: str) -> list[str]:
            return [p for p in Path(rule).as_posix().strip("/").split("/") if p and p != "."]

        def _overlaps(a: str, b: str) -> bool:
            pa, pb = _parts(a), _parts(b)
            if not pa or not pb:
                return False
            n = min(len(pa), len(pb))
            return pa[:n] == pb[:n]

        def _excluded_by(rule: str, forb: list[str]) -> bool:
            pr = _parts(rule)
            for fb in forb:
                pf = _parts(fb)
                if pf and len(pf) <= len(pr) and pr[: len(pf)] == pf:
                    return True
            return False

        for i in range(len(windows)):
            for j in range(i + 1, len(windows)):
                wa, wb = windows[i], windows[j]
                oa = [str(x) for x in (wa.get("owned_files") or []) if str(x).strip()]
                ob = [str(x) for x in (wb.get("owned_files") or []) if str(x).strip()]
                fa = [str(x) for x in (wa.get("forbidden_files") or []) if str(x).strip()]
                fb = [str(x) for x in (wb.get("forbidden_files") or []) if str(x).strip()]
                for ra in oa:
                    for rb in ob:
                        if _overlaps(ra, rb) and not (_excluded_by(rb, fa) or _excluded_by(ra, fb)):
                            raise ValueError(
                                f"CROSS_WINDOW_OWNED_OVERLAP: windows '{wa['tag']}' ({ra}) and "
                                f"'{wb['tag']}' ({rb}) overlap without mutual forbidden_files exclusion"
                            )


def get_window(cfg: dict[str, Any], tag: str) -> dict[str, Any]:
    for w in cfg.get("windows", []):
        if str(w.get("tag")) == tag:
            return w
    raise KeyError(f"Window tag '{tag}' not found in sol_opt config")


def required_s3_gates(cfg: dict[str, Any], window_tag: str | None = None) -> list[str]:
    if window_tag:
        w = get_window(cfg, window_tag)
        if w.get("required_s3_gates"):
            return [str(x) for x in w["required_s3_gates"]]
    gates = cfg.get("gates", {})
    return sorted(lvl for lvl, g in gates.items() if isinstance(g, dict) and bool(g.get("required_for_s3", False)))


def compute_contract_sha256(cfg: dict[str, Any], window_tag: str) -> str:
    """Hash ONLY the immutable optimization contract for a window.

    Operational settings (cluster commands, paths, specs_overlay, gate shell tweaks)
    are hashed separately via `compute_ops_sha256` so ops edits never false-trigger
    CONTRACT_TAMPERED.
    """
    w = get_window(cfg, window_tag)
    normalized_targets = []
    for t in w.get("targets", []):
        entry = {
            "id": str(t["id"]),
            "name": str(t.get("name") or t["id"]),
            "category": str(t.get("category", "single_2d")),
            "op_subtype": str(t.get("op_subtype", "")),
            "precision": str(t.get("precision", "bf16")),
            "track": str(t.get("track", "forward_0ulp")),
            "gpus": sorted(str(g).lower() for g in (t.get("gpus") or w.get("gpus") or [])),
            "priority": str(t.get("priority", "P1")).upper(),
            "e2e_share": round(float(t.get("e2e_share", 0.1)), 6),
            "budget_accept_rounds": int(t.get("budget_accept_rounds", 6)),
            "comm_mode": str(t.get("comm_mode", "ce_sharp")).lower(),
            "small_m_latency": bool(t.get("small_m_latency", False)),
            "needs_r0_bringup": bool(t.get("needs_r0_bringup", False)),
            "depends_files": sorted(str(f) for f in t.get("depends_files", [])),
        }
        # Sparse hashing for newer optional contract fields (preserves exact hash on legacy configs)
        for opt_k in (
            "layer",
            "base_class",
            "l2_regime",
            "latency_floor_class",
            "sota_exempt_reason",
            "fusion_state",
            "selection_tier",
            "oss_role",
            "direction",
            "recommended_file",
            "collective_op",
            "trigger_action",
        ):
            if t.get(opt_k) is not None:
                entry[opt_k] = str(t[opt_k]).strip().lower() if opt_k != "sota_exempt_reason" else str(t[opt_k]).strip()
        for opt_f in ("small_m_floor_us", "physical_sol_practical_pct", "t_floor_empirical_us"):
            if t.get(opt_f) is not None:
                entry[opt_f] = round(float(t[opt_f]), 6)
        for opt_i in ("num_launches", "phase", "world_size", "min_ci_pairs"):
            if t.get(opt_i) is not None:
                entry[opt_i] = int(t[opt_i])
        if t.get("depends_targets"):
            entry["depends_targets"] = sorted(str(x) for x in t["depends_targets"] if str(x).strip())
        for opt_b in (
            "require_unfused_accounting",
            "sota_required",
            "sota_require_provenance",
            "require_benchmark_receipt",
            "require_strict_hygiene",
        ):
            if opt_b in t:
                entry[opt_b] = bool(t[opt_b])
        normalized_targets.append(entry)
    normalized_targets.sort(key=lambda x: x["id"])
    req_gates = required_s3_gates(cfg, window_tag)
    gates_cfg = cfg.get("gates", {}) if isinstance(cfg.get("gates"), dict) else {}
    req_gate_cmds = {
        lvl: str((gates_cfg.get(lvl) or {}).get("cmd", "")).strip()
        for lvl in req_gates
        if isinstance(gates_cfg.get(lvl), dict)
    }
    contract: dict[str, Any] = {
        "schema_version": 3,
        "window_tag": window_tag,
        "e2e_gain_floor_pct": round(float(w.get("e2e_gain_floor_pct", 0.3)), 6),
        "owned_files": sorted(str(f) for f in w.get("owned_files", [])),
        "forbidden_files": sorted(str(f) for f in w.get("forbidden_files", [])),
        "required_s3_gates": req_gates,
        "targets": normalized_targets,
    }
    if req_gate_cmds:
        contract["required_s3_gate_cmds"] = req_gate_cmds
    hw = cfg.get("hardware") if isinstance(cfg.get("hardware"), dict) else {}
    ov_raw = hw.get("specs_overlay")
    if ov_raw:
        ov_path = resolve_cfg_path(cfg, str(ov_raw))
        ov_sha = hashlib.sha256(ov_path.read_bytes()).hexdigest() if (ov_path and ov_path.is_file()) else f"missing:{ov_raw}"
        contract["specs_overlay"] = {"path": str(ov_raw), "sha256": ov_sha}
    for opt_wb in (
        "require_unfused_accounting",
        "sota_required",
        "sota_require_provenance",
        "require_benchmark_receipt",
        "require_strict_hygiene",
    ):
        if opt_wb in w:
            contract[opt_wb] = bool(w[opt_wb])
    dep_wins = sorted(str(x) for x in (w.get("depends_windows") or []) if str(x))
    if dep_wins:
        contract["depends_windows"] = dep_wins
    return _canonical_sha256(contract)


def compute_ops_sha256(cfg: dict[str, Any], window_tag: str) -> str:
    """Audit-only hash for mutable operational settings (cluster commands, gate cmds, paths)."""
    w = get_window(cfg, window_tag)
    ops = {
        "project": cfg.get("project", {}),
        "hardware": cfg.get("hardware", {}),
        "paths": cfg.get("paths", {}),
        "gates": cfg.get("gates", {}),
        "worktree": w.get("worktree"),
        "base_ref": w.get("base_ref"),
        "state_file": w.get("state_file"),
    }
    return _canonical_sha256(ops)


def generate_template_json(project_name: str = "invariant_kernel") -> str:
    doc = {
        "schema_version": 3,
        "project": {
            "name": project_name,
            "source_paths": ["src/"],
            "base_ref": "main",
            "real_data_manifest": "./sol_opt_runs/real_data_manifest.json",
            "forbid_env_prefixes": [],
            "forbid_cross_window_overlap": True,
        },
        "paths": {
            "runs_dir": "./sol_opt_runs",
            "plan_path": "./sol_opt_runs/plan.json",
            "dead_ends_file": "./sol_opt_runs/dead_ends.jsonl",
            "board_json": "./sol_opt_runs/board.json",
            "board_html": "./sol_opt_runs/board_live.html",
        },
        "windows": [
            {
                "tag": "b200_2d",
                "title": "Window 1 · 2D Single-GPU (Compute & Fused)",
                "state_file": "./sol_opt_runs/state_b200_2d.json",
                "gpus": ["b200"],
                "e2e_gain_floor_pct": 0.3,
                "require_unfused_accounting": True,
                "sota_required": True,
                "sota_require_provenance": True,
                "require_benchmark_receipt": True,
                "require_strict_hygiene": True,
                "owned_files": ["src/invariant_kernel/kernels/"],
                "forbidden_files": ["src/invariant_kernel/kernels/common/dist_p2p.py"],
                "targets": [
                    {
                        "id": "fp8_compute",
                        "name": "FP8 Linear/MoE (Fwd)",
                        "phase": 1,
                        "depends_targets": [],
                        "category": "single_2d",
                        "precision": "fp8",
                        "track": "forward_0ulp",
                        "l2_regime": "cold_l2",
                        "small_m_latency": False,
                        "gpus": ["b200"],
                        "priority": "P0",
                        "e2e_share": 0.25,
                        "budget_accept_rounds": 6,
                        "depends_files": ["src/invariant_kernel/kernels/common/fp8/linear.py"],
                    }
                ],
            }
        ],
        "gates": {
            "L0_STATIC": {
                "gpus": 0,
                "required_for_s3": True,
                "cmd": "pytest --contract -q",
            },
            "L1_OP_2D": {
                "gpus": 1,
                "required_for_s3": True,
                "cmd": "python -m tools.kernel_sol_opt verify audit --config sol_opt.json",
            },
            "L2_OP_3D": {
                "gpus": 8,
                "required_for_s3": False,
                "cmd": "python -m tools.kernel_sol_opt.auto_opt.comm_3d --op ep_all2all --validate-only",
            },
        },
    }
    return json.dumps(doc, indent=2) + "\n"

