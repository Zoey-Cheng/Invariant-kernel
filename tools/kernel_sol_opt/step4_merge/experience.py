# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Structured cross-campaign experience ledger: deterministic taxonomy, indexing, and auto-pruning."""
from __future__ import annotations

import datetime
import json
from pathlib import Path
import re
from typing import Any

from tools.kernel_sol_opt.config import atomic_write_text
from tools.kernel_sol_opt.sol import gpu_arch_family, load_gpu_specs, resolve_gpu_spec

DEFAULT_LEDGER_RELPATH = Path("tools/kernel_sol_opt/step4_merge/experience_ledger.json")
MAX_TACTICS_PER_BUCKET = 3

# Ordered deterministic taxonomy mapping any kernel/target into 1 of 9 canonical op families.
OP_FAMILY_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("comm_3d", re.compile(r"(?:all2all|all_?gather|all_?reduce|dist_p2p|tp_tree|ep_tree|ep_hier|cp_ring|sp_allgather|comm_3d|fuse3d)")),
    ("moe", re.compile(r"(?:moe|expert|router|topk|permute|unpermute|grouped_gemm|small_m)")),
    ("attention", re.compile(r"(?:attn|fa4|mla|swa|qsa|flash|indexer|prefill|decode)")),
    ("ssm_conv", re.compile(r"(?:gdn|sconv|conv1d|causal_conv|ssm|mamba|deltanet)")),
    ("norm", re.compile(r"(?:rms_?norm|layer_?norm|norm|mhc)")),
    ("rope", re.compile(r"(?:rope|rotary)")),
    ("quant", re.compile(r"(?:fp8_quant|mxfp8|nvfp4|quant|cast)")),
    ("linear_act", re.compile(r"(?:linear|gemm|matmul|qkv|gate_up|swiglu|silu|gelu|mlp|lm_head|cross_entropy|logprob)")),
)

_PATTERN_PREFIXES: tuple[str, ...] = (
    "auto_fuse2d_oss_", "auto_fuse2d_", "auto_fuse3d_",
    "trace_fuse3d_", "trace_fuse_", "trace_batch_",
    "agent_fuse3d_", "agent_fuse2d_", "agent_fuse_",
)


def classify_op_family(target_id: str, category: str = "", files: list[str] | tuple[str, ...] = ()) -> str:
    """Classify a target into one of 9 canonical op families via deterministic ordered rules."""
    if str(category or "").strip().lower() == "comm_3d":
        return "comm_3d"
    blob = " ".join([str(target_id or "").lower(), *(str(f).lower() for f in (files or ()))])
    for fam, pat in OP_FAMILY_RULES:
        if pat.search(blob):
            return fam
    return "other"


def normalize_pattern_key(target_id: str) -> str:
    """Strip source prefixes so AST, Trace, and Agent candidates share one canonical pattern key."""
    low = str(target_id or "").strip().lower()
    for pfx in _PATTERN_PREFIXES:
        if low.startswith(pfx):
            low = low[len(pfx):]
            break
    return re.sub(r"[^a-z0-9_]+", "_", low).strip("_") or "unknown"


def resolve_arch_family(gpu: str, specs_overlay: Path | str | None = None) -> str:
    """Map a GPU name/alias to its canonical architecture family (sm90 / sm100 / ...)."""
    gpus = load_gpu_specs(overlay_path=specs_overlay).get("gpus") or {}
    try:
        _, spec = resolve_gpu_spec(gpu, gpus)
        return gpu_arch_family(spec)
    except ValueError:
        low = str(gpu or "").strip().lower()
        return low if low.startswith("sm") else "unknown"


def empty_experience_ledger() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "taxonomy": {
            "op_families": [fam for fam, _ in OP_FAMILY_RULES] + ["other"],
            "max_tactics_per_bucket": MAX_TACTICS_PER_BUCKET,
            "keys": {
                "fusion_outcomes": "<pattern_key>::<arch_family>",
                "tactic_index": "<op_family>::<bottleneck_engine>::<arch_family>",
                "retire_watch": "<target_id>::<arch_family>",
            },
        },
        "fusion_outcomes": {},
        "tactic_index": {},
        "retire_watch": {},
    }


def load_experience_ledger(path: Path | str | None) -> dict[str, Any]:
    """Load an existing ledger or return a clean empty schema if absent."""
    base = empty_experience_ledger()
    if not path:
        return base
    p = Path(path)
    if not p.is_file():
        return base
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return base
    for k in ("fusion_outcomes", "tactic_index", "retire_watch"):
        if isinstance(raw.get(k), dict):
            base[k] = dict(raw[k])
    return base


def _today_ymd() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")


def update_experience_ledger(
    ledger: dict[str, Any],
    *,
    decisions: list[dict[str, Any]],
    retire_candidates: list[dict[str, Any]],
    matrix: dict[str, dict[str, Any]],
    tcfg_by_id: dict[str, dict[str, Any]],
    repo_root: Path | None = None,
    active_target_ids: set[str] | None = None,
    specs_overlay: Path | str | None = None,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Upsert Step 4 outcomes by deterministic composite key, cap Top-3 tactics, and auto-prune dead refs."""
    out = empty_experience_ledger()
    out["fusion_outcomes"] = {k: dict(v) for k, v in (ledger.get("fusion_outcomes") or {}).items() if isinstance(v, dict)}
    out["tactic_index"] = {k: [dict(x) for x in v] for k, v in (ledger.get("tactic_index") or {}).items() if isinstance(v, list)}
    out["retire_watch"] = {k: dict(v) for k, v in (ledger.get("retire_watch") or {}).items() if isinstance(v, dict)}

    today = _today_ymd()
    stats = {"fusions_upserted": 0, "tactics_upserted": 0, "retire_updated": 0, "pruned": 0}
    retire_keys_seen: set[str] = set()

    for d in decisions:
        key = str(d.get("key") or "")
        tid = str(d.get("target_id") or "")
        dec = str(d.get("decision") or "")
        rec = matrix.get(key) or {}
        tcfg = tcfg_by_id.get(tid) or {}
        gpu = str(rec.get("gpu") or (key.split("::", 1)[1] if "::" in key else "b200"))
        arch = resolve_arch_family(gpu, specs_overlay=specs_overlay)
        cat = str(rec.get("category") or tcfg.get("category") or "single_2d")
        files = list(tcfg.get("depends_files") or ())
        op_fam = classify_op_family(tid, cat, files)
        fusion_state = str(rec.get("fusion_state") or tcfg.get("fusion_state") or "").strip().lower()
        speedup = round(float(rec.get("best_speedup") or 1.0), 4)
        saved_mb = round(float(rec.get("best_saved_memory_saved_mb") or 0.0), 2)

        # 1. Fusion outcomes (verified vs rejected_low_roi), keyed by pattern_key::arch_family (overwrite in place)
        if fusion_state == "unfused" and dec in ("ACCEPT", "DROP_LOW_ROI"):
            pkey = normalize_pattern_key(tid)
            fkey = f"{pkey}::{arch}"
            entry: dict[str, Any] = {
                "pattern_key": pkey,
                "target_id": tid,
                "arch_family": arch,
                "op_family": op_fam,
                "verdict": "verified" if dec == "ACCEPT" else "rejected_low_roi",
                "best_speedup": speedup,
                "saved_memory_mb": saved_mb,
                "updated_at": today,
            }
            if dec == "ACCEPT" and d.get("recommended_file"):
                entry["recommended_file"] = str(d["recommended_file"]).replace("\\", "/").lstrip("./")
            if dec == "DROP_LOW_ROI" and d.get("drop_reason"):
                entry["reason"] = str(d["drop_reason"])[:140]
            out["fusion_outcomes"][fkey] = entry
            stats["fusions_upserted"] += 1

        # 2. Winning tactics index, keyed by op_family::engine::arch_family (dedup + Top-3 cap)
        hyp = str(rec.get("best_hypothesis_id") or "").strip()
        if not hyp and (top := rec.get("top_candidates")):
            if isinstance(top, list) and top and isinstance(top[0], dict):
                hyp = str(top[0].get("hypothesis_id") or "").strip()
        if dec == "ACCEPT" and hyp and (speedup > 1.01 or saved_mb >= 64.0):
            eng = str(rec.get("bottleneck_engine") or ("comm" if cat == "comm_3d" else "unknown")).strip().lower()
            tkey = f"{op_fam}::{eng}::{arch}"
            bucket = [x for x in out["tactic_index"].get(tkey, ()) if str(x.get("hypothesis_id") or "") != hyp]
            bucket.append({
                "hypothesis_id": hyp,
                "target_id": tid,
                "speedup": speedup,
                "saved_memory_mb": saved_mb,
                "sol_practical_pct": rec.get("best_sol_practical_pct"),
                "updated_at": today,
            })
            bucket.sort(key=lambda x: (-float(x.get("speedup") or 0.0), -float(x.get("saved_memory_mb") or 0.0), str(x.get("hypothesis_id") or "")))
            out["tactic_index"][tkey] = bucket[:MAX_TACTICS_PER_BUCKET]
            stats["tactics_upserted"] += 1

        # Clear retire_watch if a previously flagged already_fused target was re-optimized cleanly
        if dec == "ACCEPT" and fusion_state == "already_fused":
            rkey = f"{tid}::{arch}"
            if rkey in out["retire_watch"]:
                retire_keys_seen.add(rkey)

    # 3. Non-blocking retire_watch index, keyed by target_id::arch_family
    active_retire_keys: set[str] = set()
    for rc in retire_candidates:
        tid = str(rc.get("target_id") or "")
        arch = resolve_arch_family(str(rc.get("gpu") or "b200"), specs_overlay=specs_overlay)
        rkey = f"{tid}::{arch}"
        active_retire_keys.add(rkey)
        out["retire_watch"][rkey] = {
            "target_id": tid,
            "arch_family": arch,
            "oss_sota_lib": rc.get("oss_sota_lib"),
            "ratio_vs_oss_sota": rc.get("ratio_vs_oss_sota"),
            "max_ratio": rc.get("max_ratio"),
            "updated_at": today,
        }
        stats["retire_updated"] += 1

    for rk in retire_keys_seen - active_retire_keys:
        out["retire_watch"].pop(rk, None)
        stats["pruned"] += 1

    # 4. Auto-prune stale references whose landed file or target no longer exists in repo
    if repo_root is not None:
        for fkey in list(out["fusion_outcomes"]):
            ent = out["fusion_outcomes"][fkey]
            rf = str(ent.get("recommended_file") or "").strip()
            if ent.get("verdict") == "verified" and rf and not (repo_root / rf).is_file():
                out["fusion_outcomes"].pop(fkey, None)
                stats["pruned"] += 1
    if active_target_ids is not None:
        for rkey in list(out["retire_watch"]):
            if str(out["retire_watch"][rkey].get("target_id") or "") not in active_target_ids:
                out["retire_watch"].pop(rkey, None)
                stats["pruned"] += 1

    # Deterministic key ordering for clean, minimal Git diffs
    out["fusion_outcomes"] = dict(sorted(out["fusion_outcomes"].items()))
    out["tactic_index"] = dict(sorted(out["tactic_index"].items()))
    out["retire_watch"] = dict(sorted(out["retire_watch"].items()))
    return out, stats


def write_experience_ledger(ledger: dict[str, Any], out_path: Path | str) -> None:
    p = Path(out_path).resolve()
    atomic_write_text(p, json.dumps(ledger, indent=2, ensure_ascii=False) + "\n")


def lookup_fusion_outcome(ledger: dict[str, Any], target_id: str, arch_family: str) -> dict[str, Any] | None:
    """Look up same-arch verified/rejected fusion outcome by normalized pattern key."""
    if not isinstance(ledger, dict):
        return None
    fkey = f"{normalize_pattern_key(target_id)}::{str(arch_family or '').strip().lower()}"
    val = (ledger.get("fusion_outcomes") or {}).get(fkey)
    return dict(val) if isinstance(val, dict) else None


def lookup_winning_tactics(
    ledger: dict[str, Any],
    *,
    target_id: str,
    category: str = "",
    arch_family: str = "sm100",
    engine: str | None = None,
    files: list[str] | tuple[str, ...] = (),
    limit: int = MAX_TACTICS_PER_BUCKET,
) -> list[dict[str, Any]]:
    """Retrieve Top-K winning tactics matching (op_family, engine, arch_family); falls back across engines in same family+arch."""
    if not isinstance(ledger, dict):
        return []
    tidx = ledger.get("tactic_index") or {}
    op_fam = classify_op_family(target_id, category, files)
    arch = str(arch_family or "").strip().lower()
    rows: list[dict[str, Any]] = []
    if engine:
        eng = str(engine).strip().lower()
        rows.extend(tidx.get(f"{op_fam}::{eng}::{arch}", ()))
    if not rows:
        prefix, suffix = f"{op_fam}::", f"::{arch}"
        for k, vals in sorted(tidx.items()):
            if k.startswith(prefix) and k.endswith(suffix) and isinstance(vals, list):
                rows.extend(vals)
    # Dedup by hypothesis_id keeping highest speedup
    best_by_hyp: dict[str, dict[str, Any]] = {}
    for r in rows:
        if not isinstance(r, dict) or not r.get("hypothesis_id"):
            continue
        h = str(r["hypothesis_id"])
        if h not in best_by_hyp or float(r.get("speedup") or 0.0) > float(best_by_hyp[h].get("speedup") or 0.0):
            best_by_hyp[h] = dict(r)
    ordered = sorted(best_by_hyp.values(), key=lambda x: (-float(x.get("speedup") or 0.0), -float(x.get("saved_memory_mb") or 0.0), str(x.get("hypothesis_id") or "")))
    return ordered[: max(1, int(limit))]
