# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Pure-stdlib multi-GPU slot and disjoint file-ownership coordinator (`tools.kernel_sol_opt slot`).

Enforces two mechanical invariants for parallel sub-agent execution under a single
parent window writer:
1. Slot exclusivity: one active sub-agent per hardware slot (`slot_id`).
2. File disjointness: no two active slots may hold overlapping `allowed_files` paths,
   and `verify-diff` rejects any file edited outside the slot's declared whitelist.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tools.kernel_sol_opt.audit import path_matches_rule
from tools.kernel_sol_opt.config import resolve_cfg_path
from tools.kernel_sol_opt.state import EXIT_LEASE_CONFLICT, KsoStateError, _atomic_write, state_lock


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _slots_path(cfg: dict[str, Any], window_tag: str) -> Path:
    runs_dir = resolve_cfg_path(cfg, (cfg.get("paths") or {}).get("runs_dir", "./sol_opt_runs")) or Path("./sol_opt_runs")
    return runs_dir / f"slot_leases_{window_tag}.json"


def _load_slots(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"schema_version": 1, "slots": {}}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return {"schema_version": 1, "slots": {}}
    data.setdefault("slots", {})
    return data


def _paths_overlap(a: str, b: str) -> bool:
    return path_matches_rule(a, b) or path_matches_rule(b, a)


def acquire_slot(
    cfg: dict[str, Any],
    window_tag: str,
    slot_id: str,
    holder_id: str,
    target_id: str,
    allowed_files: list[str],
    ttl_sec: int = 3600,
) -> dict[str, Any]:
    """Atomically claim a GPU slot with disjoint file ownership."""
    if not slot_id.strip() or not holder_id.strip() or not target_id.strip():
        raise KsoStateError("slot acquire requires non-empty --slot, --holder, and --target", exit_code=EXIT_LEASE_CONFLICT)
    files = sorted({str(f).strip() for f in allowed_files if str(f).strip()})
    if not files:
        raise KsoStateError("slot acquire requires at least one --files entry", exit_code=EXIT_LEASE_CONFLICT)

    sp = _slots_path(cfg, window_tag)
    now = time.time()
    with state_lock(sp):
        doc = _load_slots(sp)
        slots: dict[str, Any] = doc["slots"]
        # Prune expired slots
        active_slots = {k: v for k, v in slots.items() if float(v.get("expires_at", 0.0)) > now}

        cur = active_slots.get(slot_id)
        if cur and cur.get("holder_id") != holder_id:
            raise KsoStateError(
                f"SLOT_BUSY: slot '{slot_id}' is held by '{cur.get('holder_id')}' for target '{cur.get('target_id')}'",
                exit_code=EXIT_LEASE_CONFLICT,
                code="SLOT_BUSY",
            )

        for other_id, rec in active_slots.items():
            if other_id == slot_id:
                continue
            for nf in files:
                for of in rec.get("allowed_files") or []:
                    if _paths_overlap(nf, str(of)):
                        raise KsoStateError(
                            f"SLOT_FILE_OVERLAP: '{nf}' overlaps active slot '{other_id}' ({of}, holder={rec.get('holder_id')})",
                            exit_code=EXIT_LEASE_CONFLICT,
                            code="SLOT_FILE_OVERLAP",
                        )

        entry = {
            "slot_id": slot_id,
            "holder_id": holder_id,
            "target_id": target_id,
            "allowed_files": files,
            "acquired_at": _now_iso(),
            "expires_at": now + int(ttl_sec),
        }
        active_slots[slot_id] = entry
        doc["slots"] = active_slots
        doc["updated_at"] = _now_iso()
        _atomic_write(sp, doc)
        return entry


def release_slot(cfg: dict[str, Any], window_tag: str, slot_id: str, holder_id: str | None = None) -> dict[str, Any]:
    sp = _slots_path(cfg, window_tag)
    with state_lock(sp):
        doc = _load_slots(sp)
        slots: dict[str, Any] = doc["slots"]
        cur = slots.get(slot_id)
        if not cur:
            return {"slot_id": slot_id, "released": False, "detail": "not active"}
        if holder_id and cur.get("holder_id") != holder_id:
            raise KsoStateError(
                f"SLOT_HELD_BY_OTHER: slot '{slot_id}' held by '{cur.get('holder_id')}'",
                exit_code=EXIT_LEASE_CONFLICT,
                code="SLOT_HELD_BY_OTHER",
            )
        slots.pop(slot_id, None)
        doc["updated_at"] = _now_iso()
        _atomic_write(sp, doc)
        return {"slot_id": slot_id, "released": True}


def list_slots(cfg: dict[str, Any], window_tag: str) -> dict[str, Any]:
    sp = _slots_path(cfg, window_tag)
    now = time.time()
    doc = _load_slots(sp)
    active = {k: v for k, v in (doc.get("slots") or {}).items() if float(v.get("expires_at", 0.0)) > now}
    return {"window_tag": window_tag, "active_slots": active}


def verify_slot_files(cfg: dict[str, Any], window_tag: str, slot_id: str, changed_files: list[str]) -> dict[str, Any]:
    """Fail-closed parent check ensuring a sub-agent edited ONLY its assigned allowed_files."""
    sp = _slots_path(cfg, window_tag)
    doc = _load_slots(sp)
    cur = (doc.get("slots") or {}).get(slot_id)
    if not cur:
        raise KsoStateError(f"Slot '{slot_id}' is not active", exit_code=EXIT_LEASE_CONFLICT, code="SLOT_NOT_FOUND")
    allowed = [str(f) for f in (cur.get("allowed_files") or [])]
    violations = [cf for cf in changed_files if not any(path_matches_rule(cf, af) for af in allowed)]
    return {
        "slot_id": slot_id,
        "holder_id": cur.get("holder_id"),
        "target_id": cur.get("target_id"),
        "passed": len(violations) == 0,
        "violations": violations,
    }
