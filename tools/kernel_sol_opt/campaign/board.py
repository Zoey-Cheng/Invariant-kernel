# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Single-source-of-truth Board JSON exporter.

Reads directly from authoritative ``state_<window>.json`` files + optional
``plan.json`` + ``gpu_specs.toml`` (never stale ``live_dir`` snapshots), keys
every record strictly by ``(gpu, target_id)``, and writes atomically under a
file lock so external renderers (e.g. ``kernel-sol-opt`` EN/ZH WebGL dashboards)
consume one canonical payload without drift.
"""

from __future__ import annotations

import fcntl
import json
from pathlib import Path
import time
from typing import Any

import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import webbrowser

from tools.kernel_sol_opt.config import CLEARED_STATUSES, atomic_write_text, resolve_cfg_path
from tools.kernel_sol_opt.sol import load_gpu_specs


def _resolve_plan_doc(cfg: dict[str, Any], plan_doc: dict[str, Any] | None) -> dict[str, Any] | None:
    if isinstance(plan_doc, dict):
        return plan_doc
    p_rel = (cfg.get("paths") or {}).get("plan_path")
    if p_rel:
        pp = resolve_cfg_path(cfg, str(p_rel))
        if pp and pp.is_file():
            return json.loads(pp.read_text(encoding="utf-8"))
    return None


def _resolve_state_file(cfg: dict[str, Any], win: dict[str, Any]) -> Path:
    if win.get("state_file"):
        resolved = resolve_cfg_path(cfg, str(win["state_file"]))
        if resolved is not None:
            return resolved
    runs_dir = resolve_cfg_path(cfg, (cfg.get("paths") or {}).get("runs_dir", "./sol_opt_runs")) or Path("./sol_opt_runs")
    return runs_dir / f"state_{win['tag']}.json"


def export_board_json(
    cfg: dict[str, Any],
    *,
    plan_doc: dict[str, Any] | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Build and optionally atomically write the canonical multi-arch board payload."""
    plan = _resolve_plan_doc(cfg, plan_doc)
    specs_overlay = resolve_cfg_path(cfg, (cfg.get("hardware") or {}).get("specs_overlay"))
    specs = load_gpu_specs(overlay_path=specs_overlay)
    gpu_specs_map: dict[str, Any] = specs.get("gpus", {})

    plan_by_id: dict[str, dict[str, Any]] = {}
    if isinstance(plan, dict):
        for c in plan.get("candidates_ordered") or []:
            if isinstance(c, dict) and c.get("id"):
                plan_by_id[str(c["id"])] = c

    per_gpu: dict[str, dict[str, Any]] = {}
    seen_gpu_tid: set[tuple[str, str]] = set()
    status_by_gpu_tid: dict[tuple[str, str], str] = {}

    def _ensure_gpu(gkey: str) -> dict[str, Any]:
        g = gkey.lower()
        if g not in per_gpu:
            per_gpu[g] = {
                "gpu": g,
                "spec": gpu_specs_map.get(g) or {},
                "cleared": 0,
                "total": 0,
                "windows": [],
                "targets": [],
            }
        return per_gpu[g]

    for w in cfg.get("windows") or []:
        tag = str(w["tag"])
        sf = _resolve_state_file(cfg, w)
        st_doc = json.loads(sf.read_text(encoding="utf-8")) if sf.is_file() else {}
        tm = st_doc.get("target_matrix") if isinstance(st_doc.get("target_matrix"), dict) else {}
        lease = st_doc.get("lease") if isinstance(st_doc.get("lease"), dict) else {}
        st_sum = st_doc.get("summary") if isinstance(st_doc.get("summary"), dict) else {}
        s3_ok = bool(st_sum.get("s3_passed", False))

        win_gpus = [str(g).lower() for g in (w.get("gpus") or [])]
        win_targets = list(w.get("targets") or [])

        for gkey in win_gpus:
            gb = _ensure_gpu(gkey)
            w_cleared = 0
            w_total = 0
            for t in win_targets:
                tgpus = [str(x).lower() for x in (t.get("gpus") or win_gpus)]
                if gkey not in tgpus:
                    continue
                tid = str(t["id"])
                w_total += 1
                seen_gpu_tid.add((gkey, tid))
                m_entry = tm.get(f"{tid}::{gkey}") or {}
                j_status = str(m_entry.get("judge_status") or m_entry.get("status") or "QUEUED")
                t_status = str(m_entry.get("status") or "QUEUED")
                cleared = t_status in ("LOCKED", "BLOCKED_EXTERNAL")
                if not cleared and j_status in CLEARED_STATUSES:
                    j_status = "REOPENED"
                if cleared:
                    w_cleared += 1
                status_by_gpu_tid[(gkey, tid)] = j_status if cleared else t_status

                traj = list(m_entry.get("trajectory") or [])
                is3 = str(t.get("category", "single_2d")) == "comm_3d"
                r0_metric = None
                fin_metric = None
                if is3:
                    fin_metric = m_entry.get("best_ratio")
                    r0_metric = next((p.get("ratio") for p in traj if p.get("ratio") is not None), None)
                    if r0_metric is None and fin_metric is not None and m_entry.get("best_speedup"):
                        r0_metric = round(float(fin_metric) * float(m_entry["best_speedup"]), 4)
                else:
                    fin_metric = m_entry.get("best_sol_practical_pct")
                    r0_metric = next((p.get("sol_practical_pct") for p in traj if p.get("sol_practical_pct") is not None), None)

                pmeta = plan_by_id.get(tid) or {}
                gb["targets"].append(
                    {
                        "id": tid,
                        "gpu": gkey,
                        "window": tag,
                        "name": str(t.get("name") or tid),
                        "phase": int(t.get("phase") or pmeta.get("phase") or (4 if is3 else 1)),
                        "depends_targets": list(t.get("depends_targets") or pmeta.get("depends_targets") or []),
                        "category": str(t.get("category", "single_2d")),
                        "dim": "3D" if is3 else "2D",
                        "precision": str(t.get("precision", "bf16")),
                        "track": str(t.get("track", "forward_0ulp")),
                        "l2_regime": str(t.get("l2_regime", "cold_l2")),
                        "small_m_latency": bool(t.get("small_m_latency", False)),
                        "fusion_state": str(t.get("fusion_state") or pmeta.get("fusion_state") or ""),
                        "selection_tier": str(t.get("selection_tier") or pmeta.get("selection_tier") or ""),
                        "oss_role": t.get("oss_role") if t.get("oss_role") is not None else pmeta.get("oss_role"),
                        "direction": str(t.get("direction") or pmeta.get("direction") or ("bwd" if str(t.get("track", "")) == "backward_tol" else "fwd")),
                        "recommended_file": t.get("recommended_file") or pmeta.get("recommended_file"),
                        "gpu_suitability": pmeta.get("gpu_suitability"),
                        "priority": str(t.get("priority", "P1")).upper(),
                        "models": list(pmeta.get("models") or []),
                        "bucket": str(pmeta.get("bucket") or ("fused_3d" if is3 else "base")),
                        "source_kind": str(pmeta.get("source_kind") or ("3d" if is3 else "2d")),
                        "state": t_status,
                        "judge_status": j_status,
                        "cleared": cleared,
                        "r0_metric": r0_metric,
                        "final_metric": fin_metric,
                        "best_speedup": float(m_entry.get("best_speedup", 1.0) or 1.0),
                        "lat_base_us": m_entry.get("latest_lat_base_us"),
                        "lat_cur_us": m_entry.get("latest_lat_cur_us"),
                        "ai": m_entry.get("latest_ai"),
                        "tf": m_entry.get("latest_tf"),
                        "unfused_sol_pct": m_entry.get("unfused_sol_pct"),
                        "fusion_gap_pct": m_entry.get("fusion_gap_pct"),
                        "bottleneck_engine": m_entry.get("bottleneck_engine"),
                        "oss_sota": m_entry.get("oss_sota"),
                        "hypotheses_tried": list(m_entry.get("hypotheses_tried") or []),
                        "trajectory": traj,
                        "depends_files": list(t.get("depends_files") or []),
                    }
                )
            gb["cleared"] += w_cleared
            gb["total"] += w_total
            w_ledger = list(st_doc.get("round_ledger") or [])
            last_rec = w_ledger[-1] if w_ledger else {}
            gb["windows"].append(
                {
                    "tag": tag,
                    "title": str(w.get("title") or tag),
                    "stage": str(st_doc.get("stage") or "UNINITIALIZED"),
                    "campaign_status": str(st_doc.get("campaign_status") or "PENDING"),
                    "cleared": w_cleared,
                    "total": w_total,
                    "rounds": len(w_ledger),
                    "latest_round": last_rec.get("round"),
                    "latest_round_at": last_rec.get("at"),
                    "holder": str(lease.get("session_id") or lease.get("holder") or "idle"),
                    "s3_passed": s3_ok,
                    "depends_windows": list(w.get("depends_windows") or []),
                }
            )

    # Include PLANNED candidates from plan_doc not yet in any window for that GPU
    if isinstance(plan, dict):
        pgpu = str(plan.get("gpu") or (next(iter(per_gpu)) if per_gpu else "b200")).lower()
        gb = _ensure_gpu(pgpu)
        for c in plan.get("candidates_ordered") or []:
            cid = str(c.get("id") or "")
            if not cid or (pgpu, cid) in seen_gpu_tid:
                continue
            is3 = str(c.get("category", "single_2d")) == "comm_3d"
            gb["targets"].append(
                {
                    "id": cid,
                    "gpu": pgpu,
                    "window": "planned",
                    "name": str(c.get("name") or cid),
                    "phase": int(c.get("phase") or (4 if is3 else 1)),
                    "depends_targets": list(c.get("depends_targets") or []),
                    "category": str(c.get("category", "single_2d")),
                    "dim": "3D" if is3 else "2D",
                    "precision": str(c.get("precision", "bf16")),
                    "track": str(c.get("track", "forward_0ulp")),
                    "l2_regime": str(c.get("l2_regime", "cold_l2")),
                    "small_m_latency": bool(c.get("small_m_latency", False)),
                    "fusion_state": str(c.get("fusion_state") or ""),
                    "selection_tier": str(c.get("selection_tier") or ""),
                    "oss_role": c.get("oss_role"),
                    "direction": str(c.get("direction") or ("bwd" if str(c.get("track", "")) == "backward_tol" else "fwd")),
                    "recommended_file": c.get("recommended_file"),
                    "gpu_suitability": c.get("gpu_suitability"),
                    "priority": str(c.get("priority", "P1")).upper(),
                    "models": list(c.get("models") or []),
                    "bucket": str(c.get("bucket") or "base"),
                    "source_kind": str(c.get("source_kind") or "planned"),
                    "state": "PLANNED",
                    "judge_status": "PLANNED",
                    "cleared": False,
                    "r0_metric": None,
                    "final_metric": None,
                    "best_speedup": 1.0,
                    "unfused_sol_pct": None,
                    "oss_sota": None,
                    "trajectory": [],
                    "depends_files": list(c.get("files") or []),
                    "gap_note": str(c.get("gap_note") or ""),
                }
            )

    # Coupling monitor keyed per GPU (for ALL GPUs present in board)
    couplings: list[dict[str, Any]] = []
    if isinstance(plan, dict):
        target_gpus = list(per_gpu.keys()) or [str(plan.get("gpu") or "b200").lower()]
        for gkey in target_gpus:
            for cp in plan.get("couplings_2d_to_3d") or []:
                f2, t3 = str(cp.get("from_2d") or ""), str(cp.get("to_3d") or "")
                s2 = status_by_gpu_tid.get((gkey, f2), "PLANNED")
                s3 = status_by_gpu_tid.get((gkey, t3), "PLANNED")
                needs = (s2 in CLEARED_STATUSES or s2 in ("LOCKED", "BLOCKED_EXTERNAL")) and (
                    s3 not in CLEARED_STATUSES and s3 not in ("LOCKED", "BLOCKED_EXTERNAL")
                )
                couplings.append(
                    {
                        "gpu": gkey,
                        "from_2d": f2,
                        "to_3d": t3,
                        "status_2d": s2,
                        "status_3d": s3,
                        "needs_recheck": needs,
                        "reason": str(cp.get("reason") or ""),
                        "models": list(cp.get("models") or []),
                    }
                )

    models_meta: list[dict[str, Any]] = []
    parallel_specs: dict[str, Any] = {}
    if isinstance(plan, dict):
        for m in plan.get("models") or []:
            if isinstance(m, dict) and m.get("id"):
                models_meta.append({"id": str(m["id"]), "name": str(m.get("name") or m["id"])})
        if isinstance(plan.get("parallel_specs"), dict):
            parallel_specs = dict(plan["parallel_specs"])

    payload = {
        "schema_version": 1,
        "source_of_truth": "state_json_plus_plan",
        "project": str((cfg.get("project") or {}).get("name") or "invariant_kernel"),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_cleared": sum(g["cleared"] for g in per_gpu.values()),
        "total_targets": sum(g["total"] for g in per_gpu.values()),
        "models": models_meta,
        "parallel_specs": parallel_specs,
        "gpus": per_gpu,
        "couplings_2d_to_3d": couplings,
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        lock_p = out_path.parent / f".{out_path.name}.lock"
        with lock_p.open("a+", encoding="utf-8") as lfh:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
            try:
                atomic_write_text(out_path, json.dumps(payload, indent=2) + "\n")
            finally:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
    return payload
_BOARD_TEMPLATE_PATH = Path(__file__).resolve().parent.parent / "data" / "board_template.html"


def render_board_html(board_payload: dict[str, Any], out_path: Path | None = None) -> str:
    """Render a self-contained pure-stdlib HTML dashboard from canonical board_payload."""
    template = _BOARD_TEMPLATE_PATH.read_text(encoding="utf-8")
    safe_json = json.dumps(board_payload, ensure_ascii=False).replace("</", r"<\/")
    html = template.replace("__BOARD_JSON__", safe_json)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        lock_p = out_path.parent / f".{out_path.name}.lock"
        with lock_p.open("a+", encoding="utf-8") as lfh:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
            try:
                atomic_write_text(out_path, html)
            finally:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
    return html


def open_board_html(html_path: Path) -> bool:
    """Launch the generated local HTML board in the user's default browser."""
    return bool(webbrowser.open(html_path.resolve().as_uri()))


def serve_board_html(html_path: Path, *, host: str = "127.0.0.1", port: int = 8766, open_browser: bool = True) -> None:
    """Serve the board directory over stdlib read-only HTTP (local preview only)."""
    directory = str(html_path.resolve().parent)
    handler = functools.partial(SimpleHTTPRequestHandler, directory=directory)
    server = ThreadingHTTPServer((host, int(port)), handler)
    url = f"http://{host}:{port}/{html_path.name}"
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    finally:
        server.server_close()
