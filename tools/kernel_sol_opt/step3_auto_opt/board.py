# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Single-source-of-truth Board JSON exporter and self-contained HTML renderer."""
from __future__ import annotations

import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import time
from typing import Any
import webbrowser

from tools.kernel_sol_opt.step3_auto_opt.locks import state_lock
from tools.kernel_sol_opt.config import CLEARED_STATUSES, atomic_write_text, resolve_cfg_path
from tools.kernel_sol_opt.sol import load_gpu_specs

_BOARD_TEMPLATE_PATH = Path(__file__).resolve().parent / "board_template.html"


def _resolve_plan_doc(cfg: dict[str, Any], plan_doc: dict[str, Any] | None) -> dict[str, Any] | None:
    if isinstance(plan_doc, dict):
        return plan_doc
    if (p_rel := (cfg.get("paths") or {}).get("plan_path")) and (pp := resolve_cfg_path(cfg, str(p_rel))) and pp.is_file():
        return json.loads(pp.read_text(encoding="utf-8"))
    return None


def _resolve_state_file(cfg: dict[str, Any], win: dict[str, Any]) -> Path:
    if win.get("state_file") and (res := resolve_cfg_path(cfg, str(win["state_file"]))) is not None:
        return res
    runs_dir = resolve_cfg_path(cfg, (cfg.get("paths") or {}).get("runs_dir", "./sol_opt_runs")) or Path("./sol_opt_runs")
    return runs_dir / f"state_{win['tag']}.json"


def _build_board_target(
    src: dict[str, Any], *, gkey: str, window_tag: str, pmeta: dict[str, Any],
    m_entry: dict[str, Any] | None = None, t_status: str = "PLANNED", j_status: str = "PLANNED",
    cleared: bool = False, r0_metric: Any = None, fin_metric: Any = None,
) -> dict[str, Any]:
    is3, me = str(src.get("category", "single_2d")) == "comm_3d", m_entry or {}
    rec: dict[str, Any] = {
        "id": str(src["id"]), "gpu": gkey, "window": window_tag, "name": str(src.get("name") or src["id"]),
        "phase": int(src.get("phase") or pmeta.get("phase") or (4 if is3 else 1)),
        "depends_targets": list(src.get("depends_targets") or pmeta.get("depends_targets") or ()),
        "category": str(src.get("category", "single_2d")), "dim": "3D" if is3 else "2D",
        "precision": str(src.get("precision", "bf16")), "track": str(src.get("track", "forward_0ulp")),
        "l2_regime": str(src.get("l2_regime", "cold_l2")), "small_m_latency": bool(src.get("small_m_latency", False)),
        "trigger_action": src.get("trigger_action") or me.get("trigger_action") or pmeta.get("trigger_action"),
        "fusion_state": str(src.get("fusion_state") or pmeta.get("fusion_state") or ""),
        "selection_tier": str(src.get("selection_tier") or pmeta.get("selection_tier") or ""),
        "oss_role": src.get("oss_role") if src.get("oss_role") is not None else pmeta.get("oss_role"),
        "direction": str(src.get("direction") or pmeta.get("direction") or ("bwd" if str(src.get("track", "")) == "backward_tol" else "fwd")),
        "recommended_file": src.get("recommended_file") or pmeta.get("recommended_file"),
        "gpu_suitability": pmeta.get("gpu_suitability"), "priority": str(src.get("priority", "P1")).upper(),
        "models": list(pmeta.get("models") or ()), "bucket": str(pmeta.get("bucket") or ("fused_3d" if is3 else "base")),
        "source_kind": str(pmeta.get("source_kind") or ("planned" if window_tag == "planned" else ("3d" if is3 else "2d"))),
        "state": t_status, "judge_status": j_status, "cleared": cleared, "r0_metric": r0_metric, "final_metric": fin_metric,
        "best_speedup": float(me.get("best_speedup", 1.0) or 1.0), "unfused_sol_pct": me.get("unfused_sol_pct"),
        "oss_sota": me.get("oss_sota"), "trajectory": list(me.get("trajectory") or ()),
        "depends_files": list(src.get("depends_files") or src.get("files") or ()),
    }
    if m_entry is not None:
        rec.update({
            "lat_base_us": me.get("latest_lat_base_us"), "lat_cur_us": me.get("latest_lat_cur_us"),
            "ai": me.get("latest_ai"), "tf": me.get("latest_tf"), "fusion_gap_pct": me.get("fusion_gap_pct"),
            "bottleneck_engine": me.get("bottleneck_engine"), "hypotheses_tried": list(me.get("hypotheses_tried") or ()),
        })
    else:
        rec["gap_note"] = str(src.get("gap_note") or "")
    return rec


def export_board_json(cfg: dict[str, Any], *, plan_doc: dict[str, Any] | None = None, out_path: Path | None = None) -> dict[str, Any]:
    plan = _resolve_plan_doc(cfg, plan_doc)
    specs = load_gpu_specs(overlay_path=resolve_cfg_path(cfg, (cfg.get("hardware") or {}).get("specs_overlay"))).get("gpus", {})
    plan_by_id = {str(c["id"]): c for c in ((plan or {}).get("candidates_ordered") or ()) if isinstance(c, dict) and c.get("id")}
    per_gpu: dict[str, dict[str, Any]] = {}
    seen, status_map = set(), {}

    def _gpu_bucket(g: str) -> dict[str, Any]:
        gl = g.lower()
        return per_gpu.setdefault(gl, {"gpu": gl, "spec": specs.get(gl) or {}, "cleared": 0, "total": 0, "windows": [], "targets": []})

    for w in cfg.get("windows") or ():
        tag, sf = str(w["tag"]), _resolve_state_file(cfg, w)
        if sf.is_file():
            with state_lock(sf):
                st_doc = json.loads(sf.read_text(encoding="utf-8"))
        else:
            st_doc = {}
        tm = st_doc.get("target_matrix") if isinstance(st_doc.get("target_matrix"), dict) else {}
        lease = st_doc.get("lease") if isinstance(st_doc.get("lease"), dict) else {}
        st_sum = st_doc.get("summary") if isinstance(st_doc.get("summary"), dict) else {}
        win_gpus = [str(g).lower() for g in (w.get("gpus") or ())] or sorted({str(g).lower() for t in (w.get("targets") or ()) for g in (t.get("gpus") or ())})
        for gkey in win_gpus:
            gb, wc, wt_n = _gpu_bucket(gkey), 0, 0
            for t in w.get("targets") or ():
                if gkey not in [str(x).lower() for x in (t.get("gpus") or win_gpus)]:
                    continue
                tid = str(t["id"])
                wt_n += 1
                seen.add((gkey, tid))
                me = tm.get(f"{tid}::{gkey}") or {}
                t_st = str(me.get("status") or "QUEUED")
                cleared = t_st in ("LOCKED", "BLOCKED_EXTERNAL")
                j_st = str(me.get("judge_status") or t_st)
                if not cleared and j_st in CLEARED_STATUSES:
                    j_st = "REOPENED"
                wc += int(cleared)
                status_map[(gkey, tid)] = j_st if cleared else t_st
                traj = list(me.get("trajectory") or ())
                if str(t.get("category", "single_2d")) == "comm_3d":
                    fin = me.get("best_ratio")
                    r0 = next((p.get("ratio") for p in traj if p.get("ratio") is not None), None)
                    if r0 is None and fin is not None and me.get("best_speedup"):
                        r0 = round(float(fin) * float(me["best_speedup"]), 4)
                else:
                    fin = me.get("best_sol_practical_pct")
                    r0 = next((p.get("sol_practical_pct") for p in traj if p.get("sol_practical_pct") is not None), None)
                gb["targets"].append(_build_board_target(t, gkey=gkey, window_tag=tag, pmeta=plan_by_id.get(tid) or {}, m_entry=me, t_status=t_st, j_status=j_st, cleared=cleared, r0_metric=r0, fin_metric=fin))
            gb["cleared"] += wc
            gb["total"] += wt_n
            ledger = list(st_doc.get("round_ledger") or ())
            last = ledger[-1] if ledger else {}
            gb["windows"].append({
                "tag": tag, "title": str(w.get("title") or tag), "stage": str(st_doc.get("stage") or "UNINITIALIZED"),
                "campaign_status": str(st_doc.get("campaign_status") or "PENDING"), "cleared": wc, "total": wt_n,
                "rounds": len(ledger), "latest_round": last.get("round"), "latest_round_at": last.get("at"),
                "holder": str(lease.get("session_id") or lease.get("holder") or "idle"),
                "s3_passed": bool(st_sum.get("s3_passed", False)), "depends_windows": list(w.get("depends_windows") or ()),
            })

    if isinstance(plan, dict):
        pgpu = str(plan.get("gpu") or (next(iter(per_gpu)) if per_gpu else "b200")).lower()
        gb = _gpu_bucket(pgpu)
        for c in plan.get("candidates_ordered") or ():
            if (cid := str(c.get("id") or "")) and (pgpu, cid) not in seen:
                gb["targets"].append(_build_board_target(c, gkey=pgpu, window_tag="planned", pmeta=c))

    couplings = []
    if isinstance(plan, dict):
        done_set = set(CLEARED_STATUSES) | {"LOCKED", "BLOCKED_EXTERNAL"}
        for gkey in (list(per_gpu.keys()) or [str(plan.get("gpu") or "b200").lower()]):
            for cp in plan.get("couplings_2d_to_3d") or ():
                f2, t3 = str(cp.get("from_2d") or ""), str(cp.get("to_3d") or "")
                s2, s3 = status_map.get((gkey, f2), "PLANNED"), status_map.get((gkey, t3), "PLANNED")
                couplings.append({"gpu": gkey, "from_2d": f2, "to_3d": t3, "status_2d": s2, "status_3d": s3, "needs_recheck": (s2 in done_set and s3 not in done_set), "reason": str(cp.get("reason") or ""), "models": list(cp.get("models") or ())})

    payload = {
        "schema_version": 1, "source_of_truth": "state_json_plus_plan",
        "project": str((cfg.get("project") or {}).get("name") or "invariant_kernel"),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_cleared": sum(g["cleared"] for g in per_gpu.values()),
        "total_targets": sum(g["total"] for g in per_gpu.values()),
        "models": [{"id": str(m["id"]), "name": str(m.get("name") or m["id"])} for m in ((plan or {}).get("models") or ()) if isinstance(m, dict) and m.get("id")],
        "parallel_specs": dict((plan or {}).get("parallel_specs") or {}) if isinstance((plan or {}).get("parallel_specs"), dict) else {},
        "gpus": per_gpu, "couplings_2d_to_3d": couplings,
    }
    if out_path is not None:
        with state_lock(out_path):
            atomic_write_text(out_path, json.dumps(payload, indent=2) + "\n")
    return payload


def render_board_html(board_payload: dict[str, Any], out_path: Path | None = None) -> str:
    html = _BOARD_TEMPLATE_PATH.read_text(encoding="utf-8").replace("__BOARD_JSON__", json.dumps(board_payload, ensure_ascii=False).replace("</", r"<\/"))
    if out_path is not None:
        with state_lock(out_path):
            atomic_write_text(out_path, html)
    return html


def open_board_html(html_path: Path) -> bool:
    return bool(webbrowser.open(html_path.resolve().as_uri()))


def serve_board_html(html_path: Path, *, host: str = "127.0.0.1", port: int = 8766, open_browser: bool = True) -> None:
    server = ThreadingHTTPServer((host, int(port)), functools.partial(SimpleHTTPRequestHandler, directory=str(html_path.resolve().parent)))
    if open_browser:
        webbrowser.open(f"http://{host}:{port}/{html_path.name}")
    try:
        server.serve_forever()
    finally:
        server.server_close()
