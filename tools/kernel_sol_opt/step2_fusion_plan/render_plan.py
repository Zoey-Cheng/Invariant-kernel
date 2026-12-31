# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Self-contained interactive HTML model-panorama review view for Step 2 plans (`plan --html`)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tools.kernel_sol_opt.config import atomic_write_text
from tools.kernel_sol_opt.step2_fusion_plan.scope import is_candidate_deferred

_STAGE_META: tuple[tuple[str, str, str], ...] = (
    ("base_2d", "Base 2D", "单卡基础算子"),
    ("base_3d", "Base 3D", "跨卡基础通信"),
    ("fused_2d", "Fused 2D", "单卡融合算子"),
    ("fused_3d", "Fused 3D", "跨卡融合算子"),
)


def _classify_action(c: dict[str, Any]) -> tuple[str, str]:
    """Bucket a plan candidate into one of 4 review actions: optimize, verify, deferred, skip."""
    st = str(c.get("status") or "").lower()
    suit = c.get("gpu_suitability") if isinstance(c.get("gpu_suitability"), dict) else {}
    force_opt = str(c.get("trigger_action") or "").lower() == "force_optimize"
    if (
        st == "skip"
        or suit.get("arch_compatible") is False
        or str(c.get("base_class") or "").lower() == "small_ref"
        or (str(c.get("experience_verdict") or "") == "rejected_low_roi" and not force_opt)
    ):
        return "skip", "已跳过"
    if is_candidate_deferred(c):
        return "deferred", "待确认猜想"
    if str(c.get("trigger_action") or "").lower() == "verify_new_shapes_only":
        return "verify", "老底座只验"
    return "optimize", "直接开挖"


def _build_plan_view_data(plan: dict[str, Any]) -> dict[str, Any]:
    scope_sel = plan.get("scope_selection") if isinstance(plan.get("scope_selection"), dict) else {}
    models = [str(m["id"] if isinstance(m, dict) else m) for m in (plan.get("models") or ()) if m]
    arch_warns: list[str] = []
    rows: list[dict[str, Any]] = []
    counts = {"optimize": 0, "verify": 0, "deferred": 0, "skip": 0}

    for c in plan.get("candidates_ordered") or ():
        if not isinstance(c, dict) or not c.get("id"):
            continue
        act_key, act_label = _classify_action(c)
        counts[act_key] += 1
        suit = c.get("gpu_suitability") if isinstance(c.get("gpu_suitability"), dict) else {}
        if (aw := suit.get("arch_dispatch_warning")) and str(aw) not in arch_warns:
            arch_warns.append(str(aw))

        tier_raw = str(c.get("selection_tier") or "")
        tier_tag = {"L1_existing": "L1 已有", "L2_oss_pattern": "L2 开源成熟", "L3_ast_rule": "L3 代码猜想", "L3_trace": "L3 实卡热点"}.get(tier_raw, "")
        note_parts: list[str] = []
        if str(c.get("experience_verdict") or "") == "rejected_low_roi" and str(c.get("trigger_action") or "").lower() != "force_optimize":
            note_parts.append("同架构历史实测低收益：自动跳过（--force-opt 可重测）")
        elif act_key == "deferred":
            note_parts.append("未见实卡热点：挂 --trace 或 --force-opt 后派单")
        elif act_key == "verify":
            note_parts.append("多模型共用底座：只验新形状防回归，不改原码")
        elif c.get("skip_reason") == "arch_incompatible":
            note_parts.append("当前芯片架构不支持")
        elif str(c.get("base_class") or "").lower() == "small_ref":
            note_parts.append("轻量 0-ULP 参考核，优先随相邻算子融合")
        elif str(c.get("experience_verdict") or "") == "verified":
            note_parts.append(f"历史实测有效（已升格）：{c.get('experience_note') or ''}".rstrip("："))
        elif c.get("gap_note"):
            note_parts.append(str(c["gap_note"])[:88])

        rows.append({
            "id": str(c["id"]),
            "stage": str(c.get("layer_stage") or "base_2d"),
            "action": act_key,
            "action_label": act_label,
            "tier": tier_tag,
            "precision": str(c.get("precision") or "bf16").upper(),
            "direction": str(c.get("direction") or "fwd").upper(),
            "priority": str(c.get("priority") or "P1").upper(),
            "models": [str(m) for m in (c.get("models") or ())],
            "placement": str(c.get("recommended_file") or c.get("recommended_placement") or ""),
            "note": " · ".join(note_parts),
        })

    act_rank = {"optimize": 0, "deferred": 1, "verify": 2, "skip": 3}
    rows.sort(key=lambda r: (act_rank.get(r["action"], 9), r["priority"], r["id"]))
    return {
        "gpu": str(plan.get("gpu") or "b200"),
        "package": str(plan.get("package") or "invariant_kernel"),
        "scope": str(scope_sel.get("scope") or "arch"),
        "scope_models": list(scope_sel.get("models") or ()),
        "models": models,
        "counts": counts,
        "stages": [{"key": k, "title": t, "sub": s} for k, t, s in _STAGE_META],
        "arch_warnings": arch_warns,
        "rows": rows,
    }


_HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Step 2 改动全景审阅 · __PACKAGE__ (__GPU__)</title>
<style>
:root{
  --bg:#FAF9F5;--card:#FFFFFF;--ink:#1A1A1A;--sub:#5F5E5A;--muted:#888780;--line:#D3D1C7;
  --blue-bg:#E6F1FB;--blue-bd:#185FA5;--blue-tx:#0C447C;
  --amber-bg:#FAEEDA;--amber-bd:#854F0B;--amber-tx:#633806;
  --gray-bg:#F1EFE8;--gray-bd:#5F5E5A;--gray-tx:#444441;
  --skip-bg:#F7F6F2;--skip-bd:#B4B2A9;--skip-tx:#5F5E5A;
}
@media (prefers-color-scheme:dark){
  :root{
    --bg:#18181A;--card:#222226;--ink:#EFEFEF;--sub:#B4B2A9;--muted:#888780;--line:#3A3A40;
    --blue-bg:#0C447C;--blue-bd:#85B7EB;--blue-tx:#E6F1FB;
    --amber-bg:#633806;--amber-bd:#EF9F27;--amber-tx:#FAEEDA;
    --gray-bg:#2C2C2A;--gray-bd:#B4B2A9;--gray-tx:#F1EFE8;
    --skip-bg:#222226;--skip-bd:#5F5E5A;--skip-tx:#9C9C9C;
  }
}
*{box-sizing:border-box}
body{margin:0;padding:24px;background:var(--bg);color:var(--ink);font:400 14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC",sans-serif}
.wrap{max-width:1120px;margin:0 auto}
header{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:flex-end;gap:12px;margin-bottom:16px;padding-bottom:12px;border-bottom:1px solid var(--line)}
h1{margin:0;font-size:20px;font-weight:500;letter-spacing:-0.01em}
.meta{color:var(--sub);font-size:13px;margin-top:4px}
.kpis{display:flex;flex-wrap:wrap;gap:8px}
.kpi{padding:5px 10px;border-radius:8px;font-size:12px;font-weight:500;border:1px solid var(--line)}
.kpi.optimize{background:var(--blue-bg);border-color:var(--blue-bd);color:var(--blue-tx)}
.kpi.verify{background:var(--gray-bg);border-color:var(--gray-bd);color:var(--gray-tx)}
.kpi.deferred{background:var(--amber-bg);border-color:var(--amber-bd);color:var(--amber-tx);border-style:dashed}
.kpi.skip{background:var(--skip-bg);border-color:var(--skip-bd);color:var(--skip-tx);border-style:dotted}
.warn{margin:0 0 14px;padding:10px 12px;border-radius:8px;background:var(--amber-bg);border:1px dashed var(--amber-bd);color:var(--amber-tx);font-size:13px}
.bar{display:flex;flex-direction:column;gap:8px;margin-bottom:16px}
.bar-row{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.pills{display:flex;flex-wrap:wrap;gap:6px}
.pill{padding:4px 10px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--sub);font-size:12px;font-weight:500;cursor:pointer}
.pill.on{background:var(--blue-bg);border-color:var(--blue-bd);color:var(--blue-tx)}
.search{margin-left:auto;padding:5px 10px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--ink);font-size:13px;min-width:220px}
.stage{margin-bottom:18px;background:var(--card);border:1px solid var(--line);border-radius:12px;overflow:hidden}
.stage-hd{display:flex;justify-content:space-between;align-items:center;padding:10px 14px;background:var(--gray-bg);border-bottom:1px solid var(--line)}
.stage-hd h2{margin:0;font-size:14px;font-weight:500}
.stage-hd span{font-size:12px;color:var(--sub)}
.row{display:grid;grid-template-columns:104px minmax(210px,1.15fr) minmax(140px,0.75fr) minmax(290px,1.55fr);gap:10px;align-items:center;padding:9px 14px;border-top:1px solid var(--line)}
.row:first-child{border-top:none}
.badge{display:inline-block;text-align:center;padding:2px 8px;border-radius:6px;font-size:11px;font-weight:500;border:1px solid}
.badge.optimize{background:var(--blue-bg);border-color:var(--blue-bd);color:var(--blue-tx)}
.badge.verify{background:var(--gray-bg);border-color:var(--gray-bd);color:var(--gray-tx)}
.badge.deferred{background:var(--amber-bg);border-color:var(--amber-bd);color:var(--amber-tx);border-style:dashed}
.badge.skip{background:var(--skip-bg);border-color:var(--skip-bd);color:var(--skip-tx);border-style:dotted}
.tid{font:500 13px/1.35 ui-monospace,SFMono-Regular,Menlo,monospace;overflow-wrap:anywhere}
.tags{display:flex;flex-wrap:wrap;gap:4px;margin-top:3px}
.tag{font-size:11px;padding:1px 6px;border-radius:4px;background:var(--gray-bg);color:var(--sub)}
.path{font:400 12px/1.4 ui-monospace,SFMono-Regular,Menlo,monospace;color:var(--sub);overflow-wrap:anywhere}
.note{font-size:12px;color:var(--sub);margin-top:2px}
.empty{padding:14px;color:var(--muted);font-size:13px}
@media (max-width:860px){.row{grid-template-columns:1fr;gap:4px}.search{margin-left:0;width:100%}}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>模型改动全景审阅（Step 2）</h1>
      <div class="meta" id="meta"></div>
    </div>
    <div class="kpis" id="kpis"></div>
  </header>
  <div id="warns"></div>
  <div class="bar">
    <div class="bar-row">
      <div class="pills" id="actPills"></div>
      <input class="search" id="q" type="search" placeholder="筛选算子 / 目录 / 说明...">
    </div>
    <div class="bar-row">
      <div class="pills" id="modPills"></div>
    </div>
  </div>
  <div id="stages"></div>
</div>
<script>
const DATA = __DATA_JSON__;
let curAct = "all", curMod = "all", curQ = "";
const esc = s => String(s||"").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
document.getElementById("meta").textContent =
  `仓库 ${DATA.package} · GPU ${DATA.gpu} · 范围 ${DATA.scope}` +
  (DATA.scope_models.length ? ` (${DATA.scope_models.join(", ")})` : "") +
  ` · 共 ${DATA.rows.length} 项候选`;
document.getElementById("kpis").innerHTML = [
  ["optimize","直接开挖"],["verify","老底座只验"],["deferred","待确认猜想"],["skip","已跳过"]
].map(([k,l]) => `<span class="kpi ${k}">${l} ${DATA.counts[k]||0}</span>`).join("");
document.getElementById("warns").innerHTML = DATA.arch_warnings.map(w => `<div class="warn">架构提醒：${esc(w)}</div>`).join("");

function renderPills(elId, items, cur, onPick){
  const el = document.getElementById(elId);
  el.innerHTML = items.map(([k,l]) => `<button class="pill ${cur===k?"on":""}" data-k="${esc(k)}">${esc(l)}</button>`).join("");
  el.querySelectorAll("button").forEach(b => b.onclick = () => onPick(b.dataset.k));
}
function draw(){
  renderPills("actPills", [["all","全部动作"],["optimize","直接开挖"],["verify","老底座只验"],["deferred","待确认猜想"],["skip","已跳过"]], curAct, k => {curAct=k;draw();});
  renderPills("modPills", [["all","全部模型"], ...DATA.models.map(m => [m,m])], curMod, k => {curMod=k;draw();});
  const ql = curQ.trim().toLowerCase();
  const root = document.getElementById("stages");
  root.innerHTML = DATA.stages.map(st => {
    const list = DATA.rows.filter(r =>
      r.stage === st.key &&
      (curAct === "all" || r.action === curAct) &&
      (curMod === "all" || r.models.includes(curMod)) &&
      (!ql || `${r.id} ${r.placement} ${r.note} ${r.models.join(" ")}`.toLowerCase().includes(ql))
    );
    const body = list.length ? list.map(r => `
      <div class="row">
        <div><span class="badge ${r.action}">${esc(r.action_label)}</span></div>
        <div>
          <div class="tid">${esc(r.id)}</div>
          <div class="tags">
            ${r.tier ? `<span class="tag">${esc(r.tier)}</span>` : ""}
            <span class="tag">${esc(r.precision)}</span>
            <span class="tag">${esc(r.direction)}</span>
            <span class="tag">${esc(r.priority)}</span>
          </div>
        </div>
        <div class="tags">${r.models.length ? r.models.map(m => `<span class="tag">${esc(m)}</span>`).join("") : '<span class="tag">跨模型</span>'}</div>
        <div>
          <div class="path">${esc(r.placement.replace(/^src\/[^/]+\//, ""))}</div>
          ${r.note ? `<div class="note">${esc(r.note)}</div>` : ""}
        </div>
      </div>`).join("") : '<div class="empty">当前筛选无命中项</div>';
    return `<section class="stage"><div class="stage-hd"><h2>${esc(st.title)} · ${esc(st.sub)}</h2><span>${list.length} 项</span></div>${body}</section>`;
  }).join("");
}
document.getElementById("q").addEventListener("input", e => {curQ = e.target.value; draw();});
draw();
</script>
</body>
</html>
"""


def render_plan_html(plan: dict[str, Any], out_path: Path | str | None = None) -> str:
    """Render a self-contained Step 2 model-panorama review HTML from a live plan dict."""
    data = _build_plan_view_data(plan)
    safe_json = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    html = (
        _HTML_TEMPLATE
        .replace("__PACKAGE__", data["package"])
        .replace("__GPU__", data["gpu"])
        .replace("__DATA_JSON__", safe_json)
    )
    if out_path is not None:
        atomic_write_text(Path(out_path).resolve(), html)
    return html
