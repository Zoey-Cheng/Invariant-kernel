# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Pure-stdlib interactive HTML board generator for ``tools.kernel_sol_opt``.

Reads the single-source ``board.json`` payload produced by ``board_export.py``
and atomically writes a self-contained ``board_live.html`` featuring:
- Top-level GPU architecture switcher (B200 / GB300 / H100 / H20 / custom)
- Window progress, S3 release gate status, and 2D->3D coupling monitor
- 2D Roofline SVG + per-target SOL/Unfused/SOTA bars with track & form filters
- Interactive 3D Overlap canvas + per-target ratio cards
- Optional local browser launch (``--open``) or stdlib read-only HTTP preview
"""

from __future__ import annotations

import fcntl
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any
import webbrowser

from tools.kernel_sol_opt._io import atomic_write_text

_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SOL Optimization Live Board</title>
<style>
  :root {
    --bg: #FAF9F5; --card: #FFFFFF; --ink: #1F1E1D; --sub: #5F5E5A;
    --line: #D3D1C7; --gray50: #F1EFE8;
    --blue50: #E6F1FB; --blue200: #85B7EB; --blue600: #185FA5; --blue800: #0C447C;
    --purp50: #EEEDFE; --purp200: #AFA9EC; --purp600: #534AB7; --purp800: #3C3489;
    --cor50: #FAECE7; --cor200: #F0997B; --cor600: #993C1D; --cor800: #712B13;
    --amb50: #FAEEDA; --amb200: #EF9F27; --amb600: #854F0B; --amb800: #633806;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", sans-serif; background: var(--bg); color: var(--ink); line-height: 1.45; }
  .wrap { max-width: 1360px; margin: 0 auto; padding: 18px 20px 28px; }
  .hdr { display: flex; justify-content: space-between; align-items: flex-end; gap: 14px; flex-wrap: wrap; border-bottom: 1px solid var(--line); padding-bottom: 12px; margin-bottom: 14px; }
  .hdr h1 { font-size: 19px; font-weight: 500; }
  .hdr .meta { font-size: 12px; color: var(--sub); margin-top: 3px; }
  .gpu-bar { display: flex; gap: 6px; flex-wrap: wrap; }
  .gbtn, .tbtn, .fbtn {
    border: 1px solid var(--line); background: var(--card); color: var(--sub);
    font-size: 12px; font-weight: 500; padding: 5px 12px; border-radius: 6px; cursor: pointer;
  }
  .gbtn.on { background: var(--blue50); border-color: var(--blue600); color: var(--blue800); }
  .tbtn.on { background: var(--purp50); border-color: var(--purp600); color: var(--purp800); }
  .fbtn.on { background: var(--gray50); border-color: var(--ink); color: var(--ink); }
  .kpi-row { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 10px; margin-bottom: 14px; }
  .kpi { background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 10px 12px; }
  .kpi .lbl { font-size: 11px; color: var(--sub); }
  .kpi .val { font-size: 20px; font-weight: 500; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .kpi .sub { font-size: 11px; color: var(--sub); margin-top: 2px; }
  .tabs { display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 12px; }
  .tab-grp, .flt-grp { display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
  .panel { display: none; }
  .panel.on { display: block; }
  .split { display: grid; grid-template-columns: minmax(0, 1.05fr) minmax(0, 1fr); gap: 14px; align-items: start; }
  @media (max-width: 980px) { .split { grid-template-columns: 1fr; } }
  .card { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 14px; }
  .card h2 { font-size: 14px; font-weight: 500; margin-bottom: 10px; color: var(--ink); }
  .win-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 10px; margin-bottom: 14px; }
  .win-box { border: 1px solid var(--line); border-radius: 8px; padding: 10px 12px; background: var(--bg); }
  .win-top { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
  .pill { display: inline-block; font-size: 10.5px; font-weight: 500; padding: 1px 7px; border-radius: 4px; border: 1px solid var(--line); background: var(--gray50); color: var(--sub); }
  .pill-ok { background: var(--blue50); border-color: var(--blue200); color: var(--blue800); }
  .pill-act { background: var(--purp50); border-color: var(--purp200); color: var(--purp800); }
  .pill-warn { background: var(--amb50); border-color: var(--amb200); color: var(--amb800); }
  .pill-err { background: var(--cor50); border-color: var(--cor200); color: var(--cor800); }
  .bar-bg { height: 8px; background: var(--gray50); border-radius: 4px; overflow: hidden; margin: 7px 0 5px; position: relative; }
  .bar-fg { height: 100%; background: var(--blue600); border-radius: 4px; }
  .sol-list { display: flex; flex-direction: column; gap: 8px; max-height: 540px; overflow-y: auto; padding-right: 4px; }
  .sol-item { border: 1px solid var(--line); border-radius: 8px; padding: 9px 11px; background: #FCFCFA; }
  .sol-hd { display: flex; justify-content: space-between; align-items: center; gap: 8px; font-size: 12px; }
  .sol-name { font-weight: 500; }
  .sol-sub { font-size: 11px; color: var(--sub); margin-top: 2px; display: flex; gap: 10px; flex-wrap: wrap; }
  .sol-track { height: 12px; background: var(--gray50); border-radius: 6px; position: relative; margin-top: 6px; overflow: visible; }
  .sol-fill { height: 100%; border-radius: 6px; background: var(--blue600); }
  .sol-fill.fused { background: var(--purp600); }
  .mark-92 { position: absolute; top: -2px; bottom: -2px; left: 92%; width: 1.5px; background: var(--ink); }
  .mark-unf { position: absolute; top: -3px; bottom: -3px; width: 2px; background: var(--purp600); }
  .tbl { width: 100%; border-collapse: collapse; font-size: 11.5px; }
  .tbl th, .tbl td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--line); }
  .tbl th { background: var(--gray50); color: var(--sub); font-weight: 500; }
  canvas { width: 100%; height: 340px; display: block; border: 1px solid var(--line); border-radius: 8px; background: var(--bg); cursor: grab; }
  svg { width: 100%; height: auto; display: block; }
  /* Dependency Butterfly Topology Tab */
  .topo-stage { position: relative; background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 12px; overflow: hidden; }
  #topo-svg { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; z-index: 1; }
  .topo-grid { position: relative; z-index: 2; display: grid; grid-template-columns: minmax(0,1.35fr) 36px minmax(0,0.85fr) 36px minmax(0,1.15fr); align-items: stretch; }
  @media (max-width: 960px) { .topo-grid { grid-template-columns: 1fr; gap: 10px; } .topo-gap, #topo-svg { display: none; } }
  .topo-col { display: flex; flex-direction: column; gap: 6px; min-width: 0; }
  .topo-hd { font-size: 11.5px; font-weight: 500; display: flex; justify-content: space-between; color: var(--sub); padding: 0 2px; }
  .topo-zone { flex: 1; background: var(--bg); border: 1px dashed var(--line); border-radius: 8px; padding: 8px; display: flex; flex-direction: column; gap: 8px; min-width: 0; }
  .topo-grp { background: var(--card); border: 1px solid var(--line); border-radius: 6px; padding: 7px; display: flex; flex-direction: column; gap: 5px; }
  .topo-grp-hd { font-size: 11px; font-weight: 500; color: var(--blue800); display: flex; justify-content: space-between; }
  .topo-grp-hd.amb { color: var(--amb800); } .topo-grp-hd.purp { color: var(--purp800); } .topo-grp-hd.cor { color: var(--cor800); }
  .topo-pills { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 5px; max-height: 290px; overflow-y: auto; padding-right: 2px; }
  .tpill, .tmodel, .trow {
    font-family: inherit; text-align: left; cursor: pointer; border-radius: 6px;
    border: 1px solid var(--line); background: var(--bg); color: var(--ink); transition: all .12s;
  }
  .tpill { padding: 5px 7px; font-size: 11px; display: flex; justify-content: space-between; align-items: center; gap: 4px; min-width: 0; }
  .tpill span:first-child { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .tpill.ast { background: var(--amb50); border-style: dashed; border-color: var(--amb200); color: var(--amb800); }
  .tpill:hover, .tpill.hi { background: var(--blue50); border-color: var(--blue600); color: var(--blue800); border-style: solid; }
  .tpill.active { background: var(--blue600); border-color: var(--blue800); color: #FFF; border-style: solid; }
  .tmodel { padding: 7px 9px; display: flex; flex-direction: column; gap: 2px; background: var(--card); }
  .tmodel strong { font-size: 11.5px; font-weight: 500; }
  .tmodel small { font-size: 10px; color: var(--sub); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .tmodel:hover, .tmodel.hi { background: var(--purp50); border-color: var(--purp600); color: var(--purp800); }
  .tmodel.active { background: var(--purp600); border-color: var(--purp800); color: #FFF; }
  .tmodel.active small { color: rgba(255,255,255,.85); }
  .trow { padding: 6px 8px; display: flex; justify-content: space-between; align-items: center; gap: 6px; font-size: 11px; }
  .trow:hover, .trow.hi { background: var(--cor50); border-color: var(--cor600); color: var(--cor800); }
  .trow.active { background: var(--cor600); border-color: var(--cor800); color: #FFF; }
  .trow.reopen { background: #FCEBEB; border: 1.5px dashed #A32D2D; color: #791F1F; }
  .tpill.dim, .tmodel.dim, .trow.dim { opacity: 0.22; }
  .topo-ins { margin-top: 10px; background: var(--card); border: 1px solid var(--line); border-left: 3.5px solid var(--blue600); border-radius: 8px; padding: 9px 12px; font-size: 11.5px; display: flex; justify-content: space-between; gap: 10px; flex-wrap: wrap; align-items: center; }
</style>
</head>
<body>
<div class="wrap">
  <div class="hdr">
    <div>
      <h1 id="proj-title">SOL Optimization Live Board</h1>
      <div class="meta" id="proj-meta">Loading canonical board.json...</div>
    </div>
    <div class="gpu-bar" id="gpu-bar"></div>
  </div>

  <div class="kpi-row" id="kpi-row"></div>

  <div class="tabs">
    <div class="tab-grp">
      <button class="tbtn on" data-tab="overview">Windows &amp; Couplings</button>
      <button class="tbtn" data-tab="topo">Dependency Topology (2D ↔ 3D)</button>
      <button class="tbtn" data-tab="d2">2D Roofline &amp; SOL Bars</button>
      <button class="tbtn" data-tab="d3">3D Overlap &amp; Roof</button>
    </div>
    <div class="flt-grp" id="flt-grp">
      <button class="fbtn on" data-track="all">All Tracks</button>
      <button class="fbtn" data-track="forward_0ulp">Forward 0-ULP</button>
      <button class="fbtn" data-track="backward_tol">Backward Tol</button>
      <button class="fbtn on" data-form="all">Single + Fused</button>
      <button class="fbtn" data-form="single">Single / Comm</button>
      <button class="fbtn" data-form="fused">Fused Only</button>
    </div>
  </div>

  <div id="tab-overview" class="panel on">
    <div class="card" style="margin-bottom:14px;">
      <h2>Active Windows &amp; S3 Release Gates</h2>
      <div class="win-grid" id="win-grid"></div>
    </div>
    <div class="card">
      <h2>2D -&gt; 3D Coupling Recheck Monitor</h2>
      <table class="tbl">
        <thead><tr><th>2D Base</th><th>3D Coupled Target</th><th>2D Status</th><th>3D Status</th><th>Recheck</th><th>Reason</th></tr></thead>
        <tbody id="coup-body"></tbody>
      </table>
    </div>
  </div>

  <div id="tab-topo" class="panel">
    <div class="topo-stage" id="topo-stage">
      <svg id="topo-svg" xmlns="http://www.w3.org/2000/svg"></svg>
      <div class="topo-grid">
        <div class="topo-col">
          <div class="topo-hd"><span>2D Base &amp; Fused Targets</span><span>Click for impact</span></div>
          <div class="topo-zone" id="topo-left"></div>
        </div>
        <div class="topo-gap"></div>
        <div class="topo-col">
          <div class="topo-hd"><span>Models (Parallelism)</span><span>Drives 3D</span></div>
          <div class="topo-zone" id="topo-mid"></div>
        </div>
        <div class="topo-gap"></div>
        <div class="topo-col">
          <div class="topo-hd"><span>3D Comm &amp; 3D Fused</span><span>Coupled reopen</span></div>
          <div class="topo-zone" id="topo-right"></div>
        </div>
      </div>
    </div>
    <div class="topo-ins" id="topo-ins">Click any 2D target, model, or 3D target to inspect live AST dependencies and coupled 3D reopen edges.</div>
  </div>

  <div id="tab-d2" class="panel">
    <div class="split">
      <div class="card">
        <h2>2D Practical SOL vs Unfused Floor (Target &gt;= 92%)</h2>
        <div id="svg-2d"></div>
      </div>
      <div class="card">
        <h2>2D Target SOL Bars</h2>
        <div class="sol-list" id="list-2d"></div>
      </div>
    </div>
  </div>

  <div id="tab-d3" class="panel">
    <div class="split">
      <div class="card">
        <h2>3D Overlap Roof (Drag to Rotate)</h2>
        <canvas id="canvas-3d" width="600" height="340"></canvas>
      </div>
      <div class="card">
        <h2>3D Comm &amp; Overlap Targets (Lower Ratio is Better)</h2>
        <div class="sol-list" id="list-3d"></div>
      </div>
    </div>
  </div>
</div>

<script>
const BOARD = __BOARD_JSON__;
const GPUS = Object.keys(BOARD.gpus || {});
let curGpu = GPUS[0] || "";
let curTab = "overview";
let fltTrack = "all";
let fltForm = "all";
let topoSel = null;
let rotYaw = -0.62, rotPitch = 0.42, dragging = false, lastX = 0, lastY = 0;

function esc(s) {
  return String(s == null ? "" : s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
}
function pillClass(st) {
  const u = String(st || "").toUpperCase();
  if (["LOCKED","DONE_SOL","DONE_LATENCY_FLOOR","DONE_WALL","DONE_BUDGET"].includes(u)) return "pill pill-ok";
  if (["ACTIVE","OPEN","PROFILE_DEEP_DIVE"].includes(u)) return "pill pill-act";
  if (["REOPEN","REOPENED","BUDGET_ESCALATE","BLOCKED_EXTERNAL"].includes(u)) return "pill pill-warn";
  if (["REGRESSION","FLOOR_INVALIDATED"].includes(u)) return "pill pill-err";
  return "pill";
}
function isFusedTarget(t) {
  const c = String(t.category || "");
  const id = String(t.id || "").toLowerCase();
  return c === "onchip_coupled" || id.startsWith("fuse2d_") || id.startsWith("fuse3d_") || id.startsWith("fused3d_") || id.startsWith("auto_fuse");
}
function filterTargets(list) {
  return list.filter(t => {
    if (fltTrack !== "all" && t.track !== fltTrack) return false;
    if (fltForm === "fused" && !isFusedTarget(t)) return false;
    if (fltForm === "single" && isFusedTarget(t)) return false;
    return true;
  });
}

function renderAll() {
  document.getElementById("proj-title").textContent = `${BOARD.project || "sol_opt"} · 2D/3D SOL Live Board`;
  document.getElementById("proj-meta").textContent =
    `Cleared ${BOARD.total_cleared || 0}/${BOARD.total_targets || 0} across ${GPUS.length} GPU(s) · Updated ${BOARD.generated_at || "-"}`;

  const gbar = document.getElementById("gpu-bar");
  gbar.innerHTML = GPUS.map(g => {
    const gb = BOARD.gpus[g];
    return `<button class="gbtn ${g===curGpu?"on":""}" data-g="${esc(g)}">${esc(g.toUpperCase())} (${gb.cleared}/${gb.total})</button>`;
  }).join("");
  gbar.querySelectorAll(".gbtn").forEach(b => b.addEventListener("click", () => { curGpu = b.dataset.g; renderAll(); }));

  const gb = BOARD.gpus[curGpu] || { spec: {}, windows: [], targets: [], cleared: 0, total: 0 };
  const sp = gb.spec || {};
  const t2d = filterTargets((gb.targets || []).filter(t => t.dim === "2D"));
  const t3d = filterTargets((gb.targets || []).filter(t => t.dim === "3D"));
  const cleared2d = t2d.filter(t => t.cleared).length;
  const cleared3d = t3d.filter(t => t.cleared).length;
  const s3Ready = (gb.windows || []).filter(w => w.s3_passed).length;

  document.getElementById("kpi-row").innerHTML = [
    { lbl: "GPU Cleared", val: `${gb.cleared}/${gb.total}`, sub: `${sp.arch || "-"} · ${sp.sm_count || "-"} SMs` },
    { lbl: "2D Targets", val: `${cleared2d}/${t2d.length}`, sub: `HBM ${sp.hbm_bw_practical_tb_s || "-"} TB/s · BF16 ${sp.bf16_tc_practical_tflops || "-"} TF` },
    { lbl: "3D Targets", val: `${cleared3d}/${t3d.length}`, sub: `NVLink ${sp.nvlink_practical_gb_s || "-"} GB/s · IB ${sp.ib_practical_gb_s || "-"} GB/s` },
    { lbl: "S3 Gates Passed", val: `${s3Ready}/${(gb.windows || []).length}`, sub: `L2 ${sp.l2_mb || "-"} MB · L2 BW ${sp.l2_bw_practical_tb_s || "-"} TB/s` }
  ].map(k => `<div class="kpi"><div class="lbl">${k.lbl}</div><div class="val">${k.val}</div><div class="sub">${k.sub}</div></div>`).join("");

  document.getElementById("win-grid").innerHTML = (gb.windows || []).map(w => {
    const pct = w.total > 0 ? Math.round((w.cleared / w.total) * 100) : 0;
    return `<div class="win-box">
      <div class="win-top"><strong>${esc(w.tag)}</strong><span class="${w.s3_passed?"pill pill-ok":"pill pill-act"}">${esc(w.stage)}</span></div>
      <div class="bar-bg"><div class="bar-fg" style="width:${pct}%"></div></div>
      <div class="sol-sub"><span>Cleared ${w.cleared}/${w.total} (${pct}%)</span><span>Rounds: ${w.rounds}</span><span>S3: ${w.s3_passed?"PASS":"PENDING"}</span></div>
    </div>`;
  }).join("") || "<div style='font-size:12px;color:#5F5E5A'>No windows initialized yet.</div>";

  const coups = (BOARD.couplings_2d_to_3d || []).filter(c => c.gpu === curGpu);
  document.getElementById("coup-body").innerHTML = coups.map(c => `<tr>
    <td>${esc(c.from_2d)}</td><td>${esc(c.to_3d)}</td>
    <td><span class="${pillClass(c.status_2d)}">${esc(c.status_2d)}</span></td>
    <td><span class="${pillClass(c.status_3d)}">${esc(c.status_3d)}</span></td>
    <td><span class="${c.needs_recheck?"pill pill-warn":"pill"}">${c.needs_recheck?"RECHECK":"OK"}</span></td>
    <td>${esc(c.reason)}</td>
  </tr>`).join("") || "<tr><td colspan='6' style='color:#5F5E5A'>No 2D-&gt;3D couplings recorded.</td></tr>";

  renderTopo(gb, coups);
  render2D(t2d);
  render3D(t3d);
}

function renderTopo(gb, coups) {
  const targets = gb.targets || [];
  const t2d = targets.filter(t => t.dim === "2D");
  const t3d = targets.filter(t => t.dim === "3D");
  const p1 = t2d.filter(t => Number(t.phase || 1) <= 2);
  const p3 = t2d.filter(t => Number(t.phase || 1) >= 3);
  const p4 = t3d.filter(t => Number(t.phase || 4) === 4);
  const p5 = t3d.filter(t => Number(t.phase || 4) >= 5);

  const modelSet = new Map();
  (BOARD.models || []).forEach(m => modelSet.set(m.id, m.name || m.id));
  targets.forEach(t => (t.models || []).forEach(mid => { if (!modelSet.has(mid)) modelSet.set(mid, mid); }));
  const models = [...modelSet.entries()].map(([id, name]) => ({ id, name }));
  const pSpecs = BOARD.parallel_specs || {};

  const coupleMap = {};
  const revCoupleMap = {};
  (coups || []).forEach(c => {
    (coupleMap[c.from_2d] = coupleMap[c.from_2d] || new Set()).add(c.to_3d);
    (revCoupleMap[c.to_3d] = revCoupleMap[c.to_3d] || new Set()).add(c.from_2d);
  });

  const fmtPar = mid => {
    const sp = pSpecs[mid];
    if (!sp) return "2D / Auto";
    const parts = [];
    if (sp.tp > 1) parts.push(`TP${sp.tp}`);
    if (sp.ep > 1) parts.push(`EP${sp.ep}`);
    if (sp.nnodes > 1) parts.push(`${sp.nnodes}N`);
    if (sp.fsdp > 1) parts.push(`FSDP${sp.fsdp}`);
    if (sp.sp > 1) parts.push(`SP${sp.sp}`);
    if (sp.cp > 1) parts.push(`CP${sp.cp}`);
    return parts.length ? parts.join(" · ") : "TP1 · Single";
  };

  const renderGroup = (title, cls, items) => {
    if (!items.length) return "";
    return `<div class="topo-grp"><div class="topo-grp-hd ${cls}"><span>${esc(title)}</span><span>${items.length}</span></div>
      <div class="topo-pills">${items.map(t => {
        const isAst = String(t.id || "").startsWith("auto_fuse");
        return `<button class="tpill ${isAst?"ast":""}" data-t2="${esc(t.id)}" type="button">
          <span title="${esc(t.id)}">${esc(t.id)}</span>
          <span class="${pillClass(t.state)}">${esc((t.models||[]).length)}m</span>
        </button>`;
      }).join("")}</div></div>`;
  };
  document.getElementById("topo-left").innerHTML =
    renderGroup("Phase 1–2 · 2D Base & Exclusive", "", p1) +
    renderGroup("Phase 3 · 2D Fused & AST Candidates", "amb", p3) ||
    "<div style='font-size:11.5px;color:#5F5E5A'>No 2D targets in plan.</div>";

  document.getElementById("topo-mid").innerHTML = models.map(m =>
    `<button class="tmodel" data-tm="${esc(m.id)}" type="button"><strong>${esc(m.name)}</strong><small>${esc(fmtPar(m.id))}</small></button>`
  ).join("") || "<div style='font-size:11.5px;color:#5F5E5A'>Run plan.json to populate models.</div>";

  const renderRGroup = (title, cls, items) => {
    if (!items.length) return "";
    return `<div class="topo-grp"><div class="topo-grp-hd ${cls}"><span>${esc(title)}</span><span>${items.length}</span></div>
      ${items.map(t => `<button class="trow" data-t3="${esc(t.id)}" type="button">
        <span>${esc(t.id)}</span><span class="${pillClass(t.state)}">${esc(t.state)}</span>
      </button>`).join("")}</div>`;
  };
  document.getElementById("topo-right").innerHTML =
    renderRGroup("Phase 4 · 3D Comm Base", "purp", p4) +
    renderRGroup("Phase 5 · 3D Comm+Compute Fuse", "cor", p5) ||
    "<div style='font-size:11.5px;color:#5F5E5A'>No 3D targets in plan.</div>";

  const byTid = Object.fromEntries(targets.map(t => [t.id, t]));
  const stage = document.getElementById("topo-stage");
  const svg = document.getElementById("topo-svg");
  const ins = document.getElementById("topo-ins");

  function applyTopoHighlight() {
    const lEls = stage.querySelectorAll("[data-t2]");
    const mEls = stage.querySelectorAll("[data-tm]");
    const rEls = stage.querySelectorAll("[data-t3]");
    lEls.forEach(e => e.classList.remove("active","hi","dim"));
    mEls.forEach(e => e.classList.remove("active","hi","dim"));
    rEls.forEach(e => e.classList.remove("active","hi","dim","reopen"));

    if (topoSel) {
      if (topoSel.kind === "2d" && byTid[topoSel.id]) {
        const t = byTid[topoSel.id];
        const hitM = new Set(t.models || []);
        const hit3 = coupleMap[t.id] || new Set();
        lEls.forEach(e => e.classList.add(e.dataset.t2 === t.id ? "active" : "dim"));
        mEls.forEach(e => e.classList.add(hitM.has(e.dataset.tm) ? "hi" : "dim"));
        rEls.forEach(e => e.classList.add(hit3.has(e.dataset.t3) ? "reopen" : "dim"));
        ins.innerHTML = `<span><strong>${esc(t.id)}</strong> · Phase ${esc(t.phase)} · State <span class="${pillClass(t.state)}">${esc(t.state)}</span> · Coupled 3D reopen: <code>${esc([...hit3].join(", ") || "none")}</code></span>`;
      } else if (topoSel.kind === "model") {
        const mid = topoSel.id;
        mEls.forEach(e => e.classList.add(e.dataset.tm === mid ? "active" : "dim"));
        lEls.forEach(e => e.classList.add(((byTid[e.dataset.t2]||{}).models||[]).includes(mid) ? "hi" : "dim"));
        rEls.forEach(e => e.classList.add(((byTid[e.dataset.t3]||{}).models||[]).includes(mid) ? "hi" : "dim"));
        ins.innerHTML = `<span><strong>Model ${esc(mid)}</strong> · Parallelism: <code>${esc(fmtPar(mid))}</code></span>`;
      } else if (topoSel.kind === "3d" && byTid[topoSel.id]) {
        const t = byTid[topoSel.id];
        const hitM = new Set(t.models || []);
        const up2 = new Set([...(revCoupleMap[t.id] || []), ...(t.depends_targets || [])]);
        rEls.forEach(e => e.classList.add(e.dataset.t3 === t.id ? "active" : "dim"));
        mEls.forEach(e => e.classList.add(hitM.has(e.dataset.tm) ? "hi" : "dim"));
        lEls.forEach(e => e.classList.add(up2.has(e.dataset.t2) ? "hi" : "dim"));
        ins.innerHTML = `<span><strong>${esc(t.id)}</strong> · Phase ${esc(t.phase)} · State <span class="${pillClass(t.state)}">${esc(t.state)}</span> · Upstream 2D: <code>${esc([...up2].join(", ") || "none")}</code></span>`;
      }
    } else {
      ins.textContent = "Click any 2D target, model, or 3D target to inspect live AST dependencies and coupled 3D reopen edges.";
    }

    if (stage.offsetParent === null) return;
    const sr = stage.getBoundingClientRect();
    svg.setAttribute("viewBox", `0 0 ${sr.width} ${sr.height}`);
    const mPos = {};
    mEls.forEach(e => {
      const r = e.getBoundingClientRect();
      mPos[e.dataset.tm] = { lx: r.left - sr.left, rx: r.right - sr.left, y: r.top - sr.top + r.height / 2 };
    });
    const out = [];
    const bez = (x1, y1, x2, y2, col, op, sw, dash) => {
      const dx = Math.abs(x2 - x1) * 0.45;
      out.push(`<path d="M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${(x1+dx).toFixed(1)} ${y1.toFixed(1)}, ${(x2-dx).toFixed(1)} ${y2.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}" fill="none" stroke="${col}" stroke-opacity="${op}" stroke-width="${sw}" ${dash?'stroke-dasharray="4 3"':''}/>`);
    };
    const lzRight = document.getElementById("topo-left").getBoundingClientRect().right - sr.left;
    lEls.forEach(e => {
      const t = byTid[e.dataset.t2]; if (!t) return;
      const r = e.getBoundingClientRect();
      const x1 = lzRight, y1 = r.top - sr.top + r.height / 2;
      (t.models || []).forEach(mid => {
        const mp = mPos[mid]; if (!mp) return;
        const on = !topoSel || (topoSel.kind === "2d" && topoSel.id === t.id) || (topoSel.kind === "model" && topoSel.id === mid) || (topoSel.kind === "3d" && (revCoupleMap[topoSel.id]||new Set()).has(t.id) && ((byTid[topoSel.id]||{}).models||[]).includes(mid));
        if (on) bez(x1, y1, mp.lx, mp.y, "#185FA5", topoSel ? 0.72 : 0.14, topoSel ? 1.6 : 0.9, String(t.id).startsWith("auto_fuse"));
      });
    });
    rEls.forEach(e => {
      const t = byTid[e.dataset.t3]; if (!t) return;
      const r = e.getBoundingClientRect();
      const x2 = r.left - sr.left, y2 = r.top - sr.top + r.height / 2;
      const isRe = topoSel && topoSel.kind === "2d" && (coupleMap[topoSel.id]||new Set()).has(t.id);
      (t.models || []).forEach(mid => {
        const mp = mPos[mid]; if (!mp) return;
        const on = !topoSel || (topoSel.kind === "3d" && topoSel.id === t.id) || (topoSel.kind === "model" && topoSel.id === mid) || (isRe && ((byTid[topoSel.id]||{}).models||[]).includes(mid));
        if (on) bez(mp.rx, mp.y, x2, y2, isRe ? "#A32D2D" : "#993C1D", topoSel ? 0.78 : 0.15, topoSel ? 1.7 : 0.9, isRe);
      });
    });
    svg.innerHTML = out.join("");
  }

  stage.querySelectorAll("[data-t2]").forEach(e => e.onclick = () => {
    topoSel = (topoSel && topoSel.kind === "2d" && topoSel.id === e.dataset.t2) ? null : { kind: "2d", id: e.dataset.t2 };
    applyTopoHighlight();
  });
  stage.querySelectorAll("[data-tm]").forEach(e => e.onclick = () => {
    topoSel = (topoSel && topoSel.kind === "model" && topoSel.id === e.dataset.tm) ? null : { kind: "model", id: e.dataset.tm };
    applyTopoHighlight();
  });
  stage.querySelectorAll("[data-t3]").forEach(e => e.onclick = () => {
    topoSel = (topoSel && topoSel.kind === "3d" && topoSel.id === e.dataset.t3) ? null : { kind: "3d", id: e.dataset.t3 };
    applyTopoHighlight();
  });
  applyTopoHighlight();
}

function render2D(list) {
  const W = 580, H = 340, padL = 48, padR = 20, padT = 20, padB = 34;
  const pw = W - padL - padR, ph = H - padT - padB;
  const measured = list.filter(t => t.final_metric != null);
  const y92 = padT + ph * (1 - 0.92);
  let dots = "";
  measured.forEach((t, idx) => {
    const x = padL + ((idx + 0.5) / Math.max(1, measured.length)) * pw;
    const fin = Math.max(0, Math.min(105, Number(t.final_metric)));
    const y = padT + ph * (1 - fin / 105);
    const col = isFusedTarget(t) ? "#534AB7" : "#185FA5";
    if (t.r0_metric != null) {
      const y0 = padT + ph * (1 - Math.max(0, Math.min(105, Number(t.r0_metric))) / 105);
      dots += `<line x1="${x.toFixed(1)}" y1="${y0.toFixed(1)}" x2="${x.toFixed(1)}" y2="${y.toFixed(1)}" stroke="${col}" stroke-opacity="0.45" stroke-width="1.5"/>`;
      dots += `<circle cx="${x.toFixed(1)}" cy="${y0.toFixed(1)}" r="3.2" fill="#FFFFFF" stroke="${col}" stroke-width="1.2"/>`;
    }
    dots += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="5" fill="${col}"><title>${esc(t.id)}: ${fin.toFixed(1)}% practical SOL</title></circle>`;
    dots += `<text x="${x.toFixed(1)}" y="${(y-8).toFixed(1)}" font-size="9.5" fill="#444441" text-anchor="middle">#${idx+1}</text>`;
  });
  document.getElementById("svg-2d").innerHTML = `<svg viewBox="0 0 ${W} ${H}">
    <rect x="0" y="0" width="${W}" height="${H}" fill="#FAF9F5" rx="6"/>
    <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H-padB}" stroke="#888780"/>
    <line x1="${padL}" y1="${H-padB}" x2="${W-padR}" y2="${H-padB}" stroke="#888780"/>
    <line x1="${padL}" y1="${y92.toFixed(1)}" x2="${W-padR}" y2="${y92.toFixed(1)}" stroke="#993C1D" stroke-dasharray="5 4" stroke-width="1.2"/>
    <text x="${W-padR-4}" y="${(y92-5).toFixed(1)}" font-size="10.5" fill="#712B13" text-anchor="end">92% DONE_SOL</text>
    <text x="14" y="${padT+8}" font-size="10" fill="#5F5E5A">105%</text>
    <text x="18" y="${H-padB}" font-size="10" fill="#5F5E5A">0%</text>
    ${dots || `<text x="${W/2}" y="${H/2}" font-size="12" fill="#5F5E5A" text-anchor="middle">No measured 2D rounds yet</text>`}
  </svg>`;

  document.getElementById("list-2d").innerHTML = list.map((t, i) => {
    const val = t.final_metric != null ? Number(t.final_metric) : 0;
    const pct = Math.max(0, Math.min(100, val));
    const unf = t.unfused_sol_pct != null ? Math.max(0, Math.min(100, Number(t.unfused_sol_pct))) : null;
    const sota = t.oss_sota && t.oss_sota.ratio != null ? `SOTA ${esc(t.oss_sota.lib || "")} ${Number(t.oss_sota.ratio).toFixed(3)}x` : "SOTA -";
    return `<div class="sol-item">
      <div class="sol-hd"><span class="sol-name">#${i+1} ${esc(t.id)}</span><span class="${pillClass(t.judge_status)}">${esc(t.judge_status)}</span></div>
      <div class="sol-sub"><span>SOLp: <strong>${t.final_metric!=null?val.toFixed(1)+"%":"-"}</strong></span><span>R0: ${t.r0_metric!=null?Number(t.r0_metric).toFixed(1)+"%":"-"}</span><span>${sota}</span><span>${esc(t.track)}</span></div>
      <div class="sol-track">
        <div class="sol-fill ${isFusedTarget(t)?"fused":""}" style="width:${pct}%"></div>
        <div class="mark-92" title="92% DONE_SOL"></div>
        ${unf!=null?`<div class="mark-unf" style="left:${unf}%" title="Unfused SOL ${unf.toFixed(1)}%"></div>`:""}
      </div>
    </div>`;
  }).join("") || "<div style='font-size:12px;color:#5F5E5A'>No matching 2D targets.</div>";
}

function render3D(list) {
  const cv = document.getElementById("canvas-3d");
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#FAF9F5";
  ctx.fillRect(0, 0, W, H);

  const cy = Math.cos(rotYaw), sy = Math.sin(rotYaw), cp = Math.cos(rotPitch), sp = Math.sin(rotPitch);
  function proj(x, y, z) {
    const x1 = x * cy - z * sy;
    const z1 = x * sy + z * cy;
    const y2 = y * cp - z1 * sp;
    return [W * 0.5 + x1 * 185, H * 0.58 - y2 * 145];
  }
  function line3(a, b, col, lw = 1) {
    const p1 = proj(...a), p2 = proj(...b);
    ctx.strokeStyle = col; ctx.lineWidth = lw;
    ctx.beginPath(); ctx.moveTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]); ctx.stroke();
  }
  // Base grid & 1.0x roof plane
  for (let i = -2; i <= 2; i++) {
    const v = i * 0.4;
    line3([v, 0, -0.8], [v, 0, 0.8], "#D3D1C7", 0.8);
    line3([-0.8, 0, v], [0.8, 0, v], "#D3D1C7", 0.8);
  }
  line3([-0.8, 0.9, -0.8], [0.8, 0.9, -0.8], "#534AB7", 1.2);
  line3([0.8, 0.9, -0.8], [0.8, 0.9, 0.8], "#534AB7", 1.2);
  line3([0.8, 0.9, 0.8], [-0.8, 0.9, 0.8], "#534AB7", 1.2);
  line3([-0.8, 0.9, 0.8], [-0.8, 0.9, -0.8], "#534AB7", 1.2);

  const measured = list.filter(t => t.final_metric != null);
  measured.forEach((t, idx) => {
    const frac = (idx + 0.5) / Math.max(1, measured.length);
    const x = -0.65 + frac * 1.3;
    const z = isFusedTarget(t) ? 0.32 : -0.32;
    const eff = Math.max(0.1, Math.min(1.0, 1.0 / Math.max(0.5, Number(t.final_metric))));
    const y = eff * 0.9;
    line3([x, 0, z], [x, y, z], isFusedTarget(t) ? "#534AB7" : "#185FA5", 2);
    const p = proj(x, y, z);
    ctx.fillStyle = isFusedTarget(t) ? "#534AB7" : "#185FA5";
    ctx.beginPath(); ctx.arc(p[0], p[1], 5.5, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = "#2C2C2A"; ctx.font = "11px sans-serif";
    ctx.fillText(`#${idx+1} ${(eff*100).toFixed(0)}%`, p[0] + 7, p[1] - 4);
  });
  if (!measured.length) {
    ctx.fillStyle = "#5F5E5A"; ctx.font = "12px sans-serif";
    ctx.fillText("No measured 3D overlap rounds yet (drag to rotate roof)", 140, 175);
  }

  document.getElementById("list-3d").innerHTML = list.map((t, i) => {
    const r = t.final_metric != null ? Number(t.final_metric) : null;
    const eff = r ? Math.max(0, Math.min(100, (100.0 / r))) : 0;
    const sota = t.oss_sota && t.oss_sota.ratio != null ? `SOTA ${Number(t.oss_sota.ratio).toFixed(3)}x` : "SOTA -";
    return `<div class="sol-item">
      <div class="sol-hd"><span class="sol-name">#${i+1} ${esc(t.id)}</span><span class="${pillClass(t.judge_status)}">${esc(t.judge_status)}</span></div>
      <div class="sol-sub"><span>Ratio: <strong>${r!=null?r.toFixed(3)+"x":"-"}</strong></span><span>Eff: ${r!=null?eff.toFixed(1)+"%":"-"}</span><span>${sota}</span><span>${esc(t.track)}</span></div>
      <div class="sol-track"><div class="sol-fill fused" style="width:${eff}%"></div><div class="mark-92" style="left:97%" title="1.03x CE/SHARP"></div></div>
    </div>`;
  }).join("") || "<div style='font-size:12px;color:#5F5E5A'>No matching 3D targets.</div>";
}

document.querySelectorAll(".tbtn").forEach(b => b.addEventListener("click", () => {
  curTab = b.dataset.tab;
  document.querySelectorAll(".tbtn").forEach(x => x.classList.toggle("on", x.dataset.tab === curTab));
  document.querySelectorAll(".panel").forEach(p => p.classList.toggle("on", p.id === "tab-" + curTab));
  renderAll();
}));
document.querySelectorAll(".fbtn[data-track]").forEach(b => b.addEventListener("click", () => {
  fltTrack = b.dataset.track;
  document.querySelectorAll(".fbtn[data-track]").forEach(x => x.classList.toggle("on", x.dataset.track === fltTrack));
  renderAll();
}));
document.querySelectorAll(".fbtn[data-form]").forEach(b => b.addEventListener("click", () => {
  fltForm = b.dataset.form;
  document.querySelectorAll(".fbtn[data-form]").forEach(x => x.classList.toggle("on", x.dataset.form === fltForm));
  renderAll();
}));

const cv3 = document.getElementById("canvas-3d");
cv3.addEventListener("mousedown", e => { dragging = true; lastX = e.clientX; lastY = e.clientY; });
window.addEventListener("mouseup", () => { dragging = false; });
window.addEventListener("mousemove", e => {
  if (!dragging) return;
  rotYaw += (e.clientX - lastX) * 0.01;
  rotPitch = Math.max(0.1, Math.min(1.2, rotPitch + (e.clientY - lastY) * 0.01));
  lastX = e.clientX; lastY = e.clientY;
  const gb = BOARD.gpus[curGpu] || { targets: [] };
  render3D(filterTargets((gb.targets || []).filter(t => t.dim === "3D")));
});

renderAll();
</script>
</body>
</html>
"""


def render_board_html(board_payload: dict[str, Any], out_path: Path | None = None) -> str:
    """Render a self-contained pure-stdlib HTML dashboard from canonical board_payload."""
    safe_json = json.dumps(board_payload, ensure_ascii=False).replace("</", "<\\/")
    html = _HTML_TEMPLATE.replace("__BOARD_JSON__", safe_json)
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
