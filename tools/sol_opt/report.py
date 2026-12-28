# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Pure-stdlib interactive HTML board generator for ``tools.sol_opt``.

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

from tools.sol_opt._io import atomic_write_text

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
  return c === "onchip_coupled" || id.startsWith("fuse2d_") || id.startsWith("fuse3d_") || id.startsWith("fused3d_");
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

  render2D(t2d);
  render3D(t3d);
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
