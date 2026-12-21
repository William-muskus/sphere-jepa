#!/usr/bin/env python3
"""Generate the self-contained, 60-FPS live 3D MiniDoom Sphere-INTACT browser app.

Embeds the REAL trained PyTorch weights from docs/doom-jepa/weights.json and emits:
  1. docs/doom-jepa/index.html (for GitHub Pages: https://william-muskus.github.io/selfpred/doom-jepa/)
  2. Optional artifact copy (--artifact-out) for immediate interactive preview.

Every inference step runs the REAL trained Conv2d + CoordConv encoder,
ResidualLatentPredictor, M=4 multimodal actor, LP2 causal subspace filter,
Radius-2 Fisher-Rao spherical HMM, Bellman value iteration, and closed-form
<0.05 ms Fisher-Rao edge surgery live in browser JavaScript.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
WEIGHTS_PATH = REPO / "docs" / "doom-jepa" / "weights.json"
DEFAULT_OUT = REPO / "docs" / "doom-jepa" / "index.html"


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Sphere-INTACT Live 3D MiniDoom JEPA — Real Weights in Browser</title>
<script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
<style>
  :root {
    --bg: #0b0f17;
    --bg-card: #121826;
    --bg-inset: #0d1320;
    --border: rgba(148, 163, 184, 0.16);
    --text: #e2e8f0;
    --text-muted: #94a3b8;
    --accent: #38bdf8;
    --accent-2: #f59e0b;
    --danger: #ef4444;
    --success: #22c55e;
  }
  html[data-theme="light"] {
    --bg: #f8fafc;
    --bg-card: #ffffff;
    --bg-inset: #f1f5f9;
    --border: rgba(15, 23, 42, 0.12);
    --text: #0f172a;
    --text-muted: #475569;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    line-height: 1.4;
  }
  .card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
  }
  .inset {
    background: var(--bg-inset);
    border: 1px solid var(--border);
    border-radius: 8px;
  }
  .mono {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }
  canvas.pixelated {
    image-rendering: pixelated;
    image-rendering: crisp-edges;
  }
  .btn {
    cursor: pointer;
    border-radius: 8px;
    font-weight: 600;
    font-size: 12.5px;
    padding: 7px 12px;
    border: 1px solid var(--border);
    background: var(--bg-inset);
    color: var(--text);
    transition: all 0.14s ease;
    user-select: none;
  }
  .btn:hover { filter: brightness(1.15); border-color: rgba(56,189,248,0.45); }
  .btn-active {
    background: rgba(56, 189, 248, 0.18);
    border-color: #38bdf8;
    color: #38bdf8;
  }
  .btn-slam {
    background: linear-gradient(135deg, #dc2626 0%, #b91c1c 100%);
    border-color: #f87171;
    color: #ffffff;
    box-shadow: 0 0 18px rgba(239, 68, 68, 0.30);
  }
  .btn-slam:hover { box-shadow: 0 0 24px rgba(239, 68, 68, 0.55); filter: brightness(1.08); }
  .btn-open {
    background: linear-gradient(135deg, #059669 0%, #047857 100%);
    border-color: #34d399;
    color: #ffffff;
    box-shadow: 0 0 16px rgba(16, 185, 129, 0.28);
  }
  @keyframes pulseBorder {
    0%, 100% { box-shadow: 0 0 0 0 rgba(239,68,68,0.55); }
    50% { box-shadow: 0 0 0 6px rgba(239,68,68,0.0); }
  }
  .surgery-flash {
    animation: pulseBorder 0.7s ease-in-out 2;
    border-color: #ef4444 !important;
  }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    border: 1px solid var(--border);
    background: var(--bg-inset);
  }
</style>
</head>
<body>
<div class="max-w-[1280px] mx-auto px-3 py-3 sm:px-5 sm:py-4">

  <!-- Header -->
  <div class="flex flex-wrap items-center justify-between gap-2 mb-3">
    <div>
      <div class="flex flex-wrap items-center gap-2">
        <h1 class="text-lg sm:text-xl font-bold tracking-tight m-0">
          Sphere-INTACT <span style="color:#38bdf8">Live 3D MiniDoom JEPA</span>
        </h1>
        <span class="pill" style="color:#22c55e;border-color:rgba(34,197,94,0.35)">
          <span style="width:7px;height:7px;border-radius:50%;background:#22c55e;display:inline-block"></span>
          100% Real PyTorch Weights in JS
        </span>
        <span class="pill mono" id="badge-params">~45K params · 0 grad steps</span>
      </div>
      <p class="text-xs sm:text-sm m-0 mt-1" style="color:var(--text-muted)">
        Watch a real trained dual-system JEPA navigate a 3D bunker with flickering torches &amp; a patrolling Imp distractor.
        Hit <strong style="color:#f87171">Slam Blast Door</strong> mid-run to trigger live <strong>&lt;0.05 ms Fisher-Rao edge surgery</strong> &amp; South tunnel rerouting!
      </p>
    </div>
    <div class="flex flex-wrap items-center gap-2">
      <button id="btn-slam" class="btn btn-slam text-xs sm:text-sm px-3.5 py-2">
        SLAM NORTH BLAST DOOR
      </button>
      <button id="btn-demo-slam" class="btn text-xs sm:text-sm px-3 py-2" style="border-color:#f59e0b;color:#f59e0b" title="Watch the agent approach the open door, then slam it right in its face!">
        Demo: Slam Mid-Run
      </button>
      <button id="btn-reset" class="btn">Reset Run</button>
      <button id="btn-reset-fw" class="btn" title="Restore original learned transition graph (undo surgery)">Reset Graph</button>
    </div>
  </div>

  <!-- Controller & Env Controls Bar -->
  <div class="card p-2.5 mb-3 flex flex-wrap items-center justify-between gap-2">
    <div class="flex flex-wrap items-center gap-1.5">
      <span class="text-xs font-semibold mr-1" style="color:var(--text-muted)">CONTROLLER:</span>
      <button class="btn btn-active" data-mode="sphere_surg" id="mode-sphere_surg">Sphere-INTACT (+FR-Surg)</button>
      <button class="btn" data-mode="sphere_nosurg" id="mode-sphere_nosurg">Sphere (No Surgery)</button>
      <button class="btn" data-mode="goal_mse" id="mode-goal_mse">INTACT GoalMSE (Baseline)</button>
      <button class="btn" data-mode="manual" id="mode-manual">WASD Manual Doom</button>
    </div>
    <div class="flex flex-wrap items-center gap-3 text-xs">
      <label class="flex items-center gap-1.5 cursor-pointer select-none">
        <input type="checkbox" id="chk-torch" checked class="accent-sky-400" />
        <span>Flicker Torches</span>
      </label>
      <label class="flex items-center gap-1.5 cursor-pointer select-none">
        <input type="checkbox" id="chk-imp" checked class="accent-fuchsia-400" />
        <span>Patrolling Imp</span>
      </label>
      <label class="flex items-center gap-1.5 cursor-pointer select-none">
        <input type="checkbox" id="chk-autoloop" checked class="accent-emerald-400" />
        <span>Auto-Loop</span>
      </label>
      <div class="flex items-center gap-1">
        <span style="color:var(--text-muted)">Speed:</span>
        <button class="btn py-1 px-2 text-xs btn-active" id="spd-1">1×</button>
        <button class="btn py-1 px-2 text-xs" id="spd-2">2×</button>
        <button class="btn py-1 px-2 text-xs" id="btn-pause">Pause</button>
      </div>
    </div>
  </div>

  <!-- Main Grid: 3D Doom Viewport + JEPA Mind -->
  <div class="grid grid-cols-1 lg:grid-cols-12 gap-3">

    <!-- Left 7 cols: 3D First-Person Doom View + What the JEPA Sees -->
    <div class="lg:col-span-7 flex flex-col gap-3">
      <div class="card p-2.5" id="viewport-card">
        <div class="flex items-center justify-between mb-1.5">
          <div class="flex items-center gap-2">
            <span class="text-xs font-bold uppercase tracking-wider" style="color:#38bdf8">First-Person 3D Bunker View</span>
            <span class="pill mono" id="hud-status" style="color:#38bdf8">NAVIGATING NORTH PASSAGE</span>
          </div>
          <span class="mono text-xs" style="color:var(--text-muted)" id="hud-step">Step 0 · 0.0 ms/step</span>
        </div>

        <div class="relative w-full overflow-hidden rounded-lg" style="background:#05070c; border:1px solid var(--border)">
          <canvas id="cv-doom" width="384" height="240" class="w-full block pixelated" style="aspect-ratio:16/10"></canvas>
          <!-- Surgery HUD banner overlay -->
          <div id="surgery-banner" class="hidden absolute top-2.5 left-1/2 -translate-x-1/2 px-3 py-1 rounded-full mono text-xs font-bold"
               style="background:rgba(220,38,38,0.92); color:#fff; box-shadow:0 0 20px rgba(239,68,68,0.7)">
            ⚡ FISHER-RAO EDGE SURGERY FIRED!
          </div>
          <!-- Solved HUD banner overlay -->
          <div id="solved-banner" class="hidden absolute bottom-3 left-1/2 -translate-x-1/2 px-3.5 py-1.5 rounded-full mono text-xs font-bold"
               style="background:rgba(16,185,129,0.92); color:#fff; box-shadow:0 0 20px rgba(16,185,129,0.7)">
            ✓ EXIT PORTAL REACHED!
          </div>
        </div>

        <!-- Telemetry strip directly below viewport -->
        <div class="grid grid-cols-2 sm:grid-cols-4 gap-2 mt-2.5">
          <div class="inset p-2">
            <div class="text-[10px] uppercase tracking-wider" style="color:var(--text-muted)">Surgery Latency</div>
            <div class="mono text-sm font-bold" id="stat-surg-ms" style="color:#22c55e">—</div>
            <div class="mono text-[10px]" style="color:var(--text-muted)" id="stat-surg-cnt">0 edits (0 grad steps)</div>
          </div>
          <div class="inset p-2">
            <div class="text-[10px] uppercase tracking-wider" style="color:var(--text-muted)">Belief Surprise TV<sub>p</sub></div>
            <div class="mono text-sm font-bold" id="stat-tvp">0.000</div>
            <div class="mono text-[10px]" style="color:var(--text-muted)" id="stat-vismove">Δz<sub>sub</sub> = 0.000</div>
          </div>
          <div class="inset p-2">
            <div class="text-[10px] uppercase tracking-wider" style="color:var(--text-muted)">Bellman Value V*(b<sub>t</sub>)</div>
            <div class="mono text-sm font-bold" id="stat-val" style="color:#38bdf8">0.000</div>
            <div class="mono text-[10px]" style="color:var(--text-muted)" id="stat-basin">Macro Geodesic Mode</div>
          </div>
          <div class="inset p-2">
            <div class="text-[10px] uppercase tracking-wider" style="color:var(--text-muted)">Live JS Inference</div>
            <div class="mono text-sm font-bold" id="stat-inf-ms">0.00 ms</div>
            <div class="mono text-[10px]" style="color:var(--text-muted)" id="stat-solves">Solves: 0</div>
          </div>
        </div>
      </div>

      <!-- What the JEPA Sees: 360 Retina + Raw vs Causal Subspace -->
      <div class="card p-2.5">
        <div class="flex flex-wrap items-center justify-between gap-2 mb-1.5">
          <span class="text-xs font-bold uppercase tracking-wider" style="color:#f59e0b">What the JEPA Actually Sees (12×32 360° Retina → LP2 Causal Subspace)</span>
          <span class="mono text-[11px]" style="color:var(--text-muted)">Cyan box = current 1st-person FOV slice</span>
        </div>
        <div class="grid grid-cols-1 sm:grid-cols-12 gap-2.5 items-center">
          <div class="sm:col-span-6">
            <canvas id="cv-retina" width="320" height="120" class="w-full rounded-md block pixelated" style="border:1px solid var(--border); background:#000"></canvas>
            <div class="flex justify-between mono text-[10px] mt-1" style="color:var(--text-muted)">
              <span>0° (E)</span><span>90° (N)</span><span>180° (W)</span><span>270° (S)</span><span>360°</span>
            </div>
          </div>
          <div class="sm:col-span-6">
            <canvas id="cv-latents" width="320" height="120" class="w-full rounded-md block" style="border:1px solid var(--border); background:var(--bg-inset)"></canvas>
            <div class="flex justify-between mono text-[10px] mt-1" style="color:var(--text-muted)">
              <span id="probe-pos">Pos R²: —</span>
              <span id="probe-torch" style="color:#22c55e">Torch R²: —</span>
              <span id="probe-imp" style="color:#22c55e">Imp R²: —</span>
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- Right 5 cols: Interactive Fisher-Rao Sphere Minimap + Event Log -->
    <div class="lg:col-span-5 flex flex-col gap-3">
      <div class="card p-2.5">
        <div class="flex items-center justify-between mb-1.5">
          <span class="text-xs font-bold uppercase tracking-wider" style="color:#a78bfa">System-2 Fisher-Rao Sphere &amp; Bellman Map</span>
          <span class="text-[11px]" style="color:var(--text-muted)">Click floor to move Goal</span>
        </div>
        <div class="flex justify-center">
          <canvas id="cv-map" width="374" height="374" class="w-full max-w-[374px] rounded-lg cursor-crosshair block" style="border:1px solid var(--border); background:#070b12"></canvas>
        </div>
        <!-- Legend -->
        <div class="flex flex-wrap gap-x-3 gap-y-1 mt-2 text-[11px]" style="color:var(--text-muted)">
          <span class="flex items-center gap-1"><span style="width:9px;height:9px;border-radius:50%;background:#38bdf8;display:inline-block"></span>Belief b<sub>t</sub>(s)</span>
          <span class="flex items-center gap-1"><span style="width:9px;height:9px;border-radius:50%;border:2px solid #facc15;display:inline-block"></span>Waypoint z<sub>wp</sub></span>
          <span class="flex items-center gap-1"><span style="width:12px;height:2px;background:#f97316;display:inline-block"></span>M=4 Proposals</span>
          <span class="flex items-center gap-1"><span style="width:12px;height:2.5px;background:#ef4444;display:inline-block"></span>Severed Edge</span>
          <span class="flex items-center gap-1"><span style="width:9px;height:9px;border-radius:50%;background:#d946ef;display:inline-block"></span>Imp Distractor</span>
        </div>
      </div>

      <!-- Live Surgery & Architecture Log -->
      <div class="card p-2.5 flex-1 flex flex-col">
        <div class="flex items-center justify-between mb-1.5">
          <span class="text-xs font-bold uppercase tracking-wider" style="color:var(--text-muted)">Live Dual-System Telemetry Log</span>
          <span class="mono text-[10px]" id="verified-sr-badge" style="color:#22c55e">Verified</span>
        </div>
        <div id="event-log" class="inset p-2 mono text-[11px] overflow-y-auto flex-1 space-y-1" style="max-height: 155px; min-height: 110px;"></div>
        <div class="mt-2 pt-2 text-[11px] flex flex-wrap items-center justify-between gap-1" style="border-top:1px solid var(--border); color:var(--text-muted)">
          <span><strong>Controls (Manual):</strong> W/A/S/D or Arrows</span>
          <span>Zero backend · Pure client-side Float32 JEPA</span>
        </div>
      </div>
    </div>

  </div>
</div>

<!-- Embedded Real Trained PyTorch Weights -->
<script id="sphere-intact-weights" type="application/json">__WEIGHTS_JSON__</script>

<script>
(() => {
  "use strict";

  // =========================================================================
  // 1. Float16 Base64 Decoder & Embedded Real PyTorch Model Loader
  // =========================================================================
  function f16ToF32(h) {
    const s = (h & 0x8000) >> 15;
    const e = (h & 0x7C00) >> 10;
    const f = h & 0x03FF;
    if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
    if (e === 31) return f ? NaN : (s ? -Infinity : Infinity);
    return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
  }

  function decodeTensor(obj) {
    const bin = atob(obj.b64);
    const n = bin.length >> 1;
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const lo = bin.charCodeAt(i * 2);
      const hi = bin.charCodeAt(i * 2 + 1);
      out[i] = f16ToF32(lo | (hi << 8));
    }
    return { data: out, shape: obj.shape };
  }

  const RAW = JSON.parse(document.getElementById("sphere-intact-weights").textContent);
  const META = RAW.meta;
  const W = {};
  for (const k in RAW.weights) W[k] = decodeTensor(RAW.weights[k]);
  const SUB = {
    mu_z: decodeTensor(RAW.subspace.mu_z).data,
    P_dyn: decodeTensor(RAW.subspace.P_dyn).data,       // (24, 14)
    inv_scale: decodeTensor(RAW.subspace.inv_scale).data, // (14,)
  };
  const SPH = {
    mlp0W: decodeTensor(RAW.sphere.enc_sub_mlp["0.weight"]).data,
    mlp0b: decodeTensor(RAW.sphere.enc_sub_mlp["0.bias"]).data,
    mlp0H: RAW.sphere.enc_sub_mlp["0.weight"].shape[0],
    mlp2W: decodeTensor(RAW.sphere.enc_sub_mlp["2.weight"]).data,
    mlp2b: decodeTensor(RAW.sphere.enc_sub_mlp["2.bias"]).data,
    proto: decodeTensor(RAW.sphere.prototypes).data,    // (S, 16)
    logZ: decodeTensor(RAW.sphere.log_z).data,          // (S,)
    uGridInit: decodeTensor(RAW.sphere.u_grid).data,    // (8, S, S)
    zCentroids: decodeTensor(RAW.sphere.z_centroids).data, // (S, 24)
    xyCentroids: decodeTensor(RAW.sphere.xy_centroids).data, // (S, 2)
    actGrid: RAW.sphere.act_grid,                       // 8x2
  };
  const S_STATES = META.n_states;
  const Z_DIM = META.latent_dim;      // 24
  const SUB_DIM = META.subspace_dim;  // 14
  const SPH_DIM = META.sphere_dim;    // 16
  const N_MODES = META.n_modes;       // 4
  const KAPPA = META.kappa;
  const GAMMA = META.gamma || 0.96;
  const STALL_THRESH = META.stall_thresh;

  // Precompute CoordConv grid (2, 12, 32)
  const RET_H = 12, RET_W = 32;
  const COORD_Y = new Float32Array(RET_H * RET_W);
  const COORD_X = new Float32Array(RET_H * RET_W);
  for (let r = 0; r < RET_H; r++) {
    const yv = -1.0 + (2.0 * r) / (RET_H - 1);
    for (let c = 0; c < RET_W; c++) {
      const xv = -1.0 + (2.0 * c) / (RET_W - 1);
      COORD_Y[r * RET_W + c] = yv;
      COORD_X[r * RET_W + c] = xv;
    }
  }

  // =========================================================================
  // 2. Exact Float32 Neural Forward Pass (Conv2d, MLP, LP2, Sphere, Bellman)
  // =========================================================================
  function conv2dStride2Pad1Relu(inp, C_in, H, W_in, weight, bias, C_out) {
    const H_out = Math.floor((H + 2 - 3) / 2) + 1;
    const W_out = Math.floor((W_in + 2 - 3) / 2) + 1;
    const out = new Float32Array(C_out * H_out * W_out);
    for (let oc = 0; oc < C_out; oc++) {
      const bVal = bias[oc];
      const wOc = oc * C_in * 9;
      for (let oh = 0; oh < H_out; oh++) {
        const ih0 = oh * 2 - 1;
        for (let ow = 0; ow < W_out; ow++) {
          const iw0 = ow * 2 - 1;
          let acc = bVal;
          for (let ic = 0; ic < C_in; ic++) {
            const wBase = wOc + ic * 9;
            const inBase = ic * H * W_in;
            for (let kh = 0; kh < 3; kh++) {
              const ih = ih0 + kh;
              if (ih < 0 || ih >= H) continue;
              const inRow = inBase + ih * W_in;
              const wRow = wBase + kh * 3;
              for (let kw = 0; kw < 3; kw++) {
                const iw = iw0 + kw;
                if (iw < 0 || iw >= W_in) continue;
                acc += inp[inRow + iw] * weight[wRow + kw];
              }
            }
          }
          out[(oc * H_out + oh) * W_out + ow] = acc > 0 ? acc : 0;
        }
      }
    }
    return out;
  }

  function linear(x, weight, bias, outDim, act) {
    const inDim = x.length;
    const out = new Float32Array(outDim);
    for (let o = 0; o < outDim; o++) {
      let acc = bias[o];
      const off = o * inDim;
      for (let i = 0; i < inDim; i++) acc += x[i] * weight[off + i];
      if (act === 1) out[o] = acc > 0 ? acc : 0;             // ReLU
      else if (act === 2) out[o] = acc / (1 + Math.exp(-acc)); // SiLU
      else if (act === 3) out[o] = Math.tanh(acc);           // tanh
      else out[o] = acc;
    }
    return out;
  }

  function encodeRetina(rgbCHW) {
    const inp5 = new Float32Array(5 * RET_H * RET_W);
    inp5.set(rgbCHW, 0);
    inp5.set(COORD_Y, 3 * RET_H * RET_W);
    inp5.set(COORD_X, 4 * RET_H * RET_W);
    const h1 = conv2dStride2Pad1Relu(inp5, 5, 12, 32, W["conv1.weight"].data, W["conv1.bias"].data, 16);
    const h2 = conv2dStride2Pad1Relu(h1, 16, 6, 16, W["conv2.weight"].data, W["conv2.bias"].data, 24);
    const h3 = linear(h2, W["enc_fc1.weight"].data, W["enc_fc1.bias"].data, 64, 1);
    return linear(h3, W["enc_fc2.weight"].data, W["enc_fc2.bias"].data, Z_DIM, 0);
  }

  function predictLatent(z, ax, ay) {
    const za = new Float32Array(Z_DIM + 2);
    za.set(z, 0);
    za[Z_DIM] = ax;
    za[Z_DIM + 1] = ay;
    const h = linear(za, W["pred_fc1.weight"].data, W["pred_fc1.bias"].data, 64, 1);
    const dz = linear(h, W["pred_fc2.weight"].data, W["pred_fc2.bias"].data, Z_DIM, 0);
    const out = new Float32Array(Z_DIM);
    for (let i = 0; i < Z_DIM; i++) out[i] = z[i] + dz[i];
    return out;
  }

  function actorModes(z, zTarget) {
    const inp = new Float32Array(Z_DIM * 2);
    for (let i = 0; i < Z_DIM; i++) {
      inp[i] = z[i];
      inp[Z_DIM + i] = zTarget[i] - z[i];
    }
    const h1 = linear(inp, W["act_fc1.weight"].data, W["act_fc1.bias"].data, 64, 1);
    const h2 = linear(h1, W["act_fc2.weight"].data, W["act_fc2.bias"].data, 64, 1);
    const m = linear(h2, W["act_mean.weight"].data, W["act_mean.bias"].data, N_MODES * 2, 3);
    const modes = [];
    for (let k = 0; k < N_MODES; k++) modes.push([m[k * 2], m[k * 2 + 1]]);
    return modes;
  }

  function projectSubspace(z) {
    const sub = new Float32Array(SUB_DIM);
    for (let j = 0; j < SUB_DIM; j++) {
      let acc = 0;
      for (let i = 0; i < Z_DIM; i++) acc += (z[i] - SUB.mu_z[i]) * SUB.P_dyn[i * SUB_DIM + j];
      sub[j] = acc * SUB.inv_scale[j];
    }
    return sub;
  }

  function encodeSphereFromSub(sub) {
    const h = linear(sub, SPH.mlp0W, SPH.mlp0b, SPH.mlp0H, 2);
    const e = linear(h, SPH.mlp2W, SPH.mlp2b, SPH_DIM, 0);
    let n2 = 0;
    for (let i = 0; i < SPH_DIM; i++) n2 += e[i] * e[i];
    const inv = 1.0 / Math.max(Math.sqrt(n2), 1e-8);
    for (let i = 0; i < SPH_DIM; i++) e[i] *= inv;
    return e;
  }

  // Exact zero on non-transitions so OOD emissions can never teleport across disconnected rooms
  for (let i = 0; i < SPH.uGridInit.length; i++) {
    if (Math.abs(SPH.uGridInit[i]) < 0.02) SPH.uGridInit[i] = 0.0;
  }

  function emissionUnnorm(e, temp = 1.0) {
    const lr = new Float32Array(S_STATES);
    let mx = -1e30;
    for (let s = 0; s < S_STATES; s++) {
      let dot = 0;
      const off = s * SPH_DIM;
      for (let d = 0; d < SPH_DIM; d++) dot += SPH.proto[off + d] * e[d];
      const v = temp * (KAPPA * dot - SPH.logZ[s]);
      lr[s] = v;
      if (v > mx) mx = v;
    }
    const em = new Float32Array(S_STATES);
    for (let s = 0; s < S_STATES; s++) em[s] = Math.exp(lr[s] - mx);
    return em;
  }

  function posteriorFromLatent(z) {
    const em = emissionUnnorm(encodeSphereFromSub(projectSubspace(z)), 1.0);
    let sum = 0;
    for (let s = 0; s < S_STATES; s++) sum += em[s];
    const inv = 1.0 / Math.max(sum, 1e-8);
    for (let s = 0; s < S_STATES; s++) em[s] *= inv;
    return em;
  }

  function uToTransitions(uFast) {
    const T = new Float32Array(8 * S_STATES * S_STATES);
    for (let a = 0; a < 8; a++) {
      for (let i = 0; i < S_STATES; i++) {
        const base = (a * S_STATES + i) * S_STATES;
        let sum = 0;
        for (let j = 0; j < S_STATES; j++) {
          const u = uFast[base + j];
          const u2 = Math.abs(u) < 1e-3 ? 0.0 : u * u;
          T[base + j] = u2;
          sum += u2;
        }
        const inv = 1.0 / Math.max(sum, 1e-8);
        for (let j = 0; j < S_STATES; j++) T[base + j] *= inv;
      }
    }
    return T;
  }

  function bellmanVI(T, bg) {
    let mx = 1e-8;
    for (let s = 0; s < S_STATES; s++) if (bg[s] > mx) mx = bg[s];
    const rTerm = new Float32Array(S_STATES);
    const V = new Float32Array(S_STATES);
    for (let s = 0; s < S_STATES; s++) {
      const rv = bg[s] / mx;
      rTerm[s] = rv * rv;
      V[s] = rTerm[s];
    }
    const Vnext = new Float32Array(S_STATES);
    for (let it = 0; it < 85; it++) {
      for (let i = 0; i < S_STATES; i++) {
        let bestQ = 0;
        for (let a = 0; a < 8; a++) {
          const base = (a * S_STATES + i) * S_STATES;
          let q = 0;
          for (let j = 0; j < S_STATES; j++) q += T[base + j] * V[j];
          if (q > bestQ) bestQ = q;
        }
        const cand = GAMMA * bestQ;
        Vnext[i] = cand > rTerm[i] ? cand : rTerm[i];
      }
      V.set(Vnext);
    }
    return V;
  }

  function nearestActionIdx(ax, ay) {
    let best = 0, bestD = -1e9;
    for (let k = 0; k < 8; k++) {
      const d = ax * SPH.actGrid[k][0] + ay * SPH.actGrid[k][1];
      if (d > bestD) { bestD = d; best = k; }
    }
    return best;
  }

  // Smooth circular von Mises kernel on S^1 (true continuous interior optimum — no 45-deg vertex lock!)
  function smoothCircularQ(qByAk, ax, ay) {
    let num = 0, den = 0;
    for (let k = 0; k < 8; k++) {
      const dot = ax * SPH.actGrid[k][0] + ay * SPH.actGrid[k][1];
      const w = Math.exp(9.0 * dot);
      num += w * qByAk[k];
      den += w;
    }
    return num / den;
  }

  // =========================================================================
  // 3. Exact 11x11 MiniDoom Bunker World, Physics & 360 Retina Raycaster
  // =========================================================================
  const BASE_GRID = [
    [1, 2, 2, 1, 1, 1, 1, 1, 3, 3, 1], // y = 0  (South wall)
    [2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3], // y = 1  (South service tunnel)
    [2, 0, 0, 0, 6, 0, 6, 0, 0, 0, 3], // y = 2  (South amber jambs)
    [2, 0, 0, 0, 1, 1, 1, 0, 0, 0, 3], // y = 3  (Central pillar)
    [1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1], // y = 4
    [1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1], // y = 5
    [1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1], // y = 6
    [2, 0, 0, 0, 1, 1, 1, 0, 0, 0, 3], // y = 7
    [2, 0, 0, 0, 4, 0, 4, 0, 0, 0, 3], // y = 8  (North cyan jambs)
    [2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3], // y = 9  (North blast-door passage)
    [1, 2, 2, 1, 1, 1, 1, 1, 3, 3, 1], // y = 10 (North wall)
  ];
  const WALL_BASE_RGB = [
    [0.00, 0.00, 0.00],
    [0.48, 0.47, 0.45],
    [0.72, 0.17, 0.15],
    [0.14, 0.62, 0.28],
    [0.18, 0.66, 0.86],
    [0.92, 0.08, 0.18], // Original unseen neon-red blast door (solved color-agnostically via JEPA causal progress!)
    [0.82, 0.64, 0.14],
  ];

  function getCell(grid, gx, gy) {
    if (gx < 0 || gx >= 11 || gy < 0 || gy >= 11) return 1;
    return grid[gy][gx];
  }

  function isSolid(grid, x, y, r = 0.28) {
    return (
      getCell(grid, Math.floor(x - r), Math.floor(y - r)) !== 0 ||
      getCell(grid, Math.floor(x + r), Math.floor(y - r)) !== 0 ||
      getCell(grid, Math.floor(x - r), Math.floor(y + r)) !== 0 ||
      getCell(grid, Math.floor(x + r), Math.floor(y + r)) !== 0
    );
  }

  function stepPhysics(grid, x, y, vx, vy, stepScale = 0.45) {
    const mag = Math.hypot(vx, vy);
    if (mag > 1.0) { vx /= mag; vy /= mag; }
    const nx = x + vx * stepScale;
    const ny = y + vy * stepScale;
    if (!isSolid(grid, nx, ny)) return [nx, ny];
    if (!isSolid(grid, nx, y)) return [nx, y];
    if (!isSolid(grid, x, ny)) return [x, ny];
    return [x, y];
  }

  // Exact match to Python render_360_retina() -> returns { chw: Float32Array(3*12*32), hw3: Float32Array(12*32*3) }
  function render360Retina(grid, x, y, torchShift, impXY) {
    const hw3 = new Float32Array(RET_H * RET_W * 3);
    const half = RET_H * 0.5;
    for (let row = 0; row < RET_H; row++) {
      let r, g, b;
      if (row < half) {
        const sh = Math.max(0.06, Math.min(0.95, 0.16 + 0.08 * (1.0 - row / half) + torchShift));
        r = sh * 0.85; g = sh * 0.88; b = sh * 1.05;
      } else {
        const sh = Math.max(0.06, Math.min(0.95, 0.20 + 0.12 * ((row - half) / half) + torchShift));
        r = sh * 1.00; g = sh * 0.90; b = sh * 0.78;
      }
      for (let col = 0; col < RET_W; col++) {
        const idx = (row * RET_W + col) * 3;
        hw3[idx] = r; hw3[idx + 1] = g; hw3[idx + 2] = b;
      }
    }

    const zbuf = new Float32Array(RET_W);
    for (let col = 0; col < RET_W; col++) {
      const ang = ((col + 0.5) / RET_W) * Math.PI * 2.0;
      const rdx = Math.cos(ang), rdy = Math.sin(ang);
      let mx = Math.floor(x), my = Math.floor(y);
      const ddx = Math.abs(rdx) > 1e-8 ? Math.abs(1.0 / rdx) : 1e8;
      const ddy = Math.abs(rdy) > 1e-8 ? Math.abs(1.0 / rdy) : 1e8;
      let sx, sdx, sy, sdy;
      if (rdx < 0) { sx = -1; sdx = (x - mx) * ddx; } else { sx = 1; sdx = (mx + 1.0 - x) * ddx; }
      if (rdy < 0) { sy = -1; sdy = (y - my) * ddy; } else { sy = 1; sdy = (my + 1.0 - y) * ddy; }
      let mat = 1, side = 0;
      for (let step = 0; step < 28; step++) {
        if (sdx < sdy) { sdx += ddx; mx += sx; side = 0; }
        else { sdy += ddy; my += sy; side = 1; }
        if (mx < 0 || mx >= 11 || my < 0 || my >= 11) { mat = 1; break; }
        const v = grid[my][mx];
        if (v !== 0) { mat = v; break; }
      }
      const dist = Math.max(0.15, side === 0 ? sdx - ddx : sdy - ddy);
      zbuf[col] = dist;
      const colH = Math.min(RET_H, Math.max(1, Math.round((RET_H * 0.92) / dist)));
      const y0 = Math.max(0, (RET_H - colH) >> 1);
      const y1 = Math.min(RET_H, y0 + colH);
      const fog = 1.0 / (1.0 + 0.05 * dist * dist);
      const sm = side === 1 ? 0.80 : 1.0;
      const bc = WALL_BASE_RGB[mat];
      const cr = Math.max(0, Math.min(1, bc[0] * fog * sm + torchShift * 0.65));
      const cg = Math.max(0, Math.min(1, bc[1] * fog * sm + torchShift * 0.65));
      const cb = Math.max(0, Math.min(1, bc[2] * fog * sm + torchShift * 0.65));
      for (let row = y0; row < y1; row++) {
        const idx = (row * RET_W + col) * 3;
        hw3[idx] = cr; hw3[idx + 1] = cg; hw3[idx + 2] = cb;
      }
    }

    if (impXY) {
      const dx = impXY[0] - x, dy = impXY[1] - y;
      const dist = Math.hypot(dx, dy);
      if (dist > 0.25 && dist < 8.5) {
        let ang = Math.atan2(dy, dx);
        if (ang < 0) ang += Math.PI * 2.0;
        const centerCol = Math.floor((ang / (Math.PI * 2.0)) * RET_W) % RET_W;
        const radC = Math.max(1, Math.round(1.6 / dist));
        const radR = Math.max(1, Math.round((RET_H * 0.34) / dist));
        for (let dc = -radC; dc <= radC; dc++) {
          const cc = (centerCol + dc + RET_W) % RET_W;
          if (dist < zbuf[cc]) {
            const r0 = Math.max(0, (RET_H >> 1) - radR);
            const r1 = Math.min(RET_H, (RET_H >> 1) + radR + 1);
            for (let row = r0; row < r1; row++) {
              const idx = (row * RET_W + cc) * 3;
              hw3[idx] = 0.98; hw3[idx + 1] = 0.22; hw3[idx + 2] = 0.78;
            }
          }
        }
      }
    }

    const chw = new Float32Array(3 * RET_H * RET_W);
    const hw = RET_H * RET_W;
    for (let i = 0; i < hw; i++) {
      chw[i] = hw3[i * 3];
      chw[hw + i] = hw3[i * 3 + 1];
      chw[2 * hw + i] = hw3[i * 3 + 2];
    }
    return { chw, hw3 };
  }

  // =========================================================================
  // 4. Procedural Textured 3D First-Person Doom Renderer (384x240 @ 60 FPS)
  // =========================================================================
  const TEX_SZ = 32;
  const TEXTURES = [];
  for (let m = 0; m < 7; m++) {
    const t = new Uint8ClampedArray(TEX_SZ * TEX_SZ * 3);
    for (let v = 0; v < TEX_SZ; v++) {
      for (let u = 0; u < TEX_SZ; u++) {
        let r = 0, g = 0, b = 0;
        if (m === 1) { // Doom grey stone bricks
          const mh = (v % 8 === 0);
          const br = (v >> 3);
          const mv = ((u + (br & 1) * 8) % 16 === 0);
          const grain = 0.06 * Math.sin(u * 0.9 + v * 1.1) + 0.04 * Math.cos(u * 1.7 - v * 0.8);
          const st = (mh || mv) ? 0.20 : Math.max(0.28, Math.min(0.66, 0.48 + grain));
          r = st * 255; g = st * 248; b = st * 238;
        } else if (m === 2) { // West UAC crimson steel tech panels
          const panel = (u % 16 === 0 || v % 16 === 0);
          const stripe = (v >= 13 && v <= 18);
          const rivet = ((u === 3 || u === 13 || u === 19 || u === 29) && (v === 3 || v === 28));
          if (panel) { r = 64; g = 18; b = 18; }
          else if (rivet) { r = 215; g = 185; b = 175; }
          else if (stripe) { r = 225; g = 62; b = 45; }
          else { const n = 0.05 * Math.sin(u * 0.7); r = (0.72 + n) * 255; g = 42; b = 38; }
        } else if (m === 3) { // East toxic emerald acid grate
          const bar = (u % 6 === 0 || v === 0 || v === 31);
          const glow = Math.sin(u * 0.4 + v * 0.35) * 0.12;
          if (bar) { r = 26; g = 62; b = 42; }
          else { r = 34; g = Math.min(255, (0.66 + glow) * 255); b = 78; }
        } else if (m === 4) { // North cyan titanium blast-door jamb
          const rib = (v % 6 === 0);
          const led = (u >= 13 && u <= 18 && v >= 13 && v <= 18);
          if (led) { r = 130; g = 248; b = 255; }
          else if (rib) { r = 24; g = 92; b = 122; }
          else { r = 46; g = 172; b = 220; }
        } else if (m === 5) { // Slammed Hazard Blast Door (red/yellow diagonal chevron!)
          const chev = (((u + v) >> 3) & 1) === 0;
          const border = (u < 2 || u > 29 || v < 2 || v > 29);
          if (border) { r = 80; g = 25; b = 20; }
          else if (chev) { r = 232; g = 52; b = 28; }
          else { r = 245; g = 192; b = 32; }
        } else if (m === 6) { // South amber bronze service tunnel
          const rib = (u % 8 === 0 || v % 12 === 0);
          const n = 0.05 * Math.cos(u * 0.8 + v * 0.6);
          if (rib) { r = 95; g = 58; b = 18; }
          else { r = (0.80 + n) * 255; g = (0.52 + n) * 255; b = 42; }
        }
        const idx = (v * TEX_SZ + u) * 3;
        t[idx] = r; t[idx + 1] = g; t[idx + 2] = b;
      }
    }
    TEXTURES.push(t);
  }

  const cvDoom = document.getElementById("cv-doom");
  const ctxDoom = cvDoom.getContext("2d");
  const doomImgData = ctxDoom.createImageData(cvDoom.width, cvDoom.height);
  const doomZbuf = new Float32Array(cvDoom.width);

  function renderFirstPersonDoom(grid, x, y, yaw, torchShift, impXY, goalXY, timeSec, bobOffset, doorAnim) {
    const Wd = cvDoom.width, Hd = cvDoom.height;
    const data = doomImgData.data;
    const fov = 1.15; // ~66 deg FOV
    const halfH = Hd * 0.5 + bobOffset;

    // Ceiling & floor scanlines
    for (let row = 0; row < Hd; row++) {
      let r, g, b;
      if (row < halfH) {
        const t = 1.0 - row / Math.max(1, halfH);
        const sh = Math.max(0.05, Math.min(0.95, 0.09 + 0.14 * t + torchShift * 0.55));
        r = sh * 190; g = sh * 205; b = sh * 245;
      } else {
        const t = (row - halfH) / Math.max(1, Hd - halfH);
        const sh = Math.max(0.05, Math.min(0.95, 0.12 + 0.22 * t + torchShift * 0.65));
        r = sh * 235; g = sh * 205; b = sh * 175;
      }
      const rowOff = row * Wd * 4;
      for (let col = 0; col < Wd; col++) {
        const i = rowOff + col * 4;
        data[i] = r; data[i + 1] = g; data[i + 2] = b; data[i + 3] = 255;
      }
    }

    // Wall DDA raycasting (right-handed world: +X East, +Y North -> camera Right is (dirY, -dirX)!)
    const dirX = Math.cos(yaw), dirY = Math.sin(yaw);
    const planeX = dirY * Math.tan(fov * 0.5);
    const planeY = -dirX * Math.tan(fov * 0.5);

    for (let col = 0; col < Wd; col++) {
      const camX = (2.0 * col) / Wd - 1.0;
      const rdx = dirX + planeX * camX;
      const rdy = dirY + planeY * camX;
      let mx = Math.floor(x), my = Math.floor(y);
      const ddx = Math.abs(rdx) > 1e-8 ? Math.abs(1.0 / rdx) : 1e8;
      const ddy = Math.abs(rdy) > 1e-8 ? Math.abs(1.0 / rdy) : 1e8;
      let sx, sdx, sy, sdy;
      if (rdx < 0) { sx = -1; sdx = (x - mx) * ddx; } else { sx = 1; sdx = (mx + 1.0 - x) * ddx; }
      if (rdy < 0) { sy = -1; sdy = (y - my) * ddy; } else { sy = 1; sdy = (my + 1.0 - y) * ddy; }
      let mat = 1, side = 0;
      for (let s = 0; s < 30; s++) {
        if (sdx < sdy) { sdx += ddx; mx += sx; side = 0; }
        else { sdy += ddy; my += sy; side = 1; }
        if (mx < 0 || mx >= 11 || my < 0 || my >= 11) { mat = 1; break; }
        const v = grid[my][mx];
        if (v !== 0) { mat = v; break; }
      }
      const dist = Math.max(0.12, side === 0 ? sdx - ddx : sdy - ddy);
      doomZbuf[col] = dist;

      let wallX = side === 0 ? y + dist * rdy : x + dist * rdx;
      wallX -= Math.floor(wallX);
      const texU = Math.min(TEX_SZ - 1, Math.max(0, Math.floor(wallX * TEX_SZ)));

      const lineH = Math.floor(Hd / dist);
      let y0 = Math.floor(halfH - lineH * 0.5);
      let y1 = Math.floor(halfH + lineH * 0.5);
      if (mat === 5 && doorAnim < 0.999) {
        y1 = Math.floor(y0 + lineH * doorAnim);
      }
      const cy0 = Math.max(0, y0), cy1 = Math.min(Hd - 1, y1);
      const fog = 1.0 / (1.0 + 0.055 * dist * dist);
      const sideMul = side === 1 ? 0.78 : 1.0;
      const strobe = (mat === 5) ? (0.88 + 0.16 * Math.sin(timeSec * 12.0)) : 1.0;
      const mul = fog * sideMul * strobe;
      const add = torchShift * 145;
      const tex = TEXTURES[mat];

      for (let row = cy0; row <= cy1; row++) {
        const texV = Math.min(TEX_SZ - 1, Math.max(0, Math.floor(((row - y0) / Math.max(1, lineH)) * TEX_SZ)));
        const ti = (texV * TEX_SZ + texU) * 3;
        const pi = (row * Wd + col) * 4;
        data[pi] = Math.max(0, Math.min(255, tex[ti] * mul + add));
        data[pi + 1] = Math.max(0, Math.min(255, tex[ti + 1] * mul + add));
        data[pi + 2] = Math.max(0, Math.min(255, tex[ti + 2] * mul + add));
      }
    }

    // Z-buffered 3D billboard sprites (Exit Portal + Fireball Imp)
    const sprites = [];
    sprites.push({ kind: "portal", sx: goalXY[0], sy: goalXY[1], dist: Math.hypot(goalXY[0] - x, goalXY[1] - y) });
    if (impXY) sprites.push({ kind: "imp", sx: impXY[0], sy: impXY[1], dist: Math.hypot(impXY[0] - x, impXY[1] - y) });
    sprites.sort((a, b) => b.dist - a.dist);

    const invDet = 1.0 / (planeX * dirY - dirX * planeY);
    for (const sp of sprites) {
      const rx = sp.sx - x, ry = sp.sy - y;
      const tx = invDet * (dirY * rx - dirX * ry);
      const ty = invDet * (-planeY * rx + planeX * ry);
      if (ty <= 0.18) continue;
      const scrX = Math.floor((Wd * 0.5) * (1.0 + tx / ty));
      const spH = Math.min(Hd * 1.4, Math.floor(Hd / ty * (sp.kind === "portal" ? 0.92 : 0.78)));
      const spW = Math.floor(spH * (sp.kind === "portal" ? 0.85 : 0.78));
      const x0 = Math.max(0, Math.floor(scrX - spW * 0.5));
      const x1 = Math.min(Wd - 1, Math.floor(scrX + spW * 0.5));
      const y0 = Math.max(0, Math.floor(halfH - spH * 0.45));
      const y1 = Math.min(Hd - 1, Math.floor(halfH + spH * 0.55));
      const fog = 1.0 / (1.0 + 0.04 * ty * ty);

      for (let col = x0; col <= x1; col++) {
        if (ty >= doomZbuf[col]) continue;
        const u = ((col - (scrX - spW * 0.5)) / Math.max(1, spW)) * 2.0 - 1.0;
        for (let row = y0; row <= y1; row++) {
          const v = ((row - (halfH - spH * 0.45)) / Math.max(1, spH)) * 2.0 - 1.0;
          const r2 = u * u + v * v;
          if (sp.kind === "portal") {
            if (r2 > 0.96) continue;
            const rr = Math.sqrt(r2);
            const swirl = Math.sin(rr * 11.0 - timeSec * 6.5 + Math.atan2(v, u) * 3.0);
            const core = Math.max(0, 1.0 - rr * 1.15);
            const alpha = Math.min(1.0, (1.0 - r2) * 1.9);
            const pr = (40 + 215 * core + 45 * Math.max(0, swirl)) * fog;
            const pg = (210 + 45 * core + 30 * swirl) * fog;
            const pb = (245 + 10 * core) * fog;
            const pi = (row * Wd + col) * 4;
            data[pi] = data[pi] * (1 - alpha) + Math.min(255, pr) * alpha;
            data[pi + 1] = data[pi + 1] * (1 - alpha) + Math.min(255, pg) * alpha;
            data[pi + 2] = data[pi + 2] * (1 - alpha) + Math.min(255, pb) * alpha;
          } else {
            // Doom Fireball Imp procedural pixel silhouette
            const head = (u * u * 2.2 + (v + 0.48) * (v + 0.48) * 3.2) < 0.35;
            const horn = (Math.abs(Math.abs(u) - 0.34) < 0.14 && v < -0.58 && v > -0.95);
            const body = (u * u * 1.4 + (v - 0.12) * (v - 0.12) * 1.2) < 0.46;
            const orb = ((u - 0.48) * (u - 0.48) + (v - 0.08 + 0.08 * Math.sin(timeSec * 8)) ** 2) < 0.11;
            const eye = (Math.abs(Math.abs(u) - 0.15) < 0.07 && Math.abs(v + 0.50) < 0.07);
            if (!head && !horn && !body && !orb) continue;
            let pr = 235, pg = 48, pb = 185;
            if (eye) { pr = 255; pg = 250; pb = 90; }
            else if (orb) { pr = 255; pg = 150 + 80 * Math.sin(timeSec * 14); pb = 40; }
            else if (horn) { pr = 240; pg = 215; pb = 185; }
            const pi = (row * Wd + col) * 4;
            data[pi] = Math.min(255, pr * fog);
            data[pi + 1] = Math.min(255, pg * fog);
            data[pi + 2] = Math.min(255, pb * fog);
          }
        }
      }
    }

    ctxDoom.putImageData(doomImgData, 0, 0);

    // Subtle FPS crosshair + directional compass bar
    ctxDoom.strokeStyle = "rgba(56, 189, 248, 0.65)";
    ctxDoom.lineWidth = 1;
    const cx = Wd * 0.5, cy = Hd * 0.5;
    ctxDoom.beginPath();
    ctxDoom.moveTo(cx - 7, cy); ctxDoom.lineTo(cx - 2, cy);
    ctxDoom.moveTo(cx + 2, cy); ctxDoom.lineTo(cx + 7, cy);
    ctxDoom.moveTo(cx, cy - 7); ctxDoom.lineTo(cx, cy - 2);
    ctxDoom.moveTo(cx, cy + 2); ctxDoom.lineTo(cx, cy + 7);
    ctxDoom.stroke();
  }

  // =========================================================================
  // 5. Retina, Latent Bar Chart & Fisher-Rao Minimap Renderers
  // =========================================================================
  const cvRetina = document.getElementById("cv-retina");
  const ctxRetina = cvRetina.getContext("2d");
  const cvLat = document.getElementById("cv-latents");
  const ctxLat = cvLat.getContext("2d");
  const cvMap = document.getElementById("cv-map");
  const ctxMap = cvMap.getContext("2d");

  function drawRetina(hw3, yaw) {
    const cw = cvRetina.width / RET_W;
    const ch = cvRetina.height / RET_H;
    for (let r = 0; r < RET_H; r++) {
      for (let c = 0; c < RET_W; c++) {
        const i = (r * RET_W + c) * 3;
        ctxRetina.fillStyle = `rgb(${(hw3[i]*255)|0},${(hw3[i+1]*255)|0},${(hw3[i+2]*255)|0})`;
        ctxRetina.fillRect(c * cw, r * ch, cw + 0.5, ch + 0.5);
      }
    }
    // Highlight current 1st-person 66° FOV slice inside 360° panorama
    let normYaw = yaw % (Math.PI * 2);
    if (normYaw < 0) normYaw += Math.PI * 2;
    const fovFrac = 1.15 / (Math.PI * 2);
    const centerX = (normYaw / (Math.PI * 2)) * cvRetina.width;
    const halfW = fovFrac * cvRetina.width * 0.5;
    ctxRetina.strokeStyle = "#38bdf8";
    ctxRetina.lineWidth = 2;
    const drawBox = (xL) => ctxRetina.strokeRect(xL, 1, halfW * 2, cvRetina.height - 2);
    drawBox(centerX - halfW);
    if (centerX - halfW < 0) drawBox(centerX - halfW + cvRetina.width);
    if (centerX + halfW > cvRetina.width) drawBox(centerX - halfW - cvRetina.width);
  }

  function drawLatents(zRaw, zSub) {
    const Wl = cvLat.width, Hl = cvLat.height;
    ctxLat.clearRect(0, 0, Wl, Hl);
    ctxLat.fillStyle = "#0d1320";
    ctxLat.fillRect(0, 0, Wl, Hl);

    // Top half: 24D raw latent (contains torchlight flicker)
    ctxLat.fillStyle = "#94a3b8";
    ctxLat.font = "10px ui-monospace, monospace";
    ctxLat.fillText("Raw JEPA z_t (24D — sees torch & Imp)", 6, 12);
    const mid1 = 38;
    const bw1 = (Wl - 16) / Z_DIM;
    for (let i = 0; i < Z_DIM; i++) {
      const v = Math.max(-1, Math.min(1, zRaw[i] * 0.55));
      const h = Math.abs(v) * 20;
      ctxLat.fillStyle = v >= 0 ? "#f59e0b" : "#fb7185";
      ctxLat.fillRect(8 + i * bw1, v >= 0 ? mid1 - h : mid1, Math.max(2, bw1 - 2), Math.max(1, h));
    }

    // Divider
    ctxLat.strokeStyle = "rgba(148,163,184,0.22)";
    ctxLat.beginPath(); ctxLat.moveTo(0, 62); ctxLat.lineTo(Wl, 62); ctxLat.stroke();

    // Bottom half: LP2 Causal Subspace (active causal dims vs nulled distractor dims!)
    let activeDims = 0;
    for (let i = 0; i < SUB_DIM; i++) if (SUB.inv_scale[i] > 1e-4) activeDims++;
    const nulledDims = SUB_DIM - activeDims;
    ctxLat.fillStyle = "#38bdf8";
    ctxLat.fillText(`LP2 Subspace (${activeDims} active · ${nulledDims} nulled λ=0)`, 6, 75);
    const mid2 = 99;
    const bw2 = (Wl - 16) / SUB_DIM;
    // Shade the LP2-nulled distractor dimensions cleanly
    if (nulledDims > 0) {
      const xNull = 8 + activeDims * bw2;
      const wNull = nulledDims * bw2;
      ctxLat.fillStyle = "rgba(248, 113, 113, 0.08)";
      ctxLat.fillRect(xNull - 1, 80, wNull + 1, 36);
      ctxLat.strokeStyle = "rgba(248, 113, 113, 0.35)";
      ctxLat.setLineDash([3, 3]);
      ctxLat.beginPath(); ctxLat.moveTo(xNull - 1, 80); ctxLat.lineTo(xNull - 1, 116); ctxLat.stroke();
      ctxLat.setLineDash([]);
      ctxLat.fillStyle = "rgba(248, 113, 113, 0.65)";
      ctxLat.font = "9px ui-monospace, monospace";
      ctxLat.fillText("NULLED DISTRACTOR SUBSPACE", xNull + 6, 94);
    }
    for (let i = 0; i < SUB_DIM; i++) {
      if (SUB.inv_scale[i] <= 1e-4) {
        ctxLat.fillStyle = "rgba(148, 163, 184, 0.28)";
        ctxLat.fillRect(8 + i * bw2, mid2, Math.max(3, bw2 - 3), 1);
        continue;
      }
      const v = Math.max(-1, Math.min(1, zSub[i] * 0.55));
      const h = Math.abs(v) * 18;
      ctxLat.fillStyle = v >= 0 ? "#38bdf8" : "#22c55e";
      ctxLat.fillRect(8 + i * bw2, v >= 0 ? mid2 - h : mid2, Math.max(3, bw2 - 3), Math.max(1, h));
    }
  }

  function valueColor(v) {
    const t = Math.max(0, Math.min(1, v));
    const r = Math.round(30 + 225 * Math.pow(t, 1.5));
    const g = Math.round(48 + 180 * t);
    const b = Math.round(135 + 115 * (1.0 - Math.abs(t - 0.45) * 1.8));
    return `rgb(${r},${g},${b})`;
  }

  const CELL_COLORS = [
    "#0f172a", "#334155", "#991b1b", "#166534", "#0284c7", "#dc2626", "#b45309",
  ];

  function drawMinimap(st) {
    const Wm = cvMap.width, Hm = cvMap.height;
    const cell = Wm / 11;
    const toPx = (wx, wy) => [wx * cell, (11 - wy) * cell];

    ctxMap.clearRect(0, 0, Wm, Hm);
    // Draw 11x11 grid (y=10 at top = North!)
    for (let gy = 0; gy < 11; gy++) {
      for (let gx = 0; gx < 11; gx++) {
        const m = st.grid[gy][gx];
        const px = gx * cell;
        const py = (10 - gy) * cell;
        ctxMap.fillStyle = CELL_COLORS[m];
        ctxMap.fillRect(px, py, cell, cell);
        if (m === 5) {
          // Hazard stripes on slammed blast door
          ctxMap.strokeStyle = "#facc15";
          ctxMap.lineWidth = 2;
          ctxMap.beginPath();
          ctxMap.moveTo(px + 4, py + cell - 4);
          ctxMap.lineTo(px + cell - 4, py + 4);
          ctxMap.stroke();
        }
        ctxMap.strokeStyle = "rgba(148,163,184,0.09)";
        ctxMap.lineWidth = 1;
        ctxMap.strokeRect(px, py, cell, cell);
      }
    }

    // Room labels
    ctxMap.font = "bold 9px ui-monospace, monospace";
    ctxMap.fillStyle = "rgba(255,255,255,0.45)";
    ctxMap.fillText("NORTH BLAST DOOR", 4.05 * cell, 0.65 * cell);
    ctxMap.fillText("SOUTH SERVICE TUNNEL", 3.65 * cell, 10.65 * cell);

    // Draw faint learned Sphere transition edges
    for (let i = 0; i < S_STATES; i++) {
      const [ix, iy] = toPx(SPH.xyCentroids[i * 2], SPH.xyCentroids[i * 2 + 1]);
      for (let a = 0; a < 8; a++) {
        const base = (a * S_STATES + i) * S_STATES;
        for (let j = 0; j < S_STATES; j++) {
          if (i === j) continue;
          const p = st.Tfast[base + j];
          if (p > 0.28) {
            const [jx, jy] = toPx(SPH.xyCentroids[j * 2], SPH.xyCentroids[j * 2 + 1]);
            ctxMap.strokeStyle = `rgba(148, 163, 184, ${Math.min(0.28, p * 0.32)})`;
            ctxMap.lineWidth = 1;
            ctxMap.beginPath(); ctxMap.moveTo(ix, iy); ctxMap.lineTo(jx, jy); ctxMap.stroke();
          }
        }
      }
    }

    // Draw SEVERED edges in glowing crimson!
    for (const ce of st.cutEdges) {
      const [ix, iy] = toPx(SPH.xyCentroids[ce.from * 2], SPH.xyCentroids[ce.from * 2 + 1]);
      const [jx, jy] = toPx(SPH.xyCentroids[ce.to * 2], SPH.xyCentroids[ce.to * 2 + 1]);
      ctxMap.strokeStyle = "rgba(239, 68, 68, 0.92)";
      ctxMap.lineWidth = 2.6;
      ctxMap.setLineDash([4, 3]);
      ctxMap.beginPath(); ctxMap.moveTo(ix, iy); ctxMap.lineTo(jx, jy); ctxMap.stroke();
      ctxMap.setLineDash([]);
      const mx = (ix + jx) * 0.5, my = (iy + jy) * 0.5;
      ctxMap.strokeStyle = "#fecaca";
      ctxMap.lineWidth = 2;
      ctxMap.beginPath();
      ctxMap.moveTo(mx - 4, my - 4); ctxMap.lineTo(mx + 4, my + 4);
      ctxMap.moveTo(mx + 4, my - 4); ctxMap.lineTo(mx - 4, my + 4);
      ctxMap.stroke();
    }

    // Draw 44 Sphere nodes colored by Bellman V*(s), halo = belief b_t(s)
    let vmax = 1e-6;
    for (let s = 0; s < S_STATES; s++) if (st.V[s] > vmax) vmax = st.V[s];
    for (let s = 0; s < S_STATES; s++) {
      const [sx, sy] = toPx(SPH.xyCentroids[s * 2], SPH.xyCentroids[s * 2 + 1]);
      const vn = st.V[s] / vmax;
      const bs = st.b[s];
      if (bs > 0.03) {
        ctxMap.fillStyle = `rgba(56, 189, 248, ${Math.min(0.65, bs * 1.4)})`;
        ctxMap.beginPath(); ctxMap.arc(sx, sy, 5 + bs * 14, 0, Math.PI * 2); ctxMap.fill();
      }
      ctxMap.fillStyle = valueColor(vn);
      ctxMap.beginPath(); ctxMap.arc(sx, sy, 3.6, 0, Math.PI * 2); ctxMap.fill();
      if (s === st.sWp) {
        ctxMap.strokeStyle = "#facc15";
        ctxMap.lineWidth = 2.2;
        ctxMap.beginPath(); ctxMap.arc(sx, sy, 8.5, 0, Math.PI * 2); ctxMap.stroke();
      }
    }

    // Draw agent trail
    if (st.trail.length > 1) {
      ctxMap.strokeStyle = "rgba(56, 189, 248, 0.78)";
      ctxMap.lineWidth = 2.2;
      ctxMap.beginPath();
      for (let i = 0; i < st.trail.length; i++) {
        const [tx, ty] = toPx(st.trail[i][0], st.trail[i][1]);
        if (i === 0) ctxMap.moveTo(tx, ty); else ctxMap.lineTo(tx, ty);
      }
      ctxMap.stroke();
    }

    // Draw M=4 actor proposals from agent position
    const [ax, ay] = toPx(st.x, st.y);
    if (st.m4Proposals) {
      for (const p of st.m4Proposals) {
        ctxMap.strokeStyle = "rgba(249, 115, 22, 0.78)";
        ctxMap.lineWidth = 1.6;
        ctxMap.beginPath();
        ctxMap.moveTo(ax, ay);
        ctxMap.lineTo(ax + p[0] * cell * 0.75, ay - p[1] * cell * 0.75);
        ctxMap.stroke();
      }
    }
    // Chosen action vector
    ctxMap.strokeStyle = "#22c55e";
    ctxMap.lineWidth = 2.6;
    ctxMap.beginPath();
    ctxMap.moveTo(ax, ay);
    ctxMap.lineTo(ax + st.lastAct[0] * cell * 0.9, ay - st.lastAct[1] * cell * 0.9);
    ctxMap.stroke();

    // Draw Imp distractor
    if (st.showImp) {
      const [ix, iy] = toPx(st.impX, st.impY);
      ctxMap.fillStyle = "#d946ef";
      ctxMap.beginPath(); ctxMap.arc(ix, iy, 5.2, 0, Math.PI * 2); ctxMap.fill();
      ctxMap.strokeStyle = "#fff"; ctxMap.lineWidth = 1.2; ctxMap.stroke();
    }

    // Draw Exit Portal (Goal)
    const [gx, gy] = toPx(st.goalX, st.goalY);
    ctxMap.fillStyle = "#22d3ee";
    ctxMap.beginPath(); ctxMap.arc(gx, gy, 7.5, 0, Math.PI * 2); ctxMap.fill();
    ctxMap.strokeStyle = "#fef08a"; ctxMap.lineWidth = 2.2; ctxMap.stroke();

    // Draw Agent triangle facing yaw
    ctxMap.save();
    ctxMap.translate(ax, ay);
    ctxMap.rotate(-st.yaw);
    ctxMap.fillStyle = "#ffffff";
    ctxMap.strokeStyle = "#0ea5e9";
    ctxMap.lineWidth = 2;
    ctxMap.beginPath();
    ctxMap.moveTo(8.5, 0); ctxMap.lineTo(-6, -5.5); ctxMap.lineTo(-4, 0); ctxMap.lineTo(-6, 5.5);
    ctxMap.closePath();
    ctxMap.fill(); ctxMap.stroke();
    ctxMap.restore();
  }

  // =========================================================================
  // 6. Live Interactive State Machine & Control Loop
  // =========================================================================
  const state = {
    grid: BASE_GRID.map(r => r.slice()),
    slammed: false,
    doorAnim: 0.0,
    mode: "sphere_surg", // sphere_surg | sphere_nosurg | goal_mse | manual
    showTorch: true,
    showImp: true,
    autoLoop: true,
    paused: false,
    speed: 1,
    x: 2.4, y: 9.2,
    prevX: 2.4, prevY: 9.2,
    dispX: 2.4, dispY: 9.2,
    yaw: 0.0, targetYaw: 0.0,
    goalX: 8.5, goalY: 9.2,
    torchShift: 0.0,
    impX: 2.5, impY: 5.0,
    prevImpX: 2.5, prevImpY: 5.0,
    dispImpX: 2.5, dispImpY: 5.0,
    impAng: 0.7,
    uFast: new Float32Array(SPH.uGridInit),
    Tfast: null,
    V: new Float32Array(S_STATES),
    b: new Float32Array(S_STATES),
    bg: new Float32Array(S_STATES),
    zg: new Float32Array(Z_DIM),
    zRaw: new Float32Array(Z_DIM),
    zSub: new Float32Array(SUB_DIM),
    zAnchor: null,
    prevZ: null,
    prevSub: null,
    cumPredDx: new Float32Array(SUB_DIM),
    prevB: null,
    prevAk: null,
    prevAct: [1, 0],
    stallStreak: 0,
    sWp: 0,
    m4Proposals: [],
    lastAct: [1, 0],
    lastRetinaHW3: null,
    trail: [[2.4, 9.2]],
    cutEdges: [],
    step: 0,
    solves: 0,
    surgeryCount: 0,
    lastSurgeryMs: null,
    lastInferMs: 0,
    tvP: 0,
    visMove: 1.0,
    vCurNorm: 0,
    solvedCooldown: 0,
    armedMidRunSlam: false,
    keys: {},
  };

  const logEl = document.getElementById("event-log");
  function pushLog(msg, color = "#cbd5e1") {
    const div = document.createElement("div");
    div.style.color = color;
    div.textContent = `[t=${String(state.step).padStart(3, "0")}] ${msg}`;
    logEl.prepend(div);
    while (logEl.children.length > 35) logEl.removeChild(logEl.lastChild);
  }

  function recomputeGoal() {
    const gRet = render360Retina(state.grid, state.goalX, state.goalY, 0.0, null);
    state.zg = encodeRetina(gRet.chw);
    state.bg = posteriorFromLatent(state.zg);
    state.Tfast = uToTransitions(state.uFast);
    state.V = bellmanVI(state.Tfast, state.bg);
  }

  function resetGraph() {
    state.uFast = new Float32Array(SPH.uGridInit);
    state.cutEdges = [];
    state.surgeryCount = 0;
    state.lastSurgeryMs = null;
    document.getElementById("stat-surg-ms").textContent = "—";
    document.getElementById("stat-surg-cnt").textContent = "0 edits (0 grad steps)";
    recomputeGoal();
    pushLog("Fast-weight Sphere graph reset to pre-surgery training prior.", "#38bdf8");
  }

  function resetEpisode(keepGraph = true) {
    if (!keepGraph) resetGraph();
    state.x = 2.4; state.y = 9.2;
    state.prevX = 2.4; state.prevY = 9.2;
    state.dispX = 2.4; state.dispY = 9.2;
    // Keep patrolling Imp in open corridor (never trapped inside walls!)
    if (isSolid(state.grid, state.impX, state.impY, 0.25)) {
      state.impX = 2.5; state.impY = 5.0;
    }
    state.prevImpX = state.impX; state.prevImpY = state.impY;
    state.dispImpX = state.impX; state.dispImpY = state.impY;
    state.yaw = 0.0; state.targetYaw = 0.0;
    state.zAnchor = null; state.prevZ = null; state.prevSub = null;
    state.cumPredDx.fill(0);
    state.prevB = null; state.prevAk = null;
    state.prevAct = [1, 0]; state.lastAct = [1, 0];
    state.stallStreak = 0;
    state.step = 0;
    state.trail = [[state.x, state.y]];
    state.solvedCooldown = 0;
    document.getElementById("solved-banner").classList.add("hidden");
    recomputeGoal();
    pushLog(`New run (${state.mode}${state.slammed ? ", BLAST DOOR SLAMMED" : ", Open Bunker"}).`, "#94a3b8");
  }

  function setBlastDoor(slam) {
    state.slammed = slam;
    state.grid[8][5] = slam ? 5 : 0;
    state.grid[9][5] = slam ? 5 : 0;
    const btn = document.getElementById("btn-slam");
    if (slam) {
      btn.textContent = "OPEN NORTH BLAST DOOR";
      btn.classList.remove("btn-slam");
      btn.classList.add("btn-open");
      state.doorAnim = 0.15;
      pushLog("🚨 NORTH BLAST DOOR SLAMMED SHUT! Unseen crimson hazard bulkhead deployed.", "#f87171");
    } else {
      btn.textContent = "SLAM NORTH BLAST DOOR";
      btn.classList.remove("btn-open");
      btn.classList.add("btn-slam");
      state.doorAnim = 0.0;
      resetGraph();
      pushLog("North Blast Door reopened & Sphere fast-weights restored.", "#34d399");
    }
  }

  function runJepaStep() {
    if (state.solvedCooldown > 0) {
      state.solvedCooldown--;
      state.prevX = state.x; state.prevY = state.y;
      state.prevImpX = state.impX; state.prevImpY = state.impY;
      if (state.solvedCooldown === 0 && state.autoLoop) {
        resetEpisode(true);
      }
      return;
    }

    const tStart = performance.now();
    const ts = state.showTorch ? state.torchShift : 0.0;
    const imp = state.showImp ? [state.impX, state.impY] : null;
    const ret = render360Retina(state.grid, state.x, state.y, ts, imp);
    state.lastRetinaHW3 = ret.hw3;

    // 1. Real Conv2d + CoordConv Encode -> 24D Latent + LP2 Causal Subspace
    const zt = encodeRetina(ret.chw);
    const zsub = projectSubspace(zt);
    const e = encodeSphereFromSub(zsub);
    state.zRaw = zt;
    state.zSub = zsub;

    const em = emissionUnnorm(e, 0.75);
    let T = state.Tfast;

    // 2. Exact Sequential Bayesian HMM Filter + Color-Agnostic JEPA Causal-Progress Stall & Passage Surgery
    if (state.prevB !== null && state.prevAk !== null && state.mode !== "manual") {
      // Compare actual LP2 displacement against JEPA's OWN forward predictor f_theta(z_{t-1}, a_{t-1})!
      const zHat = predictLatent(state.prevZ, state.prevAct[0], state.prevAct[1]);
      const zHatSub = projectSubspace(zHat);
      let dotStep = 0, normPred2 = 0;
      for (let d = 0; d < SUB_DIM; d++) {
        const dp = zHatSub[d] - state.prevSub[d];
        const da = zsub[d] - state.prevSub[d];
        dotStep += da * dp;
        normPred2 += dp * dp;
        state.cumPredDx[d] += dp;
      }
      let dotCum = 0, normCum2 = 0, distAnc2 = 0;
      for (let d = 0; d < SUB_DIM; d++) {
        const daC = zsub[d] - state.zAnchor[d];
        dotCum += daC * state.cumPredDx[d];
        normCum2 += state.cumPredDx[d] * state.cumPredDx[d];
        distAnc2 += daC * daC;
      }
      const rhoStep = dotStep / Math.max(normPred2, 1e-4);
      const rhoCum = dotCum / Math.max(normCum2, 1e-4);
      const distAnc = Math.sqrt(distAnc2);
      state.visMove = rhoCum;

      const jepaBlocked = (rhoStep < 0.25 && rhoCum < 0.25);
      const isStalled = jepaBlocked || (distAnc < 0.21);

      const bPred = new Float32Array(S_STATES);
      for (let i = 0; i < S_STATES; i++) {
        const bi = state.prevB[i];
        if (bi < 1e-6) continue;
        const base = (state.prevAk * S_STATES + i) * S_STATES;
        for (let j = 0; j < S_STATES; j++) bPred[j] += bi * T[base + j];
      }

      const bNew = new Float32Array(S_STATES);
      if (isStalled) {
        state.stallStreak++;
        // Freeze belief immediately when JEPA forward predictor detects non-progress (blocks OOD teleportation
        // on ANY unseen obstacle color!), or on sustained anchor stall (stallStreak >= 2).
        if (jepaBlocked || state.stallStreak >= 2) {
          bNew.set(state.prevB);
        } else {
          let bSum = 0;
          for (let s = 0; s < S_STATES; s++) { bNew[s] = bPred[s] * (em[s] + 0.005); bSum += bNew[s]; }
          if (bSum < 1e-8) bNew.set(bPred);
          else { const invB = 1.0 / bSum; for (let s = 0; s < S_STATES; s++) bNew[s] *= invB; }
        }
      } else {
        let bSum = 0;
        for (let s = 0; s < S_STATES; s++) { bNew[s] = bPred[s] * (em[s] + 0.005); bSum += bNew[s]; }
        if (bSum < 1e-8) bNew.set(bPred);
        else { const invB = 1.0 / bSum; for (let s = 0; s < S_STATES; s++) bNew[s] *= invB; }
        state.stallStreak = 0;
        state.zAnchor = new Float32Array(zsub);
        state.cumPredDx.fill(0);
      }
      let tv = 0;
      for (let s = 0; s < S_STATES; s++) tv += Math.abs(bNew[s] - bPred[s]);
      state.b = bNew;
      state.tvP = 0.5 * tv;

      if (state.mode === "sphere_surg" && state.stallStreak >= 4) {
        const ts0 = performance.now();
        let pbMax = 1e-8, topFrom = 0;
        for (let i = 0; i < S_STATES; i++) {
          if (state.prevB[i] > pbMax) { pbMax = state.prevB[i]; topFrom = i; }
        }
        // Identify the blocked downstream state sBlocked along intended action prevAk
        let sBlocked = -1, bestOut = 0.02;
        const baseTop = (state.prevAk * S_STATES + topFrom) * S_STATES;
        for (let j = 0; j < S_STATES; j++) {
          if (j !== topFrom && T[baseTop + j] > bestOut) { bestOut = T[baseTop + j]; sBlocked = j; }
        }

        // Exact 1-shot Radius-2 Fisher-Rao passage surgery (0 gradient steps!):
        // (a) Sever blocked physical passage topFrom -> sBlocked across ALL actions (never cut sBlocked itself)
        if (sBlocked >= 0) {
          for (let a = 0; a < 8; a++) {
            for (let i = 0; i < S_STATES; i++) {
              if (i === sBlocked || state.prevB[i] / pbMax <= 0.15) continue;
              const base = (a * S_STATES + i) * S_STATES;
              if (state.uFast[base + sBlocked] !== 0) {
                state.uFast[base + sBlocked] = 0.0;
                let n2 = 0;
                for (let j = 0; j < S_STATES; j++) n2 += state.uFast[base + j] * state.uFast[base + j];
                if (n2 < 1e-8) { state.uFast[base + i] = 2.0; }
                else {
                  const sc = 2.0 / Math.sqrt(n2);
                  for (let j = 0; j < S_STATES; j++) state.uFast[base + j] *= sc;
                }
              }
            }
          }
        }
        // (b) Self-loop the blocked directional cone (prevAk +- 1) on active pre-collision rows
        for (const da of [-1, 0, 1]) {
          const ak2 = (state.prevAk + da + 8) % 8;
          for (let i = 0; i < S_STATES; i++) {
            if (i === sBlocked || state.prevB[i] / pbMax <= 0.15) continue;
            const base = (ak2 * S_STATES + i) * S_STATES;
            for (let j = 0; j < S_STATES; j++) state.uFast[base + j] = (j === i) ? 2.0 : 0.0;
          }
        }
        // (c) Collapse belief cleanly onto pre-collision anchor topFrom (eliminates any leaked OOD tail)
        state.b.fill(0);
        state.b[topFrom] = 1.0;

        const surgMs = performance.now() - ts0;
        state.lastSurgeryMs = surgMs;
        state.surgeryCount++;
        state.stallStreak = 0;
        state.zAnchor = new Float32Array(zsub);
        state.cumPredDx.fill(0);
        state.Tfast = uToTransitions(state.uFast);
        T = state.Tfast;
        state.V = bellmanVI(T, state.bg);

        if (sBlocked >= 0 && !state.cutEdges.some(c => c.from === topFrom && c.to === sBlocked)) {
          state.cutEdges.push({ from: topFrom, to: sBlocked });
        }
        document.getElementById("stat-surg-ms").textContent = `${surgMs.toFixed(3)} ms`;
        document.getElementById("stat-surg-cnt").textContent = `${state.surgeryCount} edit${state.surgeryCount>1?"s":""} (0 grad steps)`;
        const banner = document.getElementById("surgery-banner");
        banner.textContent = `⚡ FISHER-RAO SURGERY #${state.surgeryCount} IN ${surgMs.toFixed(3)} ms — REROUTING SOUTH!`;
        banner.classList.remove("hidden");
        setTimeout(() => banner.classList.add("hidden"), 2400);
        const vc = document.getElementById("viewport-card");
        vc.classList.remove("surgery-flash"); void vc.offsetWidth; vc.classList.add("surgery-flash");
        const toLabel = sBlocked >= 0 ? `s${sBlocked}` : `cone(a${state.prevAk})`;
        pushLog(`⚡ Fisher-Rao surgery #${state.surgeryCount} (${surgMs.toFixed(3)} ms): severed s${topFrom}→${toLabel} (ρ_jepa=${rhoCum.toFixed(2)})`, "#f87171");
      }
    } else {
      let s0 = 0;
      for (let s = 0; s < S_STATES; s++) s0 += em[s];
      const inv = 1.0 / Math.max(s0, 1e-8);
      for (let s = 0; s < S_STATES; s++) state.b[s] = em[s] * inv;
      state.zAnchor = new Float32Array(zsub);
      state.cumPredDx.fill(0);
    }

    // 3. Forward Bellman Geodesic Waypoint (skip self-loops!) + Scale-Invariant Softmax-Bellman & M=4 Scoring
    const V = state.V;
    let bV = 0, bgV = 0;
    for (let s = 0; s < S_STATES; s++) { bV += state.b[s] * V[s]; bgV += state.bg[s] * V[s]; }
    state.vCurNorm = bV / Math.max(bgV, 1e-6);

    let sWp = argmax(state.b);
    for (let hop = 0; hop < 2; hop++) {
      let bestA = 0, bestQ = -1;
      for (let a = 0; a < 8; a++) {
        const base = (a * S_STATES + sWp) * S_STATES;
        let q = 0;
        for (let j = 0; j < S_STATES; j++) q += T[base + j] * V[j];
        if (q > bestQ) { bestQ = q; bestA = a; }
      }
      const baseBest = (bestA * S_STATES + sWp) * S_STATES;
      let nextS = sWp, bestP = -1;
      for (let j = 0; j < S_STATES; j++) {
        if (j === sWp) continue;
        const sc2 = T[baseBest + j] * (V[j] + 1e-4);
        if (T[baseBest + j] > 0.03 && sc2 > bestP) { bestP = sc2; nextS = j; }
      }
      sWp = nextS;
    }
    state.sWp = sWp;

    const zWp = state.vCurNorm < 0.80 ? SPH.zCentroids.subarray(sWp * Z_DIM, (sWp + 1) * Z_DIM) : state.zg;
    const mWp = actorModes(zt, zWp);
    const mGl = actorModes(zt, state.zg);
    state.m4Proposals = mWp;

    let actExec = [0, 0];
    if (state.mode === "manual") {
      let fwd = 0, str = 0;
      if (state.keys["KeyW"] || state.keys["ArrowUp"]) fwd += 1;
      if (state.keys["KeyS"] || state.keys["ArrowDown"]) fwd -= 1;
      if (state.keys["KeyA"]) str += 1;
      if (state.keys["KeyD"]) str -= 1;
      if (state.keys["ArrowLeft"]) state.targetYaw += 0.35;
      if (state.keys["ArrowRight"]) state.targetYaw -= 0.35;
      const vx = fwd * Math.cos(state.yaw) - str * Math.sin(state.yaw);
      const vy = fwd * Math.sin(state.yaw) + str * Math.cos(state.yaw);
      actExec = [vx, vy];
    } else {
      const qByAk = new Float32Array(8);
      for (let ak = 0; ak < 8; ak++) {
        let q = 0;
        for (let i = 0; i < S_STATES; i++) {
          const bi = state.b[i];
          if (bi < 1e-6) continue;
          const base = (ak * S_STATES + i) * S_STATES;
          let rowV = 0;
          for (let j = 0; j < S_STATES; j++) rowV += T[base + j] * V[j];
          q += bi * rowV;
        }
        qByAk[ak] = q;
      }

      // Scale-invariant continuous softmax-Bellman heading (works at any discount horizon!)
      let qMax = -1e9, qMin = 1e9, qMaxIdx = 0;
      for (let ak = 0; ak < 8; ak++) {
        if (qByAk[ak] > qMax) { qMax = qByAk[ak]; qMaxIdx = ak; }
        if (qByAk[ak] < qMin) { qMin = qByAk[ak]; }
      }
      const qSpan = Math.max(qMax - qMin, 1e-6);
      const qTemp = Math.max(1e-4, 0.15 * qSpan);
      let bx = 0, by = 0;
      for (let ak = 0; ak < 8; ak++) {
        const w = Math.exp((qByAk[ak] - qMax) / qTemp);
        bx += w * SPH.actGrid[ak][0];
        by += w * SPH.actGrid[ak][1];
      }
      const bMag = Math.hypot(bx, by);
      const vBell = bMag > 1e-4 ? [bx / bMag, by / bMag] : SPH.actGrid[qMaxIdx];

      const cands = [vBell, ...mWp, ...mGl];
      for (let k = 0; k < 24; k++) {
        const th = (k / 24) * Math.PI * 2;
        cands.push([Math.cos(th), Math.sin(th)]);
      }
      let bestScore = -1e30, bestAct = vBell;

      for (let ci = 0; ci < cands.length; ci++) {
        const ca = cands[ci];
        const cm = Math.hypot(ca[0], ca[1]);
        if (cm < 0.2) continue;
        const ux = ca[0] / cm, uy = ca[1] / cm;
        const smooth = ux * state.prevAct[0] + uy * state.prevAct[1];
        let sc;
        if (state.mode === "goal_mse") {
          const zn = predictLatent(zt, ca[0], ca[1]);
          let dLoc = 0;
          for (let d = 0; d < Z_DIM; d++) { const df = zn[d] - state.zg[d]; dLoc += df * df; }
          sc = -dLoc;
        } else {
          const qp = smoothCircularQ(qByAk, ux, uy);
          if (state.vCurNorm > 0.80) {
            const zn = predictLatent(zt, ca[0], ca[1]);
            let dLoc = 0;
            for (let d = 0; d < Z_DIM; d++) { const df = zn[d] - state.zg[d]; dLoc += df * df; }
            const bn = posteriorFromLatent(zn);
            let vn = 0;
            for (let s = 0; s < S_STATES; s++) vn += bn[s] * V[s];
            sc = 0.35 * (vn + qp) - 0.55 * dLoc + 0.02 * smooth;
          } else {
            sc = qp + (0.08 * qSpan) * smooth;
          }
        }
        if (sc > bestScore) { bestScore = sc; bestAct = [ux, uy]; }
      }
      // Smooth low-pass heading blend (preserves instant 180-deg surgery reversals!)
      const align = bestAct[0] * state.prevAct[0] + bestAct[1] * state.prevAct[1];
      if (align > -0.3) {
        const sx = 0.72 * bestAct[0] + 0.28 * state.prevAct[0];
        const sy = 0.72 * bestAct[1] + 0.28 * state.prevAct[1];
        const sm = Math.hypot(sx, sy);
        if (sm > 0.15) bestAct = [sx / sm, sy / sm];
      }
      actExec = bestAct;
    }

    state.lastInferMs = performance.now() - tStart;
    state.lastAct = actExec;
    if (Math.hypot(actExec[0], actExec[1]) > 0.1) state.prevAct = actExec;
    state.prevB = new Float32Array(state.b);
    state.prevAk = nearestActionIdx(actExec[0], actExec[1]);
    state.prevZ = zt;
    state.prevSub = zsub;

    // Step physics (save prevX/prevY for constant-velocity 60-FPS linear glide!)
    state.prevX = state.x; state.prevY = state.y;
    const [nx, ny] = stepPhysics(state.grid, state.x, state.y, actExec[0], actExec[1]);
    const dxStep = nx - state.x, dyStep = ny - state.y;
    const movedDist = Math.hypot(dxStep, dyStep);
    if (state.mode !== "manual") {
      // Faithfully look directly along the real continuous JEPA movement heading (zero fake camera smoothing!)
      if (movedDist > 0.08) {
        state.targetYaw = Math.atan2(dyStep, dxStep);
      } else if (Math.hypot(actExec[0], actExec[1]) > 0.1) {
        state.targetYaw = Math.atan2(actExec[1], actExec[0]);
      }
    }
    state.x = nx; state.y = ny;
    state.step++;
    if (state.armedMidRunSlam && !state.slammed && state.x >= 3.25 && state.y >= 8.2) {
      state.armedMidRunSlam = false;
      setBlastDoor(true);
    }
    if (state.trail.length === 0 || Math.hypot(nx - state.trail[state.trail.length - 1][0], ny - state.trail[state.trail.length - 1][1]) > 0.12) {
      state.trail.push([nx, ny]);
      if (state.trail.length > 240) state.trail.shift();
    }

    // AR(1) flickering torchlight & smoothly patrolling Imp distractor
    state.prevImpX = state.impX; state.prevImpY = state.impY;
    state.torchShift = Math.max(-0.18, Math.min(0.18, 0.85 * state.torchShift + (Math.random() - 0.5) * 0.14));
    state.impAng += (Math.random() - 0.5) * 0.9;
    let nix = state.impX + Math.cos(state.impAng) * 0.42;
    let niy = state.impY + Math.sin(state.impAng) * 0.42;
    if (isSolid(state.grid, nix, niy, 0.25)) {
      state.impAng += Math.PI * 0.72;
    } else {
      state.impX = nix; state.impY = niy;
    }

    // Check goal reached
    if (Math.hypot(state.x - state.goalX, state.y - state.goalY) < 0.85) {
      state.solves++;
      state.solvedCooldown = 14;
      document.getElementById("stat-solves").textContent = `Solves: ${state.solves}`;
      const sb = document.getElementById("solved-banner");
      sb.textContent = `✓ EXIT PORTAL REACHED IN ${state.step} STEPS${state.surgeryCount > 0 ? ` (${state.surgeryCount} SURGERY DETOUR)` : ""}!`;
      sb.classList.remove("hidden");
      pushLog(`✓ SOLVED in ${state.step} steps! (mode=${state.mode}, edits=${state.surgeryCount})`, "#22c55e");
    } else if (state.step >= 120 && state.autoLoop && state.mode !== "manual") {
      pushLog(`Episode timed out at 120 steps (${state.mode} trapped without detour). Restarting...`, "#f59e0b");
      resetEpisode(true);
    }

    // Update HUD numbers
    document.getElementById("hud-step").textContent = `Step ${state.step} · ${state.lastInferMs.toFixed(2)} ms/step`;
    document.getElementById("stat-tvp").textContent = state.tvP.toFixed(3);
    document.getElementById("stat-vismove").textContent = `ρ_jepa = ${state.visMove.toFixed(2)}`;
    document.getElementById("stat-val").textContent = state.vCurNorm.toFixed(3);
    document.getElementById("stat-basin").textContent = state.vCurNorm > 0.80 ? "Goal Basin (Local MSE)" : "Macro Geodesic (Bellman)";
    document.getElementById("stat-inf-ms").textContent = `${state.lastInferMs.toFixed(2)} ms`;
    const stBadge = document.getElementById("hud-status");
    if (state.mode === "manual") {
      stBadge.textContent = "MANUAL WASD CONTROL"; stBadge.style.color = "#f59e0b";
    } else if (state.mode === "goal_mse") {
      stBadge.textContent = "BASELINE: GREEDY GOAL MSE"; stBadge.style.color = "#fb7185";
    } else if (state.surgeryCount > 0 && state.slammed) {
      stBadge.textContent = "REROUTED VIA SOUTH TUNNEL"; stBadge.style.color = "#22c55e";
    } else if (state.slammed) {
      stBadge.textContent = "BLAST DOOR SLAMMED!"; stBadge.style.color = "#f87171";
    } else {
      stBadge.textContent = "SPHERE-INTACT GEODESIC"; stBadge.style.color = "#38bdf8";
    }
  }

  function argmax(arr) {
    let b = 0, bv = -1e30;
    for (let i = 0; i < arr.length; i++) if (arr[i] > bv) { bv = arr[i]; b = i; }
    return b;
  }

  // Populate exact parameter count & probe badges from verified training metadata
  let totalParams = 0;
  for (const k in W) totalParams += W[k].data.length;
  totalParams += SUB.mu_z.length + SUB.P_dyn.length + SUB.inv_scale.length;
  totalParams += SPH.mlp0W.length + SPH.mlp0b.length + SPH.mlp2W.length + SPH.mlp2b.length + SPH.proto.length + SPH.uGridInit.length;
  document.getElementById("badge-params").textContent = `${totalParams.toLocaleString()} params · 0 grad steps`;
  const p = META.probes;
  document.getElementById("probe-pos").textContent = `Pos R²: ${p.sub_pos_r2.toFixed(2)}`;
  document.getElementById("probe-torch").textContent = `Torch R²: ${p.raw_torch_r2.toFixed(2)} → ${p.sub_torch_r2.toFixed(2)}`;
  document.getElementById("probe-imp").textContent = `Imp R²: ${p.raw_imp_r2.toFixed(2)} → ${p.sub_imp_r2.toFixed(2)}`;
  document.getElementById("verified-sr-badge").textContent =
    `Verified 30-Trial SR: Open ${META.verified_sr.open_bunker}% · Slammed+Surg ${META.verified_sr.bricked_surgery}%`;

  // Wire UI Events
  document.getElementById("btn-slam").onclick = () => {
    state.armedMidRunSlam = false;
    setBlastDoor(!state.slammed);
  };
  document.getElementById("btn-demo-slam").onclick = () => {
    state.mode = "sphere_surg";
    for (const m2 of ["sphere_surg", "sphere_nosurg", "goal_mse", "manual"]) {
      document.getElementById(`mode-${m2}`).classList.toggle("btn-active", m2 === "sphere_surg");
    }
    setBlastDoor(false);
    resetEpisode(false);
    state.armedMidRunSlam = true;
    state.paused = false;
    pushLog("🎬 Showcase armed: letting Sphere-INTACT approach North Door, then slamming it mid-run!", "#f59e0b");
  };
  document.getElementById("btn-reset").onclick = () => resetEpisode(true);
  document.getElementById("btn-reset-fw").onclick = () => resetGraph();
  document.getElementById("chk-torch").onchange = (e) => { state.showTorch = e.target.checked; };
  document.getElementById("chk-imp").onchange = (e) => { state.showImp = e.target.checked; };
  document.getElementById("chk-autoloop").onchange = (e) => { state.autoLoop = e.target.checked; };
  document.getElementById("spd-1").onclick = () => {
    state.speed = 1;
    document.getElementById("spd-1").classList.add("btn-active");
    document.getElementById("spd-2").classList.remove("btn-active");
  };
  document.getElementById("spd-2").onclick = () => {
    state.speed = 2;
    document.getElementById("spd-2").classList.add("btn-active");
    document.getElementById("spd-1").classList.remove("btn-active");
  };
  document.getElementById("btn-pause").onclick = (e) => {
    state.paused = !state.paused;
    e.target.textContent = state.paused ? "Resume" : "Pause";
    e.target.classList.toggle("btn-active", state.paused);
  };

  for (const m of ["sphere_surg", "sphere_nosurg", "goal_mse", "manual"]) {
    document.getElementById(`mode-${m}`).onclick = () => {
      state.mode = m;
      for (const m2 of ["sphere_surg", "sphere_nosurg", "goal_mse", "manual"]) {
        document.getElementById(`mode-${m2}`).classList.toggle("btn-active", m2 === m);
      }
      resetEpisode(false);
    };
  }

  cvMap.addEventListener("click", (ev) => {
    const rect = cvMap.getBoundingClientRect();
    const wx = ((ev.clientX - rect.left) / rect.width) * 11.0;
    const wy = 11.0 - ((ev.clientY - rect.top) / rect.height) * 11.0;
    if (!isSolid(state.grid, wx, wy, 0.25)) {
      state.goalX = wx; state.goalY = wy;
      recomputeGoal();
      pushLog(`Moved Exit Portal to (${wx.toFixed(1)}, ${wy.toFixed(1)}) — Bellman V*(s) updated live.`, "#22d3ee");
    }
  });

  window.addEventListener("keydown", (e) => {
    state.keys[e.code] = true;
    if (["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"].includes(e.code) && state.mode === "manual") {
      e.preventDefault();
    }
  });
  window.addEventListener("keyup", (e) => { state.keys[e.code] = false; });

  // Main 60 FPS Animation Loop: constant-velocity linear glide + smooth camera damping!
  resetEpisode(false);
  let lastFrame = performance.now();
  let accumMs = 0;

  function tick(now) {
    const dt = Math.min(0.05, (now - lastFrame) / 1000);
    lastFrame = now;

    const stepInterval = state.mode === "manual" ? 90 : (state.speed === 2 ? 95 : 180);
    if (!state.paused) {
      accumMs += dt * 1000;
      while (accumMs >= stepInterval) {
        accumMs -= stepInterval;
        runJepaStep();
      }
    }

    // Constant-velocity linear interpolation across stepInterval (zero lurch-stop pulsing!)
    const frac = Math.max(0.0, Math.min(1.0, accumMs / stepInterval));
    state.dispX = state.prevX + (state.x - state.prevX) * frac;
    state.dispY = state.prevY + (state.y - state.prevY) * frac;
    state.dispImpX = state.prevImpX + (state.impX - state.prevImpX) * frac;
    state.dispImpY = state.prevImpY + (state.impY - state.prevImpY) * frac;

    // Smooth critically-damped camera yaw (zero waypoint whiplash!)
    let dyaw = state.targetYaw - state.yaw;
    while (dyaw > Math.PI) dyaw -= Math.PI * 2;
    while (dyaw < -Math.PI) dyaw += Math.PI * 2;
    state.yaw += dyaw * Math.min(1.0, dt * 6.0);
    if (state.slammed && state.doorAnim < 1.0) state.doorAnim = Math.min(1.0, state.doorAnim + dt * 5.5);

    const stepSpd = Math.hypot(state.x - state.prevX, state.y - state.prevY);
    const bob = Math.sin(now * 0.011) * Math.min(3.0, stepSpd * 6.5);
    const tsVis = state.showTorch ? state.torchShift : 0.0;
    const impVis = state.showImp ? [state.dispImpX, state.dispImpY] : null;
    renderFirstPersonDoom(state.grid, state.dispX, state.dispY, state.yaw, tsVis, impVis, [state.goalX, state.goalY], now * 0.001, bob, state.doorAnim);

    if (state.lastRetinaHW3) drawRetina(state.lastRetinaHW3, state.yaw);
    drawLatents(state.zRaw, state.zSub);
    // Render minimap using smooth interpolated dispX/dispY so the icon glides too!
    const mapSnap = Object.assign({}, state, { x: state.dispX, y: state.dispY, impX: state.dispImpX, impY: state.dispImpY });
    drawMinimap(mapSnap);

    requestAnimationFrame(tick);
  }
  window.addEventListener("themechange", (ev) => {
    const t = ev && ev.detail && ev.detail.theme;
    if (t === "light" || t === "dark") document.documentElement.setAttribute("data-theme", t);
  });
  requestAnimationFrame(tick);
})();
</script>
</body>
</html>
"""


def build(weights_path: Path, out_path: Path, artifact_out: Path | None = None) -> None:
    raw = weights_path.read_text(encoding="utf-8")
    # Sanity-validate JSON before embedding
    data = json.loads(raw)
    html = HTML_TEMPLATE.replace("__WEIGHTS_JSON__", json.dumps(data, separators=(",", ":")))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    # Ensure GitHub Pages serves docs/ cleanly without Jekyll mangling
    nojekyll = REPO / "docs" / ".nojekyll"
    if not nojekyll.exists():
        nojekyll.write_text("", encoding="utf-8")
    print(f"Built self-contained Live 3D MiniDoom JEPA -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    if artifact_out is not None:
        artifact_out.parent.mkdir(parents=True, exist_ok=True)
        artifact_out.write_text(html, encoding="utf-8")
        print(f"Wrote artifact HTML copy -> {artifact_out} ({artifact_out.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, default=WEIGHTS_PATH)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--artifact-out", type=Path, default=None)
    args = ap.parse_args()
    build(args.weights, args.out, args.artifact_out)


if __name__ == "__main__":
    main()
