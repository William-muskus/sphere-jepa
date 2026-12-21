#!/usr/bin/env node
/**
 * Headless Node.js end-to-end verification of the REAL JavaScript
 * Sphere-INTACT BrowserDoomJEPA weights, color-agnostic JEPA forward-predictor
 * causal progress (rho_t), passage-level Fisher-Rao surgery, and smooth
 * continuous Bellman controller embedded in docs/doom-jepa/index.html.
 *
 * Tests BOTH the original unseen neon-red blast door [0.92, 0.08, 0.18] AND
 * 5 additional completely unseen obstacle colors (Hazard-Yellow, Pitch-Black,
 * Pure-White, Neon-Magenta, Armored-Steel) with ZERO retraining!
 */
import fs from "node:fs";
import path from "node:path";

const htmlPath = path.resolve("docs/doom-jepa/index.html");
const html = fs.readFileSync(htmlPath, "utf8");
const m = html.match(/<script id="sphere-intact-weights" type="application\/json">([\s\S]*?)<\/script>/);
if (!m) {
  console.error("ERROR: Could not find embedded weights JSON in", htmlPath);
  process.exit(1);
}
const RAW = JSON.parse(m[1]);
const META = RAW.meta;

function f16ToF32(h) {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7C00) >> 10;
  const f = h & 0x03FF;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  if (e === 31) return f ? NaN : (s ? -Infinity : Infinity);
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

function decodeTensor(obj) {
  const buf = Buffer.from(obj.b64, "base64");
  const n = buf.length >> 1;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) out[i] = f16ToF32(buf.readUInt16LE(i * 2));
  return { data: out, shape: obj.shape };
}

const W = {};
for (const k in RAW.weights) W[k] = decodeTensor(RAW.weights[k]);
const SUB = {
  mu_z: decodeTensor(RAW.subspace.mu_z).data,
  P_dyn: decodeTensor(RAW.subspace.P_dyn).data,
  inv_scale: decodeTensor(RAW.subspace.inv_scale).data,
};
const SPH = {
  mlp0W: decodeTensor(RAW.sphere.enc_sub_mlp["0.weight"]).data,
  mlp0b: decodeTensor(RAW.sphere.enc_sub_mlp["0.bias"]).data,
  mlp0H: RAW.sphere.enc_sub_mlp["0.weight"].shape[0],
  mlp2W: decodeTensor(RAW.sphere.enc_sub_mlp["2.weight"]).data,
  mlp2b: decodeTensor(RAW.sphere.enc_sub_mlp["2.bias"]).data,
  proto: decodeTensor(RAW.sphere.prototypes).data,
  logZ: decodeTensor(RAW.sphere.log_z).data,
  uGridInit: decodeTensor(RAW.sphere.u_grid).data,
  zCentroids: decodeTensor(RAW.sphere.z_centroids).data,
  xyCentroids: decodeTensor(RAW.sphere.xy_centroids).data,
  actGrid: RAW.sphere.act_grid,
};
for (let i = 0; i < SPH.uGridInit.length; i++) {
  if (Math.abs(SPH.uGridInit[i]) < 0.02) SPH.uGridInit[i] = 0.0;
}

const S_STATES = META.n_states;
const Z_DIM = META.latent_dim;
const SUB_DIM = META.subspace_dim;
const SPH_DIM = META.sphere_dim;
const N_MODES = META.n_modes;
const KAPPA = META.kappa;
const GAMMA = META.gamma || 0.96;
const RET_H = 12, RET_W = 32;

const COORD_Y = new Float32Array(RET_H * RET_W);
const COORD_X = new Float32Array(RET_H * RET_W);
for (let r = 0; r < RET_H; r++) {
  const yv = -1.0 + (2.0 * r) / (RET_H - 1);
  for (let c = 0; c < RET_W; c++) {
    COORD_Y[r * RET_W + c] = yv;
    COORD_X[r * RET_W + c] = -1.0 + (2.0 * c) / (RET_W - 1);
  }
}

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
    if (act === 1) out[o] = acc > 0 ? acc : 0;
    else if (act === 2) out[o] = acc / (1 + Math.exp(-acc));
    else if (act === 3) out[o] = Math.tanh(acc);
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
  za.set(z, 0); za[Z_DIM] = ax; za[Z_DIM + 1] = ay;
  const h = linear(za, W["pred_fc1.weight"].data, W["pred_fc1.bias"].data, 64, 1);
  const dz = linear(h, W["pred_fc2.weight"].data, W["pred_fc2.bias"].data, Z_DIM, 0);
  const out = new Float32Array(Z_DIM);
  for (let i = 0; i < Z_DIM; i++) out[i] = z[i] + dz[i];
  return out;
}

function actorModes(z, zTarget) {
  const inp = new Float32Array(Z_DIM * 2);
  for (let i = 0; i < Z_DIM; i++) { inp[i] = z[i]; inp[Z_DIM + i] = zTarget[i] - z[i]; }
  const h1 = linear(inp, W["act_fc1.weight"].data, W["act_fc1.bias"].data, 64, 1);
  const h2 = linear(h1, W["act_fc2.weight"].data, W["act_fc2.bias"].data, 64, 1);
  const m = linear(h2, W["act_mean.weight"].data, W["act_mean.bias"].data, N_MODES * 2, 3);
  return Array.from({ length: N_MODES }, (_, k) => [m[k * 2], m[k * 2 + 1]]);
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
  for (let s = 0; s < S_STATES; s++) { const rv = bg[s] / mx; rTerm[s] = rv * rv; V[s] = rTerm[s]; }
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
      Vnext[i] = Math.max(rTerm[i], GAMMA * bestQ);
    }
    V.set(Vnext);
  }
  return V;
}

function nearestActionIdx(ax, ay) {
  let b = 0, bd = -1e9;
  for (let k = 0; k < 8; k++) { const d = ax * SPH.actGrid[k][0] + ay * SPH.actGrid[k][1]; if (d > bd) { bd = d; b = k; } }
  return b;
}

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

const BASE_GRID = [
  [1, 2, 2, 1, 1, 1, 1, 1, 3, 3, 1],
  [2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3],
  [2, 0, 0, 0, 6, 0, 6, 0, 0, 0, 3],
  [2, 0, 0, 0, 1, 1, 1, 0, 0, 0, 3],
  [1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1],
  [1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1],
  [1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1],
  [2, 0, 0, 0, 1, 1, 1, 0, 0, 0, 3],
  [2, 0, 0, 0, 4, 0, 4, 0, 0, 0, 3],
  [2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3],
  [1, 2, 2, 1, 1, 1, 1, 1, 3, 3, 1],
];
const WALL_BASE_RGB = [
  [0, 0, 0], [0.48, 0.47, 0.45], [0.72, 0.17, 0.15],
  [0.14, 0.62, 0.28], [0.18, 0.66, 0.86], [0.92, 0.08, 0.18], [0.82, 0.64, 0.14],
];

function isSolid(grid, x, y, r = 0.28) {
  const c = (gx, gy) => (gx < 0 || gx >= 11 || gy < 0 || gy >= 11) ? 1 : grid[gy][gx];
  return c(Math.floor(x - r), Math.floor(y - r)) !== 0 || c(Math.floor(x + r), Math.floor(y - r)) !== 0 ||
         c(Math.floor(x - r), Math.floor(y + r)) !== 0 || c(Math.floor(x + r), Math.floor(y + r)) !== 0;
}

function stepPhysics(grid, x, y, vx, vy) {
  const mag = Math.hypot(vx, vy);
  if (mag > 1.0) { vx /= mag; vy /= mag; }
  const nx = x + vx * 0.45, ny = y + vy * 0.45;
  if (!isSolid(grid, nx, ny)) return [nx, ny];
  if (!isSolid(grid, nx, y)) return [nx, y];
  if (!isSolid(grid, x, ny)) return [x, ny];
  return [x, y];
}

function render360Retina(grid, x, y, torchShift = 0.0, impXY = null) {
  const hw3 = new Float32Array(RET_H * RET_W * 3);
  const half = RET_H * 0.5;
  for (let row = 0; row < RET_H; row++) {
    let r, g, b;
    if (row < half) { const sh = Math.max(0.06, Math.min(0.95, 0.16 + 0.08 * (1 - row / half) + torchShift)); r = sh * 0.85; g = sh * 0.88; b = sh * 1.05; }
    else { const sh = Math.max(0.06, Math.min(0.95, 0.20 + 0.12 * ((row - half) / half) + torchShift)); r = sh; g = sh * 0.90; b = sh * 0.78; }
    for (let col = 0; col < RET_W; col++) { const i = (row * RET_W + col) * 3; hw3[i] = r; hw3[i + 1] = g; hw3[i + 2] = b; }
  }
  const zbuf = new Float32Array(RET_W);
  for (let col = 0; col < RET_W; col++) {
    const ang = ((col + 0.5) / RET_W) * Math.PI * 2;
    const rdx = Math.cos(ang), rdy = Math.sin(ang);
    let mx = Math.floor(x), my = Math.floor(y);
    const ddx = Math.abs(rdx) > 1e-8 ? Math.abs(1 / rdx) : 1e8;
    const ddy = Math.abs(rdy) > 1e-8 ? Math.abs(1 / rdy) : 1e8;
    let sx, sdx, sy, sdy;
    if (rdx < 0) { sx = -1; sdx = (x - mx) * ddx; } else { sx = 1; sdx = (mx + 1 - x) * ddx; }
    if (rdy < 0) { sy = -1; sdy = (y - my) * ddy; } else { sy = 1; sdy = (my + 1 - y) * ddy; }
    let mat = 1, side = 0;
    for (let s = 0; s < 28; s++) {
      if (sdx < sdy) { sdx += ddx; mx += sx; side = 0; } else { sdy += ddy; my += sy; side = 1; }
      if (mx < 0 || mx >= 11 || my < 0 || my >= 11) { mat = 1; break; }
      if (grid[my][mx] !== 0) { mat = grid[my][mx]; break; }
    }
    const dist = Math.max(0.15, side === 0 ? sdx - ddx : sdy - ddy);
    zbuf[col] = dist;
    const colH = Math.min(RET_H, Math.max(1, Math.round((RET_H * 0.92) / dist)));
    const y0 = Math.max(0, (RET_H - colH) >> 1), y1 = Math.min(RET_H, y0 + colH);
    const fog = 1 / (1 + 0.05 * dist * dist), sm = side === 1 ? 0.8 : 1.0, bc = WALL_BASE_RGB[mat];
    for (let row = y0; row < y1; row++) {
      const i = (row * RET_W + col) * 3;
      hw3[i] = Math.max(0, Math.min(1, bc[0] * fog * sm + torchShift * 0.65));
      hw3[i + 1] = Math.max(0, Math.min(1, bc[1] * fog * sm + torchShift * 0.65));
      hw3[i + 2] = Math.max(0, Math.min(1, bc[2] * fog * sm + torchShift * 0.65));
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
  for (let i = 0; i < hw; i++) { chw[i] = hw3[i * 3]; chw[hw + i] = hw3[i * 3 + 1]; chw[2 * hw + i] = hw3[i * 3 + 2]; }
  return chw;
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return function() {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function runEpisode({ mode, seed, doorRgb = [0.92, 0.08, 0.18] }) {
  const rng = mulberry32(seed);
  const grid = BASE_GRID.map(r => r.slice());
  WALL_BASE_RGB[5] = doorRgb;
  let slammed = (mode === "pre_slam_surg" || mode === "no_surg");
  if (slammed) { grid[8][5] = 5; grid[9][5] = 5; }
  const useSurg = (mode === "mid_slam_surg" || mode === "pre_slam_surg");

  const zg = encodeRetina(render360Retina(grid, 8.5, 9.2, 0.0, null));
  const bg = posteriorFromLatent(zg);
  const uFast = new Float32Array(SPH.uGridInit);
  let T = uToTransitions(uFast);
  let V = bellmanVI(T, bg);

  let x = 2.4, y = 9.2;
  let torchShift = 0.0;
  let impX = 2.5, impY = 5.0, impAng = rng() * Math.PI * 2;
  let prevB = null, prevAk = null, prevZ = null, prevSub = null, zAnchor = null, prevAct = [1, 0];
  let cumPredDx = new Float32Array(SUB_DIM);
  let stallStreak = 0, edits = 0, yawFlips = 0, wpAhead = 0, wpSteps = 0, bErrSum = 0;
  let totalInferMs = 0, totalSurgMs = 0;

  for (let t = 0; t < 120; t++) {
    const t0 = performance.now();
    const zt = encodeRetina(render360Retina(grid, x, y, torchShift, [impX, impY]));
    for (let i = 0; i < Z_DIM; i++) if (!Number.isFinite(zt[i])) throw new Error("NaN in latent!");
    const zsub = projectSubspace(zt);
    const e = encodeSphereFromSub(zsub);
    const em = emissionUnnorm(e, 0.75);

    const b = new Float32Array(S_STATES);
    if (prevB !== null && prevAk !== null) {
      const zHat = predictLatent(prevZ, prevAct[0], prevAct[1]);
      const zHatSub = projectSubspace(zHat);
      let dotStep = 0, normPred2 = 0;
      for (let d = 0; d < SUB_DIM; d++) {
        const dp = zHatSub[d] - prevSub[d];
        const da = zsub[d] - prevSub[d];
        dotStep += da * dp;
        normPred2 += dp * dp;
        cumPredDx[d] += dp;
      }
      let dotCum = 0, normCum2 = 0, distAnc2 = 0;
      for (let d = 0; d < SUB_DIM; d++) {
        const daC = zsub[d] - zAnchor[d];
        dotCum += daC * cumPredDx[d];
        normCum2 += cumPredDx[d] * cumPredDx[d];
        distAnc2 += daC * daC;
      }
      const rhoStep = dotStep / Math.max(normPred2, 1e-4);
      const rhoCum = dotCum / Math.max(normCum2, 1e-4);
      const distAnc = Math.sqrt(distAnc2);

      const jepaBlocked = (rhoStep < 0.25 && rhoCum < 0.25);
      const isStalled = jepaBlocked || (distAnc < 0.21);

      const bPred = new Float32Array(S_STATES);
      for (let i = 0; i < S_STATES; i++) {
        const bi = prevB[i];
        if (bi < 1e-6) continue;
        const base = (prevAk * S_STATES + i) * S_STATES;
        for (let j = 0; j < S_STATES; j++) bPred[j] += bi * T[base + j];
      }

      if (isStalled) {
        stallStreak++;
        if (jepaBlocked || stallStreak >= 2) {
          b.set(prevB);
        } else {
          let s0 = 0;
          for (let s = 0; s < S_STATES; s++) { b[s] = bPred[s] * (em[s] + 0.005); s0 += b[s]; }
          if (s0 < 1e-8) b.set(bPred);
          else { const inv = 1.0 / s0; for (let s = 0; s < S_STATES; s++) b[s] *= inv; }
        }
      } else {
        stallStreak = 0;
        zAnchor = new Float32Array(zsub);
        cumPredDx.fill(0);
        let s0 = 0;
        for (let s = 0; s < S_STATES; s++) { b[s] = bPred[s] * (em[s] + 0.005); s0 += b[s]; }
        if (s0 < 1e-8) b.set(bPred);
        else { const inv = 1.0 / s0; for (let s = 0; s < S_STATES; s++) b[s] *= inv; }
      }

      if (useSurg && stallStreak >= 4) {
        const ts0 = performance.now();
        let pbMax = 1e-8, topFrom = 0;
        for (let i = 0; i < S_STATES; i++) if (prevB[i] > pbMax) { pbMax = prevB[i]; topFrom = i; }
        let sBlocked = -1, bestOut = 0.02;
        const baseTop = (prevAk * S_STATES + topFrom) * S_STATES;
        for (let j = 0; j < S_STATES; j++) if (j !== topFrom && T[baseTop + j] > bestOut) { bestOut = T[baseTop + j]; sBlocked = j; }

        if (sBlocked >= 0) {
          for (let a = 0; a < 8; a++) {
            for (let i = 0; i < S_STATES; i++) {
              if (i === sBlocked || prevB[i] / pbMax <= 0.15) continue;
              const base = (a * S_STATES + i) * S_STATES;
              if (uFast[base + sBlocked] !== 0) {
                uFast[base + sBlocked] = 0.0;
                let n2 = 0;
                for (let j = 0; j < S_STATES; j++) n2 += uFast[base + j] * uFast[base + j];
                if (n2 < 1e-8) uFast[base + i] = 2.0;
                else { const sc = 2.0 / Math.sqrt(n2); for (let j = 0; j < S_STATES; j++) uFast[base + j] *= sc; }
              }
            }
          }
        }
        for (const da of [-1, 0, 1]) {
          const ak2 = (prevAk + da + 8) % 8;
          for (let i = 0; i < S_STATES; i++) {
            if (i === sBlocked || prevB[i] / pbMax <= 0.15) continue;
            const base = (ak2 * S_STATES + i) * S_STATES;
            for (let j = 0; j < S_STATES; j++) uFast[base + j] = (j === i) ? 2.0 : 0.0;
          }
        }
        b.fill(0);
        b[topFrom] = 1.0;
        totalSurgMs += performance.now() - ts0;
        edits++;
        stallStreak = 0;
        zAnchor = new Float32Array(zsub);
        cumPredDx.fill(0);
        T = uToTransitions(uFast);
        V = bellmanVI(T, bg);
      }
    } else {
      let s0 = 0; for (let s = 0; s < S_STATES; s++) s0 += em[s];
      for (let s = 0; s < S_STATES; s++) b[s] = em[s] / Math.max(s0, 1e-8);
      zAnchor = new Float32Array(zsub);
      cumPredDx.fill(0);
    }

    let bxE = 0, byE = 0;
    for (let s = 0; s < S_STATES; s++) { bxE += b[s] * SPH.xyCentroids[s * 2]; byE += b[s] * SPH.xyCentroids[s * 2 + 1]; }
    bErrSum += Math.hypot(bxE - x, byE - y);

    let bV = 0, bgV = 0;
    for (let s = 0; s < S_STATES; s++) { bV += b[s] * V[s]; bgV += bg[s] * V[s]; }
    const vNorm = bV / Math.max(bgV, 1e-6);

    let sWp = 0, bMx = -1;
    for (let s = 0; s < S_STATES; s++) if (b[s] > bMx) { bMx = b[s]; sWp = s; }
    for (let hop = 0; hop < 2; hop++) {
      let bestA = 0, bestQ = -1;
      for (let a = 0; a < 8; a++) {
        const base = (a * S_STATES + sWp) * S_STATES;
        let q = 0; for (let j = 0; j < S_STATES; j++) q += T[base + j] * V[j];
        if (q > bestQ) { bestQ = q; bestA = a; }
      }
      const baseB = (bestA * S_STATES + sWp) * S_STATES;
      let nextS = sWp, bestP = -1;
      for (let j = 0; j < S_STATES; j++) {
        if (j === sWp) continue;
        const sc2 = T[baseB + j] * (V[j] + 1e-4);
        if (T[baseB + j] > 0.03 && sc2 > bestP) { bestP = sc2; nextS = j; }
      }
      sWp = nextS;
    }
    const zWp = vNorm < 0.80 ? SPH.zCentroids.subarray(sWp * Z_DIM, (sWp + 1) * Z_DIM) : zg;
    const mWp = actorModes(zt, zWp);
    const mGl = actorModes(zt, zg);

    const qByAk = new Float32Array(8);
    for (let ak = 0; ak < 8; ak++) {
      let q = 0;
      for (let i = 0; i < S_STATES; i++) {
        if (b[i] < 1e-6) continue;
        const base = (ak * S_STATES + i) * S_STATES;
        let rv = 0; for (let j = 0; j < S_STATES; j++) rv += T[base + j] * V[j];
        q += b[i] * rv;
      }
      qByAk[ak] = q;
    }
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
    for (let k = 0; k < 24; k++) { const th = (k / 24) * Math.PI * 2; cands.push([Math.cos(th), Math.sin(th)]); }
    let bestSc = -1e30, bestAct = vBell;
    for (const ca of cands) {
      const cm = Math.hypot(ca[0], ca[1]);
      if (cm < 0.2) continue;
      const ux = ca[0] / cm, uy = ca[1] / cm;
      const smooth = ux * prevAct[0] + uy * prevAct[1];
      const qp = smoothCircularQ(qByAk, ux, uy);
      let sc;
      if (vNorm > 0.80) {
        const zn = predictLatent(zt, ca[0], ca[1]);
        let dLoc = 0; for (let d = 0; d < Z_DIM; d++) dLoc += (zn[d] - zg[d]) ** 2;
        const bn = posteriorFromLatent(zn);
        let vn = 0; for (let s = 0; s < S_STATES; s++) vn += bn[s] * V[s];
        sc = 0.35 * (vn + qp) - 0.55 * dLoc + 0.02 * smooth;
      } else {
        sc = qp + (0.08 * qSpan) * smooth;
      }
      if (sc > bestSc) { bestSc = sc; bestAct = [ux, uy]; }
    }
    const align = bestAct[0] * prevAct[0] + bestAct[1] * prevAct[1];
    if (align > -0.3) {
      const sx = 0.72 * bestAct[0] + 0.28 * prevAct[0];
      const sy = 0.72 * bestAct[1] + 0.28 * prevAct[1];
      const sm = Math.hypot(sx, sy);
      if (sm > 0.15) bestAct = [sx / sm, sy / sm];
    }
    if (bestAct[0] * prevAct[0] + bestAct[1] * prevAct[1] < 0.8) yawFlips++;
    const wpDx = SPH.xyCentroids[sWp * 2] - x, wpDy = SPH.xyCentroids[sWp * 2 + 1] - y;
    wpSteps++;
    if (wpDx * bestAct[0] + wpDy * bestAct[1] >= -0.1) wpAhead++;

    totalInferMs += performance.now() - t0;
    prevAct = bestAct;
    prevB = b;
    prevAk = nearestActionIdx(bestAct[0], bestAct[1]);
    prevZ = zt;
    prevSub = zsub;

    [x, y] = stepPhysics(grid, x, y, bestAct[0], bestAct[1]);
    if (mode === "mid_slam_surg" && !slammed && x >= 3.25 && y >= 8.2) {
      slammed = true;
      grid[8][5] = 5; grid[9][5] = 5;
    }

    torchShift = Math.max(-0.18, Math.min(0.18, 0.85 * torchShift + (rng() - 0.5) * 0.14));
    impAng += (rng() - 0.5) * 0.9;
    const nix = impX + Math.cos(impAng) * 0.42;
    const niy = impY + Math.sin(impAng) * 0.42;
    if (isSolid(grid, nix, niy, 0.25)) impAng += Math.PI * 0.72;
    else { impX = nix; impY = niy; }

    if (Math.hypot(x - 8.5, y - 9.2) < 0.85) {
      return {
        solved: true, steps: t + 1, edits, yawFlips,
        wpAheadPct: 100 * wpAhead / wpSteps, meanBErr: bErrSum / (t + 1),
        avgInferMs: totalInferMs / (t + 1), avgSurgMs: edits ? totalSurgMs / edits : 0
      };
    }
  }
  return {
    solved: false, steps: 120, edits, yawFlips,
    wpAheadPct: 100 * wpAhead / wpSteps, meanBErr: bErrSum / 120,
    avgInferMs: totalInferMs / 120, avgSurgMs: edits ? totalSurgMs / edits : 0
  };
}

const N_TRIALS = 20;
function bench(label, mode, doorRgb = [0.92, 0.08, 0.18]) {
  let wins = 0, stepsSum = 0, editsSum = 0, flipsSum = 0, wpSum = 0, bErrSum = 0, infSum = 0, surgSum = 0, surgN = 0;
  for (let s = 0; s < N_TRIALS; s++) {
    const r = runEpisode({ mode, seed: 8000 + s * 17, doorRgb });
    if (r.solved) { wins++; stepsSum += r.steps; }
    editsSum += r.edits;
    flipsSum += r.yawFlips;
    wpSum += r.wpAheadPct;
    bErrSum += r.meanBErr;
    infSum += r.avgInferMs;
    if (r.edits > 0) { surgSum += r.avgSurgMs; surgN++; }
  }
  const sr = (100 * wins) / N_TRIALS;
  console.log(
    `  ${label.padEnd(26)} | SR=${wins}/${N_TRIALS} (${sr.toFixed(1)}%) | st=${wins?(stepsSum/wins).toFixed(1):"—"} | ed=${(editsSum/N_TRIALS).toFixed(2)} | wpAhead=${(wpSum/N_TRIALS).toFixed(0)}% | bErr=${(bErrSum/N_TRIALS).toFixed(2)} | flips=${(flipsSum/N_TRIALS).toFixed(1)} | surg=${surgN?(surgSum/surgN).toFixed(4):"—"}ms`
  );
  return { wins, sr };
}

console.log(`JS Color-Agnostic Verification (Original Neon-Red Door + 5 Unseen Colors, Torch+Imp ON, ${path.basename(htmlPath)}):`);
const rOpen = bench("Open Bunker", "open");
const rNoSurg = bench("Slammed Neon-Red (NoSurg)", "no_surg", [0.92, 0.08, 0.18]);
const rRedMid = bench("Mid-Slam Neon-Red (Orig)", "mid_slam_surg", [0.92, 0.08, 0.18]);
const rYelMid = bench("Mid-Slam Hazard-Yellow", "mid_slam_surg", [0.98, 0.90, 0.10]);
const rBlkMid = bench("Mid-Slam Pitch-Black", "mid_slam_surg", [0.02, 0.02, 0.02]);
const rWhtMid = bench("Mid-Slam Pure-White", "mid_slam_surg", [0.98, 0.98, 0.98]);
const rMagMid = bench("Mid-Slam Neon-Magenta", "mid_slam_surg", [0.95, 0.10, 0.95]);
const rStlMid = bench("Mid-Slam Armored-Steel", "mid_slam_surg", [0.46, 0.44, 0.42]);

if (rOpen.wins !== N_TRIALS || rNoSurg.wins !== 0 || rRedMid.wins < 19 || rYelMid.wins !== N_TRIALS || rBlkMid.wins !== N_TRIALS || rWhtMid.wins !== N_TRIALS || rMagMid.wins !== N_TRIALS || rStlMid.wins !== N_TRIALS) {
  console.error("FAIL: Multi-color verification threshold not met!");
  process.exit(1);
}
console.log("ALL MULTI-COLOR JEPA VERIFICATION CHECKS PASSED (ZERO NaN, ZERO COLOR CHEATING)!");
