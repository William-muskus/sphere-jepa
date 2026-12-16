#!/usr/bin/env python3
"""Rocket B: Maiden Flight of Flagship FactoredAdaptiveBundleJEPA on Raw-RGB High-DOF Multi-Object World.

Benchmarks our grand-unified `FactoredAdaptiveBundleJEPA` (prod_{k=1}^K Delta^{S-1} x R^{S x f}):
  - Exact O(S^K) compositional vMF InfoNCE in O(K*M*N*S) via the distributive law
    (K=4, S=24 -> 331,776 joint states in O(96)!)
  - O(S * r_act) low-rank bilinear spherical action generator scaling to High-DOF act_dim=10
  - O(K * d) SlotCausalGate discovering a readable K x K causal dependency graph
  - Learnable bounded per-factor concentration kappa_k in [2, 16]
  - Heteroscedastic aleatoric process-uncertainty head sigma_t in the Kalman fiber
  - Exact O(log L) associative parallel_hmm_filter speedup benchmark vs sequential Bayes filter

Environment (`HighDOFMultiObjectEnv`, 16x16x3 raw RGB, act_dim=10, ZERO labels/boxes/masks):
  - Factor 1 (Rover 1): Blue 3x3 rover in [0.25, 3.75]^2, driven by a[0:2], occluded in vertical fog x in [1.55, 2.45]
  - Factor 2 (Drone 2): Orange 3x3 drone in [0.25, 3.75]^2, driven by a[2:4], occluded in horizontal fog y in [1.55, 2.45]
  - Factor 3 (Coupled Switch Sw1 in {0, 1}): Top status lamp; toggles on a[4] > 0.30 ONLY when Rover 1 has y1 > 2.0!
  - Factor 4 (Stochastic Beacon Bcn in {0..3}): Bottom 4-color beacon; advances on a[5] > 0.20 with slip p=0.15!
  - Redundant DOFs a[6:10]: 4 continuous decoy action channels (act_dim=10 total!)
  - Exogenous nuisances: Moving 2x2 purple distractor sprite + slow AR(1)=0.88 global brightness drift

Matched 4-arm showdown (all raw 16x16x3 RGB, act_dim=10, CoordConv=ON, zero labels):
  1. LeWM (SIGReg)
  2. Visual GRU-JEPA (H=128)
  3. Flat AdaptiveBundle (K=1, S=64)   [combinatorial capacity-wall ablation]
  4. FactoredBundle (K=4, S=24)        [331,776 joint states, SlotCausalGate, learnable kappa_k, aleatoric sigma_t]
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from adaptive_bundle_jepa import AdaptiveBundleSBJEPA
from factored_bundle_jepa import FactoredAdaptiveBundleJEPA, parallel_hmm_filter
from lewm_baseline import LeWorldModel
from visual_sphere_jepa import VisualContGRUJEPA


# ========================================= High-DOF Multi-Object Aliased Visual World


class HighDOFMultiObjectEnv:
    """16x16x3 raw-RGB High-DOF (act_dim=10) multi-object + coupled-switch + stochastic-beacon world."""

    def __init__(self, img_size=16, act_dim=10, step_size=0.40, beacon_slip=0.15, seed=0):
        self.img_size = int(img_size)
        self.act_dim = int(act_dim)
        self.step_size = float(step_size)
        self.beacon_slip = float(beacon_slip)
        self.lo, self.hi = 0.25, 3.75
        self.seed = int(seed)
        self._bcn_colors = np.array(
            [
                [0.95, 0.20, 0.20],  # 0: red
                [0.95, 0.85, 0.15],  # 1: yellow
                [0.15, 0.90, 0.35],  # 2: green
                [0.85, 0.25, 0.95],  # 3: magenta
            ],
            dtype=np.float32,
        )

    def _to_px(self, v):
        return int(np.clip(round((float(v) / 4.0) * (self.img_size - 3)) + 1, 1, self.img_size - 2))

    def render(self, pos1, pos2, sw1, bcn, dpos, light):
        S = self.img_size
        img = np.full((S, S, 3), 0.18, dtype=np.float32)

        # Subtle quadrant tint on borders only (center fog strips are aliased gray!)
        img[2:S - 2, 1, :] = [0.22, 0.28, 0.38]      # West edge
        img[2:S - 2, S - 2, :] = [0.38, 0.26, 0.22]  # East edge

        # Aliased vertical fog band (x in [1.55, 2.45]) & horizontal fog band (y in [1.55, 2.45])
        f0 = int(round(1.55 / 4.0 * S))
        f1 = int(round(2.45 / 4.0 * S))
        img[:, f0:f1, :] = 0.32
        img[f0:f1, :, :] = 0.32

        # Top row (y=0..1): Coupled Gate Switch Sw1 indicator bar
        if int(sw1) == 1:
            img[0:2, 2:S - 2, :] = [0.20, 0.95, 0.35]  # bright lime ON
        else:
            img[0:2, 2:S - 2, :] = [0.12, 0.30, 0.40]  # dim teal OFF

        # Bottom row (y=S-2..S): 4-phase Stochastic Corner Beacon indicator
        bc = self._bcn_colors[int(bcn) % 4]
        img[S - 2:S, 2:6, :] = bc
        img[S - 2:S, S - 6:S - 2, :] = bc

        # Rover 1 (Blue 3x3 sprite): fades 90% inside vertical fog strip x1 in [1.55, 2.45]
        x1, y1 = float(pos1[0]), float(pos1[1])
        px1 = self._to_px(x1)
        py1 = int(np.clip(round((1.0 - y1 / 4.0) * (S - 5)) + 2, 2, S - 3))
        alpha1 = 0.10 if (1.55 <= x1 <= 2.45) else 1.0
        col1 = np.array([0.15, 0.55, 1.00], dtype=np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                yy, xx = py1 + dy, px1 + dx
                if 2 <= yy < S - 2 and 0 <= xx < S:
                    w = alpha1 * (1.0 if (dx == 0 and dy == 0) else 0.7)
                    img[yy, xx] = (1.0 - w) * img[yy, xx] + w * col1

        # Drone 2 (Orange 3x3 sprite): fades 90% inside horizontal fog strip y2 in [1.55, 2.45]
        x2, y2 = float(pos2[0]), float(pos2[1])
        px2 = self._to_px(x2)
        py2 = int(np.clip(round((1.0 - y2 / 4.0) * (S - 5)) + 2, 2, S - 3))
        alpha2 = 0.10 if (1.55 <= y2 <= 2.45) else 1.0
        col2 = np.array([1.00, 0.55, 0.10], dtype=np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                yy, xx = py2 + dy, px2 + dx
                if 2 <= yy < S - 2 and 0 <= xx < S:
                    w = alpha2 * (1.0 if (dx == 0 and dy == 0) else 0.7)
                    img[yy, xx] = (1.0 - w) * img[yy, xx] + w * col2

        # Exogenous moving 2x2 purple distractor sprite
        dxp = self._to_px(dpos[0])
        dyp = int(np.clip(round((1.0 - float(dpos[1]) / 4.0) * (S - 5)) + 2, 2, S - 3))
        img[dyp:min(dyp + 2, S - 2), dxp:min(dxp + 2, S), :] = [0.75, 0.20, 0.85]

        # Global slow AR(1) brightness drift
        img = np.clip(img + float(light), 0.0, 1.0)
        return img

    def step(self, pos1, pos2, sw1, bcn, a, rng):
        p1 = np.clip(pos1 + a[0:2], self.lo, self.hi).astype(np.float32)
        p2 = np.clip(pos2 + a[2:4], self.lo, self.hi).astype(np.float32)
        # Causal coupling: Sw1 toggles ONLY when a[4] > 0.30 AND Rover 1 is in North half (y1 > 2.0)!
        new_sw1 = int(sw1)
        if float(a[4]) > 0.30 and float(pos1[1]) > 2.0:
            new_sw1 = 1 - new_sw1
        # Stochastic 4-phase beacon: advances on a[5] > 0.20 unless slip occurs
        new_bcn = int(bcn)
        if float(a[5]) > 0.20 and rng.random() > self.beacon_slip:
            new_bcn = (new_bcn + 1) % 4
        return p1, p2, new_sw1, new_bcn

    def collect_episodes(self, n_ep, ep_len, seed=0):
        rng = np.random.default_rng(seed)
        S = self.img_size
        imgs = np.empty((n_ep, ep_len, S, S, 3), dtype=np.float32)
        acts = np.empty((n_ep, ep_len - 1, self.act_dim), dtype=np.float32)
        pos1_arr = np.empty((n_ep, ep_len, 2), dtype=np.float32)
        pos2_arr = np.empty((n_ep, ep_len, 2), dtype=np.float32)
        sw1_arr = np.empty((n_ep, ep_len), dtype=np.int32)
        bcn_arr = np.empty((n_ep, ep_len), dtype=np.int32)
        dpos_arr = np.empty((n_ep, ep_len, 2), dtype=np.float32)
        light_arr = np.empty((n_ep, ep_len), dtype=np.float32)

        sw_flips = 0
        bcn_advs = 0
        for e in range(n_ep):
            p1 = rng.uniform(self.lo, self.hi, size=2).astype(np.float32)
            p2 = rng.uniform(self.lo, self.hi, size=2).astype(np.float32)
            sw1 = int(rng.integers(0, 2))
            bcn = int(rng.integers(0, 4))
            dpos = rng.uniform(self.lo, self.hi, size=2).astype(np.float32)
            light = float(rng.uniform(-0.10, 0.10))
            vel1 = rng.uniform(-0.25, 0.25, size=2).astype(np.float32)
            vel2 = rng.uniform(-0.25, 0.25, size=2).astype(np.float32)

            for t in range(ep_len):
                pos1_arr[e, t] = p1
                pos2_arr[e, t] = p2
                sw1_arr[e, t] = sw1
                bcn_arr[e, t] = bcn
                dpos_arr[e, t] = dpos
                light_arr[e, t] = light
                imgs[e, t] = self.render(p1, p2, sw1, bcn, dpos, light)
                if t == ep_len - 1:
                    break

                # Smooth persistent continuous motion for both objects + rich switch/beacon + 4 decoy DOFs
                vel1 = np.clip(0.55 * vel1 + rng.uniform(-0.30, 0.30, size=2), -self.step_size, self.step_size)
                vel2 = np.clip(0.55 * vel2 + rng.uniform(-0.30, 0.30, size=2), -self.step_size, self.step_size)
                if p1[0] < 0.55:
                    vel1[0] = abs(vel1[0])
                elif p1[0] > 3.45:
                    vel1[0] = -abs(vel1[0])
                if p1[1] < 0.55:
                    vel1[1] = abs(vel1[1])
                elif p1[1] > 3.45:
                    vel1[1] = -abs(vel1[1])
                if p2[0] < 0.55:
                    vel2[0] = abs(vel2[0])
                elif p2[0] > 3.45:
                    vel2[0] = -abs(vel2[0])
                if p2[1] < 0.55:
                    vel2[1] = abs(vel2[1])
                elif p2[1] > 3.45:
                    vel2[1] = -abs(vel2[1])

                a = np.zeros(self.act_dim, dtype=np.float32)
                a[0:2] = vel1
                a[2:4] = vel2
                a[4] = float(rng.uniform(-0.6, 0.8))   # ~36% trigger rate (flips ~18% overall when y1 > 2)
                a[5] = float(rng.uniform(-0.5, 0.7))   # ~42% trigger rate
                a[6:] = rng.uniform(-0.4, 0.4, size=self.act_dim - 6).astype(np.float32)
                acts[e, t] = a

                p1_n, p2_n, sw1_n, bcn_n = self.step(p1, p2, sw1, bcn, a, rng)
                if sw1_n != sw1:
                    sw_flips += 1
                if bcn_n != bcn:
                    bcn_advs += 1
                p1, p2, sw1, bcn = p1_n, p2_n, sw1_n, bcn_n

                dpos = np.clip(dpos + rng.uniform(-0.45, 0.45, size=2), self.lo, self.hi).astype(np.float32)
                light = float(np.clip(0.88 * light + rng.normal(0.0, 0.04), -0.14, 0.14))

        tot_steps = max(n_ep * (ep_len - 1), 1)
        return {
            "imgs": imgs,
            "acts": acts,
            "pos1": pos1_arr,
            "pos2": pos2_arr,
            "sw1": sw1_arr,
            "bcn": bcn_arr,
            "dpos": dpos_arr,
            "light": light_arr,
            "sw_flip_rate": sw_flips / tot_steps,
            "bcn_adv_rate": bcn_advs / tot_steps,
        }


# ========================================= Parallel O(log L) HMM Filter Microbenchmark


def bench_parallel_hmm_filter(B=16, S=24, lengths=(16, 64, 128), iters=8):
    """Verify bit-parity and measure wall-clock speedup of O(log L) parallel_hmm_filter vs serial loop."""
    def serial_hmm_filter(T_seq, log_r):
        Bb, L, Ss = log_r.shape
        lr0 = log_r[:, 0, :]
        r0 = mx.exp(lr0 - mx.max(lr0, axis=-1, keepdims=True))
        b = r0 / mx.maximum(mx.sum(r0, axis=-1, keepdims=True), 1e-12)
        bs, evs = [b], []
        for t in range(L - 1):
            b_pred = mx.matmul(b[:, None, :], T_seq[:, t])[:, 0, :]
            lrt = log_r[:, t + 1]
            mt = mx.max(lrt, axis=-1, keepdims=True)
            unnorm = b_pred * mx.exp(lrt - mt)
            c = mx.sum(unnorm, axis=-1)
            b = unnorm / mx.maximum(c[:, None], 1e-12)
            bs.append(b)
            evs.append(mt[:, 0] + mx.log(mx.maximum(c, 1e-12)))
        return mx.stack(bs, axis=1), mx.stack(evs, axis=1)

    rows = []
    for L in lengths:
        mx.random.seed(7 + L)
        logits_T = mx.random.normal((B, L - 1, S, S))
        T_seq = mx.softmax(logits_T, axis=-1)
        log_r = mx.random.normal((B, L, S)) * 1.5
        mx.eval(T_seq, log_r)

        # Warmup + parity check
        bp, ep = parallel_hmm_filter(T_seq, log_r)
        bs, es = serial_hmm_filter(T_seq, log_r)
        mx.eval(bp, ep, bs, es)
        max_b_err = float(mx.max(mx.abs(bp - bs)).item())
        max_ev_err = float(mx.max(mx.abs(ep - es)).item())

        t0 = time.perf_counter()
        for _ in range(iters):
            b_out, e_out = serial_hmm_filter(T_seq, log_r)
            mx.eval(b_out, e_out)
        ms_ser = 1000.0 * (time.perf_counter() - t0) / iters

        t0 = time.perf_counter()
        for _ in range(iters):
            b_out, e_out = parallel_hmm_filter(T_seq, log_r)
            mx.eval(b_out, e_out)
        ms_par = 1000.0 * (time.perf_counter() - t0) / iters

        rows.append({
            "L": int(L),
            "serial_ms": round(ms_ser, 3),
            "parallel_ms": round(ms_par, 3),
            "speedup": round(ms_ser / max(ms_par, 1e-6), 2),
            "max_b_err": max_b_err,
            "max_ev_err": max_ev_err,
        })
    return rows


# ========================================= Linear Probe & Imagination Evaluation


def _fit_ridge_cv(X, Y, alphas=(1.0, 10.0, 100.0, 1000.0)):
    """Cross-validated ridge regression (80/20 split on calibration set)."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    N, D = X.shape
    mu_x = X.mean(axis=0, keepdims=True)
    col_sd = X.std(axis=0, keepdims=True)
    sd_floor = max(0.15, float(np.percentile(col_sd, 75)) * 0.25)
    sd_x = np.maximum(col_sd, sd_floor)
    Xn = (X - mu_x) / sd_x
    Xb = np.concatenate([Xn, np.ones((N, 1), dtype=np.float64)], axis=1)

    split = max(int(0.8 * N), 1)
    Xtr, Ytr = Xb[:split], Y[:split]
    Xva, Yva = Xb[split:], Y[split:]
    G = Xtr.T @ Xtr
    Rhs = Xtr.T @ Ytr
    eye = np.eye(D + 1, dtype=np.float64)
    eye[-1, -1] = 0.0

    best_alpha, best_mse = alphas[0], float("inf")
    for a in alphas:
        W = np.linalg.solve(G + a * eye, Rhs)
        mse = float(np.mean((Xva @ W - Yva) ** 2)) if len(Xva) > 0 else 0.0
        if mse < best_mse:
            best_mse = mse
            best_alpha = a

    W_full = np.linalg.solve(Xb.T @ Xb + best_alpha * eye, Xb.T @ Y)
    return (W_full, mu_x, sd_x)


def _predict_ridge(probe_tuple, X):
    W, mu_x, sd_x = probe_tuple
    X = np.asarray(X, dtype=np.float64)
    Xn = (X - mu_x) / sd_x
    Xb = np.concatenate([Xn, np.ones((len(X), 1), dtype=np.float64)], axis=1)
    return Xb @ W


def _r2_score(Y_true, Y_pred):
    Y_true = np.asarray(Y_true, dtype=np.float64)
    Y_pred = np.asarray(Y_pred, dtype=np.float64)
    if Y_true.ndim == 1:
        Y_true = Y_true[:, None]
    if Y_pred.ndim == 1:
        Y_pred = Y_pred[:, None]
    ss_res = np.sum((Y_true - Y_pred) ** 2, axis=0)
    ss_tot = np.sum((Y_true - Y_true.mean(axis=0, keepdims=True)) ** 2, axis=0) + 1e-12
    return float(np.mean(1.0 - ss_res / ss_tot))


def _fit_clf_probe(X, y_int, n_classes):
    Y_oh = np.eye(n_classes, dtype=np.float64)[np.asarray(y_int, dtype=np.int64)]
    return _fit_ridge_cv(X, Y_oh)


def _clf_acc(probe_tuple, X, y_int):
    logits = _predict_ridge(probe_tuple, X)
    pred = np.argmax(logits, axis=-1)
    return float(np.mean(pred == np.asarray(y_int, dtype=np.int64)))


def _eval_representations(F_cal, cal, F_te, te, imag_fn, start_t=10, horizons=(1, 5, 10)):
    """Evaluate all 4 factors + exogenous nuisances + k-step open-loop joint imagination."""
    N_c, T_c, D = F_cal.shape
    N_t, T_t, _ = F_te.shape

    Xc = F_cal.reshape(N_c * T_c, D)
    Xt = F_te.reshape(N_t * T_t, D)

    p_ag1 = _fit_ridge_cv(Xc, cal["pos1"].reshape(-1, 2))
    p_ag2 = _fit_ridge_cv(Xc, cal["pos2"].reshape(-1, 2))
    p_sw1 = _fit_clf_probe(Xc, cal["sw1"].reshape(-1), 2)
    p_bcn = _fit_clf_probe(Xc, cal["bcn"].reshape(-1), 4)
    nuis_c = np.concatenate([cal["dpos"].reshape(-1, 2), cal["light"].reshape(-1, 1)], axis=-1)
    nuis_t = np.concatenate([te["dpos"].reshape(-1, 2), te["light"].reshape(-1, 1)], axis=-1)
    p_nuis = _fit_ridge_cv(Xc, nuis_c)

    ag1_r2 = 100.0 * _r2_score(te["pos1"].reshape(-1, 2), _predict_ridge(p_ag1, Xt))
    ag2_r2 = 100.0 * _r2_score(te["pos2"].reshape(-1, 2), _predict_ridge(p_ag2, Xt))
    sw1_acc = 100.0 * _clf_acc(p_sw1, Xt, te["sw1"].reshape(-1))
    bcn_acc = 100.0 * _clf_acc(p_bcn, Xt, te["bcn"].reshape(-1))
    nuis_r2 = max(0.0, _r2_score(nuis_t, _predict_ridge(p_nuis, Xt)))

    # Open-loop imagination from start_t for max(horizons) steps
    max_h = max(horizons)
    if start_t + max_h >= T_t:
        start_t = max(1, T_t - max_h - 1)
    F_im = imag_fn(te, start_t, max_h)  # (N_t, max_h, D)

    im_scores = {}
    for h in horizons:
        Fh = F_im[:, h - 1, :]
        t_idx = start_t + h
        r1 = _r2_score(te["pos1"][:, t_idx, :], _predict_ridge(p_ag1, Fh))
        r2 = _r2_score(te["pos2"][:, t_idx, :], _predict_ridge(p_ag2, Fh))
        # Normalize discrete accuracy above chance: (acc - chance) / (1 - chance)
        a_sw = (_clf_acc(p_sw1, Fh, te["sw1"][:, t_idx]) - 0.5) / 0.5
        a_bc = (_clf_acc(p_bcn, Fh, te["bcn"][:, t_idx]) - 0.25) / 0.75
        im_scores[f"Im@{h}"] = 100.0 * float(np.mean([r1, r2, a_sw, a_bc]))
        if h == max_h:
            im_scores["Ag1Im10"] = 100.0 * r1
            im_scores["Ag2Im10"] = 100.0 * r2
            im_scores["Sw1Im10"] = 100.0 * _clf_acc(p_sw1, Fh, te["sw1"][:, t_idx])
            im_scores["BcnIm10"] = 100.0 * _clf_acc(p_bcn, Fh, te["bcn"][:, t_idx])

    joint_track = float(np.mean([
        ag1_r2,
        ag2_r2,
        100.0 * ((sw1_acc / 100.0 - 0.5) / 0.5),
        100.0 * ((bcn_acc / 100.0 - 0.25) / 0.75),
    ]))
    return {
        "Ag1R2": round(ag1_r2, 2),
        "Ag2R2": round(ag2_r2, 2),
        "Sw1Acc": round(sw1_acc, 2),
        "BcnAcc": round(bcn_acc, 2),
        "JointTrack": round(joint_track, 2),
        "NuisR2": round(nuis_r2, 4),
        **{k: round(v, 2) for k, v in im_scores.items()},
    }


def _sample_chunks(data, batch_size, chunk_len, rng):
    N, T = data["imgs"].shape[:2]
    ep_idx = rng.integers(0, N, size=batch_size)
    max_t = max(T - chunk_len, 0)
    t0 = rng.integers(0, max_t + 1, size=batch_size) if max_t > 0 else np.zeros(batch_size, dtype=np.int64)
    bi = np.stack([data["imgs"][ep_idx[i], t0[i]:t0[i] + chunk_len] for i in range(batch_size)], axis=0)
    ba = np.stack([data["acts"][ep_idx[i], t0[i]:t0[i] + chunk_len - 1] for i in range(batch_size)], axis=0)
    return mx.array(bi), mx.array(ba)


# ========================================= 4 Benchmark Arms


def run_lewm(tr, cal, te, steps=900, batch_size=24, chunk_len=20, seed=0):
    t0 = time.perf_counter()
    mx.random.seed(seed)
    rng = np.random.default_rng(seed + 101)
    act_dim = tr["acts"].shape[-1]
    model = LeWorldModel(
        img_size=16, in_channels=3, latent_dim=64, act_dim=act_dim,
        n_layers=2, n_heads=4, enc_hidden=96, sigreg_lambda=0.09, num_slices=128,
        use_coord_conv=True,
    )
    opt = optim.AdamW(learning_rate=2e-3, weight_decay=1e-4)

    def loss_fn(m, bi, ba):
        loss, mse, sreg, _, _ = m.forward_sequence(bi, ba)
        return loss, (mse, sreg)

    vg = nn.value_and_grad(model, loss_fn)
    model.train()
    for step in range(1, steps + 1):
        bi, ba = _sample_chunks(tr, batch_size, chunk_len, rng)
        (loss, (mse, sreg)), grads = vg(model, bi, ba)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state, loss, mse, sreg)
        if step % max(steps // 4, 1) == 0 or step == steps:
            print(f"    step {step:4d}/{steps}: mse={float(mse.item()):.4f} sigreg={float(sreg.item()):.2f} ({time.perf_counter()-t0:.1f}s)")

    model.eval()
    F_cal = np.asarray(model.encode(mx.array(cal["imgs"])))
    F_te = np.asarray(model.encode(mx.array(te["imgs"])))

    def imag_fn(data, start_t, H):
        z_ctx = model.encode(mx.array(data["imgs"][:, :start_t + 1]))
        a_hist = mx.array(data["acts"][:, :start_t])
        a_fut = mx.array(data["acts"][:, start_t:start_t + H])
        z_im = model.imagine_from_latents(z_ctx, a_hist, a_fut)
        mx.eval(z_im)
        return np.asarray(z_im)

    res = _eval_representations(F_cal, cal, F_te, te, imag_fn)
    res["Time"] = round(time.perf_counter() - t0, 2)
    return res


def run_gru_jepa(tr, cal, te, steps=900, batch_size=24, chunk_len=20, seed=0):
    t0 = time.perf_counter()
    mx.random.seed(seed)
    rng = np.random.default_rng(seed + 202)
    act_dim = tr["acts"].shape[-1]
    model = VisualContGRUJEPA(
        img_size=16, in_channels=3, emb_dim=32, hidden_dim=128, act_dim=act_dim,
        kappa=8.0, enc_hidden=96, use_coord_conv=True,
    )
    opt = optim.AdamW(learning_rate=3e-3, weight_decay=1e-4)

    def loss_fn(m, bi, ba):
        loss, _, _, _ = m.forward_sequence(bi, ba, rollout_steps=0)
        return loss

    vg = nn.value_and_grad(model, loss_fn)
    for step in range(1, steps + 1):
        bi, ba = _sample_chunks(tr, batch_size, chunk_len, rng)
        loss, grads = vg(model, bi, ba)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state, loss)
        if step % max(steps // 4, 1) == 0 or step == steps:
            print(f"    step {step:4d}/{steps}: pmi={-float(loss.item())/math.log(2.0):.3f} bits ({time.perf_counter()-t0:.1f}s)")

    def _extract_gru(data):
        _, _, h_seq, _ = model.forward_sequence(mx.array(data["imgs"]), mx.array(data["acts"]), rollout_steps=0)
        # h_seq[:, t] corresponds to step t -> t+1 (length T-1); prepend zero init at t=0 for (N, T, H)
        z0 = mx.zeros((h_seq.shape[0], 1, h_seq.shape[2]), dtype=mx.float32)
        F = mx.concatenate([z0, h_seq], axis=1)
        mx.eval(F)
        return np.asarray(F)

    F_cal = _extract_gru(cal)
    F_te = _extract_gru(te)

    def imag_fn(data, start_t, H):
        img_hist = mx.array(data["imgs"][:, :start_t + 1])
        a_hist = mx.array(data["acts"][:, :start_t])
        a_fut = mx.array(data["acts"][:, start_t:start_t + H])
        _, h_im = model.imagine_k_steps(img_hist, a_hist, a_fut, return_hidden=True)
        mx.eval(h_im)
        return np.asarray(h_im)

    res = _eval_representations(F_cal, cal, F_te, te, imag_fn)
    res["Time"] = round(time.perf_counter() - t0, 2)
    return res


def run_flat_bundle(tr, cal, te, steps=900, batch_size=24, chunk_len=20, rollout_steps=6, seed=0):
    t0 = time.perf_counter()
    mx.random.seed(seed)
    rng = np.random.default_rng(seed + 303)
    act_dim = tr["acts"].shape[-1]
    model = AdaptiveBundleSBJEPA(
        img_size=16, in_channels=3, emb_dim=24, tangent_dim=8, act_dim=act_dim,
        n_states=64, n_basis=16, kappa=8.0, tau=2.5, enc_hidden=96,
        causal_enc=False, use_coord_conv=True, seed=seed,
    )
    opt_enc = optim.AdamW(learning_rate=3e-3, weight_decay=1e-4)
    opt_trans = optim.Adam(learning_rate=0.08)

    def loss_fn(m, bi, ba, cur_roll, cur_ent_w):
        pred_loss, ent_u, _ = m.forward_filter(
            bi, ba, update_running_log_z=True, rollout_steps=cur_roll, align_weight=0.20,
        )
        return pred_loss - cur_ent_w * ent_u, (pred_loss, ent_u)

    vg = nn.value_and_grad(model, loss_fn)
    for step in range(1, steps + 1):
        bi, ba = _sample_chunks(tr, batch_size, chunk_len, rng)
        cur_roll = rollout_steps if step > steps // 3 else 0
        frac = min(step / max(steps * 0.7, 1.0), 1.0)
        cur_ent_w = 0.08 * (1.0 - frac) + 0.015 * frac
        (_, (pl, eu)), grads = vg(model, bi, ba, cur_roll, cur_ent_w)
        g_trans = {"basis_param": grads["basis_param"]}
        g_enc = {k: v for k, v in grads.items() if k != "basis_param"}
        p_trans = {"basis_param": model.parameters()["basis_param"]}
        p_enc = {k: v for k, v in model.parameters().items() if k != "basis_param"}
        opt_enc.update(p_enc, g_enc)
        opt_trans.update(p_trans, g_trans)
        model.update(p_enc)
        model.update(p_trans)
        model.project_params()
        mx.eval(model.parameters(), opt_enc.state, opt_trans.state, pl, eu)
        if step % max(steps // 4, 1) == 0 or step == steps:
            print(f"    step {step:4d}/{steps}: pmi={-float(pl.item())/math.log(2.0):.3f} bits H={float(eu.item()):.2f} ({time.perf_counter()-t0:.1f}s)")

    def _extract(data):
        _, _, _, b_mx, Z_mx, _ = model.forward_filter(
            mx.array(data["imgs"]), mx.array(data["acts"]),
            use_running_log_z=True, return_states=True, align_weight=0.0,
        )
        F = model.bundle_features(b_mx, Z_mx)
        mx.eval(F, b_mx, Z_mx)
        return np.asarray(F), b_mx, Z_mx

    F_cal, _, _ = _extract(cal)
    F_te, b_te, Z_te = _extract(te)

    def imag_fn(data, start_t, H):
        b_im, Z_im, _ = model.imagine_k_steps(b_te[:, start_t], Z_te[:, start_t], mx.array(data["acts"][:, start_t:start_t + H]))
        F_im = model.bundle_features(b_im, Z_im)
        mx.eval(F_im)
        return np.asarray(F_im)

    res = _eval_representations(F_cal, cal, F_te, te, imag_fn)
    res["Time"] = round(time.perf_counter() - t0, 2)
    return res


def run_factored_bundle(
    tr, cal, te, n_factors=4, n_states=24, steps=900, batch_size=24, chunk_len=20, rollout_steps=6, seed=0
):
    t0 = time.perf_counter()
    mx.random.seed(seed)
    rng = np.random.default_rng(seed + 404)
    act_dim = tr["acts"].shape[-1]
    model = FactoredAdaptiveBundleJEPA(
        obs_dim=0, img_size=16, in_channels=3,
        n_factors=n_factors, n_states=n_states, factor_dim=8, tangent_dim=4,
        act_dim=act_dim, n_modes=3, act_rank=8, slot_dim=16,
        kappa_init=8.0, kappa_min=2.0, kappa_max=12.0, tau=2.5,
        enc_hidden=96, use_coord_conv=True, seed=seed,
    )
    opt_enc = optim.AdamW(learning_rate=3e-3, weight_decay=1e-4)
    opt_trans = optim.Adam(learning_rate=0.06)
    trans_keys = {"u_base"}

    def loss_fn(m, bi, ba, cur_roll, cur_ent_w, cur_gate_sp, cur_indep_w):
        pred_loss, ent_u, c_graph = m.forward_filter(
            bi, ba, update_running_log_z=True, rollout_steps=cur_roll, align_weight=0.20,
            joint_fiber=True, factor_indep_weight=cur_indep_w, per_factor_weight=0.5, act_sparse_weight=0.01,
        )
        # Encourage sparse, readable SlotCausalGate graph AFTER factors form (zero premature null slam!)
        loss = pred_loss - cur_ent_w * ent_u + cur_gate_sp * mx.mean(c_graph)
        return loss, (pred_loss, ent_u, c_graph, m._last_factor_mi)

    vg = nn.value_and_grad(model, loss_fn)
    last_graph = None
    for step in range(1, steps + 1):
        bi, ba = _sample_chunks(tr, batch_size, chunk_len, rng)
        cur_roll = rollout_steps if step > steps // 3 else 0
        cur_gate_sp = 0.005 if step > steps // 3 else 0.0
        indep_frac = min(1.0, float(step) / max(steps * 0.25, 1.0))
        cur_indep_w = 0.25 + 0.55 * indep_frac
        frac = min(step / max(steps * 0.7, 1.0), 1.0)
        cur_ent_w = 0.08 * (1.0 - frac) + 0.015 * frac
        (_, (pl, eu, cg, fmi)), grads = vg(model, bi, ba, cur_roll, cur_ent_w, cur_gate_sp, cur_indep_w)

        params = model.parameters()
        g_trans = {k: v for k, v in grads.items() if k in trans_keys}
        g_enc = {k: v for k, v in grads.items() if k not in trans_keys}
        p_trans = {k: v for k, v in params.items() if k in trans_keys}
        p_enc = {k: v for k, v in params.items() if k not in trans_keys}
        opt_enc.update(p_enc, g_enc)
        opt_trans.update(p_trans, g_trans)
        model.update(p_enc)
        model.update(p_trans)
        model.project_params()
        mx.eval(model.parameters(), opt_enc.state, opt_trans.state, pl, eu, cg, fmi)
        last_graph = cg
        if step % max(steps // 4, 1) == 0 or step == steps:
            kaps = [round(float(v), 1) for v in np.asarray(model.kappas())]
            print(
                f"    step {step:4d}/{steps}: pmi={-float(pl.item())/math.log(2.0):.3f} bits "
                f"H={float(eu.item()):.2f} fMI={float(fmi.item()):.2f} kappas={kaps} ({time.perf_counter()-t0:.1f}s)"
            )

    def _extract(data):
        _, _, cg_eval, b_mx, Z_mx = model.forward_filter(
            mx.array(data["imgs"]), mx.array(data["acts"]),
            use_running_log_z=True, return_states=True, align_weight=0.0,
        )
        F = model.bundle_features(b_mx, Z_mx)
        mx.eval(F, b_mx, Z_mx, cg_eval)
        return np.asarray(F), b_mx, Z_mx, np.asarray(cg_eval)

    F_cal, b_cal, Z_cal, _ = _extract(cal)
    F_te, b_te, Z_te, cg_te = _extract(te)

    def imag_fn(data, start_t, H):
        b_im, Z_im = model.imagine(b_te[:, start_t], Z_te[:, start_t], mx.array(data["acts"][:, start_t:start_t + H]))
        F_im = model.bundle_features(b_im, Z_im)
        mx.eval(F_im)
        return np.asarray(F_im)

    res = _eval_representations(F_cal, cal, F_te, te, imag_fn)

    # Per-factor specialization analysis!
    b_cal_np, Z_cal_np = np.asarray(b_cal), np.asarray(Z_cal)
    b_te_np, Z_te_np = np.asarray(b_te), np.asarray(Z_te)
    z_bar_c = np.sum(b_cal_np[..., None] * Z_cal_np, axis=3)  # (N, T, K, f)
    z_bar_t = np.sum(b_te_np[..., None] * Z_te_np, axis=3)
    spec = {}
    for k in range(n_factors):
        Fk_c = np.concatenate([b_cal_np[:, :, k, :], z_bar_c[:, :, k, :]], axis=-1).reshape(-1, n_states + 4)
        Fk_t = np.concatenate([b_te_np[:, :, k, :], z_bar_t[:, :, k, :]], axis=-1).reshape(-1, n_states + 4)
        spec[f"factor_{k}"] = {
            "Ag1R2": round(100.0 * _r2_score(te["pos1"].reshape(-1, 2), _predict_ridge(_fit_ridge_cv(Fk_c, cal["pos1"].reshape(-1, 2)), Fk_t)), 1),
            "Ag2R2": round(100.0 * _r2_score(te["pos2"].reshape(-1, 2), _predict_ridge(_fit_ridge_cv(Fk_c, cal["pos2"].reshape(-1, 2)), Fk_t)), 1),
            "Sw1Acc": round(100.0 * _clf_acc(_fit_clf_probe(Fk_c, cal["sw1"].reshape(-1), 2), Fk_t, te["sw1"].reshape(-1)), 1),
            "BcnAcc": round(100.0 * _clf_acc(_fit_clf_probe(Fk_c, cal["bcn"].reshape(-1), 4), Fk_t, te["bcn"].reshape(-1)), 1),
        }

    kaps_final = [round(float(v), 2) for v in np.asarray(model.kappas())]
    res["Time"] = round(time.perf_counter() - t0, 2)
    res["kappas"] = kaps_final
    res["causal_adj"] = np.round(cg_te, 4).tolist()
    res["causal_mean"] = round(float(np.mean(cg_te)), 4)
    res["specialization"] = spec
    _ = last_graph
    return res


# ========================================= Plotting


def _save_plot(results, out_dir):
    arms = list(results.keys())
    colors = ["#4c72b0", "#dd8452", "#8172b3", "#2ca02c"][: len(arms)]
    x = np.arange(len(arms))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))

    # Panel 1: Multi-factor tracking breakdown
    w = 0.19
    for idx, (lbl, key, col) in enumerate([
        ("Rover1 R2", "Ag1R2", "#4c72b0"),
        ("Drone2 R2", "Ag2R2", "#dd8452"),
        ("Sw1 Acc", "Sw1Acc", "#55a868"),
        ("Beacon Acc", "BcnAcc", "#c44e52"),
    ]):
        vals = [max(0.0, results[a][key]) for a in arms]
        axes[0].bar(x + (idx - 1.5) * w, vals, w, label=lbl, color=col)
    axes[0].set_title("4-Factor High-DOF Visual Tracking\n(16x16x3 RGB, act_dim=10, zero labels)", fontsize=10, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(arms, rotation=18, ha="right", fontsize=8.5)
    axes[0].set_ylim(0, 108)
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    # Panel 2: 10-step open-loop joint imagination
    w3 = 0.25
    for idx, (lbl, key, col) in enumerate([("k=1", "Im@1", "#4c72b0"), ("k=5", "Im@5", "#55a868"), ("k=10", "Im@10", "#c44e52")]):
        vals = [max(0.0, results[a][key]) for a in arms]
        axes[1].bar(x + (idx - 1) * w3, vals, w3, label=lbl, color=col)
    axes[1].set_title("Open-Loop Multi-Object Imagination\n(Joint Score across 4 Factors, %)", fontsize=10, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(arms, rotation=18, ha="right", fontsize=8.5)
    axes[1].set_ylim(0, 108)
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    # Panel 3: Discovered SlotCausalGate K x K adjacency matrix + learned kappa_k
    fb_key = [k for k in arms if "Factored" in k][-1]
    adj = np.asarray(results[fb_key]["causal_adj"], dtype=np.float32)
    kaps = results[fb_key]["kappas"]
    im = axes[2].imshow(adj, cmap="viridis", vmin=0.0, vmax=max(0.35, float(np.max(adj)) + 1e-3))
    K = adj.shape[0]
    axes[2].set_xticks(range(K))
    axes[2].set_yticks(range(K))
    axes[2].set_xticklabels([f"F{k}\n(k={kaps[k]:.1f})" for k in range(K)], fontsize=8.5)
    axes[2].set_yticklabels([f"F{k}" for k in range(K)], fontsize=8.5)
    axes[2].set_xlabel("Causal Parent Factor j")
    axes[2].set_ylabel("Target Factor i")
    axes[2].set_title("SlotCausalGate Adjacency & Learned kappa_k\n(O(K*d) Sparse Causal Graph)", fontsize=10, fontweight="bold")
    for i in range(K):
        for j in range(K):
            axes[2].text(j, i, f"{adj[i, j]:.2f}", ha="center", va="center", color="white" if adj[i, j] < 0.25 else "black", fontsize=8.5)
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(out_dir / "factored_bundle_showdown.png", dpi=150)
    plt.close(fig)


# ========================================= Main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--chunk-len", type=int, default=20)
    ap.add_argument("--rollout-steps", type=int, default=6)
    ap.add_argument("--n-factors", type=int, default=4)
    ap.add_argument("--n-states", type=int, default=24)
    ap.add_argument("--n-tr-ep", type=int, default=260)
    ap.add_argument("--n-cal-ep", type=int, default=60)
    ap.add_argument("--n-te-ep", type=int, default=60)
    ap.add_argument("--ep-len", type=int, default=30)
    ap.add_argument("--out", type=str, default="results/factored-bundle-s0")
    args = ap.parse_args()

    out_dir = Path(args.out)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 118)
    print(f"ROCKET B: FactoredAdaptiveBundleJEPA Maiden Flight (16x16x3 RGB, act_dim=10, K={args.n_factors}, S={args.n_states}, seed={args.seed})")
    print(f"  Factored joint capacity: {args.n_states}^{args.n_factors} = {args.n_states**args.n_factors:,} joint states in O({args.n_factors * args.n_states})!")
    print("=" * 118)

    # 1. O(log L) Parallel Associative HMM Filter microbenchmark
    print("\n[0/4] Benchmarking Exact O(log L) parallel_hmm_filter vs Sequential Bayes Filter (B=16, S=24)...")
    hmm_bench = bench_parallel_hmm_filter(B=16, S=args.n_states, lengths=(16, 64, 128), iters=6)
    for row in hmm_bench:
        print(
            f"    L={row['L']:3d}: serial={row['serial_ms']:6.2f} ms | parallel={row['parallel_ms']:6.2f} ms "
            f"| speedup={row['speedup']:5.2f}x | max_b_err={row['max_b_err']:.2e}"
        )

    # 2. Collect High-DOF Multi-Object episodes
    env = HighDOFMultiObjectEnv(img_size=16, act_dim=10, seed=args.seed)
    tr = env.collect_episodes(args.n_tr_ep, args.ep_len, seed=args.seed * 100 + 1)
    cal = env.collect_episodes(args.n_cal_ep, args.ep_len, seed=args.seed * 100 + 2)
    te = env.collect_episodes(args.n_te_ep, args.ep_len, seed=args.seed * 100 + 3)
    print(
        f"\n  Dataset: tr={args.n_tr_ep}x{args.ep_len}, cal={args.n_cal_ep}x{args.ep_len}, te={args.n_te_ep}x{args.ep_len} | "
        f"coupled Sw1 flip={100*tr['sw_flip_rate']:.1f}%/step, stochastic Bcn adv={100*tr['bcn_adv_rate']:.1f}%/step"
    )

    results = {}
    print("\n[1/4] Training LeWM (SIGReg, act_dim=10, CoordConv=ON)...")
    results["LeWM (SIGReg)"] = run_lewm(tr, cal, te, steps=args.steps, batch_size=args.batch_size, chunk_len=args.chunk_len, seed=args.seed)

    print("\n[2/4] Training Visual GRU-JEPA (H=128, act_dim=10, CoordConv=ON)...")
    results["Visual GRU-JEPA"] = run_gru_jepa(tr, cal, te, steps=args.steps, batch_size=args.batch_size, chunk_len=args.chunk_len, seed=args.seed)

    print("\n[3/4] Training Flat AdaptiveBundle (K=1, S=64 — combinatorial capacity wall)...")
    results["Flat Bundle (K=1)"] = run_flat_bundle(
        tr, cal, te, steps=args.steps, batch_size=args.batch_size, chunk_len=args.chunk_len,
        rollout_steps=args.rollout_steps, seed=args.seed,
    )

    print(f"\n[4/4] Training FactoredAdaptiveBundleJEPA (K={args.n_factors}, S={args.n_states}, SlotCausalGate, learnable kappa_k, aleatoric sigma_t)...")
    fb_label = f"FactoredBundle (K={args.n_factors})"
    results[fb_label] = run_factored_bundle(
        tr, cal, te, n_factors=args.n_factors, n_states=args.n_states,
        steps=args.steps, batch_size=args.batch_size, chunk_len=args.chunk_len,
        rollout_steps=args.rollout_steps, seed=args.seed,
    )

    print("\n" + "=" * 124)
    hdr = f"{'Arm':<20} | {'Ag1R2':>6} | {'Ag2R2':>6} | {'Sw1%':>6} | {'Bcn%':>6} | {'Joint':>6} | {'NuisR2':>6} | {'Im@1':>6} | {'Im@5':>6} | {'Im@10':>6} | {'Time':>5}"
    print(hdr)
    print("-" * len(hdr))
    for name, r in results.items():
        print(
            f"{name:<20} | {r['Ag1R2']:5.1f}% | {r['Ag2R2']:5.1f}% | {r['Sw1Acc']:5.1f}% | {r['BcnAcc']:5.1f}% | "
            f"{r['JointTrack']:5.1f}% | {r['NuisR2']:6.3f} | {r['Im@1']:5.1f}% | {r['Im@5']:5.1f}% | {r['Im@10']:5.1f}% | {r['Time']:4.1f}s"
        )
    print("=" * 124)

    fb = results[fb_label]
    print(f"FactoredBundle learned kappa_k = {fb['kappas']} | mean SlotCausalGate adj = {fb['causal_mean']:.4f}")
    print("Per-factor specialization:")
    for fk, sv in fb["specialization"].items():
        print(f"  {fk}: {sv}")

    _save_plot(results, fig_dir)
    payload = {
        "seed": args.seed,
        "args": vars(args),
        "parallel_hmm_bench": hmm_bench,
        "results": results,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved summary & figures to {out_dir}/")


if __name__ == "__main__":
    main()
