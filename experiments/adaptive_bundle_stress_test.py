"""3-in-1 Audit Stress Test for AdaptiveBundleSBJEPA (Closing Gaps #1, #4, #5, #6).

Environment: Two-Doorway Aliased Visual Two-Room (16x16x3 RGB + lighting + 2 distractors).
  World [0, 4]^2 divided at x = 2.0 by a solid wall with TWO doorways:
    - Top doorway:    y in [2.70, 3.35]  (gets BRICKED SHUT at test time in Stress Test 3!)
    - Bottom doorway: y in [0.65, 1.30]  (stays open as the alternate route!)
  Central pillar y in [1.30, 2.70] blocks greedy straight-line cross-room trajectories,
  and left/right room interiors are visually identical (perceptual aliasing!).

3 Decisive Stress Tests comparing Visual GRU-JEPA, FiberSBJEPA (v1), AdaptiveBundle (Frozen),
and AdaptiveBundle (Global Bellman + 1-Shot Fisher-Rao Fast Weights):
  1. Cold-Start Multimodal Aliasing (Gap #1):
     Spawn COLD (0 prior frames) inside identical-looking Left/Right room cores, take 4 blind
     continuous actions, then hit a wall to disambiguate — tests parallel-transport bundle vs
     unimodal fibers! Also verifies streaming deployment with ZERO ref_e bank (Gap #5).
  2. Long-Horizon Cross-Room Wall Navigation (Gap #6):
     Start in Left Room, goal photo in Right Room across the solid central pillar — tests
     <0.5 ms Global Sphere-Graph Bellman Value Iteration + Local Fiber-MPC vs myopic H=5 CEM!
  3. Mid-Episode World Shift — Bricked Top Doorway (Gap #4):
     At test time (ZERO gradient retraining!), brick shut the Top doorway. Agent starts near
     Top doorway targeting Top-Right corner. Tests whether Bayesian surprise (-log c_t) +
     1-shot local Fisher-Rao sphere fast-weight updates + instant Bellman replanning reroute
     through the Bottom doorway with ZERO catastrophic forgetting on untouched states!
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from adaptive_bundle_jepa import AdaptiveBundleSBJEPA
from visual_sphere_jepa import FiberSBJEPA, VisualContGRUJEPA


# ============================================================ Two-Doorway Aliased World


class TwoDoorwayVisualEnv:
    """16x16x3 RGB Egocentric Two-Doorway Aliased World with runtime doorway blocking."""

    def __init__(self, img_size=16, seed=0):
        self.img_size = int(img_size)
        self.size = 4.0
        self.margin = 0.22
        self.wall_x = 2.0
        self.wall_half_t = 0.12
        self.top_door = (2.70, 3.35)
        self.bot_door = (0.65, 1.30)
        self.view_r = 0.62
        self.act_lim = 0.34
        self.seed = int(seed)

        g = np.linspace(-self.view_r, self.view_r, self.img_size, dtype=np.float32)
        self._gx, self._gy = np.meshgrid(g, g)
        self._corners = [
            (0.28, 0.28, np.array([0.92, 0.20, 0.20], dtype=np.float32)),  # SW red
            (3.72, 0.28, np.array([0.20, 0.84, 0.30], dtype=np.float32)),  # SE green
            (0.28, 3.72, np.array([0.22, 0.42, 0.94], dtype=np.float32)),  # NW blue
            (3.72, 3.72, np.array([0.94, 0.78, 0.16], dtype=np.float32)),  # NE yellow
        ]

    def is_aliased_interior(self, pos):
        x, y = pos[..., 0], pos[..., 1]
        r = self.view_r + 0.02
        far_outer = (x > r) & (x < self.size - r) & (y > r) & (y < self.size - r)
        far_mid = np.abs(x - self.wall_x) > (r + self.wall_half_t)
        return far_outer & far_mid

    def step_pos(self, pos, act, block_top_door=False):
        x, y = float(pos[0]), float(pos[1])
        ax = float(np.clip(act[0], -self.act_lim, self.act_lim))
        ay = float(np.clip(act[1], -self.act_lim, self.act_lim))
        wall_lo = self.wall_x - self.wall_half_t - 0.10
        wall_hi = self.wall_x + self.wall_half_t + 0.10

        for _ in range(2):
            nx = float(np.clip(x + 0.5 * ax, self.margin, self.size - self.margin))
            ny = float(np.clip(y + 0.5 * ay, self.margin, self.size - self.margin))
            in_bot = (self.bot_door[0] + 0.08) <= ny <= (self.bot_door[1] - 0.08)
            in_top = (not block_top_door) and ((self.top_door[0] + 0.08) <= ny <= (self.top_door[1] - 0.08))
            if not (in_bot or in_top):
                crossed = (x <= wall_lo and nx > wall_lo) or (x >= wall_hi and nx < wall_hi) or (wall_lo < nx < wall_hi)
                if crossed:
                    nx = wall_lo if x < self.wall_x else wall_hi
            x, y = nx, ny
        return np.array([x, y], dtype=np.float32)

    def render_frame(self, pos, distractor, light_gain, light_tint, block_top_door=False, rng=None):
        wx = float(pos[0]) + self._gx
        wy = float(pos[1]) + self._gy
        H, W = self.img_size, self.img_size

        # Visually identical aliased floor in both Left and Right rooms!
        img = np.broadcast_to(np.array([0.46, 0.47, 0.50], dtype=np.float32), (H, W, 3)).copy()

        # Distinct outer walls
        img[wx < 0.0] = np.array([0.20, 0.24, 0.42], dtype=np.float32)
        img[wx > self.size] = np.array([0.42, 0.22, 0.20], dtype=np.float32)
        img[wy < 0.0] = np.array([0.22, 0.38, 0.24], dtype=np.float32)
        img[wy > self.size] = np.array([0.38, 0.34, 0.18], dtype=np.float32)

        # Central dividing wall at x=2.0 (when block_top_door=True, Top doorway becomes solid wall!)
        in_wx = np.abs(wx - self.wall_x) <= self.wall_half_t
        in_bot = (wy >= self.bot_door[0]) & (wy <= self.bot_door[1])
        in_top = (not block_top_door) & (wy >= self.top_door[0]) & (wy <= self.top_door[1])
        wall_m = in_wx & (~in_bot) & (~in_top) & (wx >= 0.0) & (wx <= self.size) & (wy >= 0.0) & (wy <= self.size)
        img[wall_m] = np.array([0.14, 0.16, 0.20], dtype=np.float32)

        # Doorway jamb cues (cyan = top door, teal = bottom door)
        for jy, jcol in [
            (self.top_door[0], [0.15, 0.80, 0.88]),
            (self.top_door[1], [0.15, 0.80, 0.88]),
            (self.bot_door[0], [0.85, 0.48, 0.15]),
            (self.bot_door[1], [0.85, 0.48, 0.15]),
        ]:
            m = ((wx - self.wall_x) ** 2 + (wy - jy) ** 2) < 0.16 ** 2
            img[m] = np.array(jcol, dtype=np.float32)

        # Corner beacons
        for cx, cy, col in self._corners:
            m = ((wx - cx) ** 2 + (wy - cy) ** 2) < 0.24 ** 2
            img[m] = col

        # 2 moving colored distractors
        for k, dcol in enumerate(([0.95, 0.25, 0.85], [0.25, 0.92, 0.70])):
            dx = distractor[2 * k] * (self.view_r * 0.72)
            dy = distractor[2 * k + 1] * (self.view_r * 0.72)
            m = ((self._gx - dx) ** 2 + (self._gy - dy) ** 2) < 0.12 ** 2
            img[m] = np.array(dcol, dtype=np.float32)

        img = img * float(light_gain) + light_tint[None, None, :]
        if rng is not None:
            img = img + rng.normal(0.0, 0.015, size=img.shape).astype(np.float32)
        return np.clip(img, 0.0, 1.0).astype(np.float32)

    def collect_episodes(self, n_episodes, ep_len, seed):
        """Balanced 3-regime explorer covering Left room, Right room, and clean Top/Bottom doorway crossings."""
        rng = np.random.default_rng(seed)
        imgs = np.empty((n_episodes, ep_len, self.img_size, self.img_size, 3), dtype=np.float32)
        acts = np.empty((n_episodes, ep_len - 1, 2), dtype=np.float32)
        pos_arr = np.empty((n_episodes, ep_len, 2), dtype=np.float32)
        nuis_arr = np.empty((n_episodes, ep_len, 8), dtype=np.float32)

        for ep in range(n_episodes):
            regime = ep % 3  # 0=Left room, 1=Right room, 2=Cross-room doorway traversal
            if regime == 0:
                x0 = rng.uniform(0.28, 1.72)
            elif regime == 1:
                x0 = rng.uniform(2.28, 3.72)
            else:
                x0 = rng.uniform(0.32, 1.68) if (ep % 6 < 3) else rng.uniform(2.32, 3.68)
            y0 = rng.uniform(0.28, 3.72)
            pos = np.array([x0, y0], dtype=np.float32)
            vel = rng.uniform(-0.18, 0.18, size=2).astype(np.float32)
            dist = rng.uniform(-1.0, 1.0, size=4).astype(np.float32)
            dvel = rng.uniform(-0.25, 0.25, size=4).astype(np.float32)
            lg = float(rng.uniform(0.86, 1.14))
            lt = rng.uniform(-0.06, 0.06, size=3).astype(np.float32)

            if regime == 2:
                # Clean 3-waypoint cross-room route through Top (y=3.025) or Bottom (y=0.975) doorway
                dy = 3.025 if ((ep // 3) % 2 == 0) else 0.975
                going_east = (x0 < self.wall_x)
                wps = [
                    np.array([1.68 if going_east else 2.32, dy], dtype=np.float32),
                    np.array([2.32 if going_east else 1.68, dy], dtype=np.float32),
                    np.array([rng.uniform(2.40, 3.72) if going_east else rng.uniform(0.28, 1.60), rng.uniform(0.30, 3.70)], dtype=np.float32),
                ]
                wi = 0
            else:
                x_lo, x_hi = (0.26, 1.74) if regime == 0 else (2.26, 3.74)
                target = np.array([rng.uniform(x_lo, x_hi), rng.uniform(0.26, 3.74)], dtype=np.float32)

            for t in range(ep_len):
                pos_arr[ep, t] = pos
                nuis_arr[ep, t] = np.concatenate([dist, [lg], lt])
                imgs[ep, t] = self.render_frame(pos, dist, lg, lt, rng=rng)
                if t == ep_len - 1:
                    break
                if regime == 2:
                    while wi < 2 and float(np.linalg.norm(pos - wps[wi])) < 0.30:
                        wi += 1
                    tgt = wps[wi]
                    if wi == 2 and float(np.linalg.norm(pos - tgt)) < 0.35:
                        # Continue exploring destination room cleanly
                        x_lo, x_hi = (2.28, 3.72) if pos[0] > self.wall_x else (0.28, 1.72)
                        wps[2] = np.array([rng.uniform(x_lo, x_hi), rng.uniform(0.28, 3.72)], dtype=np.float32)
                        tgt = wps[2]
                else:
                    if t % 7 == 0 or float(np.linalg.norm(pos - target)) < 0.32:
                        target = np.array([rng.uniform(x_lo, x_hi), rng.uniform(0.26, 3.74)], dtype=np.float32)
                    tgt = target

                to_t = tgt - pos
                to_t = to_t / (np.linalg.norm(to_t) + 1e-6)
                vel = 0.45 * vel + 0.22 * to_t + rng.normal(0.0, 0.08, size=2).astype(np.float32)
                act = np.clip(vel, -self.act_lim, self.act_lim).astype(np.float32)
                acts[ep, t] = act
                pos = self.step_pos(pos, act)
                dvel = 0.7 * dvel + rng.normal(0.0, 0.22, size=4).astype(np.float32)
                dist = np.clip(dist + dvel, -1.0, 1.0).astype(np.float32)
                lg = float(np.clip(0.92 * lg + 0.08 + rng.normal(0.0, 0.04), 0.80, 1.20))
                lt = np.clip(0.90 * lt + rng.normal(0.0, 0.02, size=3), -0.08, 0.08).astype(np.float32)

        return {"imgs": imgs, "acts": acts, "pos": pos_arr, "nuis": nuis_arr}

    def collect_cold_start_eval(self, n_episodes=60, seed=900):
        """Stress Test 1: Spawn COLD inside aliased Left or Right interior (0 history!),
        move blindly for 3 steps inside the interior, then walk diagonally to the nearest
        outer corner (NW/SW if Left, NE/SE if Right) so BOTH x and y disambiguate on contact!"""
        rng = np.random.default_rng(seed)
        ep_len = 11
        imgs = np.empty((n_episodes, ep_len, self.img_size, self.img_size, 3), dtype=np.float32)
        acts = np.empty((n_episodes, ep_len - 1, 2), dtype=np.float32)
        pos_arr = np.empty((n_episodes, ep_len, 2), dtype=np.float32)

        for ep in range(n_episodes):
            in_left = (ep % 2 == 0)
            go_top = ((ep // 2) % 2 == 0)
            x0 = rng.uniform(0.90, 1.15) if in_left else rng.uniform(2.85, 3.10)
            y0 = rng.uniform(1.55, 2.45)
            pos = np.array([x0, y0], dtype=np.float32)
            dist = rng.uniform(-1.0, 1.0, size=4).astype(np.float32)
            lg = float(rng.uniform(0.88, 1.12))
            lt = rng.uniform(-0.05, 0.05, size=3).astype(np.float32)
            for t in range(ep_len):
                pos_arr[ep, t] = pos
                imgs[ep, t] = self.render_frame(pos, dist, lg, lt, rng=rng)
                if t == ep_len - 1:
                    break
                if t < 3:
                    act = rng.uniform(-0.12, 0.12, size=2).astype(np.float32)
                else:
                    dir_x = -0.28 if in_left else 0.28
                    dir_y = 0.28 if go_top else -0.28
                    act = np.array([dir_x, dir_y], dtype=np.float32) + rng.normal(0.0, 0.03, size=2).astype(np.float32)
                act = np.clip(act, -self.act_lim, self.act_lim).astype(np.float32)
                acts[ep, t] = act
                pos = self.step_pos(pos, act)
                dist = np.clip(dist + rng.normal(0.0, 0.25, size=4), -1.0, 1.0).astype(np.float32)
        return {"imgs": imgs, "acts": acts, "pos": pos_arr}


# ============================================================ Helpers


def _sample_chunks(data, batch_size, chunk_len, rng):
    imgs, acts = data["imgs"], data["acts"]
    n_ep, ep_len = imgs.shape[0], imgs.shape[1]
    ep_idx = rng.integers(0, n_ep, size=batch_size)
    starts = rng.integers(0, ep_len - chunk_len + 1, size=batch_size)
    bi = np.stack([imgs[e, s : s + chunk_len] for e, s in zip(ep_idx, starts)], axis=0)
    ba = np.stack([acts[e, s : s + chunk_len - 1] for e, s in zip(ep_idx, starts)], axis=0)
    return mx.array(bi), mx.array(ba)


def _fit_ridge_cv(X_cal, Y_cal, lams=(1e-2, 1e-1, 1.0, 10.0)):
    X = np.asarray(X_cal, dtype=np.float64)
    Y = np.asarray(Y_cal, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    n = X.shape[0]
    sp = max(int(0.75 * n), 2)
    best_l, best_r2 = 1.0, -1e18

    def solve(Xa, Ya, lam):
        Xb = np.concatenate([Xa, np.ones((Xa.shape[0], 1))], axis=1)
        reg = lam * np.eye(Xb.shape[1])
        reg[-1, -1] = 0.0
        W = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ Ya)
        return W[:-1], W[-1]

    for lam in lams:
        W, b = solve(X[:sp], Y[:sp], lam)
        pred = X[sp:] @ W + b
        r2 = 1.0 - np.sum((Y[sp:] - pred) ** 2) / (np.sum((Y[sp:] - Y[sp:].mean(0, keepdims=True)) ** 2) + 1e-12)
        if r2 > best_r2:
            best_r2, best_l = r2, lam
    return solve(X, Y, best_l)


def _r2(y_true, y_pred):
    yt, yp = np.asarray(y_true, dtype=np.float64), np.asarray(y_pred, dtype=np.float64)
    return float(1.0 - np.sum((yt - yp) ** 2) / (np.sum((yt - yt.mean(0, keepdims=True)) ** 2) + 1e-12))


def _cem_step(score_fn, act_lim, horizon=5, n_samples=64, n_elites=12, n_iters=3, rng=None):
    mu = np.zeros((horizon, 2), dtype=np.float32)
    sd = np.full((horizon, 2), act_lim * 0.65, dtype=np.float32)
    best_seq, best_sc = mu.copy(), -1e18
    for _ in range(n_iters):
        cand = np.clip(mu[None] + sd[None] * rng.normal(size=(n_samples, horizon, 2)).astype(np.float32), -act_lim, act_lim)
        scores = np.asarray(score_fn(mx.array(cand)), dtype=np.float64)
        top = np.argsort(scores)[-n_elites:]
        if scores[top[-1]] > best_sc:
            best_sc, best_seq = float(scores[top[-1]]), cand[top[-1]].copy()
        elites = cand[top]
        mu = elites.mean(axis=0).astype(np.float32)
        sd = np.maximum(elites.std(axis=0).astype(np.float32), act_lim * 0.12)
    return best_seq


# ============================================================ Stress Test Evaluators


def _eval_cross_room_and_adaptation(
    env, arm_type, model, cal_data, n_cross_tasks=20, n_adapt_tasks=16, seed=0,
    use_global_bellman=False, use_fast_adapt=False,
):
    """Run Stress Test 2 (Cross-Room Wall Navigation) & Stress Test 3 (Bricked Top Doorway Adaptation)."""
    rng = np.random.default_rng(seed + 1234)

    ref_e = None
    if arm_type == "fiber":
        ref_e = model.encode(mx.array(cal_data["imgs"][:12, ::2]))
        mx.eval(ref_e)

    def run_single_nav(start_pos, goal_pos, block_top_door, max_steps, fast_basis=None):
        pos = start_pos.copy()
        dist_v = rng.uniform(-1.0, 1.0, size=4).astype(np.float32)
        lg, lt = 1.0, np.zeros(3, dtype=np.float32)
        goal_img = mx.array(env.render_frame(goal_pos, dist_v, lg, lt, block_top_door=block_top_door, rng=rng)[None])
        cur_img = env.render_frame(pos, dist_v, lg, lt, block_top_door=block_top_door, rng=rng)

        # Initialize model state from 2 tiny warmup steps near start_pos
        hist_imgs = [cur_img]
        hist_acts = []
        for _ in range(2):
            a_w = rng.uniform(-0.08, 0.08, size=2).astype(np.float32)
            pos = env.step_pos(pos, a_w, block_top_door=block_top_door)
            cur_img = env.render_frame(pos, rng.uniform(-1, 1, size=4).astype(np.float32), lg, lt, block_top_door=block_top_door, rng=rng)
            hist_imgs.append(cur_img)
            hist_acts.append(a_w)

        if arm_type == "gru":
            e_goal = model.encode(goal_img)[0]
            mx.eval(e_goal)
        elif arm_type == "fiber":
            e_goal = model.encode(goal_img)
            lr_g = model.log_density_ratios(e_goal[None], ref_e=ref_e)[0, 0]
            r_goal = mx.exp(lr_g - mx.max(lr_g))
            h_i = mx.array(np.stack(hist_imgs)[None])
            h_a = mx.array(np.stack(hist_acts)[None])
            _, _, _, bs, zs = model.forward_filter(h_i, h_a, ref_e=ref_e, return_states=True)
            b_cur, z_cur = bs[:, -1], zs[:, -1]
            mx.eval(e_goal, r_goal, b_cur, z_cur)
        else:  # bundle
            e_goal = model.encode(goal_img)
            # Uses streaming EMA running_log_z — ZERO ref_e bank needed! (Gap #5)
            lr_g = model.log_density_ratios(e_goal[None], use_running=True)[0, 0]
            r_goal = mx.exp(lr_g - mx.max(lr_g))
            V_global = (
                model.compute_global_goal_value(r_goal, fast_basis=fast_basis, act_lim=env.act_lim)
                if use_global_bellman
                else None
            )
            h_i = mx.array(np.stack(hist_imgs)[None])
            h_a = mx.array(np.stack(hist_acts)[None])
            _, _, _, bs, Zs, _ = model.forward_filter(
                h_i, h_a, use_running_log_z=True, return_states=True, fast_basis=fast_basis,
            )
            b_cur, Z_cur = bs[:, -1], Zs[:, -1]
            mx.eval(e_goal, r_goal, b_cur, Z_cur)

        adapt_events = 0
        reached = False
        step = 0
        stall_cnt = 0
        while step < max_steps:
            if float(np.linalg.norm(pos - goal_pos)) < 0.55:
                reached = True
                break

            if arm_type == "bundle" and use_global_bellman and V_global is not None:
                # Exact <0.1 ms infinite-horizon optimal Bellman Q-action on the Fisher-Rao sphere graph!
                act_seq = np.array([
                    model.plan_bellman_action(b_cur, V_global, fast_basis=fast_basis, act_lim=env.act_lim)
                ], dtype=np.float32)
                n_exec = 1
            else:
                if arm_type == "gru":
                    ctx = min(len(hist_imgs), 8)
                    hi_mx = mx.array(np.stack(hist_imgs[-ctx:])[None])
                    ha_mx = mx.array(np.stack(hist_acts[-(ctx - 1):])[None])
                    e_h = model.encode(hi_mx)
                    h_all = model.gru(mx.concatenate([e_h[:, :-1], model.act_proj(ha_mx)], axis=-1))
                    h0, e0 = h_all[:, -1], e_h[:, -1]
                    mx.eval(h0, e0)

                    def score_fn(cand_a):
                        M = cand_a.shape[0]
                        h_c = mx.broadcast_to(h0, (M, h0.shape[-1]))
                        e_c = mx.broadcast_to(e0, (M, e0.shape[-1]))
                        preds = []
                        for s_i in range(int(cand_a.shape[1])):
                            inp = mx.concatenate([e_c, model.act_proj(cand_a[:, s_i])], axis=-1)[:, None, :]
                            h_c = model.gru(inp, hidden=h_c)[:, 0, :]
                            e_c = model.pred_head(h_c)
                            e_c = e_c / mx.sqrt(mx.sum(e_c * e_c, axis=-1, keepdims=True) + 1e-8)
                            preds.append(e_c)
                        er = mx.stack(preds, axis=1)
                        cos = mx.sum(er * e_goal[None, None, :], axis=-1)
                        sc = 0.25 * mx.mean(cos, axis=-1) + 0.75 * cos[:, -1]
                        mx.eval(sc)
                        return sc

                elif arm_type == "fiber":
                    def score_fn(cand_a):
                        M = cand_a.shape[0]
                        b0 = mx.broadcast_to(b_cur, (M, b_cur.shape[-1]))
                        z0 = mx.broadcast_to(z_cur, (M, z_cur.shape[-1]))
                        br, _, er = model.imagine_k_steps(b0, z0, cand_a)
                        s_sph = mx.log(mx.maximum(mx.sum(br * r_goal[None, None, :], axis=-1), 1e-12))
                        s_fib = model._fixed_kappa * mx.sum(er * e_goal[None, :, :], axis=-1)
                        tot = 0.5 * s_sph + 0.5 * s_fib
                        sc = 0.25 * mx.mean(tot, axis=-1) + 0.75 * tot[:, -1]
                        mx.eval(sc)
                        return sc

                else:  # bundle (Frozen/CEM ablation)
                    def score_fn(cand_a):
                        M = cand_a.shape[0]
                        b0 = mx.broadcast_to(b_cur, (M, b_cur.shape[-1]))
                        Z0 = mx.broadcast_to(Z_cur, (M,) + Z_cur.shape[1:])
                        br, _, er = model.imagine_k_steps(b0, Z0, cand_a, fast_basis=fast_basis)
                        s_fib = model._fixed_kappa * mx.sum(er * e_goal[None, :, :], axis=-1)
                        s_sph = mx.log(mx.maximum(mx.sum(br * r_goal[None, None, :], axis=-1), 1e-12))
                        tot = 0.5 * s_sph + 0.5 * s_fib
                        sc = 0.25 * mx.mean(tot, axis=-1) + 0.75 * tot[:, -1]
                        mx.eval(sc)
                        return sc

                act_seq = _cem_step(score_fn, env.act_lim, horizon=5, n_samples=64, n_elites=12, n_iters=3, rng=rng)
                n_exec = min(2, max_steps - step)

            for k_ex in range(n_exec):
                act = act_seq[k_ex]
                pos = env.step_pos(pos, act, block_top_door=block_top_door)
                nxt_img = env.render_frame(
                    pos, rng.uniform(-1, 1, size=4).astype(np.float32),
                    float(rng.uniform(0.88, 1.12)), rng.uniform(-0.05, 0.05, size=3).astype(np.float32),
                    block_top_door=block_top_door, rng=rng,
                )
                hist_imgs.append(nxt_img)
                hist_acts.append(act)
                step += 1

                did_adapt = False
                if arm_type == "fiber":
                    a_mx = mx.array(act[None, None, :])
                    e_n, y_n = model.encode_both(mx.array(nxt_img[None, None]))
                    T_s = model.action_transitions(a_mx)[:, 0]
                    b_p = mx.matmul(b_cur[:, None, :], T_s)[:, 0]
                    b_p = b_p / mx.maximum(mx.sum(b_p, axis=-1, keepdims=True), 1e-12)
                    z_p = model._fiber_predict(z_cur, b_cur, a_mx[:, 0])
                    lr = model.log_density_ratios(e_n, ref_e=ref_e)[:, 0]
                    rt = mx.exp(lr - mx.max(lr, axis=-1, keepdims=True))
                    un = b_p * rt
                    b_cur = un / mx.maximum(mx.sum(un, axis=-1, keepdims=True), 1e-12)
                    p_obs = rt / mx.maximum(mx.sum(rt, axis=-1, keepdims=True), 1e-12)
                    h_o = (-mx.sum(p_obs * mx.log(mx.maximum(p_obs, 1e-12)), axis=-1, keepdims=True)) / math.log(model.n_states)
                    g = mx.sigmoid(model.gate_fc2(nn.silu(model.gate_fc1(
                        mx.concatenate([z_p, y_n[:, 0], nn.silu(model.b_proj(b_cur)), h_o], axis=-1)
                    ))))
                    z_cur = (1.0 - g) * z_p + g * y_n[:, 0]
                    mx.eval(b_cur, z_cur)

                elif arm_type == "bundle":
                    a_mx = mx.array(act[None, None, :])
                    e_n, y_n = model.encode_both(mx.array(nxt_img[None, None]))
                    T_s = model.action_transitions(a_mx, fast_basis=fast_basis)[:, 0]
                    b_prev = b_cur
                    b_p, Z_p = model._parallel_transport(b_cur, Z_cur, T_s, a_mx[:, 0])
                    lr = model.log_density_ratios(e_n, use_running=True)[:, 0]
                    mt = mx.max(lr, axis=-1, keepdims=True)
                    rt = mx.exp(lr - mt)
                    un = b_p * rt
                    c_t = mx.sum(un, axis=-1)
                    log_ev = float((mt[0, 0] + mx.log(mx.maximum(c_t[0], 1e-12))).item())
                    surp = -log_ev
                    surp_trans = float((-mx.log(mx.maximum(c_t[0], 1e-12))).item())
                    b_obs = rt / mx.maximum(mx.sum(rt, axis=-1, keepdims=True), 1e-12)
                    b_cur = un / mx.maximum(c_t[:, None], 1e-12)

                    h_o = (-mx.sum(b_obs * mx.log(mx.maximum(b_obs, 1e-12)), axis=-1, keepdims=True)) / math.log(model.n_states)
                    s_f = mx.tanh(mx.array([[surp / 3.0]], dtype=mx.float32))
                    S, f = model.n_states, model.tangent_dim
                    g = mx.sigmoid(model.gate_fc2(nn.silu(model.gate_fc1(mx.concatenate([
                        Z_p,
                        mx.broadcast_to(y_n[:, 0, None, :], (1, S, f)),
                        mx.broadcast_to(h_o[:, None, :], (1, S, 1)),
                        mx.broadcast_to(s_f[:, None, :], (1, S, 1)),
                    ], axis=-1)))))
                    Z_cur = (1.0 - g) * Z_p + g * mx.broadcast_to(y_n[:, 0, None, :], (1, S, f))
                    mx.eval(b_cur, Z_cur)

                    # Stall-aware Bayesian surprise: catches self-loop bricked-doorway bumps!
                    stayed = int(mx.argmax(b_cur[0]).item()) == int(mx.argmax(b_prev[0]).item())
                    unfulfilled = float(mx.sum(b_p[0] * (1.0 - b_obs[0])).item())
                    stall_cnt = (stall_cnt + 1) if (stayed and unfulfilled > 0.05) else 0
                    surp_eff = max(surp_trans, 2.0 if stall_cnt >= 2 else 0.0)

                    # 1-Shot Closed-Form Fisher-Rao Weight-Space Surgery on Surprise! (Gap #4)
                    if use_fast_adapt and fast_basis is not None:
                        fast_basis, did_adapt = model.adapt_on_surprise(
                            fast_basis, b_prev, a_mx[:, 0], b_obs, surp_eff,
                            surprise_thresh=1.8, adapt_lr=0.80, b_pred=b_p,
                        )
                        if did_adapt:
                            adapt_events += 1
                            stall_cnt = 0
                            if use_global_bellman:
                                V_global = model.compute_global_goal_value(
                                    r_goal, fast_basis=fast_basis, act_lim=env.act_lim,
                                )

                if float(np.linalg.norm(pos - goal_pos)) < 0.55:
                    reached = True
                    break
                if arm_type == "bundle" and did_adapt:
                    break
            if reached:
                break

        d_fin = float(np.linalg.norm(pos - goal_pos))
        return (reached or d_fin < 0.55), d_fin, fast_basis, adapt_events

    # ---- Stress Test 2: Cross-Room Navigation across the solid central pillar (open doorways)
    # Start localized near West wall behind central pillar; target unambiguous East-wall / corner goal photo!
    cross_succ = 0
    for t in range(n_cross_tasks):
        s_pos = np.array([rng.uniform(0.35, 0.72), rng.uniform(1.50, 2.50)], dtype=np.float32)
        g_pos = np.array([rng.uniform(3.32, 3.70), rng.uniform(0.45, 3.55)], dtype=np.float32)
        fb = model.basis_param * 1.0 if arm_type == "bundle" else None
        ok, _, _, _ = run_single_nav(s_pos, g_pos, block_top_door=False, max_steps=32, fast_basis=fb)
        cross_succ += int(ok)
    cross_pct = 100.0 * cross_succ / max(n_cross_tasks, 1)

    # ---- Stress Test 3: Bricked-Shut Top Doorway Adaptation (ZERO retraining!)
    # Start localized at Left side of Top doorway (cyan jambs visible!) targeting unambiguous NE yellow corner!
    adapt_succ_t1, adapt_succ_t2, total_adapts = 0, 0, 0
    last_adapted_basis = None
    for t in range(n_adapt_tasks):
        s_pos = np.array([rng.uniform(1.42, 1.72), rng.uniform(2.80, 3.25)], dtype=np.float32)
        g_pos = np.array([rng.uniform(3.38, 3.72), rng.uniform(3.20, 3.72)], dtype=np.float32)
        fb = model.basis_param * 1.0 if arm_type == "bundle" else None
        ok1, _, fb, n_ad1 = run_single_nav(s_pos, g_pos, block_top_door=True, max_steps=36, fast_basis=fb)
        ok2, _, fb, n_ad2 = run_single_nav(s_pos, g_pos, block_top_door=True, max_steps=36, fast_basis=fb)
        adapt_succ_t1 += int(ok1)
        adapt_succ_t2 += int(ok2)
        total_adapts += n_ad1 + n_ad2
        last_adapted_basis = fb

    return {
        "CrossNav%": cross_pct,
        "BrickedT1%": 100.0 * adapt_succ_t1 / max(n_adapt_tasks, 1),
        "BrickedT2%": 100.0 * adapt_succ_t2 / max(n_adapt_tasks, 1),
        "AdaptEdits": total_adapts / max(n_adapt_tasks, 1),
        "adapted_basis": last_adapted_basis,
    }


def _extract_bundle_feats(model, data, fast_basis=None):
    imgs, acts = mx.array(data["imgs"]), mx.array(data["acts"])
    _, _, _, bs, Zs, _ = model.forward_filter(
        imgs, acts, use_running_log_z=True, return_states=True, fast_basis=fast_basis,
    )
    feats = model.bundle_features(bs, Zs)
    mx.eval(bs, Zs, feats)
    return np.asarray(feats), bs, Zs


def run_stress_tests(args):
    out_dir = Path(args.out)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    env = TwoDoorwayVisualEnv(img_size=16, seed=args.seed)
    tr = env.collect_episodes(args.n_tr_ep, args.ep_len, seed=args.seed * 100 + 1)
    cal = env.collect_episodes(48, args.ep_len, seed=args.seed * 100 + 2)
    te = env.collect_episodes(48, args.ep_len, seed=args.seed * 100 + 3)
    cold = env.collect_cold_start_eval(n_episodes=60, seed=args.seed * 100 + 9)

    print("=" * 116)
    print(f"3-in-1 Audit Stress Test (Two-Doorway Aliased 16x16x3 RGB, seed={args.seed}, steps={args.steps})")
    print("  Testing Gaps #1 (Cold Aliasing), #4 (1-Shot Fast Weights), #5 (Zero ref_e), #6 (Global Bellman)")
    print("=" * 116)

    results = {}

    # ---- Arm 1: Visual GRU-JEPA (stable rollout=0)
    print("\n[1/4] Training Visual GRU-JEPA...")
    mx.random.seed(args.seed)
    rng = np.random.default_rng(args.seed + 11)
    gru = VisualContGRUJEPA(img_size=16, emb_dim=16, hidden_dim=96, act_dim=2)
    opt_g = optim.Adam(learning_rate=2e-3)
    vg_g = nn.value_and_grad(gru, lambda m, bi, ba: m.forward_sequence(bi, ba, rollout_steps=0)[0])
    t0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        bi, ba = _sample_chunks(tr, args.batch_size, args.chunk_len, rng)
        loss, grads = vg_g(gru, bi, ba)
        opt_g.update(gru, grads)
        mx.eval(gru.parameters(), opt_g.state, loss)
    dt_g = time.perf_counter() - t0

    _, _, h_cal, _ = gru.forward_sequence(mx.array(cal["imgs"]), mx.array(cal["acts"]))
    _, _, h_te, _ = gru.forward_sequence(mx.array(te["imgs"]), mx.array(te["acts"]))
    _, _, h_cold, _ = gru.forward_sequence(mx.array(cold["imgs"]), mx.array(cold["acts"]))
    mx.eval(h_cal, h_te, h_cold)
    F_cal = np.asarray(h_cal)[:, 1:].reshape(-1, 96)
    Y_cal = cal["pos"][:, 2:].reshape(-1, 2)
    wb_g = _fit_ridge_cv(F_cal, Y_cal)
    P_te = np.asarray(h_te)[:, 1:].reshape(-1, 96) @ wb_g[0] + wb_g[1]
    Y_te = te["pos"][:, 2:].reshape(-1, 2)
    im_mask = env.is_aliased_interior(Y_te)
    P_cold = np.asarray(h_cold)[:, 6:].reshape(-1, 96) @ wb_g[0] + wb_g[1]
    Y_cold = cold["pos"][:, 7:].reshape(-1, 2)
    nav_g = _eval_cross_room_and_adaptation(env, "gru", gru, cal, args.cross_tasks, args.adapt_tasks, seed=args.seed)
    results["Visual GRU-JEPA"] = {
        "PosR2": 100.0 * _r2(Y_te, P_te),
        "IntR2": 100.0 * _r2(Y_te[im_mask], P_te[im_mask]),
        "ColdR2": 100.0 * _r2(Y_cold, P_cold),
        "CrossNav%": nav_g["CrossNav%"],
        "BrickedT1%": nav_g["BrickedT1%"],
        "BrickedT2%": nav_g["BrickedT2%"],
        "RetentionR2": 100.0 * _r2(Y_te, P_te),
        "Time": dt_g,
    }

    # ---- Arm 2: Fiber SB-JEPA (v1 pilot: unimodal fiber, short-horizon CEM, frozen weights)
    print("[2/4] Training Fiber SB-JEPA (v1 unimodal, frozen)...")
    mx.random.seed(args.seed)
    rng = np.random.default_rng(args.seed + 22)
    fib = FiberSBJEPA(
        img_size=16, emb_dim=16, fiber_dim=32, act_dim=2, n_states=64, n_basis=12,
        fiber_decay=0.99, fiber_bound=3.0, fiber_step_scale=0.25, init_identity=True, seed=args.seed,
    )
    opt_fe = optim.Adam(learning_rate=2e-3)
    opt_ft = optim.Adam(learning_rate=4e-2)
    vg_f = nn.value_and_grad(
        fib, lambda m, bi, ba, rs, ew: (lambda r: (r[0] + ew * r[1], (r[0], r[1], m._last_sphere_pmi)))(
            m.forward_filter(bi, ba, rollout_steps=rs, align_weight=0.20)
        )
    )
    t0 = time.perf_counter()
    ema_p = 0.0
    for step in range(1, args.steps + 1):
        bi, ba = _sample_chunks(tr, args.batch_size, args.chunk_len, rng)
        rs = 0 if step <= int(0.2 * args.steps) else 6
        ew = 0.0 if (step <= int(0.35 * args.steps) or ema_p < 1.5) else 0.02
        (_, (pl, _, sp)), grads = vg_f(fib, bi, ba, rs, ew)
        gt = {"basis_param": grads["basis_param"]}
        ge = {k: v for k, v in grads.items() if k != "basis_param"}
        pt = {"basis_param": fib.basis_param}
        pe = {k: v for k, v in fib.trainable_parameters().items() if k != "basis_param"}
        opt_fe.update(pe, ge)
        opt_ft.update(pt, gt)
        fib.update(pe)
        fib.update(pt)
        fib.project_params()
        mx.eval(fib.parameters(), opt_fe.state, opt_ft.state, pl, sp)
        ema_p = 0.9 * ema_p + 0.1 * float(sp.item()) if step > 1 else float(sp.item())
    dt_f = time.perf_counter() - t0

    ref_f = fib.encode(mx.array(cal["imgs"][:12, ::2]))
    _, _, _, bc_f, zc_f = fib.forward_filter(mx.array(cal["imgs"]), mx.array(cal["acts"]), ref_e=ref_f, return_states=True)
    _, _, _, bt_f, zt_f = fib.forward_filter(mx.array(te["imgs"]), mx.array(te["acts"]), ref_e=ref_f, return_states=True)
    _, _, _, bco_f, zco_f = fib.forward_filter(mx.array(cold["imgs"]), mx.array(cold["acts"]), ref_e=ref_f, return_states=True)
    mx.eval(bc_f, zc_f, bt_f, zt_f, bco_f, zco_f)
    F_cal_f = np.asarray(mx.concatenate([bc_f, zc_f], axis=-1))[:, 2:].reshape(-1, 96)
    wb_f = _fit_ridge_cv(F_cal_f, Y_cal)
    P_te_f = np.asarray(mx.concatenate([bt_f, zt_f], axis=-1))[:, 2:].reshape(-1, 96) @ wb_f[0] + wb_f[1]
    P_cold_f = np.asarray(mx.concatenate([bco_f, zco_f], axis=-1))[:, 7:].reshape(-1, 96) @ wb_f[0] + wb_f[1]
    nav_f = _eval_cross_room_and_adaptation(env, "fiber", fib, cal, args.cross_tasks, args.adapt_tasks, seed=args.seed)
    results["Fiber SB-JEPA (v1)"] = {
        "PosR2": 100.0 * _r2(Y_te, P_te_f),
        "IntR2": 100.0 * _r2(Y_te[im_mask], P_te_f[im_mask]),
        "ColdR2": 100.0 * _r2(Y_cold, P_cold_f),
        "CrossNav%": nav_f["CrossNav%"],
        "BrickedT1%": nav_f["BrickedT1%"],
        "BrickedT2%": nav_f["BrickedT2%"],
        "RetentionR2": 100.0 * _r2(Y_te, P_te_f),
        "Time": dt_f,
    }

    # ---- Arms 3 & 4: AdaptiveBundleSBJEPA (Soft Causal-Decoupled Parallel-Transport Bundle + Streaming EMA log_Z)
    print("[3/4] Training AdaptiveBundleSBJEPA (Soft Causal-Decoupled Bundle + Streaming EMA log_Z)...")
    mx.random.seed(args.seed)
    rng = np.random.default_rng(args.seed + 33)
    bun = AdaptiveBundleSBJEPA(
        img_size=16, emb_dim=16, tangent_dim=4, act_dim=2, n_states=64, n_basis=12,
        causal_enc=True, seed=args.seed,
    )
    opt_be = optim.Adam(learning_rate=2e-3)
    opt_bt = optim.Adam(learning_rate=4e-2)
    vg_b = nn.value_and_grad(
        bun,
        lambda m, bi, ba, rs, ew: (lambda r: (r[0] + ew * r[1], (r[0], r[1], m._last_sphere_pmi)))(
            m.forward_filter(
                bi, ba, update_running_log_z=True, rollout_steps=rs,
                align_weight=0.20, idm_weight=1.0, ac_weight=1.0, passive_enc_scale=0.15,
            )
        ),
    )
    t0 = time.perf_counter()
    ema_sp = 0.0
    for step in range(1, args.steps + 1):
        bi, ba = _sample_chunks(tr, args.batch_size, args.chunk_len, rng)
        rs = 0 if step <= int(0.2 * args.steps) else 6
        ew = 0.0 if (step <= int(0.45 * args.steps) or ema_sp < 1.5) else 0.015
        (_, (pl, ent_u, sp)), grads = vg_b(bun, bi, ba, rs, ew)
        gt = {"basis_param": grads["basis_param"]}
        ge = {k: v for k, v in grads.items() if k != "basis_param"}
        pt = {"basis_param": bun.basis_param}
        pe = {k: v for k, v in bun.trainable_parameters().items() if k != "basis_param"}
        opt_be.update(pe, ge)
        opt_bt.update(pt, gt)
        bun.update(pe)
        bun.update(pt)
        bun.project_params()
        mx.eval(bun.parameters(), opt_be.state, opt_bt.state, pl, ent_u, sp)
        sp_val = float(sp.item())
        ema_sp = 0.9 * ema_sp + 0.1 * sp_val if step > 1 else sp_val
        if step % max(args.steps // 4, 1) == 0 or step == args.steps:
            print(f"    step {step:4d}/{args.steps}: loss={float(pl.item()):.3f} sph_pmi={sp_val:.2f} H={float(ent_u.item()):.2f} ({time.perf_counter()-t0:.1f}s)")
    dt_b = time.perf_counter() - t0

    # Helper: compute ambient lighting leakage R^2 on encoder embeddings (0.92 AR(1) lighting trap!)
    L_cal = cal["nuis"][:, 2:, 4:].reshape(-1, 4)
    L_te = te["nuis"][:, 2:, 4:].reshape(-1, 4)

    def _light_r2(enc_fn):
        ec = np.asarray(enc_fn(mx.array(cal["imgs"])))[:, 2:].reshape(-1, 16)
        et = np.asarray(enc_fn(mx.array(te["imgs"])))[:, 2:].reshape(-1, 16)
        wb_l = _fit_ridge_cv(ec, L_cal)
        return max(0.0, 100.0 * _r2(L_te, et @ wb_l[0] + wb_l[1]))

    results["Visual GRU-JEPA"]["LightR2"] = _light_r2(gru.encode)
    results["Fiber SB-JEPA (v1)"]["LightR2"] = _light_r2(fib.encode)
    bun_light_r2 = _light_r2(bun.encode)

    # Evaluate STRICTLY with streaming EMA log_Z (ZERO ref_e calibration bank! Gap #5)
    F_cal_b, _, _ = _extract_bundle_feats(bun, cal)
    F_te_b, _, _ = _extract_bundle_feats(bun, te)
    F_cold_b, _, _ = _extract_bundle_feats(bun, cold)
    wb_b = _fit_ridge_cv(F_cal_b[:, 2:].reshape(-1, F_cal_b.shape[-1]), Y_cal)
    P_te_b = F_te_b[:, 2:].reshape(-1, F_te_b.shape[-1]) @ wb_b[0] + wb_b[1]
    P_cold_b = F_cold_b[:, 7:].reshape(-1, F_cold_b.shape[-1]) @ wb_b[0] + wb_b[1]

    print("[4/4] Evaluating AdaptiveBundle: Frozen Myopic vs Global Bellman + 1-Shot Fisher-Rao Fast Weights...")
    nav_b_frozen = _eval_cross_room_and_adaptation(
        env, "bundle", bun, cal, args.cross_tasks, args.adapt_tasks, seed=args.seed,
        use_global_bellman=False, use_fast_adapt=False,
    )
    nav_b_adapt = _eval_cross_room_and_adaptation(
        env, "bundle", bun, cal, args.cross_tasks, args.adapt_tasks, seed=args.seed,
        use_global_bellman=True, use_fast_adapt=True,
    )
    # Check Zero Catastrophic Forgetting: evaluate untouched open-room PosR2 with adapted fast_basis!
    F_te_ret, _, _ = _extract_bundle_feats(bun, te, fast_basis=nav_b_adapt["adapted_basis"])
    P_te_ret = F_te_ret[:, 2:].reshape(-1, F_te_ret.shape[-1]) @ wb_b[0] + wb_b[1]

    results["Bundle (Frozen/CEM)"] = {
        "PosR2": 100.0 * _r2(Y_te, P_te_b),
        "IntR2": 100.0 * _r2(Y_te[im_mask], P_te_b[im_mask]),
        "ColdR2": 100.0 * _r2(Y_cold, P_cold_b),
        "LightR2": bun_light_r2,
        "CrossNav%": nav_b_frozen["CrossNav%"],
        "BrickedT1%": nav_b_frozen["BrickedT1%"],
        "BrickedT2%": nav_b_frozen["BrickedT2%"],
        "RetentionR2": 100.0 * _r2(Y_te, P_te_b),
        "Time": dt_b,
    }
    results["Bundle (Bellman+Adapt)"] = {
        "PosR2": 100.0 * _r2(Y_te, P_te_b),
        "IntR2": 100.0 * _r2(Y_te[im_mask], P_te_b[im_mask]),
        "ColdR2": 100.0 * _r2(Y_cold, P_cold_b),
        "LightR2": bun_light_r2,
        "CrossNav%": nav_b_adapt["CrossNav%"],
        "BrickedT1%": nav_b_adapt["BrickedT1%"],
        "BrickedT2%": nav_b_adapt["BrickedT2%"],
        "AdaptEdits": nav_b_adapt["AdaptEdits"],
        "RetentionR2": 100.0 * _r2(Y_te, P_te_ret),
        "Time": dt_b,
    }

    # Sanity baselines: Random Policy (chance floor) & Oracle Waypoint Policy (feasibility ceiling)
    rng_b = np.random.default_rng(args.seed + 1234)
    rand_c, orac_c, rand_b, orac_b = 0, 0, 0, 0
    for _ in range(args.cross_tasks):
        sp = np.array([rng_b.uniform(0.35, 0.72), rng_b.uniform(1.50, 2.50)], dtype=np.float32)
        gp = np.array([rng_b.uniform(3.32, 3.70), rng_b.uniform(0.45, 3.55)], dtype=np.float32)
        pr, po = sp.copy(), sp.copy()
        dy = 3.025 if abs(sp[1] - 3.025) + abs(gp[1] - 3.025) < abs(sp[1] - 0.975) + abs(gp[1] - 0.975) else 0.975
        wps, wi = [np.array([1.72, dy]), np.array([2.28, dy]), gp], 0
        ok_r, ok_o = False, False
        for _ in range(32):
            pr = env.step_pos(pr, rng_b.uniform(-env.act_lim, env.act_lim, size=2), block_top_door=False)
            if np.linalg.norm(pr - gp) < 0.55: ok_r = True
            while wi < 2 and np.linalg.norm(po - wps[wi]) < 0.25: wi += 1
            d = wps[wi] - po
            po = env.step_pos(po, d / (np.linalg.norm(d) + 1e-6) * env.act_lim, block_top_door=False)
            if np.linalg.norm(po - gp) < 0.55: ok_o = True
        rand_c += int(ok_r); orac_c += int(ok_o)
    for _ in range(args.adapt_tasks):
        sp = np.array([rng_b.uniform(1.42, 1.72), rng_b.uniform(2.80, 3.25)], dtype=np.float32)
        gp = np.array([rng_b.uniform(3.38, 3.72), rng_b.uniform(3.20, 3.72)], dtype=np.float32)
        pr, po = sp.copy(), sp.copy()
        wps, wi = [np.array([1.72, 0.975]), np.array([2.28, 0.975]), gp], 0
        ok_r, ok_o = False, False
        for _ in range(36):
            pr = env.step_pos(pr, rng_b.uniform(-env.act_lim, env.act_lim, size=2), block_top_door=True)
            if np.linalg.norm(pr - gp) < 0.55: ok_r = True
            while wi < 2 and np.linalg.norm(po - wps[wi]) < 0.25: wi += 1
            d = wps[wi] - po
            po = env.step_pos(po, d / (np.linalg.norm(d) + 1e-6) * env.act_lim, block_top_door=True)
            if np.linalg.norm(po - gp) < 0.55: ok_o = True
        rand_b += int(ok_r); orac_b += int(ok_o)
    rand_cross = 100.0 * rand_c / max(args.cross_tasks, 1)
    orac_cross = 100.0 * orac_c / max(args.cross_tasks, 1)
    rand_brick = 100.0 * rand_b / max(args.adapt_tasks, 1)
    orac_brick = 100.0 * orac_b / max(args.adapt_tasks, 1)

    hdr = f"{'Arm':<24} | {'PosR2':>6} | {'IntR2':>6} | {'ColdR2':>6} | {'LgtR2':>5} | {'Cross%':>6} | {'Brick1':>6} | {'Brick2':>6} | {'RetR2':>6} | {'Time':>5}"
    print("\n" + "=" * len(hdr))
    print(hdr)
    print("-" * len(hdr))
    print(f"{'Random Policy':<24} | {'--':>6} | {'--':>6} | {'--':>6} | {'--':>5} | {rand_cross:5.1f}% | {rand_brick:5.1f}% | {rand_brick:5.1f}% | {'--':>6} | {'--':>5}")
    print(f"{'Oracle Shortest-Path':<24} | {'--':>6} | {'--':>6} | {'--':>6} | {'--':>5} | {orac_cross:5.1f}% | {orac_brick:5.1f}% | {orac_brick:5.1f}% | {'--':>6} | {'--':>5}")
    for name, r in results.items():
        print(
            f"{name:<24} | {r['PosR2']:5.1f}% | {r['IntR2']:5.1f}% | {r['ColdR2']:5.1f}% | {r['LightR2']:4.1f}% | "
            f"{r['CrossNav%']:5.1f}% | {r['BrickedT1%']:5.1f}% | {r['BrickedT2%']:5.1f}% | "
            f"{r['RetentionR2']:5.1f}% | {r['Time']:4.1f}s"
        )
    print("=" * len(hdr))

    # Plot
    arms = list(results.keys())
    cols = ["#4c72b0", "#55a868", "#dd8452", "#1f77b4"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    x = np.arange(len(arms))
    axes[0].bar(x, [max(0.0, results[a]["ColdR2"]) for a in arms], color=cols)
    axes[0].set_title("Stress Test 1: Cold-Start\nMultimodal Aliasing (Gap #1)", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Disambiguated Pos R2 (%)")
    axes[1].bar(x, [results[a]["CrossNav%"] for a in arms], color=cols)
    axes[1].set_title("Stress Test 2: Cross-Room\nGlobal Wall Routing (Gap #6)", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("Success (%)")
    w = 0.35
    axes[2].bar(x - w / 2, [results[a]["BrickedT1%"] for a in arms], w, label="Trial 1 (1st bump)", color=cols, alpha=0.6)
    axes[2].bar(x + w / 2, [results[a]["BrickedT2%"] for a in arms], w, label="Trial 2 (adapted)", color=cols)
    axes[2].set_title("Stress Test 3: Bricked Doorway\n1-Shot Fast Weights (Gap #4)", fontsize=10, fontweight="bold")
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.set_ylim(0, 108)
        ax.set_xticks(x)
        ax.set_xticklabels(arms, rotation=20, ha="right", fontsize=8.5)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "adaptive_bundle_stress_test.png", dpi=150)
    plt.close(fig)

    with open(out_dir / "summary.json", "w") as f:
        json.dump(
            {
                "seed": args.seed,
                "random_policy": {"CrossNav%": rand_cross, "Bricked%": rand_brick},
                "oracle_policy": {"CrossNav%": orac_cross, "Bricked%": orac_brick},
                "args": vars(args),
                "results": results,
            },
            f,
            indent=2,
        )
    print(f"Saved results & figures to {out_dir}/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--chunk-len", type=int, default=24)
    ap.add_argument("--n-tr-ep", type=int, default=220)
    ap.add_argument("--ep-len", type=int, default=32)
    ap.add_argument("--cross-tasks", type=int, default=20)
    ap.add_argument("--adapt-tasks", type=int, default=16)
    ap.add_argument("--out", type=str, default="results/adaptive-bundle-s0")
    args = ap.parse_args()
    run_stress_tests(args)


if __name__ == "__main__":
    main()
