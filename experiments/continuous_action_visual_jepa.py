"""Continuous-Action, Continuous-State Raw-RGB Visual SB-JEPA Benchmark.

Tests ContinuousActionVisualSBJEPA (amplitude-basis Fisher-Rao spherical
transition operator) on a 100% continuous 2D perceptually aliased visual arena:
  - Continuous 2D state (x, y) in [0.35, 3.65]^2 (ZERO discrete grid cells!).
  - Continuous 2D velocity actions a_t = (dx, dy) in [-0.40, 0.40]^2 (ZERO discrete actions!).
  - Raw 16x16x3 RGB local camera crops (768-D) rendered bilinearly from a 64x64
    architectural arena whose entire central region [0.85, 3.15]^2 is a uniform
    tiled floor — so anywhere in [1.35, 2.65]^2 the camera sees ZERO landmark cues!
  - Every frame is corrupted with continuous lighting gain/bias + RGB ambient tint
    + 2 unpredictable bright 3x3 colored moving distractor sprites + sensor noise.
  - ZERO text tokens, ZERO discrete labels, ZERO discrete action tables, ZERO pixel decoder!

Arms (all 5 share the EXACT same PixelConvEncoder and matched continuous MPC planner):
  1. Pixel-Recon GRU  (Conv2d + GRU + ConvTranspose2d pixel MSE)
  2. Visual Flat JEPA (Conv2d + continuous-action predictor + InfoNCE, no memory)
  3. Visual GRU-JEPA  (Conv2d + continuous-action GRU + rollout InfoNCE)
  4. Visual Softmax   (Conv2d + action-basis MLP + Softmax T(a_t) + rollout InfoNCE)
  5. Visual SB-JEPA   (Conv2d + action-basis MLP + Fisher-Rao Sphere T(a_t) + rollout + consol.)

Run:
    python -u experiments/continuous_action_visual_jepa.py
"""

import argparse
from functools import partial
import json
import math
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.continuous_sphere_jepa import _eval_nuisance_r2, _fit_ridge_probe
from visual_sphere_jepa import (
    ContinuousActionVisualSBJEPA,
    FactoredContinuousActionVisualSBJEPA,
    FiberSBJEPA,
    VisualContFlatJEPA,
    VisualContGRUJEPA,
    VisualContPixelReconGRU,
)


# ----------------------------------------- Continuous 2D Aliased Visual Arena

class ContinuousVisualArenaEnv:
    """Continuous 2D arena [0, 4]^2 with distinct perimeter walls and aliased central hall."""

    def __init__(self, img_size=16, map_res=64, world_size=4.0, view_half=0.45,
                 max_step=0.40, noise_std=0.05, n_distractors=2):
        self.img_size = int(img_size)
        self.map_res = int(map_res)
        self.world_size = float(world_size)
        self.view_half = float(view_half)
        self.max_step = float(max_step)
        self.margin = 0.35
        self.noise_std = float(noise_std)
        self.n_distractors = int(n_distractors)
        self.act_dim = 2
        self.world_map = self._build_world_map(self.map_res)

        # Precompute normalized crop offsets in [-view_half, +view_half].
        grid_1d = np.linspace(-self.view_half, self.view_half, self.img_size, dtype=np.float32)
        gy, gx = np.meshgrid(grid_1d, grid_1d, indexing="ij")
        self._off_y = gy[None, :, :]  # (1, H, W)
        self._off_x = gx[None, :, :]  # (1, H, W)

    @staticmethod
    def _build_world_map(R):
        """Build a (R, R, 3) RGB architectural arena map with a strictly uniform aliased interior."""
        img = np.zeros((R, R, 3), dtype=np.float32)
        # Strictly uniform stone floor in the central aliased zone (zero local phase cues!).
        img[:, :, 0] = 0.21
        img[:, :, 1] = 0.22
        img[:, :, 2] = 0.25

        # Outer perimeter width ~ 0.65 / 4.0 * R (~10 px on 64x64), leaving [0.65, 3.35]^2 uniform!
        b = int(round(0.16 * R))  # ~10 px

        # North wall (y < b): warm crimson + gold horizontal architectural bands
        img[:b // 2, :, :] = [0.82, 0.26, 0.20]
        img[b // 2:b, :, :] = [0.90, 0.72, 0.24]

        # South wall (y >= R - b): cool teal + deep navy bands
        img[R - b:R - b // 2, :, :] = [0.16, 0.76, 0.72]
        img[R - b // 2:, :, :] = [0.12, 0.34, 0.62]

        # West wall (x < b): amber + lime vertical stripes
        img[:, :b // 2, :] = [0.92, 0.56, 0.14]
        img[:, b // 2:b, :] = [0.46, 0.82, 0.24]

        # East wall (x >= R - b): cobalt + violet vertical stripes
        img[:, R - b:R - b // 2, :] = [0.24, 0.56, 0.96]
        img[:, R - b // 2:, :] = [0.64, 0.28, 0.88]

        # Four distinct corner landmarks (square medallions in each corner).
        c = int(round(0.18 * R))
        img[:c, :c, :] = [0.95, 0.92, 0.28]          # NW: bright sun-yellow
        img[:c, R - c:, :] = [0.16, 0.88, 0.48]      # NE: emerald green
        img[R - c:, :c, :] = [0.92, 0.24, 0.64]      # SW: vivid rose
        img[R - c:, R - c:, :] = [0.96, 0.44, 0.14]  # SE: vivid orange

        # Inner corner accent dots so every perimeter position has smooth spatial gradient.
        img[c // 4:3 * c // 4, c // 4:3 * c // 4, :] = [0.85, 0.18, 0.18]
        img[c // 4:3 * c // 4, R - 3 * c // 4:R - c // 4, :] = [0.10, 0.22, 0.45]
        img[R - 3 * c // 4:R - c // 4, c // 4:3 * c // 4, :] = [0.95, 0.95, 0.95]
        img[R - 3 * c // 4:R - c // 4, R - 3 * c // 4:R - c // 4, :] = [0.15, 0.75, 0.95]
        return np.clip(img, 0.0, 1.0)

    def is_interior_aliased(self, pos):
        """True when the entire camera FOV lies strictly inside the uniform interior floor."""
        lo, hi = 0.65 + self.view_half, self.world_size - 0.65 - self.view_half  # [1.10, 2.90]
        return (pos[:, 0] >= lo) & (pos[:, 0] <= hi) & (pos[:, 1] >= lo) & (pos[:, 1] <= hi)

    def step(self, pos, action):
        """Continuous 2D transition with arena wall clamping."""
        act = np.clip(action, -self.max_step, self.max_step)
        nxt = pos + act
        return np.clip(nxt, self.margin, self.world_size - self.margin)

    def render_clean(self, pos):
        """Vectorized bilinear crop of (N, H, W, 3) RGB frames at continuous positions (N, 2)."""
        R = self.map_res
        scale = (R - 1) / self.world_size
        px = np.clip((pos[:, 0:1, None] + self._off_x) * scale, 0.0, R - 1.001)  # (N, H, W)
        py = np.clip((pos[:, 1:2, None] + self._off_y) * scale, 0.0, R - 1.001)

        x0 = np.floor(px).astype(np.int32)
        y0 = np.floor(py).astype(np.int32)
        x1 = x0 + 1
        y1 = y0 + 1
        wx = (px - x0)[..., None]
        wy = (py - y0)[..., None]

        m = self.world_map
        top = (1.0 - wx) * m[y0, x0] + wx * m[y0, x1]
        bot = (1.0 - wx) * m[y1, x0] + wx * m[y1, x1]
        return ((1.0 - wy) * top + wy * bot).astype(np.float32)

    def render_frames(self, pos, rng):
        """Render raw 16x16x3 RGB frames with lighting/tint jitter + moving colored distractors."""
        N = len(pos)
        H = self.img_size
        imgs = self.render_clean(pos)

        gain = rng.uniform(0.68, 1.32, size=(N, 1, 1, 1)).astype(np.float32)
        bias = rng.uniform(-0.08, 0.08, size=(N, 1, 1, 1)).astype(np.float32)
        tint = rng.normal(scale=0.05, size=(N, 1, 1, 3)).astype(np.float32)
        imgs = imgs * gain + bias + tint

        nuis_parts = [gain.reshape(N, 1), bias.reshape(N, 1), tint.reshape(N, 3)]
        sprite_palette = np.array([
            [1.0, 0.1, 0.9],
            [0.1, 1.0, 0.2],
            [1.0, 0.95, 0.1],
            [0.1, 0.9, 1.0],
        ], dtype=np.float32)
        for _ in range(self.n_distractors):
            ry = rng.integers(0, H - 2, size=N)
            rx = rng.integers(0, H - 2, size=N)
            cols = sprite_palette[rng.integers(0, len(sprite_palette), size=N)]
            for n in range(N):
                imgs[n, ry[n]:ry[n] + 3, rx[n]:rx[n] + 3, :] = cols[n]
            nuis_parts.append((ry / float(H)).astype(np.float32)[:, None])
            nuis_parts.append((rx / float(H)).astype(np.float32)[:, None])
            nuis_parts.append(cols)

        imgs = imgs + rng.normal(scale=self.noise_std, size=imgs.shape).astype(np.float32)
        imgs = np.clip(imgs, 0.0, 1.0).astype(np.float32)
        nuis = np.concatenate(nuis_parts, axis=-1).astype(np.float32)
        return imgs, nuis

    def sample_walk(self, n_steps, seed=0):
        """Sample a smooth continuous 2D exploration trajectory with correlated velocity actions."""
        rng = np.random.default_rng(seed)
        pos = np.empty((n_steps, 2), dtype=np.float32)
        acts = np.empty((n_steps - 1, 2), dtype=np.float32)

        cur = rng.uniform(self.margin, self.world_size - self.margin, size=2).astype(np.float32)
        heading = float(rng.uniform(0.0, 2.0 * math.pi))
        pos[0] = cur
        for t in range(n_steps - 1):
            # Smooth momentum + occasional random direction resets to cover interior & perimeter.
            if rng.random() < 0.12:
                heading = float(rng.uniform(0.0, 2.0 * math.pi))
            else:
                heading += float(rng.normal(scale=0.55))
            speed = float(rng.uniform(0.12, self.max_step))
            a = np.array([speed * math.cos(heading), speed * math.sin(heading)], dtype=np.float32)
            nxt = self.step(cur, a)
            # Reflect heading if hitting a wall so the agent doesn't hug corners forever.
            if abs(nxt[0] - cur[0]) < 0.3 * abs(a[0]):
                heading = math.pi - heading
            if abs(nxt[1] - cur[1]) < 0.3 * abs(a[1]):
                heading = -heading
            acts[t] = a
            cur = nxt
            pos[t + 1] = cur

        imgs, nuis = self.render_frames(pos, np.random.default_rng(seed + 909))
        return {"pos": pos, "acts": acts, "imgs": imgs, "nuis": nuis}


# ----------------------------------------- Continuous Position Metrics & MPC

def _eval_pos_metrics(rep_cal, pos_cal, rep_te, pos_te, env):
    """Evaluate continuous 2D position R^2 and Euclidean error overall and in the aliased core."""
    W, b = _fit_ridge_probe(rep_cal, pos_cal, lam=0.5)
    pred = rep_te @ W + b
    err = np.linalg.norm(pred - pos_te, axis=-1)
    ss_res = float(np.sum((pred - pos_te) ** 2))
    ss_tot = float(np.sum((pos_te - pos_te.mean(axis=0, keepdims=True)) ** 2)) + 1e-12
    r2_all = float(1.0 - ss_res / ss_tot)

    mask = env.is_interior_aliased(pos_te)
    if np.any(mask):
        err_int = float(np.mean(err[mask]))
        p_i, t_i = pred[mask], pos_te[mask]
        r2_int = float(1.0 - np.mean(np.sum((p_i - t_i) ** 2, axis=-1)) / (np.mean(np.sum((t_i - t_i.mean(axis=0)) ** 2, axis=-1)) + 1e-12))
    else:
        err_int, r2_int = float("nan"), float("nan")
    return (W, b), {"pos_r2": r2_all, "pos_err": float(np.mean(err)), "int_r2": r2_int, "int_err": err_int}


def _eval_rollout_pos(probe_pos, rep_rolls, true_pos_list):
    """Evaluate open-loop continuous-action imagination R^2 and Euclidean error at k=1,5,10."""
    W, b = probe_pos
    out = {}
    for k in (1, 5, 10):
        rk = rep_rolls[:, k - 1, :]
        pred = rk @ W + b
        tgt = true_pos_list[k]
        err = float(np.mean(np.linalg.norm(pred - tgt, axis=-1)))
        ss_res = float(np.sum((pred - tgt) ** 2))
        ss_tot = float(np.sum((tgt - tgt.mean(axis=0, keepdims=True)) ** 2)) + 1e-12
        out[f"r2_k{k}"] = float(1.0 - ss_res / ss_tot)
        out[f"err_k{k}"] = err
    return out


def _encode_batched(model, imgs_np, batch_size=512):
    out = []
    for i in range(0, len(imgs_np), batch_size):
        e = model.encode(mx.array(imgs_np[i:i + batch_size]))
        mx.eval(e)
        out.append(np.asarray(e, dtype=np.float64))
    return np.concatenate(out, axis=0)


def _sample_smooth_action_candidates(rng, n_cand, horizon, max_step):
    """Sample (n_cand, horizon, 2) smooth continuous candidate trajectories for MPC."""
    headings = rng.uniform(0.0, 2.0 * math.pi, size=(n_cand, 1))
    d_head = rng.normal(scale=0.35, size=(n_cand, horizon))
    d_head[:, 0] = 0.0
    ang = headings + np.cumsum(d_head, axis=1)
    speeds = rng.uniform(0.18, max_step, size=(n_cand, horizon))
    acts = np.stack([speeds * np.cos(ang), speeds * np.sin(ang)], axis=-1).astype(np.float32)
    return acts


def _eval_belief_visual_mpc(model, env, e_cal_mx, n_tasks=30, horizon=6, n_cand=48,
                            max_plan_steps=18, goal_tol=0.38, seed=123):
    """Zero-shot continuous-action visual MPC to a freshly lit, distractor-cluttered goal photo."""
    rng = np.random.default_rng(seed)
    W_unit = model.unit_prototypes()
    kap = model._fixed_kappa
    ref_scores = kap * (e_cal_mx @ W_unit.T)
    log_z = mx.logsumexp(ref_scores, axis=0, keepdims=True) - math.log(float(ref_scores.shape[0]))
    mx.eval(W_unit, log_z)

    # Sample goal positions around recognizable perimeter + mid-arena (non-identical goals).
    successes = 0
    for task_i in range(n_tasks):
        # Burn-in 6 random steps from a random start so the agent can localize itself visually.
        cur = rng.uniform(env.margin, env.world_size - env.margin, size=2).astype(np.float32)
        burn_pos = [cur]
        burn_acts = []
        for _ in range(6):
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            sp = float(rng.uniform(0.18, env.max_step))
            a = np.array([sp * math.cos(ang), sp * math.sin(ang)], dtype=np.float32)
            cur = env.step(cur, a)
            burn_acts.append(a)
            burn_pos.append(cur)
        burn_imgs, _ = env.render_frames(np.stack(burn_pos, axis=0), rng)

        # Pick a goal at least 1.8 units away (outside uniform core so photo is identifiable).
        for _ in range(50):
            goal_pos = rng.uniform(env.margin, env.world_size - env.margin, size=2).astype(np.float32)
            if (not env.is_interior_aliased(goal_pos[None])[0]) and np.linalg.norm(goal_pos - cur) >= 1.8:
                break
        goal_img, _ = env.render_frames(goal_pos[None], rng)

        # Filter burn-in trajectory to get initial belief b_cur, and compute goal likelihood r_goal.
        _, _, _, b_burn = model.forward_filter(
            mx.array(burn_imgs)[None], mx.array(np.stack(burn_acts, axis=0))[None],
            ref_e=e_cal_mx, return_beliefs=True,
        )
        b_cur = b_burn[0, -1]  # (S,)
        e_goal = model.encode(mx.array(goal_img))  # (1, d)
        lr_goal = kap * (e_goal @ W_unit.T) - log_z  # (1, S)
        r_goal = mx.exp(lr_goal[0] - mx.max(lr_goal[0]))  # (S,)
        mx.eval(b_cur, r_goal)

        reached = False
        for _ in range(max_plan_steps):
            if float(np.linalg.norm(cur - goal_pos)) <= goal_tol:
                reached = True
                break
            cands = _sample_smooth_action_candidates(rng, n_cand, horizon, env.max_step)  # (C, H, 2)
            b_rep = mx.broadcast_to(b_cur[None, :], (n_cand, model.n_states))
            b_rolls = model.imagine_k_steps(b_rep, mx.array(cands))  # (C, H, S)
            # Score each candidate by best predicted goal match over the horizon.
            scores = mx.max(mx.sum(b_rolls * r_goal[None, None, :], axis=-1), axis=-1)  # (C,)
            best_i = int(mx.argmax(scores).item())
            a_exec = cands[best_i, 0]
            cur = env.step(cur, a_exec)

            # One-step Bayes filter update from new noisy RGB frame!
            nxt_img, _ = env.render_frames(cur[None], rng)
            T_one = model.action_transitions(mx.array(a_exec)[None])[0]  # (S, S)
            b_pred = (b_cur[None, :] @ T_one)[0]
            b_pred = b_pred / mx.maximum(mx.sum(b_pred), 1e-12)
            e_nxt = model.encode(mx.array(nxt_img))
            lr_nxt = kap * (e_nxt @ W_unit.T) - log_z
            r_nxt = mx.exp(lr_nxt[0] - mx.max(lr_nxt[0]))
            unnorm = b_pred * r_nxt
            b_cur = unnorm / mx.maximum(mx.sum(unnorm), 1e-12)
            mx.eval(b_cur)

        if reached or float(np.linalg.norm(cur - goal_pos)) <= goal_tol:
            successes += 1
    return successes / max(n_tasks, 1)


def _eval_latent_visual_mpc(model, env, kind="gru", n_tasks=30, horizon=6, n_cand=48,
                            max_plan_steps=18, goal_tol=0.38, seed=123):
    """Exact same 48-candidate continuous-action MPC for GRU-JEPA / Flat JEPA / Pixel-Recon GRU."""
    rng = np.random.default_rng(seed)
    successes = 0
    for _ in range(n_tasks):
        cur = rng.uniform(env.margin, env.world_size - env.margin, size=2).astype(np.float32)
        hist_pos = [cur]
        hist_acts = []
        for _ in range(6):
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            sp = float(rng.uniform(0.18, env.max_step))
            a = np.array([sp * math.cos(ang), sp * math.sin(ang)], dtype=np.float32)
            cur = env.step(cur, a)
            hist_acts.append(a)
            hist_pos.append(cur)
        hist_imgs, _ = env.render_frames(np.stack(hist_pos, axis=0), rng)
        hist_imgs = list(hist_imgs)

        for _ in range(50):
            goal_pos = rng.uniform(env.margin, env.world_size - env.margin, size=2).astype(np.float32)
            if (not env.is_interior_aliased(goal_pos[None])[0]) and np.linalg.norm(goal_pos - cur) >= 1.8:
                break
        goal_img, _ = env.render_frames(goal_pos[None], rng)
        e_goal = model.encode(mx.array(goal_img))[0]  # (d,)
        mx.eval(e_goal)

        reached = False
        for _ in range(max_plan_steps):
            if float(np.linalg.norm(cur - goal_pos)) <= goal_tol:
                reached = True
                break
            cands = _sample_smooth_action_candidates(rng, n_cand, horizon, env.max_step)
            # Use last 8 frames of history to keep MPC fast and O(1) per step.
            h_imgs = np.stack(hist_imgs[-8:], axis=0)[None]  # (1, Lh, H, W, 3)
            h_acts = np.stack(hist_acts[-(len(h_imgs[0]) - 1):], axis=0)[None]
            if kind == "flat":
                e_cur = mx.broadcast_to(model.encode(mx.array(hist_imgs[-1])[None]), (n_cand, model.emb_dim))
                a_mx = mx.array(cands)
                preds = []
                for step_i in range(horizon):
                    e_cur = model.pred(mx.concatenate([e_cur, model.act_proj(a_mx[:, step_i])], axis=-1))
                    e_cur = e_cur / mx.sqrt(mx.sum(e_cur * e_cur, axis=-1, keepdims=True) + 1e-8)
                    preds.append(e_cur)
                e_rolls = mx.stack(preds, axis=1)  # (C, H, d)
            else:
                # Encode history ONCE, then fan out n_cand continuous rollouts from h_last!
                e_h = model.encode(mx.array(h_imgs))
                h_all = model.gru(mx.concatenate([e_h[:, :-1, :], model.act_proj(mx.array(h_acts))], axis=-1))
                h = mx.broadcast_to(h_all[:, -1, :], (n_cand, model.hidden_dim))
                e_cur = mx.broadcast_to(e_h[:, -1, :], (n_cand, model.emb_dim))
                a_mx = mx.array(cands)
                head = model.pred_head if kind == "gru" else model.pred_emb
                preds = []
                for step_i in range(horizon):
                    inp = mx.concatenate([e_cur, model.act_proj(a_mx[:, step_i])], axis=-1)[:, None, :]
                    h = model.gru(inp, hidden=h)[:, 0, :]
                    e_cur = head(h)
                    e_cur = e_cur / mx.sqrt(mx.sum(e_cur * e_cur, axis=-1, keepdims=True) + 1e-8)
                    preds.append(e_cur)
                e_rolls = mx.stack(preds, axis=1)
            scores = mx.max(mx.sum(e_rolls * e_goal[None, None, :], axis=-1), axis=-1)
            best_i = int(mx.argmax(scores).item())
            a_exec = cands[best_i, 0]
            cur = env.step(cur, a_exec)
            nxt_img, _ = env.render_frames(cur[None], rng)
            hist_acts.append(a_exec)
            hist_imgs.append(nxt_img[0])

        if reached or float(np.linalg.norm(cur - goal_pos)) <= goal_tol:
            successes += 1
    return successes / max(n_tasks, 1)


# ----------------------------------------- Arm Runners

def run_belief_arm(
    env, tr, cal, te, trans_mode="sphere", n_states=96, n_basis=12, emb_dim=16,
    kappa=8.0, ent_weight=0.12, rollout_steps=6, steps=900, batch_size=32, chunk_len=24,
    lr_enc=2e-3, lr_trans=5e-2, seed=0, nav_tasks=30,
):
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = ContinuousActionVisualSBJEPA(
        img_size=env.img_size, in_channels=3, emb_dim=emb_dim, act_dim=env.act_dim,
        n_states=n_states, n_basis=n_basis, trans_mode=trans_mode, kappa=kappa, seed=seed,
    )
    opt_enc = optim.Adam(learning_rate=lr_enc)
    opt_trans = optim.Adam(learning_rate=lr_trans)
    roll_h = int(rollout_steps)

    def loss_fn(m, xb, ab, ew):
        pred_loss, ent, _ = m.forward_filter(xb, ab, rollout_steps=roll_h)
        return pred_loss + ew * ent, (pred_loss, ent)

    vg = nn.value_and_grad(model, loss_fn)
    state = [model.state, opt_enc.state, opt_trans.state]

    def _raw_step(xb, ab, ew):
        (loss, (pred_loss, ent)), grads = vg(model, xb, ab, ew)
        all_p = model.trainable_parameters()
        g_trans = {"basis_param": grads["basis_param"]}
        g_enc = {k: v for k, v in grads.items() if k != "basis_param"}
        enc_p = {k: v for k, v in all_p.items() if k != "basis_param"}
        model.update(opt_enc.apply_gradients(g_enc, enc_p))
        model.update(opt_trans.apply_gradients(g_trans, {"basis_param": all_p["basis_param"]}))
        model.project_params()
        return loss, pred_loss, ent

    step_fn = partial(mx.compile, inputs=state, outputs=state)(_raw_step) if mx.default_device() == mx.gpu else _raw_step
    tr_imgs_mx = mx.array(tr["imgs"])
    tr_acts_mx = mx.array(tr["acts"])
    max_start = len(tr["acts"]) - chunk_len
    consol_start = int(0.70 * steps)
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        starts = rng.integers(0, max_start, size=batch_size, dtype=np.int32)
        offsets = starts[:, None] + np.arange(chunk_len, dtype=np.int32)[None, :]
        ew = mx.array(float(ent_weight) if (ent_weight > 0.0 and step > consol_start) else 0.0, dtype=mx.float32)
        loss, pred_loss, ent = step_fn(tr_imgs_mx[mx.array(offsets)], tr_acts_mx[mx.array(offsets[:, :-1])], ew)
        if step % 150 == 0 or step == steps:
            mx.eval(state, loss, pred_loss, ent)
            print(f"    step {step:4d}/{steps}: pmi={-float(pred_loss.item())/math.log(2.0):.3f} bits, H={float(ent.item()):.2f} ({time.perf_counter()-t0:.1f}s)", flush=True)
        else:
            mx.eval(state)

    elapsed = time.perf_counter() - t0
    e_cal = _encode_batched(model, cal["imgs"])
    e_te = _encode_batched(model, te["imgs"])
    e_cal_mx = mx.array(e_cal.astype(np.float32))
    nuisance_r2 = _eval_nuisance_r2(e_cal, cal["nuis"], e_te, te["nuis"])

    _, _, _, b_cal_mx = model.forward_filter(mx.array(cal["imgs"])[None], mx.array(cal["acts"])[None], ref_e=e_cal_mx, return_beliefs=True)
    pmi_te_mx, _, _, b_te_mx = model.forward_filter(mx.array(te["imgs"])[None], mx.array(te["acts"])[None], ref_e=e_cal_mx, return_beliefs=True)
    mx.eval(b_cal_mx, b_te_mx, pmi_te_mx)
    b_cal = np.asarray(b_cal_mx[0], dtype=np.float64)
    b_te = np.asarray(b_te_mx[0], dtype=np.float64)

    W_pos, pos_m = _eval_pos_metrics(b_cal, cal["pos"], b_te, te["pos"], env)

    idxs = list(range(30, len(te["acts"]) - 12, 7))
    b_starts = mx.array(b_te[idxs].astype(np.float32))
    a_fut10 = mx.array(np.stack([te["acts"][i:i + 10] for i in idxs], axis=0))
    b_rolls = model.imagine_k_steps(b_starts, a_fut10)
    mx.eval(b_rolls)
    true_pos = {k: np.stack([te["pos"][i + k] for i in idxs], axis=0) for k in (1, 5, 10)}
    imag = _eval_rollout_pos(W_pos, np.asarray(b_rolls, dtype=np.float64), true_pos)

    nav = _eval_belief_visual_mpc(model, env, e_cal_mx, n_tasks=nav_tasks, seed=seed + 777)
    active = int(np.sum(b_cal.mean(axis=0) > 1e-3))
    return {
        "elapsed_s": elapsed,
        "test_pmi_bits": -float(pmi_te_mx.item()) / math.log(2.0),
        "nuisance_r2": nuisance_r2,
        **pos_m,
        "imag": imag,
        "nav_success": nav,
        "active_states": active,
    }


def run_baseline_arm(
    env, tr, cal, te, kind="gru", emb_dim=16, hidden_dim=96, kappa=8.0,
    rollout_steps=6, steps=900, batch_size=32, chunk_len=24, lr=2e-3, seed=0, nav_tasks=30,
):
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    roll_h = int(rollout_steps)
    if kind == "gru":
        model = VisualContGRUJEPA(env.img_size, 3, emb_dim=emb_dim, hidden_dim=hidden_dim, act_dim=env.act_dim, kappa=kappa)
        vg = nn.value_and_grad(model, lambda m, xb, ab: m.forward_sequence(xb, ab, rollout_steps=roll_h)[0])
    elif kind == "pixel_recon":
        model = VisualContPixelReconGRU(env.img_size, 3, emb_dim=emb_dim, hidden_dim=hidden_dim, act_dim=env.act_dim)
        vg = nn.value_and_grad(model, lambda m, xb, ab: m.forward_sequence(xb, ab)[0])
    else:
        model = VisualContFlatJEPA(env.img_size, 3, emb_dim=emb_dim, act_dim=env.act_dim, kappa=kappa)
        vg = nn.value_and_grad(model, lambda m, xb, ab: m.forward_sequence(xb, ab)[0])

    opt = optim.Adam(learning_rate=lr)
    state = [model.state, opt.state]

    def _raw_step(xb, ab):
        loss, grads = vg(model, xb, ab)
        opt.update(model, grads)
        return loss

    step_fn = partial(mx.compile, inputs=state, outputs=state)(_raw_step) if mx.default_device() == mx.gpu else _raw_step
    tr_imgs_mx = mx.array(tr["imgs"])
    tr_acts_mx = mx.array(tr["acts"])
    max_start = len(tr["acts"]) - chunk_len
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        starts = rng.integers(0, max_start, size=batch_size, dtype=np.int32)
        offsets = starts[:, None] + np.arange(chunk_len, dtype=np.int32)[None, :]
        loss = step_fn(tr_imgs_mx[mx.array(offsets)], tr_acts_mx[mx.array(offsets[:, :-1])])
        if step % 150 == 0 or step == steps:
            mx.eval(state, loss)
            tag = f"mse={float(loss.item()):.4f}" if kind == "pixel_recon" else f"pmi={-float(loss.item())/math.log(2.0):.3f} bits"
            print(f"    step {step:4d}/{steps}: {tag} ({time.perf_counter()-t0:.1f}s)", flush=True)
        else:
            mx.eval(state)

    elapsed = time.perf_counter() - t0
    e_cal = _encode_batched(model, cal["imgs"])
    e_te = _encode_batched(model, te["imgs"])
    nuisance_r2 = _eval_nuisance_r2(e_cal, cal["nuis"], e_te, te["nuis"])

    if kind in ("gru", "pixel_recon"):
        _, _, h_cal_mx, _ = model.forward_sequence(mx.array(cal["imgs"])[None], mx.array(cal["acts"])[None])
        _, _, h_te_mx, _ = model.forward_sequence(mx.array(te["imgs"])[None], mx.array(te["acts"])[None])
        mx.eval(h_cal_mx, h_te_mx)
        rep_cal = np.asarray(h_cal_mx[0], dtype=np.float64)
        rep_te = np.asarray(h_te_mx[0], dtype=np.float64)
        W_pos, pos_m = _eval_pos_metrics(rep_cal, cal["pos"][1:], rep_te, te["pos"][1:], env)
    else:
        W_pos, pos_m = _eval_pos_metrics(e_cal, cal["pos"], e_te, te["pos"], env)

    idxs = list(range(30, len(te["acts"]) - 12, 7))
    hist_len = 16
    img_hist = mx.array(np.stack([te["imgs"][i - hist_len + 1:i + 1] for i in idxs], axis=0))
    a_hist = mx.array(np.stack([te["acts"][i - hist_len + 1:i] for i in idxs], axis=0))
    a_fut = mx.array(np.stack([te["acts"][i:i + 10] for i in idxs], axis=0))
    if kind in ("gru", "pixel_recon"):
        _, h_rolls = model.imagine_k_steps(img_hist, a_hist, a_fut, return_hidden=True)
        mx.eval(h_rolls)
        rolls_np = np.asarray(h_rolls, dtype=np.float64)
    else:
        e_rolls = model.imagine_k_steps(img_hist, a_hist, a_fut)
        mx.eval(e_rolls)
        rolls_np = np.asarray(e_rolls, dtype=np.float64)

    true_pos = {k: np.stack([te["pos"][i + k] for i in idxs], axis=0) for k in (1, 5, 10)}
    imag = _eval_rollout_pos(W_pos, rolls_np, true_pos)
    nav = _eval_latent_visual_mpc(model, env, kind=kind, n_tasks=nav_tasks, seed=seed + 777)

    return {
        "elapsed_s": elapsed,
        "test_pmi_bits": float("nan"),
        "nuisance_r2": nuisance_r2,
        **pos_m,
        "imag": imag,
        "nav_success": nav,
        "active_states": 0,
    }


# ----------------------------------------- Figures

def _save_figures(env, results, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Arena overview + sample clean vs noisy/distractor camera views.
    rng = np.random.default_rng(42)
    sample_pts = np.array([
        [0.55, 0.55], [3.45, 0.55], [0.55, 3.45], [3.45, 3.45],
        [2.00, 0.55], [2.00, 3.45], [1.60, 1.80], [2.40, 2.20],
    ], dtype=np.float32)
    pt_names = ["NW Corner", "NE Corner", "SW Corner", "SE Corner",
                "North Wall", "South Wall", "Aliased Core A", "Aliased Core B"]
    clean = env.render_clean(sample_pts)
    noisy, _ = env.render_frames(sample_pts, rng)

    fig = plt.figure(figsize=(14.5, 4.2))
    gs = fig.add_gridspec(2, 9, width_ratios=[2.2] + [1] * 8, wspace=0.18, hspace=0.22)
    ax_map = fig.add_subplot(gs[:, 0])
    ax_map.imshow(env.world_map, origin="upper", extent=[0, env.world_size, env.world_size, 0])
    rect = patches.Rectangle((1.10, 1.10), 1.80, 1.80, linewidth=1.6, edgecolor="yellow",
                             facecolor="none", linestyle="--")
    ax_map.add_patch(rect)
    ax_map.scatter(sample_pts[:, 0], sample_pts[:, 1], c="white", edgecolors="black", s=32, zorder=5)
    ax_map.set_title("64x64 Continuous Arena\n(dashed = aliased core)", fontsize=9)
    ax_map.set_xlabel("x")
    ax_map.set_ylabel("y")
    for col in range(8):
        ax0 = fig.add_subplot(gs[0, col + 1])
        ax0.imshow(clean[col], interpolation="nearest")
        ax0.set_title(pt_names[col], fontsize=8)
        ax0.axis("off")
        ax1 = fig.add_subplot(gs[1, col + 1])
        ax1.imshow(noisy[col], interpolation="nearest")
        ax1.axis("off")
    fig.suptitle("Continuous 2D Aliased Arena: Clean Local 16x16x3 Crops vs. Lighting Jitter + Moving Distractors", fontsize=11)
    fig.savefig(fig_dir / "arena_sample_frames.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. 4-panel A/B comparison figure.
    labels = [r["label"] for r in results]
    x = np.arange(len(labels))
    colors = ["#a36a9a", "#7f7f7f", "#4c78a8", "#e45756", "#72b7b2", "#f58518", "#2ca02c"]

    fig, axes = plt.subplots(1, 4, figsize=(17.5, 4.3))
    # Panel 1: Aliased Interior Continuous Localization R^2
    ax = axes[0]
    vals = [100 * max(r["int_r2"], 0.0) for r in results]
    ax.bar(x, vals, color=colors[:len(results)])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Interior Pos R² (%)")
    ax.set_title("Aliased Interior Localization\n(zero landmark pixels visible)")
    for i, v in enumerate(vals):
        ax.text(i, v + 2, f"{v:.1f}%", ha="center", fontsize=8)

    # Panel 2: Multi-Step Open-Loop Continuous-Action Imagination R^2
    ax = axes[1]
    w = 0.25
    ax.bar(x - w, [100 * max(r["imag"]["r2_k1"], 0.0) for r in results], w, label="k=1", color="#1f77b4")
    ax.bar(x,     [100 * max(r["imag"]["r2_k5"], 0.0) for r in results], w, label="k=5", color="#ff7f0e")
    ax.bar(x + w, [100 * max(r["imag"]["r2_k10"], 0.0) for r in results], w, label="k=10", color="#2ca02c")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Imagined Pos R² (%)")
    ax.set_title("Open-Loop Continuous-Action\nVisual Imagination")
    ax.legend(fontsize=8)

    # Panel 3: Zero-Shot Continuous-Action Visual MPC
    ax = axes[2]
    navs = [100 * r["nav_success"] for r in results]
    ax.bar(x, navs, color=colors[:len(results)])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Success (%)")
    ax.set_title("Zero-Shot Continuous MPC\n(to noisy goal photo)")
    for i, v in enumerate(navs):
        ax.text(i, v + 2, f"{v:.0f}%", ha="center", fontsize=8)

    # Panel 4: Distractor & Lighting Leakage
    ax = axes[3]
    nuis = [max(r["nuisance_r2"], 0.0) for r in results]
    ax.bar(x, nuis, color=colors[:len(results)])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8)
    ax.set_ylim(0, max(0.20, max(nuis) * 1.25))
    ax.set_ylabel("Nuisance R² (lower = better)")
    ax.set_title("Lighting & Distractor\nLeakage in CNN Latents")
    for i, v in enumerate(nuis):
        ax.text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(fig_dir / "continuous_action_visual_ab.png", dpi=150)
    plt.close(fig)


def _eval_factored_belief_visual_mpc(model, env, e_cal_mx, n_tasks=30, horizon=6, n_cand=48,
                                     max_plan_steps=18, goal_tol=0.38, seed=123):
    """Zero-shot continuous-action MPC over K factored spheres via exact O(S^K) log-product match."""
    rng = np.random.default_rng(seed)
    K, S = model.n_factors, model.n_states
    W_unit = model.unit_prototypes()  # (K, S, d_k)
    kap = model._fixed_kappa
    ref_k = mx.transpose(e_cal_mx.reshape(-1, K, model.factor_dim), (1, 0, 2))
    ref_scores = kap * mx.matmul(ref_k, mx.transpose(W_unit, (0, 2, 1)))  # (K, N, S)
    log_z = mx.logsumexp(ref_scores, axis=1, keepdims=True) - math.log(float(ref_scores.shape[1]))  # (K, 1, S)
    mx.eval(W_unit, log_z)

    def _obs_r(img_np):
        e = model.encode(mx.array(img_np))  # (1, K, d_k)
        ek = mx.transpose(e, (1, 0, 2))  # (K, 1, d_k)
        lr = kap * mx.matmul(ek, mx.transpose(W_unit, (0, 2, 1))) - log_z  # (K, 1, S)
        lr = lr[:, 0, :]  # (K, S)
        return mx.exp(lr - mx.max(lr, axis=-1, keepdims=True))

    successes = 0
    for _ in range(n_tasks):
        cur = rng.uniform(env.margin, env.world_size - env.margin, size=2).astype(np.float32)
        burn_pos = [cur]
        burn_acts = []
        for _ in range(6):
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            sp = float(rng.uniform(0.18, env.max_step))
            a = np.array([sp * math.cos(ang), sp * math.sin(ang)], dtype=np.float32)
            cur = env.step(cur, a)
            burn_acts.append(a)
            burn_pos.append(cur)
        burn_imgs, _ = env.render_frames(np.stack(burn_pos, axis=0), rng)

        for _ in range(50):
            goal_pos = rng.uniform(env.margin, env.world_size - env.margin, size=2).astype(np.float32)
            if (not env.is_interior_aliased(goal_pos[None])[0]) and np.linalg.norm(goal_pos - cur) >= 1.8:
                break
        goal_img, _ = env.render_frames(goal_pos[None], rng)

        _, _, _, b_burn = model.forward_filter(
            mx.array(burn_imgs)[None], mx.array(np.stack(burn_acts, axis=0))[None],
            ref_e=e_cal_mx, return_beliefs=True,
        )
        b_cur = b_burn[0, -1]  # (K, S)
        r_goal = _obs_r(goal_img)  # (K, S)
        mx.eval(b_cur, r_goal)

        reached = False
        for _ in range(max_plan_steps):
            if float(np.linalg.norm(cur - goal_pos)) <= goal_tol:
                reached = True
                break
            cands = _sample_smooth_action_candidates(rng, n_cand, horizon, env.max_step)
            b_rep = mx.broadcast_to(b_cur[None, :, :], (n_cand, K, S))
            b_rolls = model.imagine_k_steps(b_rep, mx.array(cands))  # (C, H, K, S)
            # Exact log-product goal likelihood across all K spheres: sum_k log(sum_s b_k r_goal_k).
            match_k = mx.sum(b_rolls * r_goal[None, None, :, :], axis=-1)  # (C, H, K)
            scores = mx.max(mx.sum(mx.log(mx.maximum(match_k, 1e-12)), axis=-1), axis=-1)  # (C,)
            best_i = int(mx.argmax(scores).item())
            a_exec = cands[best_i, 0]
            cur = env.step(cur, a_exec)

            nxt_img, _ = env.render_frames(cur[None], rng)
            T_one = model.action_transitions(mx.array(a_exec)[None])[0]  # (K, S, S)
            b_pred = mx.matmul(b_cur[:, None, :], T_one)[:, 0, :]
            b_pred = b_pred / mx.maximum(mx.sum(b_pred, axis=-1, keepdims=True), 1e-12)
            r_nxt = _obs_r(nxt_img)
            unnorm = b_pred * r_nxt
            b_cur = unnorm / mx.maximum(mx.sum(unnorm, axis=-1, keepdims=True), 1e-12)
            mx.eval(b_cur)

        if reached or float(np.linalg.norm(cur - goal_pos)) <= goal_tol:
            successes += 1
    return successes / max(n_tasks, 1)


def run_factored_belief_arm(
    env, tr, cal, te, trans_mode="sphere", n_factors=2, n_states=48, factor_dim=8, n_basis=12,
    kappa=8.0, ent_weight=0.10, rollout_steps=6, steps=900, batch_size=32, chunk_len=24,
    lr_enc=2e-3, lr_trans=5e-2, seed=0, nav_tasks=30,
):
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = FactoredContinuousActionVisualSBJEPA(
        img_size=env.img_size, in_channels=3, n_factors=n_factors, n_states=n_states,
        factor_dim=factor_dim, act_dim=env.act_dim, n_basis=n_basis,
        trans_mode=trans_mode, kappa=kappa, seed=seed,
    )
    opt_enc = optim.Adam(learning_rate=lr_enc)
    opt_trans = optim.Adam(learning_rate=lr_trans)
    roll_h = int(rollout_steps)

    def loss_fn(m, xb, ab, ew):
        pred_loss, ent, _ = m.forward_filter(xb, ab, rollout_steps=roll_h)
        return pred_loss + ew * ent, (pred_loss, ent)

    vg = nn.value_and_grad(model, loss_fn)
    state = [model.state, opt_enc.state, opt_trans.state]

    def _raw_step(xb, ab, ew):
        (loss, (pred_loss, ent)), grads = vg(model, xb, ab, ew)
        all_p = model.trainable_parameters()
        g_trans = {"basis_param": grads["basis_param"]}
        g_enc = {k: v for k, v in grads.items() if k != "basis_param"}
        enc_p = {k: v for k, v in all_p.items() if k != "basis_param"}
        model.update(opt_enc.apply_gradients(g_enc, enc_p))
        model.update(opt_trans.apply_gradients(g_trans, {"basis_param": all_p["basis_param"]}))
        model.project_params()
        return loss, pred_loss, ent

    step_fn = partial(mx.compile, inputs=state, outputs=state)(_raw_step) if mx.default_device() == mx.gpu else _raw_step
    tr_imgs_mx = mx.array(tr["imgs"])
    tr_acts_mx = mx.array(tr["acts"])
    max_start = len(tr["acts"]) - chunk_len
    consol_start = int(0.75 * steps)
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        starts = rng.integers(0, max_start, size=batch_size, dtype=np.int32)
        offsets = starts[:, None] + np.arange(chunk_len, dtype=np.int32)[None, :]
        ew = mx.array(float(ent_weight) if (ent_weight > 0.0 and step > consol_start) else 0.0, dtype=mx.float32)
        loss, pred_loss, ent = step_fn(tr_imgs_mx[mx.array(offsets)], tr_acts_mx[mx.array(offsets[:, :-1])], ew)
        if step % 150 == 0 or step == steps:
            mx.eval(state, loss, pred_loss, ent)
            print(f"    step {step:4d}/{steps}: joint_pmi={-float(pred_loss.item())/math.log(2.0):.3f} bits, H={float(ent.item()):.2f} ({time.perf_counter()-t0:.1f}s)", flush=True)
        else:
            mx.eval(state)

    elapsed = time.perf_counter() - t0
    e_cal = _encode_batched(model, cal["imgs"])
    e_te = _encode_batched(model, te["imgs"])
    e_cal_mx = mx.array(e_cal.astype(np.float32))
    nuisance_r2 = _eval_nuisance_r2(e_cal.reshape(len(cal["imgs"]), -1), cal["nuis"],
                                    e_te.reshape(len(te["imgs"]), -1), te["nuis"])

    _, _, _, b_cal_mx = model.forward_filter(mx.array(cal["imgs"])[None], mx.array(cal["acts"])[None], ref_e=e_cal_mx, return_beliefs=True)
    pmi_te_mx, _, _, b_te_mx = model.forward_filter(mx.array(te["imgs"])[None], mx.array(te["acts"])[None], ref_e=e_cal_mx, return_beliefs=True)
    mx.eval(b_cal_mx, b_te_mx, pmi_te_mx)
    b_cal = np.asarray(b_cal_mx[0], dtype=np.float64)  # (N, K, S)
    b_te = np.asarray(b_te_mx[0], dtype=np.float64)

    W_pos, pos_m = _eval_pos_metrics(b_cal.reshape(len(b_cal), -1), cal["pos"],
                                     b_te.reshape(len(b_te), -1), te["pos"], env)

    idxs = list(range(30, len(te["acts"]) - 12, 7))
    b_starts = mx.array(b_te[idxs].astype(np.float32))
    a_fut10 = mx.array(np.stack([te["acts"][i:i + 10] for i in idxs], axis=0))
    b_rolls = model.imagine_k_steps(b_starts, a_fut10)  # (M, 10, K, S)
    mx.eval(b_rolls)
    b_rolls_np = np.asarray(b_rolls, dtype=np.float64).reshape(len(idxs), 10, -1)
    true_pos = {k: np.stack([te["pos"][i + k] for i in idxs], axis=0) for k in (1, 5, 10)}
    imag = _eval_rollout_pos(W_pos, b_rolls_np, true_pos)

    nav = _eval_factored_belief_visual_mpc(model, env, e_cal_mx, n_tasks=nav_tasks, seed=seed + 777)
    active = int(sum(np.sum(b_cal[:, k].mean(axis=0) > 1e-3) for k in range(n_factors)))
    return {
        "elapsed_s": elapsed,
        "test_pmi_bits": -float(pmi_te_mx.item()) / math.log(2.0),
        "nuisance_r2": nuisance_r2,
        **pos_m,
        "imag": imag,
        "nav_success": nav,
        "active_states": active,
    }


def _eval_fiber_visual_mpc(model, env, e_cal_mx, n_tasks=30, horizon=6, n_cand=48,
                           max_plan_steps=18, goal_tol=0.38, seed=123):
    """Zero-shot continuous-action MPC on Delta^{S-1} x R^F (sphere goal likelihood + fiber cosine)."""
    rng = np.random.default_rng(seed)
    W_unit = model.unit_prototypes()
    kap = model._fixed_kappa
    ref_scores = kap * (e_cal_mx @ W_unit.T)
    log_z = mx.logsumexp(ref_scores, axis=0, keepdims=True) - math.log(float(ref_scores.shape[0]))
    inv_log_s = 1.0 / max(math.log(float(model.n_states)), 1.0)
    mx.eval(W_unit, log_z)

    successes = 0
    for _ in range(n_tasks):
        cur = rng.uniform(env.margin, env.world_size - env.margin, size=2).astype(np.float32)
        burn_pos = [cur]
        burn_acts = []
        for _ in range(6):
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            sp = float(rng.uniform(0.18, env.max_step))
            a = np.array([sp * math.cos(ang), sp * math.sin(ang)], dtype=np.float32)
            cur = env.step(cur, a)
            burn_acts.append(a)
            burn_pos.append(cur)
        burn_imgs, _ = env.render_frames(np.stack(burn_pos, axis=0), rng)

        for _ in range(50):
            goal_pos = rng.uniform(env.margin, env.world_size - env.margin, size=2).astype(np.float32)
            if (not env.is_interior_aliased(goal_pos[None])[0]) and np.linalg.norm(goal_pos - cur) >= 1.8:
                break
        goal_img, _ = env.render_frames(goal_pos[None], rng)

        _, _, _, b_burn, z_burn = model.forward_filter(
            mx.array(burn_imgs)[None], mx.array(np.stack(burn_acts, axis=0))[None],
            ref_e=e_cal_mx, return_states=True,
        )
        b_cur = b_burn[0, -1]  # (S,)
        z_cur = z_burn[0, -1]  # (F,)
        e_goal, _ = model.encode_both(mx.array(goal_img))  # (1, d)
        lr_goal = kap * (e_goal @ W_unit.T) - log_z
        r_goal = mx.exp(lr_goal[0] - mx.max(lr_goal[0]))
        e_goal_v = e_goal[0]
        mx.eval(b_cur, z_cur, r_goal, e_goal_v)

        reached = False
        for _ in range(max_plan_steps):
            if float(np.linalg.norm(cur - goal_pos)) <= goal_tol:
                reached = True
                break
            cands = _sample_smooth_action_candidates(rng, n_cand, horizon, env.max_step)
            b_rep = mx.broadcast_to(b_cur[None, :], (n_cand, model.n_states))
            z_rep = mx.broadcast_to(z_cur[None, :], (n_cand, model.fiber_dim))
            b_rolls, _, e_rolls = model.imagine_k_steps(b_rep, z_rep, mx.array(cands))
            # Combine global multimodal sphere match + continuous metric fiber cosine alignment!
            s_sphere = mx.log(mx.maximum(mx.sum(b_rolls * r_goal[None, None, :], axis=-1), 1e-12))
            s_fiber = kap * mx.sum(e_rolls * e_goal_v[None, None, :], axis=-1)
            scores = mx.max(s_sphere + s_fiber, axis=-1)
            best_i = int(mx.argmax(scores).item())
            a_exec = cands[best_i, 0]
            cur = env.step(cur, a_exec)

            # One-step joint Fisher-Rao sphere + Kalman-gated continuous fiber filter update!
            nxt_img, _ = env.render_frames(cur[None], rng)
            a_mx = mx.array(a_exec)[None]
            T_one = model.action_transitions(a_mx)[0]
            b_pred = (b_cur[None, :] @ T_one)[0]
            b_pred = b_pred / mx.maximum(mx.sum(b_pred), 1e-12)
            z_pred = model._fiber_predict(z_cur[None, :], b_cur[None, :], a_mx)[0]

            e_nxt, y_nxt = model.encode_both(mx.array(nxt_img))
            lr_nxt = kap * (e_nxt @ W_unit.T) - log_z
            rt = mx.exp(lr_nxt[0] - mx.max(lr_nxt[0]))
            unnorm = b_pred * rt
            b_cur = unnorm / mx.maximum(mx.sum(unnorm), 1e-12)
            p_obs = rt / mx.maximum(mx.sum(rt), 1e-12)
            h_obs = (-mx.sum(p_obs * mx.log(mx.maximum(p_obs, 1e-12))) * inv_log_s).reshape(1, 1)
            bp_post = nn.silu(model.b_proj(b_cur[None, :]))
            g = mx.sigmoid(model.gate_fc2(nn.silu(model.gate_fc1(
                mx.concatenate([z_pred[None, :], y_nxt, bp_post, h_obs], axis=-1)
            ))))[0]
            z_cur = (1.0 - g) * z_pred + g * y_nxt[0]
            mx.eval(b_cur, z_cur)

        if reached or float(np.linalg.norm(cur - goal_pos)) <= goal_tol:
            successes += 1
    return successes / max(n_tasks, 1)


def run_fiber_belief_arm(
    env, tr, cal, te, n_states=64, fiber_dim=32, n_basis=12, emb_dim=16,
    kappa=8.0, ent_weight=0.10, rollout_steps=6, steps=900, batch_size=32, chunk_len=24,
    lr_enc=2e-3, lr_trans=5e-2, seed=0, nav_tasks=30,
):
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = FiberSBJEPA(
        img_size=env.img_size, in_channels=3, emb_dim=emb_dim, fiber_dim=fiber_dim,
        act_dim=env.act_dim, n_states=n_states, n_basis=n_basis, kappa=kappa, seed=seed,
    )
    opt_enc = optim.Adam(learning_rate=lr_enc)
    opt_trans = optim.Adam(learning_rate=lr_trans)
    roll_h = int(rollout_steps)

    def loss_fn(m, xb, ab, ew):
        pred_loss, ent, _ = m.forward_filter(xb, ab, rollout_steps=roll_h)
        return pred_loss + ew * ent, (pred_loss, ent)

    vg = nn.value_and_grad(model, loss_fn)
    state = [model.state, opt_enc.state, opt_trans.state]

    def _raw_step(xb, ab, ew):
        (loss, (pred_loss, ent)), grads = vg(model, xb, ab, ew)
        all_p = model.trainable_parameters()
        g_trans = {"basis_param": grads["basis_param"]}
        g_enc = {k: v for k, v in grads.items() if k != "basis_param"}
        enc_p = {k: v for k, v in all_p.items() if k != "basis_param"}
        model.update(opt_enc.apply_gradients(g_enc, enc_p))
        model.update(opt_trans.apply_gradients(g_trans, {"basis_param": all_p["basis_param"]}))
        model.project_params()
        return loss, pred_loss, ent

    step_fn = partial(mx.compile, inputs=state, outputs=state)(_raw_step) if mx.default_device() == mx.gpu else _raw_step
    tr_imgs_mx = mx.array(tr["imgs"])
    tr_acts_mx = mx.array(tr["acts"])
    max_start = len(tr["acts"]) - chunk_len
    consol_start = int(0.75 * steps)
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        starts = rng.integers(0, max_start, size=batch_size, dtype=np.int32)
        offsets = starts[:, None] + np.arange(chunk_len, dtype=np.int32)[None, :]
        ew = mx.array(float(ent_weight) if (ent_weight > 0.0 and step > consol_start) else 0.0, dtype=mx.float32)
        loss, pred_loss, ent = step_fn(tr_imgs_mx[mx.array(offsets)], tr_acts_mx[mx.array(offsets[:, :-1])], ew)
        if step % 150 == 0 or step == steps:
            mx.eval(state, loss, pred_loss, ent)
            print(f"    step {step:4d}/{steps}: pmi={-float(pred_loss.item())/math.log(2.0):.3f} bits, H={float(ent.item()):.2f} ({time.perf_counter()-t0:.1f}s)", flush=True)
        else:
            mx.eval(state)

    elapsed = time.perf_counter() - t0
    e_cal = _encode_batched(model, cal["imgs"])
    e_te = _encode_batched(model, te["imgs"])
    e_cal_mx = mx.array(e_cal.astype(np.float32))
    nuisance_r2 = _eval_nuisance_r2(e_cal, cal["nuis"], e_te, te["nuis"])

    _, _, _, b_cal_mx, z_cal_mx = model.forward_filter(
        mx.array(cal["imgs"])[None], mx.array(cal["acts"])[None], ref_e=e_cal_mx, return_states=True,
    )
    pmi_te_mx, _, _, b_te_mx, z_te_mx = model.forward_filter(
        mx.array(te["imgs"])[None], mx.array(te["acts"])[None], ref_e=e_cal_mx, return_states=True,
    )
    mx.eval(b_cal_mx, z_cal_mx, b_te_mx, z_te_mx, pmi_te_mx)
    b_cal = np.asarray(b_cal_mx[0], dtype=np.float64)
    z_cal = np.asarray(z_cal_mx[0], dtype=np.float64)
    b_te = np.asarray(b_te_mx[0], dtype=np.float64)
    z_te = np.asarray(z_te_mx[0], dtype=np.float64)

    # Exact 96-D state (64 sphere + 32 continuous fiber) matching all other 96-D memory arms!
    rep_cal = np.concatenate([b_cal, z_cal], axis=-1)
    rep_te = np.concatenate([b_te, z_te], axis=-1)
    W_pos, pos_m = _eval_pos_metrics(rep_cal, cal["pos"], rep_te, te["pos"], env)

    idxs = list(range(30, len(te["acts"]) - 12, 7))
    b_starts = mx.array(b_te[idxs].astype(np.float32))
    z_starts = mx.array(z_te[idxs].astype(np.float32))
    a_fut10 = mx.array(np.stack([te["acts"][i:i + 10] for i in idxs], axis=0))
    b_rolls, z_rolls, _ = model.imagine_k_steps(b_starts, z_starts, a_fut10)
    mx.eval(b_rolls, z_rolls)
    rep_rolls = np.concatenate([np.asarray(b_rolls, dtype=np.float64), np.asarray(z_rolls, dtype=np.float64)], axis=-1)
    true_pos = {k: np.stack([te["pos"][i + k] for i in idxs], axis=0) for k in (1, 5, 10)}
    imag = _eval_rollout_pos(W_pos, rep_rolls, true_pos)

    nav = _eval_fiber_visual_mpc(model, env, e_cal_mx, n_tasks=nav_tasks, seed=seed + 777)
    active = int(np.sum(b_cal.mean(axis=0) > 1e-3))
    return {
        "elapsed_s": elapsed,
        "test_pmi_bits": -float(pmi_te_mx.item()) / math.log(2.0),
        "nuisance_r2": nuisance_r2,
        **pos_m,
        "imag": imag,
        "nav_success": nav,
        "active_states": active,
    }


def main():
    ap = argparse.ArgumentParser(description="Continuous-Action Raw-RGB Visual SB-JEPA Benchmark")
    ap.add_argument("--train-steps", type=int, default=20000)
    ap.add_argument("--test-steps", type=int, default=2000)
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--chunk-len", type=int, default=24)
    ap.add_argument("--n-states", type=int, default=96)
    ap.add_argument("--n-basis", type=int, default=12)
    ap.add_argument("--emb-dim", type=int, default=16)
    ap.add_argument("--kappa", type=float, default=8.0)
    ap.add_argument("--ent-weight", type=float, default=0.12)
    ap.add_argument("--rollout-steps", type=int, default=6)
    ap.add_argument("--noise-std", type=float, default=0.05)
    ap.add_argument("--n-distractors", type=int, default=2)
    ap.add_argument("--nav-tasks", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/continuous_action_visual")
    args = ap.parse_args()

    env = ContinuousVisualArenaEnv(noise_std=args.noise_std, n_distractors=args.n_distractors)
    tr = env.sample_walk(args.train_steps, seed=args.seed + 1)
    cal = env.sample_walk(3000, seed=args.seed + 2)
    te = env.sample_walk(args.test_steps, seed=args.seed + 3)
    int_frac = float(np.mean(env.is_interior_aliased(te["pos"])))

    print(f"Continuous 2D Aliased Visual Arena ([0, 4]^2, aliased core={100*int_frac:.1f}% of test frames)", flush=True)
    print(f"  Continuous actions: a_t in [-0.40, 0.40]^2 | Raw RGB: 16x16x3 + lighting + {args.n_distractors} moving distractors", flush=True)
    print(f"  rollout_steps={args.rollout_steps}, n_states={args.n_states}, n_basis={args.n_basis} | ZERO discrete labels/actions!\n", flush=True)

    results = []

    print("[1/7] Training Pixel-Recon GRU (Cont-Act, Conv2d + GRU + ConvTranspose2d)...", flush=True)
    r1 = run_baseline_arm(env, tr, cal, te, kind="pixel_recon", emb_dim=args.emb_dim, hidden_dim=args.n_states,
                          steps=args.steps, batch_size=args.batch_size, chunk_len=args.chunk_len,
                          seed=args.seed, nav_tasks=args.nav_tasks)
    r1["label"] = "Pixel-Recon GRU"
    results.append(r1)

    print("[2/7] Training Visual Flat JEPA (Cont-Act, no memory)...", flush=True)
    r2 = run_baseline_arm(env, tr, cal, te, kind="flat", emb_dim=args.emb_dim, kappa=args.kappa,
                          steps=args.steps, batch_size=args.batch_size, chunk_len=args.chunk_len,
                          seed=args.seed, nav_tasks=args.nav_tasks)
    r2["label"] = "Visual Flat JEPA"
    results.append(r2)

    print(f"[3/7] Training Visual GRU-JEPA (Cont-Act, H={args.n_states}, stable rollout=0)...", flush=True)
    r3 = run_baseline_arm(env, tr, cal, te, kind="gru", emb_dim=args.emb_dim, hidden_dim=args.n_states,
                          kappa=args.kappa, rollout_steps=0,
                          steps=args.steps, batch_size=args.batch_size, chunk_len=args.chunk_len,
                          seed=args.seed, nav_tasks=args.nav_tasks)
    r3["label"] = "Visual GRU-JEPA"
    results.append(r3)

    print(f"[4/7] Training Visual Softmax (Cont-Act, S={args.n_states}, M={args.n_basis}, rollout={args.rollout_steps})...", flush=True)
    r4 = run_belief_arm(env, tr, cal, te, trans_mode="softmax", n_states=args.n_states, n_basis=args.n_basis,
                        emb_dim=args.emb_dim, kappa=args.kappa, ent_weight=0.0, rollout_steps=args.rollout_steps,
                        steps=args.steps, batch_size=args.batch_size, chunk_len=args.chunk_len,
                        seed=args.seed, nav_tasks=args.nav_tasks)
    r4["label"] = "Visual Softmax"
    results.append(r4)

    print(f"[5/7] Training Visual SB-JEPA (Cont-Act, S={args.n_states}, M={args.n_basis}, Sphere + rollout)...", flush=True)
    r5 = run_belief_arm(env, tr, cal, te, trans_mode="sphere", n_states=args.n_states, n_basis=args.n_basis,
                        emb_dim=args.emb_dim, kappa=args.kappa, ent_weight=args.ent_weight, rollout_steps=args.rollout_steps,
                        steps=args.steps, batch_size=args.batch_size, chunk_len=args.chunk_len,
                        seed=args.seed, nav_tasks=args.nav_tasks)
    r5["label"] = "Visual SB-JEPA"
    results.append(r5)

    s_f = max(args.n_states // 2, 16)
    print(f"[6/7] Training Factored Visual SB-JEPA (K=2, S={s_f} -> {s_f**2:,} states, M={args.n_basis}, Sphere + rollout)...", flush=True)
    r6 = run_factored_belief_arm(env, tr, cal, te, trans_mode="sphere", n_factors=2, n_states=s_f,
                                 factor_dim=max(args.emb_dim // 2, 8), n_basis=args.n_basis,
                                 kappa=args.kappa, ent_weight=args.ent_weight, rollout_steps=args.rollout_steps,
                                 steps=args.steps, batch_size=args.batch_size, chunk_len=args.chunk_len,
                                 seed=args.seed, nav_tasks=args.nav_tasks)
    r6["label"] = "Factored SB (K=2)"
    results.append(r6)

    s_base = max(args.n_states - 32, 32)
    f_dim = args.n_states - s_base  # 64 + 32 = 96D exact state parity!
    print(f"[7/7] Training Unified Fiber SB-JEPA (S={s_base} sphere + {f_dim}D Kalman fiber, rollout={args.rollout_steps}, UNIFIED)...", flush=True)
    r7 = run_fiber_belief_arm(env, tr, cal, te, n_states=s_base, fiber_dim=f_dim, n_basis=args.n_basis,
                              emb_dim=args.emb_dim, kappa=args.kappa, ent_weight=args.ent_weight,
                              rollout_steps=args.rollout_steps, steps=args.steps, batch_size=args.batch_size,
                              chunk_len=args.chunk_len, seed=args.seed, nav_tasks=args.nav_tasks)
    r7["label"] = "Fiber SB-JEPA"
    results.append(r7)

    print("\n" + "=" * 124)
    print(f"{'Arm':18s} | {'PosR2':>6s} | {'PosErr':>6s} | {'IntR2':>6s} | {'IntErr':>6s} | {'NuisR2':>6s} | {'Im@1':>6s} | {'Im@5':>6s} | {'Im@10':>6s} | {'Nav%':>5s} | {'States':>6s} | {'Time':>5s}")
    print("-" * 124)
    for r in results:
        im = r["imag"]
        print(
            f"{r['label']:18s} | {100*r['pos_r2']:5.1f}% | {r['pos_err']:6.3f} | "
            f"{100*r['int_r2']:5.1f}% | {r['int_err']:6.3f} | {r['nuisance_r2']:6.3f} | "
            f"{100*im['r2_k1']:5.1f}% | {100*im['r2_k5']:5.1f}% | {100*im['r2_k10']:5.1f}% | "
            f"{100*r['nav_success']:4.0f}% | {r['active_states']:6d} | {r['elapsed_s']:4.1f}s"
        )
    print("=" * 124)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps({"config": vars(args), "results": results}, indent=2))
    _save_figures(env, results, out_dir)
    print(f"Saved summary & figures to {out_dir}/")


if __name__ == "__main__":
    main()
