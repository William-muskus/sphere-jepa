#!/usr/bin/env python3
"""MiniDoom-JEPA: First-Person 3D World-Model Showdown & Interactive HTML5 Demo.

Benchmarks matched 64x64x3 first-person CoordConv world models on MiniDoomEnv
(SE(2) pose [x, y, yaw], 3D continuous egocentric actions [v_fwd, v_strafe, d_yaw],
aliased twin stone corridors, AR(1) flickering torchlight, patrolling Imp distractor,
and live mid-episode North Blast-Door slamming):
  0. Random Policy & Oracle Shortest-Path (0% chance floor / 100% feasibility ceiling)
  1. LeWorldModel (SIGReg, arXiv:2603.19312)
  2. Visual GRU-JEPA
  3. AdaptiveBundle SB-JEPA (Frozen / Myopic CEM ablation)
  4. AdaptiveBundle SB-JEPA (Soft Causal + Log-Bellman + 1-Shot Fisher-Rao Fast Weights)

Also exports a self-contained interactive HTML5 replay (`minidoom_demo.html`) showing:
  - Side-by-side 64x64 First-Person Doom HUD (Ours vs. LeWM)
  - Live Top-Down Bunker Map + 60-degree FOV cones + Slammed Blast Door
  - Live Learned Fisher-Rao Sphere Graph + Multimodal Belief Cloud + Cut Edges
  - Live Scale-Invariant Transition Surprise (-log c_t) & 1-Shot Adaptation Timeline!

Usage:
  python -u experiments/minidoom_jepa_demo.py --seed 0 --out results/minidoom-s0
"""

import argparse
import base64
import json
import math
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adaptive_bundle_jepa import AdaptiveBundleSBJEPA
from lewm_baseline import LeWorldModel
from minidoom_env import BASE_GRID, MiniDoomEnv, NORTH_DOOR_CELLS
from visual_sphere_jepa import VisualContGRUJEPA


# ============================================================ Helpers: CV Ridge & Metrics


def _fit_ridge_cv(X, Y, alphas=(1e-3, 1e-2, 1e-1, 1.0, 10.0)):
    n = X.shape[0]
    if n < 20:
        return _fit_ridge(X, Y, alpha=1e-1)
    n_tr = max(int(0.8 * n), 1)
    X_tr, Y_tr = X[:n_tr], Y[:n_tr]
    X_va, Y_va = X[n_tr:], Y[n_tr:]
    best_a, best_mse = alphas[0], float("inf")
    for a in alphas:
        w, b = _fit_ridge(X_tr, Y_tr, alpha=a)
        mse = float(np.mean((X_va @ w + b - Y_va) ** 2))
        if mse < best_mse:
            best_mse, best_a = mse, a
    return _fit_ridge(X, Y, alpha=best_a)


def _fit_ridge(X, Y, alpha=1e-2):
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    xm = X.mean(axis=0, keepdims=True)
    ym = Y.mean(axis=0, keepdims=True)
    Xc, Yc = X - xm, Y - ym
    d = Xc.shape[1]
    w = np.linalg.solve(Xc.T @ Xc + float(alpha) * np.eye(d), Xc.T @ Yc)
    b = ym - xm @ w
    return w.astype(np.float32), b.astype(np.float32)


def _r2(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean(axis=0, keepdims=True)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def _pose_to_yaw_sc(poses):
    yaw = poses[..., 2]
    return np.stack([np.cos(yaw), np.sin(yaw)], axis=-1).astype(np.float32)


def _sample_chunks(data, batch_size, chunk_len, rng):
    imgs, acts = data["imgs"], data["acts"]
    n_ep, ep_len = imgs.shape[0], imgs.shape[1]
    ep_idx = rng.integers(0, n_ep, size=batch_size)
    max_s = max(ep_len - chunk_len, 0)
    st = rng.integers(0, max_s + 1, size=batch_size) if max_s > 0 else np.zeros(batch_size, dtype=np.int64)
    bi = np.stack([imgs[e, s : s + chunk_len] for e, s in zip(ep_idx, st)], axis=0)
    ba = np.stack([acts[e, s : s + chunk_len - 1] for e, s in zip(ep_idx, st)], axis=0)
    return mx.array(bi), mx.array(ba)


def _cem_step_3d(score_fn, act_lim, horizon=5, n_samples=48, n_elites=10, n_iters=3, rng=None):
    """Vectorized 3D egocentric CEM planner for [v_fwd, v_strafe, d_yaw]."""
    lim = np.asarray(act_lim, dtype=np.float32)
    mu = np.zeros((horizon, 3), dtype=np.float32)
    mu[:, 0] = 0.25 * lim[0]  # Gentle forward-motion prior
    std = np.broadcast_to((0.75 * lim)[None, :], (horizon, 3)).copy()
    best_seq = mu.copy()
    best_val = -1e18
    for _ in range(n_iters):
        cand = rng.normal(mu[None], std[None], size=(n_samples, horizon, 3)).astype(np.float32)
        cand = np.clip(cand, -lim[None, None, :], lim[None, None, :])
        scores = np.asarray(score_fn(mx.array(cand)), dtype=np.float32)
        order = np.argsort(scores)[::-1]
        if float(scores[order[0]]) > best_val:
            best_val = float(scores[order[0]])
            best_seq = cand[order[0]].copy()
        elites = cand[order[:n_elites]]
        mu = elites.mean(axis=0)
        std = np.maximum(elites.std(axis=0), 0.06 * lim[None, :])
    return best_seq


def _goal_keyring_frames(env, goal_xy, slam_north_door=False):
    """4 canonical views approaching/observing the glowing Exit Portal bay (angle-invariant goal!)."""
    gx, gy = float(goal_xy[0]), float(goal_xy[1])
    # Stand 0.75 units away on 4 sides facing INWARD toward the Exit Portal!
    views = []
    for ang in (0.0, 0.5 * math.pi, math.pi, -0.5 * math.pi):
        px = gx - 0.75 * math.cos(ang)
        py = gy - 0.75 * math.sin(ang)
        pose = np.array([px, py, ang], dtype=np.float32)
        views.append(env.render_frame(pose, slam_north_door=slam_north_door, goal_pos=goal_xy))
    return np.stack(views, axis=0)  # (4, H, W, 3)


# ============================================================ Training Loops


def train_lewm(tr, steps, batch_size, chunk_len, img_size, seed):
    model = LeWorldModel(
        img_size=img_size, latent_dim=64, act_dim=3, n_layers=2, n_heads=4,
        enc_hidden=96, sigreg_lambda=0.09, num_slices=128, tc_window=0,
        max_len=max(chunk_len + 12, 36), use_coord_conv=True,
    )
    model.train()
    opt = optim.AdamW(learning_rate=8e-4, weight_decay=1e-4)

    def _loss(m, bi, ba):
        tot, mse, sr, _, _ = m.forward_sequence(bi, ba)
        return tot, (mse, sr)

    val_and_grad = nn.value_and_grad(model, _loss)
    rng = np.random.default_rng(seed + 101)
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        bi, ba = _sample_chunks(tr, batch_size, chunk_len, rng)
        (loss, (mse, sr)), grads = val_and_grad(model, bi, ba)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state, loss, mse, sr)
        if step % max(steps // 4, 1) == 0 or step == steps:
            print(f"    [LeWM] step {step:4d}/{steps}: mse={float(mse.item()):.4f} sigreg={float(sr.item()):.3f} ({time.perf_counter()-t0:.1f}s)")
    model.eval()
    return model, time.perf_counter() - t0


def train_gru(tr, steps, batch_size, chunk_len, img_size, seed):
    model = VisualContGRUJEPA(
        img_size=img_size, emb_dim=24, hidden_dim=128, act_dim=3, kappa=8.0,
        enc_hidden=96, use_coord_conv=True,
    )
    opt = optim.Adam(learning_rate=1.5e-3)
    val_and_grad = nn.value_and_grad(model, lambda m, bi, ba: m.forward_sequence(bi, ba, rollout_steps=0)[0])
    rng = np.random.default_rng(seed + 202)
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        bi, ba = _sample_chunks(tr, batch_size, chunk_len, rng)
        loss, grads = val_and_grad(model, bi, ba)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state, loss)
        if step % max(steps // 4, 1) == 0 or step == steps:
            print(f"    [GRU ] step {step:4d}/{steps}: pmi={-float(loss.item())/math.log(2):.2f} bits ({time.perf_counter()-t0:.1f}s)")
    return model, time.perf_counter() - t0


def train_bundle(tr, steps, batch_size, chunk_len, img_size, n_states, seed):
    model = AdaptiveBundleSBJEPA(
        img_size=img_size, emb_dim=24, tangent_dim=8, act_dim=3,
        n_states=n_states, n_basis=16, kappa=10.0, tau=2.5,
        enc_hidden=96, causal_enc=True, use_coord_conv=True, seed=seed,
    )
    opt_e = optim.Adam(learning_rate=1.5e-3)
    opt_t = optim.Adam(learning_rate=4e-2)

    def loss_fn(m, bi, ba, rs, ew):
        # Balanced passive+causal weights for egocentric 3D FPS: retains global SE(2) room identity
        # (which pure egocentric IDM ignores) while still suppressing flickering AR(1) torchlight!
        pl, eu, _ = m.forward_filter(
            bi, ba, update_running_log_z=True, rollout_steps=rs,
            align_weight=0.20, idm_weight=0.30, ac_weight=0.50, passive_enc_scale=0.65,
        )
        return pl + ew * eu, (pl, eu, m._last_sphere_pmi)

    vg = nn.value_and_grad(model, loss_fn)
    rng = np.random.default_rng(seed + 303)
    t0 = time.perf_counter()
    warm_roll = max(int(0.30 * steps), 1)
    warm_ent = max(int(0.45 * steps), 1)
    ema_sph = 0.0
    for step in range(1, steps + 1):
        bi, ba = _sample_chunks(tr, batch_size, chunk_len, rng)
        rs = 0 if step <= warm_roll else min(6, chunk_len - 4)
        if step <= warm_ent or ema_sph < 1.5:
            ew = 0.0
        else:
            ew = 0.015 * min(1.0, (step - warm_ent) / max(0.5 * (steps - warm_ent), 1.0))
        (_, (pl, eu, sp)), grads = vg(model, bi, ba, rs, ew)
        g_t = {"basis_param": grads["basis_param"]}
        g_e = {k: v for k, v in grads.items() if k != "basis_param"}
        p_t = {"basis_param": model.parameters()["basis_param"]}
        p_e = {k: v for k, v in model.parameters().items() if k != "basis_param"}
        opt_e.update(p_e, g_e)
        opt_t.update(p_t, g_t)
        model.update(p_e)
        model.update(p_t)
        model.project_params()
        mx.eval(model.parameters(), opt_e.state, opt_t.state, pl, eu, sp)
        sb = float(sp.item())
        ema_sph = 0.9 * ema_sph + 0.1 * sb if step > 1 else sb
        if step % max(steps // 4, 1) == 0 or step == steps:
            print(
                f"    [Bund] step {step:4d}/{steps}: loss={float(pl.item()):.3f} sph_pmi={sb:.2f} "
                f"H={float(eu.item()):.2f} (ew={ew:.3f}, {time.perf_counter()-t0:.1f}s)"
            )
    return model, time.perf_counter() - t0


# ============================================================ Feature Extraction & Probes


def _extract_bundle_feats(model, data, fast_basis=None):
    imgs, acts = data["imgs"], data["acts"]
    n_ep = imgs.shape[0]
    bs_all, zb_all, e_all = [], [], []
    for i in range(0, n_ep, 16):
        bi = mx.array(imgs[i : i + 16])
        ba = mx.array(acts[i : i + 16])
        _, _, _, bs, Zs, _ = model.forward_filter(
            bi, ba, use_running_log_z=True, return_states=True, fast_basis=fast_basis,
        )
        zb = mx.sum(bs[:, :, :, None] * Zs, axis=2)
        er = model.encode(bi)
        mx.eval(bs, zb, er)
        bs_all.append(np.asarray(bs, dtype=np.float32))
        zb_all.append(np.asarray(zb, dtype=np.float32))
        e_all.append(np.asarray(er, dtype=np.float32))
    B = np.concatenate(bs_all, axis=0)
    Z = np.concatenate(zb_all, axis=0)
    E = np.concatenate(e_all, axis=0)
    return np.concatenate([B, Z], axis=-1), B, Z, E


def _extract_lewm_feats(model, data):
    imgs = data["imgs"]
    zs = []
    for i in range(0, imgs.shape[0], 16):
        z = model.encode(mx.array(imgs[i : i + 16]))
        mx.eval(z)
        zs.append(np.asarray(z, dtype=np.float32))
    return np.concatenate(zs, axis=0)


def _extract_gru_feats(model, data):
    imgs, acts = data["imgs"], data["acts"]
    hs, es = [], []
    for i in range(0, imgs.shape[0], 16):
        bi = mx.array(imgs[i : i + 16])
        ba = mx.array(acts[i : i + 16])
        e = model.encode(bi)
        h = model.gru(mx.concatenate([e[:, :-1], model.act_proj(ba)], axis=-1))
        mx.eval(h, e)
        hs.append(np.asarray(h, dtype=np.float32))
        es.append(np.asarray(e, dtype=np.float32))
    return np.concatenate(hs, axis=0), np.concatenate(es, axis=0)


def _eval_imagination(arm_type, model, te, wb_pos, k_max=10):
    imgs, acts, poses = te["imgs"], te["acts"], te["poses"]
    ep_len = imgs.shape[1]
    ctx = min(6, max(ep_len - k_max - 1, 2))
    k_eff = min(k_max, ep_len - ctx - 1)
    if k_eff < 1:
        return {1: 0.0, 5: 0.0, 10: 0.0}

    n_ev = min(imgs.shape[0], 32)
    bi = mx.array(imgs[:n_ev, :ctx])
    ba_ctx = mx.array(acts[:n_ev, : ctx - 1])
    ba_fut = mx.array(acts[:n_ev, ctx - 1 : ctx - 1 + k_eff])
    Y_fut = poses[:n_ev, ctx : ctx + k_eff, :2]  # (N, k, 2)

    if arm_type == "lewm":
        z_hist = model.encode(bi)
        z_pred = model.imagine_from_latents(z_hist, ba_ctx, ba_fut)
        mx.eval(z_pred)
        F_pred = np.asarray(z_pred, dtype=np.float32)
    elif arm_type == "gru":
        e_h = model.encode(bi)
        h_all = model.gru(mx.concatenate([e_h[:, :-1], model.act_proj(ba_ctx)], axis=-1))
        h_c, e_c = h_all[:, -1], e_h[:, -1]
        preds = []
        for s in range(k_eff):
            h_c = model.gru(mx.concatenate([e_c, model.act_proj(ba_fut[:, s])], axis=-1)[:, None, :], hidden=h_c)[:, 0, :]
            e_c = model.pred_head(h_c)
            e_c = e_c / mx.sqrt(mx.sum(e_c * e_c, axis=-1, keepdims=True) + 1e-8)
            preds.append(h_c)
        F_mx = mx.stack(preds, axis=1)
        mx.eval(F_mx)
        F_pred = np.asarray(F_mx, dtype=np.float32)
    else:
        _, _, _, bs, Zs, _ = model.forward_filter(bi, ba_ctx, use_running_log_z=True, return_states=True)
        br, Zr, _ = model.imagine_k_steps(bs[:, -1], Zs[:, -1], ba_fut)
        z_bar = mx.sum(br[:, :, :, None] * Zr, axis=2)
        F_mx = mx.concatenate([br, z_bar], axis=-1)
        mx.eval(F_mx)
        F_pred = np.asarray(F_mx, dtype=np.float32)

    out = {}
    for k in (1, 5, 10):
        idx = min(k, k_eff) - 1
        P = F_pred[:, idx] @ wb_pos[0] + wb_pos[1]
        out[k] = 100.0 * _r2(Y_fut[:, idx], P)
    return out


# ============================================================ Navigation, Adaptation & Demo Recorder


def _run_nav_episode(
    env,
    arm_type,
    model,
    start_pose,
    goal_pos,
    slam_north_door=False,
    max_steps=55,
    use_global_bellman=False,
    use_fast_adapt=False,
    fast_basis=None,
    record=False,
    seed=0,
):
    rng = np.random.default_rng(seed)
    goal_views = _goal_keyring_frames(env, goal_pos, slam_north_door=slam_north_door)
    gv_mx = mx.array(goal_views)  # (4, H, W, 3)

    # 3-step tiny look-around warmup to initialize history buffer cleanly
    pose = start_pose.copy()
    imp_p = np.array([2.5, 2.0], dtype=np.float32)
    imp_v = np.array([0.08, 0.10], dtype=np.float32)
    hist_imgs = [env.render_frame(pose, imp_pos=imp_p, slam_north_door=slam_north_door, goal_pos=goal_pos)]
    hist_acts = []
    for a0 in (
        np.array([0.06, 0.0, 0.22], dtype=np.float32),
        np.array([0.06, 0.0, -0.22], dtype=np.float32),
    ):
        pose = env.step_pose(pose, a0, slam_north_door=slam_north_door)
        imp_p, imp_v = env.step_imp(imp_p, imp_v, rng, slam_north_door=slam_north_door)
        hist_acts.append(a0)
        hist_imgs.append(env.render_frame(pose, imp_pos=imp_p, slam_north_door=slam_north_door, goal_pos=goal_pos))

    if arm_type == "lewm":
        z_goals = model.encode(gv_mx)  # (4, D)
        mx.eval(z_goals)
    elif arm_type == "gru":
        e_goals = model.encode(gv_mx)  # (4, d)
        mx.eval(e_goals)
    else:
        e_goals = model.encode(gv_mx)  # (4, d)
        lr_g = model.log_density_ratios(e_goals, use_running=True)  # (4, S)
        r_g_each = mx.exp(lr_g - mx.max(lr_g, axis=-1, keepdims=True))
        r_goal = mx.mean(r_g_each, axis=0)  # Union of 4 Exit Portal bay views on S!
        V_global = (
            model.compute_global_goal_value(r_goal, fast_basis=fast_basis, gamma=0.96, n_iters=60, act_lim=env.act_lim)
            if use_global_bellman
            else None
        )
        _, _, _, bs, Zs, _ = model.forward_filter(
            mx.array(np.stack(hist_imgs)[None]),
            mx.array(np.stack(hist_acts)[None]),
            use_running_log_z=True,
            return_states=True,
            fast_basis=fast_basis,
        )
        b_cur, Z_cur = bs[:, -1], Zs[:, -1]
        mx.eval(e_goals, r_goal, b_cur, Z_cur)

    def _enc_b64(img_f):
        return base64.b64encode((np.clip(img_f, 0.0, 1.0) * 255.0).astype(np.uint8).tobytes()).decode("ascii")

    trace = [] if record else None
    if record:
        trace.append({
            "pose": [round(float(v), 3) for v in pose],
            "imp": [round(float(v), 3) for v in imp_p],
            "img": _enc_b64(hist_imgs[-1]),
            "belief": [round(float(v), 4) for v in np.asarray(b_cur[0], dtype=np.float32)] if arm_type == "bundle" else None,
            "surp": 0.0,
            "adapted": False,
            "cut_edge": None,
        })

    adapt_events = 0
    reached = False
    step = 0
    stall_cnt = 0
    while step < max_steps:
        if float(np.linalg.norm(pose[:2] - goal_pos)) < 0.85:
            reached = True
            break

        if arm_type == "bundle" and use_global_bellman and V_global is not None:
            # Exact <0.1 ms infinite-horizon optimal SE(2) Bellman Q-action on the Fisher-Rao sphere graph!
            act_seq = np.array([
                model.plan_bellman_action(b_cur, V_global, fast_basis=fast_basis, act_lim=env.act_lim)
            ], dtype=np.float32)
            n_exec = 1
        else:
            if arm_type == "lewm":
                ctx = min(len(hist_imgs), 8)
                zh = model.encode(mx.array(np.stack(hist_imgs[-ctx:])[None]))
                ah = mx.array(np.stack(hist_acts[-(ctx - 1) :])[None])
                mx.eval(zh, ah)

                def score_fn(cand_a):
                    M = cand_a.shape[0]
                    zp = model.imagine_from_latents(
                        mx.broadcast_to(zh, (M,) + zh.shape[1:]),
                        mx.broadcast_to(ah, (M,) + ah.shape[1:]),
                        cand_a,
                    )  # (M, H, D)
                    d2 = mx.sum((zp[:, :, None, :] - z_goals[None, None, :, :]) ** 2, axis=-1)  # (M, H, 4)
                    best_neg = -mx.min(d2, axis=-1)
                    sc = 0.25 * mx.mean(best_neg, axis=-1) + 0.75 * best_neg[:, -1]
                    mx.eval(sc)
                    return sc

            elif arm_type == "gru":
                ctx = min(len(hist_imgs), 8)
                eh = model.encode(mx.array(np.stack(hist_imgs[-ctx:])[None]))
                ha = mx.array(np.stack(hist_acts[-(ctx - 1) :])[None])
                h0 = model.gru(mx.concatenate([eh[:, :-1], model.act_proj(ha)], axis=-1))[:, -1]
                e0 = eh[:, -1]
                mx.eval(h0, e0)

                def score_fn(cand_a):
                    M = cand_a.shape[0]
                    hc = mx.broadcast_to(h0, (M, h0.shape[-1]))
                    ec = mx.broadcast_to(e0, (M, e0.shape[-1]))
                    preds = []
                    for si in range(int(cand_a.shape[1])):
                        hc = model.gru(mx.concatenate([ec, model.act_proj(cand_a[:, si])], axis=-1)[:, None, :], hidden=hc)[:, 0, :]
                        ec = model.pred_head(hc)
                        ec = ec / mx.sqrt(mx.sum(ec * ec, axis=-1, keepdims=True) + 1e-8)
                        preds.append(ec)
                    er = mx.stack(preds, axis=1)  # (M, H, d)
                    cos = mx.max(mx.matmul(er, e_goals.T), axis=-1)
                    sc = 0.25 * mx.mean(cos, axis=-1) + 0.75 * cos[:, -1]
                    mx.eval(sc)
                    return sc

            else:  # bundle (Frozen/CEM ablation)
                def score_fn(cand_a):
                    M = cand_a.shape[0]
                    b0 = mx.broadcast_to(b_cur, (M, b_cur.shape[-1]))
                    Z0 = mx.broadcast_to(Z_cur, (M,) + Z_cur.shape[1:])
                    br, _, er = model.imagine_k_steps(b0, Z0, cand_a, fast_basis=fast_basis)
                    s_fib = model._fixed_kappa * mx.max(mx.matmul(er, e_goals.T), axis=-1)
                    s_sph = mx.log(mx.maximum(mx.sum(br * r_goal[None, None, :], axis=-1), 1e-12))
                    tot = 0.5 * s_sph + 0.5 * s_fib
                    sc = 0.25 * mx.mean(tot, axis=-1) + 0.75 * tot[:, -1]
                    mx.eval(sc)
                    return sc

            act_seq = _cem_step_3d(score_fn, env.act_lim, horizon=5, n_samples=32, n_elites=8, n_iters=3, rng=rng)
            n_exec = min(3, max_steps - step)

        for k_ex in range(n_exec):
            act = act_seq[k_ex]
            pose = env.step_pose(pose, act, slam_north_door=slam_north_door)
            imp_p, imp_v = env.step_imp(imp_p, imp_v, rng, slam_north_door=slam_north_door)
            nxt_img = env.render_frame(
                pose, imp_pos=imp_p, slam_north_door=slam_north_door, goal_pos=goal_pos, rng=rng,
            )
            hist_imgs.append(nxt_img)
            hist_acts.append(act)
            step += 1

            did_adapt = False
            surp_trans = 0.0
            cut_edge = None
            if arm_type == "bundle":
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

                stayed = int(mx.argmax(b_cur[0]).item()) == int(mx.argmax(b_prev[0]).item())
                unfulfilled = float(mx.sum(b_p[0] * (1.0 - b_obs[0])).item())
                stall_cnt = (stall_cnt + 1) if (stayed and unfulfilled > 0.05) else 0
                surp_eff = max(surp_trans, 2.0 if stall_cnt >= 2 else 0.0)

                if use_fast_adapt and fast_basis is not None:
                    src_node = int(mx.argmax(b_prev[0]).item())
                    ref_node = int(mx.argmax(b_p[0]).item())
                    fast_basis, did_adapt = model.adapt_on_surprise(
                        fast_basis, b_prev, a_mx[:, 0], b_obs, surp_eff,
                        surprise_thresh=1.8, adapt_lr=0.80, b_pred=b_p,
                    )
                    if did_adapt:
                        adapt_events += 1
                        stall_cnt = 0
                        cut_edge = [src_node, ref_node]
                        if use_global_bellman:
                            V_global = model.compute_global_goal_value(
                                r_goal, fast_basis=fast_basis, gamma=0.96, n_iters=60, act_lim=env.act_lim,
                            )

            if record:
                trace.append({
                    "pose": [round(float(v), 3) for v in pose],
                    "imp": [round(float(v), 3) for v in imp_p],
                    "img": _enc_b64(nxt_img),
                    "belief": [round(float(v), 4) for v in np.asarray(b_cur[0], dtype=np.float32)] if arm_type == "bundle" else None,
                    "surp": round(float(surp_trans), 3),
                    "adapted": bool(did_adapt),
                    "cut_edge": cut_edge,
                })

            if float(np.linalg.norm(pose[:2] - goal_pos)) < 0.85:
                reached = True
                break
            if arm_type == "bundle" and did_adapt:
                break
        if reached:
            break

    d_fin = float(np.linalg.norm(pose[:2] - goal_pos))
    return (reached or d_fin < 0.85), d_fin, fast_basis, adapt_events, trace


# ============================================================ Self-Contained Interactive HTML5 Doom Demo


def _export_html_demo(out_path, grid_slammed, goal_pos, node_xy, graph_edges, demo_payload, summary_rows):
    """Export a zero-dependency interactive HTML5 MiniDoom-JEPA replay HUD!"""
    payload = {
        "grid": grid_slammed.tolist(),
        "door_cells": [list(c) for c in NORTH_DOOR_CELLS],
        "goal": [float(goal_pos[0]), float(goal_pos[1])],
        "node_xy": np.round(node_xy, 3).tolist(),
        "edges": graph_edges,
        "episodes": demo_payload,
        "summary": summary_rows,
    }
    data_json = json.dumps(payload, separators=(",", ":"))
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>MiniDoom-JEPA: AdaptiveBundle SB-JEPA vs. LeWorldModel</title>
<style>
  :root {{ --bg:#0b0e14; --panel:#131823; --border:#253047; --fg:#e6edf7; --muted:#8b9bb4; --cyan:#22d3ee; --red:#f43f5e; --amber:#f59e0b; --green:#10b981; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:18px; background:var(--bg); color:var(--fg); font-family:ui-sans-serif,system-ui,-apple-system,sans-serif; }}
  h1 {{ margin:0 0 4px 0; font-size:20px; letter-spacing:0.3px; }}
  .sub {{ color:var(--muted); font-size:13px; margin-bottom:14px; }}
  .controls {{ display:flex; flex-wrap:wrap; gap:10px; align-items:center; background:var(--panel); border:1px solid var(--border); padding:10px 14px; border-radius:10px; margin-bottom:14px; }}
  button {{ background:#1f293d; color:var(--fg); border:1px solid #354463; padding:6px 12px; border-radius:6px; cursor:pointer; font-weight:600; font-size:12px; }}
  button.active {{ background:var(--cyan); color:#071019; border-color:var(--cyan); }}
  button:hover {{ filter:brightness(1.12); }}
  input[type=range] {{ flex:1; min-width:160px; accent-color:var(--cyan); }}
  .grid {{ display:grid; grid-template-columns:repeat(4, minmax(220px, 1fr)); gap:12px; }}
  @media (max-width:1100px) {{ .grid {{ grid-template-columns:repeat(2, 1fr); }} }}
  .card {{ background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:10px; display:flex; flex-direction:column; gap:6px; }}
  .card h2 {{ margin:0; font-size:13px; display:flex; justify-content:space-between; align-items:center; }}
  .badge {{ font-size:11px; padding:2px 7px; border-radius:999px; font-weight:700; }}
  .b-ok {{ background:#064e3b; color:#6ee7b7; }}
  .b-warn {{ background:#7f1d1d; color:#fda4af; }}
  .b-info {{ background:#164e63; color:#67e8f9; }}
  canvas {{ width:100%; aspect-ratio:1/1; image-rendering:pixelated; border-radius:6px; background:#07090d; border:1px solid #1e293b; }}
  .wide {{ grid-column:span 2; }}
  canvas.chart {{ aspect-ratio:3.2/1; image-rendering:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; margin-top:14px; background:var(--panel); border:1px solid var(--border); border-radius:10px; overflow:hidden; }}
  th, td {{ padding:7px 10px; border-bottom:1px solid var(--border); text-align:right; }}
  th:first-child, td:first-child {{ text-align:left; font-weight:600; }}
  th {{ color:var(--muted); font-size:11px; text-transform:uppercase; }}
  .hl {{ background:rgba(34,211,238,0.08); }}
</style>
</head>
<body>
  <h1>MiniDoom-JEPA: First-Person 3D World-Model Showdown</h1>
  <div class="sub">Slammed North Blast Door Test &mdash; Side-by-side replay of AdaptiveBundle SB-JEPA (Bellman Q-planner + closed-form Fisher-Rao fast weights) vs. LeWorldModel (SIGReg), showing live transition surprise (&minus;log c<sub>t</sub>) and sphere-graph belief dynamics.</div>

  <div class="controls">
    <button id="btnPlay" class="active">Pause</button>
    <button id="btnT1" class="active">Trial 1 (Surprise + 1-Shot Edit)</button>
    <button id="btnT2">Trial 2 (Zero-Retrain Reroute)</button>
    <input id="scrub" type="range" min="0" max="1" value="0"/>
    <span id="stepLbl" style="font-variant-numeric:tabular-nums;font-size:12px;color:var(--muted);">Step 0 / 0</span>
  </div>

  <div class="grid">
    <div class="card">
      <h2><span>Ours: First-Person 64&times;64</span><span id="oursStatus" class="badge b-info">LIVE</span></h2>
      <canvas id="cvOurs" width="64" height="64"></canvas>
    </div>
    <div class="card">
      <h2><span>LeWM (SIGReg): First-Person</span><span id="lewmStatus" class="badge b-warn">BASELINE</span></h2>
      <canvas id="cvLewm" width="64" height="64"></canvas>
    </div>
    <div class="card">
      <h2><span>Top-Down Bunker + 60&deg; FOV</span><span class="badge b-warn">NORTH DOOR SLAMMED</span></h2>
      <canvas id="cvMap" width="330" height="330"></canvas>
    </div>
    <div class="card">
      <h2><span>Fisher-Rao Sphere Belief Graph</span><span id="adaptBadge" class="badge b-info">EDITS: 0</span></h2>
      <canvas id="cvSphere" width="330" height="330"></canvas>
    </div>
    <div class="card wide">
      <h2><span>Scale-Invariant Transition Surprise (&minus;log c<sub>t</sub>, thresh = 1.5)</span><span id="surpVal" class="badge b-info">0.00</span></h2>
      <canvas id="cvSurp" class="chart" width="640" height="200"></canvas>
    </div>
    <div class="card wide" id="summaryCard">
      <h2><span>Head-to-Head Benchmark Summary (64&times;64 3D MiniDoom)</span></h2>
      <div id="tblWrap"></div>
    </div>
  </div>

<script>
const DATA = {data_json};
let trialKey = "trial1";
let playing = true;
let frameIdx = 0;
let lastTick = 0;

const btnPlay = document.getElementById("btnPlay");
const btnT1 = document.getElementById("btnT1");
const btnT2 = document.getElementById("btnT2");
const scrub = document.getElementById("scrub");
const stepLbl = document.getElementById("stepLbl");

function getEp() {{ return DATA.episodes[trialKey]; }}
function maxFrames() {{
  const ep = getEp();
  return Math.max(ep.ours.length, ep.lewm.length);
}}
function setTrial(k) {{
  trialKey = k;
  frameIdx = 0;
  btnT1.classList.toggle("active", k === "trial1");
  btnT2.classList.toggle("active", k === "trial2");
  scrub.max = Math.max(maxFrames() - 1, 0);
  render();
}}
btnPlay.onclick = () => {{ playing = !playing; btnPlay.textContent = playing ? "Pause" : "Play"; btnPlay.classList.toggle("active", playing); }};
btnT1.onclick = () => setTrial("trial1");
btnT2.onclick = () => setTrial("trial2");
scrub.oninput = () => {{ frameIdx = parseInt(scrub.value, 10); render(); }};

function drawImg(canvasId, b64) {{
  const cv = document.getElementById(canvasId);
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  const bin = atob(b64);
  const img = ctx.createImageData(W, H);
  let p = 0, s = 0;
  for (let i = 0; i < W * H; i++) {{
    img.data[p++] = bin.charCodeAt(s++);
    img.data[p++] = bin.charCodeAt(s++);
    img.data[p++] = bin.charCodeAt(s++);
    img.data[p++] = 255;
  }}
  ctx.putImageData(img, 0, 0);
}}

function drawMap(oursF, lewmF, oursHist, lewmHist) {{
  const cv = document.getElementById("cvMap");
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  const G = DATA.grid;
  const N = G.length, cell = W / N;
  const colors = {{ 0:"#141923", 1:"#4b5563", 2:"#991b1b", 3:"#15803d", 4:"#0e7490", 5:"#ef4444", 6:"#b45309" }};
  ctx.clearRect(0, 0, W, H);
  for (let gy = 0; gy < N; gy++) {{
    for (let gx = 0; gx < N; gx++) {{
      ctx.fillStyle = colors[G[gy][gx]] || "#334155";
      ctx.fillRect(gx * cell, (N - 1 - gy) * cell, cell + 0.5, cell + 0.5);
    }}
  }}
  const toXY = (p) => [p[0] * cell, (N - p[1]) * cell];
  // Goal portal
  const [gx, gy] = toXY(DATA.goal);
  ctx.fillStyle = "#22d3ee"; ctx.beginPath(); ctx.arc(gx, gy, 8, 0, 2*Math.PI); ctx.fill();
  ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.stroke();

  function drawTrail(hist, col) {{
    ctx.strokeStyle = col; ctx.lineWidth = 2.2; ctx.beginPath();
    hist.forEach((f, i) => {{ const [x, y] = toXY(f.pose); if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); }});
    ctx.stroke();
  }}
  drawTrail(lewmHist, "rgba(244,63,94,0.65)");
  drawTrail(oursHist, "rgba(34,211,238,0.90)");

  function drawAgent(f, col) {{
    const [x, y] = toXY(f.pose);
    const yaw = f.pose[2];
    ctx.fillStyle = col.replace("1)", "0.18)");
    ctx.beginPath(); ctx.moveTo(x, y);
    ctx.arc(x, y, 42, -yaw - 0.57, -yaw + 0.57); ctx.closePath(); ctx.fill();
    ctx.fillStyle = col; ctx.beginPath(); ctx.arc(x, y, 6, 0, 2*Math.PI); ctx.fill();
  }}
  drawAgent(lewmF, "rgba(244,63,94,1)");
  drawAgent(oursF, "rgba(34,211,238,1)");
}}

function drawSphere(oursF, cutEdges) {{
  const cv = document.getElementById("cvSphere");
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height, N = DATA.grid.length, cell = W / N;
  ctx.fillStyle = "#080c14"; ctx.fillRect(0, 0, W, H);
  // Subtle bunker outline
  ctx.fillStyle = "rgba(75,85,99,0.22)";
  for (let gy = 0; gy < N; gy++) for (let gx = 0; gx < N; gx++) {{
    if (DATA.grid[gy][gx] !== 0) ctx.fillRect(gx * cell, (N - 1 - gy) * cell, cell, cell);
  }}
  const toXY = (p) => [p[0] * cell, (N - p[1]) * cell];
  // Base sphere transition edges
  ctx.strokeStyle = "rgba(100,116,139,0.28)"; ctx.lineWidth = 1;
  for (const [u, v] of DATA.edges) {{
    const [x1, y1] = toXY(DATA.node_xy[u]), [x2, y2] = toXY(DATA.node_xy[v]);
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
  }}
  // Cut edges highlighted in neon crimson!
  ctx.strokeStyle = "#f43f5e"; ctx.lineWidth = 2.8;
  for (const [u, v] of cutEdges) {{
    const [x1, y1] = toXY(DATA.node_xy[u]), [x2, y2] = toXY(DATA.node_xy[v]);
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
  }}
  // Belief mass per node
  const bel = oursF.belief || [];
  for (let s = 0; s < DATA.node_xy.length; s++) {{
    const [x, y] = toXY(DATA.node_xy[s]);
    const b = bel[s] || 0;
    const r = 2.5 + 14 * Math.sqrt(Math.min(b, 1));
    ctx.fillStyle = b > 0.05 ? `rgba(34,211,238,${{Math.min(0.25 + 1.8*b, 1)}})` : "rgba(148,163,184,0.22)";
    ctx.beginPath(); ctx.arc(x, y, r, 0, 2*Math.PI); ctx.fill();
  }}
  // True pose crosshair
  const [tx, ty] = toXY(oursF.pose);
  ctx.strokeStyle = "#f59e0b"; ctx.lineWidth = 1.6;
  ctx.beginPath(); ctx.moveTo(tx-6, ty); ctx.lineTo(tx+6, ty); ctx.moveTo(tx, ty-6); ctx.lineTo(tx, ty+6); ctx.stroke();
}}

function drawSurp(oursArr, idx) {{
  const cv = document.getElementById("cvSurp");
  const ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  ctx.fillStyle = "#080c14"; ctx.fillRect(0, 0, W, H);
  const maxS = 4.5, pad = 24;
  const yOf = (v) => H - pad - (Math.min(v, maxS) / maxS) * (H - 2 * pad);
  const xOf = (i) => pad + (i / Math.max(oursArr.length - 1, 1)) * (W - 2 * pad);
  // Threshold line 1.5
  ctx.strokeStyle = "rgba(244,63,94,0.55)"; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.5;
  ctx.beginPath(); ctx.moveTo(pad, yOf(1.5)); ctx.lineTo(W - pad, yOf(1.5)); ctx.stroke();
  ctx.setLineDash([]);
  // Curve
  ctx.strokeStyle = "#22d3ee"; ctx.lineWidth = 2.2; ctx.beginPath();
  for (let i = 0; i <= idx; i++) {{
    const x = xOf(i), y = yOf(oursArr[i].surp);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }}
  ctx.stroke();
  for (let i = 0; i <= idx; i++) {{
    if (oursArr[i].adapted) {{
      ctx.fillStyle = "#f43f5e"; ctx.beginPath(); ctx.arc(xOf(i), yOf(oursArr[i].surp), 5, 0, 2*Math.PI); ctx.fill();
    }}
  }}
}}

function renderTable() {{
  let html = "<table><thead><tr><th>Arm</th><th>PosR2</th><th>YawR2</th><th>AliasR2</th><th>TorchR2</th><th>Im@10</th><th>Cross%</th><th>DoorT1</th><th>DoorT2</th></tr></thead><tbody>";
  for (const r of DATA.summary) {{
    const cls = r.Arm.includes("Bellman") ? "hl" : "";
    html += `<tr class="${{cls}}"><td>${{r.Arm}}</td><td>${{r.PosR2}}</td><td>${{r.YawR2}}</td><td>${{r.AliasR2}}</td><td>${{r.TorchR2}}</td><td>${{r.Im10}}</td><td>${{r.Cross}}</td><td>${{r.DoorT1}}</td><td>${{r.DoorT2}}</td></tr>`;
  }}
  html += "</tbody></table>";
  document.getElementById("tblWrap").innerHTML = html;
}}

function render() {{
  const ep = getEp();
  const oi = Math.min(frameIdx, ep.ours.length - 1);
  const li = Math.min(frameIdx, ep.lewm.length - 1);
  const oursF = ep.ours[oi], lewmF = ep.lewm[li];
  drawImg("cvOurs", oursF.img);
  drawImg("cvLewm", lewmF.img);
  drawMap(oursF, lewmF, ep.ours.slice(0, oi + 1), ep.lewm.slice(0, li + 1));
  const cuts = ep.ours.slice(0, oi + 1).filter(f => f.cut_edge).map(f => f.cut_edge);
  drawSphere(oursF, cuts);
  drawSurp(ep.ours, oi);
  scrub.value = frameIdx;
  stepLbl.textContent = `Step ${{frameIdx}} / ${{Math.max(maxFrames() - 1, 0)}}`;
  document.getElementById("adaptBadge").textContent = `EDITS: ${{cuts.length}}`;
  document.getElementById("surpVal").textContent = `${{oursF.surp.toFixed(2)}} nats`;
  const oStat = document.getElementById("oursStatus");
  oStat.textContent = ep.ours_ok ? "EXIT REACHED" : "ROUTING";
  oStat.className = "badge " + (ep.ours_ok ? "b-ok" : "b-info");
  const lStat = document.getElementById("lewmStatus");
  lStat.textContent = ep.lewm_ok ? "EXIT REACHED" : "STALLED";
  lStat.className = "badge " + (ep.lewm_ok ? "b-ok" : "b-warn");
}}

function loop(ts) {{
  if (playing && ts - lastTick > 160) {{
    lastTick = ts;
    frameIdx = (frameIdx + 1) % Math.max(maxFrames(), 1);
    render();
  }}
  requestAnimationFrame(loop);
}}

renderTable();
setTrial("trial1");
requestAnimationFrame(loop);
</script>
</body>
</html>
"""
    Path(out_path).write_text(html, encoding="utf-8")


# ============================================================ Main Showdown Driver


def run_minidoom(args):
    mx.random.seed(args.seed)
    env = MiniDoomEnv(img_size=args.img_size)
    out_dir = Path(args.out)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 114)
    print(f"MiniDoom-JEPA 3D First-Person Showdown ({args.img_size}x{args.img_size}x3 RGB, SE(2), seed={args.seed}, steps={args.steps})")
    print("  Symmetric Aliased Stone Corridors + AR(1) Flickering Torchlight + Patrolling Imp + Slammed Blast Door!")
    print("=" * 114)

    t_data = time.perf_counter()
    tr = env.collect_episodes(args.n_tr_ep, args.ep_len, seed=args.seed * 100 + 1, slam_north_door=False)
    cal = env.collect_episodes(args.n_cal_ep, args.ep_len, seed=args.seed * 100 + 2, slam_north_door=False)
    te = env.collect_episodes(args.n_te_ep, args.ep_len, seed=args.seed * 100 + 3, slam_north_door=False)
    print(
        f"Data rendered in {time.perf_counter()-t_data:.2f}s: "
        f"tr={args.n_tr_ep}x{args.ep_len}, cal={args.n_cal_ep}x{args.ep_len}, te={args.n_te_ep}x{args.ep_len}"
    )

    baselines = env.eval_oracle_and_random(n_tasks=max(args.cross_tasks, args.door_tasks), seed=args.seed)
    print(
        f"Sanity baselines -> CrossNav: Random={baselines['CrossNav']['Random%']:.1f}% | Oracle={baselines['CrossNav']['Oracle%']:.1f}%  ||  "
        f"Slammed BlastDoor: Random={baselines['BlastDoor']['Random%']:.1f}% | Oracle={baselines['BlastDoor']['Oracle%']:.1f}%"
    )

    Y_cal_pos = cal["poses"][:, 2:, :2].reshape(-1, 2)
    Y_cal_yaw = _pose_to_yaw_sc(cal["poses"][:, 2:]).reshape(-1, 2)
    Y_cal_torch = cal["torches"][:, 2:].reshape(-1, 4)

    Y_te_pos = te["poses"][:, 2:, :2].reshape(-1, 2)
    Y_te_yaw = _pose_to_yaw_sc(te["poses"][:, 2:]).reshape(-1, 2)
    Y_te_torch = te["torches"][:, 2:].reshape(-1, 4)
    alias_mask = env.is_aliased_corridor(Y_te_pos)

    # Shared evaluation task start poses (identical across all arms!)
    rng_t = np.random.default_rng(args.seed + 555)
    cross_starts = [
        env.sample_free_pose(rng_t, slam_north_door=False, x_range=(1.55, 2.85), y_range=(3.5, 7.5))
        for _ in range(args.cross_tasks)
    ]
    door_starts = [
        np.array([float(rng_t.uniform(3.25, 4.15)), float(rng_t.uniform(9.20, 9.65)), 0.0], dtype=np.float32)
        for _ in range(args.door_tasks)
    ]

    results = {}

    # ---- Arm 1: LeWorldModel (SIGReg)
    print("\n[1/3] Training LeWorldModel (SIGReg + CoordConv)...")
    lewm, t_lewm = train_lewm(tr, args.steps, args.batch_size, args.chunk_len, args.img_size, args.seed)
    Z_cal_l = _extract_lewm_feats(lewm, cal)[:, 2:].reshape(-1, 64)
    Z_te_l = _extract_lewm_feats(lewm, te)[:, 2:].reshape(-1, 64)
    wb_l_pos = _fit_ridge_cv(Z_cal_l, Y_cal_pos)
    wb_l_yaw = _fit_ridge_cv(Z_cal_l, Y_cal_yaw)
    wb_l_tor = _fit_ridge_cv(Z_cal_l, Y_cal_torch)
    P_l_pos = Z_te_l @ wb_l_pos[0] + wb_l_pos[1]
    im_l = _eval_imagination("lewm", lewm, te, wb_l_pos)

    c_ok = sum(
        int(_run_nav_episode(env, "lewm", lewm, sp, env.goal_pos, slam_north_door=False, max_steps=args.max_cross_steps, seed=args.seed + i)[0])
        for i, sp in enumerate(cross_starts)
    )
    d1_ok, d2_ok = 0, 0
    lewm_demo_t1, lewm_demo_t2 = None, None
    lewm_demo_ok1, lewm_demo_ok2 = False, False
    for i, sp in enumerate(door_starts):
        ok1, _, _, _, tr1 = _run_nav_episode(env, "lewm", lewm, sp, env.goal_pos, slam_north_door=True, max_steps=args.max_door_steps, record=(i == 0), seed=args.seed + 50 + i)
        ok2, _, _, _, tr2 = _run_nav_episode(env, "lewm", lewm, sp, env.goal_pos, slam_north_door=True, max_steps=args.max_door_steps, record=(i == 0), seed=args.seed + 90 + i)
        d1_ok += int(ok1); d2_ok += int(ok2)
        if i == 0:
            lewm_demo_t1, lewm_demo_t2, lewm_demo_ok1, lewm_demo_ok2 = tr1, tr2, ok1, ok2
    results["LeWM (SIGReg)"] = {
        "PosR2": 100.0 * _r2(Y_te_pos, P_l_pos),
        "YawR2": 100.0 * _r2(Y_te_yaw, Z_te_l @ wb_l_yaw[0] + wb_l_yaw[1]),
        "AliasR2": 100.0 * _r2(Y_te_pos[alias_mask], P_l_pos[alias_mask]) if alias_mask.any() else 0.0,
        "TorchR2": 100.0 * max(0.0, _r2(Y_te_torch, Z_te_l @ wb_l_tor[0] + wb_l_tor[1])),
        "Im@1": im_l[1], "Im@5": im_l[5], "Im@10": im_l[10],
        "CrossNav%": 100.0 * c_ok / max(args.cross_tasks, 1),
        "DoorT1%": 100.0 * d1_ok / max(args.door_tasks, 1),
        "DoorT2%": 100.0 * d2_ok / max(args.door_tasks, 1),
        "AdaptEdits": 0.0,
        "RetentionR2": 100.0 * _r2(Y_te_pos, P_l_pos),
        "Time": t_lewm,
    }

    # ---- Arm 2: Visual GRU-JEPA
    print("\n[2/3] Training Visual GRU-JEPA (CoordConv)...")
    gru, t_gru = train_gru(tr, args.steps, args.batch_size, args.chunk_len, args.img_size, args.seed)
    H_cal_g, E_cal_g = _extract_gru_feats(gru, cal)
    H_te_g, E_te_g = _extract_gru_feats(gru, te)
    F_cal_g = H_cal_g[:, 1:].reshape(-1, 128)
    F_te_g = H_te_g[:, 1:].reshape(-1, 128)
    wb_g_pos = _fit_ridge_cv(F_cal_g, Y_cal_pos)
    wb_g_yaw = _fit_ridge_cv(F_cal_g, Y_cal_yaw)
    wb_g_tor = _fit_ridge_cv(E_cal_g[:, 2:].reshape(-1, 24), Y_cal_torch)
    P_g_pos = F_te_g @ wb_g_pos[0] + wb_g_pos[1]
    im_g = _eval_imagination("gru", gru, te, wb_g_pos)

    c_ok = sum(
        int(_run_nav_episode(env, "gru", gru, sp, env.goal_pos, slam_north_door=False, max_steps=args.max_cross_steps, seed=args.seed + i)[0])
        for i, sp in enumerate(cross_starts)
    )
    d1_ok, d2_ok = 0, 0
    for i, sp in enumerate(door_starts):
        ok1 = _run_nav_episode(env, "gru", gru, sp, env.goal_pos, slam_north_door=True, max_steps=args.max_door_steps, seed=args.seed + 50 + i)[0]
        ok2 = _run_nav_episode(env, "gru", gru, sp, env.goal_pos, slam_north_door=True, max_steps=args.max_door_steps, seed=args.seed + 90 + i)[0]
        d1_ok += int(ok1); d2_ok += int(ok2)
    results["Visual GRU-JEPA"] = {
        "PosR2": 100.0 * _r2(Y_te_pos, P_g_pos),
        "YawR2": 100.0 * _r2(Y_te_yaw, F_te_g @ wb_g_yaw[0] + wb_g_yaw[1]),
        "AliasR2": 100.0 * _r2(Y_te_pos[alias_mask], P_g_pos[alias_mask]) if alias_mask.any() else 0.0,
        "TorchR2": 100.0 * max(0.0, _r2(Y_te_torch, E_te_g[:, 2:].reshape(-1, 24) @ wb_g_tor[0] + wb_g_tor[1])),
        "Im@1": im_g[1], "Im@5": im_g[5], "Im@10": im_g[10],
        "CrossNav%": 100.0 * c_ok / max(args.cross_tasks, 1),
        "DoorT1%": 100.0 * d1_ok / max(args.door_tasks, 1),
        "DoorT2%": 100.0 * d2_ok / max(args.door_tasks, 1),
        "AdaptEdits": 0.0,
        "RetentionR2": 100.0 * _r2(Y_te_pos, P_g_pos),
        "Time": t_gru,
    }

    # ---- Arm 3 & 4: AdaptiveBundle SB-JEPA (Frozen/CEM vs. Log-Bellman + 1-Shot Fisher-Rao Fast Weights)
    print("\n[3/3] Training AdaptiveBundle SB-JEPA (Soft Causal + CoordConv + Parallel-Transport Bundle)...")
    bun, t_bun = train_bundle(tr, args.steps, args.batch_size, args.chunk_len, args.img_size, args.n_states, args.seed)
    F_cal_b, B_cal_b, _, E_cal_b = _extract_bundle_feats(bun, cal)
    F_te_b, _, _, E_te_b = _extract_bundle_feats(bun, te)
    dim_b = F_cal_b.shape[-1]
    wb_b_pos = _fit_ridge_cv(F_cal_b[:, 2:].reshape(-1, dim_b), Y_cal_pos)
    wb_b_yaw = _fit_ridge_cv(F_cal_b[:, 2:].reshape(-1, dim_b), Y_cal_yaw)
    wb_b_tor = _fit_ridge_cv(E_cal_b[:, 2:].reshape(-1, 24), Y_cal_torch)
    P_b_pos = F_te_b[:, 2:].reshape(-1, dim_b) @ wb_b_pos[0] + wb_b_pos[1]
    im_b = _eval_imagination("bundle", bun, te, wb_b_pos)
    pos_b = 100.0 * _r2(Y_te_pos, P_b_pos)
    yaw_b = 100.0 * _r2(Y_te_yaw, F_te_b[:, 2:].reshape(-1, dim_b) @ wb_b_yaw[0] + wb_b_yaw[1])
    alias_b = 100.0 * _r2(Y_te_pos[alias_mask], P_b_pos[alias_mask]) if alias_mask.any() else 0.0
    tor_b = 100.0 * max(0.0, _r2(Y_te_torch, E_te_b[:, 2:].reshape(-1, 24) @ wb_b_tor[0] + wb_b_tor[1]))

    # Arm 3: Frozen / Myopic CEM ablation
    c_fr = sum(
        int(_run_nav_episode(env, "bundle", bun, sp, env.goal_pos, slam_north_door=False, max_steps=args.max_cross_steps, use_global_bellman=False, use_fast_adapt=False, fast_basis=bun.basis_param * 1.0, seed=args.seed + i)[0])
        for i, sp in enumerate(cross_starts)
    )
    d1_fr, d2_fr = 0, 0
    for i, sp in enumerate(door_starts):
        d1_fr += int(_run_nav_episode(env, "bundle", bun, sp, env.goal_pos, slam_north_door=True, max_steps=args.max_door_steps, use_global_bellman=False, use_fast_adapt=False, fast_basis=bun.basis_param * 1.0, seed=args.seed + 50 + i)[0])
        d2_fr += int(_run_nav_episode(env, "bundle", bun, sp, env.goal_pos, slam_north_door=True, max_steps=args.max_door_steps, use_global_bellman=False, use_fast_adapt=False, fast_basis=bun.basis_param * 1.0, seed=args.seed + 90 + i)[0])
    results["Bundle (Frozen/CEM)"] = {
        "PosR2": pos_b, "YawR2": yaw_b, "AliasR2": alias_b, "TorchR2": tor_b,
        "Im@1": im_b[1], "Im@5": im_b[5], "Im@10": im_b[10],
        "CrossNav%": 100.0 * c_fr / max(args.cross_tasks, 1),
        "DoorT1%": 100.0 * d1_fr / max(args.door_tasks, 1),
        "DoorT2%": 100.0 * d2_fr / max(args.door_tasks, 1),
        "AdaptEdits": 0.0,
        "RetentionR2": pos_b,
        "Time": t_bun,
    }

    # Arm 4: Full AdaptiveBundle (Log-Bellman + 1-Shot Fisher-Rao Fast Weights)
    c_ad = sum(
        int(_run_nav_episode(env, "bundle", bun, sp, env.goal_pos, slam_north_door=False, max_steps=args.max_cross_steps, use_global_bellman=True, use_fast_adapt=False, fast_basis=bun.basis_param * 1.0, seed=args.seed + i)[0])
        for i, sp in enumerate(cross_starts)
    )
    d1_ad, d2_ad, tot_ed = 0, 0, 0
    last_fb = None
    ours_demo_t1, ours_demo_t2 = None, None
    ours_demo_ok1, ours_demo_ok2 = False, False
    for i, sp in enumerate(door_starts):
        fb = bun.basis_param * 1.0
        ok1, _, fb, ed1, tr1 = _run_nav_episode(
            env, "bundle", bun, sp, env.goal_pos, slam_north_door=True, max_steps=args.max_door_steps,
            use_global_bellman=True, use_fast_adapt=True, fast_basis=fb, record=(i == 0), seed=args.seed + 50 + i,
        )
        ok2, _, fb, ed2, tr2 = _run_nav_episode(
            env, "bundle", bun, sp, env.goal_pos, slam_north_door=True, max_steps=args.max_door_steps,
            use_global_bellman=True, use_fast_adapt=True, fast_basis=fb, record=(i == 0), seed=args.seed + 90 + i,
        )
        d1_ad += int(ok1); d2_ad += int(ok2); tot_ed += ed1 + ed2
        last_fb = fb
        if i == 0:
            ours_demo_t1, ours_demo_t2, ours_demo_ok1, ours_demo_ok2 = tr1, tr2, ok1, ok2

    F_te_ret, _, _, _ = _extract_bundle_feats(bun, te, fast_basis=last_fb)
    ret_r2 = 100.0 * _r2(Y_te_pos, F_te_ret[:, 2:].reshape(-1, dim_b) @ wb_b_pos[0] + wb_b_pos[1])
    results["Bundle (Bellman+Adapt)"] = {
        "PosR2": pos_b, "YawR2": yaw_b, "AliasR2": alias_b, "TorchR2": tor_b,
        "Im@1": im_b[1], "Im@5": im_b[5], "Im@10": im_b[10],
        "CrossNav%": 100.0 * c_ad / max(args.cross_tasks, 1),
        "DoorT1%": 100.0 * d1_ad / max(args.door_tasks, 1),
        "DoorT2%": 100.0 * d2_ad / max(args.door_tasks, 1),
        "AdaptEdits": float(tot_ed) / max(2 * args.door_tasks, 1),
        "RetentionR2": ret_r2,
        "Time": t_bun,
    }

    # ---- Print Table
    hdr = f"{'Arm':<23} | {'PosR2':>6} | {'YawR2':>6} | {'Alias':>6} | {'Torch':>5} | {'Im@10':>6} | {'Cross%':>6} | {'DoorT1':>6} | {'DoorT2':>6} | {'RetR2':>6} | {'Time':>5}"
    print("\n" + "=" * len(hdr))
    print(hdr)
    print("-" * len(hdr))
    print(f"{'Random Policy':<23} | {'--':>6} | {'--':>6} | {'--':>6} | {'--':>5} | {'--':>6} | {baselines['CrossNav']['Random%']:5.1f}% | {baselines['BlastDoor']['Random%']:5.1f}% | {baselines['BlastDoor']['Random%']:5.1f}% | {'--':>6} | {'--':>5}")
    print(f"{'Oracle Shortest-Path':<23} | {'--':>6} | {'--':>6} | {'--':>6} | {'--':>5} | {'--':>6} | {baselines['CrossNav']['Oracle%']:5.1f}% | {baselines['BlastDoor']['Oracle%']:5.1f}% | {baselines['BlastDoor']['Oracle%']:5.1f}% | {'--':>6} | {'--':>5}")
    summary_rows = [
        {"Arm": "Random Policy", "PosR2": "--", "YawR2": "--", "AliasR2": "--", "TorchR2": "--", "Im10": "--",
         "Cross": f"{baselines['CrossNav']['Random%']:.1f}%", "DoorT1": f"{baselines['BlastDoor']['Random%']:.1f}%", "DoorT2": f"{baselines['BlastDoor']['Random%']:.1f}%"},
        {"Arm": "Oracle Shortest-Path", "PosR2": "--", "YawR2": "--", "AliasR2": "--", "TorchR2": "--", "Im10": "--",
         "Cross": f"{baselines['CrossNav']['Oracle%']:.1f}%", "DoorT1": f"{baselines['BlastDoor']['Oracle%']:.1f}%", "DoorT2": f"{baselines['BlastDoor']['Oracle%']:.1f}%"},
    ]
    for name, r in results.items():
        print(
            f"{name:<23} | {r['PosR2']:5.1f}% | {r['YawR2']:5.1f}% | {r['AliasR2']:5.1f}% | {r['TorchR2']:4.1f}% | "
            f"{r['Im@10']:5.1f}% | {r['CrossNav%']:5.1f}% | {r['DoorT1%']:5.1f}% | {r['DoorT2%']:5.1f}% | {r['RetentionR2']:5.1f}% | {r['Time']:4.1f}s"
        )
        summary_rows.append({
            "Arm": name,
            "PosR2": f"{r['PosR2']:.1f}%", "YawR2": f"{r['YawR2']:.1f}%", "AliasR2": f"{r['AliasR2']:.1f}%",
            "TorchR2": f"{r['TorchR2']:.1f}%", "Im10": f"{r['Im@10']:.1f}%",
            "Cross": f"{r['CrossNav%']:.1f}%", "DoorT1": f"{r['DoorT1%']:.1f}%", "DoorT2": f"{r['DoorT2%']:.1f}%",
        })
    print("=" * len(hdr))

    # ---- Export Self-Contained Interactive HTML5 Replay HUD!
    # Compute 2D spatial centroids of each Fisher-Rao sphere state on cal set (purely for visualization)
    B_flat = B_cal_b[:, 2:].reshape(-1, args.n_states)
    w_sum = B_flat.sum(axis=0, keepdims=False) + 1e-6
    node_xy = (B_flat.T @ Y_cal_pos) / w_sum[:, None]  # (S, 2)
    node_xy = np.clip(node_xy, 1.2, 9.8)
    # Extract top sparse sphere transition edges for visualization
    T_avg = bun.action_transitions(mx.array([[0.32, 0.0, 0.0], [0.0, 0.0, 0.38], [0.0, 0.0, -0.38]], dtype=mx.float32))
    mx.eval(T_avg)
    T_max = np.max(np.asarray(T_avg, dtype=np.float32), axis=0)
    graph_edges = []
    for s in range(args.n_states):
        nbrs = np.argsort(T_max[s])[::-1][:2]
        for nb in nbrs:
            if nb != s and T_max[s, nb] > 0.12:
                graph_edges.append([int(s), int(nb)])

    demo_payload = {
        "trial1": {"ours": ours_demo_t1, "lewm": lewm_demo_t1, "ours_ok": bool(ours_demo_ok1), "lewm_ok": bool(lewm_demo_ok1)},
        "trial2": {"ours": ours_demo_t2, "lewm": lewm_demo_t2, "ours_ok": bool(ours_demo_ok2), "lewm_ok": bool(lewm_demo_ok2)},
    }
    html_path = out_dir / "minidoom_demo.html"
    _export_html_demo(html_path, env.grid_slammed, env.goal_pos, node_xy, graph_edges, demo_payload, summary_rows)

    # ---- Summary Bar Figure
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=150)
    arms = list(results.keys())
    x = np.arange(len(arms))
    w = 0.25
    axes[0].bar(x - w, [results[a]["PosR2"] for a in arms], w, label="PosR2")
    axes[0].bar(x, [results[a]["YawR2"] for a in arms], w, label="YawR2")
    axes[0].bar(x + w, [results[a]["TorchR2"] for a in arms], w, label="TorchR2 (lower=better)")
    axes[0].set_xticks(x); axes[0].set_xticklabels(arms, rotation=16, ha="right", fontsize=8)
    axes[0].set_ylabel("R2 (%)"); axes[0].set_title("SE(2) Pose vs. Flickering Torch Leakage")
    axes[0].legend(fontsize=8); axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(x - w, [results[a]["CrossNav%"] for a in arms], w, label="CrossNav%")
    axes[1].bar(x, [results[a]["DoorT1%"] for a in arms], w, label="BlastDoor T1%")
    axes[1].bar(x + w, [results[a]["DoorT2%"] for a in arms], w, label="BlastDoor T2%")
    axes[1].set_xticks(x); axes[1].set_xticklabels(arms, rotation=16, ha="right", fontsize=8)
    axes[1].set_ylabel("Success (%)"); axes[1].set_title("First-Person 3D Navigation & 1-Shot Door Rerouting")
    axes[1].legend(fontsize=8); axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "minidoom_summary.png")
    plt.close(fig)

    with open(out_dir / "summary.json", "w") as f:
        json.dump(
            {
                "seed": args.seed,
                "baselines": baselines,
                "args": vars(args),
                "results": results,
                "html_demo": str(html_path),
            },
            f,
            indent=2,
        )
    print(f"Saved results, figure & interactive HTML5 demo to {out_dir}/ (open {html_path})")


def main():
    p = argparse.ArgumentParser(description="MiniDoom-JEPA 3D First-Person World-Model Showdown + HTML5 Demo")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--img-size", type=int, default=64)
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--batch-size", type=int, default=20)
    p.add_argument("--chunk-len", type=int, default=20)
    p.add_argument("--n-tr-ep", type=int, default=200)
    p.add_argument("--n-cal-ep", type=int, default=40)
    p.add_argument("--n-te-ep", type=int, default=40)
    p.add_argument("--ep-len", type=int, default=32)
    p.add_argument("--n-states", type=int, default=64)
    p.add_argument("--cross-tasks", type=int, default=10)
    p.add_argument("--door-tasks", type=int, default=10)
    p.add_argument("--max-cross-steps", type=int, default=55)
    p.add_argument("--max-door-steps", type=int, default=65)
    p.add_argument("--out", type=str, default="results/minidoom-s0")
    run_minidoom(p.parse_args())


if __name__ == "__main__":
    main()
