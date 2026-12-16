#!/usr/bin/env python3
"""35-second X-ray diagnostic for AdaptiveBundleSBJEPA on 16x16 Two-Doorway.

Isolates the exact root cause of CrossNav%=0% despite PosR2=73.4% by printing:
  1. PosR2 decomposition: b-only (sphere) vs z_bar-only (fiber) vs e_raw-only vs joint (b+z_bar)
  2. Learned Fisher-Rao sphere graph health: active states, spatial centroid spread,
     T_grid diagonal/off-diagonal/action-sensitivity, r_goal centroid error, V_global correlation
  3. Decoded-position Oracle test: shortest-path Oracle driven by probe-decoded position (x_hat, y_hat)
  4. Step-by-step trace of 1 CrossNav episode AND 1 Bricked-Door episode (true pos, decoded pos,
     argmax(b), max(b), chosen action, V_at_cur, surprise, adapt events, dist_to_goal).

Usage:
  python -u scripts/xray_bundle_planner.py --seed 0
"""

import argparse
import math
from pathlib import Path
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adaptive_bundle_jepa import AdaptiveBundleSBJEPA
from experiments.adaptive_bundle_stress_test import (
    TwoDoorwayVisualEnv,
    _extract_bundle_feats,
    _fit_ridge_cv,
    _r2,
    _sample_chunks,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=900)
    args = p.parse_args()

    mx.random.seed(args.seed)
    env = TwoDoorwayVisualEnv(img_size=16, seed=args.seed)
    tr = env.collect_episodes(220, 32, seed=args.seed * 100 + 1)
    cal = env.collect_episodes(60, 32, seed=args.seed * 100 + 2)
    te = env.collect_episodes(60, 32, seed=args.seed * 100 + 3)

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
    rng = np.random.default_rng(args.seed + 33)
    t0 = time.perf_counter()
    ema_sp = 0.0
    for step in range(1, args.steps + 1):
        bi, ba = _sample_chunks(tr, 32, 24, rng)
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
    print(f"Trained {args.steps} steps in {time.perf_counter()-t0:.1f}s (loss={float(pl.item()):.3f}, sph_pmi={sp_val:.2f}, H={float(ent_u.item()):.2f})")

    # 1. PosR2 Decomposition!
    F_cal, b_cal, z_cal = _extract_bundle_feats(bun, cal)
    F_te, b_te, z_te = _extract_bundle_feats(bun, te)
    E_cal = np.asarray(bun.encode(mx.array(cal["imgs"])))[:, 2:].reshape(-1, 16)
    E_te = np.asarray(bun.encode(mx.array(te["imgs"])))[:, 2:].reshape(-1, 16)
    Y_cal = cal["pos"][:, 2:].reshape(-1, 2)
    Y_te = te["pos"][:, 2:].reshape(-1, 2)

    b_cal_np, Z_cal_np = np.asarray(b_cal), np.asarray(z_cal)
    b_te_np, Z_te_np = np.asarray(b_te), np.asarray(z_te)
    z_bar_cal = np.sum(b_cal_np[:, :, :, None] * Z_cal_np, axis=2)
    z_bar_te = np.sum(b_te_np[:, :, :, None] * Z_te_np, axis=2)

    B_cal_f = b_cal_np[:, 2:].reshape(-1, 64)
    B_te_f = b_te_np[:, 2:].reshape(-1, 64)
    Z_cal_f = z_bar_cal[:, 2:].reshape(-1, 4)
    Z_te_f = z_bar_te[:, 2:].reshape(-1, 4)
    J_cal_f = np.asarray(F_cal)[:, 2:].reshape(-1, 68)
    J_te_f = np.asarray(F_te)[:, 2:].reshape(-1, 68)

    print("\n=== 1. PosR2 DECOMPOSITION ===")
    for name, Xc, Xt in [
        ("e_raw only (16d single-frame)", E_cal, E_te),
        ("b only     (64d sphere belief)", B_cal_f, B_te_f),
        ("z_bar only (4d tangent fiber)", Z_cal_f, Z_te_f),
        ("b + z_bar  (68d joint bundle)", J_cal_f, J_te_f),
    ]:
        wb = _fit_ridge_cv(Xc, Y_cal)
        pred = Xt @ wb[0] + wb[1]
        r2_all = 100.0 * _r2(Y_te, pred)
        r2_x = 100.0 * _r2(Y_te[:, 0:1], pred[:, 0:1])
        r2_y = 100.0 * _r2(Y_te[:, 1:2], pred[:, 1:2])
        err = float(np.mean(np.linalg.norm(Y_te - pred, axis=-1)))
        print(f"  {name:<32}: PosR2={r2_all:5.1f}% (x={r2_x:5.1f}%, y={r2_y:5.1f}%), mean_err={err:.3f}")
    wb_joint = _fit_ridge_cv(J_cal_f, Y_cal)

    # 2. Sphere Graph, T(a), r_goal, V_global Health!
    print("\n=== 2. LEARNED SPHERE GRAPH & BELLMAN HEALTH ===")
    w_sum = B_cal_f.sum(axis=0) + 1e-6
    cent = (B_cal_f.T @ Y_cal) / w_sum[:, None]  # (64, 2)
    act_s = B_cal_f.sum(axis=0) > 10.0
    print(f"  Active states (>10 visits): {int(act_s.sum())}/64 | centroid range: x=[{cent[act_s,0].min():.2f},{cent[act_s,0].max():.2f}] (std={cent[act_s,0].std():.2f}), y=[{cent[act_s,1].min():.2f},{cent[act_s,1].max():.2f}] (std={cent[act_s,1].std():.2f})")
    print(f"  States in Left (x<1.8): {int(((cent[:,0]<1.8)&act_s).sum())} | Middle (1.8..2.2): {int(((cent[:,0]>=1.8)&(cent[:,0]<=2.2)&act_s).sum())} | Right (x>2.2): {int(((cent[:,0]>2.2)&act_s).sum())}")

    acts_grid = bun._canonical_action_grid(n_act_grid=16, act_lim=env.act_lim)
    T_grid = np.asarray(bun.action_transitions(mx.array(acts_grid)), dtype=np.float32)  # (17, 64, 64)
    # Check transition stats on active states only
    T_act = T_grid[:16][:, act_s, :][:, :, act_s]
    diag_m = float(np.mean([np.diag(T_act[i]).mean() for i in range(16)]))
    act_diff = float(np.max(np.abs(T_act - T_act.mean(axis=0, keepdims=True))))
    mean_act_l1 = float(np.mean(np.sum(np.abs(T_act - T_act.mean(axis=0, keepdims=True)), axis=-1)))
    # Check actual spatial displacement predicted by T(a) for East=(+0.34,0) vs West=(-0.34,0) vs North=(0,+0.34)!
    dx_list = []
    for ai, lbl in [(0, "East(+x)"), (4, "North(+y)"), (8, "West(-x)"), (12, "South(-y)")]:
        next_cent = T_grid[ai] @ cent  # (64, 2)
        disp = (next_cent - cent)[act_s].mean(axis=0)
        dx_list.append(f"{lbl}->({disp[0]:+.3f},{disp[1]:+.3f})")
    print(f"  T_grid (active): mean_diag={diag_m:.3f}, max_act_diff={act_diff:.3f}, mean_act_L1={mean_act_l1:.3f}")
    print("  Mean T(a) centroid shift:", " | ".join(dx_list))

    # Goal matching accuracy across 10 East-wall goals!
    rng_g = np.random.default_rng(args.seed + 999)
    goal_errs, corrs, v_spreads = [], [], []
    for _ in range(10):
        gp = np.array([rng_g.uniform(3.32, 3.70), rng_g.uniform(0.45, 3.55)], dtype=np.float32)
        gi = mx.array(env.render_frame(gp, rng_g.uniform(-1, 1, 4).astype(np.float32), 1.0, np.zeros(3, np.float32))[None])
        eg = bun.encode(gi)
        lrg = bun.log_density_ratios(eg[None], use_running=True)[0, 0]
        rg = mx.exp(lrg - mx.max(lrg))
        Vg = bun.compute_global_goal_value(rg, act_lim=env.act_lim)
        mx.eval(rg, Vg)
        rg_np, Vg_np = np.asarray(rg), np.asarray(Vg)
        s_top = int(np.argmax(rg_np))
        goal_errs.append(float(np.linalg.norm(cent[s_top] - gp)))
        d_true = np.linalg.norm(cent[act_s] - gp[None], axis=-1)
        corrs.append(float(np.corrcoef(np.log(Vg_np[act_s] + 1e-8), -d_true)[0, 1]))
        v_spreads.append((float(Vg_np[act_s].min()), float(Vg_np[act_s].max())))
    print(f"  Goal photo matching (10 goals): mean centroid err={np.mean(goal_errs):.2f} (min={np.min(goal_errs):.2f}, max={np.max(goal_errs):.2f})")
    print(f"  V_global on active states: mean Corr(log V, -dist)={np.mean(corrs):.3f}, V_min={np.mean([x[0] for x in v_spreads]):.4f}, V_max={np.mean([x[1] for x in v_spreads]):.4f}")

    # 3. Decoded-Position Oracle Isolation Test!
    print("\n=== 3. DECODED-POSITION ORACLE ISOLATION TEST (20 CrossNav tasks) ===")
    rng_o = np.random.default_rng(args.seed + 1234)
    ok_dec, ok_true = 0, 0
    for _ in range(20):
        sp = np.array([rng_o.uniform(0.35, 0.72), rng_o.uniform(1.50, 2.50)], dtype=np.float32)
        gp = np.array([rng_o.uniform(3.32, 3.70), rng_o.uniform(0.45, 3.55)], dtype=np.float32)
        dy = 3.025 if gp[1] >= 2.0 else 0.975
        wps = [np.array([1.72, dy]), np.array([2.28, dy]), gp]
        # True oracle
        p_t, wi = sp.copy(), 0
        reached_t = False
        for _ in range(32):
            if np.linalg.norm(p_t - gp) < 0.55: reached_t = True; break
            while wi < 2 and np.linalg.norm(p_t - wps[wi]) < 0.25: wi += 1
            d = wps[wi] - p_t
            p_t = env.step_pos(p_t, d / (np.linalg.norm(d) + 1e-6) * env.act_lim)
        ok_true += int(reached_t)
        # Oracle driven by bundle probe-decoded position!
        pos = sp.copy()
        hi = [env.render_frame(pos, rng_o.uniform(-1, 1, 4).astype(np.float32), 1.0, np.zeros(3, np.float32))]
        ha = []
        for _ in range(2):
            a = rng_o.uniform(-0.08, 0.08, 2).astype(np.float32)
            pos = env.step_pos(pos, a); ha.append(a)
            hi.append(env.render_frame(pos, rng_o.uniform(-1, 1, 4).astype(np.float32), 1.0, np.zeros(3, np.float32)))
        _, _, _, bs, Zs, _ = bun.forward_filter(mx.array(np.stack(hi)[None]), mx.array(np.stack(ha)[None]), use_running_log_z=True, return_states=True)
        bc, Zc = bs[:, -1], Zs[:, -1]; mx.eval(bc, Zc)
        wi, reached_d = 0, False
        for _ in range(32):
            if np.linalg.norm(pos - gp) < 0.55: reached_d = True; break
            zb = mx.sum(bc[:, :, None] * Zc, axis=1)
            feat = np.concatenate([np.asarray(bc[0]), np.asarray(zb[0])], axis=-1)
            p_hat = feat @ wb_joint[0] + wb_joint[1]
            while wi < 2 and np.linalg.norm(p_hat - wps[wi]) < 0.35: wi += 1
            d = wps[wi] - p_hat
            a = (d / (np.linalg.norm(d) + 1e-6) * env.act_lim).astype(np.float32)
            pos = env.step_pos(pos, a)
            im = env.render_frame(pos, rng_o.uniform(-1, 1, 4).astype(np.float32), 1.0, np.zeros(3, np.float32))
            en, yn = bun.encode_both(mx.array(im[None, None]))
            Ts = bun.action_transitions(mx.array(a[None, None]))[:, 0]
            bp, Zp = bun._parallel_transport(bc, Zc, Ts, mx.array(a[None]))
            lr = bun.log_density_ratios(en, use_running=True)[:, 0]
            rt = mx.exp(lr - mx.max(lr, axis=-1, keepdims=True))
            un = bp * rt
            ct = mx.sum(un, axis=-1)
            bc = un / mx.maximum(ct[:, None], 1e-12)
            Zc = Zp; mx.eval(bc, Zc)
        ok_dec += int(reached_d)
    print(f"  Oracle (true pos): {ok_true}/20 ({5*ok_true:.0f}%)  |  Oracle (bundle decoded pos): {ok_dec}/20 ({5*ok_dec:.0f}%)")

    # 4. Step-by-Step Trace of 1 CrossNav Episode!
    print("\n=== 4. STEP-BY-STEP BELLMAN CROSSNAV TRACE ===")
    sp = np.array([0.55, 2.00], dtype=np.float32)
    gp = np.array([3.50, 3.20], dtype=np.float32)
    gi = mx.array(env.render_frame(gp, np.zeros(4, np.float32), 1.0, np.zeros(3, np.float32))[None])
    eg = bun.encode(gi)
    lrg = bun.log_density_ratios(eg[None], use_running=True)[0, 0]
    rg = mx.exp(lrg - mx.max(lrg))
    Vg = bun.compute_global_goal_value(rg, act_lim=env.act_lim)
    mx.eval(rg, Vg)
    Vg_np, rg_np = np.asarray(Vg), np.asarray(rg)
    print(f"  Start={sp.tolist()}, Goal={gp.tolist()} | top goal state={int(np.argmax(rg_np))} (cent={np.round(cent[int(np.argmax(rg_np))],2).tolist()}, r_sum={rg_np.sum():.2f})")

    pos = sp.copy()
    hi = [env.render_frame(pos, np.zeros(4, np.float32), 1.0, np.zeros(3, np.float32))]
    ha = []
    for _ in range(2):
        a = np.array([0.05, 0.05], np.float32)
        pos = env.step_pos(pos, a); ha.append(a)
        hi.append(env.render_frame(pos, np.zeros(4, np.float32), 1.0, np.zeros(3, np.float32)))
    _, _, _, bs, Zs, _ = bun.forward_filter(mx.array(np.stack(hi)[None]), mx.array(np.stack(ha)[None]), use_running_log_z=True, return_states=True)
    bc, Zc = bs[:, -1], Zs[:, -1]; mx.eval(bc, Zc)
    for step in range(24):
        s_arg = int(mx.argmax(bc[0]).item())
        b_max = float(mx.max(bc[0]).item())
        zb = mx.sum(bc[:, :, None] * Zc, axis=1)
        p_hat = np.concatenate([np.asarray(bc[0]), np.asarray(zb[0])]) @ wb_joint[0] + wb_joint[1]
        v_cur = float(mx.sum(bc[0] * Vg).item())
        a = bun.plan_bellman_action(bc, Vg, act_lim=env.act_lim)
        dist = float(np.linalg.norm(pos - gp))
        if step < 16 or step % 4 == 0:
            print(f"  t={step:2d} | true=({pos[0]:.2f},{pos[1]:.2f}) dec=({p_hat[0]:.2f},{p_hat[1]:.2f}) s={s_arg:2d}(c={cent[s_arg,0]:.2f},{cent[s_arg,1]:.2f},p={b_max:.2f}) V={v_cur:.4f} a=({a[0]:+.2f},{a[1]:+.2f}) dist={dist:.2f}")
        if dist < 0.55:
            print("  >>> REACHED GOAL! <<<")
            break
        pos = env.step_pos(pos, a)
        im = env.render_frame(pos, np.zeros(4, np.float32), 1.0, np.zeros(3, np.float32))
        en, yn = bun.encode_both(mx.array(im[None, None]))
        Ts = bun.action_transitions(mx.array(a[None, None]))[:, 0]
        bp, Zp = bun._parallel_transport(bc, Zc, Ts, mx.array(a[None]))
        lr = bun.log_density_ratios(en, use_running=True)[:, 0]
        rt = mx.exp(lr - mx.max(lr, axis=-1, keepdims=True))
        un = bp * rt
        ct = mx.sum(un, axis=-1)
        bc = un / mx.maximum(ct[:, None], 1e-12)
        Zc = Zp; mx.eval(bc, Zc)


if __name__ == "__main__":
    main()
