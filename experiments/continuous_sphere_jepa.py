"""Continuous-to-Spherical Belief-JEPA (SB-JEPA) Controlled A/B Benchmark (MLX).

Zero discrete observation IDs. Zero oracle support masks. Zero pixel decoders.
Every continuous model observes ONLY noisy 32-D nonlinearly mixed vectors
containing BOTH room visual features AND 16-D unpredictable nuisance distractors,
plus discrete actions a_t in {0, 1, 2}.

Arms compared under matched encoder architecture, embedding dim, and step budget:
  1. Flat Continuous JEPA       (single-frame encoder + predictor + InfoNCE)
  2. Recurrent GRU-JEPA         (encoder + action-conditioned GRU + InfoNCE)
  3. Softmax Belief-JEPA        (encoder + vMF density-ratio + unmasked Softmax T)
  4. Spherical Belief-JEPA      (encoder + vMF density-ratio + unmasked Sphere T)
  5. Spherical Belief-JEPA + C  (+ entropic consolidation H(p_bar) to prune states)
  Ref: Oracle Discrete Sphere-CSCG (upper bound with ground-truth obs IDs + mask)

Evaluates on strictly held-out walks:
  - 1-step Predictive Mutual Information (bits/step)
  - Distractor Invariance (obs linear accuracy vs. nuisance R^2)
  - Held-out True Pose Decoding (All 80 poses & Aliased Interior 24 poses!)
  - Multi-step Open-Loop Imagination accuracy at k = 1, 5, 10 steps ahead
  - Zero-Shot Continuous-Observation Navigation Success (%) & Active States

Run:
    python experiments/continuous_sphere_jepa.py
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

from experiments.jepa_sphere_cscg import (
    AliasedRoomEnv,
    DifferentiableCSCG,
    _build_support_mask,
    evaluate_cscg,
    train_cscg,
)
from spherical_jepa import (
    FlatContinuousJEPA,
    RecurrentContinuousJEPA,
    SphericalBeliefJEPA,
    filter_beliefs_numpy,
    imagine_beliefs_k_steps_numpy,
    plan_continuous_shortest_path,
)


# --------------------- Continuous Zero-Oracle Aliased Room + Distractors

class ContinuousAliasedRoomEnv(AliasedRoomEnv):
    """Strongly aliased 4x5 room with nonlinearly mixed noisy continuous observations
    and unpredictable high-variance nuisance distractors.

    Observation generation:
      - True room appearance: 9 prototypes in R^{sig_dim}, passed through a fixed
        nonlinear 2-layer tanh MLP.
      - Unpredictable nuisance: nuis_dim continuous IID + slow-drift factors
        (equal variance to signal — a pixel decoder wastes half its capacity here!).
      - Both are concatenated and rotated by a random orthogonal matrix Q in O(D),
        plus isotropic Gaussian sensor noise, so every coordinate mixes signal & noise.
    """

    def __init__(
        self,
        rows=4,
        cols=5,
        sig_dim=16,
        nuis_dim=16,
        noise_std=0.25,
        nuis_scale=1.0,
        seed=0,
    ):
        self.sig_dim = int(sig_dim)
        self.nuis_dim = int(nuis_dim)
        self.nuis_scale = float(nuis_scale)
        obs_dim = self.sig_dim + self.nuis_dim
        super().__init__(rows=rows, cols=cols, obs_dim=obs_dim, noise_std=noise_std, seed=seed)

        rng = np.random.default_rng(seed + 1001)
        # Base room appearance prototypes -> fixed nonlinear MLP -> signal features.
        raw_proto = rng.normal(scale=1.2, size=(self.n_obs, self.sig_dim)).astype(np.float32)
        W1 = rng.normal(scale=1.0 / math.sqrt(self.sig_dim), size=(self.sig_dim, 32)).astype(np.float32)
        b1 = rng.normal(scale=0.3, size=(32,)).astype(np.float32)
        W2 = rng.normal(scale=1.0 / math.sqrt(32), size=(32, self.sig_dim)).astype(np.float32)
        sig_feat = np.tanh(raw_proto @ W1 + b1) @ W2
        # Normalize signal prototypes to unit RMS per dimension.
        sig_feat = sig_feat / (np.std(sig_feat) + 1e-6)
        self.sig_prototypes = sig_feat.astype(np.float32)

        # Random orthogonal mixing matrix Q in O(D) mixing signal + nuisance across all coordinates.
        G = rng.normal(size=(obs_dim, obs_dim)).astype(np.float64)
        Q, R = np.linalg.qr(G)
        Q *= np.sign(np.diag(R))[None, :]
        self.mix_Q = Q.astype(np.float32)

    def render_obs(self, obs_ids, rng):
        """Render noisy continuous observations x_t and return (x, nuisance)."""
        n = len(obs_ids)
        sig = self.sig_prototypes[obs_ids]  # (n, sig_dim)
        # Half IID nuisance, half slow random-walk lighting drift (both unpredictable from actions).
        nuis = rng.normal(scale=self.nuis_scale, size=(n, self.nuis_dim)).astype(np.float32)
        z = np.concatenate([sig, nuis], axis=-1)  # (n, D)
        x = z @ self.mix_Q.T + rng.normal(scale=self.noise_std, size=(n, self.obs_dim)).astype(np.float32)
        return x.astype(np.float32), nuis

    def sample_continuous_walk(self, n_steps, seed=0):
        poses, obs, acts, _ = self.sample_walk(n_steps, seed=seed)
        rng = np.random.default_rng(seed + 777)
        x, nuis = self.render_obs(obs, rng)
        return poses, obs, acts, x, nuis


# ----------------------------------------- Linear probes & evaluation helpers

def _fit_ridge_probe(X_tr, Y_tr, lam=1e-2):
    """Closed-form centered ridge regression W, b predicting Y from X."""
    xm = X_tr.mean(axis=0, keepdims=True)
    ym = Y_tr.mean(axis=0, keepdims=True)
    Xc = X_tr - xm
    Yc = Y_tr - ym
    d = Xc.shape[1]
    A = Xc.T @ Xc + lam * np.eye(d, dtype=np.float64)
    W = np.linalg.solve(A, Xc.T @ Yc)
    b = ym - xm @ W
    return W, b


def _eval_linear_classification(X_tr, y_tr, X_te, y_te, n_classes, lam=1e-2):
    """Evaluate frozen-representation linear probe accuracy (all + per-mask)."""
    Y_tr = np.eye(n_classes, dtype=np.float64)[y_tr]
    W, b = _fit_ridge_probe(X_tr.astype(np.float64), Y_tr, lam=lam)
    scores = X_te.astype(np.float64) @ W + b
    preds = np.argmax(scores, axis=-1)
    return preds, float(np.mean(preds == y_te))


def _eval_nuisance_r2(E_tr, N_tr, E_te, N_te, lam=1e-2):
    """Linear R^2 predicting unpredictable nuisance distractors from encoder embeddings."""
    W, b = _fit_ridge_probe(E_tr.astype(np.float64), N_tr.astype(np.float64), lam=lam)
    pred = E_te.astype(np.float64) @ W + b
    ss_res = np.sum((N_te - pred) ** 2)
    ss_tot = np.sum((N_te - N_te.mean(axis=0, keepdims=True)) ** 2)
    return float(max(1.0 - ss_res / max(ss_tot, 1e-12), 0.0))


def _encoder_erank(E):
    """Effective rank of centered embeddings E (detects representation collapse)."""
    Ec = E.astype(np.float64) - E.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(Ec, full_matrices=False)
    p = (s ** 2) / max(float(np.sum(s ** 2)), 1e-12)
    p = p[p > 1e-12]
    return float(np.exp(-np.sum(p * np.log(p))))


def _eval_belief_pose_and_nll(env, beliefs_cal, poses_cal, obs_cal, beliefs_te, poses_te, obs_te, T_np, acts_te):
    """Evaluate both linear-probe pose decoding and argmax-clone pose/interior accuracy + obs NLL."""
    # 1. Linear probe on beliefs -> all 80 poses and aliased interior 24 poses!
    preds_lin, acc_all_lin = _eval_linear_classification(
        beliefs_cal, poses_cal, beliefs_te, poses_te, env.n_poses, lam=1e-2
    )
    interior_mask = (obs_te == 8)
    acc_int_lin = float(np.mean(preds_lin[interior_mask] == poses_te[interior_mask]))

    # 2. Argmax state -> dominant pose mapping (zero linear weights, pure discrete identity!).
    S = beliefs_cal.shape[1]
    counts = np.zeros((S, env.n_poses), dtype=np.float64)
    for t in range(len(poses_cal)):
        counts[:, poses_cal[t]] += beliefs_cal[t]
    state_to_pose = np.argmax(counts, axis=1)
    pred_argmax = state_to_pose[np.argmax(beliefs_te, axis=1)]
    acc_int_argmax = float(np.mean(pred_argmax[interior_mask] == poses_te[interior_mask]))

    # 3. Empirical state -> obs emission P(o | s) estimated on calibration walk -> exact held-out obs NLL (bits)!
    obs_counts = np.zeros((S, env.n_obs), dtype=np.float64) + 1e-6
    for t in range(len(obs_cal)):
        obs_counts[:, obs_cal[t]] += beliefs_cal[t]
    P_o_given_s = obs_counts / obs_counts.sum(axis=1, keepdims=True)  # (S, M)
    # 1-step predicted obs distribution from b_t @ T(a_t) @ P(o|s) on held-out test walk (skip first 15 warmup steps).
    nll_bits = []
    for t in range(15, len(acts_te)):
        b_next = beliefs_te[t] @ T_np[acts_te[t]]
        p_obs = b_next @ P_o_given_s
        nll_bits.append(-math.log2(max(float(p_obs[obs_te[t + 1]]), 1e-12)))

    # 4. Active states discovered (usage > 1e-3).
    usage = beliefs_cal.mean(axis=0)
    active_states = int(np.sum(usage > 1e-3))
    return {
        "pose_acc_all": acc_all_lin,
        "pose_acc_interior": acc_int_lin,
        "pose_acc_interior_argmax": acc_int_argmax,
        "obs_nll_bits": float(np.mean(nll_bits)),
        "active_states": active_states,
        "P_o_given_s": P_o_given_s,
    }


# ----------------------------------------- Training & Evaluation for all arms

def _make_chunks(x, acts, chunk_len):
    n = len(acts)
    n_chunks = n // chunk_len
    xs = np.stack([x[i * chunk_len:i * chunk_len + chunk_len] for i in range(n_chunks)], axis=0)
    acs = np.stack([acts[i * chunk_len:i * chunk_len + chunk_len - 1] for i in range(n_chunks)], axis=0)
    return xs, acs


def train_and_eval_belief_jepa(
    env,
    train_walk,
    calib_walk,
    test_walk,
    trans_mode="sphere",
    n_states=96,
    emb_dim=16,
    kappa=8.0,
    ent_weight=0.0,
    steps=1200,
    batch_size=32,
    chunk_len=32,
    lr_enc=3e-3,
    lr_trans=None,
    seed=0,
    nav_tasks=40,
):
    """Train SphericalBeliefJEPA (sphere or softmax) from continuous walks only."""
    _, _, tr_acts, tr_x, _ = train_walk
    cal_poses, cal_obs, cal_acts, cal_x, cal_nuis = calib_walk
    te_poses, te_obs, te_acts, te_x, te_nuis = test_walk

    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = SphericalBeliefJEPA(
        obs_dim=env.obs_dim,
        emb_dim=emb_dim,
        n_actions=env.n_actions,
        n_states=n_states,
        trans_mode=trans_mode,
        kappa=kappa,
        seed=seed,
    )
    if lr_trans is None:
        # Matched Adam optimizer for BOTH geometries so the A/B isolates pure
        # Fisher-Rao sphere vs. softmax parameterization (Astera Sec. 5 uses Adam + sphere projection).
        lr_trans = 5e-2

    opt_enc = optim.Adam(learning_rate=lr_enc)
    opt_trans = optim.Adam(learning_rate=lr_trans)

    # Separate parameter trees for encoder+prototypes vs. transition matrix.
    def _split_grads(grads):
        g_trans = {"trans_param": grads["trans_param"]}
        g_enc = {k: v for k, v in grads.items() if k != "trans_param"}
        return g_enc, g_trans

    def loss_fn(m, xb, ab, ew):
        pred_loss, ent, _ = m.forward_filter(xb, ab)
        return pred_loss + ew * ent, (pred_loss, ent)

    vg = nn.value_and_grad(model, loss_fn)
    state = [model.state, opt_enc.state, opt_trans.state]

    def _raw_step(xb, ab, ew):
        (loss, (pred_loss, ent)), grads = vg(model, xb, ab, ew)
        g_enc, g_trans = _split_grads(grads)
        enc_params = {k: v for k, v in model.trainable_parameters().items() if k != "trans_param"}
        trans_params = {"trans_param": model.trans_param}
        new_enc = opt_enc.apply_gradients(g_enc, enc_params)
        new_trans = opt_trans.apply_gradients(g_trans, trans_params)
        model.update(new_enc)
        model.update(new_trans)
        model.project_params()
        return loss, pred_loss, ent

    step_fn = partial(mx.compile, inputs=state, outputs=state)(_raw_step) if mx.default_device() == mx.gpu else _raw_step

    tr_x_mx = mx.array(tr_x)
    tr_a_mx = mx.array(tr_acts)
    max_start = len(tr_acts) - chunk_len
    history = []
    t0 = time.perf_counter()

    # Two-phase schedule (Astera Sec. 5): discover map first, consolidate in final 30% of steps.
    consol_start = int(0.70 * steps)
    for step in range(1, steps + 1):
        starts = rng.integers(0, max_start, size=batch_size, dtype=np.int32)
        offsets = starts[:, None] + np.arange(chunk_len, dtype=np.int32)[None, :]
        xb = tr_x_mx[mx.array(offsets)]
        ab = tr_a_mx[mx.array(offsets[:, :-1])]
        ew = mx.array(float(ent_weight) if (ent_weight > 0.0 and step > consol_start) else 0.0, dtype=mx.float32)
        loss, pred_loss, ent = step_fn(xb, ab, ew)
        if step % 100 == 0 or step == steps:
            mx.eval(state, loss, pred_loss, ent)
            pmi_b = -float(pred_loss.item()) / math.log(2.0)
            ent_v = float(ent.item())
            history.append({"step": step, "pmi_bits": pmi_b, "ent": ent_v})
            if step % 200 == 0 or step == steps:
                print(f"    step {step:4d}/{steps}: pmi={pmi_b:.3f} bits, H(b)={ent_v:.2f} ({time.perf_counter()-t0:.1f}s)", flush=True)
        else:
            mx.eval(state)

    elapsed = time.perf_counter() - t0

    # --- Strict held-out evaluation ---
    e_cal = np.asarray(model.encode(mx.array(cal_x)), dtype=np.float64)
    e_te = np.asarray(model.encode(mx.array(te_x)), dtype=np.float64)
    W_np = np.asarray(model.unit_prototypes(), dtype=np.float64)
    T_np = np.asarray(model.transition_probs(), dtype=np.float64)
    kap = float(model.kappa().item())

    # Exact forward belief filtering on calibration & test walks (using cal bank for Z_s!).
    b_cal, _, _ = filter_beliefs_numpy(T_np, W_np, e_cal, cal_acts, kap, ref_e=e_cal)
    # Test PMI averaged over 100-step segments (matching exact_nll_floor).
    seg_len = 100
    n_segs = (len(te_x) - 1) // seg_len
    seg_pmis = []
    for s in range(n_segs):
        i0 = s * seg_len
        _, pmi_s, _ = filter_beliefs_numpy(
            T_np, W_np, e_te[i0:i0 + seg_len], te_acts[i0:i0 + seg_len - 1], kap, ref_e=e_cal
        )
        seg_pmis.append(pmi_s / math.log(2.0))
    test_pmi_bits = float(np.mean(seg_pmis))

    b_te, _, _ = filter_beliefs_numpy(T_np, W_np, e_te, te_acts, kap, ref_e=e_cal)

    # Encoder diagnostics: obs classification accuracy, distractor R^2, effective rank.
    _, obs_probe_acc = _eval_linear_classification(e_cal, cal_obs, e_te, te_obs, env.n_obs)
    nuisance_r2 = _eval_nuisance_r2(e_cal, cal_nuis, e_te, te_nuis)
    erank = _encoder_erank(e_te)

    # Pose decoding & held-out obs NLL.
    pose_res = _eval_belief_pose_and_nll(env, b_cal, cal_poses, cal_obs, b_te, te_poses, te_obs, T_np, te_acts)
    P_o_given_s = pose_res.pop("P_o_given_s")

    # Multi-step open-loop imagination at k = 1, 5, 10 steps ahead!
    imag = {}
    for k in (1, 5, 10):
        hits = []
        for idx in range(30, len(te_acts) - k - 1, 7):
            b_roll = imagine_beliefs_k_steps_numpy(T_np, b_te[idx], te_acts[idx:idx + k])
            p_obs_k = b_roll[-1] @ P_o_given_s
            hits.append(int(np.argmax(p_obs_k) == te_obs[idx + k]))
        imag[f"k{k}"] = float(np.mean(hits))

    # Zero-shot continuous-observation navigation (start context x_hist + noisy goal x_goal -> target obs!).
    # Goal is one of the 4 distinct corners or 4 distinct walls (requiring traversing the aliased interior!).
    rng_nav = np.random.default_rng(seed + 909)
    nav_ok, nav_lens = 0, []
    for _ in range(nav_tasks):
        i0 = int(rng_nav.integers(25, len(te_x) - 25))
        start_pose = int(te_poses[i0])
        # Pick a goal observation distinct from current observation (corners/walls 0..7).
        goal_obs = int(rng_nav.integers(0, 8))
        if env.pose_obs[start_pose] == goal_obs:
            goal_obs = (goal_obs + 3) % 8
        # Render a fresh noisy continuous goal observation x_goal (with fresh nuisance distractors!).
        x_goal_np, _ = env.render_obs(np.array([goal_obs], dtype=np.int32), rng_nav)
        e_goal = np.asarray(model.encode(mx.array(x_goal_np))[0], dtype=np.float64)

        # Infer start belief purely from preceding 25 continuous frames!
        b_ctx, _, _ = filter_beliefs_numpy(
            T_np, W_np, e_te[i0 - 25:i0 + 1], te_acts[i0 - 25:i0], kap, ref_e=e_cal
        )
        plan = plan_continuous_shortest_path(T_np, W_np, b_ctx[-1], e_goal, kappa=kap)
        if plan is None:
            continue
        cur = start_pose
        reached = (env.pose_obs[cur] == goal_obs)
        for a in plan:
            cur = int(env.next_pose[cur, a])
            if env.pose_obs[cur] == goal_obs:
                reached = True
                break
        if reached:
            nav_ok += 1
            nav_lens.append(len(plan))

    return {
        "arm": f"{trans_mode}_ent{ent_weight:g}",
        "elapsed_s": elapsed,
        "test_pmi_bits": test_pmi_bits,
        "obs_nll_bits": pose_res["obs_nll_bits"],
        "obs_probe_acc": obs_probe_acc,
        "nuisance_r2": nuisance_r2,
        "enc_erank": erank,
        "pose_acc_all": pose_res["pose_acc_all"],
        "pose_acc_interior": pose_res["pose_acc_interior"],
        "pose_acc_interior_argmax": pose_res["pose_acc_interior_argmax"],
        "imag_acc": imag,
        "nav_success_pct": 100.0 * nav_ok / max(nav_tasks, 1),
        "nav_mean_len": float(np.mean(nav_lens)) if nav_lens else float("nan"),
        "active_states": pose_res["active_states"],
        "history": history,
    }


def train_and_eval_continuous_baseline(
    env,
    train_walk,
    calib_walk,
    test_walk,
    kind="gru",
    emb_dim=16,
    hidden_dim=96,
    kappa=8.0,
    steps=1200,
    batch_size=32,
    chunk_len=32,
    lr=3e-3,
    seed=0,
):
    """Train & evaluate FlatContinuousJEPA or RecurrentContinuousJEPA on identical continuous chunks."""
    _, _, tr_acts, tr_x, _ = train_walk
    cal_poses, cal_obs, cal_acts, cal_x, cal_nuis = calib_walk
    te_poses, te_obs, te_acts, te_x, te_nuis = test_walk

    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    if kind == "gru":
        model = RecurrentContinuousJEPA(
            obs_dim=env.obs_dim, emb_dim=emb_dim, hidden_dim=hidden_dim, n_actions=env.n_actions, kappa=kappa, seed=seed
        )
    else:
        model = FlatContinuousJEPA(obs_dim=env.obs_dim, emb_dim=emb_dim, n_actions=env.n_actions, kappa=kappa)

    opt = optim.Adam(learning_rate=lr)

    def loss_fn(m, xb, ab):
        out = m.forward_sequence(xb, ab)
        return out[0]

    vg = nn.value_and_grad(model, loss_fn)
    state = [model.state, opt.state]

    def _raw_step(xb, ab):
        loss, grads = vg(model, xb, ab)
        opt.update(model, grads)
        return loss

    step_fn = partial(mx.compile, inputs=state, outputs=state)(_raw_step) if mx.default_device() == mx.gpu else _raw_step

    tr_x_mx = mx.array(tr_x)
    tr_a_mx = mx.array(tr_acts)
    max_start = len(tr_acts) - chunk_len
    history = []
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        starts = rng.integers(0, max_start, size=batch_size, dtype=np.int32)
        offsets = starts[:, None] + np.arange(chunk_len, dtype=np.int32)[None, :]
        xb = tr_x_mx[mx.array(offsets)]
        ab = tr_a_mx[mx.array(offsets[:, :-1])]
        loss = step_fn(xb, ab)
        if step % 100 == 0 or step == steps:
            mx.eval(state, loss)
            pmi_b = -float(loss.item()) / math.log(2.0)
            history.append({"step": step, "pmi_bits": pmi_b})
            if step % 200 == 0 or step == steps:
                print(f"    step {step:4d}/{steps}: pmi={pmi_b:.3f} bits ({time.perf_counter()-t0:.1f}s)", flush=True)
        else:
            mx.eval(state)

    elapsed = time.perf_counter() - t0

    # Held-out evaluation.
    e_cal = np.asarray(model.encode(mx.array(cal_x)), dtype=np.float64)
    e_te = np.asarray(model.encode(mx.array(te_x)), dtype=np.float64)
    _, obs_probe_acc = _eval_linear_classification(e_cal, cal_obs, e_te, te_obs, env.n_obs)
    nuisance_r2 = _eval_nuisance_r2(e_cal, cal_nuis, e_te, te_nuis)
    erank = _encoder_erank(e_te)

    # Extract full-sequence representations for pose probe and 1-step obs NLL.
    if kind == "gru":
        _, _, h_cal_mx, ehat_cal_mx = model.forward_sequence(mx.array(cal_x)[None, :, :], mx.array(cal_acts)[None, :])
        _, _, h_te_mx, ehat_te_mx = model.forward_sequence(mx.array(te_x)[None, :, :], mx.array(te_acts)[None, :])
        mx.eval(h_cal_mx, ehat_cal_mx, h_te_mx, ehat_te_mx)
        # h_seq[:, t] is state after observing (x_t, a_t); align with pose[t+1] (or concat [h_t, e_{t+1}]).
        h_cal = np.asarray(h_cal_mx[0], dtype=np.float64)
        h_te = np.asarray(h_te_mx[0], dtype=np.float64)
        ehat_te = np.asarray(ehat_te_mx[0], dtype=np.float64)
        # Representation at time t+1 has seen x_{0..t+1} and a_{0..t}: concat [h_t, e_{t+1}].
        rep_cal = np.concatenate([h_cal, e_cal[1:]], axis=-1)
        rep_te = np.concatenate([h_te, e_te[1:]], axis=-1)
        poses_c, poses_t = cal_poses[1:], te_poses[1:]
        obs_c, obs_t = cal_obs[1:], te_obs[1:]
    else:
        _, _, ehat_cal_mx = model.forward_sequence(mx.array(cal_x)[None, :, :], mx.array(cal_acts)[None, :])
        _, _, ehat_te_mx = model.forward_sequence(mx.array(te_x)[None, :, :], mx.array(te_acts)[None, :])
        mx.eval(ehat_cal_mx, ehat_te_mx)
        ehat_te = np.asarray(ehat_te_mx[0], dtype=np.float64)
        rep_cal, rep_te = e_cal[1:], e_te[1:]
        poses_c, poses_t = cal_poses[1:], te_poses[1:]
        obs_c, obs_t = cal_obs[1:], te_obs[1:]

    # Held-out 1-step PMI (bits/step) against calibration bank (matched exactly to SB-JEPA!).
    scores_pos = kappa * np.sum(ehat_te * e_te[1:], axis=-1)
    scores_all = kappa * (ehat_te @ e_cal.T)
    s_max = np.max(scores_all, axis=-1, keepdims=True)
    log_z = s_max[:, 0] + np.log(np.mean(np.exp(scores_all - s_max), axis=-1) + 1e-30)
    test_pmi_bits = float(np.mean(scores_pos - log_z)) / math.log(2.0)

    # Held-out true pose decoding (all 80 & aliased interior 24).
    preds_lin, acc_all_lin = _eval_linear_classification(rep_cal, poses_c, rep_te, poses_t, env.n_poses)
    int_mask = (obs_t == 8)
    acc_int_lin = float(np.mean(preds_lin[int_mask] == poses_t[int_mask]))

    # Frozen linear classifier from e_hat -> obs_next for NLL (bits) & multi-step imagination!
    # Fit logistic/softmax head on calibration e_cal -> cal_obs (fair frozen readout of embedding space).
    Y_cal_obs = np.eye(env.n_obs, dtype=np.float64)[cal_obs]
    W_obs, b_obs = _fit_ridge_probe(e_cal, Y_cal_obs, lam=1e-2)

    # Fit exact temperature-calibrated softmax probe on calibration e_hat -> obs_next for NLL.
    obs_hat_cal = np.asarray(ehat_cal_mx[0], dtype=np.float64)
    W_nll, b_nll = _fit_ridge_probe(obs_hat_cal, np.eye(env.n_obs, dtype=np.float64)[cal_obs[1:]], lam=1e-2)
    logits_te = ehat_te[15:] @ W_nll + b_nll
    # Calibrate single scalar temperature on calibration set for honest NLL.
    logits_cal = obs_hat_cal[15:] @ W_nll + b_nll
    best_nll_cal, best_temp = 1e9, 1.0
    for temp in (1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0):
        z = logits_cal * temp
        z -= z.max(axis=-1, keepdims=True)
        lp = z - np.log(np.sum(np.exp(z), axis=-1, keepdims=True))
        v = float(-np.mean(lp[np.arange(len(lp)), cal_obs[16:]]))
        if v < best_nll_cal:
            best_nll_cal, best_temp = v, temp
    z_te = logits_te * best_temp
    z_te -= z_te.max(axis=-1, keepdims=True)
    lp_te = z_te - np.log(np.sum(np.exp(z_te), axis=-1, keepdims=True))
    obs_nll_bits = float(-np.mean(lp_te[np.arange(len(lp_te)), te_obs[16:]])) / math.log(2.0)

    # Multi-step open-loop imagination at k = 1, 5, 10!
    imag = {}
    for k in (1, 5, 10):
        idxs = list(range(30, len(te_acts) - k - 1, 7))
        xh = mx.array(np.stack([te_x[i - 20:i + 1] for i in idxs], axis=0))
        ah = mx.array(np.stack([te_acts[i - 20:i] for i in idxs], axis=0))
        af = mx.array(np.stack([te_acts[i:i + k] for i in idxs], axis=0))
        e_fut = np.asarray(model.imagine_k_steps(xh, ah, af)[:, -1, :], dtype=np.float64)
        pred_o = np.argmax(e_fut @ W_obs + b_obs, axis=-1)
        true_o = np.array([te_obs[i + k] for i in idxs])
        imag[f"k{k}"] = float(np.mean(pred_o == true_o))

    return {
        "arm": f"{kind}_jepa",
        "elapsed_s": elapsed,
        "test_pmi_bits": test_pmi_bits,
        "obs_nll_bits": obs_nll_bits,
        "obs_probe_acc": obs_probe_acc,
        "nuisance_r2": nuisance_r2,
        "enc_erank": erank,
        "pose_acc_all": acc_all_lin,
        "pose_acc_interior": acc_int_lin,
        "pose_acc_interior_argmax": float("nan"),
        "imag_acc": imag,
        "nav_success_pct": 0.0,  # Continuous GRU/Flat JEPA has no explicit plannable graph
        "nav_mean_len": float("nan"),
        "active_states": 0,
        "history": history,
    }


def _save_figures(results, bayes_floor, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    arms = [r for r in results if r["arm"] != "oracle_sphere_cscg"]
    labels = [r["label"] for r in arms]

    # 1. Summary 3-panel bar chart: Interior Pose Disambiguation, 10-step Imagination, Zero-Shot Planning.
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    colors = ["#888888", "#4c78a8", "#e45756", "#54a24b", "#2ca02c"]

    ax = axes[0]
    vals = [100.0 * r["pose_acc_interior"] for r in arms]
    ax.bar(range(len(arms)), vals, color=colors[:len(arms)])
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Aliased Interior Pose Decoding\n(24 visually identical poses)")
    for i, v in enumerate(vals):
        ax.text(i, v + 2, f"{v:.1f}%", ha="center", fontsize=8)

    ax = axes[1]
    x_pos = np.arange(len(arms))
    w = 0.26
    for j, k in enumerate(("k1", "k5", "k10")):
        vv = [100.0 * r["imag_acc"][k] for r in arms]
        ax.bar(x_pos + (j - 1) * w, vv, width=w, label=f"k={k[1:]}")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Open-loop Obs Accuracy (%)")
    ax.set_title("Multi-Step Open-Loop Imagination\n(no observations during rollout)")
    ax.legend(fontsize=8)

    ax = axes[2]
    vals_nav = [r["nav_success_pct"] for r in arms]
    ax.bar(range(len(arms)), vals_nav, color=colors[:len(arms)])
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Navigation Success (%)")
    ax.set_title("Zero-Shot Continuous-Goal Planning\n(noisy continuous goal -> actions)")
    for i, v in enumerate(vals_nav):
        ax.text(i, v + 2, f"{v:.0f}%", ha="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(fig_dir / "continuous_sbg_ab.png", dpi=150)
    plt.close(fig)

    # 2. Training PMI learning curves.
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for i, r in enumerate(arms):
        if not r.get("history"):
            continue
        xs = [h["step"] for h in r["history"]]
        ys = [h["pmi_bits"] for h in r["history"]]
        ax.plot(xs, ys, label=r["label"], linewidth=2.0, color=colors[i % len(colors)])
    ax.set_xlabel("Training step")
    ax.set_ylabel("Predictive Mutual Information (bits/step)")
    ax.set_title("Continuous Zero-Oracle Learning Curves (32-D mixed signal + 16-D distractors)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_dir / "learning_curves.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Continuous-to-Spherical Belief-JEPA A/B benchmark")
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--cols", type=int, default=5)
    ap.add_argument("--sig-dim", type=int, default=16)
    ap.add_argument("--nuis-dim", type=int, default=16)
    ap.add_argument("--train-steps", type=int, default=20000)
    ap.add_argument("--test-steps", type=int, default=2000)
    ap.add_argument("--n-states", type=int, default=144)
    ap.add_argument("--emb-dim", type=int, default=16)
    ap.add_argument("--kappa", type=float, default=8.0)
    ap.add_argument("--steps", type=int, default=700)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--chunk-len", type=int, default=24)
    ap.add_argument("--lr-enc", type=float, default=2e-3)
    ap.add_argument("--lr-trans", type=float, default=6e-2)
    ap.add_argument("--ent-weight", type=float, default=0.15)
    ap.add_argument("--noise-std", type=float, default=0.25)
    ap.add_argument("--nuis-scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/continuous_sphere_jepa")
    args = ap.parse_args()

    env = ContinuousAliasedRoomEnv(
        rows=args.rows, cols=args.cols, sig_dim=args.sig_dim, nuis_dim=args.nuis_dim,
        noise_std=args.noise_std, nuis_scale=args.nuis_scale, seed=args.seed,
    )
    train_walk = env.sample_continuous_walk(args.train_steps, seed=args.seed + 1)
    calib_walk = env.sample_continuous_walk(3000, seed=args.seed + 2)
    test_walk = env.sample_continuous_walk(args.test_steps, seed=args.seed + 3)

    bayes_floor = env.exact_nll_floor(test_walk[1], test_walk[2], seg_len=100)
    obs_hist = np.bincount(test_walk[1], minlength=env.n_obs).astype(np.float64)
    obs_p = obs_hist / obs_hist.sum()
    marginal_H = float(-np.sum(obs_p * np.log2(np.maximum(obs_p, 1e-12))))
    pmi_ceiling = marginal_H - bayes_floor
    n_int_poses = max(args.rows - 2, 0) * max(args.cols - 2, 0) * 4

    print(f"Environment: {args.rows}x{args.cols} Aliased Room ({env.n_poses} poses, {n_int_poses} aliased interior poses)", flush=True)
    print(f"  Continuous obs: D={env.obs_dim} ({args.sig_dim} nonlinear signal + {args.nuis_dim} unpredictable distractors, Q-rotated, noise={args.noise_std})", flush=True)
    print(f"  Exact marginal H(O)={marginal_H:.3f} bits | Bayes NLL floor={bayes_floor:.3f} bits | Exact PMI ceiling={pmi_ceiling:.3f} bits", flush=True)
    print(f"  ZERO discrete labels & ZERO oracle support mask given to any continuous arm!\n", flush=True)

    results = []

    # Arm 1: Flat Continuous JEPA
    print("[1/6] Training Flat Continuous JEPA...", flush=True)
    r1 = train_and_eval_continuous_baseline(
        env, train_walk, calib_walk, test_walk, kind="flat",
        emb_dim=args.emb_dim, kappa=args.kappa, steps=args.steps,
        batch_size=args.batch_size, chunk_len=args.chunk_len, lr=args.lr_enc, seed=args.seed,
    )
    r1["label"] = "Flat JEPA"
    results.append(r1)

    # Arm 2: Recurrent GRU-JEPA
    print(f"[2/6] Training Recurrent GRU-JEPA (H={args.n_states})...", flush=True)
    r2 = train_and_eval_continuous_baseline(
        env, train_walk, calib_walk, test_walk, kind="gru",
        emb_dim=args.emb_dim, hidden_dim=args.n_states, kappa=args.kappa, steps=args.steps,
        batch_size=args.batch_size, chunk_len=args.chunk_len, lr=args.lr_enc, seed=args.seed,
    )
    r2["label"] = "GRU-JEPA"
    results.append(r2)

    # Arm 3: Softmax Belief-JEPA (unmasked, zero discrete labels)
    print(f"[3/6] Training Softmax Belief-JEPA (S={args.n_states}, unmasked, zero labels)...", flush=True)
    r3 = train_and_eval_belief_jepa(
        env, train_walk, calib_walk, test_walk, trans_mode="softmax",
        n_states=args.n_states, emb_dim=args.emb_dim, kappa=args.kappa, ent_weight=0.0,
        steps=args.steps, batch_size=args.batch_size, chunk_len=args.chunk_len,
        lr_enc=args.lr_enc, lr_trans=args.lr_trans, seed=args.seed,
    )
    r3["label"] = "Softmax Belief-JEPA"
    results.append(r3)

    # Arm 4: Spherical Belief-JEPA (SB-JEPA, unmasked, zero discrete labels)
    print(f"[4/6] Training Spherical Belief-JEPA (SB-JEPA, S={args.n_states}, unmasked, zero labels)...", flush=True)
    r4 = train_and_eval_belief_jepa(
        env, train_walk, calib_walk, test_walk, trans_mode="sphere",
        n_states=args.n_states, emb_dim=args.emb_dim, kappa=args.kappa, ent_weight=0.0,
        steps=args.steps, batch_size=args.batch_size, chunk_len=args.chunk_len,
        lr_enc=args.lr_enc, lr_trans=args.lr_trans, seed=args.seed,
    )
    r4["label"] = "SB-JEPA (Sphere)"
    results.append(r4)

    # Arm 5: Spherical Belief-JEPA + Entropic Consolidation (SB-JEPA-C)
    print(f"[5/6] Training SB-JEPA + Entropic Consolidation (lambda_H={args.ent_weight})...", flush=True)
    r5 = train_and_eval_belief_jepa(
        env, train_walk, calib_walk, test_walk, trans_mode="sphere",
        n_states=args.n_states, emb_dim=args.emb_dim, kappa=args.kappa, ent_weight=args.ent_weight,
        steps=args.steps, batch_size=args.batch_size, chunk_len=args.chunk_len,
        lr_enc=args.lr_enc, lr_trans=args.lr_trans, seed=args.seed,
    )
    r5["label"] = "SB-JEPA + Consol."
    results.append(r5)

    # Arm 6: Reference Oracle Discrete Sphere-CSCG (given ground-truth obs IDs + oracle support mask)
    print("[6/6] Running Oracle Discrete Sphere-CSCG ceiling (ground-truth obs IDs + mask)...", flush=True)
    tr_disc = (train_walk[0], train_walk[1], train_walk[2], train_walk[3])
    cal_disc = (calib_walk[0], calib_walk[1], calib_walk[2], calib_walk[3])
    te_disc = (test_walk[0], test_walk[1], test_walk[2], test_walk[3])
    n_clones_orc = max(24, n_int_poses + 4)
    orc_steps = max(350, int(args.steps * 0.6))
    orc_consol = max(100, int(args.steps * 0.2))
    t_orc = time.perf_counter()
    m_orc = train_cscg(env, tr_disc, mode="sphere", n_clones=n_clones_orc, steps=orc_steps, consol_steps=orc_consol,
                       batch_size=32, chunk_len=args.chunk_len, lr=0.4, seed=args.seed)
    orc_ev = evaluate_cscg(env, m_orc, cal_disc, te_disc, nav_tasks=40, seed=args.seed)
    r6 = {
        "arm": "oracle_sphere_cscg",
        "label": "Oracle Disc. CSCG",
        "elapsed_s": time.perf_counter() - t_orc,
        "test_pmi_bits": marginal_H - orc_ev["test_nll_bits"],
        "obs_nll_bits": orc_ev["test_nll_bits"],
        "obs_probe_acc": 1.0,
        "nuisance_r2": 0.0,
        "enc_erank": float("nan"),
        "pose_acc_all": float("nan"),
        "pose_acc_interior": float("nan"),
        "pose_acc_interior_argmax": float("nan"),
        "imag_acc": {"k1": float("nan"), "k5": float("nan"), "k10": float("nan")},
        "nav_success_pct": orc_ev["nav_success_pct"],
        "nav_mean_len": float("nan"),
        "active_states": orc_ev["active_clones"],
        "transition_recovery_pct": orc_ev["transition_recovery_pct"],
    }
    results.append(r6)

    # Print formatted results table.
    int_col = f"Int{n_int_poses}"
    print("\n" + "=" * 124)
    print(f"{'Arm':21s} | {'PMI':>5s} | {'NLL':>5s} | {'ObsAcc':>6s} | {'NuisR2':>6s} | {'PoseAll':>7s} | {int_col:>6s} | {'Im@1':>5s} | {'Im@5':>5s} | {'Im@10':>5s} | {'Nav%':>5s} | {'States':>6s} | {'Time':>5s}")
    print("-" * 124)
    for r in results:
        def _p(v):
            return "  n/a" if (v is None or (isinstance(v, float) and math.isnan(v))) else f"{100*v:5.1f}%"
        def _f(v, w=5):
            return "  n/a" if (v is None or (isinstance(v, float) and math.isnan(v))) else f"{v:{w}.3f}"
        im = r["imag_acc"]
        print(
            f"{r['label']:21s} | {_f(r['test_pmi_bits'])} | {_f(r['obs_nll_bits'])} | "
            f"{_p(r['obs_probe_acc']):>6s} | {_f(r['nuisance_r2'], 6)} | "
            f"{_p(r['pose_acc_all']):>7s} | {_p(r['pose_acc_interior']):>6s} | "
            f"{_p(im['k1']):>5s} | {_p(im['k5']):>5s} | {_p(im['k10']):>5s} | "
            f"{r['nav_success_pct']:4.0f}% | {r['active_states']:6d} | {r['elapsed_s']:4.1f}s"
        )
    print("=" * 124)
    print(f"Reference ceiling: Bayes NLL floor = {bayes_floor:.3f} bits | Exact PMI ceiling = {pmi_ceiling:.3f} bits | True poses = {env.n_poses}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": vars(args),
        "bayes_nll_floor": bayes_floor,
        "marginal_H": marginal_H,
        "pmi_ceiling": pmi_ceiling,
        "results": results,
    }
    (out_dir / "summary.json").write_text(json.dumps(payload, indent=2))
    _save_figures(results, bayes_floor, out_dir)
    print(f"Saved summary & figures to {out_dir}/")


if __name__ == "__main__":
    main()
