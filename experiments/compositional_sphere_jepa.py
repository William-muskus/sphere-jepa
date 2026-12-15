"""Compositional 768-State Continuous Aliased World A/B Benchmark (FSB-JEPA).

Tests whether Factored / Compositional Spherical Belief-JEPA breaks the O(S^2)
flat-state wall AND learns coupled cross-factor causal dynamics purely from
noisy, nonlinearly mixed continuous observations (zero discrete labels, zero
factor boundaries, zero oracle masks):

  World (768 true joint states):
    - Aliased 3x4 egocentric room (48 poses; all 8 interior poses look identical;
      9 visual room appearance clusters).
    - Coupled Switch 1 (2 states): flips ONLY when agent steps forward from
      specific aliased interior pose p_sw1 (causal pose -> switch interaction!).
    - Coupled Switch 2 (2 states): flips ONLY when agent turns right at a
      different pose p_sw2 (second distinct causal pose -> switch interaction!).
    - Cyclic Beacon (4 states): advances +1 mod 4 on forward, +0 on turns.
    Total joint states = 48 * 2 * 2 * 4 = 768 (144 distinct joint obs clusters).

  Continuous observation x_t in R^{48}:
    - 24-D nonlinear signal (12-D room + 4-D sw1 + 4-D sw2 + 4-D beacon)
    - 24-D unpredictable IID nuisance distractors (equal variance!)
    - Rotated across ALL 48 coordinates by random orthogonal Q in O(48) + noise.

Arms (all see ONLY raw 48-D x_t and discrete action a_t):
  1. Flat Continuous JEPA             (single-frame encoder + predictor)
  2. Recurrent GRU-JEPA (H=128)       (strong continuous recurrent baseline)
  3. Flat Single-Sphere SB-JEPA (S=96)(hits O(S^2) capacity wall vs 768 states!)
  4. Factored Softmax (K=3,S=32,R=4)  (coupled, softmax transitions & gates)
  5. Uncoupled FSB-JEPA (K=3,S=32,R=1)(sphere, no cross-factor coupling)
  6. Coupled FSB-JEPA (K=3,S=32,R=4)  (OUR FULL ARCHITECTURE: 32^3 = 32,768 cap!)

Run:
    python -u experiments/compositional_sphere_jepa.py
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

from experiments.continuous_sphere_jepa import _eval_linear_classification, _eval_nuisance_r2, _fit_ridge_probe
from experiments.jepa_sphere_cscg import AliasedRoomEnv
from factored_spherical_jepa import FactoredSphericalBeliefJEPA
from spherical_jepa import (
    FlatContinuousJEPA,
    RecurrentContinuousJEPA,
    SphericalBeliefJEPA,
    filter_beliefs_numpy,
    imagine_beliefs_k_steps_numpy,
)


# ---------------------------- 768-state Compositional Aliased World

class CompositionalAliasedWorld:
    """3x4 aliased room (48 poses) x Sw1 (2) x Sw2 (2) x Beacon (4) = 768 joint states."""

    def __init__(self, rows=3, cols=4, noise_std=0.20, nuis_scale=1.0, seed=0):
        self.room = AliasedRoomEnv(rows=rows, cols=cols, obs_dim=12, noise_std=0.0, seed=seed)
        self.n_poses = self.room.n_poses  # 48
        self.n_room_obs = self.room.n_obs  # 9
        self.n_actions = 3
        self.n_sw1 = 2
        self.n_sw2 = 2
        self.n_beacon = 4
        self.n_joint_states = self.n_poses * self.n_sw1 * self.n_sw2 * self.n_beacon  # 768

        # Coupled causal triggers (~20-25% flip rate/step so uncoupled models drop to ~50% at k=10!):
        #   - Sw1 toggles on forward (a==2) from left half of room (cols 0..1, incl. aliased interior (1,1)).
        #   - Sw2 toggles on turns (a in {0,1}) from top row (row==0) or aliased interior tile (1,2).
        # Because aliased interior tiles (1,1) and (1,2) look IDENTICAL visually, predicting
        # Sw1/Sw2 requires BOTH interior pose disambiguation AND cross-factor causal coupling!
        self.sw1_poses = {
            self.room._encode(r, c, h)
            for r in range(rows) for c in range(cols // 2) for h in range(4)
        }
        self.sw2_poses = {
            self.room._encode(0, c, h) for c in range(cols) for h in range(4)
        } | {
            self.room._encode(1, cols - 2, h) for h in range(4)
        }

        self.sig_dim = 24  # 12 room + 4 sw1 + 4 sw2 + 4 beacon
        self.nuis_dim = 24
        self.obs_dim = self.sig_dim + self.nuis_dim  # 48
        self.noise_std = float(noise_std)
        self.nuis_scale = float(nuis_scale)

        rng = np.random.default_rng(seed + 2025)
        # Nonlinear visual prototypes per factor (each normalized to unit std).
        self.room_proto = self._make_proto(rng, self.n_room_obs, 12)
        self.sw1_proto = self._make_proto(rng, self.n_sw1, 4)
        self.sw2_proto = self._make_proto(rng, self.n_sw2, 4)
        self.beacon_proto = self._make_proto(rng, self.n_beacon, 4)

        # Single random orthogonal matrix Q in O(48) mixing ALL 4 factors + 24-D distractors!
        G = rng.normal(size=(self.obs_dim, self.obs_dim)).astype(np.float64)
        Q, R = np.linalg.qr(G)
        Q *= np.sign(np.diag(R))[None, :]
        self.mix_Q = Q.astype(np.float32)

    @staticmethod
    def _make_proto(rng, n_vals, dim):
        raw = rng.normal(scale=1.2, size=(n_vals, dim)).astype(np.float32)
        W = rng.normal(scale=1.0 / math.sqrt(dim), size=(dim, 2 * dim)).astype(np.float32)
        W2 = rng.normal(scale=1.0 / math.sqrt(2 * dim), size=(2 * dim, dim)).astype(np.float32)
        feat = np.tanh(raw @ W) @ W2
        # Center across states before normalizing so constant DC offsets never
        # collapse state-to-state separation (especially on binary switches).
        feat = feat - feat.mean(axis=0, keepdims=True)
        feat = feat / (np.std(feat) + 1e-6)
        return feat.astype(np.float32)

    def sample_walk(self, n_steps, seed=0):
        rng = np.random.default_rng(seed)
        poses = np.empty(n_steps, dtype=np.int32)
        room_obs = np.empty(n_steps, dtype=np.int32)
        sw1 = np.empty(n_steps, dtype=np.int32)
        sw2 = np.empty(n_steps, dtype=np.int32)
        beacon = np.empty(n_steps, dtype=np.int32)
        acts = np.empty(n_steps - 1, dtype=np.int32)

        p = int(rng.integers(0, self.n_poses))
        s1 = int(rng.integers(0, self.n_sw1))
        s2 = int(rng.integers(0, self.n_sw2))
        bc = int(rng.integers(0, self.n_beacon))
        act_probs = np.array([0.25, 0.25, 0.50])

        for t in range(n_steps):
            poses[t] = p
            room_obs[t] = self.room.pose_obs[p]
            sw1[t] = s1
            sw2[t] = s2
            beacon[t] = bc
            if t < n_steps - 1:
                a = int(rng.choice(3, p=act_probs))
                acts[t] = a
                # Coupled causal transitions!
                if a == 2 and p in self.sw1_poses:
                    s1 = 1 - s1
                if a in (0, 1) and p in self.sw2_poses:
                    s2 = 1 - s2
                if a == 2:
                    bc = (bc + 1) % self.n_beacon
                p = int(self.room.next_pose[p, a])

        sig = np.concatenate([
            self.room_proto[room_obs],
            self.sw1_proto[sw1],
            self.sw2_proto[sw2],
            self.beacon_proto[beacon],
        ], axis=-1)  # (n_steps, 24)
        nuis = rng.normal(scale=self.nuis_scale, size=(n_steps, self.nuis_dim)).astype(np.float32)
        z = np.concatenate([sig, nuis], axis=-1)
        x = z @ self.mix_Q.T + rng.normal(scale=self.noise_std, size=(n_steps, self.obs_dim)).astype(np.float32)
        return {
            "poses": poses,
            "room_obs": room_obs,
            "sw1": sw1,
            "sw2": sw2,
            "beacon": beacon,
            "acts": acts,
            "x": x.astype(np.float32),
            "nuis": nuis,
        }


# ----------------------------------------- Evaluation helpers

def _fit_factor_readouts(rep_cal, cal_data, env):
    """Fit frozen linear classifiers from latent representation -> (room_obs, sw1, sw2, beacon, pose)."""
    readouts = {}
    for key, n_cls in (
        ("room_obs", env.n_room_obs),
        ("sw1", env.n_sw1),
        ("sw2", env.n_sw2),
        ("beacon", env.n_beacon),
        ("poses", env.n_poses),
    ):
        Y = np.eye(n_cls, dtype=np.float64)[cal_data[key]]
        W, b = _fit_ridge_probe(rep_cal.astype(np.float64), Y, lam=1e-2)
        readouts[key] = (W, b)
    return readouts


def _predict_readout(rep, readout):
    W, b = readout
    return np.argmax(rep.astype(np.float64) @ W + b, axis=-1)


def _eval_rep_metrics(rep_cal, rep_te, cal_data, te_data, env, offset=0):
    """Evaluate per-factor & joint decoding on held-out test walk."""
    cal_slice = {k: cal_data[k][offset:] for k in ("poses", "room_obs", "sw1", "sw2", "beacon")}
    te_slice = {k: te_data[k][offset:] for k in ("poses", "room_obs", "sw1", "sw2", "beacon")}
    readouts = _fit_factor_readouts(rep_cal, cal_slice, env)

    preds = {k: _predict_readout(rep_te, readouts[k]) for k in readouts}
    int_mask = (te_slice["room_obs"] == 8)
    joint_obs_ok = (
        (preds["room_obs"] == te_slice["room_obs"])
        & (preds["sw1"] == te_slice["sw1"])
        & (preds["sw2"] == te_slice["sw2"])
        & (preds["beacon"] == te_slice["beacon"])
    )
    joint_state_ok = (preds["poses"] == te_slice["poses"]) & joint_obs_ok
    return readouts, {
        "pose_acc_all": float(np.mean(preds["poses"] == te_slice["poses"])),
        "pose_acc_int": float(np.mean(preds["poses"][int_mask] == te_slice["poses"][int_mask])),
        "sw1_acc": float(np.mean(preds["sw1"] == te_slice["sw1"])),
        "sw2_acc": float(np.mean(preds["sw2"] == te_slice["sw2"])),
        "beacon_acc": float(np.mean(preds["beacon"] == te_slice["beacon"])),
        "joint_obs_acc": float(np.mean(joint_obs_ok)),
        "joint_state_acc": float(np.mean(joint_state_ok)),
    }


def _factor_specialization(b_cal, b_te, cal_data, te_data, env):
    """Per-factor linear decoding accuracy matrix (K factors x 4 true world variables)."""
    K = b_cal.shape[1]
    spec = {}
    for k in range(K):
        row = {}
        for var, n_cls in (("poses", env.n_poses), ("sw1", env.n_sw1), ("sw2", env.n_sw2), ("beacon", env.n_beacon)):
            _, acc = _eval_linear_classification(b_cal[:, k, :], cal_data[var], b_te[:, k, :], te_data[var], n_cls)
            row[var] = round(acc, 3)
        spec[f"factor_{k}"] = row
    return spec


# ----------------------------------------- Arm runners

def run_factored_arm(
    env, tr, cal, te, trans_mode="sphere", n_factors=5, n_states=64, factor_dim=8,
    n_modes=4, kappa=6.0, ent_weight=0.10, indep_weight=0.0, gate_sparsity=0.05,
    rollout_steps=0, steps=1200, batch_size=32, chunk_len=24, lr_enc=2e-3, lr_trans=5e-2, lr_gate=1e-2, seed=0,
):
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = FactoredSphericalBeliefJEPA(
        obs_dim=env.obs_dim, n_factors=n_factors, n_states=n_states, factor_dim=factor_dim,
        n_actions=env.n_actions, n_modes=n_modes, trans_mode=trans_mode, kappa=kappa, seed=seed,
    )
    opt_enc = optim.Adam(learning_rate=lr_enc)
    opt_trans = optim.Adam(learning_rate=lr_trans)
    has_gates = (n_modes > 1 and n_factors > 1)
    opt_gate = optim.Adam(learning_rate=lr_gate) if has_gates else None
    gate_keys = {"gate_w1", "gate_b1", "gate_w2", "gate_b2"}
    indep_w = float(indep_weight)
    gsp_w = float(gate_sparsity) if has_gates else 0.0
    roll_h = int(rollout_steps)

    def loss_fn(m, xb, ab, ew):
        nce, ent, e_ch, g_act = m.forward_filter(xb, ab, return_gate_activity=True, rollout_steps=roll_h)
        cov = m.cross_factor_cov_loss(e_ch) if indep_w > 0.0 else mx.array(0.0, dtype=mx.float32)
        g_pen = mx.mean(g_act) if gsp_w > 0.0 else mx.array(0.0, dtype=mx.float32)
        return nce + ew * ent + indep_w * cov + gsp_w * g_pen, (nce, ent)

    vg = nn.value_and_grad(model, loss_fn)
    state = [model.state, opt_enc.state, opt_trans.state] + ([opt_gate.state] if has_gates else [])

    def _raw_step(xb, ab, ew):
        (loss, (nce, ent)), grads = vg(model, xb, ab, ew)
        all_params = model.trainable_parameters()
        g_trans = {"trans_param": grads["trans_param"]}
        trans_params = {"trans_param": all_params["trans_param"]}
        if has_gates:
            g_gate = {k: grads[k] for k in gate_keys if k in grads}
            gate_params = {k: all_params[k] for k in gate_keys if k in all_params}
            g_enc = {k: v for k, v in grads.items() if k != "trans_param" and k not in gate_keys}
            enc_params = {k: v for k, v in all_params.items() if k != "trans_param" and k not in gate_keys}
            model.update(opt_gate.apply_gradients(g_gate, gate_params))
        else:
            g_enc = {k: v for k, v in grads.items() if k != "trans_param"}
            enc_params = {k: v for k, v in all_params.items() if k != "trans_param"}
        model.update(opt_enc.apply_gradients(g_enc, enc_params))
        model.update(opt_trans.apply_gradients(g_trans, trans_params))
        model.project_params()
        return loss, nce, ent

    step_fn = partial(mx.compile, inputs=state, outputs=state)(_raw_step) if mx.default_device() == mx.gpu else _raw_step

    tr_x_mx = mx.array(tr["x"])
    tr_a_mx = mx.array(tr["acts"])
    max_start = len(tr["acts"]) - chunk_len
    consol_start = int(0.75 * steps)
    history = []
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        starts = rng.integers(0, max_start, size=batch_size, dtype=np.int32)
        offsets = starts[:, None] + np.arange(chunk_len, dtype=np.int32)[None, :]
        xb = tr_x_mx[mx.array(offsets)]
        ab = tr_a_mx[mx.array(offsets[:, :-1])]
        ew = mx.array(float(ent_weight) if (ent_weight > 0.0 and step > consol_start) else 0.0, dtype=mx.float32)
        loss, nce, ent = step_fn(xb, ab, ew)
        if step % 150 == 0 or step == steps:
            mx.eval(state, loss, nce, ent)
            pmi_b = -float(nce.item()) / math.log(2.0)
            history.append({"step": step, "pmi_bits": pmi_b, "ent": float(ent.item())})
            print(f"    step {step:4d}/{steps}: joint_pmi={pmi_b:.3f} bits, H={float(ent.item()):.2f} ({time.perf_counter()-t0:.1f}s)", flush=True)
        else:
            mx.eval(state)

    elapsed = time.perf_counter() - t0

    # Full-walk belief filtering in MLX (single sequence B=1, using cal_e bank for Z_s).
    e_cal_mx = model.encode(mx.array(cal["x"]))
    e_te_mx = model.encode(mx.array(te["x"]))
    _, _, _, b_cal_mx = model.forward_filter(mx.array(cal["x"])[None], mx.array(cal["acts"])[None], ref_e=e_cal_mx, return_beliefs=True)
    nce_te, _, _, b_te_mx, gate_act_mx = model.forward_filter(
        mx.array(te["x"])[None], mx.array(te["acts"])[None], ref_e=e_cal_mx,
        return_beliefs=True, return_gate_activity=True,
    )
    mx.eval(e_cal_mx, e_te_mx, b_cal_mx, b_te_mx, nce_te, gate_act_mx)
    gate_act = [round(float(v), 3) for v in np.asarray(gate_act_mx, dtype=np.float64)]

    b_cal = np.asarray(b_cal_mx[0], dtype=np.float64)  # (N_cal, K, S)
    b_te = np.asarray(b_te_mx[0], dtype=np.float64)    # (N_te, K, S)
    rep_cal = b_cal.reshape(len(b_cal), -1)
    rep_te = b_te.reshape(len(b_te), -1)

    readouts, dec = _eval_rep_metrics(rep_cal, rep_te, cal, te, env, offset=0)
    spec = _factor_specialization(b_cal, b_te, cal, te, env)

    e_cal_flat = np.asarray(e_cal_mx, dtype=np.float64).reshape(len(cal["x"]), -1)
    e_te_flat = np.asarray(e_te_mx, dtype=np.float64).reshape(len(te["x"]), -1)
    nuisance_r2 = _eval_nuisance_r2(e_cal_flat, cal["nuis"], e_te_flat, te["nuis"])

    # Multi-step open-loop imagination at k = 1, 5, 10 (joint obs + per-factor switches!).
    imag = {}
    idxs = list(range(30, len(te["acts"]) - 12, 7))
    b_starts = mx.array(b_te[idxs].astype(np.float32))  # (M, K, S)
    a_fut10 = mx.array(np.stack([te["acts"][i:i + 10] for i in idxs], axis=0))
    b_roll = model.imagine_k_steps(b_starts, a_fut10)  # (M, 10, K, S)
    mx.eval(b_roll)
    b_roll_np = np.asarray(b_roll, dtype=np.float64)

    for k in (1, 5, 10):
        rep_k = b_roll_np[:, k - 1].reshape(len(idxs), -1)
        p_room = _predict_readout(rep_k, readouts["room_obs"])
        p_s1 = _predict_readout(rep_k, readouts["sw1"])
        p_s2 = _predict_readout(rep_k, readouts["sw2"])
        p_bc = _predict_readout(rep_k, readouts["beacon"])
        t_room = np.array([te["room_obs"][i + k] for i in idxs])
        t_s1 = np.array([te["sw1"][i + k] for i in idxs])
        t_s2 = np.array([te["sw2"][i + k] for i in idxs])
        t_bc = np.array([te["beacon"][i + k] for i in idxs])
        imag[f"joint_k{k}"] = float(np.mean((p_room == t_room) & (p_s1 == t_s1) & (p_s2 == t_s2) & (p_bc == t_bc)))
        if k == 10:
            imag["room_k10"] = float(np.mean(p_room == t_room))
            imag["sw1_k10"] = float(np.mean(p_s1 == t_s1))
            imag["sw2_k10"] = float(np.mean(p_s2 == t_s2))
            imag["beacon_k10"] = float(np.mean(p_bc == t_bc))

    active_per_factor = [int(np.sum(b_cal[:, fk].mean(axis=0) > 1e-3)) for fk in range(n_factors)]
    return {
        "elapsed_s": elapsed,
        "test_pmi_bits": -float(nce_te.item()) / math.log(2.0),
        "nuisance_r2": nuisance_r2,
        **dec,
        "imag": imag,
        "active_states": sum(active_per_factor),
        "active_per_factor": active_per_factor,
        "gate_activity_per_factor": gate_act,
        "specialization": spec,
        "history": history,
    }


def run_flat_sphere_arm(env, tr, cal, te, n_states=96, emb_dim=24, kappa=8.0, steps=650,
                        batch_size=32, chunk_len=24, lr_enc=2e-3, lr_trans=5e-2, seed=0):
    """Single-sphere SB-JEPA baseline (hits O(S^2) capacity wall on 768 joint states!)."""
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = SphericalBeliefJEPA(
        obs_dim=env.obs_dim, emb_dim=emb_dim, n_actions=env.n_actions,
        n_states=n_states, trans_mode="sphere", kappa=kappa, seed=seed,
    )
    opt_enc = optim.Adam(learning_rate=lr_enc)
    opt_trans = optim.Adam(learning_rate=lr_trans)

    def loss_fn(m, xb, ab):
        l, _, _ = m.forward_filter(xb, ab)
        return l

    vg = nn.value_and_grad(model, loss_fn)
    state = [model.state, opt_enc.state, opt_trans.state]

    def _raw_step(xb, ab):
        loss, grads = vg(model, xb, ab)
        g_trans = {"trans_param": grads["trans_param"]}
        g_enc = {k: v for k, v in grads.items() if k != "trans_param"}
        enc_params = {k: v for k, v in model.trainable_parameters().items() if k != "trans_param"}
        trans_params = {"trans_param": model.trans_param}
        model.update(opt_enc.apply_gradients(g_enc, enc_params))
        model.update(opt_trans.apply_gradients(g_trans, trans_params))
        model.project_params()
        return loss

    step_fn = partial(mx.compile, inputs=state, outputs=state)(_raw_step) if mx.default_device() == mx.gpu else _raw_step
    tr_x_mx = mx.array(tr["x"])
    tr_a_mx = mx.array(tr["acts"])
    max_start = len(tr["acts"]) - chunk_len
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        starts = rng.integers(0, max_start, size=batch_size, dtype=np.int32)
        offsets = starts[:, None] + np.arange(chunk_len, dtype=np.int32)[None, :]
        loss = step_fn(tr_x_mx[mx.array(offsets)], tr_a_mx[mx.array(offsets[:, :-1])])
        if step % 150 == 0 or step == steps:
            mx.eval(state, loss)
            print(f"    step {step:4d}/{steps}: pmi={-float(loss.item())/math.log(2.0):.3f} bits ({time.perf_counter()-t0:.1f}s)", flush=True)
        else:
            mx.eval(state)

    elapsed = time.perf_counter() - t0
    e_cal = np.asarray(model.encode(mx.array(cal["x"])), dtype=np.float64)
    e_te = np.asarray(model.encode(mx.array(te["x"])), dtype=np.float64)
    W_np = np.asarray(model.unit_prototypes(), dtype=np.float64)
    T_np = np.asarray(model.transition_probs(), dtype=np.float64)
    kap = float(model.kappa().item())

    b_cal, _, _ = filter_beliefs_numpy(T_np, W_np, e_cal, cal["acts"], kap, ref_e=e_cal)
    b_te, pmi_te, _ = filter_beliefs_numpy(T_np, W_np, e_te, te["acts"], kap, ref_e=e_cal)
    readouts, dec = _eval_rep_metrics(b_cal, b_te, cal, te, env, offset=0)
    nuisance_r2 = _eval_nuisance_r2(e_cal, cal["nuis"], e_te, te["nuis"])

    imag = {}
    idxs = list(range(30, len(te["acts"]) - 12, 7))
    b_rolls = np.stack([imagine_beliefs_k_steps_numpy(T_np, b_te[i], te["acts"][i:i + 10]) for i in idxs], axis=0)
    for k in (1, 5, 10):
        rep_k = b_rolls[:, k - 1]
        p_room = _predict_readout(rep_k, readouts["room_obs"])
        p_s1 = _predict_readout(rep_k, readouts["sw1"])
        p_s2 = _predict_readout(rep_k, readouts["sw2"])
        p_bc = _predict_readout(rep_k, readouts["beacon"])
        t_room = np.array([te["room_obs"][i + k] for i in idxs])
        t_s1 = np.array([te["sw1"][i + k] for i in idxs])
        t_s2 = np.array([te["sw2"][i + k] for i in idxs])
        t_bc = np.array([te["beacon"][i + k] for i in idxs])
        imag[f"joint_k{k}"] = float(np.mean((p_room == t_room) & (p_s1 == t_s1) & (p_s2 == t_s2) & (p_bc == t_bc)))
        if k == 10:
            imag["room_k10"] = float(np.mean(p_room == t_room))
            imag["sw1_k10"] = float(np.mean(p_s1 == t_s1))
            imag["sw2_k10"] = float(np.mean(p_s2 == t_s2))
            imag["beacon_k10"] = float(np.mean(p_bc == t_bc))

    return {
        "elapsed_s": elapsed,
        "test_pmi_bits": pmi_te / math.log(2.0),
        "nuisance_r2": nuisance_r2,
        **dec,
        "imag": imag,
        "active_states": int(np.sum(b_cal.mean(axis=0) > 1e-3)),
    }


def run_continuous_baseline_arm(env, tr, cal, te, kind="gru", emb_dim=24, hidden_dim=128,
                                kappa=8.0, rollout_steps=0, steps=650, batch_size=32, chunk_len=24, lr=2e-3, seed=0):
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    roll_h = int(rollout_steps)
    if kind == "gru":
        model = RecurrentContinuousJEPA(env.obs_dim, emb_dim=emb_dim, hidden_dim=hidden_dim, n_actions=env.n_actions, kappa=kappa, seed=seed)
        vg = nn.value_and_grad(model, lambda m, xb, ab: m.forward_sequence(xb, ab, rollout_steps=roll_h)[0])
    else:
        model = FlatContinuousJEPA(env.obs_dim, emb_dim=emb_dim, n_actions=env.n_actions, kappa=kappa)
        vg = nn.value_and_grad(model, lambda m, xb, ab: m.forward_sequence(xb, ab)[0])
    opt = optim.Adam(learning_rate=lr)
    state = [model.state, opt.state]

    def _raw_step(xb, ab):
        loss, grads = vg(model, xb, ab)
        opt.update(model, grads)
        return loss

    step_fn = partial(mx.compile, inputs=state, outputs=state)(_raw_step) if mx.default_device() == mx.gpu else _raw_step
    tr_x_mx = mx.array(tr["x"])
    tr_a_mx = mx.array(tr["acts"])
    max_start = len(tr["acts"]) - chunk_len
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        starts = rng.integers(0, max_start, size=batch_size, dtype=np.int32)
        offsets = starts[:, None] + np.arange(chunk_len, dtype=np.int32)[None, :]
        loss = step_fn(tr_x_mx[mx.array(offsets)], tr_a_mx[mx.array(offsets[:, :-1])])
        if step % 150 == 0 or step == steps:
            mx.eval(state, loss)
            print(f"    step {step:4d}/{steps}: pmi={-float(loss.item())/math.log(2.0):.3f} bits ({time.perf_counter()-t0:.1f}s)", flush=True)
        else:
            mx.eval(state)

    elapsed = time.perf_counter() - t0
    e_cal = np.asarray(model.encode(mx.array(cal["x"])), dtype=np.float64)
    e_te = np.asarray(model.encode(mx.array(te["x"])), dtype=np.float64)
    nuisance_r2 = _eval_nuisance_r2(e_cal, cal["nuis"], e_te, te["nuis"])

    if kind == "gru":
        _, _, h_cal_mx, _ = model.forward_sequence(mx.array(cal["x"])[None], mx.array(cal["acts"])[None])
        _, _, h_te_mx, ehat_te_mx = model.forward_sequence(mx.array(te["x"])[None], mx.array(te["acts"])[None])
        mx.eval(h_cal_mx, h_te_mx, ehat_te_mx)
        rep_cal = np.concatenate([np.asarray(h_cal_mx[0], dtype=np.float64), e_cal[1:]], axis=-1)
        rep_te = np.concatenate([np.asarray(h_te_mx[0], dtype=np.float64), e_te[1:]], axis=-1)
        ehat_te = np.asarray(ehat_te_mx[0], dtype=np.float64)
    else:
        _, _, ehat_te_mx = model.forward_sequence(mx.array(te["x"])[None], mx.array(te["acts"])[None])
        mx.eval(ehat_te_mx)
        rep_cal, rep_te = e_cal[1:], e_te[1:]
        ehat_te = np.asarray(ehat_te_mx[0], dtype=np.float64)

    _, dec = _eval_rep_metrics(rep_cal, rep_te, cal, te, env, offset=1)
    # Embedding readouts for open-loop imagination.
    emb_readouts = _fit_factor_readouts(e_cal, cal, env)

    scores_pos = kappa * np.sum(ehat_te * e_te[1:], axis=-1)
    scores_all = kappa * (ehat_te @ e_cal.T)
    sm = np.max(scores_all, axis=-1, keepdims=True)
    log_z = sm[:, 0] + np.log(np.mean(np.exp(scores_all - sm), axis=-1) + 1e-30)
    test_pmi_bits = float(np.mean(scores_pos - log_z)) / math.log(2.0)

    imag = {}
    idxs = list(range(30, len(te["acts"]) - 12, 7))
    xh = mx.array(np.stack([te["x"][i - 20:i + 1] for i in idxs], axis=0))
    ah = mx.array(np.stack([te["acts"][i - 20:i] for i in idxs], axis=0))
    af = mx.array(np.stack([te["acts"][i:i + 10] for i in idxs], axis=0))
    e_roll = np.asarray(model.imagine_k_steps(xh, ah, af), dtype=np.float64)  # (M, 10, d)
    for k in (1, 5, 10):
        ek = e_roll[:, k - 1]
        p_room = _predict_readout(ek, emb_readouts["room_obs"])
        p_s1 = _predict_readout(ek, emb_readouts["sw1"])
        p_s2 = _predict_readout(ek, emb_readouts["sw2"])
        p_bc = _predict_readout(ek, emb_readouts["beacon"])
        t_room = np.array([te["room_obs"][i + k] for i in idxs])
        t_s1 = np.array([te["sw1"][i + k] for i in idxs])
        t_s2 = np.array([te["sw2"][i + k] for i in idxs])
        t_bc = np.array([te["beacon"][i + k] for i in idxs])
        imag[f"joint_k{k}"] = float(np.mean((p_room == t_room) & (p_s1 == t_s1) & (p_s2 == t_s2) & (p_bc == t_bc)))
        if k == 10:
            imag["room_k10"] = float(np.mean(p_room == t_room))
            imag["sw1_k10"] = float(np.mean(p_s1 == t_s1))
            imag["sw2_k10"] = float(np.mean(p_s2 == t_s2))
            imag["beacon_k10"] = float(np.mean(p_bc == t_bc))

    return {
        "elapsed_s": elapsed,
        "test_pmi_bits": test_pmi_bits,
        "nuisance_r2": nuisance_r2,
        **dec,
        "imag": imag,
        "active_states": 0,
    }


def _save_figures(results, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    labels = [r["label"] for r in results]
    x = np.arange(len(results))
    colors = ["#888888", "#4c78a8", "#f58518", "#e45756", "#72b7b2", "#2ca02c"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    # Panel 1: Joint 768-state decoding accuracy (All 4 factors + Pose simultaneously!)
    ax = axes[0]
    vals = [100.0 * r["joint_state_acc"] for r in results]
    ax.bar(x, vals, color=colors[:len(results)])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Exact Joint 768-State Acc (%)")
    ax.set_title("Exact 768-State Joint Decoding\n(Pose + Sw1 + Sw2 + Beacon)")
    for i, v in enumerate(vals):
        ax.text(i, v + 2, f"{v:.1f}%", ha="center", fontsize=8)

    # Panel 2: Open-loop Joint Observation Imagination @ k=1, 5, 10
    ax = axes[1]
    w = 0.26
    for j, k in enumerate(("joint_k1", "joint_k5", "joint_k10")):
        vv = [100.0 * r["imag"][k] for r in results]
        ax.bar(x + (j - 1) * w, vv, width=w, label=f"k={k.split('k')[1]}")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Joint Open-Loop Acc (%)")
    ax.set_title("Joint Multi-Step Open-Loop Imagination\n(All 4 factors right simultaneously)")
    ax.legend(fontsize=8)

    # Panel 3: Coupled Causal Switch 10-step Open-Loop Imagination (avg of Sw1 & Sw2)
    ax = axes[2]
    sw_vals = [50.0 * (r["imag"]["sw1_k10"] + r["imag"]["sw2_k10"]) for r in results]
    ax.bar(x, sw_vals, color=colors[:len(results)])
    ax.axhline(50.0, color="#555555", linestyle="--", linewidth=1, label="Chance (50%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8)
    ax.set_ylim(40, 105)
    ax.set_ylabel("10-Step Coupled Switch Acc (%)")
    ax.set_title("Coupled Causal Switch Prediction @ k=10\n(tests cross-factor spherical gating)")
    for i, v in enumerate(sw_vals):
        ax.text(i, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(fig_dir / "compositional_fsb_ab.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="768-state Compositional Factored Spherical Belief-JEPA A/B")
    ap.add_argument("--train-steps", type=int, default=30000)
    ap.add_argument("--test-steps", type=int, default=2000)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--chunk-len", type=int, default=24)
    ap.add_argument("--n-factors", type=int, default=5)
    ap.add_argument("--n-states", type=int, default=64)
    ap.add_argument("--n-modes", type=int, default=4)
    ap.add_argument("--factor-dim", type=int, default=8)
    ap.add_argument("--kappa", type=float, default=6.0)
    ap.add_argument("--ent-weight", type=float, default=0.10)
    ap.add_argument("--indep-weight", type=float, default=0.0)
    ap.add_argument("--gate-sparsity", type=float, default=0.05)
    ap.add_argument("--rollout-steps", type=int, default=8)
    ap.add_argument("--lr-gate", type=float, default=1e-2)
    ap.add_argument("--noise-std", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/compositional_fsb_jepa")
    args = ap.parse_args()

    env = CompositionalAliasedWorld(rows=3, cols=4, noise_std=args.noise_std, seed=args.seed)
    tr = env.sample_walk(args.train_steps, seed=args.seed + 1)
    cal = env.sample_walk(3000, seed=args.seed + 2)
    te = env.sample_walk(args.test_steps, seed=args.seed + 3)

    sw1_flips = float(np.mean(tr["sw1"][1:] != tr["sw1"][:-1]))
    sw2_flips = float(np.mean(tr["sw2"][1:] != tr["sw2"][:-1]))
    print(f"Environment: 3x4 Aliased Room x Sw1(2) x Sw2(2) x Beacon(4) = {env.n_joint_states} true joint states", flush=True)
    print(f"  Continuous obs: D={env.obs_dim} (24 nonlinear multi-factor signal + 24 distractors, Q-rotated, noise={args.noise_std})", flush=True)
    print(f"  Coupled switch flip rates: Sw1={100*sw1_flips:.1f}%/step, Sw2={100*sw2_flips:.1f}%/step", flush=True)
    print(f"  Factored capacity: {args.n_states}^{args.n_factors} = {args.n_states**args.n_factors:,} joint states in O(K*S) (rollout={args.rollout_steps}, ent={args.ent_weight}, gate_sp={args.gate_sparsity})!", flush=True)
    print(f"  ZERO discrete labels, ZERO factor boundaries, ZERO oracle masks!\n", flush=True)

    results = []

    print("[1/6] Training Flat Continuous JEPA...", flush=True)
    r1 = run_continuous_baseline_arm(env, tr, cal, te, kind="flat", emb_dim=args.n_factors * args.factor_dim,
                                     steps=args.steps, batch_size=args.batch_size, chunk_len=args.chunk_len, seed=args.seed)
    r1["label"] = "Flat JEPA"
    results.append(r1)

    print(f"[2/6] Training Recurrent GRU-JEPA (H=128, rollout={args.rollout_steps})...", flush=True)
    r2 = run_continuous_baseline_arm(env, tr, cal, te, kind="gru", emb_dim=args.n_factors * args.factor_dim, hidden_dim=128,
                                     rollout_steps=args.rollout_steps,
                                     steps=args.steps, batch_size=args.batch_size, chunk_len=args.chunk_len, seed=args.seed)
    r2["label"] = "GRU-JEPA"
    results.append(r2)

    print("[3/6] Training Flat Single-Sphere SB-JEPA (S=96, capacity wall)...", flush=True)
    r3 = run_flat_sphere_arm(env, tr, cal, te, n_states=96, emb_dim=args.n_factors * args.factor_dim,
                             steps=args.steps, batch_size=args.batch_size, chunk_len=args.chunk_len, seed=args.seed)
    r3["label"] = "Flat SB-JEPA (S=96)"
    results.append(r3)

    print(f"[4/6] Training Factored Softmax (K={args.n_factors}, S={args.n_states}, R={args.n_modes}, rollout={args.rollout_steps})...", flush=True)
    r4 = run_factored_arm(env, tr, cal, te, trans_mode="softmax", n_factors=args.n_factors, n_states=args.n_states,
                          factor_dim=args.factor_dim, n_modes=args.n_modes, kappa=args.kappa,
                          ent_weight=args.ent_weight, indep_weight=args.indep_weight,
                          gate_sparsity=args.gate_sparsity, rollout_steps=args.rollout_steps, lr_gate=args.lr_gate,
                          steps=args.steps, batch_size=args.batch_size, chunk_len=args.chunk_len, seed=args.seed)
    r4["label"] = "Factored Softmax"
    results.append(r4)

    print(f"[5/6] Training Uncoupled FSB-JEPA (K={args.n_factors}, S={args.n_states}, R=1, rollout={args.rollout_steps})...", flush=True)
    r5 = run_factored_arm(env, tr, cal, te, trans_mode="sphere", n_factors=args.n_factors, n_states=args.n_states,
                          factor_dim=args.factor_dim, n_modes=1, kappa=args.kappa,
                          ent_weight=args.ent_weight, indep_weight=args.indep_weight,
                          gate_sparsity=0.0, rollout_steps=args.rollout_steps, lr_gate=args.lr_gate,
                          steps=args.steps, batch_size=args.batch_size, chunk_len=args.chunk_len, seed=args.seed)
    r5["label"] = "FSB-JEPA (Uncoupled)"
    results.append(r5)

    print(f"[6/6] Training Coupled FSB-JEPA (K={args.n_factors}, S={args.n_states}, R={args.n_modes}, rollout={args.rollout_steps}, FULL)...", flush=True)
    r6 = run_factored_arm(env, tr, cal, te, trans_mode="sphere", n_factors=args.n_factors, n_states=args.n_states,
                          factor_dim=args.factor_dim, n_modes=args.n_modes, kappa=args.kappa,
                          ent_weight=args.ent_weight, indep_weight=args.indep_weight,
                          gate_sparsity=args.gate_sparsity, rollout_steps=args.rollout_steps, lr_gate=args.lr_gate,
                          steps=args.steps, batch_size=args.batch_size, chunk_len=args.chunk_len, seed=args.seed)
    r6["label"] = "FSB-JEPA (Coupled)"
    results.append(r6)

    print("\n" + "=" * 134)
    print(f"{'Arm':21s} | {'JState':>6s} | {'Pose':>6s} | {'Int8':>6s} | {'NuisR2':>6s} | {'JIm@1':>6s} | {'JIm@5':>6s} | {'JIm@10':>6s} | {'Room10':>6s} | {'Sw1@10':>6s} | {'Sw2@10':>6s} | {'Bcn10':>6s} | {'Time':>5s}")
    print("-" * 134)
    for r in results:
        im = r["imag"]
        print(
            f"{r['label']:21s} | {100*r['joint_state_acc']:5.1f}% | {100*r['pose_acc_all']:5.1f}% | "
            f"{100*r['pose_acc_int']:5.1f}% | {r['nuisance_r2']:6.3f} | "
            f"{100*im['joint_k1']:5.1f}% | {100*im['joint_k5']:5.1f}% | {100*im['joint_k10']:5.1f}% | "
            f"{100*im['room_k10']:5.1f}% | {100*im['sw1_k10']:5.1f}% | {100*im['sw2_k10']:5.1f}% | "
            f"{100*im['beacon_k10']:5.1f}% | {r['elapsed_s']:4.1f}s"
        )
    print("=" * 134)
    if "specialization" in r6:
        print(f"Coupled FSB-JEPA learned factor specialization (active={r6['active_per_factor']}, gate_interact={r6['gate_activity_per_factor']}):")
        for fk, row in r6["specialization"].items():
            print(f"  {fk}: {row}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps({"config": vars(args), "results": results}, indent=2))
    _save_figures(results, out_dir)
    print(f"Saved summary & figures to {out_dir}/")


if __name__ == "__main__":
    main()
