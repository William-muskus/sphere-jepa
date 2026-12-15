"""768-State Raw-RGB Compositional Visual World A/B Benchmark (Visual FSB-JEPA).

Fuses our two core breakthroughs into one end-to-end raw-pixel benchmark:
  - Raw 16x16x3 RGB pixels (768-D) rendering ALL 4 interacting world factors
    directly onto a single camera frame (ZERO text tokens, ZERO discrete labels,
    ZERO bounding boxes, ZERO factor boundaries, ZERO pixel decoder in JEPA arms!):
      1. Egocentric 3x4 aliased architectural room (48 poses, 8 identical interiors)
      2. Coupled Visual Switch 1 (2 states): ceiling lamp bar (toggles on forward
         from left half of room, incl. aliased interior tile (1, 1))
      3. Coupled Visual Switch 2 (2 states): floor light bar (toggles on turns
         from top row or aliased interior tile (1, 2))
      4. Cyclic Visual Beacon (4 states): 4-color center diamond crystal (+1 mod 4
         on forward)
      Total true joint states = 48 * 2 * 2 * 4 = 768 (144 clean visual scenes).
  - Corrupted every frame with continuous lighting gain/bias + RGB ambient tint
    + 2 unpredictable bright 3x3 colored moving distractor sprites + sensor noise!

Arms (all 6 share the exact same PixelConvEncoder backbone; GRU-JEPA uses its
strongest non-exploding rollout=0 setting for maximum fairness):
  1. Pixel-Recon GRU            (Conv2d + GRU H=128 + ConvTranspose2d pixel MSE)
  2. Visual GRU-JEPA            (Conv2d + GRU H=128 + InfoNCE, stable rollout=0)
  3. Visual Flat SB-JEPA (S=96) (hits O(S^2) flat-state capacity wall)
  4. Visual Factored Softmax    (K=5, S=64, R=4, rollout=8, softmax control)
  5. Visual FSB-JEPA Uncoupled  (K=5, S=64, R=1, rollout=8, sphere)
  6. Visual FSB-JEPA Coupled    (K=5, S=64, R=4, rollout=8, FULL CROWN JEWEL!)

Run:
    python -u experiments/visual_compositional_jepa.py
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

from experiments.compositional_sphere_jepa import (
    CompositionalAliasedWorld,
    _eval_rep_metrics,
    _factor_specialization,
    _fit_factor_readouts,
    _predict_readout,
)
from experiments.continuous_sphere_jepa import _eval_nuisance_r2
from experiments.visual_sphere_jepa import VisualAliasedRoomEnv
from spherical_jepa import filter_beliefs_numpy, imagine_beliefs_k_steps_numpy
from visual_sphere_jepa import (
    VisualFactoredSBJEPA,
    VisualGRUJEPA,
    VisualPixelReconGRU,
    VisualSBJEPA,
)


# ---------------------------- 768-State Raw-RGB Compositional Visual World

class VisualCompositionalWorld(CompositionalAliasedWorld):
    """3x4 Aliased Room x Sw1(2) x Sw2(2) x Beacon(4) = 768 states rendered as raw 16x16x3 RGB."""

    def __init__(self, rows=3, cols=4, img_size=16, noise_std=0.05, n_distractors=2, seed=0):
        super().__init__(rows=rows, cols=cols, noise_std=0.0, nuis_scale=0.0, seed=seed)
        self.img_size = int(img_size)
        self.pixel_noise_std = float(noise_std)
        self.n_distractors = int(n_distractors)
        self.base_scenes = self._build_compositional_scenes(self.img_size)  # (9, 2, 2, 4, H, W, 3)

    @staticmethod
    def _build_compositional_scenes(H):
        """Pre-render all 9 * 2 * 2 * 4 = 144 clean multi-object RGB frames."""
        room_base = VisualAliasedRoomEnv._build_base_scenes(H)  # (9, H, W, 3)
        scenes = np.empty((9, 2, 2, 4, H, H, 3), dtype=np.float32)

        beacon_colors = np.array([
            [0.95, 0.18, 0.22],  # 0: Vivid Crimson
            [0.18, 0.92, 0.34],  # 1: Vivid Emerald
            [0.20, 0.50, 0.98],  # 2: Vivid Cobalt
            [0.92, 0.22, 0.88],  # 3: Vivid Magenta
        ], dtype=np.float32)

        yy, xx = np.meshgrid(np.arange(H), np.arange(H), indexing="ij")
        diamond = (np.abs(yy - (H - 1) / 2.0) + np.abs(xx - (H - 1) / 2.0)) <= 2.6

        for r_obs in range(9):
            for s1 in range(2):
                for s2 in range(2):
                    for bc in range(4):
                        img = room_base[r_obs].copy()
                        # Coupled Switch 1: top ceiling lamp bar (rows 0..2, cols 5..11)
                        img[0:2, 5:11, :] = [0.98, 0.92, 0.22] if s1 == 1 else [0.10, 0.11, 0.15]
                        img[2:3, 5:11, :] = [0.75, 0.65, 0.15] if s1 == 1 else [0.06, 0.07, 0.10]
                        # Coupled Switch 2: bottom floor light bar (rows 13..16, cols 5..11)
                        img[H - 2:H, 5:11, :] = [0.10, 0.94, 0.92] if s2 == 1 else [0.14, 0.10, 0.16]
                        img[H - 3:H - 2, 5:11, :] = [0.08, 0.68, 0.68] if s2 == 1 else [0.08, 0.06, 0.10]
                        # Cyclic Beacon: center 4-color crystal diamond
                        img[diamond] = beacon_colors[bc]
                        scenes[r_obs, s1, s2, bc] = img
        return np.clip(scenes, 0.0, 1.0)

    def render_frames(self, room_obs, sw1, sw2, beacon, rng):
        """Render noisy raw 16x16x3 RGB frames with lighting jitter + moving bright distractors."""
        N = len(room_obs)
        H = self.img_size
        imgs = self.base_scenes[room_obs, sw1, sw2, beacon].copy()  # (N, H, W, 3)

        gain = rng.uniform(0.70, 1.30, size=(N, 1, 1, 1)).astype(np.float32)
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

        imgs = imgs + rng.normal(scale=self.pixel_noise_std, size=imgs.shape).astype(np.float32)
        imgs = np.clip(imgs, 0.0, 1.0).astype(np.float32)
        nuis = np.concatenate(nuis_parts, axis=-1).astype(np.float32)
        return imgs, nuis

    def sample_visual_walk(self, n_steps, seed=0):
        walk = super().sample_walk(n_steps, seed=seed)
        imgs, nuis = self.render_frames(
            walk["room_obs"], walk["sw1"], walk["sw2"], walk["beacon"],
            np.random.default_rng(seed + 808),
        )
        walk["imgs"] = imgs
        walk["nuis"] = nuis
        return walk


def _encode_batched(model, imgs_np, batch_size=512):
    out = []
    for i in range(0, len(imgs_np), batch_size):
        e = model.encode(mx.array(imgs_np[i:i + batch_size]))
        mx.eval(e)
        out.append(np.asarray(e, dtype=np.float64))
    return np.concatenate(out, axis=0)


# ----------------------------------------- Arm Runners

def run_visual_factored_arm(
    env, tr, cal, te, trans_mode="sphere", n_factors=5, n_states=64, factor_dim=8,
    n_modes=4, kappa=6.0, ent_weight=0.10, gate_sparsity=0.05, rollout_steps=8,
    steps=1000, batch_size=32, chunk_len=24, lr_enc=2e-3, lr_trans=5e-2, lr_gate=1e-2, seed=0,
):
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = VisualFactoredSBJEPA(
        img_size=env.img_size, in_channels=3, n_factors=n_factors, n_states=n_states,
        factor_dim=factor_dim, n_actions=env.n_actions, n_modes=n_modes,
        trans_mode=trans_mode, kappa=kappa, seed=seed,
    )
    opt_enc = optim.Adam(learning_rate=lr_enc)
    opt_trans = optim.Adam(learning_rate=lr_trans)
    has_gates = (n_modes > 1 and n_factors > 1)
    opt_gate = optim.Adam(learning_rate=lr_gate) if has_gates else None
    gate_keys = {"gate_w1", "gate_b1", "gate_w2", "gate_b2"}
    gsp_w = float(gate_sparsity) if has_gates else 0.0
    roll_h = int(rollout_steps)

    def loss_fn(m, xb, ab, ew):
        nce, ent, _, g_act = m.forward_filter(xb, ab, return_gate_activity=True, rollout_steps=roll_h)
        g_pen = mx.mean(g_act) if gsp_w > 0.0 else mx.array(0.0, dtype=mx.float32)
        return nce + ew * ent + gsp_w * g_pen, (nce, ent)

    vg = nn.value_and_grad(model, loss_fn)
    state = [model.state, opt_enc.state, opt_trans.state] + ([opt_gate.state] if has_gates else [])

    def _raw_step(xb, ab, ew):
        (loss, (nce, ent)), grads = vg(model, xb, ab, ew)
        core_g = grads["core"]
        core_p = model.trainable_parameters()["core"]
        g_trans = {"core": {"trans_param": core_g["trans_param"]}}
        p_trans = {"core": {"trans_param": core_p["trans_param"]}}
        if has_gates:
            g_gate = {"core": {k: core_g[k] for k in gate_keys if k in core_g}}
            p_gate = {"core": {k: core_p[k] for k in gate_keys if k in core_p}}
            g_enc = {"core": {k: v for k, v in core_g.items() if k != "trans_param" and k not in gate_keys}}
            p_enc = {"core": {k: v for k, v in core_p.items() if k != "trans_param" and k not in gate_keys}}
            model.update(opt_gate.apply_gradients(g_gate, p_gate))
        else:
            g_enc = {"core": {k: v for k, v in core_g.items() if k != "trans_param"}}
            p_enc = {"core": {k: v for k, v in core_p.items() if k != "trans_param"}}
        model.update(opt_enc.apply_gradients(g_enc, p_enc))
        model.update(opt_trans.apply_gradients(g_trans, p_trans))
        model.project_params()
        return loss, nce, ent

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
        loss, nce, ent = step_fn(tr_imgs_mx[mx.array(offsets)], tr_acts_mx[mx.array(offsets[:, :-1])], ew)
        if step % 200 == 0 or step == steps:
            mx.eval(state, loss, nce, ent)
            print(f"    step {step:4d}/{steps}: joint_pmi={-float(nce.item())/math.log(2.0):.3f} bits, H={float(ent.item()):.2f} ({time.perf_counter()-t0:.1f}s)", flush=True)
        else:
            mx.eval(state)

    elapsed = time.perf_counter() - t0
    e_cal = _encode_batched(model, cal["imgs"])
    e_te = _encode_batched(model, te["imgs"])
    e_cal_mx = mx.array(e_cal.astype(np.float32))
    nuisance_r2 = _eval_nuisance_r2(e_cal.reshape(len(cal["imgs"]), -1), cal["nuis"],
                                    e_te.reshape(len(te["imgs"]), -1), te["nuis"])

    _, _, _, b_cal_mx = model.forward_filter(mx.array(cal["imgs"])[None], mx.array(cal["acts"])[None], ref_e=e_cal_mx, return_beliefs=True)
    nce_te, _, _, b_te_mx, gate_act_mx = model.forward_filter(
        mx.array(te["imgs"])[None], mx.array(te["acts"])[None], ref_e=e_cal_mx,
        return_beliefs=True, return_gate_activity=True,
    )
    mx.eval(b_cal_mx, b_te_mx, nce_te, gate_act_mx)
    gate_act = [round(float(v), 3) for v in np.asarray(gate_act_mx, dtype=np.float64)]

    b_cal = np.asarray(b_cal_mx[0], dtype=np.float64)
    b_te = np.asarray(b_te_mx[0], dtype=np.float64)
    readouts, dec = _eval_rep_metrics(b_cal.reshape(len(b_cal), -1), b_te.reshape(len(b_te), -1), cal, te, env, offset=0)
    spec = _factor_specialization(b_cal, b_te, cal, te, env)

    imag = {}
    idxs = list(range(30, len(te["acts"]) - 12, 7))
    b_starts = mx.array(b_te[idxs].astype(np.float32))
    a_fut10 = mx.array(np.stack([te["acts"][i:i + 10] for i in idxs], axis=0))
    b_roll = model.imagine_k_steps(b_starts, a_fut10)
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

    active_per_factor = [int(np.sum(b_cal[:, k].mean(axis=0) > 1e-3)) for k in range(n_factors)]
    return {
        "elapsed_s": elapsed,
        "test_pmi_bits": -float(nce_te.item()) / math.log(2.0),
        "nuisance_r2": nuisance_r2,
        **dec,
        "imag": imag,
        "active_per_factor": active_per_factor,
        "gate_activity_per_factor": gate_act,
        "specialization": spec,
    }


def run_visual_flat_sphere_arm(
    env, tr, cal, te, n_states=96, emb_dim=40, kappa=8.0, steps=1000,
    batch_size=32, chunk_len=24, lr_enc=2e-3, lr_trans=5e-2, seed=0,
):
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = VisualSBJEPA(
        img_size=env.img_size, in_channels=3, emb_dim=emb_dim,
        n_actions=env.n_actions, n_states=n_states, trans_mode="sphere", kappa=kappa, seed=seed,
    )
    opt_enc = optim.Adam(learning_rate=lr_enc)
    opt_trans = optim.Adam(learning_rate=lr_trans)
    vg = nn.value_and_grad(model, lambda m, xb, ab: m.forward_filter(xb, ab)[0])
    state = [model.state, opt_enc.state, opt_trans.state]

    def _raw_step(xb, ab):
        loss, grads = vg(model, xb, ab)
        all_p = model.trainable_parameters()
        g_trans = {"trans_param": grads["trans_param"]}
        g_enc = {k: v for k, v in grads.items() if k != "trans_param"}
        enc_p = {k: v for k, v in all_p.items() if k != "trans_param"}
        model.update(opt_enc.apply_gradients(g_enc, enc_p))
        model.update(opt_trans.apply_gradients(g_trans, {"trans_param": all_p["trans_param"]}))
        model.project_params()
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
        if step % 200 == 0 or step == steps:
            mx.eval(state, loss)
            print(f"    step {step:4d}/{steps}: pmi={-float(loss.item())/math.log(2.0):.3f} bits ({time.perf_counter()-t0:.1f}s)", flush=True)
        else:
            mx.eval(state)

    elapsed = time.perf_counter() - t0
    e_cal = _encode_batched(model, cal["imgs"])
    e_te = _encode_batched(model, te["imgs"])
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


def run_visual_gru_arm(
    env, tr, cal, te, kind="gru", emb_dim=40, hidden_dim=128, kappa=8.0,
    steps=1000, batch_size=32, chunk_len=24, lr=2e-3, seed=0,
):
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    if kind == "pixel_recon":
        model = VisualPixelReconGRU(env.img_size, 3, emb_dim=emb_dim, hidden_dim=hidden_dim, n_actions=env.n_actions)
    else:
        model = VisualGRUJEPA(env.img_size, 3, emb_dim=emb_dim, hidden_dim=hidden_dim, n_actions=env.n_actions, kappa=kappa)

    opt = optim.Adam(learning_rate=lr)
    vg = nn.value_and_grad(model, lambda m, xb, ab: m.forward_sequence(xb, ab)[0])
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
        if step % 200 == 0 or step == steps:
            mx.eval(state, loss)
            tag = f"mse={float(loss.item()):.4f}" if kind == "pixel_recon" else f"pmi={-float(loss.item())/math.log(2.0):.3f} bits"
            print(f"    step {step:4d}/{steps}: {tag} ({time.perf_counter()-t0:.1f}s)", flush=True)
        else:
            mx.eval(state)

    elapsed = time.perf_counter() - t0
    e_cal = _encode_batched(model, cal["imgs"])
    e_te = _encode_batched(model, te["imgs"])
    nuisance_r2 = _eval_nuisance_r2(e_cal, cal["nuis"], e_te, te["nuis"])

    _, _, h_cal_mx, _ = model.forward_sequence(mx.array(cal["imgs"])[None], mx.array(cal["acts"])[None])
    _, _, h_te_mx, _ = model.forward_sequence(mx.array(te["imgs"])[None], mx.array(te["acts"])[None])
    mx.eval(h_cal_mx, h_te_mx)
    rep_cal = np.concatenate([np.asarray(h_cal_mx[0], dtype=np.float64), e_cal[1:]], axis=-1)
    rep_te = np.concatenate([np.asarray(h_te_mx[0], dtype=np.float64), e_te[1:]], axis=-1)
    _, dec = _eval_rep_metrics(rep_cal, rep_te, cal, te, env, offset=1)

    emb_readouts = _fit_factor_readouts(e_cal, cal, env)
    imag = {}
    idxs = list(range(30, len(te["acts"]) - 12, 7))
    hist_len = 16
    img_hist = mx.array(np.stack([te["imgs"][i - hist_len + 1:i + 1] for i in idxs], axis=0))
    a_hist = mx.array(np.stack([te["acts"][i - hist_len + 1:i] for i in idxs], axis=0))
    a_fut = mx.array(np.stack([te["acts"][i:i + 10] for i in idxs], axis=0))
    e_rolls = model.imagine_k_steps(img_hist, a_hist, a_fut)
    mx.eval(e_rolls)
    e_rolls_np = np.asarray(e_rolls, dtype=np.float64)
    for k in (1, 5, 10):
        rk = e_rolls_np[:, k - 1]
        p_room = _predict_readout(rk, emb_readouts["room_obs"])
        p_s1 = _predict_readout(rk, emb_readouts["sw1"])
        p_s2 = _predict_readout(rk, emb_readouts["sw2"])
        p_bc = _predict_readout(rk, emb_readouts["beacon"])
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
        "test_pmi_bits": float("nan"),
        "nuisance_r2": nuisance_r2,
        **dec,
        "imag": imag,
    }


# ----------------------------------------- Figures

def _save_figures(env, results, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sample compositional RGB scenes (clean vs noisy/distractor-cluttered).
    rng = np.random.default_rng(7)
    combos = [
        (0, 1, 0, 0, "TL | Sw1=1 Sw2=0 | B0"),
        (1, 0, 1, 1, "TR | Sw1=0 Sw2=1 | B1"),
        (4, 1, 1, 2, "WallT | Sw1=1 Sw2=1 | B2"),
        (5, 0, 0, 3, "WallB | Sw1=0 Sw2=0 | B3"),
        (8, 0, 0, 0, "Int(8x) | 0,0 | B0"),
        (8, 1, 0, 1, "Int(8x) | 1,0 | B1"),
        (8, 0, 1, 2, "Int(8x) | 0,1 | B2"),
        (8, 1, 1, 3, "Int(8x) | 1,1 | B3"),
    ]
    r_arr = np.array([c[0] for c in combos])
    s1_arr = np.array([c[1] for c in combos])
    s2_arr = np.array([c[2] for c in combos])
    bc_arr = np.array([c[3] for c in combos])
    noisy1, _ = env.render_frames(r_arr, s1_arr, s2_arr, bc_arr, rng)
    noisy2, _ = env.render_frames(r_arr, s1_arr, s2_arr, bc_arr, rng)

    fig, axes = plt.subplots(3, len(combos), figsize=(14.5, 5.2))
    for j, (ro, s1, s2, bc, title) in enumerate(combos):
        axes[0, j].imshow(env.base_scenes[ro, s1, s2, bc], interpolation="nearest")
        axes[0, j].set_title(title, fontsize=7.5)
        axes[1, j].imshow(noisy1[j], interpolation="nearest")
        axes[2, j].imshow(noisy2[j], interpolation="nearest")
        for row_i in range(3):
            axes[row_i, j].axis("off")
    fig.suptitle("768-State Compositional Raw 16x16x3 RGB World: Clean Scenes vs. Lighting Jitter + Moving Distractors", fontsize=11)
    fig.tight_layout()
    fig.savefig(fig_dir / "visual_comp_frames.png", dpi=150)
    plt.close(fig)

    # 2. 3-panel A/B comparison chart.
    labels = [r["label"] for r in results]
    x = np.arange(len(labels))
    colors = ["#a36a9a", "#4c78a8", "#f58518", "#e45756", "#72b7b2", "#2ca02c"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
    ax = axes[0]
    vals = [100 * r["joint_state_acc"] for r in results]
    ax.bar(x, vals, color=colors[:len(results)])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Exact Joint 768-State Acc (%)")
    ax.set_title("Raw-RGB 768-State Joint Decoding\n(Pose + Sw1 + Sw2 + Beacon)")
    for i, v in enumerate(vals):
        ax.text(i, v + 2, f"{v:.1f}%", ha="center", fontsize=8)

    ax = axes[1]
    w = 0.25
    ax.bar(x - w, [100 * r["imag"]["joint_k1"] for r in results], w, label="k=1", color="#1f77b4")
    ax.bar(x,     [100 * r["imag"]["joint_k5"] for r in results], w, label="k=5", color="#ff7f0e")
    ax.bar(x + w, [100 * r["imag"]["joint_k10"] for r in results], w, label="k=10", color="#2ca02c")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Joint Open-Loop Acc (%)")
    ax.set_title("Raw-RGB Multi-Step Open-Loop Imagination\n(All 4 visual objects right simultaneously)")
    ax.legend(fontsize=8)

    ax = axes[2]
    sw_vals = [50.0 * (r["imag"]["sw1_k10"] + r["imag"]["sw2_k10"]) for r in results]
    ax.bar(x, sw_vals, color=colors[:len(results)])
    ax.axhline(50.0, color="#555555", linestyle="--", linewidth=1, label="Chance (50%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8)
    ax.set_ylim(40, 108)
    ax.set_ylabel("10-Step Coupled Switch Acc (%)")
    ax.set_title("Coupled Visual Switch Prediction @ k=10\n(raw RGB pixels -> causal spherical gates)")
    for i, v in enumerate(sw_vals):
        ax.text(i, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(fig_dir / "visual_comp_fsb_ab.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="768-state Raw-RGB Compositional Visual FSB-JEPA A/B")
    ap.add_argument("--train-steps", type=int, default=25000)
    ap.add_argument("--test-steps", type=int, default=2000)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--chunk-len", type=int, default=24)
    ap.add_argument("--n-factors", type=int, default=5)
    ap.add_argument("--n-states", type=int, default=64)
    ap.add_argument("--n-modes", type=int, default=4)
    ap.add_argument("--factor-dim", type=int, default=8)
    ap.add_argument("--kappa", type=float, default=6.0)
    ap.add_argument("--ent-weight", type=float, default=0.10)
    ap.add_argument("--gate-sparsity", type=float, default=0.05)
    ap.add_argument("--rollout-steps", type=int, default=8)
    ap.add_argument("--lr-gate", type=float, default=1e-2)
    ap.add_argument("--noise-std", type=float, default=0.05)
    ap.add_argument("--n-distractors", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/visual_comp_fsb")
    args = ap.parse_args()

    env = VisualCompositionalWorld(rows=3, cols=4, noise_std=args.noise_std,
                                   n_distractors=args.n_distractors, seed=args.seed)
    tr = env.sample_visual_walk(args.train_steps, seed=args.seed + 1)
    cal = env.sample_visual_walk(3000, seed=args.seed + 2)
    te = env.sample_visual_walk(args.test_steps, seed=args.seed + 3)

    sw1_flips = float(np.mean(tr["sw1"][1:] != tr["sw1"][:-1]))
    sw2_flips = float(np.mean(tr["sw2"][1:] != tr["sw2"][:-1]))
    print(f"Visual Compositional World: 3x4 RGB Aliased Room x Sw1(2) x Sw2(2) x Beacon(4) = {env.n_joint_states} states", flush=True)
    print(f"  Raw RGB: 16x16x3 (768-D) + lighting/tint + {args.n_distractors} moving 3x3 distractors + noise={args.noise_std}", flush=True)
    print(f"  Coupled switch flip rates: Sw1={100*sw1_flips:.1f}%/step, Sw2={100*sw2_flips:.1f}%/step", flush=True)
    print(f"  Factored capacity: {args.n_states}^{args.n_factors} = {args.n_states**args.n_factors:,} in O(K*S) (rollout={args.rollout_steps})", flush=True)
    print("  ZERO text tokens, ZERO discrete labels, ZERO bounding boxes, ZERO pixel decoder!\n", flush=True)

    results = []
    emb_total = args.n_factors * args.factor_dim

    print("[1/6] Training Pixel-Recon GRU (Conv2d + GRU H=128 + ConvTranspose2d)...", flush=True)
    r1 = run_visual_gru_arm(env, tr, cal, te, kind="pixel_recon", emb_dim=emb_total, hidden_dim=128,
                            steps=args.steps, batch_size=args.batch_size, chunk_len=args.chunk_len, seed=args.seed)
    r1["label"] = "Pixel-Recon GRU"
    results.append(r1)

    print("[2/6] Training Visual GRU-JEPA (Conv2d + GRU H=128, stable rollout=0)...", flush=True)
    r2 = run_visual_gru_arm(env, tr, cal, te, kind="gru", emb_dim=emb_total, hidden_dim=128,
                            steps=args.steps, batch_size=args.batch_size, chunk_len=args.chunk_len, seed=args.seed)
    r2["label"] = "Visual GRU-JEPA"
    results.append(r2)

    print("[3/6] Training Visual Flat SB-JEPA (S=96, capacity wall)...", flush=True)
    r3 = run_visual_flat_sphere_arm(env, tr, cal, te, n_states=96, emb_dim=emb_total,
                                    steps=args.steps, batch_size=args.batch_size, chunk_len=args.chunk_len, seed=args.seed)
    r3["label"] = "Flat SB-JEPA (S=96)"
    results.append(r3)

    print(f"[4/6] Training Visual Factored Softmax (K={args.n_factors}, S={args.n_states}, R={args.n_modes}, rollout={args.rollout_steps})...", flush=True)
    r4 = run_visual_factored_arm(env, tr, cal, te, trans_mode="softmax", n_factors=args.n_factors, n_states=args.n_states,
                                 factor_dim=args.factor_dim, n_modes=args.n_modes, kappa=args.kappa,
                                 ent_weight=args.ent_weight, gate_sparsity=args.gate_sparsity,
                                 rollout_steps=args.rollout_steps, lr_gate=args.lr_gate,
                                 steps=args.steps, batch_size=args.batch_size, chunk_len=args.chunk_len, seed=args.seed)
    r4["label"] = "Factored Softmax"
    results.append(r4)

    print(f"[5/6] Training Visual FSB-JEPA Uncoupled (K={args.n_factors}, S={args.n_states}, R=1, rollout={args.rollout_steps})...", flush=True)
    r5 = run_visual_factored_arm(env, tr, cal, te, trans_mode="sphere", n_factors=args.n_factors, n_states=args.n_states,
                                 factor_dim=args.factor_dim, n_modes=1, kappa=args.kappa,
                                 ent_weight=args.ent_weight, gate_sparsity=0.0,
                                 rollout_steps=args.rollout_steps, lr_gate=args.lr_gate,
                                 steps=args.steps, batch_size=args.batch_size, chunk_len=args.chunk_len, seed=args.seed)
    r5["label"] = "FSB-JEPA (Uncoupled)"
    results.append(r5)

    print(f"[6/6] Training Visual FSB-JEPA Coupled (K={args.n_factors}, S={args.n_states}, R={args.n_modes}, rollout={args.rollout_steps}, FULL)...", flush=True)
    r6 = run_visual_factored_arm(env, tr, cal, te, trans_mode="sphere", n_factors=args.n_factors, n_states=args.n_states,
                                 factor_dim=args.factor_dim, n_modes=args.n_modes, kappa=args.kappa,
                                 ent_weight=args.ent_weight, gate_sparsity=args.gate_sparsity,
                                 rollout_steps=args.rollout_steps, lr_gate=args.lr_gate,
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
        print(f"Visual Coupled FSB-JEPA specialization (active={r6['active_per_factor']}, gate={r6['gate_activity_per_factor']}):")
        for fk, row in r6["specialization"].items():
            print(f"  {fk}: {row}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps({"config": vars(args), "results": results}, indent=2))
    _save_figures(env, results, out_dir)
    print(f"Saved summary & figures to {out_dir}/")


if __name__ == "__main__":
    main()
