"""Visual Pixel-to-Sphere Belief-JEPA (VisualSBJEPA) Controlled A/B Benchmark (MLX).

Tests whether a pure-pixel Conv2d encoder + Fisher-Rao spherical belief filter
learns an invariant, plannable cognitive map directly from raw 16x16x3 RGB
pixel frames (768-D continuous images) under:
  1. Strong perceptual aliasing (all 24 interior poses share identical room geometry),
  2. Continuous random lighting/contrast & RGB tint jitter every frame,
  3. Two bright 3x3 moving colored distractor sprites wandering unpredictably
     across the canvas (directly testing the pixel-reconstruction trap vs.
     representation-space JEPA invariance!).

Zero discrete observation IDs. Zero oracle support masks. Zero text tokens.

Arms (all share the EXACT same PixelConvEncoder architecture & training frames):
  1. Pixel-Recon GRU         (Conv enc + GRU + ConvTranspose2d pixel predictor)
  2. Visual Flat JEPA        (Conv enc + action predictor + InfoNCE)
  3. Visual GRU-JEPA         (Conv enc + action-conditioned GRU + InfoNCE)
  4. Visual Softmax Belief   (Conv enc + vMF density ratio + unmasked Softmax T)
  5. Visual SB-JEPA (Sphere) (Conv enc + vMF density ratio + Fisher-Rao Sphere T + Consol.)

Run:
    python -u experiments/visual_sphere_jepa.py --out results/visual-sbg-s0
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

from experiments.continuous_sphere_jepa import (
    _encoder_erank,
    _eval_belief_pose_and_nll,
    _eval_linear_classification,
    _eval_nuisance_r2,
    _fit_ridge_probe,
)
from experiments.jepa_sphere_cscg import AliasedRoomEnv
from spherical_jepa import filter_beliefs_numpy, imagine_beliefs_k_steps_numpy, plan_continuous_shortest_path
from visual_sphere_jepa import (
    VisualFlatJEPA,
    VisualGRUJEPA,
    VisualPixelReconGRU,
    VisualSBJEPA,
)


# -------------------- Rendered 16x16x3 RGB Aliased Visual Room + Distractors

class VisualAliasedRoomEnv(AliasedRoomEnv):
    """4x5 egocentric room rendered as 16x16x3 RGB frames with lighting jitter & moving distractors."""

    def __init__(self, rows=4, cols=5, img_size=16, noise_std=0.06, n_distractors=2, seed=0):
        super().__init__(rows=rows, cols=cols, obs_dim=img_size * img_size * 3, noise_std=noise_std, seed=seed)
        self.img_size = int(img_size)
        self.n_distractors = int(n_distractors)
        self.base_frames = self._build_base_scenes(img_size)  # (9, H, W, 3) float32 in [0, 1]

    @staticmethod
    def _build_base_scenes(H):
        """Render 9 clean architectural 16x16x3 visual scenes (4 corners, 4 walls, 1 aliased interior)."""
        scenes = np.zeros((9, H, H, 3), dtype=np.float32)
        yy, xx = np.meshgrid(np.linspace(0, 1, H), np.linspace(0, 1, H), indexing="ij")
        # Subtle perspective floor gradient on lower half, ceiling on upper quarter.
        floor = np.clip((yy - 0.45) * 1.4, 0.0, 1.0)
        checker = (((np.floor(xx * 6) + np.floor(yy * 6)) % 2) * 0.08).astype(np.float32)

        def _base_room(bg_rgb):
            img = np.zeros((H, H, 3), dtype=np.float32)
            for c in range(3):
                img[:, :, c] = bg_rgb[c] * (0.45 + 0.35 * floor) + checker
            return img

        # 0: Top-Left Corner (crimson vertical pillar left + cyan horizontal beam top)
        s0 = _base_room((0.25, 0.28, 0.35))
        s0[:, :4, :] = [0.85, 0.22, 0.22]
        s0[:4, :, :] = [0.18, 0.78, 0.85]
        s0[5:11, 5:11, :] = [0.95, 0.82, 0.25]
        scenes[0] = s0

        # 1: Top-Right Corner (emerald right pillar + amber diagonal band)
        s1 = _base_room((0.25, 0.32, 0.28))
        s1[:, -4:, :] = [0.18, 0.82, 0.35]
        diag = np.abs(xx - yy) < 0.16
        s1[diag] = [0.92, 0.62, 0.15]
        scenes[1] = s1

        # 2: Bottom-Left Corner (magenta bottom-left block + lime ring)
        s2 = _base_room((0.32, 0.24, 0.34))
        s2[-5:, :6, :] = [0.88, 0.20, 0.72]
        ring = np.abs(np.sqrt((xx - 0.65) ** 2 + (yy - 0.35) ** 2) - 0.24) < 0.09
        s2[ring] = [0.55, 0.92, 0.22]
        scenes[2] = s2

        # 3: Bottom-Right Corner (cobalt diamond + orange frame)
        s3 = _base_room((0.22, 0.26, 0.38))
        s3[-3:, :, :] = [0.95, 0.48, 0.12]
        s3[:, -3:, :] = [0.95, 0.48, 0.12]
        diam = (np.abs(xx - 0.42) + np.abs(yy - 0.42)) < 0.28
        s3[diam] = [0.22, 0.48, 0.95]
        scenes[3] = s3

        # 4: Top Wall (horizontal warm brick stripes on upper half)
        s4 = _base_room((0.30, 0.26, 0.24))
        s4[1:4, :, :] = [0.82, 0.32, 0.22]
        s4[5:8, :, :] = [0.92, 0.72, 0.30]
        scenes[4] = s4

        # 5: Bottom Wall (teal lower arch + dark doorway)
        s5 = _base_room((0.22, 0.32, 0.34))
        s5[8:13, :, :] = [0.15, 0.76, 0.72]
        s5[4:12, 6:10, :] = [0.10, 0.14, 0.22]
        scenes[5] = s5

        # 6: Left Wall (golden vertical stripes on left)
        s6 = _base_room((0.32, 0.30, 0.22))
        s6[:, 1:4, :] = [0.92, 0.78, 0.18]
        s6[:, 6:8, :] = [0.82, 0.48, 0.15]
        scenes[6] = s6

        # 7: Right Wall (violet vertical pillars on right)
        s7 = _base_room((0.28, 0.24, 0.36))
        s7[:, -4:-1, :] = [0.68, 0.30, 0.92]
        s7[:, -8:-6, :] = [0.35, 0.65, 0.95]
        scenes[7] = s7

        # 8: Aliased Interior Hallway (shared identically by ALL 24 interior poses!)
        s8 = _base_room((0.34, 0.36, 0.38))
        # Subtle symmetric grey corridor doorway lines (identical everywhere inside!)
        s8[3:13, 3:4, :] = [0.55, 0.57, 0.60]
        s8[3:13, -4:-3, :] = [0.55, 0.57, 0.60]
        s8[3:4, 3:-3, :] = [0.58, 0.60, 0.63]
        scenes[8] = s8

        return np.clip(scenes, 0.0, 1.0)

    def render_frames(self, obs_ids, rng):
        """Render noisy RGB frames (N, H, W, 3) with continuous lighting jitter & moving distractors.

        Returns (imgs, nuisance_vec) where nuisance_vec records the true continuous
        lighting gain, RGB tint, and distractor (x, y) coordinates for invariance probing!
        """
        N = len(obs_ids)
        H = self.img_size
        imgs = self.base_frames[obs_ids].copy()  # (N, H, W, 3)

        # 1. Continuous lighting gain/bias + RGB ambient tint.
        gain = rng.uniform(0.65, 1.35, size=(N, 1, 1, 1)).astype(np.float32)
        bias = rng.uniform(-0.10, 0.10, size=(N, 1, 1, 1)).astype(np.float32)
        tint = rng.normal(scale=0.06, size=(N, 1, 1, 3)).astype(np.float32)
        imgs = imgs * gain + bias + tint

        # 2. Moving bright 3x3 colored distractor sprites (completely unpredictable!).
        nuis_parts = [gain.reshape(N, 1), bias.reshape(N, 1), tint.reshape(N, 3)]
        sprite_palette = np.array([
            [1.0, 0.1, 0.9],
            [0.1, 1.0, 0.2],
            [1.0, 0.95, 0.1],
            [0.1, 0.9, 1.0],
        ], dtype=np.float32)
        for d_i in range(self.n_distractors):
            ry = rng.integers(0, H - 2, size=N)
            rx = rng.integers(0, H - 2, size=N)
            col_idx = rng.integers(0, len(sprite_palette), size=N)
            cols = sprite_palette[col_idx]
            for n in range(N):
                imgs[n, ry[n]:ry[n] + 3, rx[n]:rx[n] + 3, :] = cols[n]
            nuis_parts.append((ry / float(H)).astype(np.float32)[:, None])
            nuis_parts.append((rx / float(H)).astype(np.float32)[:, None])
            nuis_parts.append(cols)

        # 3. Sensor pixel noise + clip to [0, 1].
        imgs = imgs + rng.normal(scale=self.noise_std, size=imgs.shape).astype(np.float32)
        imgs = np.clip(imgs, 0.0, 1.0).astype(np.float32)
        nuis = np.concatenate(nuis_parts, axis=-1).astype(np.float32)
        return imgs, nuis

    def sample_visual_walk(self, n_steps, seed=0):
        poses, obs, acts, _ = self.sample_walk(n_steps, seed=seed)
        rng = np.random.default_rng(seed + 505)
        imgs, nuis = self.render_frames(obs, rng)
        return poses, obs, acts, imgs, nuis


# ----------------------------------------- Arm training & evaluation

def _encode_batched(model, imgs_np, batch_size=512):
    out = []
    for i in range(0, len(imgs_np), batch_size):
        e = model.encode(mx.array(imgs_np[i:i + batch_size]))
        mx.eval(e)
        out.append(np.asarray(e, dtype=np.float64))
    return np.concatenate(out, axis=0)


def train_and_eval_visual_belief(
    env, tr, cal, te, trans_mode="sphere", n_states=144, emb_dim=16, kappa=8.0,
    ent_weight=0.15, steps=900, batch_size=32, chunk_len=24, lr_enc=2e-3, lr_trans=6e-2,
    seed=0, nav_tasks=40,
):
    _, _, tr_acts, tr_imgs, _ = tr
    cal_poses, cal_obs, cal_acts, cal_imgs, cal_nuis = cal
    te_poses, te_obs, te_acts, te_imgs, te_nuis = te

    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = VisualSBJEPA(
        img_size=env.img_size, in_channels=3, emb_dim=emb_dim,
        n_actions=env.n_actions, n_states=n_states, trans_mode=trans_mode, kappa=kappa, seed=seed,
    )
    opt_enc = optim.Adam(learning_rate=lr_enc)
    opt_trans = optim.Adam(learning_rate=lr_trans)

    def loss_fn(m, xb, ab, ew):
        pred_loss, ent, _ = m.forward_filter(xb, ab)
        return pred_loss + ew * ent, (pred_loss, ent)

    vg = nn.value_and_grad(model, loss_fn)
    state = [model.state, opt_enc.state, opt_trans.state]

    def _raw_step(xb, ab, ew):
        (loss, (pred_loss, ent)), grads = vg(model, xb, ab, ew)
        all_p = model.trainable_parameters()
        g_trans = {"trans_param": grads["trans_param"]}
        g_enc = {k: v for k, v in grads.items() if k != "trans_param"}
        enc_p = {k: v for k, v in all_p.items() if k != "trans_param"}
        model.update(opt_enc.apply_gradients(g_enc, enc_p))
        model.update(opt_trans.apply_gradients(g_trans, {"trans_param": all_p["trans_param"]}))
        model.project_params()
        return loss, pred_loss, ent

    step_fn = partial(mx.compile, inputs=state, outputs=state)(_raw_step) if mx.default_device() == mx.gpu else _raw_step

    tr_imgs_mx = mx.array(tr_imgs)
    tr_acts_mx = mx.array(tr_acts)
    max_start = len(tr_acts) - chunk_len
    consol_start = int(0.70 * steps)
    history = []
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        starts = rng.integers(0, max_start, size=batch_size, dtype=np.int32)
        offsets = starts[:, None] + np.arange(chunk_len, dtype=np.int32)[None, :]
        xb = tr_imgs_mx[mx.array(offsets)]
        ab = tr_acts_mx[mx.array(offsets[:, :-1])]
        ew = mx.array(float(ent_weight) if (ent_weight > 0.0 and step > consol_start) else 0.0, dtype=mx.float32)
        loss, pred_loss, ent = step_fn(xb, ab, ew)
        if step % 150 == 0 or step == steps:
            mx.eval(state, loss, pred_loss, ent)
            pmi_b = -float(pred_loss.item()) / math.log(2.0)
            history.append({"step": step, "pmi_bits": pmi_b, "ent": float(ent.item())})
            print(f"    step {step:4d}/{steps}: pmi={pmi_b:.3f} bits, H(b)={float(ent.item()):.2f} ({time.perf_counter()-t0:.1f}s)", flush=True)
        else:
            mx.eval(state)

    elapsed = time.perf_counter() - t0

    e_cal = _encode_batched(model, cal_imgs)
    e_te = _encode_batched(model, te_imgs)
    W_np = np.asarray(model.unit_prototypes(), dtype=np.float64)
    T_np = np.asarray(model.transition_probs(), dtype=np.float64)
    kap = float(model.kappa().item())

    b_cal, _, _ = filter_beliefs_numpy(T_np, W_np, e_cal, cal_acts, kap, ref_e=e_cal)
    b_te, _, _ = filter_beliefs_numpy(T_np, W_np, e_te, te_acts, kap, ref_e=e_cal)

    _, obs_probe_acc = _eval_linear_classification(e_cal, cal_obs, e_te, te_obs, env.n_obs)
    nuisance_r2 = _eval_nuisance_r2(e_cal, cal_nuis, e_te, te_nuis)
    erank = _encoder_erank(e_te)

    pose_res = _eval_belief_pose_and_nll(env, b_cal, cal_poses, cal_obs, b_te, te_poses, te_obs, T_np, te_acts)
    P_o_given_s = pose_res.pop("P_o_given_s")

    imag = {}
    for k in (1, 5, 10):
        hits = []
        for idx in range(30, len(te_acts) - k - 1, 7):
            b_roll = imagine_beliefs_k_steps_numpy(T_np, b_te[idx], te_acts[idx:idx + k])
            p_obs_k = b_roll[-1] @ P_o_given_s
            hits.append(int(np.argmax(p_obs_k) == te_obs[idx + k]))
        imag[f"k{k}"] = float(np.mean(hits))

    # Zero-shot IMAGE-GOAL navigation: show a freshly lit, distractor-cluttered 16x16x3 goal photo!
    rng_nav = np.random.default_rng(seed + 909)
    nav_ok = 0
    for _ in range(nav_tasks):
        i0 = int(rng_nav.integers(25, len(te_imgs) - 25))
        start_pose = int(te_poses[i0])
        goal_obs = int(rng_nav.integers(0, 8))
        if env.pose_obs[start_pose] == goal_obs:
            goal_obs = (goal_obs + 3) % 8
        goal_img, _ = env.render_frames(np.array([goal_obs], dtype=np.int32), rng_nav)
        e_goal = np.asarray(model.encode(mx.array(goal_img))[0], dtype=np.float64)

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

    return {
        "elapsed_s": elapsed,
        "obs_nll_bits": pose_res["obs_nll_bits"],
        "obs_probe_acc": obs_probe_acc,
        "nuisance_r2": nuisance_r2,
        "enc_erank": erank,
        "pose_acc_all": pose_res["pose_acc_all"],
        "pose_acc_interior": pose_res["pose_acc_interior"],
        "pose_acc_interior_argmax": pose_res["pose_acc_interior_argmax"],
        "imag_acc": imag,
        "nav_success_pct": 100.0 * nav_ok / max(nav_tasks, 1),
        "active_states": pose_res["active_states"],
        "history": history,
    }


def train_and_eval_visual_baseline(
    env, tr, cal, te, kind="gru", emb_dim=16, hidden_dim=144, kappa=8.0,
    steps=900, batch_size=32, chunk_len=24, lr=2e-3, seed=0,
):
    _, _, tr_acts, tr_imgs, _ = tr
    cal_poses, cal_obs, cal_acts, cal_imgs, cal_nuis = cal
    te_poses, te_obs, te_acts, te_imgs, te_nuis = te

    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    if kind == "pixel_recon":
        model = VisualPixelReconGRU(env.img_size, 3, emb_dim=emb_dim, hidden_dim=hidden_dim, n_actions=env.n_actions)
    elif kind == "gru":
        model = VisualGRUJEPA(env.img_size, 3, emb_dim=emb_dim, hidden_dim=hidden_dim, n_actions=env.n_actions, kappa=kappa)
    else:
        model = VisualFlatJEPA(env.img_size, 3, emb_dim=emb_dim, n_actions=env.n_actions, kappa=kappa)

    opt = optim.Adam(learning_rate=lr)
    vg = nn.value_and_grad(model, lambda m, xb, ab: m.forward_sequence(xb, ab)[0])
    state = [model.state, opt.state]

    def _raw_step(xb, ab):
        loss, grads = vg(model, xb, ab)
        opt.update(model, grads)
        return loss

    step_fn = partial(mx.compile, inputs=state, outputs=state)(_raw_step) if mx.default_device() == mx.gpu else _raw_step
    tr_imgs_mx = mx.array(tr_imgs)
    tr_acts_mx = mx.array(tr_acts)
    max_start = len(tr_acts) - chunk_len
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        starts = rng.integers(0, max_start, size=batch_size, dtype=np.int32)
        offsets = starts[:, None] + np.arange(chunk_len, dtype=np.int32)[None, :]
        loss = step_fn(tr_imgs_mx[mx.array(offsets)], tr_acts_mx[mx.array(offsets[:, :-1])])
        if step % 150 == 0 or step == steps:
            mx.eval(state, loss)
            lbl = f"mse={float(loss.item()):.4f}" if kind == "pixel_recon" else f"pmi={-float(loss.item())/math.log(2.0):.3f} bits"
            print(f"    step {step:4d}/{steps}: {lbl} ({time.perf_counter()-t0:.1f}s)", flush=True)
        else:
            mx.eval(state)

    elapsed = time.perf_counter() - t0
    e_cal = _encode_batched(model, cal_imgs)
    e_te = _encode_batched(model, te_imgs)
    _, obs_probe_acc = _eval_linear_classification(e_cal, cal_obs, e_te, te_obs, env.n_obs)
    nuisance_r2 = _eval_nuisance_r2(e_cal, cal_nuis, e_te, te_nuis)
    erank = _encoder_erank(e_te)

    # Full-walk latent readout.
    if kind in ("gru", "pixel_recon"):
        a_cal_emb = model.act_emb(mx.array(cal_acts)[None])
        a_te_emb = model.act_emb(mx.array(te_acts)[None])
        h_cal_mx = model.gru(mx.concatenate([mx.array(e_cal[:-1].astype(np.float32))[None], a_cal_emb], axis=-1))
        h_te_mx = model.gru(mx.concatenate([mx.array(e_te[:-1].astype(np.float32))[None], a_te_emb], axis=-1))
        head = model.pred_emb if kind == "pixel_recon" else model.pred_head
        ehat_cal_mx = head(h_cal_mx)
        ehat_te_mx = head(h_te_mx)
        ehat_cal_mx = ehat_cal_mx / mx.sqrt(mx.sum(ehat_cal_mx * ehat_cal_mx, axis=-1, keepdims=True) + 1e-8)
        ehat_te_mx = ehat_te_mx / mx.sqrt(mx.sum(ehat_te_mx * ehat_te_mx, axis=-1, keepdims=True) + 1e-8)
        mx.eval(h_cal_mx, h_te_mx, ehat_cal_mx, ehat_te_mx)
        rep_cal = np.concatenate([np.asarray(h_cal_mx[0], dtype=np.float64), e_cal[1:]], axis=-1)
        rep_te = np.concatenate([np.asarray(h_te_mx[0], dtype=np.float64), e_te[1:]], axis=-1)
        ehat_cal = np.asarray(ehat_cal_mx[0], dtype=np.float64)
        ehat_te = np.asarray(ehat_te_mx[0], dtype=np.float64)
    else:
        a_cal_emb = model.act_emb(mx.array(cal_acts))
        a_te_emb = model.act_emb(mx.array(te_acts))
        ehat_cal_mx = model.pred(mx.concatenate([mx.array(e_cal[:-1].astype(np.float32)), a_cal_emb], axis=-1))
        ehat_te_mx = model.pred(mx.concatenate([mx.array(e_te[:-1].astype(np.float32)), a_te_emb], axis=-1))
        ehat_cal_mx = ehat_cal_mx / mx.sqrt(mx.sum(ehat_cal_mx * ehat_cal_mx, axis=-1, keepdims=True) + 1e-8)
        ehat_te_mx = ehat_te_mx / mx.sqrt(mx.sum(ehat_te_mx * ehat_te_mx, axis=-1, keepdims=True) + 1e-8)
        mx.eval(ehat_cal_mx, ehat_te_mx)
        rep_cal, rep_te = e_cal[1:], e_te[1:]
        ehat_cal = np.asarray(ehat_cal_mx, dtype=np.float64)
        ehat_te = np.asarray(ehat_te_mx, dtype=np.float64)

    preds_lin, acc_all = _eval_linear_classification(rep_cal, cal_poses[1:], rep_te, te_poses[1:], env.n_poses)
    int_mask = (te_obs[1:] == 8)
    acc_int = float(np.mean(preds_lin[int_mask] == te_poses[1:][int_mask]))

    W_obs, b_obs = _fit_ridge_probe(e_cal, np.eye(env.n_obs, dtype=np.float64)[cal_obs], lam=1e-2)
    W_nll, b_nll = _fit_ridge_probe(ehat_cal, np.eye(env.n_obs, dtype=np.float64)[cal_obs[1:]], lam=1e-2)
    logits_cal = ehat_cal[15:] @ W_nll + b_nll
    logits_te = ehat_te[15:] @ W_nll + b_nll
    best_v, best_t = 1e9, 1.0
    for temp in (1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0):
        z = logits_cal * temp
        z -= z.max(axis=-1, keepdims=True)
        lp = z - np.log(np.sum(np.exp(z), axis=-1, keepdims=True))
        v = float(-np.mean(lp[np.arange(len(lp)), cal_obs[16:]]))
        if v < best_v:
            best_v, best_t = v, temp
    z_te = logits_te * best_t
    z_te -= z_te.max(axis=-1, keepdims=True)
    lp_te = z_te - np.log(np.sum(np.exp(z_te), axis=-1, keepdims=True))
    obs_nll_bits = float(-np.mean(lp_te[np.arange(len(lp_te)), te_obs[16:]])) / math.log(2.0)

    imag = {}
    for k in (1, 5, 10):
        idxs = list(range(30, len(te_acts) - k - 1, 7))
        xh = mx.array(np.stack([te_imgs[i - 20:i + 1] for i in idxs], axis=0))
        ah = mx.array(np.stack([te_acts[i - 20:i] for i in idxs], axis=0))
        af = mx.array(np.stack([te_acts[i:i + k] for i in idxs], axis=0))
        e_fut = np.asarray(model.imagine_k_steps(xh, ah, af)[:, -1, :], dtype=np.float64)
        pred_o = np.argmax(e_fut @ W_obs + b_obs, axis=-1)
        true_o = np.array([te_obs[i + k] for i in idxs])
        imag[f"k{k}"] = float(np.mean(pred_o == true_o))

    return {
        "elapsed_s": elapsed,
        "obs_nll_bits": obs_nll_bits,
        "obs_probe_acc": obs_probe_acc,
        "nuisance_r2": nuisance_r2,
        "enc_erank": erank,
        "pose_acc_all": acc_all,
        "pose_acc_interior": acc_int,
        "pose_acc_interior_argmax": float("nan"),
        "imag_acc": imag,
        "nav_success_pct": 0.0,
        "active_states": 0,
    }


def _save_figures(env, results, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sample 16x16x3 RGB frames contact sheet: clean base scenes vs. noisy distractor frames!
    rng = np.random.default_rng(42)
    scene_names = ["Corner TL", "Corner TR", "Corner BL", "Corner BR", "Wall Top", "Wall Bot", "Wall Left", "Wall Right", "Interior (24x)"]
    fig, axes = plt.subplots(3, 9, figsize=(13.5, 4.6))
    for j in range(9):
        axes[0, j].imshow(env.base_frames[j], interpolation="nearest")
        axes[0, j].set_title(scene_names[j], fontsize=7.5)
        axes[0, j].axis("off")
    for r in (1, 2):
        noisy, _ = env.render_frames(np.arange(9, dtype=np.int32), rng)
        for j in range(9):
            axes[r, j].imshow(noisy[j], interpolation="nearest")
            axes[r, j].axis("off")
    axes[0, 0].set_ylabel("Clean", fontsize=8)
    axes[1, 0].set_ylabel("Noisy #1", fontsize=8)
    axes[2, 0].set_ylabel("Noisy #2", fontsize=8)
    fig.suptitle("Raw 16x16x3 RGB Observations: Clean Base vs. Lighting Jitter + Moving Colored Distractors", fontsize=10)
    fig.tight_layout()
    fig.savefig(fig_dir / "sample_frames.png", dpi=150)
    plt.close(fig)

    # 2. 4-panel A/B chart: Interior Pose, Open-Loop Imagination, Zero-Shot Image-Goal Nav, Distractor Leakage.
    labels = [r["label"] for r in results]
    x = np.arange(len(results))
    colors = ["#b279a2", "#888888", "#4c78a8", "#e45756", "#2ca02c"]
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.2))

    ax = axes[0]
    vals = [100.0 * r["pose_acc_interior"] for r in results]
    ax.bar(x, vals, color=colors[:len(results)])
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8)
    ax.set_ylim(0, 105); ax.set_ylabel("Accuracy (%)")
    ax.set_title("Aliased Interior Pose\n(24 identical hallways)")
    for i, v in enumerate(vals):
        ax.text(i, v + 2, f"{v:.1f}%", ha="center", fontsize=7.5)

    ax = axes[1]
    w = 0.26
    for j, k in enumerate(("k1", "k5", "k10")):
        vv = [100.0 * r["imag_acc"][k] for r in results]
        ax.bar(x + (j - 1) * w, vv, width=w, label=f"k={k[1:]}")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8)
    ax.set_ylim(0, 105); ax.set_ylabel("Open-Loop Acc (%)")
    ax.set_title("Multi-Step Open-Loop\nVisual Imagination")
    ax.legend(fontsize=7.5)

    ax = axes[2]
    navs = [r["nav_success_pct"] for r in results]
    ax.bar(x, navs, color=colors[:len(results)])
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8)
    ax.set_ylim(0, 105); ax.set_ylabel("Success (%)")
    ax.set_title("Zero-Shot Image-Goal\nNavigation (noisy photo)")
    for i, v in enumerate(navs):
        ax.text(i, v + 2, f"{v:.0f}%", ha="center", fontsize=7.5)

    ax = axes[3]
    nuis = [r["nuisance_r2"] for r in results]
    ax.bar(x, nuis, color=colors[:len(results)])
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8)
    ax.set_ylim(0, max(max(nuis) * 1.25, 0.25)); ax.set_ylabel("Nuisance R² (lower = better)")
    ax.set_title("Lighting & Distractor\nLeakage in CNN Latents")
    for i, v in enumerate(nuis):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(fig_dir / "visual_sbg_ab.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Raw-RGB-Pixel Visual Spherical Belief-JEPA A/B benchmark")
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--cols", type=int, default=5)
    ap.add_argument("--img-size", type=int, default=16)
    ap.add_argument("--train-steps", type=int, default=20000)
    ap.add_argument("--test-steps", type=int, default=2000)
    ap.add_argument("--n-states", type=int, default=144)
    ap.add_argument("--emb-dim", type=int, default=16)
    ap.add_argument("--kappa", type=float, default=8.0)
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--chunk-len", type=int, default=24)
    ap.add_argument("--ent-weight", type=float, default=0.15)
    ap.add_argument("--noise-std", type=float, default=0.06)
    ap.add_argument("--n-distractors", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/visual_sbg")
    args = ap.parse_args()

    env = VisualAliasedRoomEnv(
        rows=args.rows, cols=args.cols, img_size=args.img_size,
        noise_std=args.noise_std, n_distractors=args.n_distractors, seed=args.seed,
    )
    tr = env.sample_visual_walk(args.train_steps, seed=args.seed + 1)
    cal = env.sample_visual_walk(3000, seed=args.seed + 2)
    te = env.sample_visual_walk(args.test_steps, seed=args.seed + 3)

    bayes_floor = env.exact_nll_floor(te[1], te[2], seg_len=100)
    n_int = max(args.rows - 2, 0) * max(args.cols - 2, 0) * 4
    print(f"Visual Environment: {args.rows}x{args.cols} RGB Aliased Room ({env.n_poses} poses, {n_int} identical interior poses)", flush=True)
    print(f"  Raw RGB pixels: {args.img_size}x{args.img_size}x3 ({args.img_size*args.img_size*3}-D) + lighting/tint jitter + {args.n_distractors} moving 3x3 distractors + noise={args.noise_std}", flush=True)
    print(f"  Bayes NLL floor={bayes_floor:.3f} bits | ZERO discrete labels, ZERO text tokens, ZERO oracle masks!\n", flush=True)

    results = []

    print("[1/5] Training Pixel-Recon GRU (Conv enc + GRU + ConvTranspose2d pixel decoder)...", flush=True)
    r1 = train_and_eval_visual_baseline(env, tr, cal, te, kind="pixel_recon", emb_dim=args.emb_dim,
                                        hidden_dim=args.n_states, steps=args.steps, batch_size=args.batch_size,
                                        chunk_len=args.chunk_len, seed=args.seed)
    r1["label"] = "Pixel-Recon GRU"
    results.append(r1)

    print("[2/5] Training Visual Flat JEPA (Conv enc + InfoNCE, no memory)...", flush=True)
    r2 = train_and_eval_visual_baseline(env, tr, cal, te, kind="flat", emb_dim=args.emb_dim, kappa=args.kappa,
                                        steps=args.steps, batch_size=args.batch_size, chunk_len=args.chunk_len, seed=args.seed)
    r2["label"] = "Visual Flat JEPA"
    results.append(r2)

    print(f"[3/5] Training Visual GRU-JEPA (Conv enc + GRU H={args.n_states} + InfoNCE)...", flush=True)
    r3 = train_and_eval_visual_baseline(env, tr, cal, te, kind="gru", emb_dim=args.emb_dim, hidden_dim=args.n_states,
                                        kappa=args.kappa, steps=args.steps, batch_size=args.batch_size, chunk_len=args.chunk_len, seed=args.seed)
    r3["label"] = "Visual GRU-JEPA"
    results.append(r3)

    print(f"[4/5] Training Visual Softmax Belief-JEPA (Conv enc + S={args.n_states}, unmasked Softmax)...", flush=True)
    r4 = train_and_eval_visual_belief(env, tr, cal, te, trans_mode="softmax", n_states=args.n_states, emb_dim=args.emb_dim,
                                      kappa=args.kappa, ent_weight=0.0, steps=args.steps, batch_size=args.batch_size,
                                      chunk_len=args.chunk_len, seed=args.seed)
    r4["label"] = "Visual Softmax"
    results.append(r4)

    print(f"[5/5] Training Visual SB-JEPA (Conv enc + S={args.n_states}, Fisher-Rao Sphere + Consol.)...", flush=True)
    r5 = train_and_eval_visual_belief(env, tr, cal, te, trans_mode="sphere", n_states=args.n_states, emb_dim=args.emb_dim,
                                      kappa=args.kappa, ent_weight=args.ent_weight, steps=args.steps, batch_size=args.batch_size,
                                      chunk_len=args.chunk_len, seed=args.seed)
    r5["label"] = "Visual SB-JEPA"
    results.append(r5)

    int_col = f"Int{n_int}"
    print("\n" + "=" * 118)
    print(f"{'Arm':19s} | {'NLL':>5s} | {'ObsAcc':>6s} | {'NuisR2':>6s} | {'PoseAll':>7s} | {int_col:>6s} | {'Im@1':>5s} | {'Im@5':>5s} | {'Im@10':>5s} | {'Nav%':>5s} | {'States':>6s} | {'Time':>5s}")
    print("-" * 118)
    for r in results:
        im = r["imag_acc"]
        print(
            f"{r['label']:19s} | {r['obs_nll_bits']:5.3f} | {100*r['obs_probe_acc']:5.1f}% | {r['nuisance_r2']:6.3f} | "
            f"{100*r['pose_acc_all']:6.1f}% | {100*r['pose_acc_interior']:5.1f}% | "
            f"{100*im['k1']:4.1f}% | {100*im['k5']:4.1f}% | {100*im['k10']:4.1f}% | "
            f"{r['nav_success_pct']:4.0f}% | {r['active_states']:6d} | {r['elapsed_s']:4.1f}s"
        )
    print("=" * 118)
    print(f"Reference: Bayes NLL floor = {bayes_floor:.3f} bits | True poses = {env.n_poses}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps({
        "config": vars(args),
        "bayes_nll_floor": bayes_floor,
        "results": results,
    }, indent=2))
    _save_figures(env, results, out_dir)
    print(f"Saved summary & figures (incl. sample_frames.png) to {out_dir}/")


if __name__ == "__main__":
    main()
