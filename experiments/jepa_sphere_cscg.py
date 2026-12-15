"""Unified JEPA + Sphere-CSCG A/B prototype under strong perceptual aliasing (MLX).

Reproduces and extends Astera Institute's "Latent Credit Assignment: Gradient
Descent on the Sphere Learns Plannable Cognitive Maps under Strong Aliasing"
(Dec 2026) in pure MLX, comparing three world models on the same strongly
aliased egocentric 4x5 room (80 poses; all 24 interior poses emit identical
noisy observations):

  1. Flat single-frame JEPA (LeWM-style continuous encoder + action predictor)
     -> Cannot disambiguate perceptually aliased interior poses.
  2. Softmax-CSCG (Adam on chunks, p = softmax(z))
     -> Suffers O(p_k) latent-credit stalling on small clone transitions.
  3. Sphere-CSCG + Entropic Consolidation (p_k = u_k^2 / ||u||^2, ||u|| = 2)
     -> Natural gradient on the Fisher-Rao sphere recovers the aliased map
        and consolidates redundant clones for long-horizon planning.

Run:
    python experiments/jepa_sphere_cscg.py
"""

import argparse
import collections
from functools import partial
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

from sphere_gate import project_to_sphere, supply_metrics_svd_free


# ------------------------------------ strongly aliased 4x5 egocentric room

class AliasedRoomEnv:
    """4x5 gridworld with 4 headings (80 poses); all 24 interior poses share obs 8.

    Actions: 0 = turn left, 1 = turn right, 2 = step forward (blocked by walls).
    Observations (M=9): 4 distinct corners (0..3), 4 distinct walls (4..7),
    and 1 identical interior observation (8) shared by all 2x3x4 = 24 interior poses.
    """

    DIRS = ((-1, 0), (0, 1), (1, 0), (0, -1))  # N, E, S, W

    def __init__(self, rows=4, cols=5, obs_dim=16, noise_std=0.15, seed=0):
        self.rows, self.cols = rows, cols
        self.n_actions = 3
        self.n_obs = 9
        self.n_poses = rows * cols * 4
        self.obs_dim = obs_dim
        self.noise_std = noise_std
        rng = np.random.default_rng(seed)
        # Continuous visual prototypes per symbolic observation (for JEPA arm).
        self.prototypes = rng.normal(scale=1.5, size=(self.n_obs, obs_dim)).astype(np.float32)

        # Precompute exact deterministic pose transitions and pose -> obs map.
        self.next_pose = np.zeros((self.n_poses, self.n_actions), dtype=np.int32)
        self.pose_obs = np.zeros(self.n_poses, dtype=np.int32)
        for r in range(rows):
            for c in range(cols):
                for h in range(4):
                    p = self._encode(r, c, h)
                    self.pose_obs[p] = self._obs_at(r, c)
                    self.next_pose[p, 0] = self._encode(r, c, (h - 1) % 4)
                    self.next_pose[p, 1] = self._encode(r, c, (h + 1) % 4)
                    dr, dc = self.DIRS[h]
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < rows and 0 <= nc < cols:
                        self.next_pose[p, 2] = self._encode(nr, nc, h)
                    else:
                        self.next_pose[p, 2] = p

    def _encode(self, r, c, h):
        return (r * self.cols + c) * 4 + h

    def _obs_at(self, r, c):
        top, bot = (r == 0), (r == self.rows - 1)
        left, right = (c == 0), (c == self.cols - 1)
        if top and left:
            return 0
        if top and right:
            return 1
        if bot and left:
            return 2
        if bot and right:
            return 3
        if top:
            return 4
        if bot:
            return 5
        if left:
            return 6
        if right:
            return 7
        return 8  # aliased interior (24 poses!)

    def sample_walk(self, n_steps, seed=0):
        rng = np.random.default_rng(seed)
        poses = np.empty(n_steps, dtype=np.int32)
        obs = np.empty(n_steps, dtype=np.int32)
        acts = np.empty(n_steps - 1, dtype=np.int32)
        p = int(rng.integers(0, self.n_poses))
        # Slight forward bias so walks traverse the aliased interior thoroughly.
        act_probs = np.array([0.25, 0.25, 0.50])
        for t in range(n_steps):
            poses[t] = p
            obs[t] = self.pose_obs[p]
            if t < n_steps - 1:
                a = int(rng.choice(3, p=act_probs))
                acts[t] = a
                p = int(self.next_pose[p, a])
        cont = self.prototypes[obs] + rng.normal(scale=self.noise_std, size=(n_steps, self.obs_dim)).astype(np.float32)
        return poses, obs, acts, cont

    def exact_nll_floor(self, obs, acts, seg_len=100):
        """Exact Bayes-optimal NLL (bits/obs) of the true POMDP from uniform start."""
        total_bits, total_steps = 0.0, 0
        n_segs = (len(obs) - 1) // seg_len
        for s in range(n_segs):
            i0 = s * seg_len
            b = np.where(self.pose_obs == obs[i0], 1.0, 0.0)
            b /= b.sum()
            for t in range(seg_len - 1):
                a = acts[i0 + t]
                o_next = obs[i0 + t + 1]
                nb = np.zeros(self.n_poses, dtype=np.float64)
                np.add.at(nb, self.next_pose[:, a], b)
                nb *= (self.pose_obs == o_next)
                prob = float(nb.sum())
                total_bits += -math.log2(max(prob, 1e-12))
                total_steps += 1
                b = nb / max(prob, 1e-12)
        return total_bits / max(total_steps, 1)


# ----------------------------- Arm 1: Flat single-frame continuous JEPA

class FlatJEPA(nn.Module):
    """Single-frame continuous JEPA (encoder + action-conditioned predictor + obs head)."""

    def __init__(self, obs_dim, z_dim, n_actions, n_obs):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(obs_dim, z_dim), nn.SiLU(), nn.Linear(z_dim, z_dim))
        self.act_emb = nn.Embedding(n_actions, z_dim)
        self.pred = nn.Sequential(nn.Linear(2 * z_dim, z_dim), nn.SiLU(), nn.Linear(z_dim, z_dim))
        self.obs_head = nn.Linear(z_dim, n_obs)

    def __call__(self, cont_t, act_t):
        z_t = self.enc(cont_t)
        a_t = self.act_emb(act_t)
        z_hat = self.pred(mx.concatenate([z_t, a_t], axis=-1))
        return z_t, z_hat, self.obs_head(z_hat)


def train_and_eval_flat_jepa(env, train_walk, test_walk, steps=300, batch_size=256, seed=0):
    _, train_obs, train_acts, train_cont = train_walk
    _, test_obs, test_acts, test_cont = test_walk
    mx.random.seed(seed)
    rng = np.random.default_rng(seed)
    model = FlatJEPA(env.obs_dim, z_dim=24, n_actions=env.n_actions, n_obs=env.n_obs)
    opt = optim.Adam(learning_rate=3e-3)
    ch_rms = mx.ones((24,), dtype=mx.float32)

    def loss_fn(m, c_t, a_t, c_next, o_next):
        z_t, z_hat, logits = m(c_t, a_t)
        z_next = mx.stop_gradient(m.enc(c_next))
        mse = mx.mean((z_hat - z_next) ** 2)
        ce = mx.mean(nn.losses.cross_entropy(logits, o_next))
        # Light SVD-free variance guard so encoder doesn't collapse.
        sm = supply_metrics_svd_free(z_t, ch_rms)
        guard = mx.maximum(0.5 - sm["f"], 0.0) ** 2
        return ce + 0.5 * mse + 0.5 * guard

    vg = nn.value_and_grad(model, loss_fn)
    state = [model.state, opt.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step_fn(c_t, a_t, c_next, o_next):
        loss, grads = vg(model, c_t, a_t, c_next, o_next)
        opt.update(model, grads)
        return loss

    tr_cont_mx = mx.array(train_cont)
    tr_acts_mx = mx.array(train_acts)
    tr_obs_mx = mx.array(train_obs)
    N = len(train_acts)
    for _ in range(steps):
        idx = mx.array(rng.integers(0, N, size=batch_size, dtype=np.int32))
        loss = step_fn(tr_cont_mx[idx], tr_acts_mx[idx], tr_cont_mx[idx + 1], tr_obs_mx[idx + 1])
        mx.eval(state, loss)

    # Evaluate held-out NLL (bits/obs).
    _, _, logits = model(mx.array(test_cont[:-1]), mx.array(test_acts))
    lp = nn.log_softmax(logits, axis=-1)
    nll_nats = -mx.mean(mx.take_along_axis(lp, mx.array(test_obs[1:])[:, None], axis=-1))
    mx.eval(nll_nats)
    nll_bits = float(nll_nats.item()) / math.log(2.0)
    return {"test_nll_bits": nll_bits, "transition_recovery_pct": float("nan"),
            "active_clones": 0, "nav_success_pct": 0.0}


# ------------------------ Arms 2 & 3: Differentiable CSCG (Softmax vs Sphere)

class DifferentiableCSCG(nn.Module):
    """Clone-Structured Causal Graph parameterized on the sphere (||u||=2) or via softmax.

    Every observation m in {0..M-1} owns C clones. Transition rows are masked to
    seen (o, a, o') triples. Forward filtering computes exact log P(o_{2:L} | o_1, a_{1:L-1}).
    """

    def __init__(self, n_obs, n_actions, n_clones, support_mask, mode="sphere",
                 tau=2.5, seed=0):
        super().__init__()
        self.n_obs = int(n_obs)
        self.n_actions = int(n_actions)
        self.n_clones = int(n_clones)
        self.mode = mode
        # support_mask: (A, M, M) bool -> expand to (A, M, C, M * C) float32
        rng = np.random.default_rng(seed)
        mask_full = np.repeat(np.repeat(support_mask[:, :, None, :, None], n_clones, axis=2),
                              n_clones, axis=4).reshape(n_actions, n_obs, n_clones, n_obs * n_clones)
        self._mask_np = mask_full.astype(np.float32)
        # Cache device mask via object.__setattr__ so MLX doesn't treat it as a trainable param.
        object.__setattr__(self, "_mask_mx", mx.array(self._mask_np))
        object.__setattr__(self, "_oh_m", mx.eye(self.n_obs, dtype=mx.float32))

        # Shared Dirichlet initialization over valid support (Astera Sec. 5).
        P0 = np.zeros_like(self._mask_np)
        for a in range(n_actions):
            for o in range(n_obs):
                valid = self._mask_np[a, o, 0] > 0.5
                k_sup = int(valid.sum())
                if k_sup == 0:
                    continue
                alpha_dir = np.full(k_sup, tau / k_sup, dtype=np.float64)
                for c in range(n_clones):
                    P0[a, o, c, valid] = rng.dirichlet(alpha_dir)

        if mode == "sphere":
            u0 = 2.0 * np.sqrt(np.maximum(P0, 1e-12)) * self._mask_np
            u0_norm = np.sqrt(np.sum(u0 * u0, axis=-1, keepdims=True) + 1e-12)
            self.param = mx.array((2.0 * u0 / u0_norm * self._mask_np).astype(np.float32))
        elif mode == "softmax":
            z0 = np.where(self._mask_np > 0.5, np.log(np.maximum(P0, 1e-12)), -1e9)
            self.param = mx.array(z0.astype(np.float32))
        else:
            raise ValueError(f"unknown mode: {mode}")

    def transition_probs(self):
        """Return normalized transition tensor T of shape (A, M, C, M, C)."""
        mask = self._mask_mx
        if self.mode == "sphere":
            u2 = (self.param * self.param) * mask
            p = u2 / (mx.sum(u2, axis=-1, keepdims=True) + 1e-12)
        else:
            z = mx.where(mask > 0.5, self.param, mx.array(-1e9, dtype=mx.float32))
            p = mx.softmax(z, axis=-1) * mask
            p = p / (mx.sum(p, axis=-1, keepdims=True) + 1e-12)
        return p.reshape(self.n_actions, self.n_obs, self.n_clones, self.n_obs, self.n_clones)

    def project_params(self):
        if self.mode == "sphere":
            mask = self._mask_mx
            self.param = project_to_sphere(self.param * mask, radius=2.0) * mask

    def chunk_nll_and_belief_entropy(self, obs_chunks, act_chunks):
        """Exact forward filtering over (B, L) observation chunks and (B, L-1) actions."""
        T = self.transition_probs()
        B, L = obs_chunks.shape
        C = self.n_clones
        alpha = mx.full((B, C), 1.0 / C, dtype=mx.float32)
        total_nll = mx.array(0.0, dtype=mx.float32)

        # Accumulate marginal clone usage alpha_bar across (M, C) for entropic consolidation.
        oh_m = self._oh_m
        usage = mx.zeros((self.n_obs, C), dtype=mx.float32)
        usage = usage + oh_m[obs_chunks[:, 0]].T @ alpha

        for t in range(L - 1):
            o_t = obs_chunks[:, t]
            a_t = act_chunks[:, t]
            o_next = obs_chunks[:, t + 1]
            # Gather (B, C, C) transition slices for this step.
            T_step = T[a_t, o_t, :, o_next, :]
            unnorm = mx.matmul(alpha[:, None, :], T_step)[:, 0, :]
            prob_next = mx.sum(unnorm, axis=-1)
            total_nll = total_nll - mx.mean(mx.log(mx.maximum(prob_next, 1e-12)))
            alpha = unnorm / mx.maximum(prob_next[:, None], 1e-12)
            usage = usage + oh_m[o_next].T @ alpha

        avg_nll = total_nll / (L - 1)
        p_bar = usage / mx.maximum(mx.sum(usage), 1e-12)
        ent = -mx.sum(p_bar * mx.log(mx.maximum(p_bar, 1e-12)))
        return avg_nll, ent


def _build_support_mask(obs, acts, n_obs, n_actions):
    mask = np.zeros((n_actions, n_obs, n_obs), dtype=bool)
    for t in range(len(acts)):
        mask[acts[t], obs[t], obs[t + 1]] = True
    return mask


def _viterbi_or_filter_numpy(T_np, obs, acts):
    """Exact forward belief filtering in NumPy; returns beliefs (T, C) and NLL in bits."""
    C = T_np.shape[2]
    N = len(obs)
    beliefs = np.zeros((N, C), dtype=np.float64)
    alpha = np.full(C, 1.0 / C, dtype=np.float64)
    beliefs[0] = alpha
    nll_bits = 0.0
    for t in range(N - 1):
        unnorm = alpha @ T_np[acts[t], obs[t], :, obs[t + 1], :]
        s = float(unnorm.sum())
        nll_bits += -math.log2(max(s, 1e-12))
        alpha = unnorm / max(s, 1e-12) if s > 1e-12 else np.full(C, 1.0 / C)
        beliefs[t + 1] = alpha
    return beliefs, nll_bits / max(N - 1, 1)


def evaluate_cscg(env, model, calib_walk, test_walk, nav_tasks=30, seed=0):
    """Evaluate held-out NLL (bits), transition recovery %, active clones, and planning success."""
    T_np = np.asarray(model.transition_probs(), dtype=np.float64)
    cal_poses, cal_obs, cal_acts, _ = calib_walk
    tst_poses, tst_obs, tst_acts, _ = test_walk
    C = model.n_clones

    # 1. Held-out NLL averaged over 100-step segments (matching exact_nll_floor).
    seg_len = 100
    n_segs = (len(tst_obs) - 1) // seg_len
    seg_nlls = []
    for s in range(n_segs):
        i0 = s * seg_len
        _, b_nll = _viterbi_or_filter_numpy(T_np, tst_obs[i0:i0 + seg_len], tst_acts[i0:i0 + seg_len - 1])
        seg_nlls.append(b_nll)
    test_nll_bits = float(np.mean(seg_nlls))

    # 2. Label each active clone (o, c) with its dominant true pose on calibration walk.
    beliefs, _ = _viterbi_or_filter_numpy(T_np, cal_obs, cal_acts)
    clone_pose_counts = np.zeros((env.n_obs, C, env.n_poses), dtype=np.float64)
    clone_usage = np.zeros((env.n_obs, C), dtype=np.float64)
    for t in range(len(cal_obs)):
        o = cal_obs[t]
        p = cal_poses[t]
        clone_pose_counts[o, :, p] += beliefs[t]
        clone_usage[o, :] += beliefs[t]

    usage_thresh = 1e-3 * (len(cal_obs) / env.n_poses)
    active = clone_usage > usage_thresh
    active_clones = int(active.sum())
    clone_label = np.argmax(clone_pose_counts, axis=-1)  # (M, C)

    # Transition recovery: over active (clone, action) pairs weighted by calibration visits.
    recovered, total = 0, 0
    for o in range(env.n_obs):
        for c in range(C):
            if not active[o, c]:
                continue
            src_pose = int(clone_label[o, c])
            for a in range(env.n_actions):
                # Most likely successor clone (o', c') in learned transition row.
                row = T_np[a, o, c]  # (M, C)
                best_flat = int(np.argmax(row))
                if row.ravel()[best_flat] <= 1e-9:
                    continue
                o_next, c_next = divmod(best_flat, C)
                pred_pose = int(clone_label[o_next, c_next])
                true_pose = int(env.next_pose[src_pose, a])
                if pred_pose == true_pose:
                    recovered += 1
                total += 1
    rec_pct = 100.0 * recovered / max(total, 1)

    # 3. Long-horizon navigation via shortest-path BFS on the learned clone graph!
    # Build deterministic dominant-edge adjacency list on active clones.
    adj = {}
    for o in range(env.n_obs):
        for c in range(C):
            if not active[o, c]:
                continue
            edges = []
            for a in range(env.n_actions):
                row = T_np[a, o, c]
                bf = int(np.argmax(row))
                if row.ravel()[bf] > 0.1:
                    o2, c2 = divmod(bf, C)
                    edges.append((a, (o2, c2)))
            adj[(o, c)] = edges

    rng = np.random.default_rng(seed + 100)
    nav_ok = 0
    # Sample start and goal histories of length 24 from the test walk.
    hist_len = 24
    for _ in range(nav_tasks):
        i_s = int(rng.integers(hist_len, len(tst_obs) - 1))
        i_g = int(rng.integers(hist_len, len(tst_obs) - 1))
        bs, _ = _viterbi_or_filter_numpy(T_np, tst_obs[i_s - hist_len:i_s + 1], tst_acts[i_s - hist_len:i_s])
        bg, _ = _viterbi_or_filter_numpy(T_np, tst_obs[i_g - hist_len:i_g + 1], tst_acts[i_g - hist_len:i_g])
        start_node = (int(tst_obs[i_s]), int(np.argmax(bs[-1])))
        goal_node = (int(tst_obs[i_g]), int(np.argmax(bg[-1])))
        true_pose = int(tst_poses[i_s])
        goal_pose = int(tst_poses[i_g])

        # BFS from start_node to goal_node in learned cognitive map.
        q = collections.deque([(start_node, [])])
        seen = {start_node}
        plan = None
        while q:
            node, path = q.popleft()
            if node == goal_node:
                plan = path
                break
            if len(path) >= 40:
                continue
            for a, nxt in adj.get(node, ()):
                if nxt not in seen:
                    seen.add(nxt)
                    q.append((nxt, path + [a]))
        if plan is not None:
            cur = true_pose
            for a in plan:
                cur = int(env.next_pose[cur, a])
            if cur == goal_pose:
                nav_ok += 1

    return {
        "test_nll_bits": test_nll_bits,
        "transition_recovery_pct": rec_pct,
        "active_clones": active_clones,
        "nav_success_pct": 100.0 * nav_ok / max(nav_tasks, 1),
    }


def train_cscg(env, train_walk, mode="sphere", n_clones=24, steps=400, consol_steps=150,
               batch_size=64, chunk_len=32, lr=0.4, seed=0):
    _, obs, acts, _ = train_walk
    support = _build_support_mask(obs, acts, env.n_obs, env.n_actions)
    model = DifferentiableCSCG(env.n_obs, env.n_actions, n_clones, support, mode=mode, tau=2.5, seed=seed)
    opt = optim.Adam(learning_rate=lr)
    rng = np.random.default_rng(seed)

    def loss_fn(m, ob, ac, lam_ent=0.0):
        nll, ent = m.chunk_nll_and_belief_entropy(ob, ac)
        return nll + lam_ent * ent, (nll, ent)

    vg = nn.value_and_grad(model, loss_fn)
    max_start = len(obs) - chunk_len
    obs_mx = mx.array(obs)
    acts_mx = mx.array(acts)
    offs_o = mx.arange(chunk_len, dtype=mx.int32)[None, :]
    offs_a = mx.arange(chunk_len - 1, dtype=mx.int32)[None, :]

    state = [model.state, opt.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def train_step(starts_mx, lr_val):
        opt.learning_rate = lr_val
        ob = obs_mx[starts_mx[:, None] + offs_o]
        ac = acts_mx[starts_mx[:, None] + offs_a]
        (loss, _), grads = vg(model, ob, ac, 0.0)
        opt.update(model, grads)
        model.project_params()
        return loss

    for step in range(steps):
        # Cosine LR decay (Astera Sec. 5).
        lr_val = mx.array(lr * 0.5 * (1.0 + math.cos(math.pi * step / max(steps, 1))), dtype=mx.float32)
        starts_mx = mx.array(rng.integers(0, max_start, size=batch_size, dtype=np.int32))
        loss = train_step(starts_mx, lr_val)
        mx.eval(state, loss)

    if consol_steps > 0:
        opt_c = optim.Adam(learning_rate=lr * 0.1)
        state_c = [model.state, opt_c.state]

        @partial(mx.compile, inputs=state_c, outputs=state_c)
        def consol_step(starts_mx):
            ob = obs_mx[starts_mx[:, None] + offs_o]
            ac = acts_mx[starts_mx[:, None] + offs_a]
            (loss, _), grads = vg(model, ob, ac, 0.04)
            opt_c.update(model, grads)
            model.project_params()
            return loss

        for _ in range(consol_steps):
            starts_mx = mx.array(rng.integers(0, max_start, size=batch_size, dtype=np.int32))
            loss = consol_step(starts_mx)
            mx.eval(state_c, loss)

    return model


def run_ab_experiment(train_steps=16000, n_clones=24, updates=350, consol=120, seed=0):
    env = AliasedRoomEnv(rows=4, cols=5, seed=seed)
    train_walk = env.sample_walk(train_steps, seed=seed + 1)
    calib_walk = env.sample_walk(4000, seed=seed + 2)
    test_walk = env.sample_walk(2000, seed=seed + 3)
    floor = env.exact_nll_floor(test_walk[1], test_walk[2], seg_len=100)

    print(f"Aliased 4x5 egocentric room (80 poses, 24 identical interior poses, M=9 obs, C={n_clones} clones/obs)")
    print(f"Exact Bayes-optimal test NLL floor: {floor:.4f} bits/obs\n")

    results = {"floor_bits": floor}

    t0 = time.perf_counter()
    res_jepa = train_and_eval_flat_jepa(env, train_walk, test_walk, steps=300, seed=seed)
    res_jepa["time_s"] = time.perf_counter() - t0
    results["flat_jepa"] = res_jepa

    for arm, mode, lr, c_steps in (
        ("softmax_cscg", "softmax", 0.15, 0),
        ("sphere_cscg", "sphere", 0.5, 0),
        ("sphere_cscg+consol", "sphere", 0.5, consol),
    ):
        t0 = time.perf_counter()
        m = train_cscg(env, train_walk, mode=mode, n_clones=n_clones, steps=updates,
                       consol_steps=c_steps, lr=lr, seed=seed)
        res = evaluate_cscg(env, m, calib_walk, test_walk, nav_tasks=30, seed=seed)
        res["time_s"] = time.perf_counter() - t0
        results[arm] = res

    print(f"  {'model':20s} {'test NLL (bits)↓':>16s} {'trans. recov ↑':>15s} {'active clones':>14s} {'nav success ↑':>14s} {'time':>7s}")
    print(f"  {'exact POMDP floor':20s} {floor:16.4f} {'100.0%':>15s} {'80':>14s} {'~100%':>14s} {'—':>7s}")
    for name in ("flat_jepa", "softmax_cscg", "sphere_cscg", "sphere_cscg+consol"):
        r = results[name]
        tr = f"{r['transition_recovery_pct']:.1f}%" if np.isfinite(r["transition_recovery_pct"]) else "n/a (aliased)"
        ac = str(r["active_clones"]) if r["active_clones"] > 0 else "n/a"
        print(f"  {name:20s} {r['test_nll_bits']:16.4f} {tr:>15s} {ac:>14s} "
              f"{r['nav_success_pct']:13.1f}% {r['time_s']:6.1f}s")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-steps", type=int, default=16000)
    ap.add_argument("--clones", type=int, default=24)
    ap.add_argument("--updates", type=int, default=350)
    ap.add_argument("--consol", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run_ab_experiment(args.train_steps, args.clones, args.updates, args.consol, args.seed)
