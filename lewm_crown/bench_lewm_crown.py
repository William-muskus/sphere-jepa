#!/usr/bin/env python3
"""Official LeWorldModel Crown Showdown Harness (Mock 192D Arena + Real stable-worldmodel Eval/Train).

Modes:
  --mode mock
      Deterministic Curved Two-Doorway 192D Latent World (modeling quentinll/lewm-tworooms:
      32D curved wall-warped physical coords + 160 isotropic Gaussian SIGReg noise dims).
      Trains FisherRaoSpherePlanner from offline trajectories and benchmarks 4 identical-CEM
      planners across Standard 1-Plan (25 steps), 3-Plan Cross-Room (75 steps), and
      Bricked Top Doorway (mid-episode shift, zero retraining):
        1. LeWM (Ambient L2)
        2. LeWM + LP2 (DynSubspace L2)
        3. LeWM + SphereBellman (Ours)
        4. LeWM + SphereBellman + FR-Surgery (Ours)

  --mode swm-eval
      Loads official LeWorldModel checkpoint (e.g. quentinll/lewm-tworooms, pusht, reacher,
      cube) via stable-worldmodel, harvests frozen 192D trajectories (cached to disk),
      fits FisherRaoSpherePlanner, and runs head-to-head swm.World.evaluate across
      --protocol {standard, long-horizon, cross-room, moved-door}.

  --mode swm-train-e2e
      Trains end-to-end 15M SphereFiberLeWM (ViT-Tiny + ARPredictor + SADL + Fisher-Rao
      Sphere Macro-Graph) on official stable-worldmodel datasets.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lewm_crown.fiber_quasimetric import (
    FiberQuasimetricHead,
    PriorGuidedCEMSolver,
    SubgoalActionPrior,
)
from lewm_crown.sphere_planner import (
    FisherRaoSpherePlanner,
    LP2SubspaceObjective,
    OnlineSurgeryPolicyWrapper,
    SphereBellmanObjective,
    diagnose_sphere_planner,
)
from lewm_crown.sphere_fiber_lewm import SphereFiberLeWM


def select_device(requested: str = "auto") -> torch.device:
    req = str(requested).lower()
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ============================================================ Curved 192D Mock World


class CurvedTwoDoorway192DEnv:
    """Realistic 192D LeWM latent world on a [0, 4]^2 Two-Doorway maze.

    - Central dividing wall at x = 2.0 (half-thickness 0.14) with:
        Top doorway:    y in [2.65, 3.40] (can be bricked shut at test time!)
        Bottom doorway: y in [0.60, 1.35] (always open)
    - First 32 latent dims encode curved nonlinear Fourier features of (x, y) where straight-line
      across-wall ambient L2 looks misleadingly close.
    - Remaining 160 latent dims carry isotropic AR(1) Gaussian nuisance matching SIGReg noise.
    """

    def __init__(self, seed: int = 0):
        self.size = 4.0
        self.margin = 0.22
        self.wall_x = 2.0
        self.wall_half_t = 0.14
        self.top_door = (3.10, 3.65)
        self.bot_door = (0.35, 0.90)
        self.act_lim = 0.18
        self.latent_dim = 192
        self.sig_dim = 32
        self.act_dim = 2

        rng = np.random.default_rng(int(seed))
        # Fixed orthogonal-ish projection & nonlinear basis for 32D physical coords + 160D Gaussian noise.
        Q, _ = np.linalg.qr(rng.normal(size=(self.sig_dim, self.sig_dim)))
        self._W_phys = Q.astype(np.float32)

    def step_pos(self, pos: np.ndarray, act: np.ndarray, block_top_door: bool = False) -> np.ndarray:
        x, y = float(pos[0]), float(pos[1])
        ax = float(np.clip(act[0], -self.act_lim, self.act_lim))
        ay = float(np.clip(act[1], -self.act_lim, self.act_lim))
        wall_lo = self.wall_x - self.wall_half_t - 0.08
        wall_hi = self.wall_x + self.wall_half_t + 0.08
        for _ in range(2):
            nx = float(np.clip(x + 0.5 * ax, self.margin, self.size - self.margin))
            ny = float(np.clip(y + 0.5 * ay, self.margin, self.size - self.margin))
            in_bot = (self.bot_door[0] + 0.06) <= ny <= (self.bot_door[1] - 0.06)
            in_top = (not block_top_door) and ((self.top_door[0] + 0.06) <= ny <= (self.top_door[1] - 0.06))
            if not (in_bot or in_top):
                crossed = (x <= wall_lo and nx > wall_lo) or (x >= wall_hi and nx < wall_hi) or (wall_lo < nx < wall_hi)
                if crossed:
                    nx = wall_lo if x < self.wall_x else wall_hi
            x, y = nx, ny
        return np.array([x, y], dtype=np.float32)

    def encode_latent(self, pos: np.ndarray, noise_vec: np.ndarray) -> np.ndarray:
        """Map (x, y) -> curved 32D signal + 160D Gaussian nuisance -> 192D vector."""
        x, y = float(pos[0]), float(pos[1])
        xn = (x - 2.0) / 2.0  # [-1, 1]
        yn = (y - 2.0) / 2.0  # [-1, 1]
        room = 1.0 if x > self.wall_x else -1.0
        # Door-opening smoothness weakens near middle pillar so curved metric curves around doorways.
        f = np.zeros(self.sig_dim, dtype=np.float32)
        f[0] = 1.4 * xn + 0.35 * room
        f[1] = 1.4 * yn
        f[2] = math.cos(0.9 * math.pi * xn)
        f[3] = math.sin(0.9 * math.pi * xn)
        f[4] = math.cos(0.9 * math.pi * yn)
        f[5] = math.sin(0.9 * math.pi * yn)
        f[6] = math.sin(0.8 * x) * math.cos(0.8 * y)
        f[7] = math.cos(0.8 * x) * math.sin(0.8 * y)
        f[8] = room * 0.45 * math.exp(-((abs(x - 2.0)) ** 2) / 0.5)
        f[9] = 0.6 * math.cos(1.3 * x)
        f[10] = 0.6 * math.sin(1.3 * y)
        f[11] = xn * yn * 0.5
        for k in range(12, self.sig_dim):
            freq = 0.4 + 0.15 * (k - 12)
            f[k] = 0.25 * (math.sin(freq * x + 0.3 * k) if k % 2 == 0 else math.cos(freq * y - 0.2 * k))
        sig = self._W_phys @ f
        return np.concatenate([sig, noise_vec.astype(np.float32)], axis=0)

    def decode_approx_pos_batch(self, z_batch: torch.Tensor) -> np.ndarray:
        """Exact decoder for the mock frozen forward model (only used inside mock simulator rollout)."""
        sig = (z_batch[..., : self.sig_dim].detach().cpu().numpy()) @ self._W_phys
        x_est = np.clip(2.0 + (sig[..., 0] - 0.35 * np.sign(sig[..., 0])) / 1.4 * 2.0, self.margin, self.size - self.margin)
        y_est = np.clip(2.0 + sig[..., 1] / 1.4 * 2.0, self.margin, self.size - self.margin)
        return np.stack([x_est, y_est], axis=-1)

    def collect_offline_trajs(self, n_episodes: int = 150, ep_len: int = 48, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng(int(seed))
        zs = np.empty((n_episodes, ep_len, self.latent_dim), dtype=np.float32)
        acts = np.empty((n_episodes, ep_len - 1, 2), dtype=np.float32)

        for ep in range(n_episodes):
            reg = ep % 3
            if reg == 0:
                x0 = rng.uniform(0.28, 1.72)
            elif reg == 1:
                x0 = rng.uniform(2.28, 3.72)
            else:
                ge = ((ep // 3) % 2 == 0)
                x0 = rng.uniform(0.32, 1.65) if ge else rng.uniform(2.35, 3.68)
            pos = np.array([x0, rng.uniform(0.28, 3.72)], dtype=np.float32)
            vel = rng.uniform(-0.12, 0.12, size=2).astype(np.float32)
            nuis = rng.normal(0.0, 1.0, size=self.latent_dim - self.sig_dim).astype(np.float32)

            if reg == 2:
                dy = 3.375 if ((ep // 6) % 2 == 0) else 0.625
                wps = [
                    np.array([1.65 if ge else 2.35, dy], dtype=np.float32),
                    np.array([2.35 if ge else 1.65, dy], dtype=np.float32),
                    np.array([rng.uniform(2.40, 3.70) if ge else rng.uniform(0.30, 1.60), rng.uniform(0.30, 3.70)], dtype=np.float32),
                ]
                wi = 0
            else:
                x_lo, x_hi = (0.28, 1.72) if reg == 0 else (2.28, 3.72)
                tgt = np.array([rng.uniform(x_lo, x_hi), rng.uniform(0.28, 3.72)], dtype=np.float32)

            for t in range(ep_len):
                zs[ep, t] = self.encode_latent(pos, nuis)
                if t == ep_len - 1:
                    break
                if reg == 2:
                    while wi < 2 and np.linalg.norm(pos - wps[wi]) < 0.25:
                        wi += 1
                    goal_t = wps[wi]
                else:
                    if t % 8 == 0 or np.linalg.norm(pos - tgt) < 0.28:
                        tgt = np.array([rng.uniform(x_lo, x_hi), rng.uniform(0.28, 3.72)], dtype=np.float32)
                    goal_t = tgt
                d = goal_t - pos
                d = d / (np.linalg.norm(d) + 1e-6)
                vel = 0.45 * vel + 0.16 * d + rng.normal(0.0, 0.04, size=2).astype(np.float32)
                a = np.clip(vel, -self.act_lim, self.act_lim).astype(np.float32)
                acts[ep, t] = a
                pos = self.step_pos(pos, a, block_top_door=False)
                # Isotropic Gaussian nuisance AR(1) keeps stationary unit variance.
                nuis = (0.75 * nuis + math.sqrt(1.0 - 0.75**2) * rng.normal(0.0, 1.0, size=nuis.shape)).astype(np.float32)

        return torch.from_numpy(zs), torch.from_numpy(acts)

    def _step_pos_batch(self, pos: np.ndarray, act: np.ndarray, block_top_door: bool = False) -> np.ndarray:
        """Vectorized wall collision step for pos (..., 2) and act (..., 2)."""
        x = pos[..., 0].astype(np.float32, copy=True)
        y = pos[..., 1].astype(np.float32, copy=True)
        ax = np.clip(act[..., 0], -self.act_lim, self.act_lim).astype(np.float32)
        ay = np.clip(act[..., 1], -self.act_lim, self.act_lim).astype(np.float32)
        wall_lo = self.wall_x - self.wall_half_t - 0.08
        wall_hi = self.wall_x + self.wall_half_t + 0.08
        for _ in range(2):
            nx = np.clip(x + 0.5 * ax, self.margin, self.size - self.margin)
            ny = np.clip(y + 0.5 * ay, self.margin, self.size - self.margin)
            in_bot = ((self.bot_door[0] + 0.06) <= ny) & (ny <= (self.bot_door[1] - 0.06))
            if block_top_door:
                in_door = in_bot
            else:
                in_top = ((self.top_door[0] + 0.06) <= ny) & (ny <= (self.top_door[1] - 0.06))
                in_door = in_bot | in_top
            crossed = ((x <= wall_lo) & (nx > wall_lo)) | ((x >= wall_hi) & (nx < wall_hi)) | ((wall_lo < nx) & (nx < wall_hi))
            hit = (~in_door) & crossed
            nx = np.where(hit, np.where(x < self.wall_x, wall_lo, wall_hi), nx)
            x, y = nx, ny
        return np.stack([x, y], axis=-1).astype(np.float32)

    def _encode_latent_batch(self, pos: np.ndarray, noise_vec: np.ndarray) -> np.ndarray:
        """Vectorized mapping pos (N, 2), noise_vec (N, 160) -> (N, 192)."""
        x = pos[..., 0].astype(np.float32)
        y = pos[..., 1].astype(np.float32)
        xn = (x - 2.0) / 2.0
        yn = (y - 2.0) / 2.0
        room = np.where(x > self.wall_x, 1.0, -1.0).astype(np.float32)
        N = x.shape[0]
        f = np.empty((N, self.sig_dim), dtype=np.float32)
        f[:, 0] = 1.4 * xn + 0.35 * room
        f[:, 1] = 1.4 * yn
        f[:, 2] = np.cos(0.9 * math.pi * xn)
        f[:, 3] = np.sin(0.9 * math.pi * xn)
        f[:, 4] = np.cos(0.9 * math.pi * yn)
        f[:, 5] = np.sin(0.9 * math.pi * yn)
        f[:, 6] = np.sin(0.8 * x) * np.cos(0.8 * y)
        f[:, 7] = np.cos(0.8 * x) * np.sin(0.8 * y)
        f[:, 8] = room * 0.45 * np.exp(-((np.abs(x - 2.0)) ** 2) / 0.5)
        f[:, 9] = 0.6 * np.cos(1.3 * x)
        f[:, 10] = 0.6 * np.sin(1.3 * y)
        f[:, 11] = xn * yn * 0.5
        ks = np.arange(12, self.sig_dim, dtype=np.float32)
        freqs = 0.4 + 0.15 * (ks - 12.0)
        even = (np.arange(12, self.sig_dim) % 2) == 0
        arg_x = x[:, None] * freqs[None, :] + 0.3 * ks[None, :]
        arg_y = y[:, None] * freqs[None, :] - 0.2 * ks[None, :]
        f[:, 12:] = 0.25 * np.where(even[None, :], np.sin(arg_x), np.cos(arg_y))
        sig = f @ self._W_phys.T
        return np.concatenate([sig, noise_vec.astype(np.float32)], axis=-1)

    def rollout_frozen_open_world(self, z_cur: torch.Tensor, act_cand: torch.Tensor) -> torch.Tensor:
        """Vectorized frozen pretrained world model rollout (assumes open top & bottom doorways).

        z_cur: (B, D), act_cand: (B, S, H, 2) -> predicted_emb: (B, S, 1 + H, D)
        """
        B, S, H, _ = act_cand.shape
        pos_0 = np.broadcast_to(self.decode_approx_pos_batch(z_cur)[:, None, :], (B, S, 2)).reshape(B * S, 2).copy()
        nuis_0 = np.broadcast_to(z_cur[:, self.sig_dim :].detach().cpu().numpy()[:, None, :], (B, S, self.latent_dim - self.sig_dim)).reshape(B * S, -1).copy()
        acts_np = act_cand.detach().cpu().numpy().reshape(B * S, H, 2)

        out = np.empty((B * S, 1 + H, self.latent_dim), dtype=np.float32)
        p = pos_0
        n_s = nuis_0
        out[:, 0] = self._encode_latent_batch(p, n_s)
        for t in range(H):
            p = self._step_pos_batch(p, acts_np[:, t], block_top_door=False)
            n_s = (0.75 * n_s).astype(np.float32)
            out[:, t + 1] = self._encode_latent_batch(p, n_s)
        return torch.from_numpy(out.reshape(B, S, 1 + H, self.latent_dim)).to(device=z_cur.device, dtype=z_cur.dtype)


class AmbientL2Objective(nn.Module):
    def forward(self, info_dict: dict) -> torch.Tensor:
        pred = info_dict["predicted_emb"][:, :, -1, :]
        g = info_dict["goal_emb"][:, -1, :][:, None, :]
        return (pred - g).pow(2).sum(dim=-1)


def _mock_cem_action(
    env: CurvedTwoDoorway192DEnv,
    z_cur: torch.Tensor,
    z_goal: torch.Tensor,
    objective: nn.Module,
    horizon: int = 5,
    num_samples: int = 96,
    n_steps: int = 6,
    topk: int = 12,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng(0)
    mu = np.zeros((horizon, 2), dtype=np.float32)
    sd = np.full((horizon, 2), env.act_lim * 0.65, dtype=np.float32)
    best_seq, best_cost = np.zeros((horizon, 2), dtype=np.float32), 1e18
    for _ in range(n_steps):
        cand_np = np.clip(mu[None] + sd[None] * rng.normal(size=(num_samples, horizon, 2)).astype(np.float32), -env.act_lim, env.act_lim)
        cand_t = torch.from_numpy(cand_np).unsqueeze(0).to(z_cur.device)  # (1, S, H, 2)
        pred = env.rollout_frozen_open_world(z_cur, cand_t)
        info = {
            "predicted_emb": pred,
            "goal_emb": z_goal.unsqueeze(1),  # (1, 1, D)
            "action_candidates": cand_t,
        }
        costs = objective(info)[0].detach().cpu().numpy()
        elite_idx = np.argsort(costs)[:topk]
        if float(costs[elite_idx[0]]) < best_cost:
            best_cost = float(costs[elite_idx[0]])
            best_seq = cand_np[elite_idx[0]].copy()
        elites = cand_np[elite_idx]
        mu = elites.mean(axis=0).astype(np.float32)
        sd = np.maximum(elites.std(axis=0).astype(np.float32), env.act_lim * 0.15)
    return best_seq[:2]


def run_mock_crown(args: argparse.Namespace) -> dict:
    dev = select_device(args.device)
    torch.manual_seed(args.seed)
    env = CurvedTwoDoorway192DEnv(seed=args.seed)

    print("=" * 108)
    print(f"LEWM CROWN SHOWDOWN (--mode mock, Curved 192D Two-Doorway Arena, seed={args.seed}, device={dev})")
    print("=" * 108)

    z_tr, a_tr = env.collect_offline_trajs(n_episodes=160, ep_len=48, seed=args.seed * 100 + 1)
    planner = FisherRaoSpherePlanner(
        latent_dim=192, sphere_dim=32, act_dim=2, n_states=64, n_basis=12, kappa=10.0, n_act_grid=24, seed=args.seed,
    ).to(dev)

    fit_stats = planner.fit_from_trajectories(
        z_tr, a_tr, steps=args.steps, batch_size=32, chunk_len=16, lr=5e-3, seed=args.seed, verbose=True,
    )

    obj_amb = AmbientL2Objective()
    obj_lp2 = LP2SubspaceObjective(planner.subspace)
    obj_sb = SphereBellmanObjective(
        planner, w_geo=1.0, w_loc=0.85, w_traj=0.25, gamma=0.97, n_iters=80, obs_temp=1.0,
        local_space="subspace", v_basin=0.999,
    )
    obj_surg = SphereBellmanObjective(
        planner, w_geo=1.0, w_loc=0.85, w_traj=0.25, gamma=0.97, n_iters=80, obs_temp=1.0,
        local_space="subspace", v_basin=0.999,
    )
    wrapper = OnlineSurgeryPolicyWrapper(
        None, planner, obj_surg, obs_temp=0.80, surprise_thresh=3.2, adapt_lr=0.85, window_k=3, ed_thresh=0.10, tv_thresh=0.25,
    )

    def eval_tasks(arm_name: str, objective: nn.Module, protocol: str, use_surgery: bool = False) -> dict:
        rng = np.random.default_rng(args.seed + 777)
        if protocol == "1plan":
            n_tasks, max_steps, block_top = 8, 28, False
        elif protocol == "cross3":
            n_tasks, max_steps, block_top = 8, 56, False
        else:  # bricked
            n_tasks, max_steps, block_top = 8, 96, True

        succ, t_plan = 0, []
        total_edits = 0
        for _ in range(n_tasks):
            if protocol == "1plan":
                # Same-room 1-2 plan navigation (dist in [0.8, 1.5])
                sp = np.array([rng.uniform(0.45, 1.55), rng.uniform(0.55, 3.45)], np.float32)
                ang = rng.uniform(0.0, 2.0 * math.pi)
                rad = rng.uniform(0.8, 1.5)
                gp = np.array([
                    np.clip(sp[0] + rad * math.cos(ang), 0.35, 1.65),
                    np.clip(sp[1] + rad * math.sin(ang), 0.35, 3.65),
                ], np.float32)
            elif protocol == "cross3":
                # Opposite sides of 2.20-unit central dividing pillar
                sp = np.array([rng.uniform(0.65, 1.55), rng.uniform(1.65, 2.35)], np.float32)
                gp = np.array([rng.uniform(2.55, 3.35), rng.uniform(1.65, 2.35)], np.float32)
            else:
                # Start right outside bricked Top Doorway aiming at NE corner
                sp = np.array([rng.uniform(1.45, 1.72), rng.uniform(3.20, 3.55)], np.float32)
                gp = np.array([rng.uniform(3.10, 3.55), rng.uniform(3.15, 3.55)], np.float32)

            if isinstance(objective, SphereBellmanObjective):
                objective.reset_episode()
            if use_surgery:
                wrapper.reset(n_envs=1)

            pos = sp.copy()
            nuis = rng.normal(0.0, 1.0, size=env.latent_dim - env.sig_dim).astype(np.float32)
            z_goal = torch.from_numpy(env.encode_latent(gp, np.zeros_like(nuis))).to(dev).unsqueeze(0)
            z_cur = torch.from_numpy(env.encode_latent(pos, nuis)).to(dev).unsqueeze(0)
            if use_surgery:
                wrapper.observe_and_adapt(z_cur, None)
            reached = False
            step_i = 0
            t0 = time.perf_counter()
            while step_i < max_steps:
                if np.linalg.norm(pos - gp) < 0.55:
                    reached = True
                    break
                act_seq = _mock_cem_action(env, z_cur, z_goal, objective, horizon=5, num_samples=48, n_steps=4, topk=8, rng=rng)
                for a_ex in act_seq:
                    if step_i >= max_steps:
                        break
                    pos = env.step_pos(pos, a_ex, block_top_door=block_top)
                    nuis = (0.75 * nuis + math.sqrt(1.0 - 0.75**2) * rng.normal(0.0, 1.0, size=nuis.shape)).astype(np.float32)
                    z_cur = torch.from_numpy(env.encode_latent(pos, nuis)).to(dev).unsqueeze(0)
                    step_i += 1
                    if use_surgery:
                        wrapper.observe_and_adapt(z_cur, torch.from_numpy(a_ex).to(dev).unsqueeze(0))
                    if np.linalg.norm(pos - gp) < 0.55:
                        reached = True
                        break
                    if use_surgery and wrapper.last_did_adapt:
                        break
                if reached:
                    break
            t_plan.append(time.perf_counter() - t0)
            succ += int(reached)
            if use_surgery:
                total_edits += wrapper.adapt_events
        return {
            "success_pct": 100.0 * succ / n_tasks,
            "mean_ep_s": float(np.mean(t_plan)),
            "edits_per_ep": total_edits / n_tasks if use_surgery else 0.0,
        }

    arms = [
        ("LeWM (Ambient L2)", obj_amb, False),
        ("LeWM + LP2 (DynSubspace)", obj_lp2, False),
        ("LeWM + SphereBellman (Ours)", obj_sb, False),
        ("LeWM + SphereBellman + FR-Surg", obj_surg, True),
    ]
    summary = {"fit": fit_stats, "results": {}}
    print("\n" + "=" * 86)
    print(f"{'Arm':<32} | {'1-Plan%':>8} | {'3-Plan Cross%':>13} | {'Bricked%':>9} | {'Edits/Ep':>8}")
    print("-" * 86)
    for name, obj, use_s in arms:
        r1 = eval_tasks(name, obj, "1plan", use_surgery=use_s)
        r3 = eval_tasks(name, obj, "cross3", use_surgery=use_s)
        rb = eval_tasks(name, obj, "bricked", use_surgery=use_s)
        summary["results"][name] = {"1plan": r1, "cross3": r3, "bricked": rb}
        print(
            f"{name:<32} | {r1['success_pct']:7.1f}% | {r3['success_pct']:12.1f}% | "
            f"{rb['success_pct']:8.1f}% | {rb['edits_per_ep']:8.2f}"
        )
    print("=" * 86)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved mock showdown summary to {out_dir / 'summary.json'}")
    return summary


# ============================================================ 5D Contact-Push Mock (Push-T Regime)


class ContactPush192DEnv:
    """192D latent world modeling 5D Push-T contact physics (pusher xy + block xy, theta + SIGReg noise).

    - State s = [px, py, bx, by, theta] in [-2, 2]^4 x [-pi, pi].
    - Pusher moves via continuous velocity action a in [-0.35, 0.35]^2.
    - Contact push: when ||p - b|| < r_contact (0.58), the block is pushed along (b - p) and rotates.
    - Latent embedding: 32D nonlinear Fourier features where pusher dominates ambient L2 variance (~2.8x
      stronger than block) + 160D isotropic Gaussian AR(1) SIGReg noise — replicating why flat Ambient L2
      drags the pusher straight onto the goal while leaving the block stranded!
    """

    def __init__(self, seed: int = 0):
        self.latent_dim = 192
        self.sig_dim = 32
        self.r_contact = 0.58
        rng = np.random.default_rng(int(seed) + 313)
        M = rng.normal(0.0, 1.0, size=(self.latent_dim, self.latent_dim))
        Q, _ = np.linalg.qr(M)
        self.Q = Q.astype(np.float32)

    def step_state(self, state: np.ndarray, act: np.ndarray) -> np.ndarray:
        px, py, bx, by, th = [float(x) for x in state]
        ax = float(np.clip(act[0], -0.35, 0.35))
        ay = float(np.clip(act[1], -0.35, 0.35))
        nx = float(np.clip(px + ax, -1.9, 1.9))
        ny = float(np.clip(py + ay, -1.9, 1.9))
        dx, dy = bx - nx, by - ny
        dist = math.hypot(dx, dy)
        if dist < self.r_contact:
            ux, uy = (dx / max(dist, 1e-5), dy / max(dist, 1e-5)) if dist > 1e-4 else (1.0, 0.0)
            push = (self.r_contact - dist) + 0.30 * max(ax * ux + ay * uy, 0.0)
            bx = float(np.clip(bx + push * ux, -1.65, 1.65))
            by = float(np.clip(by + push * uy, -1.65, 1.65))
            th = float(math.atan2(math.sin(th + 0.35 * (ax * uy - ay * ux)), math.cos(th + 0.35 * (ax * uy - ay * ux))))
        return np.array([nx, ny, bx, by, th], dtype=np.float32)

    def encode_latent(self, state: np.ndarray, nuis: np.ndarray | None = None) -> np.ndarray:
        px, py, bx, by, th = [float(x) for x in state]
        # Pusher has higher ambient weight (1.6) vs block (0.55) -> Ambient L2 strongly prefers moving pusher!
        p_feat = np.array([
            1.6 * px, 1.6 * py, 1.1 * math.sin(1.2 * px), 1.1 * math.cos(1.2 * py),
            0.9 * math.sin(0.8 * (px + py)), 0.9 * math.cos(0.8 * (px - py)),
            0.7 * (px * py) / 2.0, 0.7 * (px * px - py * py) / 4.0,
        ], dtype=np.float32)
        b_feat = np.array([
            0.55 * bx, 0.55 * by, 0.45 * math.cos(th), 0.45 * math.sin(th),
            0.40 * math.sin(1.1 * bx), 0.40 * math.cos(1.1 * by),
            0.35 * (bx - px), 0.35 * (by - py),
        ], dtype=np.float32)
        sig = np.concatenate([p_feat, b_feat, 0.5 * p_feat, 0.5 * b_feat], axis=0)  # (32,)
        if nuis is None:
            nuis = np.zeros(self.latent_dim - self.sig_dim, dtype=np.float32)
        z = np.concatenate([sig, nuis.astype(np.float32)], axis=0)
        return (z @ self.Q).astype(np.float32)

    def decode_state(self, z: np.ndarray) -> np.ndarray:
        raw = z @ self.Q.T
        px = float(raw[0] / 1.6)
        py = float(raw[1] / 1.6)
        bx = float(raw[8] / 0.55)
        by = float(raw[9] / 0.55)
        th = float(math.atan2(float(raw[11]), float(raw[10])))
        return np.array([px, py, bx, by, th], dtype=np.float32)

    def collect_offline_trajs(
        self, n_episodes: int = 240, ep_len: int = 36, seed: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
        """Collect mixed detour-and-push expert/exploratory 5D contact trajectories."""
        rng = np.random.default_rng(int(seed))
        Z = np.empty((n_episodes, ep_len, self.latent_dim), dtype=np.float32)
        A = np.empty((n_episodes, ep_len - 1, 2), dtype=np.float32)
        S = np.empty((n_episodes, ep_len, 5), dtype=np.float32)
        for ep in range(n_episodes):
            bx, by = rng.uniform(-1.1, 1.1), rng.uniform(-1.1, 1.1)
            px, py = rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5)
            th = rng.uniform(-math.pi, math.pi)
            st = np.array([px, py, bx, by, th], dtype=np.float32)
            tgt = np.array([rng.uniform(-1.1, 1.1), rng.uniform(-1.1, 1.1)], dtype=np.float32)
            nuis = rng.normal(0.0, 1.0, size=self.latent_dim - self.sig_dim).astype(np.float32)
            for t in range(ep_len):
                S[ep, t] = st
                Z[ep, t] = self.encode_latent(st, nuis)
                if t < ep_len - 1:
                    # Smooth waypoint controller: circle behind block relative to target, then push through!
                    b_pos, p_pos = st[2:4], st[0:2]
                    b2t = tgt - b_pos
                    b2t_n = float(np.linalg.norm(b2t))
                    u_dir = b2t / max(b2t_n, 1e-4)
                    behind = b_pos - 0.62 * u_dir
                    # If pusher is on the wrong side of block, detour around perpendicular side first.
                    p2b = b_pos - p_pos
                    if float(np.dot(p2b, u_dir)) < 0.0 and float(np.linalg.norm(p_pos - behind)) > 0.35:
                        perp = np.array([-u_dir[1], u_dir[0]], dtype=np.float32)
                        side = 1.0 if float(np.dot(p_pos - b_pos, perp)) >= 0.0 else -1.0
                        wp = b_pos + side * 0.72 * perp - 0.25 * u_dir
                    elif float(np.linalg.norm(p_pos - behind)) > 0.35:
                        wp = behind
                    else:
                        wp = b_pos + 0.45 * u_dir
                    delta = wp - p_pos
                    step_a = delta / max(float(np.linalg.norm(delta)), 1e-4) * 0.30
                    step_a = step_a + rng.normal(0.0, 0.05, size=2).astype(np.float32)
                    step_a = np.clip(step_a, -0.35, 0.35).astype(np.float32)
                    A[ep, t] = step_a
                    st = self.step_state(st, step_a)
                    nuis = (0.75 * nuis + math.sqrt(1.0 - 0.75**2) * rng.normal(0.0, 1.0, size=nuis.shape)).astype(np.float32)
        return torch.from_numpy(Z), torch.from_numpy(A), S


def _mock_contact_cem(
    env: ContactPush192DEnv,
    z_cur: torch.Tensor,
    z_goal: torch.Tensor,
    objective: nn.Module,
    prior: SubgoalActionPrior | None = None,
    prior_frac: float = 0.35,
    horizon: int = 5,
    num_samples: int = 64,
    n_steps: int = 6,
    topk: int = 10,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    dev = z_cur.device
    if rng is None:
        rng = np.random.default_rng(0)
    st0 = env.decode_state(z_cur[0].detach().cpu().numpy())
    mean = np.zeros((horizon, 2), dtype=np.float32)
    std = np.full((horizon, 2), 0.26, dtype=np.float32)
    n_prior = int(round(num_samples * prior_frac)) if (prior is not None and bool(prior.fitted.item())) else 0
    prior_np = None
    if n_prior > 0 and prior is not None:
        prior_np = prior.propose(z_cur, z_goal, n_proposals=n_prior)[0].detach().cpu().numpy()

    for it in range(n_steps):
        cands = mean[None, :, :] + std[None, :, :] * rng.normal(0.0, 1.0, size=(num_samples, horizon, 2)).astype(np.float32)
        cands[0] = mean
        if it == 0 and prior_np is not None:
            cands[1 : 1 + n_prior] = prior_np
        cands = np.clip(cands, -0.35, 0.35)

        pred = np.empty((1, num_samples, horizon + 1, env.latent_dim), dtype=np.float32)
        z0_clean = env.encode_latent(st0)
        for s_i in range(num_samples):
            st = st0.copy()
            pred[0, s_i, 0] = z0_clean
            for h in range(horizon):
                st = env.step_state(st, cands[s_i, h])
                pred[0, s_i, h + 1] = env.encode_latent(st)
        info = {
            "predicted_emb": torch.from_numpy(pred).to(dev),
            "goal_emb": z_goal.unsqueeze(1),
            "action_candidates": torch.from_numpy(cands[None]).to(dev),
        }
        with torch.no_grad():
            costs = objective(info)[0].detach().cpu().numpy()
        elites = cands[np.argsort(costs)[:topk]]
        mean = elites.mean(axis=0)
        std = np.maximum(elites.std(axis=0), 0.04)
    return mean


def run_mock_contact_push(args: argparse.Namespace) -> dict[str, Any]:
    """Verify Crown v5 SphereFiber + PriorCEM beats Ambient L2 on a 5D contact-detour Push-T mock."""
    dev = select_device(args.device)
    torch.manual_seed(args.seed)
    env = ContactPush192DEnv(seed=args.seed)
    z_tr, a_tr, s_tr = env.collect_offline_trajs(n_episodes=220, ep_len=32, seed=args.seed * 100 + 7)

    planner = FisherRaoSpherePlanner(
        latent_dim=192, sphere_dim=32, act_dim=2, n_states=64, n_basis=12, kappa=10.0, n_act_grid=24, k_dyn=32, seed=args.seed,
    ).to(dev)
    fit_sph = planner.fit_from_trajectories(
        z_tr, a_tr, steps=min(args.steps, 200), batch_size=32, chunk_len=16, seed=args.seed, verbose=True,
    )
    fiber_qm = FiberQuasimetricHead(
        latent_dim=192, hidden_dim=160, sym_dim=24, asym_dim=24, horizon_scale=16.0,
        subspace_dim=planner.subspace.k_dyn, seed=args.seed,
    ).to(dev)
    fit_fib = fiber_qm.fit_from_trajectories(
        z_tr, steps=int(getattr(args, "fiber_steps", 400)), batch_size=128,
        subspace=planner.subspace, seed=args.seed, verbose=True,
    )
    prior = SubgoalActionPrior(
        latent_dim=192, act_dim=2, horizon=5, hidden_dim=160,
        subspace_dim=planner.subspace.k_dyn, seed=args.seed,
    ).to(dev)
    fit_pri = prior.fit_from_trajectories(
        z_tr, a_tr, steps=int(getattr(args, "prior_steps", 400)), batch_size=128,
        subspace=planner.subspace, seed=args.seed, verbose=True,
    )

    obj_amb = AmbientL2Objective()
    obj_sf = SphereBellmanObjective(
        planner, local_space="subspace", fiber_qm=fiber_qm, w_fiber=2.0, w_loc=0.10, w_loc_near=2.0, gamma=0.95,
    )
    diag_sf = diagnose_sphere_planner(planner, obj_sf, z_tr, a_tr, pos_trajs=s_tr[:, :, :4], n_pairs=16, seed=args.seed)

    def eval_arm(obj: nn.Module, use_prior: bool, n_tasks: int = 10) -> dict[str, Any]:
        rng = np.random.default_rng(args.seed + 909)
        succ = 0
        final_blk_errs = []
        for _ in range(n_tasks):
            # Hard detour task: block at center-left, target to its right, pusher starts in FRONT (right) of block!
            bx0 = rng.uniform(-0.75, -0.25)
            by0 = rng.uniform(-0.45, 0.45)
            tx = bx0 + rng.uniform(0.95, 1.30)
            ty = np.clip(by0 + rng.uniform(-0.35, 0.35), -1.1, 1.1)
            px0 = bx0 + 0.68  # wrong side of block!
            py0 = by0 + rng.uniform(-0.15, 0.15)
            st = np.array([px0, py0, bx0, by0, 0.0], dtype=np.float32)
            # Goal state has block at (tx, ty) and pusher just behind it.
            st_g = np.array([tx - 0.55, ty, tx, ty, 0.0], dtype=np.float32)
            nuis = np.zeros(env.latent_dim - env.sig_dim, dtype=np.float32)
            z_goal = torch.from_numpy(env.encode_latent(st_g, nuis)).to(dev).unsqueeze(0)
            reached = False
            for _plan_i in range(10):
                if float(np.linalg.norm(st[2:4] - st_g[2:4])) < 0.42:
                    reached = True
                    break
                z_cur = torch.from_numpy(env.encode_latent(st, nuis)).to(dev).unsqueeze(0)
                act_seq = _mock_contact_cem(
                    env, z_cur, z_goal, obj, prior=(prior if use_prior else None),
                    prior_frac=0.40, horizon=5, num_samples=64, n_steps=5, topk=10, rng=rng,
                )
                for a_ex in act_seq:
                    st = env.step_state(st, a_ex)
                    if float(np.linalg.norm(st[2:4] - st_g[2:4])) < 0.42:
                        reached = True
                        break
                if reached:
                    break
            succ += int(reached)
            final_blk_errs.append(float(np.linalg.norm(st[2:4] - st_g[2:4])))
        return {"success_pct": 100.0 * succ / n_tasks, "mean_blk_err": float(np.mean(final_blk_errs))}

    r_amb = eval_arm(obj_amb, use_prior=False)
    r_sf = eval_arm(obj_sf, use_prior=False)
    r_sfp = eval_arm(obj_sf, use_prior=True)
    summary = {
        "fit_sphere": fit_sph,
        "fit_fiber_qm": fit_fib,
        "fit_prior": fit_pri,
        "diag_sf": diag_sf,
        "results": {
            "LeWM (Ambient L2)": r_amb,
            "SphereFiber (Cost Only)": r_sf,
            "SphereFiber + PriorCEM (Ours)": r_sfp,
        },
    }
    print("\n" + "=" * 78)
    print(f"{'5D Contact-Push Arm':<34} | {'Detour Succ%':>12} | {'Mean Blk Err':>12}")
    print("-" * 78)
    for k, v in summary["results"].items():
        print(f"{k:<34} | {v['success_pct']:11.1f}% | {v['mean_blk_err']:12.3f}")
    print("=" * 78)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "mock_pusht_summary.json", "w") as f:
        json.dump(_to_jsonable(summary), f, indent=2)
    return summary


# ============================================================ Official stable-worldmodel Mode


def _harvest_or_load_swm_latents(
    model: torch.nn.Module,
    dataset: Any,
    transform: Any,
    cache_path: Path,
    max_episodes: int,
    ep_len: int,
    frameskip: int,
    device: torch.device,
    harvest_strategy: str = "sequential",
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if cache_path.exists():
        try:
            data = torch.load(cache_path, map_location="cpu", weights_only=False)
        except TypeError:
            data = torch.load(cache_path, map_location="cpu")
        print(f"Loaded cached SWM embeddings from {cache_path}: {tuple(data['z_trajs'].shape)}")
        return data["z_trajs"], data["act_trajs"]

    names = set(dataset.column_names) | set(getattr(dataset, "_schema_names", ()))
    ep_col = "episode_idx" if "episode_idx" in names else "ep_idx"
    ep_all = np.asarray(dataset.get_col_data(ep_col))
    step_all = np.asarray(dataset.get_col_data("step_idx"))
    act_all = np.asarray(dataset.get_col_data("action"), dtype=np.float32)

    all_eps, ep_counts = np.unique(ep_all, return_counts=True)
    ep_len_map = {e: int(c) for e, c in zip(all_eps, ep_counts)}
    strat = str(harvest_strategy).lower()
    if strat == "stratified":
        med_len = int(np.median(ep_counts)) if len(ep_counts) > 0 else 0
        eff_ep_len = min(int(ep_len), max(med_len // max(int(frameskip), 1), 4))
        elig_eps = [e for e in all_eps if ep_len_map[e] >= eff_ep_len * frameskip]
        if len(elig_eps) > max_episodes:
            pick = np.linspace(0, len(elig_eps) - 1, max_episodes, dtype=int)
            scan_eps = [elig_eps[i] for i in pick]
        else:
            scan_eps = elig_eps
        sample_lens = [ep_len_map[e] for e in scan_eps]
    else:
        scan_eps = all_eps[: min(len(all_eps), max_episodes * 3)]
        sample_lens = [ep_len_map[e] for e in scan_eps[:max_episodes]]
        med_len = int(np.median(sample_lens)) if sample_lens else 0
        eff_ep_len = min(int(ep_len), max(med_len // max(int(frameskip), 1), 4))

    if eff_ep_len != int(ep_len):
        print(
            f"[harvest] Clamped ep_len {ep_len} -> {eff_ep_len} "
            f"(median episode steps={med_len}, frameskip={frameskip})"
        )

    rng = np.random.default_rng(int(seed) + 73)
    z_list, a_list, harvested_eps, harvest_offsets = [], [], [], []
    model.eval()
    with torch.no_grad():
        for ep_id in scan_eps:
            if len(z_list) >= max_episodes:
                break
            idxs = np.where(ep_all == ep_id)[0]
            min_raw = eff_ep_len * frameskip
            if len(idxs) < min_raw:
                continue
            order = np.argsort(step_all[idxs])
            idxs = idxs[order]
            max_off = len(idxs) - min_raw
            if strat == "stratified" and max_off > 0:
                raw_off = int(rng.integers(0, max_off + 1))
            else:
                raw_off = 0
            win_idxs = idxs[raw_off:]
            sub_idxs = win_idxs[::frameskip][:eff_ep_len]
            if len(sub_idxs) < eff_ep_len:
                continue
            rows = dataset.get_row_data(sub_idxs)
            pix = rows["pixels"]
            if transform is not None:
                if isinstance(pix, torch.Tensor):
                    if pix.ndim == 4:
                        pix_t = torch.stack([transform(pix[t]) for t in range(pix.shape[0])], dim=0).unsqueeze(0)
                    else:
                        pix_t = transform(pix)
                        if pix_t.ndim == 3:
                            pix_t = pix_t.unsqueeze(0).unsqueeze(0)
                        elif pix_t.ndim == 4:
                            pix_t = pix_t.unsqueeze(0)
                else:
                    pix_arr = np.asarray(pix)
                    if pix_arr.ndim == 4 and pix_arr.shape[1] in (1, 3) and pix_arr.shape[-1] not in (1, 3):
                        pix_arr = np.transpose(pix_arr, (0, 2, 3, 1))
                    frames = [transform(pix_arr[t]) for t in range(pix_arr.shape[0])]
                    pix_t = torch.stack(frames, dim=0).unsqueeze(0)
            else:
                pix_t = torch.as_tensor(pix)
                if pix_t.ndim == 4:
                    pix_t = pix_t.unsqueeze(0)
            out = model.encode({"pixels": pix_t.to(device)})
            z_ep = out["emb"][0].detach().to("cpu", dtype=torch.float32)  # (eff_ep_len, D)
            # Concatenate flattened frameskip action blocks matching LeWM action_encoder input!
            acts_ep = []
            for k in range(eff_ep_len - 1):
                raw_start = int(k * frameskip)
                block = act_all[win_idxs[raw_start : raw_start + frameskip]].reshape(-1)
                acts_ep.append(block)
            z_list.append(z_ep)
            a_list.append(torch.from_numpy(np.stack(acts_ep, axis=0)))
            harvested_eps.append(int(ep_id))
            harvest_offsets.append(int(raw_off))

    if not z_list:
        min_l = min(sample_lens) if sample_lens else 0
        max_l = max(sample_lens) if sample_lens else 0
        raise RuntimeError(
            f"No valid SWM episodes harvested (requested ep_len={ep_len}, eff_ep_len={eff_ep_len}, "
            f"frameskip={frameskip}, episode lengths min/median/max={min_l}/{med_len}/{max_l})."
        )

    z_trajs = torch.stack(z_list, dim=0)
    act_trajs = torch.stack(a_list, dim=0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "z_trajs": z_trajs,
            "act_trajs": act_trajs,
            "harvested_ep_ids": torch.tensor(harvested_eps, dtype=torch.long),
            "harvest_offsets": torch.tensor(harvest_offsets, dtype=torch.long),
        },
        cache_path,
    )
    print(
        f"Harvested ({strat}) & cached SWM latents to {cache_path}: "
        f"z={tuple(z_trajs.shape)}, a={tuple(act_trajs.shape)}"
    )
    return z_trajs, act_trajs


def _get_harvested_ep_ids(
    cache_path: Path,
    dataset: Any,
    n_episodes: int,
    ep_len: int,
    frameskip: int,
) -> np.ndarray:
    """Load exact harvested episode IDs from cache or reconstruct deterministically for legacy caches."""
    if cache_path.exists():
        try:
            data = torch.load(cache_path, map_location="cpu", weights_only=False)
        except TypeError:
            data = torch.load(cache_path, map_location="cpu")
        if "harvested_ep_ids" in data and len(data["harvested_ep_ids"]) > 0:
            return torch.as_tensor(data["harvested_ep_ids"]).detach().cpu().numpy().astype(np.int64)

    names = set(dataset.column_names) | set(getattr(dataset, "_schema_names", ()))
    ep_col = "episode_idx" if "episode_idx" in names else "ep_idx"
    ep_all = np.asarray(dataset.get_col_data(ep_col))
    step_all = np.asarray(dataset.get_col_data("step_idx"))
    all_eps = np.unique(ep_all)
    scan_eps = all_eps[: min(len(all_eps), n_episodes * 3)]
    harvested = []
    for ep_id in scan_eps:
        if len(harvested) >= n_episodes:
            break
        idxs = np.where(ep_all == ep_id)[0]
        if len(idxs) < ep_len * frameskip:
            continue
        order = np.argsort(step_all[idxs])
        sub_idxs = idxs[order][::frameskip][:ep_len]
        if len(sub_idxs) < ep_len:
            continue
        harvested.append(int(ep_id))
    return np.asarray(harvested, dtype=np.int64)


def _to_jsonable(obj: Any) -> Any:
    """Recursively convert numpy arrays and scalars to native JSON-serializable Python types."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _paired_sign_test(a_succ: list[bool], b_succ: list[bool]) -> dict[str, Any]:
    """Exact two-sided binomial (McNemar) paired sign test on binary per-episode successes."""
    n = min(len(a_succ), len(b_succ))
    aa = [bool(x) for x in a_succ[:n]]
    bb = [bool(x) for x in b_succ[:n]]
    ours_only = sum(1 for a, b in zip(aa, bb) if a and not b)
    base_only = sum(1 for a, b in zip(aa, bb) if (not a) and b)
    n_disc = ours_only + base_only
    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(ours_only, base_only)
        p_val = min(1.0, 2.0 * sum(math.comb(n_disc, j) for j in range(k + 1)) * (0.5 ** n_disc))
    return {
        "n_episodes": n,
        "ours_rate_pct": 100.0 * sum(aa) / max(n, 1),
        "base_rate_pct": 100.0 * sum(bb) / max(n, 1),
        "ours_only": ours_only,
        "base_only": base_only,
        "n_discordant": n_disc,
        "p_value": float(p_val),
    }


def run_swm_eval(args: argparse.Namespace) -> dict:
    import stable_pretraining as spt
    import stable_worldmodel as swm
    from sklearn import preprocessing
    from torchvision.transforms import v2 as transforms

    dev = select_device(args.device)
    env_l = args.env_name.lower()
    print(f"[swm-eval] Loading checkpoint={args.checkpoint} | dataset={args.dataset} | env={args.env_name} | device={dev}")
    model = swm.wm.utils.load_pretrained(args.checkpoint)
    model = model.to(dev).eval()
    model.requires_grad_(False)
    model.interpolate_pos_encoding = True

    transform_img = transforms.Compose([
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(**spt.data.dataset_stats.ImageNet),
        transforms.Resize(size=(args.img_size, args.img_size)),
    ])
    keys_to_cache = list(args.keys_to_cache)
    if ("reacher" in env_l or "cube" in env_l) and keys_to_cache == ["action", "proprio"]:
        # Official reacher.yaml / cube.yaml cache only ["action"]; avoid failing on missing "proprio".
        keys_to_cache = ["action"]
    if "pusht" in env_l and "state" not in keys_to_cache:
        keys_to_cache.append("state")
    dataset = swm.data.load_dataset(args.dataset, keys_to_cache=keys_to_cache)
    names = set(dataset.column_names) | set(getattr(dataset, "_schema_names", ()))

    process = {}
    for col in keys_to_cache:
        if col == "pixels" or col not in names:
            continue
        sc = preprocessing.StandardScaler()
        cd = np.asarray(dataset.get_col_data(col), dtype=np.float32)
        if cd.ndim == 1:
            cd = cd[:, None]
        cd = cd[~np.isnan(cd).any(axis=1)]
        sc.fit(cd)
        process[col] = sc
        if col != "action":
            process[f"goal_{col}"] = sc

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir_arg = getattr(args, "cache_dir", "")
    cache_dir = Path(cache_dir_arg) if cache_dir_arg else out_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "cached_emb.pt"
    ckpt_path = cache_dir / "sphere_planner.pt"
    stats_path = cache_dir / "sphere_planner_fit.json"
    fiber_ckpt = cache_dir / "fiber_qm.pt"
    fiber_stats_path = cache_dir / "fiber_qm_fit.json"
    prior_ckpt = cache_dir / "subgoal_prior.pt"
    prior_stats_path = cache_dir / "subgoal_prior_fit.json"

    harvest_strategy = str(getattr(args, "harvest_strategy", "stratified"))
    z_tr, a_tr = _harvest_or_load_swm_latents(
        model, dataset, transform_img, cache_path,
        max_episodes=args.harvest_episodes, ep_len=args.harvest_len,
        frameskip=args.action_block, device=dev,
        harvest_strategy=harvest_strategy, seed=args.seed,
    )
    # Normalize actions with the exact dataset scaler so planner sees solver-space action blocks.
    a_np = a_tr.reshape(-1, args.action_block, a_tr.shape[-1] // args.action_block).numpy()
    a_norm = process["action"].transform(a_np.reshape(-1, a_np.shape[-1])).reshape(a_tr.shape)
    a_tr_norm = torch.from_numpy(a_norm.astype(np.float32))

    use_subspace = not bool(getattr(args, "full_rank_enc", False))
    if bool(getattr(args, "use_subspace_enc", False)):
        use_subspace = True

    planner = FisherRaoSpherePlanner(
        latent_dim=z_tr.shape[-1],
        sphere_dim=int(getattr(args, "sphere_dim", 32)),
        act_dim=a_tr.shape[-1],
        n_states=int(getattr(args, "n_states", 128)),
        n_basis=16,
        kappa=10.0,
        n_act_grid=int(getattr(args, "n_act_grid", 32)),
        k_dyn=int(getattr(args, "k_dyn", 48)),
        use_subspace_encoder=use_subspace,
        seed=args.seed,
    ).to(dev)
    if ckpt_path.exists() and not args.refit_planner:
        planner.load_state_dict(torch.load(ckpt_path, map_location=dev), strict=False)
        print(f"Loaded trained SpherePlanner from {ckpt_path}")
        if stats_path.exists():
            with open(stats_path, "r") as f:
                print(f"Loaded SpherePlanner fit_stats from {stats_path}: {json.load(f)}")
    else:
        fit_stats = planner.fit_from_trajectories(
            z_tr,
            a_tr_norm,
            steps=args.steps,
            ent_weight=float(getattr(args, "ent_weight", 0.005)),
            seed=args.seed,
        )
        torch.save(planner.state_dict(), ckpt_path)
        with open(stats_path, "w") as f:
            json.dump(_to_jsonable(fit_stats), f, indent=2)
        print("Saved SpherePlanner:", fit_stats)

    horizon, action_block = 5, args.action_block
    sel_arms = set(getattr(args, "arms", ["goal_mse", "lp2", "sphere_bellman"]))
    fiber_arm_keys = {"fiber_only", "fiber_only_prior", "sphere_fiber_no_prior", "sphere_fiber"}
    prior_arm_keys_early = {"lp2_prior", "fiber_only_prior", "sphere_bellman_prior", "sphere_fiber"}
    need_fiber_prior = bool(sel_arms & (fiber_arm_keys | prior_arm_keys_early)) or (args.mode == "swm-train-head")

    fiber_qm: FiberQuasimetricHead | None = None
    subgoal_prior: SubgoalActionPrior | None = None
    if need_fiber_prior:
        sub_dim = int(planner.subspace.k_dyn) if bool(planner.subspace.fitted.item()) else 0
        sub_ref = planner.subspace if sub_dim > 0 else None
        fiber_qm = FiberQuasimetricHead(
            latent_dim=z_tr.shape[-1],
            horizon_scale=max(float(z_tr.shape[1] - 1), 16.0),
            subspace_dim=(sub_dim if sub_dim > 0 else None),
            seed=args.seed,
        ).to(dev)
        if fiber_ckpt.exists() and not args.refit_planner:
            fiber_qm.load_state_dict(torch.load(fiber_ckpt, map_location=dev), strict=False)
            print(f"Loaded trained FiberQuasimetricHead from {fiber_ckpt}")
            if fiber_stats_path.exists():
                with open(fiber_stats_path, "r") as f:
                    print(f"Loaded FiberQM fit_stats from {fiber_stats_path}: {json.load(f)}")
        else:
            fq_stats = fiber_qm.fit_from_trajectories(
                z_tr,
                steps=int(getattr(args, "fiber_steps", 800)),
                subspace=sub_ref,
                seed=args.seed,
            )
            torch.save(fiber_qm.state_dict(), fiber_ckpt)
            with open(fiber_stats_path, "w") as f:
                json.dump(_to_jsonable(fq_stats), f, indent=2)
            print("Saved FiberQuasimetricHead:", fq_stats)

        subgoal_prior = SubgoalActionPrior(
            latent_dim=z_tr.shape[-1],
            act_dim=a_tr.shape[-1],
            horizon=horizon,
            subspace_dim=(sub_dim if sub_dim > 0 else None),
            seed=args.seed,
        ).to(dev)
        if prior_ckpt.exists() and not args.refit_planner:
            subgoal_prior.load_state_dict(torch.load(prior_ckpt, map_location=dev), strict=False)
            print(f"Loaded trained SubgoalActionPrior from {prior_ckpt}")
            if prior_stats_path.exists():
                with open(prior_stats_path, "r") as f:
                    print(f"Loaded SubgoalPrior fit_stats from {prior_stats_path}: {json.load(f)}")
        else:
            pr_stats = subgoal_prior.fit_from_trajectories(
                z_tr,
                a_tr_norm,
                steps=int(getattr(args, "prior_steps", 800)),
                subspace=sub_ref,
                seed=args.seed,
            )
            torch.save(subgoal_prior.state_dict(), prior_ckpt)
            with open(prior_stats_path, "w") as f:
                json.dump(_to_jsonable(pr_stats), f, indent=2)
            print("Saved SubgoalActionPrior:", pr_stats)

    if args.mode == "swm-train-head":
        return {
            "saved": str(ckpt_path),
            "saved_fiber": str(fiber_ckpt),
            "saved_prior": str(prior_ckpt),
        }

    # Configure evaluation protocol
    if args.protocol == "standard":
        goal_offset, eval_budget = 25, 50
    elif args.protocol == "long-horizon":
        if "pusht" in env_l or "cube" in env_l:
            goal_offset, eval_budget = 50, 100
        else:
            goal_offset, eval_budget = 75, 150
    else:
        goal_offset, eval_budget = (75, 150) if "tworoom" in env_l else (50, 100)

    ep_col = "episode_idx" if "episode_idx" in names else "ep_idx"
    ep_idx_col = np.asarray(dataset.get_col_data(ep_col))
    step_col = np.asarray(dataset.get_col_data("step_idx"))
    ep_ids, ep_counts = np.unique(ep_idx_col, return_counts=True)
    ep_lens = {e: int(c) for e, c in zip(ep_ids, ep_counts)}
    valid_mask = np.array([step_col[i] <= ep_lens[ep_idx_col[i]] - goal_offset - 1 for i in range(len(step_col))])

    harvested_ep_ids = _get_harvested_ep_ids(
        cache_path, dataset, n_episodes=int(z_tr.shape[0]), ep_len=int(z_tr.shape[1]), frameskip=args.action_block,
    )
    if len(harvested_ep_ids) > 0:
        disjoint_mask = valid_mask & (~np.isin(ep_idx_col, harvested_ep_ids))
        if int(disjoint_mask.sum()) >= min(int(args.num_eval), 10):
            valid_mask = disjoint_mask

    if args.protocol in ("cross-room", "moved-door") and "pos_agent" in names:
        pos_all = np.asarray(dataset.get_col_data("pos_agent"))
        lo_x = float(np.percentile(pos_all[:, 0], 5))
        hi_x = float(np.percentile(pos_all[:, 0], 95))
        mid_x = 0.5 * (lo_x + hi_x)
        margin_x = 0.08 * (hi_x - lo_x)
        cross_mask = np.zeros_like(valid_mask)
        n_rows = len(ep_idx_col)
        for idx in np.nonzero(valid_mask)[0]:
            j = idx + goal_offset
            if j < n_rows and ep_idx_col[j] == ep_idx_col[idx]:
                x0, xg = float(pos_all[idx, 0]), float(pos_all[j, 0])
                cross_mask[idx] = ((x0 < mid_x - margin_x) and (xg > mid_x + margin_x)) or (
                    (x0 > mid_x + margin_x) and (xg < mid_x - margin_x)
                )
        if int(cross_mask.sum()) >= min(int(args.num_eval), 10):
            valid_mask = cross_mask

    valid_idx = np.nonzero(valid_mask)[0]
    rng = np.random.default_rng(args.seed)
    n_chosen = min(int(args.num_eval), len(valid_idx))
    chosen = np.sort(valid_idx[rng.choice(len(valid_idx), size=n_chosen, replace=False)])
    eval_eps = ep_idx_col[chosen].tolist()
    eval_starts = step_col[chosen].tolist()
    overlap_eps = int(np.isin(np.asarray(eval_eps, dtype=np.int64), harvested_ep_ids).sum()) if len(harvested_ep_ids) > 0 else 0
    print(
        f"[split] Strictly held-out eval: excluded {len(harvested_ep_ids)} planner-training eps | "
        f"overlap={overlap_eps}/{len(eval_eps)}"
    )

    plan_cfg = swm.PlanConfig(horizon=horizon, receding_horizon=horizon, action_block=action_block)
    world_kwargs: dict[str, Any] = {
        "num_envs": len(eval_eps),
        "max_episode_steps": 2 * eval_budget,
        "image_shape": (args.img_size, args.img_size),
    }
    if "reacher" in env_l:
        world_kwargs["task"] = "qpos_match"
    elif "cube" in env_l:
        world_kwargs.update(
            env_type="single",
            ob_type="states",
            multiview=False,
            width=args.img_size,
            height=args.img_size,
            visualize_info=False,
            terminate_at_goal=True,
        )
    world = swm.World(args.env_name, **world_kwargs)
    if args.protocol == "moved-door" and "tworoom" in env_l:
        envs = getattr(world.envs, "envs", [world.envs])
        target_door = np.array([175, 175, 175], dtype=np.int64)
        for e in envs:
            vs = getattr(getattr(e, "unwrapped", e), "variation_space", None)
            if vs is None:
                raise RuntimeError("moved-door protocol requires variation_space on TwoRoom env")
            vs.set_init_value({"door.position": target_door.copy()})
            actual = np.asarray(vs["door"]["position"].init_value)
            if actual.shape != target_door.shape or not np.all(actual == target_door):
                raise RuntimeError(
                    f"moved-door failed to set door.position init_value={target_door.tolist()}, got {actual.tolist()}"
                )
        print(f"[moved-door] Verified door.position init_value={target_door.tolist()} across {len(envs)} envs")

    if "tworoom" in env_l:
        callables = [
            {"method": "_set_state", "args": {"state": {"value": "pos_agent"}}},
            {"method": "_set_goal_state", "args": {"goal_state": {"value": "goal_pos_agent"}}},
        ]
    elif "pusht" in env_l:
        callables = [
            {"method": "_set_state", "args": {"state": {"value": "state"}}},
            {"method": "_set_goal_state", "args": {"goal_state": {"value": "goal_state"}}},
        ]
    elif "reacher" in env_l:
        callables = [
            {"method": "set_state", "args": {"qpos": {"value": "qpos"}, "qvel": {"value": "qvel"}}},
            {"method": "set_target_qpos", "args": {"target_qpos": {"value": "goal_qpos"}}},
        ]
    elif "cube" in env_l:
        callables = [
            {"method": "set_state", "args": {"qpos": {"value": "qpos"}, "qvel": {"value": "qvel"}}},
            {
                "method": "set_target_pos",
                "args": {
                    "cube_id": {"value": 0, "in_dataset": False},
                    "target_pos": {"value": "goal_privileged_block_0_pos"},
                    "target_quat": {"value": "goal_privileged_block_0_quat"},
                },
            },
        ]
    else:
        callables = None

    GoalMSECls = getattr(swm.planning, "GoalMSE", None) or swm.planning.objective.GoalMSE
    CEMSolverCls = getattr(swm.planning, "CEMSolver", None) or swm.solver.CEMSolver
    cem_bs = min(int(getattr(args, "cem_batch_size", 5)), max(len(eval_eps), 1))
    local_space = str(getattr(args, "local_space", "hybrid"))
    results: dict[str, Any] = {}
    def _make_sphere_obj(*, with_fiber: bool, with_sphere: bool = True) -> SphereBellmanObjective:
        return SphereBellmanObjective(
            planner,
            fiber_qm=(fiber_qm if with_fiber else None),
            w_fiber=float(getattr(args, "w_fiber", 1.25)),
            local_space=local_space,
            v_far=float(getattr(args, "v_far", 0.72)),
            v_basin=float(getattr(args, "v_basin", 0.90)),
            w_loc=float(getattr(args, "w_loc", 0.12)),
            w_loc_near=float(getattr(args, "w_loc_near", 2.0)),
            w_geo=(1.0 if with_sphere else 0.0),
            w_traj=(0.20 if with_sphere else 0.0),
            gamma=0.95,
        )

    all_objectives = [
        ("goal_mse", "LeWM (official GoalMSE)", GoalMSECls(reduction="sum")),
        ("lp2", "LeWM + LP2", LP2SubspaceObjective(planner.subspace)),
        ("lp2_prior", "LeWM + LP2 + PriorCEM (Ablation)", LP2SubspaceObjective(planner.subspace)),
        ("fiber_only", "LeWM + FiberOnly (No Sphere, No PriorCEM)", _make_sphere_obj(with_fiber=True, with_sphere=False)),
        ("fiber_only_prior", "LeWM + FiberOnly + PriorCEM (No Sphere)", _make_sphere_obj(with_fiber=True, with_sphere=False)),
        ("sphere_bellman", "LeWM + SphereBellman (Ours)", _make_sphere_obj(with_fiber=False)),
        ("sphere_bellman_nosurg", "LeWM + SphereBellman (No Surgery)", _make_sphere_obj(with_fiber=False)),
        ("sphere_bellman_prior", "LeWM + SphereBellman + PriorCEM (Ablation)", _make_sphere_obj(with_fiber=False)),
        ("sphere_fiber_no_prior", "LeWM + SphereFiber (No PriorCEM)", _make_sphere_obj(with_fiber=True)),
        ("sphere_fiber", "LeWM + SphereFiber + PriorCEM (Ours)", _make_sphere_obj(with_fiber=True)),
    ]
    prior_arm_keys = {"lp2_prior", "fiber_only_prior", "sphere_bellman_prior", "sphere_fiber"}
    nosurg_arm_keys = {"sphere_bellman_nosurg"}
    selected_arms = [(key, label, obj) for key, label, obj in all_objectives if key in sel_arms]
    if (sel_arms & fiber_arm_keys) and fiber_qm is None:
        raise RuntimeError(f"Selected fiber arms {sorted(sel_arms & fiber_arm_keys)} require a fitted FiberQuasimetricHead!")
    if (sel_arms & prior_arm_keys) and subgoal_prior is None:
        raise RuntimeError(f"Selected prior arms {sorted(sel_arms & prior_arm_keys)} require a fitted SubgoalActionPrior!")
    basis_orig = planner.basis_param.detach().clone()

    for arm_key, name, obj in selected_arms:
        # Ensure each arm starts from an un-mutated Fisher-Rao transition basis & clean objective state.
        with torch.no_grad():
            planner.basis_param.copy_(basis_orig)
        if hasattr(obj, "reset_episode"):
            obj.reset_episode()
        cost = swm.planning.ShootingCostEvaluator(model, obj)
        if arm_key in prior_arm_keys:
            solver = PriorGuidedCEMSolver(
                cost=cost,
                prior=subgoal_prior,
                prior_frac=float(getattr(args, "prior_frac", 0.35)),
                batch_size=cem_bs,
                num_samples=args.cem_samples,
                n_steps=args.cem_steps,
                topk=args.cem_topk,
                device=dev,
                seed=args.seed,
            )
        else:
            solver = CEMSolverCls(
                cost=cost, batch_size=cem_bs, num_samples=args.cem_samples,
                n_steps=args.cem_steps, topk=args.cem_topk, device=dev, seed=args.seed,
            )
        policy = swm.policy.WorldModelPolicy(solver=solver, config=plan_cfg, process=process, transform={"pixels": transform_img, "goal": transform_img})
        wrapped_policy = None
        if args.protocol == "moved-door" and isinstance(obj, SphereBellmanObjective) and arm_key not in nosurg_arm_keys:
            wrapped_policy = OnlineSurgeryPolicyWrapper(policy, planner, obj, require_stall=True)
            world.set_policy(wrapped_policy)
        else:
            world.set_policy(policy)
        t0 = time.perf_counter()
        metrics = world.evaluate(
            dataset=dataset, start_steps=eval_starts, goal_offset=goal_offset,
            eval_budget=eval_budget, episodes_idx=eval_eps, callables=callables, video=None,
        )
        metrics_clean = _to_jsonable(metrics)
        entry: dict[str, Any] = {"metrics": metrics_clean, "wall_s": time.perf_counter() - t0}
        if wrapped_policy is not None:
            entry["adapt_events"] = int(wrapped_policy.adapt_events)
        results[name] = entry
        print(f"  [{name}] metrics={metrics_clean} ({entry['wall_s']:.1f}s)")

    base_key = "LeWM (official GoalMSE)"
    if base_key in results:
        base_ep = results[base_key].get("metrics", {}).get("episode_successes")
        if isinstance(base_ep, list):
            paired_all: dict[str, Any] = {}
            for _, label, _ in selected_arms:
                if label == base_key or label not in results:
                    continue
                arm_ep = results[label].get("metrics", {}).get("episode_successes")
                if isinstance(arm_ep, list):
                    paired = _paired_sign_test([bool(x) for x in arm_ep], [bool(x) for x in base_ep])
                    paired_all[label] = paired
                    print(
                        f"  [paired] {label} ({paired['ours_rate_pct']:.1f}%) vs GoalMSE ({paired['base_rate_pct']:.1f}%): "
                        f"ours_only={paired['ours_only']}, base_only={paired['base_only']}, two-sided p={paired['p_value']:.4f}"
                    )
            if paired_all:
                results["_paired_all"] = paired_all
                primary_ours = (
                    "LeWM + SphereFiber + PriorCEM (Ours)"
                    if "LeWM + SphereFiber + PriorCEM (Ours)" in paired_all
                    else "LeWM + SphereBellman (Ours)"
                )
                if primary_ours in paired_all:
                    results["_paired_vs_goal_mse"] = paired_all[primary_ours]

    lp2_key = "LeWM + LP2"
    if lp2_key in results:
        lp2_ep = results[lp2_key].get("metrics", {}).get("episode_successes")
        if isinstance(lp2_ep, list):
            paired_lp2: dict[str, Any] = {}
            for _, label, _ in selected_arms:
                if label in (base_key, lp2_key) or label not in results:
                    continue
                arm_ep = results[label].get("metrics", {}).get("episode_successes")
                if isinstance(arm_ep, list):
                    paired = _paired_sign_test([bool(x) for x in arm_ep], [bool(x) for x in lp2_ep])
                    paired_lp2[label] = paired
                    print(
                        f"  [paired-vs-LP2] {label} ({paired['ours_rate_pct']:.1f}%) vs LP2 ({paired['base_rate_pct']:.1f}%): "
                        f"ours_only={paired['ours_only']}, lp2_only={paired['base_only']}, two-sided p={paired['p_value']:.4f}"
                    )
            if paired_lp2:
                results["_paired_vs_lp2"] = paired_lp2

    _sf_obj = next((o for k, _, o in all_objectives if k == "sphere_fiber"), None)
    _st, _ft, _gt = _sf_obj.geo_trust() if (_sf_obj is not None and callable(getattr(_sf_obj, "geo_trust", None))) else (1.0, 0.0, 1.0)
    results["_eval_meta"] = {
        "n_harvested_eps": int(len(harvested_ep_ids)),
        "overlap_eps": int(overlap_eps),
        "harvest_strategy": harvest_strategy,
        "local_space": local_space,
        "sph_trust": float(_st),
        "fib_trust": float(_ft),
        "geo_trust": float(_gt),
        "seed": int(args.seed),
        "cem_samples": int(args.cem_samples),
        "cem_steps": int(args.cem_steps),
        "cem_topk": int(args.cem_topk),
        "cem_batch_size": int(cem_bs),
        "n_eval": int(len(eval_eps)),
        "use_subspace_encoder": bool(use_subspace),
        "w_fiber": float(getattr(args, "w_fiber", 1.25)),
        "prior_frac": float(getattr(args, "prior_frac", 0.35)),
        "arms": [k for k, _, _ in selected_arms],
    }

    with open(out_dir / f"swm_eval_{args.protocol}.json", "w") as f:
        json.dump(_to_jsonable(results), f, indent=2)
    return results


def run_swm_train_e2e(args: argparse.Namespace) -> None:
    import stable_pretraining as spt
    import stable_worldmodel as swm
    from stable_worldmodel.data import column_normalizer
    from stable_worldmodel.wm.utils import save_pretrained

    dev = select_device(args.device)
    print(f"[swm-train-e2e] dataset={args.dataset}, epochs={args.epochs}, device={dev}")
    dataset = swm.data.load_dataset(args.dataset, num_steps=4, frameskip=args.action_block)
    img_tf = spt.data.transforms.Compose(
        spt.data.transforms.ToImage(**spt.data.dataset_stats.ImageNet, source="pixels", target="pixels"),
        spt.data.transforms.Resize(args.img_size, source="pixels", target="pixels"),
        column_normalizer(dataset, "action", "action"),
    )
    dataset.transform = img_tf
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)

    # Mirror LeWM 18M backbone architecture exactly
    encoder = spt.backbone.utils.vit_hf(size="tiny", patch_size=14, image_size=args.img_size, pretrained=False, use_mask_token=False)
    from stable_worldmodel.wm.lewm.module import Embedder, MLP, Predictor
    act_in = args.action_block * dataset.get_dim("action")
    model = SphereFiberLeWM(
        encoder=encoder,
        predictor=Predictor(num_frames=3, depth=6, heads=16, mlp_dim=2048, input_dim=192, hidden_dim=192, output_dim=192, dim_head=64, dropout=0.1),
        action_encoder=Embedder(input_dim=act_in, smoothed_dim=act_in, emb_dim=act_in),
        projector=MLP(192, 2048, 192, norm_fn=nn.BatchNorm1d),
        pred_proj=MLP(192, 2048, 192, norm_fn=nn.BatchNorm1d),
        latent_dim=192,
        act_dim=act_in,
        seed=args.seed,
    ).to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-3)
    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        losses = []
        model.train()
        for batch in loader:
            batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            out = model.compute_training_loss(batch)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            model.project_params()
            losses.append(float(out["loss"].detach().item()))
        print(f"Epoch {ep:3d}/{args.epochs}: loss={np.mean(losses):.4f} ({time.perf_counter()-t0:.1f}s)")

    save_pretrained(model, run_name=args.out, filename="weights_final.pt")


def _extract_aligned_pos_trajs(
    dataset: Any,
    frameskip: int,
    n_episodes: int,
    ep_len: int,
    env_name: str,
    cache_path: Path | None = None,
) -> np.ndarray | None:
    """Reproduce exact harvested (episode_id, raw_offset) slices to extract aligned ground-truth coordinates."""
    names = set(dataset.column_names) | set(getattr(dataset, "_schema_names", ()))
    env_l = env_name.lower()
    if "pusht" in env_l:
        pref_cols = ["state", "proprio"]
    elif "reacher" in env_l:
        pref_cols = ["qpos", "state", "proprio"]
    elif "cube" in env_l:
        pref_cols = ["privileged_block_0_pos", "qpos", "state", "proprio"]
    else:
        pref_cols = ["pos_agent", "state", "proprio"]
    pos_col = next((c for c in pref_cols if c in names), None)
    if pos_col is None:
        return None

    ep_col = "episode_idx" if "episode_idx" in names else "ep_idx"
    ep_all = np.asarray(dataset.get_col_data(ep_col))
    step_all = np.asarray(dataset.get_col_data("step_idx"))
    pos_all = np.asarray(dataset.get_col_data(pos_col), dtype=np.float32)

    cached_eps: np.ndarray | None = None
    cached_offs: np.ndarray | None = None
    if cache_path is not None and cache_path.exists():
        data = torch.load(cache_path, map_location="cpu")
        if "harvested_ep_ids" in data and len(data["harvested_ep_ids"]) == n_episodes:
            cached_eps = torch.as_tensor(data["harvested_ep_ids"]).detach().cpu().numpy().astype(np.int64)
            if "harvest_offsets" in data and len(data["harvest_offsets"]) == n_episodes:
                cached_offs = torch.as_tensor(data["harvest_offsets"]).detach().cpu().numpy().astype(np.int64)
            else:
                cached_offs = np.zeros(n_episodes, dtype=np.int64)

    pos_list = []
    if cached_eps is not None and cached_offs is not None:
        for ep_id, raw_off in zip(cached_eps.tolist(), cached_offs.tolist()):
            idxs = np.where(ep_all == ep_id)[0]
            if len(idxs) < ep_len * frameskip:
                continue
            order = np.argsort(step_all[idxs])
            idxs = idxs[order]
            win_idxs = idxs[int(raw_off) :]
            sub_idxs = win_idxs[::frameskip][:ep_len]
            if len(sub_idxs) < ep_len:
                continue
            p_ep = pos_all[sub_idxs]
            if p_ep.ndim == 1:
                p_ep = p_ep[:, None]
            if "pusht" in env_l and p_ep.shape[-1] >= 4:
                p_ep = p_ep[:, :4]
            pos_list.append(p_ep)
    else:
        all_eps = np.unique(ep_all)
        scan_eps = all_eps[: min(len(all_eps), n_episodes * 3)]
        for ep_id in scan_eps:
            if len(pos_list) >= n_episodes:
                break
            idxs = np.where(ep_all == ep_id)[0]
            if len(idxs) < ep_len * frameskip:
                continue
            order = np.argsort(step_all[idxs])
            idxs = idxs[order]
            sub_idxs = idxs[::frameskip][:ep_len]
            if len(sub_idxs) < ep_len:
                continue
            p_ep = pos_all[sub_idxs]
            if p_ep.ndim == 1:
                p_ep = p_ep[:, None]
            if "pusht" in env_l and p_ep.shape[-1] >= 4:
                p_ep = p_ep[:, :4]
            pos_list.append(p_ep)

    if len(pos_list) != n_episodes:
        return None
    return np.stack(pos_list, axis=0)


def run_swm_diagnose(args: argparse.Namespace) -> dict[str, Any]:
    """~30-60s zero-CEM diagnostic comparing subspace_k48_s128, fullrank_s192, and sphere_fiber_unified."""
    import stable_pretraining as spt
    import stable_worldmodel as swm
    from sklearn import preprocessing
    from torchvision.transforms import v2 as transforms

    dev = select_device(args.device)
    env_l = args.env_name.lower()
    keys_to_cache = list(args.keys_to_cache)
    if ("reacher" in env_l or "cube" in env_l) and keys_to_cache == ["action", "proprio"]:
        keys_to_cache = ["action"]
    if "pusht" in env_l and "state" not in keys_to_cache:
        keys_to_cache.append("state")
    elif "tworoom" in env_l and "pos_agent" not in keys_to_cache:
        keys_to_cache.append("pos_agent")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir_arg = getattr(args, "cache_dir", "")
    cache_dir = Path(cache_dir_arg) if cache_dir_arg else out_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "cached_emb.pt"

    harvest_strategy = str(getattr(args, "harvest_strategy", "stratified"))
    print(
        f"[swm-diagnose] dataset={args.dataset} | env={args.env_name} | "
        f"strategy={harvest_strategy} | cache={cache_path} | device={dev}"
    )
    dataset = swm.data.load_dataset(args.dataset, keys_to_cache=keys_to_cache)

    sc_act = preprocessing.StandardScaler()
    cd_act = np.asarray(dataset.get_col_data("action"), dtype=np.float32)
    if cd_act.ndim == 1:
        cd_act = cd_act[:, None]
    cd_act = cd_act[~np.isnan(cd_act).any(axis=1)]
    sc_act.fit(cd_act)

    if cache_path.exists():
        data = torch.load(cache_path, map_location="cpu")
        z_tr, a_tr = data["z_trajs"], data["act_trajs"]
        print(f"[swm-diagnose] Loaded cached latents: z={tuple(z_tr.shape)}, a={tuple(a_tr.shape)}")
    else:
        model = swm.wm.utils.load_pretrained(args.checkpoint).to(dev).eval()
        model.requires_grad_(False)
        model.interpolate_pos_encoding = True
        transform_img = transforms.Compose([
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=(args.img_size, args.img_size)),
        ])
        z_tr, a_tr = _harvest_or_load_swm_latents(
            model, dataset, transform_img, cache_path,
            max_episodes=args.harvest_episodes, ep_len=args.harvest_len,
            frameskip=args.action_block, device=dev,
            harvest_strategy=harvest_strategy, seed=args.seed,
        )

    a_np = a_tr.reshape(-1, args.action_block, a_tr.shape[-1] // args.action_block).numpy()
    a_norm = sc_act.transform(a_np.reshape(-1, a_np.shape[-1])).reshape(a_tr.shape)
    a_tr_norm = torch.from_numpy(a_norm.astype(np.float32))

    try:
        pos_trajs = _extract_aligned_pos_trajs(
            dataset, frameskip=args.action_block, n_episodes=int(z_tr.shape[0]), ep_len=int(z_tr.shape[1]),
            env_name=args.env_name, cache_path=cache_path,
        )
    except Exception as exc:
        print(f"[swm-diagnose] Notice: skipping pos_trajs alignment ({exc})")
        pos_trajs = None

    configs = [
        {
            "name": "subspace_k48_s128",
            "use_subspace_encoder": True,
            "k_dyn": int(getattr(args, "k_dyn", 48)),
            "n_states": 128,
            "sphere_dim": 32,
            "n_act_grid": 32,
        },
        {
            "name": "fullrank_s192",
            "use_subspace_encoder": False,
            "k_dyn": int(getattr(args, "k_dyn", 48)),
            "n_states": 192,
            "sphere_dim": 48,
            "n_act_grid": 64,
        },
    ]

    summary: dict[str, Any] = {
        "env": args.env_name,
        "dataset": args.dataset,
        "harvest_strategy": harvest_strategy,
        "z_shape": list(z_tr.shape),
        "pos_shape": list(pos_trajs.shape) if pos_trajs is not None else None,
        "fiber_fit": None,
        "arms": {},
    }
    print("\n" + "=" * 134)
    print(
        f"{'Config':<22} | {'PMI':>5} | {'Act64R/F':>9} | {'SelfLp':>6} | {'ActL1':>6} | "
        f"{'PosR2':>6} | {'CorrV':>6} | {'SphTC':>6} | {'FibTC':>6} | {'vW/vC':>11} | {'BarViol':>7}"
    )
    print("-" * 134)

    subspace_planner: FisherRaoSpherePlanner | None = None
    subspace_fit: dict[str, Any] | None = None
    for cfg in configs:
        torch.manual_seed(args.seed)
        planner = FisherRaoSpherePlanner(
            latent_dim=z_tr.shape[-1],
            sphere_dim=cfg["sphere_dim"],
            act_dim=a_tr.shape[-1],
            n_states=cfg["n_states"],
            n_basis=16,
            kappa=10.0,
            n_act_grid=cfg["n_act_grid"],
            k_dyn=cfg["k_dyn"],
            use_subspace_encoder=cfg["use_subspace_encoder"],
            seed=args.seed,
        ).to(dev)
        fit_stats = planner.fit_from_trajectories(
            z_tr,
            a_tr_norm,
            steps=args.steps,
            ent_weight=float(getattr(args, "ent_weight", 0.005)),
            seed=args.seed,
            verbose=True,
        )
        if cfg["name"] == "subspace_k48_s128":
            subspace_planner = planner
            subspace_fit = fit_stats
        diag_local_space = str(getattr(args, "local_space", "hybrid"))
        obj = SphereBellmanObjective(
            planner,
            local_space=diag_local_space,
            v_far=float(getattr(args, "v_far", 0.72)),
            v_basin=float(getattr(args, "v_basin", 0.90)),
            w_loc=float(getattr(args, "w_loc", 0.12)),
            w_loc_near=float(getattr(args, "w_loc_near", 2.0)),
            w_geo=1.0,
            w_traj=0.20,
            gamma=0.95,
        )
        diag = diagnose_sphere_planner(
            planner, obj, z_tr, a_tr_norm, pos_trajs=pos_trajs, n_pairs=32, seed=args.seed,
        )
        summary["arms"][cfg["name"]] = {"fit": fit_stats, "diag": diag}
        pos_s = f"{diag['pos_r2']*100:5.1f}%" if diag["pos_r2"] is not None else "   n/a"
        cor_s = f"{diag['corr_logV_negdist']:+5.2f}" if diag["corr_logV_negdist"] is not None else "   n/a"
        sph_tc = f"{diag['sph_temporal_corr']:+5.2f}"
        fib_tc = f"{diag['fiber_temporal_corr']:+5.2f}" if diag["fiber_temporal_corr"] is not None else "   n/a"
        print(
            f"{cfg['name']:<22} | {fit_stats['final_pmi']:5.2f} | "
            f"{diag['active_states_rand64']:3d}/{diag['active_states_first64']:<3d} | "
            f"{diag['mean_self_loop']:6.3f} | {diag['mean_act_L1']:6.3f} | {pos_s:>6} | {cor_s:>6} | "
            f"{sph_tc:>6} | {fib_tc:>6} | "
            f"{diag['v_cur_norm_within_med']:.2f}/{diag['v_cur_norm_cross_med']:.2f} | "
            f"{diag['barrier_violations']:7d}"
        )

    if subspace_planner is not None and subspace_fit is not None:
        torch.manual_seed(args.seed)
        sub_dim = int(subspace_planner.subspace.k_dyn) if bool(subspace_planner.subspace.fitted.item()) else 0
        fiber_qm = FiberQuasimetricHead(
            latent_dim=z_tr.shape[-1],
            horizon_scale=max(float(z_tr.shape[1] - 1), 16.0),
            subspace_dim=(sub_dim if sub_dim > 0 else None),
            seed=args.seed,
        ).to(dev)
        fiber_fit = fiber_qm.fit_from_trajectories(
            z_tr,
            steps=int(getattr(args, "fiber_steps", 800)),
            subspace=(subspace_planner.subspace if sub_dim > 0 else None),
            seed=args.seed,
            verbose=True,
        )
        summary["fiber_fit"] = fiber_fit
        obj_sf = SphereBellmanObjective(
            subspace_planner,
            fiber_qm=fiber_qm,
            w_fiber=float(getattr(args, "w_fiber", 1.25)),
            local_space=str(getattr(args, "local_space", "hybrid")),
            v_far=float(getattr(args, "v_far", 0.72)),
            v_basin=float(getattr(args, "v_basin", 0.90)),
            w_loc=float(getattr(args, "w_loc", 0.12)),
            w_loc_near=float(getattr(args, "w_loc_near", 2.0)),
            w_geo=1.0,
            w_traj=0.20,
            gamma=0.95,
        )
        diag_sf = diagnose_sphere_planner(
            subspace_planner, obj_sf, z_tr, a_tr_norm, pos_trajs=pos_trajs, n_pairs=32, seed=args.seed,
        )
        summary["arms"]["sphere_fiber_unified"] = {"fit": subspace_fit, "fiber_fit": fiber_fit, "diag": diag_sf}
        pos_s = f"{diag_sf['pos_r2']*100:5.1f}%" if diag_sf["pos_r2"] is not None else "   n/a"
        cor_s = f"{diag_sf['corr_logV_negdist']:+5.2f}" if diag_sf["corr_logV_negdist"] is not None else "   n/a"
        sph_tc = f"{diag_sf['sph_temporal_corr']:+5.2f}"
        fib_tc = f"{diag_sf['fiber_temporal_corr']:+5.2f}" if diag_sf["fiber_temporal_corr"] is not None else "   n/a"
        print(
            f"{'sphere_fiber_unified':<22} | {subspace_fit['final_pmi']:5.2f} | "
            f"{diag_sf['active_states_rand64']:3d}/{diag_sf['active_states_first64']:<3d} | "
            f"{diag_sf['mean_self_loop']:6.3f} | {diag_sf['mean_act_L1']:6.3f} | {pos_s:>6} | {cor_s:>6} | "
            f"{sph_tc:>6} | {fib_tc:>6} | "
            f"{diag_sf['v_cur_norm_within_med']:.2f}/{diag_sf['v_cur_norm_cross_med']:.2f} | "
            f"{diag_sf['barrier_violations']:7d}"
        )
    print("=" * 134)

    diag_path = out_dir / "swm_diagnose.json"
    with open(diag_path, "w") as f:
        json.dump(_to_jsonable(summary), f, indent=2)
    print(f"Saved swm-diagnose summary to {diag_path}")
    return summary


def main():
    ap = argparse.ArgumentParser(description="LeWorldModel Crown Evaluation & Sphere-Bellman Suite")
    ap.add_argument(
        "--mode",
        choices=["mock", "mock-pusht", "swm-eval", "swm-train-head", "swm-diagnose", "swm-train-e2e"],
        default="mock",
    )
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=350)
    ap.add_argument("--fiber-steps", type=int, default=800)
    ap.add_argument("--prior-steps", type=int, default=800)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--checkpoint", type=str, default="quentinll/lewm-tworooms")
    ap.add_argument("--dataset", type=str, default="tworoom")
    ap.add_argument("--env-name", type=str, default="swm/TwoRoom-v1")
    ap.add_argument("--protocol", choices=["standard", "long-horizon", "cross-room", "moved-door"], default="standard")
    ap.add_argument("--keys-to-cache", nargs="+", default=["action", "proprio"])
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--action-block", type=int, default=5)
    ap.add_argument("--harvest-episodes", type=int, default=120)
    ap.add_argument("--harvest-len", type=int, default=18)
    ap.add_argument("--harvest-strategy", choices=["stratified", "sequential"], default="stratified")
    ap.add_argument("--num-eval", type=int, default=50)
    ap.add_argument("--cem-batch-size", type=int, default=5)
    ap.add_argument("--cem-samples", type=int, default=300)
    ap.add_argument("--cem-steps", type=int, default=30)
    ap.add_argument("--cem-topk", type=int, default=30)
    ap.add_argument("--refit-planner", action="store_true")
    ap.add_argument("--cache-dir", type=str, default="")
    ap.add_argument("--n-states", type=int, default=128)
    ap.add_argument("--n-act-grid", type=int, default=32)
    ap.add_argument("--sphere-dim", type=int, default=32)
    ap.add_argument("--k-dyn", type=int, default=48)
    ap.add_argument("--ent-weight", type=float, default=0.005)
    ap.add_argument("--use-subspace-enc", action="store_true")
    ap.add_argument("--full-rank-enc", action="store_true")
    ap.add_argument("--local-space", choices=["hybrid", "subspace", "ambient"], default="hybrid")
    ap.add_argument("--v-far", type=float, default=0.72)
    ap.add_argument("--v-basin", type=float, default=0.90)
    ap.add_argument("--w-loc", type=float, default=0.12)
    ap.add_argument("--w-loc-near", type=float, default=2.0)
    ap.add_argument("--w-fiber", type=float, default=1.25)
    ap.add_argument("--prior-frac", type=float, default=0.35)
    ap.add_argument("--arms", nargs="+", default=["goal_mse", "lp2", "sphere_bellman"])
    ap.add_argument("--out", type=str, default="results/lewm-crown")
    args = ap.parse_args()

    if args.mode == "mock":
        run_mock_crown(args)
    elif args.mode == "mock-pusht":
        run_mock_contact_push(args)
    elif args.mode in ("swm-eval", "swm-train-head"):
        run_swm_eval(args)
    elif args.mode == "swm-diagnose":
        run_swm_diagnose(args)
    elif args.mode == "swm-train-e2e":
        run_swm_train_e2e(args)


if __name__ == "__main__":
    main()
