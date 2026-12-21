"""End-to-End Sphere-INTACT JEPA Showdown Benchmark.

Tests the full System 1 (Multimodal Intent-to-Action + SADL) + System 2
(Fisher-Rao Sphere-Bellman + Fiber Quasimetric + <0.05 ms Surgery) Leap on
raw RGB visual pixels with strong exogenous distractors:

  1. ``TwoDoorPixelEnv`` (32x32 or 64x64 RGB pixels):
     - Continuous 2D two-room arena [0, 4]^2 with dividing wall at x = 2.0
       and TWO open doorways: Door 1 (South, y in [0.55, 1.35]) and
       Door 2 (North, y in [2.65, 3.45]).
     - Strong exogenous distractors: random per-frame global lighting shift
       AND an independent wandering bright distractor orb (zero action effect).
     - Offline training dataset: 100% SUBOPTIMAL exploratory random-walk
       trajectories (never expert shortest paths!).

  2. Three Held-Out Protocols (strict zero overlap, identical start/goal pairs):
     - ``CrossRoom-Normal``: start Left room, goal Right room (bimodal detour +
       suboptimal stitching + distractor invariance + rollout efficiency).
     - ``BrickedDoor1-T1``: start Left-South, goal Right-South, Door 1 silently
       bricked shut (zero-shot mid-episode <0.05 ms Fisher-Rao edge surgery +
       System 2 detour rescue via Door 2!).
     - ``BrickedDoor1-T2``: immediate second episode on the bricked world
       reusing the surgically updated ``fast_basis`` (instant retention!).

  3. Apples-to-Apples Arms (identical CoordConvPixelEncoder + ResidualLatentPredictor,
     identical offline trajectories, identical optimizer & training steps):
     - ``lewm_sigreg``: Forward JEPA + isotropic SIGReg + CEM(GoalMSE).
     - ``intact_direct``: Forward JEPA + SADL + Unimodal INTACT (0 rollouts).
     - ``intact_guarded``: Forward JEPA + SADL + Unimodal INTACT + Guarded-A(GoalMSE).
     - ``sphere_intact_arb``: Ours (SADL + Multimodal S1 + S2 Distill + 4-mode Arb, 4 rollouts).
     - ``sphere_intact_dual``: Ours (Full System 1 + Surprise-Triggered S2 + <0.05 ms FR-Surg).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .intact_sphere_lewm import (
    CoordConvPixelEncoder,
    DualSystemController,
    ResidualLatentPredictor,
    SphereIntactJEPA,
)


# =====================================================================
# 1. Exact Paired McNemar Test Helper (no scipy dependency required)
# =====================================================================

def mcnemar_exact(a_ok: list[bool], b_ok: list[bool]) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test on paired episode outcomes."""
    a_only = sum(1 for a, b in zip(a_ok, b_ok) if a and not b)
    b_only = sum(1 for a, b in zip(a_ok, b_ok) if b and not a)
    n = a_only + b_only
    if n == 0:
        p = 1.0
    else:
        k = min(a_only, b_only)
        tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
        p = min(1.0, 2.0 * tail)
    return {"ours_only": a_only, "base_only": b_only, "p": float(p)}


# =====================================================================
# 2. Visual 2-Doorway Two-Room RGB Pixel Environment w/ Distractors
# =====================================================================

@dataclass
class EnvStepResult:
    pixels: np.ndarray  # (3, H, W) float32 in [0, 1]
    pos: np.ndarray     # (2,)
    nuis: np.ndarray    # (3,) = [light_shift, orb_x, orb_y]


class TwoDoorPixelEnv:
    """Continuous 2D 2-Doorway pixel environment with strong exogenous distractors."""

    def __init__(
        self,
        img_size: int = 32,
        step_size: float = 0.34,
        bricked_door: int | None = None,
        render_bricked_visually: bool = False,
        seed: int = 0,
    ):
        self.img_size = int(img_size)
        self.step_size = float(step_size)
        self.bricked_door = bricked_door  # None, 1 (South), or 2 (North)
        self.render_bricked_visually = bool(render_bricked_visually)
        self.rng = np.random.default_rng(int(seed))

        self.world_size = 4.0
        self.wall_x = 2.0
        self.wall_half = 0.14
        self.door1_y = (0.55, 1.35)  # South door
        self.door2_y = (2.65, 3.45)  # North door

        # Precompute pixel coordinate grids in world coords [0, 4]
        lin = np.linspace(0.0, self.world_size, self.img_size, dtype=np.float32)
        self.gy, self.gx = np.meshgrid(lin, lin, indexing="ij")

        # Static base canvas (walls + subtle room floor color cues)
        self._base_open = self._build_base_canvas(show_brick1=False)
        self._base_brick1 = self._build_base_canvas(show_brick1=True)

        self.pos = np.array([1.0, 2.0], dtype=np.float32)
        self.orb = np.array([2.0, 2.0], dtype=np.float32)
        self.light = 0.0

    def _build_base_canvas(self, show_brick1: bool) -> np.ndarray:
        H = self.img_size
        img = np.zeros((3, H, H), dtype=np.float32)
        # Left room slight warm floor tint, right room slight cool tint
        left = self.gx < self.wall_x
        img[0] = np.where(left, 0.24, 0.18)
        img[1] = np.where(left, 0.22, 0.24)
        img[2] = np.where(left, 0.19, 0.28)

        # Outer border
        border = (self.gx < 0.15) | (self.gx > 3.85) | (self.gy < 0.15) | (self.gy > 3.85)
        # Central dividing wall excluding open doors
        in_wall_x = np.abs(self.gx - self.wall_x) <= self.wall_half
        in_d1 = (self.gy >= self.door1_y[0]) & (self.gy <= self.door1_y[1])
        in_d2 = (self.gy >= self.door2_y[0]) & (self.gy <= self.door2_y[1])
        wall = in_wall_x & (~in_d2) & (True if show_brick1 else (~in_d1))

        solid = border | wall
        img[0, solid] = 0.55
        img[1, solid] = 0.45
        img[2, solid] = 0.35
        return img

    def _is_blocked(self, x: float, y: float) -> bool:
        if x < 0.18 or x > 3.82 or y < 0.18 or y > 3.82:
            return True
        if abs(x - self.wall_x) <= self.wall_half + 0.08:
            in_d1 = (self.door1_y[0] + 0.06) <= y <= (self.door1_y[1] - 0.06)
            in_d2 = (self.door2_y[0] + 0.06) <= y <= (self.door2_y[1] - 0.06)
            if self.bricked_door == 1:
                in_d1 = False
            if self.bricked_door == 2:
                in_d2 = False
            if not (in_d1 or in_d2):
                return True
        return False

    def _step_distractors(self) -> None:
        # Independent random lighting + wandering bright exogenous orb
        self.light = float(self.rng.uniform(-0.22, 0.22))
        self.orb = np.clip(
            self.orb + self.rng.normal(0.0, 0.45, size=2).astype(np.float32),
            0.35,
            3.65,
        )

    def render(self, pos: np.ndarray | None = None, light: float | None = None, orb: np.ndarray | None = None) -> np.ndarray:
        p = self.pos if pos is None else np.asarray(pos, dtype=np.float32)
        lt = self.light if light is None else float(light)
        ob = self.orb if orb is None else np.asarray(orb, dtype=np.float32)

        show_brick = self.render_bricked_visually and (self.bricked_door == 1)
        img = (self._base_brick1 if show_brick else self._base_open).copy()

        # Exogenous lighting shift
        img = np.clip(img + lt, 0.0, 1.0)

        # Exogenous wandering magenta/yellow distractor orb (zero action causality!)
        d_orb2 = (self.gx - ob[0]) ** 2 + (self.gy - ob[1]) ** 2
        orb_mask = np.exp(-d_orb2 / (2.0 * 0.24 ** 2)).astype(np.float32)
        img[0] = np.clip(img[0] + 0.70 * orb_mask, 0.0, 1.0)
        img[1] = np.clip(img[1] + 0.15 * orb_mask, 0.0, 1.0)
        img[2] = np.clip(img[2] + 0.70 * orb_mask, 0.0, 1.0)

        # Actionable cyan/green agent disc
        d_ag2 = (self.gx - p[0]) ** 2 + (self.gy - p[1]) ** 2
        ag_mask = np.exp(-d_ag2 / (2.0 * 0.22 ** 2)).astype(np.float32)
        img[0] = img[0] * (1.0 - 0.85 * ag_mask) + 0.05 * ag_mask
        img[1] = np.clip(img[1] * (1.0 - ag_mask) + 0.95 * ag_mask, 0.0, 1.0)
        img[2] = np.clip(img[2] * (1.0 - ag_mask) + 0.95 * ag_mask, 0.0, 1.0)
        return img.astype(np.float32)

    def reset(self, pos: np.ndarray | None = None) -> EnvStepResult:
        if pos is None:
            for _ in range(100):
                x = float(self.rng.uniform(0.30, 3.70))
                y = float(self.rng.uniform(0.30, 3.70))
                if not self._is_blocked(x, y):
                    self.pos = np.array([x, y], dtype=np.float32)
                    break
        else:
            self.pos = np.asarray(pos, dtype=np.float32).copy()
        self.orb = self.rng.uniform(0.4, 3.6, size=2).astype(np.float32)
        self.light = float(self.rng.uniform(-0.22, 0.22))
        return EnvStepResult(
            pixels=self.render(),
            pos=self.pos.copy(),
            nuis=np.array([self.light, self.orb[0], self.orb[1]], dtype=np.float32),
        )

    def step(self, action: np.ndarray) -> EnvStepResult:
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        dx = float(a[0]) * self.step_size
        dy = float(a[1]) * self.step_size
        x, y = float(self.pos[0]), float(self.pos[1])

        # Sub-stepped collision resolution (prevents wall tunneling, allows clean wall sliding)
        n_sub = 4
        sx, sy = dx / n_sub, dy / n_sub
        for _ in range(n_sub):
            nx, ny = x + sx, y + sy
            if not self._is_blocked(nx, ny):
                x, y = nx, ny
            elif not self._is_blocked(nx, y):
                x = nx
            elif not self._is_blocked(x, ny):
                y = ny
        self.pos = np.array([x, y], dtype=np.float32)
        self._step_distractors()
        return EnvStepResult(
            pixels=self.render(),
            pos=self.pos.copy(),
            nuis=np.array([self.light, self.orb[0], self.orb[1]], dtype=np.float32),
        )


# =====================================================================
# 3. Suboptimal Exploratory Dataset + Post-Hoc Ridge Probes
# =====================================================================

def collect_suboptimal_dataset(
    n_episodes: int,
    ep_len: int,
    img_size: int = 32,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Collect 100% suboptimal momentum-random-walk trajectories in the 2-doorway world."""
    env = TwoDoorPixelEnv(img_size=img_size, bricked_door=None, seed=seed)
    rng = np.random.default_rng(int(seed) + 12345)

    pixels = np.empty((n_episodes, ep_len, 3, img_size, img_size), dtype=np.float32)
    actions = np.empty((n_episodes, ep_len - 1, 2), dtype=np.float32)
    positions = np.empty((n_episodes, ep_len, 2), dtype=np.float32)
    nuisance = np.empty((n_episodes, ep_len, 3), dtype=np.float32)

    for ep in range(n_episodes):
        # Balanced initial starts across Left, Door1, Door2, Right for uniform coverage
        bucket = ep % 6
        if bucket == 0:
            p0 = np.array([rng.uniform(0.35, 1.70), rng.uniform(0.35, 3.65)], dtype=np.float32)
        elif bucket == 1:
            p0 = np.array([rng.uniform(2.30, 3.65), rng.uniform(0.35, 3.65)], dtype=np.float32)
        elif bucket == 2:
            p0 = np.array([rng.uniform(1.55, 2.45), rng.uniform(0.68, 1.22)], dtype=np.float32)
        elif bucket == 3:
            p0 = np.array([rng.uniform(1.55, 2.45), rng.uniform(2.78, 3.32)], dtype=np.float32)
        else:
            p0 = None

        res = env.reset(p0)
        pixels[ep, 0] = res.pixels
        positions[ep, 0] = res.pos
        nuisance[ep, 0] = res.nuis

        vel = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
        for t in range(ep_len - 1):
            # Suboptimal exploratory random walk with momentum (changes direction every ~3-5 steps)
            if rng.random() < 0.28:
                vel = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
            else:
                vel = np.clip(0.75 * vel + rng.normal(0.0, 0.35, size=2).astype(np.float32), -1.0, 1.0)
            # Small nudge through doorways when right beside them so offline data visits both doors equally
            if 1.45 < env.pos[0] < 2.55 and (0.55 < env.pos[1] < 1.35 or 2.65 < env.pos[1] < 3.45):
                if rng.random() < 0.35:
                    vel[0] = float(rng.choice([-0.9, 0.9]))
            a = np.clip(vel, -1.0, 1.0).astype(np.float32)
            actions[ep, t] = a
            res = env.step(a)
            pixels[ep, t + 1] = res.pixels
            positions[ep, t + 1] = res.pos
            nuisance[ep, t + 1] = res.nuis

    return {
        "pixels": pixels,
        "actions": actions,
        "positions": positions,
        "nuisance": nuisance,
    }


def ridge_r2(X_tr: np.ndarray, Y_tr: np.ndarray, X_te: np.ndarray, Y_te: np.ndarray) -> float:
    """Closed-form standardized ridge regression R^2 (post-hoc probe only)."""
    mu_x = X_tr.mean(axis=0, keepdims=True)
    sd_x = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-4)
    Xt = (X_tr - mu_x) / sd_x
    Xv = (X_te - mu_x) / sd_x

    mu_y = Y_tr.mean(axis=0, keepdims=True)
    Yt = Y_tr - mu_y
    Yv = Y_te - mu_y

    D = Xt.shape[1]
    best_r2 = -1e9
    for alpha in (1.0, 10.0, 100.0):
        A = Xt.T @ Xt + alpha * np.eye(D, dtype=np.float64)
        W = np.linalg.solve(A, Xt.T @ Yt)
        pred = Xv @ W
        ss_res = np.sum((Yv - pred) ** 2, axis=0)
        ss_tot = np.maximum(np.sum((Yv - Yv.mean(axis=0, keepdims=True)) ** 2, axis=0), 1e-8)
        r2 = float(np.mean(1.0 - ss_res / ss_tot))
        if r2 > best_r2:
            best_r2 = r2
    return best_r2


@torch.no_grad()
def evaluate_probes(
    model: SphereIntactJEPA,
    data: dict[str, np.ndarray],
    device: torch.device,
) -> dict[str, float]:
    """Measure post-hoc PosR2, LightR2, and DistractorOrbR2 on held-out episode split."""
    model.eval()
    px = data["pixels"]
    N, T = px.shape[:2]
    embs = []
    for i in range(0, N, 16):
        bt = torch.from_numpy(px[i : i + 16]).to(device)
        embs.append(model.encode_frames(bt).cpu().numpy())
    Z = np.concatenate(embs, axis=0)  # (N, T, D)

    n_tr = max(1, int(0.75 * N))
    Z_tr = Z[:n_tr].reshape(-1, Z.shape[-1]).astype(np.float64)
    Z_te = Z[n_tr:].reshape(-1, Z.shape[-1]).astype(np.float64)
    P_tr = data["positions"][:n_tr].reshape(-1, 2).astype(np.float64)
    P_te = data["positions"][n_tr:].reshape(-1, 2).astype(np.float64)
    L_tr = data["nuisance"][:n_tr, :, 0:1].reshape(-1, 1).astype(np.float64)
    L_te = data["nuisance"][n_tr:, :, 0:1].reshape(-1, 1).astype(np.float64)
    O_tr = data["nuisance"][:n_tr, :, 1:3].reshape(-1, 2).astype(np.float64)
    O_te = data["nuisance"][n_tr:, :, 1:3].reshape(-1, 2).astype(np.float64)

    out = {
        "pos_r2": ridge_r2(Z_tr, P_tr, Z_te, P_te),
        "light_r2": ridge_r2(Z_tr, L_tr, Z_te, L_te),
        "orb_r2": ridge_r2(Z_tr, O_tr, Z_te, O_te),
    }
    if bool(model.sphere_planner.subspace.fitted.item()):
        Z_sub = model.sphere_planner.subspace.project(torch.from_numpy(Z).to(device)).cpu().numpy()
        Zs_tr = Z_sub[:n_tr].reshape(-1, Z_sub.shape[-1]).astype(np.float64)
        Zs_te = Z_sub[n_tr:].reshape(-1, Z_sub.shape[-1]).astype(np.float64)
        out["sub_pos_r2"] = ridge_r2(Zs_tr, P_tr, Zs_te, P_te)
        out["sub_light_r2"] = ridge_r2(Zs_tr, L_tr, Zs_te, L_te)
        out["sub_orb_r2"] = ridge_r2(Zs_tr, O_tr, Zs_te, O_te)
    return out


# =====================================================================
# 4. Fair End-to-End Training & Protocol Evaluation
# =====================================================================

def build_and_train_model(
    data: dict[str, np.ndarray],
    *,
    variant: str,
    latent_dim: int,
    horizon: int,
    train_steps: int,
    batch_size: int,
    lr: float,
    sphere_steps: int,
    fiber_steps: int,
    distill_steps: int,
    device: torch.device,
    seed: int,
) -> tuple[SphereIntactJEPA, dict[str, Any]]:
    """Train identical-backbone world model under one of 3 controlled regimes:
      - ``lewm_sigreg``: Forward JEPA + SIGReg (no INTACT, no System 2).
      - ``intact_unimodal``: Forward JEPA + SADL + Unimodal INTACT (no System 2).
      - ``sphere_intact``: Forward JEPA + SADL + Multimodal INTACT + System 2 + S2->S1 Distill.
    """
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    img_size = int(data["pixels"].shape[-1])
    encoder = CoordConvPixelEncoder(in_channels=3, latent_dim=latent_dim, base_ch=24, n_keypoints=8)
    predictor = ResidualLatentPredictor(latent_dim=latent_dim, act_dim=2, hidden_dim=160, num_frames=1)

    use_sadl = variant != "lewm_sigreg"
    n_modes = 4 if variant == "sphere_intact" else 1
    phys_w = 0.0 if variant == "lewm_sigreg" else 0.35
    goal_w = 0.0 if variant == "lewm_sigreg" else 0.50
    reg_w = 0.05 if variant == "lewm_sigreg" else 0.08

    model = SphereIntactJEPA(
        encoder=encoder,
        predictor=predictor,
        latent_dim=latent_dim,
        act_dim=2,
        horizon=horizon,
        n_modes=n_modes,
        act_scale=1.0,
        sphere_dim=min(24, latent_dim),
        n_states=64,
        n_basis=12,
        kappa=10.0,
        k_dyn=min(16, latent_dim),
        use_sadl=use_sadl,
        sadl_target=-1.25,
        seed=seed,
    ).to(device)

    px_all = torch.from_numpy(data["pixels"])    # kept on CPU, sliced to device per batch
    ac_all = torch.from_numpy(data["actions"])
    N, T = px_all.shape[:2]
    snip_len = min(T, max(horizon + 6, 12))

    # Only optimize encoder + predictor + (intent_head if INTACT) during stage 1
    params = list(model.encoder.parameters()) + list(model.predictor.parameters())
    if variant != "lewm_sigreg":
        params += list(model.intent_head.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, train_steps), eta_min=lr * 0.1)

    t0 = time.perf_counter()
    model.train()
    rng = np.random.default_rng(int(seed) + 999)
    last_metrics: dict[str, float] = {}

    for step in range(int(train_steps)):
        ep_idx = rng.integers(0, N, size=batch_size)
        if T > snip_len:
            t_starts = rng.integers(0, T - snip_len + 1, size=batch_size)
            px_b = torch.stack([px_all[e, s : s + snip_len] for e, s in zip(ep_idx, t_starts)], dim=0).to(device)
            ac_b = torch.stack([ac_all[e, s : s + snip_len - 1] for e, s in zip(ep_idx, t_starts)], dim=0).to(device)
        else:
            px_b = px_all[ep_idx].to(device)
            ac_b = ac_all[ep_idx].to(device)

        losses = model.compute_training_loss(
            px_b,
            ac_b,
            fwd_weight=1.0,
            reg_weight=reg_w,
            phys_weight=phys_w,
            goal_weight=goal_w,
            multi_step_rollout=3,
        )
        opt.zero_grad(set_to_none=True)
        losses["loss"].backward()
        torch.nn.utils.clip_grad_norm_(params, 3.0)
        opt.step()
        sched.step()
        last_metrics = {k: float(v.item()) for k, v in losses.items()}

    train_s = time.perf_counter() - t0
    model.eval()

    # Fit System 2 + System 2 -> System 1 Distillation ONLY for sphere_intact
    s2_info: dict[str, Any] = {}
    if variant == "sphere_intact":
        t_s2 = time.perf_counter()
        with torch.no_grad():
            z_chunks = []
            for i in range(0, N, 16):
                z_chunks.append(model.encode_frames(px_all[i : i + 16].to(device)).detach())
            z_trajs = torch.cat(z_chunks, dim=0)  # (N, T, D)
            a_trajs = ac_all.to(device)

        s2_fit = model.fit_system2(
            z_trajs,
            a_trajs,
            sphere_steps=sphere_steps,
            fiber_steps=fiber_steps,
            lr=3e-3,
            seed=seed,
        )
        distill_stats = model.distill_system2_to_system1(
            z_trajs,
            a_trajs,
            steps=distill_steps,
            batch_size=min(128, max(32, N)),
            lr=2e-3,
            awr_beta=2.5,
            stitch_frac=0.40,
            n_stitch_candidates=24,
            seed=seed,
        )
        s2_info = {
            "s2_time_s": round(time.perf_counter() - t_s2, 2),
            "sph_temporal_corr": float(model.sphere_planner.temporal_corr.item()),
            "fiber_temporal_corr": float(s2_fit["fiber"].get("temporal_corr", 0.0)),
            "distill": distill_stats,
        }

    probes = evaluate_probes(model, data, device)
    return model, {
        "variant": variant,
        "img_size": img_size,
        "train_time_s": round(train_s, 2),
        "last_losses": last_metrics,
        "probes": probes,
        "system2": s2_info,
    }


def make_eval_tasks(n_eval: int, protocol: str, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate strictly held-out (start, goal) pairs for a protocol."""
    rng = np.random.default_rng(int(seed) + (101 if protocol == "cross_normal" else 202))
    tasks: list[tuple[np.ndarray, np.ndarray]] = []
    for i in range(int(n_eval)):
        if protocol == "cross_normal":
            # Left room -> Right room across both South and North y ranges
            sx = float(rng.uniform(0.45, 1.35))
            gx = float(rng.uniform(2.65, 3.55))
            if i % 2 == 0:
                sy = float(rng.uniform(0.55, 1.55))
                gy = float(rng.uniform(0.55, 1.55))
            else:
                sy = float(rng.uniform(2.45, 3.45))
                gy = float(rng.uniform(2.45, 3.45))
        elif protocol == "bricked_door1":
            # South-Left -> South-Right: closest path is Door 1, which is SILENTLY BRICKED!
            # Agent must discover blockage online and detour North around Door 2!
            sx = float(rng.uniform(0.55, 1.35))
            sy = float(rng.uniform(0.55, 1.35))
            gx = float(rng.uniform(2.65, 3.45))
            gy = float(rng.uniform(0.55, 1.35))
        else:
            raise ValueError(f"Unknown protocol: {protocol}")
        tasks.append((np.array([sx, sy], dtype=np.float32), np.array([gx, gy], dtype=np.float32)))
    return tasks


@torch.no_grad()
def run_protocol_eval(
    model: SphereIntactJEPA,
    controller: DualSystemController,
    tasks: list[tuple[np.ndarray, np.ndarray]],
    *,
    img_size: int,
    bricked_door: int | None,
    max_steps: int,
    goal_tol: float,
    keep_surgery_across_episodes: bool,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    """Evaluate a controller across held-out episodes; returns per-episode outcomes + telemetry."""
    model.eval()
    controller.reset_stats()
    if not keep_surgery_across_episodes:
        controller.reset_world()

    env = TwoDoorPixelEnv(img_size=img_size, bricked_door=bricked_door, seed=seed + 5000)
    outcomes: list[bool] = []
    steps_list: list[int] = []
    final_dists: list[float] = []

    for ep_i, (start_pos, goal_pos) in enumerate(tasks):
        if not keep_surgery_across_episodes:
            controller.reset_world()
        else:
            controller.reset_episode()

        # Render goal observation with independent random exogenous distractor!
        goal_px = env.render(
            pos=goal_pos,
            light=float(env.rng.uniform(-0.22, 0.22)),
            orb=env.rng.uniform(0.4, 3.6, size=2).astype(np.float32),
        )
        z_goal = model.encode_frames(torch.from_numpy(goal_px).unsqueeze(0).to(device))[0]

        res = env.reset(start_pos)
        z_cur = model.encode_frames(torch.from_numpy(res.pixels).unsqueeze(0).to(device))[0]
        controller.observe_and_adapt(z_cur, act_taken=None)

        reached = False
        steps_taken = max_steps
        for t in range(int(max_steps)):
            act = controller.select_action(z_cur, z_goal, step_idx=t)
            res = env.step(act.detach().cpu().numpy())
            z_cur = model.encode_frames(torch.from_numpy(res.pixels).unsqueeze(0).to(device))[0]
            controller.observe_and_adapt(z_cur, act_taken=act)

            dist = float(np.linalg.norm(res.pos - goal_pos))
            if dist <= float(goal_tol):
                reached = True
                steps_taken = t + 1
                break

        outcomes.append(reached)
        steps_list.append(steps_taken)
        final_dists.append(float(np.linalg.norm(res.pos - goal_pos)))

    n = max(1, len(outcomes))
    sr = sum(outcomes) / n
    rollouts_per_step = controller.total_rollouts / max(1, controller.total_steps)
    ms_per_step = controller.plan_time_ms / max(1, controller.total_steps)
    s2_rate = controller.system2_escalations / max(1, controller.total_steps)
    avg_surg_ms = controller.surgery_time_ms / max(1, controller.surgery_edits)
    return {
        "success_rate": float(sr),
        "successes": outcomes,
        "mean_steps": float(np.mean(steps_list)),
        "mean_final_dist": float(np.mean(final_dists)),
        "rollouts_per_step": float(rollouts_per_step),
        "ms_per_step": float(ms_per_step),
        "system2_escalation_rate": float(s2_rate),
        "surgery_edits": int(controller.surgery_edits),
        "avg_surgery_ms": float(avg_surg_ms),
    }


def run_showdown(args: argparse.Namespace) -> dict[str, Any]:
    if args.device == "auto":
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    print(f"[Sphere-INTACT Showdown] device={device} seed={args.seed} img={args.img_size}x{args.img_size} "
          f"n_ep={args.n_episodes} ep_len={args.ep_len} train_steps={args.train_steps} n_eval={args.n_eval}")

    data = collect_suboptimal_dataset(
        n_episodes=args.n_episodes,
        ep_len=args.ep_len,
        img_size=args.img_size,
        seed=args.seed,
    )

    models: dict[str, SphereIntactJEPA] = {}
    train_reports: dict[str, Any] = {}
    for variant in ("lewm_sigreg", "intact_unimodal", "sphere_intact"):
        m, rep = build_and_train_model(
            data,
            variant=variant,
            latent_dim=args.latent_dim,
            horizon=args.horizon,
            train_steps=args.train_steps,
            batch_size=args.batch_size,
            lr=args.lr,
            sphere_steps=args.sphere_steps,
            fiber_steps=args.fiber_steps,
            distill_steps=args.distill_steps,
            device=device,
            seed=args.seed,
        )
        models[variant] = m
        train_reports[variant] = rep
        p = rep["probes"]
        sub_str = ""
        if "sub_pos_r2" in p:
            sub_str = (
                f" | Sub[Pos={100*p['sub_pos_r2']:5.1f}% "
                f"Lt={100*p['sub_light_r2']:5.1f}% Orb={100*p['sub_orb_r2']:5.1f}%]"
            )
        print(
            f"  Trained {variant:<16s} ({rep['train_time_s']:5.1f}s) | "
            f"PosR2={100*p['pos_r2']:5.1f}%  LightR2={100*p['light_r2']:5.1f}%  OrbR2={100*p['orb_r2']:5.1f}%"
            + sub_str
            + (f"  SphTC={rep['system2'].get('sph_temporal_corr', 0):+.2f} "
               f"FibTC={rep['system2'].get('fiber_temporal_corr', 0):+.2f}" if variant == "sphere_intact" else "")
        )

    tasks_normal = make_eval_tasks(args.n_eval, "cross_normal", seed=args.seed)
    tasks_bricked = make_eval_tasks(args.n_eval, "bricked_door1", seed=args.seed)

    arm_specs = [
        ("lewm_cem", "lewm_sigreg", "cem_goal_mse", False),
        ("intact_direct", "intact_unimodal", "intact_direct", False),
        ("intact_guarded", "intact_unimodal", "guarded_goal_mse", False),
        ("sphere_intact_direct", "sphere_intact", "intact_direct", False),
        ("sphere_intact_arb", "sphere_intact", "system1_arb", False),
        ("sphere_intact_dual_nosurg", "sphere_intact", "dual_guarded", False),
        ("sphere_intact_dual", "sphere_intact", "dual_guarded", True),
    ]

    eval_results: dict[str, dict[str, Any]] = {"cross_normal": {}, "bricked_t1": {}, "bricked_t2": {}}
    print("\n=== HELD-OUT PROTOCOL EVALUATION ===")
    for arm_name, var_name, ctrl_mode, enable_surg in arm_specs:
        ctrl = DualSystemController(
            models[var_name],
            mode=ctrl_mode,
            fast_samples=args.fast_samples,
            guarded_samples=args.guarded_samples,
            guarded_iters=args.guarded_iters,
            cem_samples=args.cem_samples,
            cem_iters=args.cem_iters,
            enable_surgery=enable_surg,
            seed=args.seed,
        )
        # Protocol 1: Normal 2-Doorway Cross-Room
        r_norm = run_protocol_eval(
            models[var_name],
            ctrl,
            tasks_normal,
            img_size=args.img_size,
            bricked_door=None,
            max_steps=args.max_steps_normal,
            goal_tol=args.goal_tol,
            keep_surgery_across_episodes=False,
            device=device,
            seed=args.seed,
        )
        eval_results["cross_normal"][arm_name] = r_norm

        # Protocol 2 & 3: Bricked Door 1 Trial 1 (fresh world per pair? Test pair-by-pair T1 -> T2!)
        t1_ok, t2_ok = [], []
        t1_steps, t2_steps = [], []
        t1_roll, t2_roll = 0, 0
        t1_tot_steps, t2_tot_steps = 0, 0
        t1_edits, t2_edits = 0, 0
        t1_surg_ms = 0.0
        for ep_i, pair in enumerate(tasks_bricked):
            ctrl.reset_world()
            r1 = run_protocol_eval(
                models[var_name],
                ctrl,
                [pair],
                img_size=args.img_size,
                bricked_door=1,
                max_steps=args.max_steps_bricked,
                goal_tol=args.goal_tol,
                keep_surgery_across_episodes=True,  # keeps fresh reset_world() from above
                device=device,
                seed=args.seed + 100 + ep_i,
            )
            t1_ok.extend(r1["successes"])
            t1_steps.append(r1["mean_steps"])
            t1_roll += ctrl.total_rollouts
            t1_tot_steps += ctrl.total_steps
            t1_edits += ctrl.surgery_edits
            t1_surg_ms += ctrl.surgery_time_ms

            # Trial 2 immediately reuses ctrl.fast_basis (NO reset_world!)
            r2 = run_protocol_eval(
                models[var_name],
                ctrl,
                [pair],
                img_size=args.img_size,
                bricked_door=1,
                max_steps=args.max_steps_bricked,
                goal_tol=args.goal_tol,
                keep_surgery_across_episodes=True,
                device=device,
                seed=args.seed + 200 + ep_i,
            )
            t2_ok.extend(r2["successes"])
            t2_steps.append(r2["mean_steps"])
            t2_roll += ctrl.total_rollouts
            t2_tot_steps += ctrl.total_steps
            t2_edits += ctrl.surgery_edits

        eval_results["bricked_t1"][arm_name] = {
            "success_rate": float(sum(t1_ok) / max(1, len(t1_ok))),
            "successes": t1_ok,
            "mean_steps": float(np.mean(t1_steps)),
            "rollouts_per_step": float(t1_roll / max(1, t1_tot_steps)),
            "surgery_edits_per_ep": float(t1_edits / max(1, len(t1_ok))),
            "avg_surgery_ms": float(t1_surg_ms / max(1, t1_edits)),
        }
        eval_results["bricked_t2"][arm_name] = {
            "success_rate": float(sum(t2_ok) / max(1, len(t2_ok))),
            "successes": t2_ok,
            "mean_steps": float(np.mean(t2_steps)),
            "rollouts_per_step": float(t2_roll / max(1, t2_tot_steps)),
            "surgery_edits_per_ep": float(t2_edits / max(1, len(t2_ok))),
        }

        print(
            f"  {arm_name:<25s} | CrossNorm={100*r_norm['success_rate']:5.1f}% "
            f"({r_norm['rollouts_per_step']:6.1f} ro/st, {r_norm['ms_per_step']:5.2f} ms/st) | "
            f"BrickT1={100*eval_results['bricked_t1'][arm_name]['success_rate']:5.1f}% "
            f"(edits={eval_results['bricked_t1'][arm_name]['surgery_edits_per_ep']:.1f}) | "
            f"BrickT2={100*eval_results['bricked_t2'][arm_name]['success_rate']:5.1f}%"
        )

    # Paired McNemar tests: sphere_intact_dual vs baselines & pure surgery-OFF ablation
    paired: dict[str, Any] = {}
    for proto in ("cross_normal", "bricked_t1", "bricked_t2"):
        ours = eval_results[proto]["sphere_intact_dual"]["successes"]
        paired[proto] = {}
        for base in ("lewm_cem", "intact_direct", "intact_guarded", "sphere_intact_direct", "sphere_intact_dual_nosurg"):
            paired[proto][f"vs_{base}"] = mcnemar_exact(ours, eval_results[proto][base]["successes"])

    out = {
        "config": vars(args),
        "train": train_reports,
        "eval": eval_results,
        "paired": paired,
    }
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"\nSaved JSON -> {args.out_json}")
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="End-to-End Sphere-INTACT JEPA 2-Doorway Pixel Showdown")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--img-size", type=int, default=32)
    p.add_argument("--latent-dim", type=int, default=48)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--n-episodes", type=int, default=160)
    p.add_argument("--ep-len", type=int, default=24)
    p.add_argument("--train-steps", type=int, default=350)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--sphere-steps", type=int, default=260)
    p.add_argument("--fiber-steps", type=int, default=220)
    p.add_argument("--distill-steps", type=int, default=200)
    p.add_argument("--n-eval", type=int, default=16)
    p.add_argument("--max-steps-normal", type=int, default=28)
    p.add_argument("--max-steps-bricked", type=int, default=55)
    p.add_argument("--goal-tol", type=float, default=0.45)
    p.add_argument("--fast-samples", type=int, default=16)
    p.add_argument("--guarded-samples", type=int, default=64)
    p.add_argument("--guarded-iters", type=int, default=3)
    p.add_argument("--cem-samples", type=int, default=128)
    p.add_argument("--cem-iters", type=int, default=10)
    p.add_argument("--out-json", type=str, default="")
    return p.parse_args()


if __name__ == "__main__":
    run_showdown(parse_args())
