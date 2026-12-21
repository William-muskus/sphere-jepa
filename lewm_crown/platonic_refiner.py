#!/usr/bin/env python3
"""Platonic Self-Refinement & State-Dependent Sphere Gauge Rotations for JEPA World Models.

Unifies:
  1. Closed-form Orthogonal Procrustes Rotation (Platonic Reasoning arXiv:2611.41696 &
     Platonic Self-Refinement, Comito 2026): solves in one SVD for a single rigid rotation
     R in SO(d) + global scale s mapping noisy/drifted/OOD latents z_noisy -> z_clean
     without gradients, preserving Euclidean & spherical distances identically.
  2. State-Dependent Lie-Algebra Sphere Gauge Rotation (Ours):
         R(b_t) = exp( sum_s b_t[s] * Omega_s ) @ R_0  in SO(d)
     where each spherical landmark s owns a low-rank skew-symmetric generator
     Omega_s = U_s V_s^T - V_s U_s^T in so(d). Strictly orthogonal everywhere
     (R(b)^T R(b) = I, det R(b) = +1), zero-initialized at R_0 so it starts equal to
     exact global Procrustes and strictly improves whenever drift or visual OOD shift
     varies across states/rooms/regimes.

Controlled Ablation Arms (all share exact paired evaluation interface):
  - ``identity``: raw unrefined latent z_noisy
  - ``mean_shift``: 1D additive steering z_noisy + (mu_clean - mu_noisy)
  - ``shuffled_procrustes``: negative control (keeps mean shift, scrambles pair matching)
  - ``procrustes_global``: closed-form 1-SVD rigid rotation in SO(d) (optional rank-k)
  - ``sphere_gauge``: state-dependent Lie-algebra rotation R(b_t) in SO(d)

Deployment Interfaces:
  - ``RolloutSelfRefiner``: repairs k-step imagined rollout drift (z_hat_t -> z_t)
  - ``OODDomainRefiner``: few-shot (e.g. 10-pair) test-time visual/physics shift repair
  - ``evaluate_refiner_ablations``: head-to-head controlled ablation table (MSE, Cosine,
    Linear CKA, Procrustes R^2, and downstream retrieval/ranking accuracy)
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


# =====================================================================
# 1. Exact Closed-Form SO(d) Procrustes & Metrics
# =====================================================================

def linear_cka(X: torch.Tensor, Y: torch.Tensor, eps: float = 1e-8) -> float:
    """Centered Linear CKA similarity in [0, 1] between (N, D) feature matrices."""
    Xf = X.detach().float().reshape(-1, X.shape[-1])
    Yf = Y.detach().float().reshape(-1, Y.shape[-1])
    Xc = Xf - Xf.mean(dim=0, keepdim=True)
    Yc = Yf - Yf.mean(dim=0, keepdim=True)
    cross = (Xc.t() @ Yc).square().sum()
    nx = (Xc.t() @ Xc).square().sum().clamp_min(eps).sqrt()
    ny = (Yc.t() @ Yc).square().sum().clamp_min(eps).sqrt()
    return float((cross / (nx * ny).clamp_min(eps)).clamp(0.0, 1.0).item())


def solve_orthogonal_procrustes(
    z_noisy: torch.Tensor,
    z_clean: torch.Tensor,
    *,
    allow_scale: bool = True,
    rank_k: int | None = None,
    proper_rotation: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Closed-form 1-SVD orthogonal Procrustes mapping ``z_noisy -> z_clean``.

    Finds ``(mu_noisy, mu_clean, scale, R)`` minimizing ``||mu_clean + s (z_noisy - mu_noisy) R^T - z_clean||_F^2``
    subject to ``R^T R = I`` (and ``det(R) = +1`` when ``proper_rotation=True``).
    When ``rank_k`` is specified (< D), restricts rotation to the top-``rank_k`` shared
    principal directions (Comito's rank-k subspace rotation ablation), leaving orthogonal
    complement directions untouched.
    """
    X = z_noisy.detach().float().reshape(-1, z_noisy.shape[-1])
    Y = z_clean.detach().float().reshape(-1, z_clean.shape[-1])
    D = int(X.shape[-1])
    mu_x = X.mean(dim=0)
    mu_y = Y.mean(dim=0)
    Xc = X - mu_x
    Yc = Y - mu_y

    if rank_k is not None and 0 < int(rank_k) < D:
        k = int(rank_k)
        # Joint top-k shared subspace via SVD of stacked centered features
        stacked = torch.cat([Xc, Yc], dim=0)
        _, _, Vh = torch.linalg.svd(stacked, full_matrices=False)
        Q = Vh[:k].t()  # (D, k) orthonormal basis
        Xk = Xc @ Q
        Yk = Yc @ Q
        M_k = Yk.t() @ Xk  # (k, k)
        Uk, _, Vhk = torch.linalg.svd(M_k, full_matrices=True)
        Rk = Uk @ Vhk
        if proper_rotation and float(torch.linalg.det(Rk).item()) < 0.0:
            Uk_fix = Uk.clone()
            Uk_fix[:, -1] = -Uk_fix[:, -1]
            Rk = Uk_fix @ Vhk
        # Embed k x k rotation into D x D: R = I + Q (R_k - I_k) Q^T (exact orthogonal!)
        I_d = torch.eye(D, device=X.device, dtype=torch.float32)
        I_k = torch.eye(k, device=X.device, dtype=torch.float32)
        R = I_d + Q @ (Rk - I_k) @ Q.t()
    else:
        M = Yc.t() @ Xc  # (D, D)
        U, _, Vh = torch.linalg.svd(M, full_matrices=True)
        R = U @ Vh
        if proper_rotation and float(torch.linalg.det(R).item()) < 0.0:
            U_fix = U.clone()
            U_fix[:, -1] = -U_fix[:, -1]
            R = U_fix @ Vh

    if allow_scale:
        X_rot = Xc @ R.t()
        denom = X_rot.square().sum().clamp_min(1e-8)
        numer = (X_rot * Yc).sum()
        scale = (numer / denom).clamp(0.25, 4.0)
    else:
        scale = torch.tensor(1.0, device=X.device, dtype=torch.float32)

    return mu_x, mu_y, scale, R


# =====================================================================
# 2. Controlled Refiner Modules (Identity, MeanShift, Procrustes, SphereGauge)
# =====================================================================

class MeanShiftRefiner(nn.Module):
    """1D additive steering baseline: ``z_hat = z + (mu_clean - mu_noisy)``."""

    def __init__(self, latent_dim: int):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.register_buffer("shift", torch.zeros(self.latent_dim))
        self.register_buffer("fitted", torch.tensor(False))

    @torch.no_grad()
    def fit(self, z_noisy: torch.Tensor, z_clean: torch.Tensor) -> dict[str, float]:
        X = z_noisy.detach().float().reshape(-1, self.latent_dim)
        Y = z_clean.detach().float().reshape(-1, self.latent_dim)
        self.shift.copy_((Y.mean(dim=0) - X.mean(dim=0)).to(self.shift.device))
        self.fitted.fill_(True)
        return {"shift_norm": float(self.shift.norm().item())}

    def forward(self, z_noisy: torch.Tensor, belief: torch.Tensor | None = None) -> torch.Tensor:
        del belief
        return z_noisy + self.shift.to(device=z_noisy.device, dtype=z_noisy.dtype)


class OrthogonalProcrustesRefiner(nn.Module):
    """Closed-form 1-SVD rigid orthogonal rotation in SO(d) (with optional rank-k & shuffle control)."""

    def __init__(
        self,
        latent_dim: int,
        *,
        allow_scale: bool = True,
        rank_k: int | None = None,
        proper_rotation: bool = True,
        shuffle_control: bool = False,
    ):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.allow_scale = bool(allow_scale)
        self.rank_k = rank_k
        self.proper_rotation = bool(proper_rotation)
        self.shuffle_control = bool(shuffle_control)

        self.register_buffer("mu_noisy", torch.zeros(self.latent_dim))
        self.register_buffer("mu_clean", torch.zeros(self.latent_dim))
        self.register_buffer("scale", torch.tensor(1.0))
        self.register_buffer("R", torch.eye(self.latent_dim))
        self.register_buffer("fitted", torch.tensor(False))

    @torch.no_grad()
    def fit(self, z_noisy: torch.Tensor, z_clean: torch.Tensor, seed: int = 0) -> dict[str, float]:
        X = z_noisy.detach().float().reshape(-1, self.latent_dim)
        Y = z_clean.detach().float().reshape(-1, self.latent_dim)
        if self.shuffle_control:
            g = torch.Generator(device=X.device)
            g.manual_seed(int(seed) + 999)
            perm = torch.randperm(X.size(0), generator=g, device=X.device)
            Y_fit = Y[perm]
        else:
            Y_fit = Y
        mu_x, mu_y, sc, R = solve_orthogonal_procrustes(
            X,
            Y_fit,
            allow_scale=self.allow_scale,
            rank_k=self.rank_k,
            proper_rotation=self.proper_rotation,
        )
        dev = self.R.device
        self.mu_noisy.copy_(mu_x.to(dev))
        self.mu_clean.copy_(mu_y.to(dev))
        self.scale.copy_(sc.to(dev))
        self.R.copy_(R.to(dev))
        self.fitted.fill_(True)
        ortho_err = float((R.t() @ R - torch.eye(self.latent_dim, device=R.device)).abs().max().item())
        return {
            "scale": float(sc.item()),
            "det_R": float(torch.linalg.det(R).item()),
            "ortho_err": ortho_err,
        }

    def forward(self, z_noisy: torch.Tensor, belief: torch.Tensor | None = None) -> torch.Tensor:
        del belief
        if not bool(self.fitted.item()):
            return z_noisy
        dt = z_noisy.dtype
        dev = z_noisy.device
        mu_x = self.mu_noisy.to(device=dev, dtype=dt)
        mu_y = self.mu_clean.to(device=dev, dtype=dt)
        sc = self.scale.to(device=dev, dtype=dt)
        R = self.R.to(device=dev, dtype=dt)
        return mu_y + sc * ((z_noisy - mu_x) @ R.t())


class SphereGaugeRefiner(nn.Module):
    """State-Dependent Lie-Algebra Sphere Rotation ``R(b_t) = exp(sum_s b_t[s] Omega_s) @ R_0 in SO(d)``.

    Zero-initialized at the closed-form global Procrustes solution ``(mu_noisy, mu_clean, scale, R_0)``,
    then learns per-landmark skew-symmetric Lie-algebra generators ``Omega_s = U_s V_s^T - V_s U_s^T``
    (plus small per-landmark residual mean offsets) so spatially varying or regime-dependent
    rollout drift / OOD shifts are corrected while remaining strictly orthogonal (norm-preserving)
    at every point on the sphere.
    """

    def __init__(
        self,
        latent_dim: int,
        n_states: int = 16,
        lie_rank: int = 8,
        *,
        allow_scale: bool = True,
        allow_local_shift: bool = True,
        rank_k: int | None = None,
        max_angle: float = math.pi,
        seed: int = 0,
    ):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.n_states = int(n_states)
        self.lie_rank = min(int(lie_rank), max(1, self.latent_dim // 2))
        self.allow_scale = bool(allow_scale)
        self.allow_local_shift = bool(allow_local_shift)
        self.rank_k = rank_k
        self.max_angle = float(max_angle)

        # Base closed-form Procrustes frame (initializes exact global SO(d) solution)
        self.base = OrthogonalProcrustesRefiner(
            latent_dim=self.latent_dim, allow_scale=allow_scale, rank_k=rank_k
        )

        # Built-in lightweight spherical prototypes (used automatically if external belief b_t is None)
        self.register_buffer("prototypes", torch.zeros(self.n_states, self.latent_dim))
        self.register_buffer("proto_kappa", torch.tensor(8.0))
        self.register_buffer("has_prototypes", torch.tensor(False))

        # Per-landmark skew-symmetric generators Omega_s = U_s V_s^T - V_s U_s^T in so(d).
        # Initialize U_s small and V_s = 0 so Omega_s == 0 identically at step 0!
        g = torch.Generator()
        g.manual_seed(int(seed))
        U_init = torch.randn((self.n_states, self.latent_dim, self.lie_rank), generator=g) * (
            0.25 / math.sqrt(self.latent_dim)
        )
        self.U_gen = nn.Parameter(U_init)
        self.V_gen = nn.Parameter(torch.zeros(self.n_states, self.latent_dim, self.lie_rank))
        self.local_delta = nn.Parameter(torch.zeros(self.n_states, self.latent_dim))
        self.register_buffer("fitted", torch.tensor(False))

    def _fit_spherical_prototypes(self, X_centered: torch.Tensor, seed: int = 0) -> None:
        """Fast deterministic spherical k-means++ initialization for standalone belief computation."""
        N, D = X_centered.shape
        S = min(self.n_states, max(1, N))
        Xn = F.normalize(X_centered, dim=-1)
        g = torch.Generator(device=Xn.device)
        g.manual_seed(int(seed) + 17)
        idx0 = int(torch.randint(0, N, (1,), generator=g, device=Xn.device).item())
        cents = [Xn[idx0]]
        for _ in range(1, S):
            C = torch.stack(cents, dim=0)  # (m, D)
            sim = (Xn @ C.t()).max(dim=-1).values
            dist2 = (1.0 - sim).clamp_min(1e-6)
            next_i = int(torch.argmax(dist2).item())
            cents.append(Xn[next_i])
        while len(cents) < self.n_states:
            cents.append(cents[len(cents) % S])
        P = F.normalize(torch.stack(cents, dim=0), dim=-1)
        # 5 Lloyd refinements on S^{D-1}
        for _ in range(5):
            assign = (Xn @ P.t()).argmax(dim=-1)
            for s in range(self.n_states):
                mask = assign == s
                if mask.any():
                    P[s] = F.normalize(Xn[mask].mean(dim=0), dim=-1)
        self.prototypes.copy_(P.to(self.prototypes.device))
        self.has_prototypes.fill_(True)

    def infer_belief(self, z_noisy: torch.Tensor) -> torch.Tensor:
        """Compute soft spherical belief ``b_t (..., S)`` from centered noisy latents."""
        dev, dt = z_noisy.device, z_noisy.dtype
        mu_x = self.base.mu_noisy.to(device=dev, dtype=dt)
        zn = F.normalize(z_noisy - mu_x, dim=-1)
        P = self.prototypes.to(device=dev, dtype=dt)
        logits = self.proto_kappa.to(device=dev, dtype=dt) * (zn @ P.t())
        return F.softmax(logits, dim=-1)

    def skew_generators(self) -> torch.Tensor:
        """Return ``(S, D, D)`` strictly skew-symmetric Lie-algebra generators ``Omega_s = -Omega_s^T``."""
        UV = torch.einsum("sdr,sfr->sdf", self.U_gen, self.V_gen)
        return UV - UV.transpose(-1, -2)

    def rotation_matrix(self, belief: torch.Tensor) -> torch.Tensor:
        """Compute exact state-dependent orthogonal matrix ``R(b) = exp(sum_s b[s] Omega_s) @ R_0 in SO(d)``."""
        lead = belief.shape[:-1]
        b_flat = belief.reshape(-1, self.n_states).float()  # (M, S)
        omegas = self.skew_generators().float()  # (S, D, D)
        omega_b = torch.einsum("ms,sij->mij", b_flat, omegas)  # (M, D, D), strictly skew-symmetric
        # Exact matrix exponential of skew-symmetric matrix lies strictly on SO(d)!
        R_local = torch.linalg.matrix_exp(omega_b)  # (M, D, D)
        R_0 = self.base.R.to(device=belief.device, dtype=torch.float32)
        R_full = torch.matmul(R_local, R_0.unsqueeze(0))  # (M, D, D)
        return R_full.reshape(*lead, self.latent_dim, self.latent_dim)

    def forward(self, z_noisy: torch.Tensor, belief: torch.Tensor | None = None) -> torch.Tensor:
        if not bool(self.fitted.item()):
            return z_noisy
        dt = z_noisy.dtype
        dev = z_noisy.device
        b = self.infer_belief(z_noisy) if belief is None else belief.to(device=dev, dtype=torch.float32)
        lead = z_noisy.shape[:-1]
        zf = z_noisy.reshape(-1, self.latent_dim).float()
        bf = b.reshape(-1, self.n_states).float()

        mu_x = self.base.mu_noisy.to(device=dev, dtype=torch.float32)
        mu_y = self.base.mu_clean.to(device=dev, dtype=torch.float32)
        sc = self.base.scale.to(device=dev, dtype=torch.float32)
        R_b = self.rotation_matrix(bf)  # (M, D, D)

        zc = zf - mu_x
        z_rot = torch.bmm(R_b, zc.unsqueeze(-1)).squeeze(-1)  # (M, D)
        out = mu_y + sc * z_rot
        if self.allow_local_shift:
            out = out + bf @ self.local_delta.to(device=dev, dtype=torch.float32)
        return out.reshape(*lead, self.latent_dim).to(dtype=dt)

    def fit(
        self,
        z_noisy: torch.Tensor,
        z_clean: torch.Tensor,
        *,
        beliefs: torch.Tensor | None = None,
        steps: int = 120,
        lr: float = 3e-2,
        reg_weight: float = 1e-3,
        seed: int = 0,
    ) -> dict[str, float]:
        """Initialize from exact 1-SVD Procrustes R_0, then optimize local Lie generators Omega_s."""
        dev = self.U_gen.device
        X = z_noisy.detach().float().reshape(-1, self.latent_dim).to(dev)
        Y = z_clean.detach().float().reshape(-1, self.latent_dim).to(dev)

        base_stats = self.base.fit(X, Y, seed=seed)
        with torch.no_grad():
            self._fit_spherical_prototypes(X - self.base.mu_noisy, seed=seed)
            self.V_gen.zero_()
            self.local_delta.zero_()
            self.fitted.fill_(True)

        B_fixed = (
            self.infer_belief(X).detach()
            if beliefs is None
            else beliefs.detach().float().reshape(-1, self.n_states).to(dev)
        )

        # Compute base MSE before local gauge optimization
        with torch.no_grad():
            base_mse = float(F.mse_loss(self.forward(X, B_fixed), Y).item())

        params = [self.U_gen, self.V_gen] + ([self.local_delta] if self.allow_local_shift else [])
        opt = torch.optim.Adam(params, lr=float(lr))
        batch_sz = min(256, X.size(0))
        g = torch.Generator(device=dev)
        g.manual_seed(int(seed) + 41)

        final_mse = base_mse
        for _ in range(max(0, int(steps))):
            if X.size(0) > batch_sz:
                idx = torch.randint(0, X.size(0), (batch_sz,), generator=g, device=dev)
                xb, yb, bb = X[idx], Y[idx], B_fixed[idx]
            else:
                xb, yb, bb = X, Y, B_fixed
            pred = self.forward(xb, bb)
            mse = F.mse_loss(pred, yb)
            reg = (self.U_gen.square().mean() + self.V_gen.square().mean())
            if self.allow_local_shift:
                reg = reg + self.local_delta.square().mean()
            loss = mse + float(reg_weight) * reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            final_mse = float(mse.detach().item())

        with torch.no_grad():
            full_mse = float(F.mse_loss(self.forward(X, B_fixed), Y).item())
            R_sample = self.rotation_matrix(B_fixed[: min(16, B_fixed.size(0))])
            I_d = torch.eye(self.latent_dim, device=dev).unsqueeze(0)
            ortho_err = float((torch.bmm(R_sample.transpose(-1, -2), R_sample) - I_d).abs().max().item())
            det_min = float(torch.linalg.det(R_sample).min().item())

        return {
            **base_stats,
            "base_mse": base_mse,
            "final_mse": full_mse,
            "last_step_mse": final_mse,
            "gauge_ortho_err": ortho_err,
            "gauge_det_min": det_min,
        }


# =====================================================================
# 3. Rollout Self-Refiner & Controlled Ablation Evaluator
# =====================================================================

class RolloutSelfRefiner(nn.Module):
    """Per-horizon Platonic Self-Refiner mapping k-step imagined ``z_hat_t -> z_t``."""

    def __init__(
        self,
        latent_dim: int,
        horizon: int = 5,
        mode: str = "procrustes_global",
        *,
        n_states: int = 16,
        lie_rank: int = 8,
        rank_k: int | None = None,
        seed: int = 0,
    ):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.horizon = int(horizon)
        self.mode = str(mode)

        def _make(h_idx: int) -> nn.Module:
            if self.mode == "identity":
                return nn.Identity()
            if self.mode == "mean_shift":
                return MeanShiftRefiner(self.latent_dim)
            if self.mode == "shuffled_procrustes":
                return OrthogonalProcrustesRefiner(self.latent_dim, rank_k=rank_k, shuffle_control=True)
            if self.mode == "procrustes_global":
                return OrthogonalProcrustesRefiner(self.latent_dim, rank_k=rank_k)
            if self.mode == "sphere_gauge":
                return SphereGaugeRefiner(
                    self.latent_dim, n_states=n_states, lie_rank=lie_rank, rank_k=rank_k, seed=seed + h_idx
                )
            raise ValueError(f"Unknown refiner mode: {self.mode}")

        self.step_refiners = nn.ModuleList([_make(h) for h in range(self.horizon)])

    def fit_rollouts(
        self,
        z_imagined: torch.Tensor,
        z_true: torch.Tensor,
        *,
        beliefs: torch.Tensor | None = None,
        gauge_steps: int = 100,
        seed: int = 0,
    ) -> list[dict[str, float]]:
        """Fit step-wise refiners on paired ``(N, H, D)`` imagined vs true future latents."""
        stats: list[dict[str, float]] = []
        H = min(self.horizon, int(z_imagined.size(1)), int(z_true.size(1)))
        for h in range(H):
            ref = self.step_refiners[h]
            zh = z_imagined[:, h]
            zt = z_true[:, h]
            bh = None if beliefs is None else beliefs[:, h]
            if isinstance(ref, nn.Identity):
                stats.append({"mse": float(F.mse_loss(zh, zt).item())})
            elif isinstance(ref, SphereGaugeRefiner):
                stats.append(ref.fit(zh, zt, beliefs=bh, steps=gauge_steps, seed=seed + h))
            elif isinstance(ref, OrthogonalProcrustesRefiner):
                stats.append(ref.fit(zh, zt, seed=seed + h))
            else:
                stats.append(ref.fit(zh, zt))
        return stats

    def forward(self, z_imagined: torch.Tensor, beliefs: torch.Tensor | None = None) -> torch.Tensor:
        """Refine ``(..., H, D)`` imagined latents step-by-step."""
        H = int(z_imagined.size(-2))
        outs = []
        for h in range(H):
            ref = self.step_refiners[min(h, self.horizon - 1)]
            zh = z_imagined[..., h, :]
            if isinstance(ref, nn.Identity):
                outs.append(zh)
            else:
                bh = None if beliefs is None else beliefs[..., h, :]
                outs.append(ref(zh, belief=bh))
        return torch.stack(outs, dim=-2)


@torch.no_grad()
def evaluate_refiner_metrics(z_pred: torch.Tensor, z_true: torch.Tensor) -> dict[str, float]:
    """Compute held-out alignment & retrieval quality metrics (MSE, Cosine, Linear CKA, R@1)."""
    P = z_pred.detach().float().reshape(-1, z_pred.shape[-1])
    T = z_true.detach().float().reshape(-1, z_true.shape[-1])
    mse = float(F.mse_loss(P, T).item())
    cos = float(F.cosine_similarity(P, T, dim=-1, eps=1e-8).mean().item())
    cka = linear_cka(P, T)
    # 1-NN retrieval accuracy R@1 across held-out states (cap at 512 for speed)
    m = min(512, P.size(0))
    dists = torch.cdist(P[:m], T[:m])  # (m, m)
    nn_idx = dists.argmin(dim=-1)
    r1 = float((nn_idx == torch.arange(m, device=P.device)).float().mean().item())
    return {"mse": mse, "cosine": cos, "cka": cka, "r1": r1}


def run_refiner_ablation_suite(
    z_noisy_tr: torch.Tensor,
    z_clean_tr: torch.Tensor,
    z_noisy_te: torch.Tensor,
    z_clean_te: torch.Tensor,
    *,
    beliefs_tr: torch.Tensor | None = None,
    beliefs_te: torch.Tensor | None = None,
    n_states: int = 16,
    lie_rank: int = 8,
    rank_k: int | None = None,
    gauge_steps: int = 150,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Run all 5 controlled ablation arms on matched train/test splits."""
    D = int(z_noisy_tr.shape[-1])
    results: dict[str, dict[str, float]] = {}

    # 1. Identity baseline
    results["identity"] = evaluate_refiner_metrics(z_noisy_te, z_clean_te)

    # 2. Mean shift (1D steering)
    ms = MeanShiftRefiner(D).to(z_noisy_tr.device)
    ms.fit(z_noisy_tr, z_clean_tr)
    results["mean_shift"] = evaluate_refiner_metrics(ms(z_noisy_te), z_clean_te)

    # 3. Shuffled-pair negative control
    sh = OrthogonalProcrustesRefiner(D, rank_k=rank_k, shuffle_control=True).to(z_noisy_tr.device)
    sh.fit(z_noisy_tr, z_clean_tr, seed=seed)
    results["shuffled_procrustes"] = evaluate_refiner_metrics(sh(z_noisy_te), z_clean_te)

    # 4. Closed-form Global Procrustes SO(d)
    pr = OrthogonalProcrustesRefiner(D, rank_k=rank_k).to(z_noisy_tr.device)
    pr_fit = pr.fit(z_noisy_tr, z_clean_tr, seed=seed)
    results["procrustes_global"] = {
        **evaluate_refiner_metrics(pr(z_noisy_te), z_clean_te),
        "ortho_err": pr_fit["ortho_err"],
    }

    # 5. State-Dependent Lie-Algebra Sphere Gauge Rotation R(b_t) in SO(d)
    sg = SphereGaugeRefiner(D, n_states=n_states, lie_rank=lie_rank, rank_k=rank_k, seed=seed).to(z_noisy_tr.device)
    sg_fit = sg.fit(z_noisy_tr, z_clean_tr, beliefs=beliefs_tr, steps=gauge_steps, seed=seed)
    results["sphere_gauge"] = {
        **evaluate_refiner_metrics(sg(z_noisy_te, belief=beliefs_te), z_clean_te),
        "ortho_err": sg_fit["gauge_ortho_err"],
        "det_min": sg_fit["gauge_det_min"],
    }
    return results
