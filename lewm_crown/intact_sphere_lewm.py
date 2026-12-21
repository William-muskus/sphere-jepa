"""Sphere-INTACT JEPA: Unified System 1 (Multimodal Intent-to-Action + SADL)
+ System 2 (Fisher-Rao Sphere-Bellman + Fiber Quasimetric + <0.05 ms Surgery).

Architectural synthesis ("The Leap"):
  1. End-to-End Representation (SADL + Attached Physical Displacement Law):
     - Forward JEPA next-latent prediction MSE.
     - One-sided SADL covariance log-det supply guard (prevents collapse
       WITHOUT isotropic Gaussian noise crushing low-DOF manifolds).
     - INTACT-style *attached* single-step inverse displacement loss
       ``p(a_t | z_t, z_{t+1})`` whose gradients flow into the encoder, forcing
       action-recoverable geometry while rejecting unactionable exogenous
       visual distractors (lighting shifts, wandering clutter).

  2. System 1 — Multimodal Intent-to-Action Mixture Law (``MultimodalIntentHead``):
     - Predicts an M-component Gaussian Mixture over H-step action chunks
       ``p(a_{t:t+H-1} | sg(z_t), sg(z_g))`` so bimodal topologies (two doors,
       circling an obstacle) never average into a wall.
     - Advantage-Weighted System 2 -> System 1 Distillation (``distill_system2_to_system1``):
       uses System 2's Bellman / quasimetric progress to upweight shortest-path
       transitions in suboptimal offline data AND synthesizes cross-episode
       stitched goal pairs via Bellman greedy rollouts.

  3. System 2 — Coupled Fisher-Rao Sphere-Bellman + Fiber Quasimetric +
     <0.05 ms Closed-Form Online World-Shift Surgery (``DualSystemController``):
     - Normal steps (Fast Path): evaluates the M System 1 modes (+ optional tiny
       local perturbation batch) through the learned predictor + unified
       ``SphereBellmanObjective`` (4–20 rollouts instead of 9,000 CEM rollouts).
     - World-Shift / Stall Escalation (Slow Path): monitors total-variation
       belief surprise + latent stall every step (<0.05 ms). On obstacle shift
       (e.g., bricked doorway), executes closed-form Fisher-Rao Weight-Space
       Surgery (<0.05 ms) to prune the blocked edge on the sphere graph and
       escalates to Guarded-A search (e.g. 64x3) guided by the surgically
       repaired Bellman potential.
"""

from __future__ import annotations

import math
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fiber_quasimetric import FiberQuasimetricHead
from .sphere_fiber_lewm import SADLSupplyLoss, SIGRegTorch
from .sphere_planner import FisherRaoSpherePlanner, SphereBellmanObjective


# =====================================================================
# 1. Shared Backbone Primitives (Fair Apples-to-Apples Pixel Encoders)
# =====================================================================

class CoordConvPixelEncoder(nn.Module):
    """Lightweight CoordConv + Spatial Soft-Argmax + Global Pool pixel encoder.

    Preserves exact sub-pixel (x, y) geometry for 32x32 or 64x64 RGB frames
    while keeping parameter count and CPU/MPS runtime small for controlled
    end-to-end ablations.
    """

    def __init__(
        self,
        in_channels: int = 3,
        latent_dim: int = 64,
        base_ch: int = 32,
        n_keypoints: int = 8,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.latent_dim = int(latent_dim)
        self.n_keypoints = int(n_keypoints)

        self.conv = nn.Sequential(
            nn.Conv2d(self.in_channels + 2, base_ch, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, base_ch),
            nn.SiLU(),
            nn.Conv2d(base_ch, base_ch * 2, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, base_ch * 2),
            nn.SiLU(),
            nn.Conv2d(base_ch * 2, base_ch * 2, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, base_ch * 2),
            nn.SiLU(),
        )
        self.kp_head = nn.Conv2d(base_ch * 2, self.n_keypoints, kernel_size=1)
        feat_dim = base_ch * 2 + self.n_keypoints * 2
        self.proj = nn.Sequential(
            nn.Linear(feat_dim, latent_dim * 2),
            nn.LayerNorm(latent_dim * 2),
            nn.SiLU(),
            nn.Linear(latent_dim * 2, latent_dim),
        )

    @staticmethod
    def _coord_grid(H: int, W: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        ys = torch.linspace(-1.0, 1.0, H, device=device, dtype=dtype)
        xs = torch.linspace(-1.0, 1.0, W, device=device, dtype=dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        return gx, gy

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, H, W) -> (B, latent_dim)."""
        B, _, H, W = x.shape
        gx, gy = self._coord_grid(H, W, x.device, x.dtype)
        coords = torch.stack([gx, gy], dim=0).unsqueeze(0).expand(B, -1, -1, -1)
        h = self.conv(torch.cat([x, coords], dim=1))  # (B, C', H', W')

        # Spatial soft-argmax keypoints -> sub-pixel geometry
        Bp, _, Hp, Wp = h.shape
        logits = self.kp_head(h).reshape(Bp, self.n_keypoints, Hp * Wp)
        probs = F.softmax(logits, dim=-1)
        gx_p, gy_p = self._coord_grid(Hp, Wp, h.device, h.dtype)
        ex = (probs * gx_p.reshape(1, 1, -1)).sum(dim=-1)
        ey = (probs * gy_p.reshape(1, 1, -1)).sum(dim=-1)
        kps = torch.cat([ex, ey], dim=-1)  # (B, 2 * K)

        pooled = h.mean(dim=(-2, -1))  # (B, C')
        return self.proj(torch.cat([pooled, kps], dim=-1))


class ResidualLatentPredictor(nn.Module):
    """Contractive residual action-conditioned latent dynamics predictor.

    Supports multi-frame history ``(B, H, D)`` and action embeddings ``(B, H, A)``
    while preventing open-loop rollout divergence via bounded residual deltas.
    """

    def __init__(
        self,
        latent_dim: int = 64,
        act_dim: int = 2,
        hidden_dim: int = 192,
        num_frames: int = 1,
        max_delta: float = 3.0,
    ):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.act_dim = int(act_dim)
        self.num_frames = int(num_frames)
        self.max_delta = float(max_delta)

        self.in_norm = nn.LayerNorm(self.latent_dim)
        self.net = nn.Sequential(
            nn.Linear(self.latent_dim + self.act_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.latent_dim),
        )
        # Near-identity init stabilizes multi-step open-loop rollouts.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        """emb: (B, T, D), act_emb: (B, T, A) -> predicted next emb (B, T, D)."""
        z_norm = self.in_norm(emb)
        raw_delta = self.net(torch.cat([z_norm, act_emb], dim=-1))
        delta = self.max_delta * torch.tanh(raw_delta / self.max_delta)
        return emb + delta


# =====================================================================
# 2. System 1: Multimodal Intent-to-Action Mixture Law
# =====================================================================

class MultimodalIntentHead(nn.Module):
    """Shared Isomorphic Intent-to-Action Gaussian Mixture Operator.

    Unifies INTACT-JEPA's dual-call representation shaping with multimodal
    action-chunk prediction:
      - Attached local physical call: ``(z_t, z_{t+1}) -> a_t`` (step 0 of chunk,
        gradients flow into encoder -> preserves action-recoverable geometry and
        strips exogenous visual distractors).
      - Detached goal intent call: ``(sg(z_t), sg(z_g)) -> p(a_{t:t+H-1})``
        as an M-component Gaussian Mixture so bimodal detours (two doors /
        circling an object) stay sharply multimodal instead of averaging into
        an obstacle.
    """

    def __init__(
        self,
        latent_dim: int,
        act_dim: int,
        horizon: int = 5,
        n_modes: int = 4,
        hidden_dim: int = 256,
        act_scale: float = 1.0,
        min_log_std: float = -2.5,
        max_log_std: float = 0.25,
    ):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.act_dim = int(act_dim)
        self.horizon = int(horizon)
        self.n_modes = int(n_modes)
        self.act_scale = float(act_scale)
        self.min_log_std = float(min_log_std)
        self.max_log_std = float(max_log_std)

        in_dim = self.latent_dim * 4
        self.trunk = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.mode_logits_head = nn.Linear(hidden_dim, self.n_modes)
        self.mean_head = nn.Linear(hidden_dim, self.n_modes * self.horizon * self.act_dim)
        self.log_std_head = nn.Linear(hidden_dim, self.n_modes * self.horizon * self.act_dim)

        # Dedicated single-step local inverse-dynamics head sharing the exact
        # same displacement trunk so local physical geometry aligns with goal intent.
        self.phys_mean_head = nn.Linear(hidden_dim, self.act_dim)
        self.phys_log_std_head = nn.Linear(hidden_dim, self.act_dim)

        nn.init.zeros_(self.mode_logits_head.weight)
        nn.init.zeros_(self.mode_logits_head.bias)
        nn.init.constant_(self.log_std_head.bias, -1.0)
        nn.init.constant_(self.phys_log_std_head.bias, -1.2)

    def _pair_features(self, z_cur: torch.Tensor, z_tgt: torch.Tensor) -> torch.Tensor:
        diff = z_tgt - z_cur
        return torch.cat([z_cur, z_tgt, diff, z_cur * z_tgt], dim=-1)

    def forward_trunk(self, z_cur: torch.Tensor, z_tgt: torch.Tensor) -> torch.Tensor:
        return self.trunk(self._pair_features(z_cur, z_tgt))

    def predict_mixture(
        self,
        z_cur: torch.Tensor,
        z_tgt: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (mode_logits (..., M), means (..., M, H, A), log_stds (..., M, H, A))."""
        lead = z_cur.shape[:-1]
        h = self.forward_trunk(z_cur, z_tgt)
        mode_logits = self.mode_logits_head(h)
        raw_means = self.mean_head(h).reshape(*lead, self.n_modes, self.horizon, self.act_dim)
        if self.act_scale > 0.0:
            means = self.act_scale * torch.tanh(raw_means)
        else:
            means = raw_means
        log_stds = self.log_std_head(h).reshape(*lead, self.n_modes, self.horizon, self.act_dim)
        log_stds = log_stds.clamp(self.min_log_std, self.max_log_std)
        return mode_logits, means, log_stds

    def physical_displacement_loss(
        self,
        z_cur: torch.Tensor,
        z_next: torch.Tensor,
        action: torch.Tensor,
    ) -> torch.Tensor:
        """INTACT attached local call: ``(z_t, z_{t+1}) -> a_t`` (gradients flow into encoder!)."""
        h = self.forward_trunk(z_cur, z_next)
        raw_mu = self.phys_mean_head(h)
        mu = self.act_scale * torch.tanh(raw_mu) if self.act_scale > 0.0 else raw_mu
        log_std = self.phys_log_std_head(h).clamp(self.min_log_std, self.max_log_std)
        inv_var = torch.exp(-2.0 * log_std)
        nll = 0.5 * ((action - mu).square() * inv_var + 2.0 * log_std + math.log(2.0 * math.pi))
        return nll.mean()

    def goal_chunk_nll(
        self,
        z_cur: torch.Tensor,
        z_goal: torch.Tensor,
        action_chunk: torch.Tensor,
        sample_weights: torch.Tensor | None = None,
        mode_entropy_bonus: float = 0.01,
    ) -> torch.Tensor:
        """Gaussian-Mixture NLL of H-step action chunk ``(..., H, A)`` given ``(z_cur, z_goal)``.

        Supports advantage weighting ``sample_weights`` (shape ``(...)``) for
        System 2 -> System 1 shortest-path distillation.
        """
        mode_logits, means, log_stds = self.predict_mixture(z_cur, z_goal)
        # action_chunk: (..., H, A) -> (..., 1, H, A)
        a_exp = action_chunk.unsqueeze(-3)
        inv_var = torch.exp(-2.0 * log_stds)
        # Log-prob per mode summed over H and A
        log_p_gauss = -0.5 * (
            (a_exp - means).square() * inv_var
            + 2.0 * log_stds
            + math.log(2.0 * math.pi)
        ).sum(dim=(-2, -1))  # (..., M)
        log_pi = F.log_softmax(mode_logits, dim=-1)
        log_mix = torch.logsumexp(log_pi + log_p_gauss, dim=-1)  # (...)
        nll = -log_mix / float(self.horizon * self.act_dim)

        # Gentle mode-diversity regularization across batch so modes specialize
        # on distinct branches (e.g. Door 1 vs Door 2) instead of collapsing to 1 mode.
        probs = F.softmax(mode_logits, dim=-1)
        avg_probs = probs.reshape(-1, self.n_modes).mean(dim=0).clamp_min(1e-8)
        marg_ent = -(avg_probs * avg_probs.log()).sum()
        ent_reg = -float(mode_entropy_bonus) * marg_ent

        if sample_weights is not None:
            w = sample_weights.to(nll.dtype).reshape_as(nll)
            w_norm = w / w.mean().clamp_min(1e-6)
            return (nll * w_norm).mean() + ent_reg
        return nll.mean() + ent_reg

    @torch.no_grad()
    def top_mode_action(self, z_cur: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
        """Zero-search System 1 direct action chunk ``(..., H, A)``."""
        mode_logits, means, _ = self.predict_mixture(z_cur, z_goal)
        best_m = mode_logits.argmax(dim=-1)  # (...)
        idx = best_m.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).expand(
            *best_m.shape, 1, self.horizon, self.act_dim
        )
        return means.gather(dim=-3, index=idx).squeeze(-3)

    @torch.no_grad()
    def sample_candidates(
        self,
        z_cur: torch.Tensor,
        z_goal: torch.Tensor,
        n_samples: int,
        explore_frac: float = 0.25,
        noise_scale: float = 0.8,
        include_all_mode_means: bool = True,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Draw candidate action chunks ``(B, n_samples, H, A)`` from System 1 mixture + exploration."""
        B = z_cur.size(0)
        dev, dt = z_cur.device, z_cur.dtype
        mode_logits, means, log_stds = self.predict_mixture(z_cur, z_goal)
        stds = log_stds.exp() * float(noise_scale)
        probs = F.softmax(mode_logits, dim=-1)  # (B, M)

        chunks: list[torch.Tensor] = []
        used = 0
        if include_all_mode_means and n_samples >= self.n_modes:
            chunks.append(means)  # (B, M, H, A)
            used += self.n_modes

        rem = max(0, int(n_samples) - used)
        if rem > 0:
            n_exp = int(round(rem * float(explore_frac)))
            n_mix = rem - n_exp

            if n_mix > 0:
                # Sample mode indices proportional to mixture weights (with floor for diversity)
                p_mix = 0.7 * probs + 0.3 / float(self.n_modes)
                m_idx = torch.multinomial(p_mix, n_mix, replacement=True, generator=generator)  # (B, n_mix)
                gather_idx = m_idx.unsqueeze(-1).unsqueeze(-1).expand(B, n_mix, self.horizon, self.act_dim)
                mu_sel = means.gather(dim=1, index=gather_idx)
                sd_sel = stds.gather(dim=1, index=gather_idx)
                eps = torch.randn(mu_sel.shape, device=dev, dtype=dt, generator=generator)
                mix_cands = mu_sel + sd_sel * eps
                chunks.append(mix_cands)

            if n_exp > 0:
                scale = self.act_scale if self.act_scale > 0.0 else 1.0
                exp_cands = (
                    torch.rand((B, n_exp, self.horizon, self.act_dim), device=dev, dtype=dt, generator=generator)
                    * 2.0
                    - 1.0
                ) * scale
                chunks.append(exp_cands)

        cands = torch.cat(chunks, dim=1) if len(chunks) > 1 else chunks[0]
        if self.act_scale > 0.0:
            cands = cands.clamp(-self.act_scale, self.act_scale)
        return cands


# =====================================================================
# 3. Unified End-to-End Sphere-INTACT World Model
# =====================================================================

class SphereIntactJEPA(nn.Module):
    """End-to-End System 1 (Multimodal INTACT + SADL) + System 2 (Sphere-Fiber + FR-Surg).

    Compatible with both standalone 32x32/64x64 pixel encoders and 224x224
    ``stable_worldmodel`` ViT backbones.
    """

    def __init__(
        self,
        encoder: nn.Module,
        predictor: nn.Module,
        action_encoder: nn.Module | None = None,
        latent_dim: int = 64,
        act_dim: int = 2,
        horizon: int = 5,
        n_modes: int = 4,
        act_scale: float = 1.0,
        sphere_dim: int = 24,
        n_states: int = 64,
        n_basis: int = 12,
        kappa: float = 10.0,
        k_dyn: int = 16,
        use_sadl: bool = True,
        sadl_target: float = -1.25,
        seed: int = 0,
    ):
        super().__init__()
        self.encoder = encoder
        self.predictor = predictor
        self.action_encoder = action_encoder if action_encoder is not None else nn.Identity()

        self.latent_dim = int(latent_dim)
        self.act_dim = int(act_dim)
        self.horizon = int(horizon)
        self.n_modes = int(n_modes)
        self.act_scale = float(act_scale)
        self.use_sadl = bool(use_sadl)

        self.sadl = SADLSupplyLoss(target_logdet=sadl_target)
        self.sigreg = SIGRegTorch(knots=17, num_proj=256)

        # System 1: Shared Multimodal Intent-to-Action Operator
        self.intent_head = MultimodalIntentHead(
            latent_dim=self.latent_dim,
            act_dim=self.act_dim,
            horizon=self.horizon,
            n_modes=self.n_modes,
            hidden_dim=max(192, self.latent_dim * 3),
            act_scale=self.act_scale,
        )

        # System 2: Fisher-Rao Sphere Macro-Graph + Continuous Fiber Quasimetric
        k_dyn_eff = min(int(k_dyn), self.latent_dim)
        self.sphere_planner = FisherRaoSpherePlanner(
            latent_dim=self.latent_dim,
            sphere_dim=sphere_dim,
            act_dim=self.act_dim,
            n_states=n_states,
            n_basis=n_basis,
            kappa=kappa,
            k_dyn=k_dyn_eff,
            use_subspace_encoder=True,
            seed=seed,
        )
        fq_dim = min(24, max(12, self.latent_dim // 2))
        fq_dim = fq_dim - (fq_dim % 4)
        self.fiber_qm = FiberQuasimetricHead(
            latent_dim=self.latent_dim,
            hidden_dim=128,
            sym_dim=fq_dim,
            asym_dim=fq_dim,
            n_groups=4,
            subspace_dim=k_dyn_eff,
            seed=seed,
        )
        self.objective = SphereBellmanObjective(
            planner=self.sphere_planner,
            fiber_qm=self.fiber_qm,
            local_space="subspace",
        )

    def encode_frames(self, pixels: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, C, H, W)`` or ``(B, T, C, H, W)`` pixels into latents."""
        if pixels.ndim == 5:
            B, T = pixels.shape[:2]
            flat = pixels.reshape(B * T, *pixels.shape[2:])
            z = self._encode_flat(flat)
            return z.reshape(B, T, self.latent_dim)
        return self._encode_flat(pixels)

    def _encode_flat(self, flat_pixels: torch.Tensor) -> torch.Tensor:
        try:
            out = self.encoder(flat_pixels, interpolate_pos_encoding=True)
        except TypeError:
            out = self.encoder(flat_pixels)
        if hasattr(out, "last_hidden_state"):
            return out.last_hidden_state[:, 0]
        if isinstance(out, dict) and "last_hidden_state" in out:
            return out["last_hidden_state"][:, 0]
        return out

    def predict_step(self, z_cur: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Single-step prediction: z_cur ``(..., D)``, act ``(..., A)`` -> z_next ``(..., D)``."""
        lead = z_cur.shape[:-1]
        z_seq = z_cur.reshape(-1, 1, self.latent_dim)
        a_emb = self.action_encoder(act.reshape(-1, 1, self.act_dim))
        z_nxt = self.predictor(z_seq, a_emb)[:, -1]
        return z_nxt.reshape(*lead, self.latent_dim)

    def rollout_latents(self, z_init: torch.Tensor, action_seqs: torch.Tensor) -> torch.Tensor:
        """Roll out latent trajectories from ``z_init`` ``(B, D)`` under ``action_seqs`` ``(B, S, H, A)``.

        Returns ``predicted_emb`` of shape ``(B, S, 1 + H, D)`` matching
        ``SphereBellmanObjective``'s expected tensor layout.
        """
        B, S, H, _ = action_seqs.shape
        z = z_init.unsqueeze(1).expand(B, S, self.latent_dim).reshape(B * S, self.latent_dim)
        traj = [z.reshape(B, S, self.latent_dim)]
        act_flat = action_seqs.reshape(B * S, H, self.act_dim)
        for t in range(H):
            z = self.predict_step(z, act_flat[:, t])
            traj.append(z.reshape(B, S, self.latent_dim))
        return torch.stack(traj, dim=2)  # (B, S, 1 + H, D)

    def compute_training_loss(
        self,
        pixels_seq: torch.Tensor,
        actions_seq: torch.Tensor,
        *,
        fwd_weight: float = 1.0,
        reg_weight: float = 0.08,
        phys_weight: float = 0.35,
        goal_weight: float = 0.50,
        multi_step_rollout: int = 3,
        max_goal_delta: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Joint End-to-End Training Step.

        Args:
            pixels_seq: ``(B, T, C, H, W)`` offline visual trajectory snippets.
            actions_seq: ``(B, T-1, A)`` offline actions.
            fwd_weight: Forward JEPA latent prediction MSE weight.
            reg_weight: SADL supply guard weight (or SIGReg if ``use_sadl=False``).
            phys_weight: Attached local physical displacement loss weight (INTACT).
            goal_weight: Detached multi-step goal-chunk intent loss weight (System 1).
            multi_step_rollout: Number of autoregressive rollout steps for forward JEPA.
        """
        B, T = pixels_seq.shape[:2]
        z_seq = self.encode_frames(pixels_seq)  # (B, T, D)

        # 1. Multi-step Forward JEPA Prediction MSE
        K = min(int(multi_step_rollout), T - 1)
        z_roll = z_seq[:, : T - K]  # (B, T-K, D)
        pred_losses: list[torch.Tensor] = []
        for k in range(K):
            a_k = actions_seq[:, k : T - K + k]
            z_roll = self.predict_step(z_roll, a_k)
            z_tgt = z_seq[:, k + 1 : T - K + k + 1]
            pred_losses.append(F.mse_loss(z_roll, z_tgt.detach()))
        pred_loss = torch.stack(pred_losses).mean()

        # 2. Collapse Prevention: One-Sided SADL (ours) vs Isotropic SIGReg (LeWM baseline)
        if self.use_sadl:
            reg_loss = self.sadl(z_seq)
        else:
            reg_loss = self.sigreg(z_seq.transpose(0, 1))

        # 3. INTACT Attached Local Physical Displacement Law: (z_t, z_{t+1}) -> a_t
        # Gradients flow into encoder -> preserves pose/contact & strips exogenous clutter!
        if phys_weight > 0.0:
            phys_loss = self.intent_head.physical_displacement_loss(
                z_seq[:, :-1], z_seq[:, 1:], actions_seq
            )
        else:
            phys_loss = z_seq.new_zeros(())

        # 4. System 1 Detached Goal-Chunk Intent Law: (sg(z_t), sg(z_{t+delta})) -> a_{t:t+H-1}
        if goal_weight > 0.0 and T > self.horizon:
            n_starts = T - self.horizon
            t_idx = torch.randint(0, n_starts, (B,), device=z_seq.device)
            b_idx = torch.arange(B, device=z_seq.device)
            # Sample random future goal offset delta in [1, T - 1 - t_idx]
            rem = (T - 1) - t_idx
            if max_goal_delta is not None:
                rem = rem.clamp(max=int(max_goal_delta))
            u = torch.rand((B,), device=z_seq.device)
            delta = (1 + (u * rem.float()).long()).clamp(min=1)
            g_idx = (t_idx + delta).clamp(max=T - 1)

            z_start = z_seq[b_idx, t_idx].detach()
            z_goal = z_seq[b_idx, g_idx].detach()
            # Gather H-step action chunk
            offsets = torch.arange(self.horizon, device=z_seq.device).unsqueeze(0)  # (1, H)
            chunk_t = (t_idx.unsqueeze(1) + offsets).clamp(max=T - 2)
            a_chunk = actions_seq[b_idx.unsqueeze(1), chunk_t]  # (B, H, A)
            goal_loss = self.intent_head.goal_chunk_nll(z_start, z_goal, a_chunk)
        else:
            goal_loss = z_seq.new_zeros(())

        total = (
            float(fwd_weight) * pred_loss
            + float(reg_weight) * reg_loss
            + float(phys_weight) * phys_loss
            + float(goal_weight) * goal_loss
        )
        return {
            "loss": total,
            "pred_loss": pred_loss.detach(),
            "reg_loss": reg_loss.detach(),
            "phys_loss": phys_loss.detach(),
            "goal_loss": goal_loss.detach(),
        }

    def fit_system2(
        self,
        z_trajs: torch.Tensor,
        act_trajs: torch.Tensor,
        *,
        sphere_steps: int = 300,
        fiber_steps: int = 250,
        lr: float = 3e-3,
        subspace_act_weight: float = 3.0,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Fit System 2 (DynamicsSubspace + FisherRaoSpherePlanner + FiberQuasimetricHead)."""
        sp_stats = self.sphere_planner.fit_from_trajectories(
            z_trajs=z_trajs.detach(),
            act_trajs=act_trajs.detach(),
            steps=sphere_steps,
            lr=lr,
            subspace_act_weight=subspace_act_weight,
            seed=seed,
        )
        fq_stats = self.fiber_qm.fit_from_trajectories(
            z_trajs=z_trajs.detach(),
            subspace=self.sphere_planner.subspace,
            steps=fiber_steps,
            lr=lr,
            seed=seed,
        )
        self.objective.planner = self.sphere_planner
        self.objective.fiber_qm = self.fiber_qm
        self.objective.reset_episode()
        return {"sphere": sp_stats, "fiber": fq_stats}

    def distill_system2_to_system1(
        self,
        z_trajs: torch.Tensor,
        act_trajs: torch.Tensor,
        *,
        steps: int = 250,
        batch_size: int = 128,
        lr: float = 2e-3,
        awr_beta: float = 2.5,
        stitch_frac: float = 0.35,
        n_stitch_candidates: int = 24,
        seed: int = 0,
    ) -> dict[str, float]:
        """Distill System 2's shortest-path Bellman graph into System 1's MultimodalIntentHead.

        Solves pure INTACT's suboptimal-data & offline-stitching blind spot via:
          1. Advantage-Weighted Distillation on offline pairs ``(z_t, z_{t+delta})``:
             upweights transitions that reduce System 2's Bellman/quasimetric
             distance to ``z_{t+delta}`` and suppresses random meandering!
          2. Cross-Episode Bellman Stitching: samples start ``z_i`` from episode A
             and goal ``z_j`` from episode B (never co-occurring!), queries System 2
             + learned predictor to pick the Bellman-optimal H-step action chunk,
             and distills ``(z_i, z_j) -> a*`` into System 1!
        """
        dev = next(self.parameters()).device
        z_t = z_trajs.detach().to(dev)
        a_t = act_trajs.detach().to(dev)
        N, T, D = z_t.shape
        H = self.horizon
        if T <= H + 1:
            return {"distill_loss": 0.0, "stitch_loss": 0.0}

        gen = torch.Generator(device=dev)
        gen.manual_seed(int(seed) + 77)

        # Precompute sphere posteriors for all offline states to make Bellman
        # advantage lookups instantaneous (O(B * S) matrix multiply).
        with torch.no_grad():
            b_all = self.sphere_planner.posterior_from_latent(z_t.reshape(N * T, D)).reshape(N, T, -1)
            # Precompute a compact pool of Bellman value functions for random goals
            n_goal_pool = min(192, N * 2)
            g_ep = torch.randint(0, N, (n_goal_pool,), device=dev, generator=gen)
            g_tm = torch.randint(0, T, (n_goal_pool,), device=dev, generator=gen)
            z_goal_pool = z_t[g_ep, g_tm]  # (G, D)
            V_pool = self.sphere_planner.compute_goal_value(z_goal_pool)  # (G, S)
            logV_pool = torch.log(V_pool.clamp_min(1e-8))

        opt = torch.optim.AdamW(self.intent_head.parameters(), lr=lr, weight_decay=1e-4)
        self.intent_head.train()
        offsets = torch.arange(H, device=dev).unsqueeze(0)

        last_awr = 0.0
        last_stitch = 0.0
        for step in range(int(steps)):
            n_stitch = int(round(batch_size * float(stitch_frac)))
            n_off = max(1, int(batch_size) - n_stitch)

            # --- Part A: Advantage-Weighted Offline Distillation ---
            ep_idx = torch.randint(0, N, (n_off,), device=dev, generator=gen)
            t0 = torch.randint(0, T - H, (n_off,), device=dev, generator=gen)
            rem = (T - 1) - t0
            u = torch.rand((n_off,), device=dev, generator=gen)
            delta = (1 + (u * rem.float()).long()).clamp(min=1)
            tg = (t0 + delta).clamp(max=T - 1)

            z_s = z_t[ep_idx, t0]
            z_next = z_t[ep_idx, (t0 + H).clamp(max=T - 1)]
            z_g = z_t[ep_idx, tg]
            chunk_t = (t0.unsqueeze(1) + offsets).clamp(max=T - 2)
            a_chunk = a_t[ep_idx.unsqueeze(1), chunk_t]

            with torch.no_grad():
                # Progress measured by FiberQuasimetric + Sphere Bellman distance
                d_cur = self.fiber_qm.distance(z_s, z_g)
                d_nxt = self.fiber_qm.distance(z_next, z_g)
                prog = (d_cur - d_nxt) / (d_cur.std().clamp_min(0.15))
                awr_w = torch.exp((float(awr_beta) * prog).clamp(-3.0, 3.0))

            loss_off = self.intent_head.goal_chunk_nll(z_s, z_g, a_chunk, sample_weights=awr_w)

            # --- Part B: Cross-Episode Bellman Stitching Distillation ---
            if n_stitch > 0:
                s_ep = torch.randint(0, N, (n_stitch,), device=dev, generator=gen)
                s_tm = torch.randint(0, T, (n_stitch,), device=dev, generator=gen)
                pool_idx = torch.randint(0, n_goal_pool, (n_stitch,), device=dev, generator=gen)

                z_st_start = z_t[s_ep, s_tm]       # (Bs, D)
                z_st_goal = z_goal_pool[pool_idx]  # (Bs, D)
                logV_g = logV_pool[pool_idx]       # (Bs, S)

                with torch.no_grad():
                    # Sample candidate chunks (mix of current System 1 + random exploration)
                    cands = self.intent_head.sample_candidates(
                        z_st_start,
                        z_st_goal,
                        n_samples=int(n_stitch_candidates),
                        explore_frac=0.5,
                        noise_scale=0.6,
                        include_all_mode_means=True,
                        generator=gen,
                    )  # (Bs, K, H, A)
                    pred_emb = self.rollout_latents(z_st_start, cands)  # (Bs, K, 1+H, D)
                    z_end = pred_emb[:, :, -1]  # (Bs, K, D)
                    b_end = self.sphere_planner.posterior_from_latent(
                        z_end.reshape(-1, D)
                    ).reshape(n_stitch, n_stitch_candidates, -1)
                    # Expected log Bellman value at rollout end
                    val_end = (b_end * logV_g.unsqueeze(1)).sum(dim=-1)  # (Bs, K)
                    # Add local subspace distance bonus when close to goal
                    d_sub = self.fiber_qm.distance(
                        z_end.reshape(-1, D),
                        z_st_goal.unsqueeze(1).expand(-1, n_stitch_candidates, -1).reshape(-1, D),
                    ).reshape(n_stitch, n_stitch_candidates)
                    score = val_end - 0.15 * d_sub
                    # Only distill when the best candidate actually improves value over start!
                    b_start = b_all[s_ep, s_tm]
                    val_start = (b_start * logV_g).sum(dim=-1)
                    best_val, best_k = score.max(dim=1)
                    best_chunk = cands[torch.arange(n_stitch, device=dev), best_k]  # (Bs, H, A)
                    stitch_w = torch.sigmoid(4.0 * (best_val - val_start + 0.05)).clamp(0.1, 1.0)

                loss_stitch = self.intent_head.goal_chunk_nll(
                    z_st_start, z_st_goal, best_chunk, sample_weights=stitch_w
                )
            else:
                loss_stitch = loss_off.new_zeros(())

            loss = loss_off + 0.75 * loss_stitch
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.intent_head.parameters(), 2.0)
            opt.step()
            last_awr = float(loss_off.item())
            last_stitch = float(loss_stitch.item())

        self.intent_head.eval()
        return {"distill_loss": last_awr, "stitch_loss": last_stitch}


# =====================================================================
# 4. Dual-System Controller (System 1 Fast + System 2 Surprise Surgery)
# =====================================================================

class DualSystemController:
    """Executes System 1 (fast multimodal intent) + System 2 (Sphere-Bellman +
    <0.05 ms Fisher-Rao Weight-Space Surgery + surprise-triggered Guarded-A).

    Supports clean ablation modes on the exact same trained model:
      - ``intact_direct``: pure System 1 top-mode (0 rollouts).
      - ``system1_arb``: System 1 M-mode Bellman arbitration (M=4 rollouts).
      - ``dual_guarded``: System 1 fast path + automatic surprise/stall
        Fisher-Rao edge surgery (<0.05 ms) + Guarded-A System 2 escalation.
      - ``guarded_goal_mse``: INTACT + Guarded-A with Euclidean GoalMSE (no Sphere).
      - ``cem_goal_mse``: standard LeWM CEM with Euclidean GoalMSE.
      - ``cem_sphere_bellman``: full CEM with SphereBellmanObjective.
    """

    def __init__(
        self,
        model: SphereIntactJEPA,
        mode: str = "dual_guarded",
        *,
        fast_samples: int = 16,
        guarded_samples: int = 64,
        guarded_iters: int = 3,
        cem_samples: int = 128,
        cem_iters: int = 10,
        elite_frac: float = 0.15,
        surprise_thresh: float = 3.2,
        stall_ratio: float = 0.35,
        adapt_lr: float = 0.90,
        row_thresh: float = 0.015,
        window_k: int = 2,
        enable_surgery: bool = True,
        seed: int = 0,
    ):
        self.model = model
        self.mode = str(mode)
        self.fast_samples = int(fast_samples)
        self.guarded_samples = int(guarded_samples)
        self.guarded_iters = int(guarded_iters)
        self.cem_samples = int(cem_samples)
        self.cem_iters = int(cem_iters)
        self.elite_frac = float(elite_frac)
        self.surprise_thresh = float(surprise_thresh)
        self.stall_ratio = float(stall_ratio)
        self.adapt_lr = float(adapt_lr)
        self.row_thresh = float(row_thresh)
        self.window_k = max(1, int(window_k))
        self.enable_surgery = bool(enable_surgery)
        self.seed = int(seed)

        # Persistent online state (fast_basis can be carried across trials to test retention!)
        self.fast_basis: torch.Tensor | None = None
        self.has_adapted: bool = False
        self.prev_z: torch.Tensor | None = None
        self.prev_b: torch.Tensor | None = None
        self.prev_act: torch.Tensor | None = None
        self._e_hist: list[torch.Tensor] = []
        self._b_hist: list[torch.Tensor] = []
        self._a_hist: list[torch.Tensor] = []
        self._zsub_hist: list[torch.Tensor] = []
        self.stall_streak: int = 0
        self.typical_disp: float | None = None

        # Telemetry
        self.total_rollouts: int = 0
        self.total_steps: int = 0
        self.system2_escalations: int = 0
        self.surgery_edits: int = 0
        self.surgery_time_ms: float = 0.0
        self.plan_time_ms: float = 0.0

    def reset_world(self) -> None:
        """Clear surgical edits (call when starting a fresh world topology)."""
        self.fast_basis = None
        self.has_adapted = False
        self.typical_disp = None
        self.model.objective.set_fast_basis(None, adapted=False)
        self.reset_episode()

    def reset_episode(self) -> None:
        """Reset per-episode filter state while preserving surgical ``fast_basis``."""
        self.prev_z = None
        self.prev_b = None
        self.prev_act = None
        self._e_hist = []
        self._b_hist = []
        self._a_hist = []
        self._zsub_hist = []
        self.stall_streak = 0
        self.model.objective.reset_episode()
        if self.fast_basis is not None:
            self.model.objective.set_fast_basis(self.fast_basis, adapted=self.has_adapted)

    def reset_stats(self) -> None:
        self.total_rollouts = 0
        self.total_steps = 0
        self.system2_escalations = 0
        self.surgery_edits = 0
        self.surgery_time_ms = 0.0
        self.plan_time_ms = 0.0

    @torch.no_grad()
    def observe_and_adapt(self, z_cur: torch.Tensor, act_taken: torch.Tensor | None) -> bool:
        """Run <0.05 ms Fisher-Rao K-step phantom surprise & stall check; prune blocked edge if needed."""
        z_1 = z_cur.detach().reshape(1, -1)
        planner = self.model.sphere_planner
        e_cur = planner.encode_sphere(z_1)
        lr = planner.log_density_ratios(e_cur, use_running=True)
        mt = torch.max(lr, dim=-1, keepdim=True).values
        rt = torch.exp(lr - mt)
        b_obs = rt / rt.sum(dim=-1, keepdim=True).clamp_min(1e-12)  # (1, S)
        z_sub_cur = planner.subspace.project(z_1)
        adapted_now = False

        if act_taken is None or self.prev_z is None or len(self._b_hist) == 0:
            self._e_hist = [e_cur[0].detach()]
            self._b_hist = [b_obs.detach()]
            self._zsub_hist = [z_sub_cur.detach()]
            self._a_hist = []
            self.prev_z = z_1
            self.prev_b = b_obs
            return False

        a_1 = act_taken.detach().reshape(1, -1).to(z_1.device, dtype=torch.float32)
        act_mag = float(a_1.norm(dim=-1).item())
        z_sub_prev = planner.subspace.project(self.prev_z)
        disp = float((z_sub_cur - z_sub_prev).norm(dim=-1).item())

        if self.typical_disp is None:
            if act_mag > 0.20 and disp > 1e-3:
                self.typical_disp = disp
        else:
            if act_mag > 0.20 and disp > 0.6 * self.typical_disp:
                self.typical_disp = 0.9 * self.typical_disp + 0.1 * disp

        is_stall = (
            act_mag > 0.25
            and self.typical_disp is not None
            and disp < self.stall_ratio * self.typical_disp
        )

        if self.enable_surgery:
            self._a_hist.append(a_1)
            self._b_hist.append(b_obs.detach())
            self._e_hist.append(e_cur[0].detach())
            self._zsub_hist.append(z_sub_cur.detach())
            K = self.window_k
            if len(self._a_hist) > K + 1:
                self._a_hist = self._a_hist[-(K + 1) :]
                self._b_hist = self._b_hist[-(K + 2) :]
                self._e_hist = self._e_hist[-(K + 2) :]
                self._zsub_hist = self._zsub_hist[-(K + 2) :]

            if self.fast_basis is None:
                self.fast_basis = planner.basis_param.detach().clone()

            if len(self._a_hist) >= K:
                t0 = time.perf_counter()
                b_ol = self._b_hist[-K - 1]
                ol_steps = []
                for j in range(-K, 0):
                    Tj = planner.action_transitions(self._a_hist[j], fast_basis=self.fast_basis)
                    b_ol = torch.bmm(b_ol.unsqueeze(1), Tj).squeeze(1)
                    b_ol = b_ol / b_ol.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                    ol_steps.append(b_ol)
                b_phantom = torch.stack(ol_steps, dim=0).mean(dim=0)

                surp_k = float(-torch.log((b_ol * rt).sum().clamp_min(1e-12)).item())
                ed_k = float(1.0 - torch.dot(self._e_hist[-1], self._e_hist[-K - 1]).item())
                tv_p = 0.5 * float(torch.abs(b_ol - self._b_hist[-K - 1]).sum().item())
                net_disp_k = float((self._zsub_hist[-1] - self._zsub_hist[-K - 1]).norm(dim=-1).item())
                a_stack = torch.cat(self._a_hist[-K:], dim=0)
                a_mean = a_stack.mean(dim=0, keepdim=True)
                a_consist = float(a_mean.norm().item() / (a_stack.norm(dim=-1).mean().item() + 1e-6))

                # Trigger on consecutive physical stall OR K-step trapped oscillation against a bricked doorway
                consec_stall = is_stall and (self.stall_streak >= 1)
                trig_stall = consec_stall and (tv_p > 0.20) and (a_consist > 0.60)
                trig_sustained = (
                    consec_stall
                    and (tv_p > 0.30)
                    and (ed_k < 0.06)
                    and (surp_k > 1.8)
                )
                trig_osc = (
                    self.has_adapted
                    and self.typical_disp is not None
                    and (net_disp_k < 0.45 * self.typical_disp)
                    and (tv_p > 0.25)
                    and (ed_k < 0.08)
                    and (surp_k > 1.8)
                )
                if trig_stall or trig_sustained or trig_osc:
                    b_src = torch.cat(self._b_hist[-K - 1 :], dim=0).mean(dim=0, keepdim=True)
                    new_basis, did_adapt = planner.adapt_on_surprise(
                        self.fast_basis,
                        b_src,
                        a_mean,
                        b_obs,
                        b_phantom,
                        surprise_val=max(surp_k, self.surprise_thresh + 0.5),
                        surprise_thresh=self.surprise_thresh,
                        adapt_lr=self.adapt_lr,
                        row_thresh=self.row_thresh * (0.7 if self.has_adapted else 1.0),
                    )
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    if did_adapt:
                        self.fast_basis = new_basis
                        self.has_adapted = True
                        self.surgery_edits += 1
                        self.surgery_time_ms += dt_ms
                        self.model.objective.set_fast_basis(self.fast_basis, adapted=True)
                        self._e_hist = [e_cur[0].detach()]
                        self._b_hist = [b_obs.detach()]
                        self._zsub_hist = [z_sub_cur.detach()]
                        self._a_hist = []
                        adapted_now = True

        self.stall_streak = self.stall_streak + 1 if is_stall else 0
        self.prev_z = z_1
        self.prev_b = b_obs
        return adapted_now

    @torch.no_grad()
    def _select_repaired_graph_action(
        self,
        z_cur: torch.Tensor,
        z_goal: torch.Tensor,
        generator: torch.Generator,
    ) -> torch.Tensor | None:
        """Exact 2-step Bellman Q-lookahead on the surgically repaired sphere graph ``T_fast``.

        Eliminates teleportation through the un-adapted frozen continuous predictor ``P_phi``
        whenever the world topology has shifted (``has_adapted=True``), while smoothly
        handing control back to System 1 / local subspace refinement once inside the goal basin.
        """
        if not self.has_adapted or self.fast_basis is None:
            return None

        planner = self.model.sphere_planner
        V, v_self = self.model.objective._get_goal_value_and_self(z_goal)  # (1, S), (1, 1)
        b0 = planner.posterior_from_latent(z_cur)  # (1, S)
        v_cur_norm = float(((b0 * V).sum(dim=-1) / v_self[:, 0]).clamp(1e-6, 1.0).item())
        # Scale-free geodesic basin handoff: once repaired Bellman value confirms we are inside
        # the goal's local basin (same room, post-detour), hand back to System 1 continuous precision!
        if v_cur_norm >= 0.89:
            return None

        # Evaluate planner's learned action grid + uniform directional ring on exact 2-step Bellman Q
        scale = self.model.act_scale if self.model.act_scale > 0.0 else 1.0
        dev, dt = z_cur.device, z_cur.dtype
        acts_list = [planner.act_grid.to(device=dev, dtype=dt)]
        if self.model.act_dim == 2:
            angles = torch.linspace(0.0, 2.0 * math.pi, 25, device=dev, dtype=dt)[:-1]
            ring_hi = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1) * (0.92 * scale)
            ring_mid = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1) * (0.55 * scale)
            acts_list.extend([ring_hi, ring_mid])
        else:
            rand_a = (torch.rand((48, self.model.act_dim), device=dev, dtype=dt, generator=generator) * 2.0 - 1.0) * scale
            acts_list.append(rand_a)
        A_cand = torch.cat(acts_list, dim=0).clamp(-scale, scale)  # (K, act_dim)

        T_fast = planner.action_transitions(A_cand, fast_basis=self.fast_basis)  # (K, S, S)
        T_orig = planner.action_transitions(A_cand, fast_basis=None)

        # 1-step Bellman Q: b1 = b0 @ T_fast(a)
        b1 = torch.einsum("s,ksj->kj", b0[0], T_fast)  # (K, S)
        b1 = b1 / b1.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        q1 = torch.log((b1 * V).sum(dim=-1).clamp_min(1e-6))  # (K,)

        # 2-step exact Bellman lookahead: max_{a'} (b1 @ T_fast(a') @ V) using planner's action grid
        T_grid_fast = planner.action_transitions(planner.act_grid, fast_basis=self.fast_basis)  # (G, S, S)
        # Q_grid[g, s] = sum_j T_grid_fast[g, s, j] * V[j] -> max_g over grid gives exact 1-step backed-up V!
        Q_grid = torch.einsum("gsj,j->gs", T_grid_fast, V[0])  # (G, S)
        V_next = Q_grid.max(dim=0).values  # (S,)
        q2 = torch.log((b1 * V_next.unsqueeze(0)).sum(dim=-1).clamp_min(1e-6))

        # Penalize actions attempting to cross a surgically pruned edge
        cut_mat = torch.clamp(T_orig - T_fast, min=0.0)
        cut_pen = torch.einsum("s,ksj->k", b0[0], cut_mat)  # (K,)

        score = 0.5 * q1 + 0.5 * q2 - 3.5 * cut_pen
        best_k = int(score.argmax().item())
        return A_cand[best_k]

    @torch.no_grad()
    def _score_candidates(
        self,
        z_cur: torch.Tensor,
        z_goal: torch.Tensor,
        cands: torch.Tensor,
        use_sphere: bool = True,
    ) -> torch.Tensor:
        """Roll out ``cands`` ``(1, K, H, A)`` and return costs ``(1, K)``."""
        pred_emb = self.model.rollout_latents(z_cur, cands)  # (1, K, 1+H, D)
        self.total_rollouts += int(cands.size(1))
        if use_sphere:
            info = {
                "predicted_emb": pred_emb,
                "goal_emb": z_goal.unsqueeze(1),  # (1, 1, D)
                "action_candidates": cands,
            }
            return self.model.objective(info)  # (1, K)
        # Euclidean GoalMSE on terminal latent
        z_end = pred_emb[:, :, -1]  # (1, K, D)
        return (z_end - z_goal.unsqueeze(1)).square().mean(dim=-1)

    @torch.no_grad()
    def _run_cem(
        self,
        z_cur: torch.Tensor,
        z_goal: torch.Tensor,
        *,
        n_samples: int,
        n_iters: int,
        use_sphere: bool,
        warm_start_intent: bool,
        explore_frac: float,
        generator: torch.Generator,
    ) -> tuple[torch.Tensor, float]:
        """Run CEM or Guarded-A; returns best action chunk ``(H, A)`` and its cost."""
        H, A = self.model.horizon, self.model.act_dim
        dev, dt = z_cur.device, z_cur.dtype
        scale = self.model.act_scale if self.model.act_scale > 0.0 else 1.0
        n_elites = max(4, int(round(n_samples * self.elite_frac)))

        mu = torch.zeros((1, H, A), device=dev, dtype=dt)
        sd = torch.full((1, H, A), 0.75 * scale, device=dev, dtype=dt)
        best_chunk = mu[0].clone()
        best_cost = float("inf")

        for it in range(int(n_iters)):
            if it == 0 and warm_start_intent:
                cands = self.model.intent_head.sample_candidates(
                    z_cur,
                    z_goal,
                    n_samples=n_samples,
                    explore_frac=explore_frac,
                    noise_scale=0.75,
                    include_all_mode_means=True,
                    generator=generator,
                )
            else:
                eps = torch.randn((1, n_samples, H, A), device=dev, dtype=dt, generator=generator)
                cands = (mu.unsqueeze(1) + sd.unsqueeze(1) * eps).clamp(-scale, scale)
                if warm_start_intent and n_samples > self.model.n_modes + 1:
                    _, means, _ = self.model.intent_head.predict_mixture(z_cur, z_goal)
                    cands[:, 0] = best_chunk
                    cands[:, 1 : 1 + self.model.n_modes] = means

            costs = self._score_candidates(z_cur, z_goal, cands, use_sphere=use_sphere)  # (1, K)
            top_costs, top_idx = torch.topk(costs[0], k=min(n_elites, n_samples), largest=False)
            if float(top_costs[0].item()) < best_cost:
                best_cost = float(top_costs[0].item())
                best_chunk = cands[0, top_idx[0]].clone()

            elites = cands[0, top_idx]  # (E, H, A)
            mu = elites.mean(dim=0, keepdim=True)
            sd = elites.std(dim=0, keepdim=True).clamp(min=0.08 * scale, max=1.0 * scale)

        return best_chunk, best_cost

    @torch.no_grad()
    def select_action(
        self,
        z_cur: torch.Tensor,
        z_goal: torch.Tensor,
        step_idx: int = 0,
    ) -> torch.Tensor:
        """Select next action ``(A,)`` according to configured ``self.mode``."""
        t0 = time.perf_counter()
        z_c = z_cur.detach().reshape(1, -1)
        z_g = z_goal.detach().reshape(1, -1)
        gen = torch.Generator(device=z_c.device)
        gen.manual_seed(self.seed + 1009 * (self.total_steps + 1) + step_idx)

        self.total_steps += 1

        if self.mode == "intact_direct":
            chunk = self.model.intent_head.top_mode_action(z_c, z_g)[0]
            act = chunk[0]

        elif self.mode == "system1_arb":
            # Evaluate ONLY the M System 1 modes through System 2's SphereBellmanObjective (M=4 rollouts!)
            _, means, _ = self.model.intent_head.predict_mixture(z_c, z_g)  # (1, M, H, A)
            costs = self._score_candidates(z_c, z_g, means, use_sphere=True)
            best_m = int(costs[0].argmin().item())
            act = means[0, best_m, 0]

        elif self.mode == "guarded_goal_mse":
            chunk, _ = self._run_cem(
                z_c,
                z_g,
                n_samples=self.guarded_samples,
                n_iters=self.guarded_iters,
                use_sphere=False,
                warm_start_intent=True,
                explore_frac=0.25,
                generator=gen,
            )
            act = chunk[0]

        elif self.mode == "cem_goal_mse":
            chunk, _ = self._run_cem(
                z_c,
                z_g,
                n_samples=self.cem_samples,
                n_iters=self.cem_iters,
                use_sphere=False,
                warm_start_intent=False,
                explore_frac=1.0,
                generator=gen,
            )
            act = chunk[0]

        elif self.mode == "cem_sphere_bellman":
            chunk, _ = self._run_cem(
                z_c,
                z_g,
                n_samples=self.cem_samples,
                n_iters=self.cem_iters,
                use_sphere=True,
                warm_start_intent=False,
                explore_frac=1.0,
                generator=gen,
            )
            act = chunk[0]

        elif self.mode == "dual_guarded":
            # --- Repaired-Graph System 2 Path (active after <0.05 ms online surgery!) ---
            if self.has_adapted and self.fast_basis is not None:
                repaired_act = self._select_repaired_graph_action(z_c, z_g, generator=gen)
                if repaired_act is not None:
                    self.system2_escalations += 1
                    self.prev_act = repaired_act.detach().clone()
                    self.plan_time_ms += (time.perf_counter() - t0) * 1000.0
                    return repaired_act

            # --- Fast Path (System 1 Modes + tiny local batch) ---
            fast_cands = self.model.intent_head.sample_candidates(
                z_c,
                z_g,
                n_samples=max(self.fast_samples, self.model.n_modes),
                explore_frac=0.20,
                noise_scale=0.45,
                include_all_mode_means=True,
                generator=gen,
            )
            fast_costs = self._score_candidates(z_c, z_g, fast_cands, use_sphere=True)
            best_fast_idx = int(fast_costs[0].argmin().item())
            best_fast_cost = float(fast_costs[0, best_fast_idx].item())
            best_fast_chunk = fast_cands[0, best_fast_idx]

            # Evaluate zero-action baseline cost for progress check
            zero_cand = torch.zeros((1, 1, self.model.horizon, self.model.act_dim), device=z_c.device, dtype=z_c.dtype)
            stay_cost = float(self._score_candidates(z_c, z_g, zero_cand, use_sphere=True)[0, 0].item())

            need_system2 = (self.stall_streak > 0) or (best_fast_cost >= stay_cost - 1e-3)
            if need_system2:
                self.system2_escalations += 1
                s2_chunk, s2_cost = self._run_cem(
                    z_c,
                    z_g,
                    n_samples=self.guarded_samples,
                    n_iters=self.guarded_iters,
                    use_sphere=True,
                    warm_start_intent=True,
                    explore_frac=0.35,
                    generator=gen,
                )
                act = s2_chunk[0] if s2_cost < best_fast_cost else best_fast_chunk[0]
            else:
                act = best_fast_chunk[0]
        else:
            raise ValueError(f"Unknown DualSystemController mode: {self.mode}")

        self.prev_act = act.detach().clone()
        self.plan_time_ms += (time.perf_counter() - t0) * 1000.0
        return act
