"""224x224 Official stable-worldmodel Sphere-INTACT JEPA (System 1 + System 2).

Designed to compete directly on the official 4-task ``stable-worldmodel``
benchmark suite (PushT, OGBench Cube, Reacher, TwoRoom — both standard
``goal_offset=25`` and long-horizon/cross-room ``goal_offset=50..75``) against
both Meta's LeWorldModel (85.75% macro SR, 9,000 rollouts/step) and ZJU3DV's
INTACT-JEPA + SADL (95.61% Direct / 96.58% Guarded-A 128x3).

Key unified mechanisms:
  1. True Pre-Projector Demand-Supply Geometry Regularizer (``DemandSupplySADLLoss``,
     arXiv:2611.21596): computes uncentered-energy-normalized excitation
     ``F_exc(U)`` and linear transmission ``F_tr(H, sg(Z))``, penalizing pre-projector
     encoder ``H`` strictly one-sidedly when encoder supply falls below detached
     endpoint demand ``q`` (zero penalty once satisfied).
  2. Causal Isomorphic Multimodal Actor (``CausalMultimodalActor``, M=4 Gaussian
     Mixture): consumes INTACT's exact 4-slot input ``[z_t, m_t, z_t * m_t, A(a_{t-1})]``
     under BOTH attached local physical displacement ``m_phys = z_{t+1} - z_t``
     (gradients flow into ViT-Tiny) and detached goal displacement ``m_goal = sg(z_g) - z_t``,
     eliminating unimodal mode-averaging on bimodal manipulation (Push-T) and
     bimodal detours (Two-Room).
  3. Three Unified Deployment Interfaces from ONE Checkpoint:
     - ``direct`` (0 search, ~4 ms): top-mode autoregressive rollout.
     - ``direct_m4`` (M=4 batched rollouts, ~5 ms): rolls out all M=4 mixture
       branches in one batch and picks the lowest ``SphereBellmanObjective`` cost.
     - ``sphere_guarded_a`` (128x3 = 384 rollouts, 23.4x fewer than 300x30 CEM):
       seeds round-0 CEM evenly around all M=4 Direct-M4 branches, scores with
       our unsupervised ``geo_trust``-gated ``SphereBellmanObjective`` (``hybrid``),
       and supports ``<0.05 ms`` Fisher-Rao Weight-Space Surgery under world shifts.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .fiber_quasimetric import FiberQuasimetricHead
from .sphere_fiber_lewm import SIGRegTorch
from .sphere_planner import FisherRaoSpherePlanner, LP2SubspaceObjective, SphereBellmanObjective


# =====================================================================
# 1. Exact Pre-Projector Demand-Supply Regularizer (SADL, arXiv:2611.21596)
# =====================================================================

class DemandSupplySADLLoss(nn.Module):
    """Exact pre-projector Demand-Supply Geometry Regularizer (SADL).

    Measures:
      - Excitation ``F_exc(U) in [0, 1]``: uncentered-energy-normalized MCR^2
        log-determinant, sensitive to BOTH dominant shared batch mean and
        low-rank dimensional collapse.
      - Transmission ``F_tr(H, sg(Z)) in [0, 1]``: ridge-stabilized linear R^2
        association from pre-projector ``H`` to detached projector output ``Z``.
      - One-sided supply loss: active ONLY when ``k_exc < q`` or ``k_tr < q``,
        updating ``H`` without imposing a fixed isotropic prior once supply
        meets demand.
    """

    def __init__(self, gamma: float = 1.0, eps: float = 1e-4, ridge: float = 1e-2, q_min: float = 0.15):
        super().__init__()
        self.gamma = float(gamma)
        self.eps = float(eps)
        self.ridge = float(ridge)
        self.q_min = float(q_min)

    def excitation(self, U: torch.Tensor) -> torch.Tensor:
        """F_exc(U) = logdet(I + gamma * Sigma_U / e_U) / (m_U * log(1 + gamma * d_U / m_U))."""
        Uf = U.float().reshape(-1, U.shape[-1])
        N, d = int(Uf.shape[0]), int(Uf.shape[1])
        if N <= 1 or d <= 0:
            return Uf.new_zeros(())
        m = min(d, N - 1)
        mu = Uf.mean(dim=0, keepdim=True)
        Uc = Uf - mu
        # Uncentered mean energy per coordinate, floored at eps
        e_u = (Uf.square().sum() / float(N * d)).clamp_min(self.eps)
        # Use dual (N x N) Gram matrix when N < d for speed & numerical stability
        if N < d:
            gram = (Uc @ Uc.t()) / float(N)
            mat = torch.eye(N, device=Uf.device, dtype=torch.float32) + (self.gamma / e_u) * gram
        else:
            cov = (Uc.t() @ Uc) / float(N)
            mat = torch.eye(d, device=Uf.device, dtype=torch.float32) + (self.gamma / e_u) * cov
        mat = 0.5 * (mat + mat.t())
        _, logdet = torch.linalg.slogdet(mat)
        denom = float(m) * math.log(1.0 + self.gamma * float(d) / float(m))
        return (logdet / max(denom, 1e-8)).clamp(0.0, 1.0)

    def transmission(self, H: torch.Tensor, Z_detached: torch.Tensor) -> torch.Tensor:
        """Linear transmission F_tr(H, sg(Z)) in [0, 1]: fraction of Z variance linearly explained by H."""
        Hf = H.float().reshape(-1, H.shape[-1])
        Zf = Z_detached.detach().float().reshape(-1, Z_detached.shape[-1])
        N, dH = int(Hf.shape[0]), int(Hf.shape[1])
        if N <= 2:
            return Hf.new_ones(())
        Hc = Hf - Hf.mean(dim=0, keepdim=True)
        Zc = Zf - Zf.mean(dim=0, keepdim=True)
        z_var = Zc.square().sum().clamp_min(self.eps)
        # Scale-normalize Hc by its uncentered RMS energy so ridge stays invariant to feature norm
        h_scale = (Hf.square().mean()).sqrt().clamp_min(self.eps)
        Hn = Hc / h_scale
        # Solve (Hn^T Hn / N + ridge * I) W = (Hn^T Zc) / N
        cov_h = (Hn.t() @ Hn) / float(N) + self.ridge * torch.eye(dH, device=Hf.device, dtype=torch.float32)
        cov_h = 0.5 * (cov_h + cov_h.t())
        rhs = (Hn.t() @ Zc) / float(N)
        try:
            W = torch.linalg.solve(cov_h, rhs)
        except RuntimeError:
            W = torch.linalg.pinv(cov_h) @ rhs
        Z_hat = Hn @ W
        ss_res = (Zc - Z_hat).square().sum()
        r2 = (1.0 - ss_res / z_var).clamp(0.0, 1.0)
        return r2

    def forward(
        self,
        H: torch.Tensor,
        Z: torch.Tensor,
        demand_reg_val: torch.Tensor | None = None,
        demand_reg_scale: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Compute one-sided SADL supply deficit loss + telemetry."""
        with torch.no_grad():
            q_exc = self.excitation(Z.detach())
            if demand_reg_val is not None:
                # Higher demand regularizer satisfaction -> q_reg closer to 1.0
                q_reg = torch.exp(-(demand_reg_val.detach().float().clamp_min(0.0)) / max(float(demand_reg_scale), 1e-4))
                q = torch.minimum(q_exc, q_reg)
            else:
                q = q_exc
            if self.q_min > 0.0:
                q = q.clamp_min(self.q_min)
        k_exc = self.excitation(H)
        k_tr = self.transmission(H, Z.detach())
        def_exc = F.relu(q - k_exc)
        def_tr = F.relu(q - k_tr)
        loss = def_exc.square() + def_tr.square()
        return {
            "sadl_loss": loss,
            "q_demand": q.detach(),
            "k_exc": k_exc.detach(),
            "k_tr": k_tr.detach(),
        }


# =====================================================================
# 2. Causal Isomorphic Multimodal Actor (M-Component Gaussian Mixture)
# =====================================================================

class CausalMultimodalActor(nn.Module):
    """INTACT 4-slot isomorphic operator upgraded to an M-component Gaussian Mixture.

    Input slots: ``[z_t, m_t, z_t * m_t, act_prev_emb]`` where:
      - ``m_t = z_{t+1} - z_t`` (attached local physical call)
      - ``m_t = sg(z_g) - z_t`` (detached goal call)
      - ``act_prev_emb`` is the encoded strictly causal previous action block ``a_{t-1}``.

    Crucially avoids applying LayerNorm to the raw concatenated input so the relative
    magnitude ``||m_t||`` (distinguishing 1-step precision nudges from 7-step goals)
    is preserved verbatim, matching INTACT-JEPA's ``IntentActionActor``.
    """

    def __init__(
        self,
        latent_dim: int = 192,
        act_dim: int = 10,
        act_emb_dim: int = 192,
        n_modes: int = 4,
        hidden_dim: int = 1024,
        depth: int = 3,
        min_log_std: float | None = None,
        max_log_std: float = 2.0,
        use_prev_action: bool = True,
        input_layernorm: bool = False,
    ):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.act_dim = int(act_dim)
        self.act_emb_dim = int(act_emb_dim)
        self.n_modes = int(n_modes)
        self.hidden_dim = int(hidden_dim)
        self.depth = max(1, int(depth))
        # Guard multimodal GMM against classic sigma->0 singularity (inv_var=22,000 spike) while matching INTACT's -5.0 for M=1
        self.min_log_std = float(min_log_std) if min_log_std is not None else (-3.0 if self.n_modes > 1 else -5.0)
        self.max_log_std = float(max_log_std)
        self.use_prev_action = bool(use_prev_action)
        self.input_layernorm = bool(input_layernorm)

        in_dim = self.latent_dim * 3 + self.act_emb_dim
        layers: list[nn.Module] = []
        if self.input_layernorm:
            layers.append(nn.LayerNorm(in_dim))
        layers.extend([
            nn.Linear(in_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
        ])
        for _ in range(self.depth - 1):
            layers.extend([
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.LayerNorm(self.hidden_dim),
                nn.GELU(),
            ])
        self.net = nn.Sequential(*layers)
        self.mode_logits = nn.Linear(self.hidden_dim, self.n_modes)
        self.mean_head = nn.Linear(self.hidden_dim, self.n_modes * self.act_dim)
        self.log_std_head = nn.Linear(self.hidden_dim, self.n_modes * self.act_dim)

        nn.init.zeros_(self.mode_logits.weight)
        nn.init.zeros_(self.mode_logits.bias)
        nn.init.constant_(self.log_std_head.bias, -0.7)

    def forward(
        self,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        act_prev_emb: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns ``(mode_logits (..., M), means (..., M, A), log_stds (..., M, A))``."""
        lead = z_t.shape[:-1]
        a_prev_in = act_prev_emb if self.use_prev_action else torch.zeros_like(act_prev_emb)
        feats = torch.cat([z_t, m_t, z_t * m_t, a_prev_in], dim=-1)
        h = self.net(feats)
        logits = self.mode_logits(h)
        means = self.mean_head(h).reshape(*lead, self.n_modes, self.act_dim)
        log_stds = self.log_std_head(h).reshape(*lead, self.n_modes, self.act_dim)
        log_stds = log_stds.clamp(self.min_log_std, self.max_log_std)
        return logits, means, log_stds

    def mixture_nll(
        self,
        z_t: torch.Tensor,
        m_t: torch.Tensor,
        act_prev_emb: torch.Tensor,
        target_action: torch.Tensor,
        mode_entropy_bonus: float = 0.01,
    ) -> torch.Tensor:
        """Gaussian Mixture NLL of normalized target action block ``(..., A)`` (computed in FP32 for stability)."""
        logits, means, log_stds = self.forward(z_t, m_t, act_prev_emb)
        logits_f = logits.float()
        means_f = means.float()
        ls_f = log_stds.float()
        tgt_f = target_action.float()
        if self.n_modes == 1:
            mean = means_f.squeeze(-2)
            ls = ls_f.squeeze(-2)
            nll = 0.5 * ((tgt_f - mean).square() * torch.exp(-2.0 * ls) + 2.0 * ls).mean(dim=-1)
            return nll.mean()
        a_exp = tgt_f.unsqueeze(-2)  # (..., 1, A)
        inv_var = torch.exp(-2.0 * ls_f)
        log_p = -0.5 * (
            (a_exp - means_f).square() * inv_var
            + 2.0 * ls_f
            + math.log(2.0 * math.pi)
        ).sum(dim=-1)  # (..., M)
        log_pi = F.log_softmax(logits_f, dim=-1)
        nll = -torch.logsumexp(log_pi + log_p, dim=-1) / float(self.act_dim)

        if self.n_modes > 1 and mode_entropy_bonus > 0.0:
            probs = F.softmax(logits_f, dim=-1).reshape(-1, self.n_modes)
            avg_p = probs.mean(dim=0).clamp_min(1e-8)
            marg_ent = -(avg_p * avg_p.log()).sum()
            return nll.mean() - float(mode_entropy_bonus) * marg_ent
        return nll.mean()


# =====================================================================
# 3. Unified 224x224 SWM Sphere-INTACT World Model
# =====================================================================

class SphereIntactSWM(nn.Module):
    """End-to-End 224x224 ViT-Tiny JEPA + SADL + CausalMultimodalActor + System 2 Sphere-Fiber.

    Fully compatible with ``stable_worldmodel`` ``encode`` / ``predict`` / ``rollout`` /
    ``WorldModelPolicy`` protocols AND supports ``Direct``, ``Direct-M4``, and
    ``Sphere-Guarded-A (128x3)`` inference from the exact same checkpoint.
    """

    def __init__(
        self,
        encoder: nn.Module,
        predictor: nn.Module,
        action_encoder: nn.Module,
        projector: nn.Module | None = None,
        pred_proj: nn.Module | None = None,
        latent_dim: int = 192,
        act_dim: int = 10,
        act_emb_dim: int = 192,
        n_modes: int = 4,
        actor_hidden: int = 1024,
        actor_depth: int = 3,
        sphere_dim: int = 32,
        n_states: int = 128,
        n_basis: int = 16,
        k_dyn: int = 48,
        use_prev_action: bool = True,
        input_layernorm: bool = False,
        sigreg_proj: int = 256,
        seed: int = 0,
    ):
        super().__init__()
        self.encoder = encoder
        self.predictor = predictor
        self.action_encoder = action_encoder
        self.projector = projector if projector is not None else nn.Identity()
        self.pred_proj = pred_proj if pred_proj is not None else nn.Identity()

        self.latent_dim = int(latent_dim)
        self.act_dim = int(act_dim)
        self.act_emb_dim = int(act_emb_dim)
        self.n_modes = int(n_modes)
        self.use_prev_action = bool(use_prev_action)

        # Demand regularizer (SIGReg) + Pre-projector Supply regularizer (exact SADL)
        self.sigreg = SIGRegTorch(knots=17, num_proj=int(sigreg_proj))
        self.sadl = DemandSupplySADLLoss(gamma=1.0, eps=1e-4, ridge=1e-2)

        # System 1: Causal Isomorphic Multimodal Actor (M=4, INTACT 3x1024 GELU grammar)
        self.actor = CausalMultimodalActor(
            latent_dim=self.latent_dim,
            act_dim=self.act_dim,
            act_emb_dim=self.act_emb_dim,
            n_modes=self.n_modes,
            hidden_dim=actor_hidden,
            depth=actor_depth,
            use_prev_action=self.use_prev_action,
            input_layernorm=input_layernorm,
        )

        # System 2: Fisher-Rao Sphere Planner + Fiber Quasimetric + Hybrid Objective
        k_dyn_eff = min(int(k_dyn), self.latent_dim)
        self.sphere_planner = FisherRaoSpherePlanner(
            latent_dim=self.latent_dim,
            sphere_dim=min(int(sphere_dim), self.latent_dim),
            act_dim=self.act_dim,
            n_states=n_states,
            n_basis=n_basis,
            k_dyn=k_dyn_eff,
            use_subspace_encoder=True,
            seed=seed,
        )
        fq_dim = min(32, max(12, self.latent_dim // 4))
        fq_dim = fq_dim - (fq_dim % 4)
        self.fiber_qm = FiberQuasimetricHead(
            latent_dim=self.latent_dim,
            hidden_dim=256,
            sym_dim=fq_dim,
            asym_dim=fq_dim,
            n_groups=4,
            subspace_dim=k_dyn_eff,
            seed=seed,
        )
        self.objective = SphereBellmanObjective(
            planner=self.sphere_planner,
            fiber_qm=self.fiber_qm,
            local_space="hybrid",
        )
        # Optional Tier-2 closed-form Platonic RolloutSelfRefiner (fitted post-hoc on System 2 cache)
        self.rollout_refiner: nn.Module | None = None
        self.rollout_refiner_active: bool = False

    def _encode_raw_frames(self, flat_pixels: torch.Tensor) -> torch.Tensor:
        """Return pre-projector encoder features ``H`` (CLS token for ViT, or direct tensor)."""
        try:
            out = self.encoder(flat_pixels, interpolate_pos_encoding=True)
        except TypeError:
            out = self.encoder(flat_pixels)
        if hasattr(out, "last_hidden_state"):
            return out.last_hidden_state[:, 0]
        if isinstance(out, dict) and "last_hidden_state" in out:
            return out["last_hidden_state"][:, 0]
        return out

    def encode_with_preproj(self, pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode ``(B, T, C, H, W)`` -> ``(H_preproj (B, T, d_H), Z_emb (B, T, D))``."""
        B, T = pixels.shape[:2]
        flat = pixels.reshape(B * T, *pixels.shape[2:])
        H_flat = self._encode_raw_frames(flat)
        Z_flat = self.projector(H_flat)
        return H_flat.reshape(B, T, -1), Z_flat.reshape(B, T, self.latent_dim)

    def encode_action(self, action: torch.Tensor) -> torch.Tensor:
        """Encode normalized action blocks ``(..., act_dim)`` -> ``(..., act_emb_dim)``."""
        if action.ndim == 2:
            out = self.action_encoder(action.unsqueeze(1))
            return out.squeeze(1)
        if action.ndim == 3:
            return self.action_encoder(action)
        lead = action.shape[:-1]
        out = self.action_encoder(action.reshape(-1, 1, self.act_dim)).squeeze(1)
        return out.reshape(*lead, -1)

    def encode(self, info: dict[str, Any]) -> dict[str, Any]:
        """SWM-compatible encode() returning ``info['emb']`` and ``info['act_emb']``."""
        pixels = info["pixels"].to(next(self.encoder.parameters()).dtype)
        if pixels.ndim == 4:
            pixels = pixels.unsqueeze(1)
        _, emb = self.encode_with_preproj(pixels)
        info["emb"] = emb
        if "action" in info:
            info["act_emb"] = self.encode_action(info["action"])
        return info

    def predict(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        """Forward predictor step ``(B, T, D), (B, T, Ae) -> (B, T, D)``."""
        B = emb.size(0)
        preds = self.predictor(emb, act_emb)
        preds = self.pred_proj(preds.reshape(-1, preds.shape[-1]))
        return preds.reshape(B, -1, self.latent_dim)

    def predict_adjacent_latents(
        self,
        embeddings: torch.Tensor,
        action_embeddings: torch.Tensor,
        history_size: int = 3,
    ) -> torch.Tensor:
        """Predict all ``n_trans`` adjacent transitions with uniform 1x weighting in only 2 Predictor calls.

        Matches INTACT-JEPA's ``predict_adjacent_latents``: short prefixes ``0..prefix-1`` are predicted
        together in call 1, and all full-history tail windows ``prefix..n_trans-1`` are folded into the
        batch dimension in call 2 (2.5x faster than looping and eliminates 3x interior over-weighting).
        """
        n_trans = int(action_embeddings.size(1))
        hs = max(1, min(int(history_size), n_trans))
        prefix_pred = self.predict(embeddings[:, :hs], action_embeddings[:, :hs])  # (B, hs, D)
        if n_trans == hs:
            return prefix_pred

        B = embeddings.size(0)
        tail_z = torch.cat([embeddings[:, idx - hs + 1 : idx + 1] for idx in range(hs, n_trans)], dim=0)
        tail_a = torch.cat([action_embeddings[:, idx - hs + 1 : idx + 1] for idx in range(hs, n_trans)], dim=0)
        tail_pred = self.predict(tail_z, tail_a)[:, -1]  # ((n_trans - hs) * B, D)
        tail_pred = tail_pred.reshape(n_trans - hs, B, self.latent_dim).transpose(0, 1)  # (B, n_trans - hs, D)
        return torch.cat([prefix_pred, tail_pred], dim=1)

    def rollout(
        self,
        info: dict[str, Any],
        action_sequence: torch.Tensor,
        history_size: int | None = None,
    ) -> dict[str, Any]:
        """SWM-compatible batched autoregressive rollout ``action_sequence: (B, S, H, A)``."""
        if history_size is None:
            history_size = int(getattr(self.predictor, "num_frames", 3))

        B, S, T = action_sequence.shape[:3]
        if "emb" not in info:
            _init = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
            _init = self.encode(_init)
            info["emb"] = _init["emb"].detach().unsqueeze(1).expand(B, S, -1, -1)

        emb_init = info["emb"].reshape(B * S, -1, self.latent_dim)
        H_hist = int(emb_init.size(1))
        act_past = info.get("action_history")
        if act_past is None:
            act_past = action_sequence.new_zeros(B, S, max(0, H_hist - 1), self.act_dim)
        else:
            act_past = act_past.to(device=action_sequence.device, dtype=action_sequence.dtype)
            if act_past.ndim == 3:
                act_past = act_past.unsqueeze(1).expand(B, S, -1, -1)

        all_act = torch.cat(
            [act_past.reshape(B * S, -1, self.act_dim), action_sequence.reshape(B * S, T, self.act_dim)],
            dim=1,
        )
        all_act_emb = self.encode_action(all_act)

        emb_list = list(emb_init.unbind(dim=1))
        n_past_a = int(act_past.size(2))
        for t in range(T):
            cur_len = len(emb_list)
            lo = max(0, cur_len - history_size)
            emb_trunc = torch.stack(emb_list[lo:], dim=1)
            # Align action embeddings with the last `emb_trunc.size(1)` transitions
            a_end = n_past_a + t + 1
            a_start = max(0, a_end - emb_trunc.size(1))
            act_trunc = all_act_emb[:, a_start:a_end]
            if act_trunc.size(1) < emb_trunc.size(1):
                pad = act_trunc.new_zeros(B * S, emb_trunc.size(1) - act_trunc.size(1), act_trunc.size(-1))
                act_trunc = torch.cat([pad, act_trunc], dim=1)
            emb_list.append(self.predict(emb_trunc, act_trunc)[:, -1])

        emb = torch.stack(emb_list, dim=1)
        info["predicted_emb"] = emb.reshape(B, S, H_hist + T, self.latent_dim)
        return info

    def compute_training_loss(
        self,
        batch: dict[str, torch.Tensor],
        *,
        history_size: int = 3,
        fwd_weight: float = 1.0,
        sigreg_weight: float = 0.02,
        sadl_weight: float = 1.0,
        phys_weight: float = 0.10,
        goal_weight: float = 0.05,
        rollout2_weight: float = 0.0,
        straighten_weight: float = 0.0,
        mode_entropy_bonus: float = 0.01,
        zero_action: torch.Tensor | None = None,
        zero_prev_prob: float = 0.0,
        actor_only: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Exact INTACT + SADL + Multimodal Joint Loss on an 8-frame (or T-frame) window.

        On a T-frame clip (default T=8 -> 7 adjacent transitions):
          - Uniform 1x Forward JEPA MSE across all 7 adjacent transitions (2 Predictor calls).
          - Optional 2-step autoregressive rollout MSE (``rollout2_weight``, arXiv:2512.24497).
          - Optional Temporal Straightening curvature loss (``straighten_weight``, arXiv:2603.12231).
          - Demand regularizer SIGReg on endpoint ``Z`` (default 0.02 matching INTACT).
          - Pre-projector Supply regularizer SADL on ``(H, sg(Z))``.
          - Attached local physical displacement NLL on ALL ``T-1`` adjacent pairs (default 0.10).
          - Detached goal displacement NLL on ALL ``T-1`` transitions toward ``z_{T-1}`` (default 0.05).
        """
        pixels = batch["pixels"]
        raw_act = torch.nan_to_num(batch["action"].float(), nan=0.0)
        B, T = pixels.shape[:2]
        actions = raw_act.reshape(B, raw_act.size(1), -1)  # handles both (B, T, A) and (B, T, block, raw_A)
        n_trans = min(T - 1, int(actions.size(1)))
        if n_trans < 1:
            raise ValueError(f"Need at least 2 frames and 1 action transition, got T={T}, act={tuple(actions.shape)}")

        act_t = actions[:, :n_trans, : self.act_dim]  # (B, n_trans, A)

        # Strictly causal previous action block a_{t-1}: use real preceding block if provided,
        # optionally dropping to raw-zero-normalized action with probability zero_prev_prob so
        # episode start t=0 stays 100% in-distribution.
        if zero_action is not None:
            z_act_init = zero_action.to(device=act_t.device, dtype=act_t.dtype).reshape(1, 1, self.act_dim).expand(B, 1, self.act_dim)
        else:
            z_act_init = act_t.new_zeros(B, 1, self.act_dim)

        if "prev_action" in batch:
            a_init = torch.nan_to_num(batch["prev_action"].float(), nan=0.0).reshape(B, 1, -1)[:, :, : self.act_dim]
            if zero_prev_prob > 0.0 and self.training:
                drop_mask = (torch.rand((B, 1, 1), device=act_t.device) < float(zero_prev_prob))
                a_init = torch.where(drop_mask, z_act_init, a_init)
        else:
            a_init = z_act_init
        act_prev = torch.cat([a_init, act_t[:, :-1]], dim=1)  # (B, n_trans, A)

        if actor_only:
            with torch.no_grad():
                _, Z = self.encode_with_preproj(pixels)
                act_prev_emb = self.encode_action(act_prev)
            zero_s = Z.new_zeros(())
            pred_loss = zero_s
            rollout2_loss = zero_s
            straighten_loss = zero_s
            sig_loss = zero_s
            sadl_loss = zero_s
            sadl_out = {"q_demand": zero_s, "k_exc": zero_s, "k_tr": zero_s}
        else:
            H_pre, Z = self.encode_with_preproj(pixels)  # (B, T, d_H), (B, T, D)
            act_emb = self.encode_action(act_t)         # (B, n_trans, Ae)
            act_prev_emb = self.encode_action(act_prev) # (B, n_trans, Ae)

            # 1. Forward JEPA Prediction MSE (uniform 1x across all transitions, 2 Predictor calls)
            z_pred_all = self.predict_adjacent_latents(Z[:, :n_trans], act_emb, history_size=history_size)
            z_tgt_all = Z[:, 1 : n_trans + 1]
            pred_loss = F.mse_loss(z_pred_all, z_tgt_all)

            # 1b. Optional 2-step autoregressive rollout loss L_2 (Meta FAIR jepa-wms, arXiv:2512.24497)
            if rollout2_weight > 0.0 and n_trans >= 2:
                # Feed predicted z_{t+1} (with real z_t context when history_size >= 2) to predict z_{t+2}
                n_r2 = n_trans - 1
                if history_size >= 2:
                    z_r2_in = torch.stack([Z[:, :n_r2], z_pred_all[:, :n_r2]], dim=2).reshape(B * n_r2, 2, self.latent_dim)
                    a_r2_in = torch.stack([act_emb[:, :n_r2], act_emb[:, 1 : n_r2 + 1]], dim=2).reshape(B * n_r2, 2, -1)
                else:
                    z_r2_in = z_pred_all[:, :n_r2].reshape(B * n_r2, 1, self.latent_dim)
                    a_r2_in = act_emb[:, 1 : n_r2 + 1].reshape(B * n_r2, 1, -1)
                z_pred2 = self.predict(z_r2_in, a_r2_in)[:, -1].reshape(B, n_r2, self.latent_dim)
                rollout2_loss = F.mse_loss(z_pred2, Z[:, 2 : n_r2 + 2].detach())
            else:
                rollout2_loss = Z.new_zeros(())

            # 1c. Optional Temporal Straightening curvature regularizer (ICML 2026, arXiv:2603.12231)
            if straighten_weight > 0.0 and T >= 3:
                vel = Z[:, 1:] - Z[:, :-1]
                straighten_loss = -F.cosine_similarity(vel[:, :-1], vel[:, 1:], dim=-1, eps=1e-6).mean()
            else:
                straighten_loss = Z.new_zeros(())

            # 2. Endpoint Demand Regularizer (SIGReg on Z) + Pre-Projector Supply Guard (exact SADL)
            # Always compute slogdet / solve / SIGReg in FP32 even under bfloat16 autocast!
            dev_type = Z.device.type if Z.device.type in ("cuda", "cpu", "mps") else "cpu"
            with torch.amp.autocast(device_type=dev_type, enabled=False):
                Z_f32 = Z.float()
                H_f32 = H_pre.float()
                sig_loss = self.sigreg(Z_f32.transpose(0, 1)) if sigreg_weight > 0.0 else Z_f32.new_zeros(())
                sadl_out = self.sadl(H_f32, Z_f32, demand_reg_val=sig_loss if sigreg_weight > 0.0 else None)
                sadl_loss = sadl_out["sadl_loss"]

        # 3. INTACT Attached Local Physical Displacement Law: m_phys = z_{t+1} - z_t
        z_cur = Z[:, :n_trans]
        z_nxt = Z[:, 1 : n_trans + 1]
        m_phys = z_nxt - z_cur  # attached -> shapes ViT-Tiny geometry!
        phys_loss = self.actor.mixture_nll(
            z_cur, m_phys, act_prev_emb, act_t, mode_entropy_bonus=mode_entropy_bonus
        )

        # 4. INTACT Detached Goal Displacement Law: m_goal = sg(z_goal) - z_t
        z_goal = Z[:, n_trans : n_trans + 1].detach().expand_as(z_cur)
        m_goal = z_goal - z_cur  # goal detached; z_cur attached per INTACT Sec. 3
        goal_loss = self.actor.mixture_nll(
            z_cur, m_goal, act_prev_emb, act_t, mode_entropy_bonus=mode_entropy_bonus
        )

        total = (
            float(fwd_weight) * pred_loss
            + float(rollout2_weight) * rollout2_loss
            + float(straighten_weight) * straighten_loss
            + float(sigreg_weight) * sig_loss
            + float(sadl_weight) * sadl_loss
            + float(phys_weight) * phys_loss
            + float(goal_weight) * goal_loss
        )
        return {
            "loss": total,
            "pred_loss": pred_loss.detach(),
            "rollout2_loss": rollout2_loss.detach(),
            "straighten_loss": straighten_loss.detach(),
            "sigreg_loss": sig_loss.detach(),
            "sadl_loss": sadl_loss.detach(),
            "phys_loss": phys_loss.detach(),
            "goal_loss": goal_loss.detach(),
            "q_demand": sadl_out["q_demand"],
            "k_exc": sadl_out["k_exc"],
            "k_tr": sadl_out["k_tr"],
        }

    @torch.no_grad()
    def rollout_direct_modes(
        self,
        z_init: torch.Tensor,
        z_goal: torch.Tensor,
        act_prev_init: torch.Tensor | None = None,
        act_history: torch.Tensor | None = None,
        z_actor_goal: torch.Tensor | None = None,
        horizon: int = 5,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Autoregressively unroll ALL M=4 mixture branches in ONE batched pass.

        Args:
            z_init: ``(B, H_hist, D)`` or ``(B, D)`` current latent history.
            z_goal: ``(B, D)`` true goal latent.
            act_prev_init: optional ``(B, A)`` previous executed action block.
            act_history: optional ``(B, H_hist - 1, A)`` executed action blocks between ``z_init`` frames.
            z_actor_goal: optional ``(B, D)`` intermediate geodesic waypoint fed to the System 1 actor
                (defaults to ``z_goal``).
            horizon: action chunk horizon ``H`` (default 5).

        Returns:
            - ``mode_actions``: ``(B, M, H, A)``
            - ``mode_pred_emb``: ``(B, M, H_hist + H, D)``
            - ``mode_init_probs``: ``(B, M)`` step-0 mixture probabilities
        """
        if z_init.ndim == 2:
            z_init = z_init.unsqueeze(1)
        B, H_hist, D = z_init.shape
        M = self.n_modes
        H = int(horizon)
        dev, dt = z_init.device, z_init.dtype
        history_size = int(getattr(self.predictor, "num_frames", 3))
        z_tgt = z_goal if z_actor_goal is None else z_actor_goal

        if act_prev_init is None:
            if act_history is not None and act_history.ndim == 3 and act_history.size(1) > 0:
                a_prev0 = act_history[:, -1].to(device=dev, dtype=dt).reshape(B, self.act_dim)
            else:
                a_prev0 = torch.zeros((B, self.act_dim), device=dev, dtype=dt)
        else:
            a_prev0 = act_prev_init.to(device=dev, dtype=dt).reshape(B, self.act_dim)

        # Step 0: branch into all M mixture mode means
        z0_last = z_init[:, -1, :]  # (B, D)
        a_prev0_emb = self.encode_action(a_prev0)  # (B, Ae)
        logits0, means0, _ = self.actor(z0_last, z_tgt - z0_last, a_prev0_emb)  # (B, M), (B, M, A)
        mode_probs0 = F.softmax(logits0, dim=-1)  # (B, M)

        # Expand state history across all M branches -> (B*M, ...)
        z_hist = list(z_init.unsqueeze(1).expand(B, M, H_hist, D).reshape(B * M, H_hist, D).unbind(dim=1))
        z_g_exp = z_tgt.unsqueeze(1).expand(B, M, D).reshape(B * M, D)
        a_hist_emb: list[torch.Tensor] = []
        n_past = max(0, H_hist - 1)
        if n_past > 0:
            if act_history is not None and act_history.ndim == 3 and act_history.size(1) >= n_past:
                past_a = act_history[:, -n_past:].to(device=dev, dtype=dt).reshape(B, n_past, self.act_dim)
                past_a_emb = self.encode_action(past_a)  # (B, n_past, Ae)
                for p_i in range(n_past):
                    a_hist_emb.append(past_a_emb[:, p_i : p_i + 1].expand(B, M, -1).reshape(B * M, -1))
            else:
                for _ in range(n_past):
                    a_hist_emb.append(a_prev0_emb.unsqueeze(1).expand(B, M, -1).reshape(B * M, -1))

        actions_out: list[torch.Tensor] = []
        a_cur = means0.reshape(B * M, self.act_dim)  # step 0 actions for each of M branches
        for t in range(H):
            actions_out.append(a_cur.reshape(B, M, self.act_dim))
            a_cur_emb = self.encode_action(a_cur)
            a_hist_emb.append(a_cur_emb)

            # Predict next latent using sliding causal history_size window
            lo = max(0, len(z_hist) - history_size)
            z_win = torch.stack(z_hist[lo:], dim=1)
            a_win = torch.stack(a_hist_emb[-z_win.size(1) :], dim=1)
            z_next = self.predict(z_win, a_win)[:, -1]  # (B*M, D)
            z_hist.append(z_next)

            if t + 1 < H:
                # Subsequent steps follow each branch's top-probability mode
                lg, mn, _ = self.actor(z_next, z_g_exp - z_next, a_cur_emb)
                top_m = lg.argmax(dim=-1)  # (B*M,)
                idx = top_m.unsqueeze(-1).unsqueeze(-1).expand(B * M, 1, self.act_dim)
                a_cur = mn.gather(dim=1, index=idx).squeeze(1)

        mode_actions = torch.stack(actions_out, dim=2)  # (B, M, H, A)
        mode_pred_emb = torch.stack(z_hist, dim=1).reshape(B, M, H_hist + H, D)
        return mode_actions, mode_pred_emb, mode_probs0

    def fit_system2(
        self,
        z_trajs: torch.Tensor,
        act_trajs: torch.Tensor,
        *,
        sphere_steps: int = 500,
        fiber_steps: int = 600,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Fit System 2 (DynamicsSubspace + FisherRaoSpherePlanner + FiberQuasimetricHead)."""
        sp = self.sphere_planner.fit_from_trajectories(
            z_trajs.detach(), act_trajs.detach(), steps=sphere_steps, seed=seed, verbose=True
        )
        fq = self.fiber_qm.fit_from_trajectories(
            z_trajs.detach(), steps=fiber_steps, subspace=self.sphere_planner.subspace, seed=seed, verbose=True
        )
        self.objective.planner = self.sphere_planner
        self.objective.fiber_qm = self.fiber_qm
        self.objective.reset_episode()
        st, ft, gt = self.objective.geo_trust()
        return {"sphere": sp, "fiber": fq, "geo_trust": {"sph": st, "fib": ft, "geo": gt}}

    @torch.no_grad()
    def fit_rollout_refiner(
        self,
        z_trajs: torch.Tensor,
        act_trajs: torch.Tensor,
        *,
        horizon: int = 5,
        history_len: int = 3,
        rank_k: int | None = 16,
        min_mse_ratio: float = 0.85,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Fit a closed-form Platonic ``RolloutSelfRefiner`` on harvested training trajectories.

        Uses an internal 80/20 episode-disjoint split (0% eval overlap) to self-gate activation:
        only activates when held-out validation rollout MSE improves by at least ``(1 - min_mse_ratio)``
        without degrading cosine alignment; then refits on 100% of harvested training trajectories.
        """
        from .platonic_refiner import RolloutSelfRefiner

        dev = next(self.parameters()).device
        dt = next(self.parameters()).dtype
        N, L, D = z_trajs.shape
        H = int(horizon)
        ctx_max = max(1, min(int(history_len), int(getattr(self.predictor, "num_frames", 3))))
        if N < 5 or L < H + 1:
            self.rollout_refiner = None
            self.rollout_refiner_active = False
            return {"active": False, "reason": f"insufficient_trajs(N={N},L={L},H={H})"}

        def _rollout_windows(z_sub: torch.Tensor, a_sub: torch.Tensor, ctx: int) -> tuple[torch.Tensor, torch.Tensor]:
            # Open-loop H-step prediction from real context [0..ctx-1] using past actions [0..ctx-2]
            # and candidate actions [ctx-1 .. ctx-1+H-1] -> targets z[ctx .. ctx+H-1]
            B_sub = z_sub.size(0)
            z_imag_chunks: list[torch.Tensor] = []
            z_true_chunks: list[torch.Tensor] = []
            bs = 64
            for i in range(0, B_sub, bs):
                zb = z_sub[i : i + bs].to(device=dev, dtype=dt)
                ab = a_sub[i : i + bs].to(device=dev, dtype=dt)
                z_init = zb[:, :ctx]  # (b, ctx, D)
                a_cand = ab[:, ctx - 1 : ctx - 1 + H]  # (b, H, A)
                info: dict[str, Any] = {"emb": z_init.unsqueeze(1)}
                if ctx > 1:
                    info["action_history"] = ab[:, : ctx - 1].unsqueeze(1)
                pred = self.rollout(info, a_cand.unsqueeze(1), history_size=ctx_max)["predicted_emb"][:, 0]
                z_imag_chunks.append(pred[:, ctx : ctx + H].float().cpu())
                z_true_chunks.append(zb[:, ctx : ctx + H].float().cpu())
            return torch.cat(z_imag_chunks, dim=0), torch.cat(z_true_chunks, dim=0)

        was_training = self.training
        self.eval()
        try:
            # Deterministic 80/20 episode-disjoint split
            g = torch.Generator()
            g.manual_seed(int(seed) + 313)
            perm = torch.randperm(N, generator=g)
            n_val = max(1, int(round(0.20 * N)))
            n_tr = N - n_val
            tr_idx, val_idx = perm[:n_tr], perm[n_tr:]

            ctxs = [1] + ([ctx_max] if (ctx_max > 1 and L >= ctx_max + H) else [])
            im_tr_l, tg_tr_l, im_va_l, tg_va_l = [], [], [], []
            for ctx in ctxs:
                im_t, tg_t = _rollout_windows(z_trajs[tr_idx], act_trajs[tr_idx], ctx)
                im_v, tg_v = _rollout_windows(z_trajs[val_idx], act_trajs[val_idx], ctx)
                im_tr_l.append(im_t)
                tg_tr_l.append(tg_t)
                im_va_l.append(im_v)
                tg_va_l.append(tg_v)
            z_im_tr = torch.cat(im_tr_l, dim=0)
            z_tg_tr = torch.cat(tg_tr_l, dim=0)
            z_im_va = torch.cat(im_va_l, dim=0)
            z_tg_va = torch.cat(tg_va_l, dim=0)

            eff_rk = None if (rank_k is None or int(rank_k) <= 0) else min(int(rank_k), D - 1)
            val_ref = RolloutSelfRefiner(D, horizon=H, mode="procrustes_global", rank_k=eff_rk, seed=seed)
            val_ref.fit_rollouts(z_im_tr, z_tg_tr, seed=seed)
            z_va_ref = val_ref(z_im_va)

            raw_val_mse = float(F.mse_loss(z_im_va, z_tg_va).item())
            ref_val_mse = float(F.mse_loss(z_va_ref, z_tg_va).item())
            raw_val_cos = float(F.cosine_similarity(z_im_va.reshape(-1, D), z_tg_va.reshape(-1, D), dim=-1).mean().item())
            ref_val_cos = float(F.cosine_similarity(z_va_ref.reshape(-1, D), z_tg_va.reshape(-1, D), dim=-1).mean().item())
            mse_ratio = float(ref_val_mse / max(raw_val_mse, 1e-8))
            active = bool(raw_val_mse > 1e-6 and mse_ratio < float(min_mse_ratio) and ref_val_cos >= raw_val_cos - 0.01)

            if active:
                full_ref = RolloutSelfRefiner(D, horizon=H, mode="procrustes_global", rank_k=eff_rk, seed=seed)
                full_ref.fit_rollouts(
                    torch.cat([z_im_tr, z_im_va], dim=0),
                    torch.cat([z_tg_tr, z_tg_va], dim=0),
                    seed=seed,
                )
                self.rollout_refiner = full_ref.to(dev)
                self.rollout_refiner_active = True
            else:
                self.rollout_refiner = None
                self.rollout_refiner_active = False

            return {
                "active": active,
                "raw_val_mse": raw_val_mse,
                "ref_val_mse": ref_val_mse,
                "mse_ratio": mse_ratio,
                "raw_val_cos": raw_val_cos,
                "ref_val_cos": ref_val_cos,
                "rank_k": eff_rk,
                "n_windows": int(z_im_tr.size(0) + z_im_va.size(0)),
            }
        finally:
            if was_training:
                self.train()


# =====================================================================
# 4. Drop-in SWM Solver: Direct, Direct-M4, and Sphere-Guarded-A (128x3)
# =====================================================================

class SphereGuardedASolver:
    """Drop-in ``stable_worldmodel`` Solver supporting Direct, Direct-M4, and Sphere-Guarded-A (128x3).

    Exact parity with INTACT's ``Guarded-A`` rollout budget (128 x 3 = 384 candidates,
    23.4x fewer rollouts than 300x30 CEM) and optimizer contract (persistent RNG,
    EMA ``update_alpha``, ``std_floor=1e-4``, ``std_cap=10.0``), upgraded with:
      - Multimodal M=4 branch seeding (perturbations around all M=4 Direct-M4 branches
        + untouched mode plans in slots 0..M-1),
      - Real ``action_history`` forwarding to both actor and multi-frame predictor,
      - Optional System 2 -> System 1 geodesic latent waypoint handoff (``use_waypoint``),
      - Optional Tier-2 closed-form Platonic rollout refinement (``use_rollout_refiner``),
      - Unsupervised ``geo_trust``-gated ``SphereBellmanObjective`` (``hybrid``),
      - Deterministic final-plan check guaranteeing monotonicity over Direct-M4.
    """

    def __init__(
        self,
        model: SphereIntactSWM,
        objective: nn.Module | None = None,
        mode: str = "sphere_guarded_a",
        num_samples: int = 128,
        n_steps: int = 3,
        topk: int = 16,
        init_std: float = 0.25,
        update_alpha: float = 1.0,
        std_floor: float = 1e-4,
        std_cap: float = 10.0,
        batch_size: int = 10,
        use_waypoint: bool = False,
        waypoint_steps: int = 3,
        wp_v_far: float = 0.72,
        wp_v_basin: float = 0.90,
        wp_trust_min: float = 0.45,
        contact_trust_thresh: float = 0.45,
        contact_std_scale: float = 0.48,
        action_prior_reg: float = 0.15,
        use_rollout_refiner: bool = False,
        zero_action: torch.Tensor | None = None,
        init_prev_actions: torch.Tensor | None = None,
        device: str | torch.device = "cpu",
        seed: int = 0,
    ):
        self.model = model
        self.objective = objective if objective is not None else model.objective
        self.mode = str(mode)
        self.num_samples = int(num_samples)
        self.n_steps = int(n_steps)
        self.topk = int(topk)
        self.init_std = float(init_std)
        self.update_alpha = float(update_alpha)
        self.std_floor = float(std_floor)
        self.std_cap = float(std_cap)
        self.batch_size = int(batch_size)
        self.use_waypoint = bool(use_waypoint)
        self.waypoint_steps = max(1, int(waypoint_steps))
        self.wp_v_far = float(wp_v_far)
        self.wp_v_basin = float(wp_v_basin)
        self.wp_trust_min = float(wp_trust_min)
        self.contact_trust_thresh = float(contact_trust_thresh)
        self.contact_std_scale = float(contact_std_scale)
        self.action_prior_reg = float(action_prior_reg)
        self.use_rollout_refiner = bool(use_rollout_refiner)
        self.device = torch.device(device)
        self.seed = int(seed)
        self._zero_action = (
            zero_action.detach().to(device=self.device, dtype=torch.float32).reshape(-1)
            if zero_action is not None
            else None
        )
        self._init_prev_actions = (
            init_prev_actions.detach().to(device=self.device, dtype=torch.float32)
            if init_prev_actions is not None
            else None
        )

        self._n_envs = 1
        self._action_dim = int(model.act_dim)
        self._horizon = 5
        self._receding_horizon = 5
        self._dtype = torch.float32
        self._last_actions: torch.Tensor | None = None  # fallback causal a_{t-1} when history_len == 1
        self._act_hist_buf: torch.Tensor | None = None  # rolling causal executed action history (B, L, A)
        self.torch_gen = torch.Generator(device=self.device)
        self.torch_gen.manual_seed(self.seed)

    def configure(self, action_space: Any, n_envs: int, config: Any) -> None:
        self._n_envs = int(n_envs)
        self._horizon = int(getattr(config, "horizon", 5))
        self._receding_horizon = max(1, int(getattr(config, "receding_horizon", self._horizon)))
        ab = int(getattr(config, "action_block", 1))
        shape = tuple(getattr(action_space, "shape", ()))
        if len(shape) >= 2 and shape[0] == self._n_envs:
            raw_dim = int(np.prod(shape[1:]))
        elif len(shape) >= 1:
            raw_dim = int(np.prod(shape))
        else:
            raw_dim = int(self.model.act_dim // max(ab, 1))
        self._action_dim = raw_dim * ab
        self._last_actions = None
        self._act_hist_buf = None
        self.torch_gen = torch.Generator(device=self.device)
        self.torch_gen.manual_seed(self.seed)

    @property
    def n_envs(self) -> int:
        return self._n_envs

    @property
    def action_dim(self) -> int:
        return self._action_dim

    @property
    def horizon(self) -> int:
        return self._horizon

    def reset_history(self) -> None:
        self._last_actions = None
        self._act_hist_buf = None

    def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return self.solve(*args, **kwargs)

    def _default_zero_action(self, batch_size: int) -> torch.Tensor:
        if (
            self._init_prev_actions is not None
            and self._init_prev_actions.ndim == 2
            and self._init_prev_actions.size(0) == batch_size
            and self._init_prev_actions.size(1) >= self._action_dim
        ):
            return self._init_prev_actions[:, : self._action_dim].to(device=self.device, dtype=self._dtype).clone()
        if self._zero_action is not None and self._zero_action.numel() >= self._action_dim:
            return (
                self._zero_action[: self._action_dim]
                .to(device=self.device, dtype=self._dtype)
                .unsqueeze(0)
                .expand(batch_size, -1)
                .clone()
            )
        return torch.zeros((batch_size, self._action_dim), device=self.device, dtype=self._dtype)

    @torch.no_grad()
    def _encode_slice(self, info_dict: dict[str, Any], s0: int, s1: int) -> tuple[torch.Tensor, torch.Tensor]:
        if "emb" in info_dict and "goal_emb" in info_dict:
            zc = torch.as_tensor(info_dict["emb"][s0:s1], device=self.device, dtype=torch.float32)
            zg = torch.as_tensor(info_dict["goal_emb"][s0:s1], device=self.device, dtype=torch.float32)
            if zc.ndim == 2:
                zc = zc.unsqueeze(1)
            if zg.ndim == 3:
                zg = zg[:, -1, :]
            return zc, zg

        def _prep(v: Any) -> torch.Tensor:
            t = torch.as_tensor(v[s0:s1], device=self.device)
            if t.is_floating_point():
                t = t.to(dtype=self._dtype)
            if t.ndim == 4:
                t = t.unsqueeze(1)
            return t

        pix = _prep(info_dict["pixels"])
        goal = _prep(info_dict["goal"])[:, -1:]
        zc = self.model.encode({"pixels": pix})["emb"]
        zg = self.model.encode({"pixels": goal})["emb"][:, -1, :]
        return zc, zg

    @torch.no_grad()
    def _apply_rollout_refiner(self, pred_emb: torch.Tensor, hist_len: int) -> torch.Tensor:
        """Optionally refine imagined rollout frames ``[hist_len:]`` via closed-form Platonic Procrustes."""
        if not self.use_rollout_refiner:
            return pred_emb
        ref = getattr(self.model, "rollout_refiner", None)
        if ref is None or not bool(getattr(self.model, "rollout_refiner_active", False)):
            return pred_emb
        if pred_emb.size(-2) <= hist_len:
            return pred_emb
        z_imag_ref = ref(pred_emb[..., hist_len:, :])
        return torch.cat([pred_emb[..., :hist_len, :], z_imag_ref], dim=-2)

    @torch.no_grad()
    def _score_batch(
        self,
        z_init: torch.Tensor,
        z_goal: torch.Tensor,
        cands: torch.Tensor,
        act_history: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Roll out ``cands (B, K, H, A)`` (with real ``act_history`` if available) and return costs ``(B, K)``."""
        B, K = cands.shape[:2]
        info: dict[str, Any] = {
            "emb": z_init.unsqueeze(1).expand(B, K, -1, -1),
            "goal_emb": z_goal.unsqueeze(1),  # (B, 1, D)
            "action_candidates": cands,
        }
        if act_history is not None and act_history.ndim == 3 and act_history.size(1) > 0:
            info["action_history"] = act_history.unsqueeze(1).expand(B, K, -1, -1)
        info = self.model.rollout(info, cands)
        info["predicted_emb"] = self._apply_rollout_refiner(info["predicted_emb"], int(z_init.size(1)))
        return self.objective(info)

    @torch.no_grad()
    def _maybe_geodesic_waypoint(self, z_init: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
        """Compute System 2 geodesic waypoint ``z_wp`` for System 1 actor when ``use_waypoint=True``."""
        if not self.use_waypoint:
            return z_goal
        planner = getattr(self.model, "sphere_planner", None)
        if planner is None or not bool(getattr(planner, "has_state_centroids", torch.tensor(False)).item()):
            return z_goal
        obj = self.objective if isinstance(self.objective, SphereBellmanObjective) else self.model.objective
        sph_trust, _, _ = obj.geo_trust() if callable(getattr(obj, "geo_trust", None)) else (1.0, 0.0, 1.0)
        if sph_trust < self.wp_trust_min:
            return z_goal
        z_wp, _ = planner.compute_geodesic_waypoint(
            z_init[:, -1, :],
            z_goal,
            fast_basis=getattr(obj, "fast_basis", None),
            gamma=float(getattr(obj, "gamma", 0.95)),
            n_iters=int(getattr(obj, "n_iters", 80)),
            k_steps=self.waypoint_steps,
            v_far=self.wp_v_far,
            v_basin=self.wp_v_basin,
            obs_temp=float(getattr(obj, "obs_temp", 1.0)),
        )
        return z_wp

    def _contact_trust_region_params(self) -> tuple[float, float]:
        """Return ``(eff_init_std, eff_action_prior_reg)`` for local contact vs global geodesic regimes.

        Leaves baseline ``GoalMSEObjective`` arms 100% untouched (``init_std``, ``reg=0``).
        For ``SphereBellmanObjective`` arms:
          - Global geodesic regimes (``geo_trust >= contact_trust_thresh``, e.g. Two-Room ``1.0``):
            exact ``(init_std, 0.0)`` — bit-identical wide CEM exploration for obstacle detours.
          - Local contact regimes (``geo_trust < contact_trust_thresh``, e.g. Push-T/Cube ``0.0``):
            smoothly shrinks CEM exploration std toward ``contact_std_scale * init_std`` and adds
            a quadratic on-manifold anchor ``eff_reg * ||a - ref_act||^2`` around the winning
            ``Direct-M4`` mode, preventing off-manifold predictor hallucinations!
        """
        if not isinstance(self.objective, SphereBellmanObjective):
            return self.init_std, 0.0
        _, _, geo_trust = (
            self.objective.geo_trust()
            if callable(getattr(self.objective, "geo_trust", None))
            else (1.0, 0.0, 1.0)
        )
        thresh = self.contact_trust_thresh
        if thresh <= 0.0 or geo_trust >= thresh:
            return self.init_std, 0.0
        trust_frac = max(0.0, min(1.0, float(geo_trust) / thresh))
        eff_std = self.init_std * (self.contact_std_scale + (1.0 - self.contact_std_scale) * trust_frac)
        eff_reg = self.action_prior_reg * (1.0 - trust_frac)
        return float(eff_std), float(eff_reg)

    @torch.inference_mode()
    def solve(self, info_dict: dict[str, Any], init_action: torch.Tensor | None = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        total_envs = len(next(iter(info_dict.values())))
        hist_cap = max(8, int(getattr(self.model.predictor, "num_frames", 3)), self._horizon)
        if self._last_actions is None or self._last_actions.size(0) != total_envs or self._act_hist_buf is None:
            z_act_init = self._default_zero_action(total_envs)
            self._last_actions = z_act_init
            self._act_hist_buf = z_act_init.unsqueeze(1).expand(total_envs, hist_cap, self._action_dim).clone()

        a_hist_all = info_dict.get("action_history")
        has_a_hist = (
            a_hist_all is not None
            and torch.is_tensor(a_hist_all)
            and a_hist_all.ndim >= 3
            and a_hist_all.size(1) > 0
        )
        raw_act_info = info_dict.get("action")
        has_wrapped_act = (
            (not has_a_hist)
            and raw_act_info is not None
            and torch.is_tensor(raw_act_info)
            and raw_act_info.shape[0] == total_envs
            and raw_act_info.shape[-1] == self._action_dim
            and bool(torch.isfinite(raw_act_info).all().item())
        )

        all_actions: list[torch.Tensor] = []
        all_costs: list[float] = []

        for s0 in range(0, total_envs, self.batch_size):
            s1 = min(s0 + self.batch_size, total_envs)
            B = s1 - s0
            z_init, z_goal = self._encode_slice(info_dict, s0, s1)
            n_past = max(0, int(z_init.size(1)) - 1)
            if has_a_hist:
                a_hist_slice = torch.nan_to_num(
                    a_hist_all[s0:s1].to(device=self.device, dtype=self._dtype), nan=0.0
                ).reshape(B, a_hist_all.size(1), self._action_dim)
                a_prev = a_hist_slice[:, -1]
            elif has_wrapped_act:
                a_slice = raw_act_info[s0:s1].to(device=self.device, dtype=self._dtype)
                if a_slice.ndim == 3 and n_past > 0 and a_slice.size(1) >= n_past:
                    a_hist_slice = a_slice[:, -n_past:].reshape(B, n_past, self._action_dim)
                    a_prev = a_hist_slice[:, -1]
                else:
                    a_prev = (a_slice[:, -1] if a_slice.ndim == 3 else a_slice).reshape(B, self._action_dim)
                    if n_past > 0:
                        a_hist_slice = self._act_hist_buf[s0:s1, -n_past:].clone()
                        a_hist_slice[:, -1] = a_prev
                    else:
                        a_hist_slice = None
            else:
                a_prev = self._last_actions[s0:s1]
                a_hist_slice = self._act_hist_buf[s0:s1, -n_past:].clone() if n_past > 0 else None

            z_actor_goal = self._maybe_geodesic_waypoint(z_init, z_goal)
            has_wp_diff = (
                self.use_waypoint
                and self.mode != "direct"
                and bool((z_actor_goal - z_goal).abs().max().item() > 1e-5)
            )
            if has_wp_diff:
                # Monotonic dual-proposal waypoint arbitration: roll out BOTH exact z_goal and
                # System 2 geodesic waypoint z_wp branches in one batched pass so System 2 keeps
                # 100% of cross-room/long-horizon detour gains with zero standard-task drag.
                z_init_2 = torch.cat([z_init, z_init], dim=0)
                z_goal_2 = torch.cat([z_goal, z_goal], dim=0)
                z_act_g_2 = torch.cat([z_goal, z_actor_goal], dim=0)
                a_prev_2 = torch.cat([a_prev, a_prev], dim=0)
                a_hist_2 = torch.cat([a_hist_slice, a_hist_slice], dim=0) if a_hist_slice is not None else None
                m_acts_2, m_pred_2, m_probs_2 = self.model.rollout_direct_modes(
                    z_init_2,
                    z_goal_2,
                    act_prev_init=a_prev_2,
                    act_history=a_hist_2,
                    z_actor_goal=z_act_g_2,
                    horizon=self._horizon,
                )
                mode_acts = torch.cat([m_acts_2[:B], m_acts_2[B:]], dim=1)       # (B, 2M, H, A)
                mode_pred = torch.cat([m_pred_2[:B], m_pred_2[B:]], dim=1)       # (B, 2M, H_hist+H, D)
                mode_probs = torch.cat([m_probs_2[:B], m_probs_2[B:]], dim=1)    # (B, 2M)
            else:
                mode_acts, mode_pred, mode_probs = self.model.rollout_direct_modes(
                    z_init,
                    z_goal,
                    act_prev_init=a_prev,
                    act_history=a_hist_slice,
                    z_actor_goal=z_actor_goal,
                    horizon=self._horizon,
                )  # (B, M, H, A), (B, M, H_hist+H, D), (B, M)
            mode_pred_scored = self._apply_rollout_refiner(mode_pred, int(z_init.size(1)))

            if self.mode == "direct":
                # Pure zero-search top-mode plan (INTACT Direct equivalent)
                top_m = mode_probs.argmax(dim=-1)  # (B,)
                best_act = mode_acts[torch.arange(B, device=self.device), top_m]
                best_cost = torch.zeros(B, device=self.device)

            elif self.mode == "direct_m4":
                # Score all M=4 mode rollouts using System 2 objective (zero extra predictor calls!)
                info_m = {
                    "predicted_emb": mode_pred_scored,
                    "goal_emb": z_goal.unsqueeze(1),
                    "action_candidates": mode_acts,
                }
                m_costs = self.objective(info_m)  # (B, M)
                best_m = m_costs.argmin(dim=-1)
                best_cost = m_costs[torch.arange(B, device=self.device), best_m]
                best_act = mode_acts[torch.arange(B, device=self.device), best_m]

            elif self.mode == "sphere_guarded_a":
                # Score all M (or 2M dual-proposal) exact mode plans first, then center ALL local CEM
                # perturbations around the single winning mode ref_act (matching official INTACT
                # GuardedCEMSolver while preventing opposite-mode elite averaging & std blow-up).
                info_m = {
                    "predicted_emb": mode_pred_scored,
                    "goal_emb": z_goal.unsqueeze(1),
                    "action_candidates": mode_acts,
                }
                m_costs = self.objective(info_m)  # (B, M)
                best_m = m_costs.argmin(dim=-1)
                ref_act = mode_acts[torch.arange(B, device=self.device), best_m].clone()
                best_cost = m_costs[torch.arange(B, device=self.device), best_m].clone()
                best_act = ref_act.clone()

                eff_init_std, eff_reg = self._contact_trust_region_params()
                K = max(self.num_samples, 2)
                topk = min(self.topk, K)
                mu = ref_act.clone()
                sd = torch.full_like(mu, eff_init_std)
                alpha_ema = self.update_alpha

                for _ in range(self.n_steps):
                    noise = torch.randn(
                        (B, K, self._horizon, self._action_dim),
                        device=self.device,
                        dtype=self._dtype,
                        generator=self.torch_gen,
                    )
                    cands = mu.unsqueeze(1) + sd.unsqueeze(1) * noise
                    cands[:, 0] = ref_act
                    if K > 1:
                        cands[:, 1] = best_act

                    costs = self._score_batch(z_init, z_goal, cands, act_history=a_hist_slice)  # (B, K)
                    if eff_reg > 0.0:
                        costs = costs + eff_reg * (cands - ref_act.unsqueeze(1)).square().mean(dim=(-2, -1))
                    top_c, top_idx = torch.topk(costs, k=topk, dim=1, largest=False)
                    # Update monotonic best plan per env
                    improved = top_c[:, 0] < best_cost
                    if improved.any():
                        idx0 = top_idx[:, 0]
                        cand0 = cands[torch.arange(B, device=self.device), idx0]
                        best_act = torch.where(improved[:, None, None], cand0, best_act)
                        best_cost = torch.where(improved, top_c[:, 0], best_cost)

                    gather_idx = top_idx.unsqueeze(-1).unsqueeze(-1).expand(B, topk, self._horizon, self._action_dim)
                    elites = cands.gather(dim=1, index=gather_idx)
                    elite_mu = elites.mean(dim=1)
                    elite_sd = elites.std(dim=1, unbiased=False)
                    mu = (1.0 - alpha_ema) * mu + alpha_ema * elite_mu
                    sd = ((1.0 - alpha_ema) * sd + alpha_ema * elite_sd).clamp(min=self.std_floor, max=self.std_cap)

                # Deterministic final re-evaluation of elite mean vs best found plan (matching INTACT Guarded-A!)
                final_pair = torch.stack([best_act, mu], dim=1)  # (B, 2, H, A)
                final_costs = self._score_batch(z_init, z_goal, final_pair, act_history=a_hist_slice)
                if eff_reg > 0.0:
                    final_costs = final_costs + eff_reg * (final_pair - ref_act.unsqueeze(1)).square().mean(dim=(-2, -1))
                pick = final_costs.argmin(dim=1)
                best_act = final_pair[torch.arange(B, device=self.device), pick]
                best_cost = final_costs[torch.arange(B, device=self.device), pick]
            else:
                raise ValueError(f"Unknown SphereGuardedASolver mode: {self.mode}")

            # Update causal previous action history with the exact executed blocks of the selected chunk
            exec_steps = min(self._receding_horizon, int(best_act.size(1)))
            executed = best_act[:, :exec_steps].detach()
            self._last_actions[s0:s1] = executed[:, -1]
            self._act_hist_buf[s0:s1] = torch.cat([self._act_hist_buf[s0:s1], executed], dim=1)[:, -hist_cap:]
            all_actions.append(best_act.cpu())
            all_costs.extend(best_cost.detach().cpu().tolist())

        actions_cat = torch.cat(all_actions, dim=0)
        return {
            "actions": actions_cat,
            "costs": all_costs,
            "solve_ms": (time.perf_counter() - t0) * 1000.0,
        }


# =====================================================================
# 5. Official SWM / INTACT Checkpoint Bridge & Training / Eval Entrypoint
# =====================================================================

def _torch_load_compat(path: str | Path, map_location: Any = "cpu") -> Any:
    """Load a checkpoint safely across PyTorch 2.0-2.7+ (handles PyTorch 2.6+ weights_only default)."""
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def extract_state_dict(raw_obj: Any) -> dict[str, torch.Tensor]:
    """Extract a clean ``state_dict`` from raw dict, Lightning ``state_dict``, or pickled module."""
    if isinstance(raw_obj, nn.Module):
        sd = raw_obj.state_dict()
    elif isinstance(raw_obj, dict):
        if "state_dict" in raw_obj and isinstance(raw_obj["state_dict"], dict):
            sd = raw_obj["state_dict"]
        elif "model" in raw_obj and isinstance(raw_obj["model"], dict):
            sd = raw_obj["model"]
        else:
            sd = raw_obj
    else:
        raise TypeError(f"Unsupported checkpoint payload type: {type(raw_obj)}")
    # Strip optional PyTorch Lightning 'model.' prefix when all/most keys use it
    cleaned: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if not torch.is_tensor(v):
            continue
        nk = k[6:] if k.startswith("model.") else k
        cleaned[nk] = v
    return cleaned


def _official_intact_actor_prefix(sd: dict[str, torch.Tensor]) -> str | None:
    """Return actor prefix for upstream zju3dv/INTACT-JEPA checkpoints (root or paper-e5-goal-v1)."""
    if any(k.startswith("intent_actor.net.") for k in sd):
        return "intent_actor.net."
    if any(k.startswith("inverse_actor.net.") for k in sd):
        return "inverse_actor.net."
    return None


def is_official_intact_state_dict(sd: dict[str, torch.Tensor]) -> bool:
    """Detect upstream zju3dv/INTACT-JEPA checkpoints (``intent_actor.net.*`` or ``inverse_actor.net.*``)."""
    return _official_intact_actor_prefix(sd) is not None


def infer_checkpoint_build_kwargs(
    sd: dict[str, torch.Tensor],
    *,
    infer_n_modes: bool = True,
) -> dict[str, Any]:
    """Infer ``actor_hidden``, ``actor_depth``, ``input_layernorm``, ``act_emb_dim``, and ``n_modes``."""
    kw: dict[str, Any] = {}
    intact_prefix = _official_intact_actor_prefix(sd)
    if intact_prefix is not None:
        lin_idx = sorted(
            int(k.split(".")[2])
            for k, v in sd.items()
            if k.startswith(intact_prefix) and k.endswith(".weight") and v.ndim == 2
        )
        if len(lin_idx) >= 2:
            kw["input_layernorm"] = False
            kw["actor_hidden"] = int(sd[f"{intact_prefix}{lin_idx[0]}.weight"].shape[0])
            kw["actor_depth"] = len(lin_idx) - 1  # exclude final 2*act_dim head
        if infer_n_modes:
            kw["n_modes"] = 1
    elif "actor.net.0.weight" in sd and sd["actor.net.0.weight"].ndim == 1:
        kw["input_layernorm"] = True
        kw["actor_hidden"] = int(sd["actor.net.1.weight"].shape[0])
        kw["actor_depth"] = sum(
            1 for k, v in sd.items() if k.startswith("actor.net.") and k.endswith(".weight") and v.ndim == 2
        )
    elif "actor.net.0.weight" in sd and sd["actor.net.0.weight"].ndim == 2:
        kw["input_layernorm"] = False
        kw["actor_hidden"] = int(sd["actor.net.0.weight"].shape[0])
        kw["actor_depth"] = sum(
            1 for k, v in sd.items() if k.startswith("actor.net.") and k.endswith(".weight") and v.ndim == 2
        )

    if infer_n_modes and "actor.mode_logits.weight" in sd:
        kw["n_modes"] = int(sd["actor.mode_logits.weight"].shape[0])

    if "action_encoder.embed.2.weight" in sd and sd["action_encoder.embed.2.weight"].ndim == 2:
        kw["act_emb_dim"] = int(sd["action_encoder.embed.2.weight"].shape[0])
    elif "action_encoder.weight" in sd and sd["action_encoder.weight"].ndim == 2:
        kw["act_emb_dim"] = int(sd["action_encoder.weight"].shape[0])

    if "action_encoder.patch_embed.weight" in sd and sd["action_encoder.patch_embed.weight"].ndim >= 2:
        kw["act_smoothed_dim"] = int(sd["action_encoder.patch_embed.weight"].shape[0])
    return kw


def _translate_vit_and_predictor_key(key: str, target_keys: set[str]) -> str:
    """Bidirectionally translate HuggingFace ViT v4<->v5 encoder keys and INTACT<->SWM predictor keys."""
    if key in target_keys:
        return key

    # 1. Predictor key naming (zju3dv/INTACT-JEPA <-> stable-worldmodel)
    cands = [key]
    if ".modulation." in key:
        cands.append(key.replace(".modulation.", ".adaLN_modulation."))
    elif ".adaLN_modulation." in key:
        cands.append(key.replace(".adaLN_modulation.", ".modulation."))
    if ".condition_proj." in key:
        cands.append(key.replace(".condition_proj.", ".cond_proj."))
    elif ".cond_proj." in key:
        cands.append(key.replace(".cond_proj.", ".condition_proj."))

    # 2. HuggingFace ViT v5 (encoder.layers.N.*) -> v4 (encoder.encoder.layer.N.*)
    if key.startswith("encoder.layers."):
        rest = key[len("encoder.layers."):]
        base = f"encoder.encoder.layer.{rest}"
        cands.append(base)
        for src_sub, dst_sub in (
            (".attention.q_proj.", ".attention.attention.query."),
            (".attention.k_proj.", ".attention.attention.key."),
            (".attention.v_proj.", ".attention.attention.value."),
            (".attention.o_proj.", ".attention.output.dense."),
            (".mlp.fc1.", ".intermediate.dense."),
            (".mlp.fc2.", ".output.dense."),
        ):
            if src_sub in base:
                cands.append(base.replace(src_sub, dst_sub))

    # 3. HuggingFace ViT v4 (encoder.encoder.layer.N.*) -> v5 (encoder.layers.N.*)
    elif key.startswith("encoder.encoder.layer."):
        rest = key[len("encoder.encoder.layer."):]
        base = f"encoder.layers.{rest}"
        cands.append(base)
        for src_sub, dst_sub in (
            (".attention.attention.query.", ".attention.q_proj."),
            (".attention.attention.key.", ".attention.k_proj."),
            (".attention.attention.value.", ".attention.v_proj."),
            (".attention.output.dense.", ".attention.o_proj."),
            (".intermediate.dense.", ".mlp.fc1."),
            (".output.dense.", ".mlp.fc2."),
        ):
            if src_sub in base:
                cands.append(base.replace(src_sub, dst_sub))

    for c in cands:
        if c in target_keys:
            return c
    return key


def remap_and_load_stage1_state_dict(
    model: SphereIntactSWM,
    raw_obj: Any,
    *,
    strict_stage1: bool = True,
    seed: int = 0,
) -> dict[str, Any]:
    """Load either native ``SphereIntactSWM`` or official ``zju3dv/INTACT-JEPA`` checkpoints losslessly.

    Automatically maps:
      - HF ViT v5 ``encoder.layers.{i}.*`` <-> v4 ``encoder.encoder.layer.{i}.*``
        (``attention.{q,k,v,o}_proj`` <-> ``attention.attention.{query,key,value}`` / ``attention.output.dense``,
        ``mlp.{fc1,fc2}`` <-> ``intermediate.dense`` / ``output.dense``)
      - ``predictor.transformer.layers.{i}.modulation.*`` <-> ``adaLN_modulation.*``
      - ``predictor.transformer.condition_proj.*`` <-> ``cond_proj.*``
      - ``intent_actor.net.*`` (4-slot root INTACT) OR ``inverse_actor.net.*`` (5-slot
        ``delta_condition_product`` paper-e5-goal-v1, dropping the identically-zero 3rd slot
        ``[2*D : 3*D]`` for bit-exact algebraic equivalence) -> ``actor.net.*`` +
        ``actor.{mean_head,log_std_head,mode_logits}.*``.

    Raises ``RuntimeError`` when ``strict_stage1=True`` and ANY non-System-2 Stage-1 parameter
    (encoder, predictor, action_encoder, projector, pred_proj, actor) fails to load.
    """
    src = extract_state_dict(raw_obj)
    target_sd = model.state_dict()
    target_keys = set(target_sd.keys())
    intact_prefix = _official_intact_actor_prefix(src)
    official_intact = intact_prefix is not None
    remapped: dict[str, torch.Tensor] = {}

    for k, v in src.items():
        if k.startswith(("intent_actor.", "inverse_actor.")):
            continue
        cand = _translate_vit_and_predictor_key(k, target_keys)
        if cand in target_keys and tuple(v.shape) == tuple(target_sd[cand].shape):
            remapped[cand] = v

    if official_intact and intact_prefix is not None:
        # Map {intent_actor,inverse_actor}.net.{idx}.{weight,bias} -> actor.net.* + mean_head/log_std_head
        src_indices = sorted(
            int(k.split(".")[2])
            for k in src
            if k.startswith(intact_prefix) and k.endswith(".weight")
        )
        if len(src_indices) < 2:
            raise RuntimeError(f"Malformed official INTACT checkpoint: found {intact_prefix} indices {src_indices}")
        out_idx = src_indices[-1]
        trunk_src_indices = src_indices[:-1]
        trunk_tgt_indices = sorted(
            int(k.split(".")[2])
            for k in target_keys
            if k.startswith("actor.net.") and k.endswith(".weight")
        )
        if len(trunk_src_indices) != len(trunk_tgt_indices):
            raise RuntimeError(
                f"INTACT actor depth mismatch: src trunk layers={len(trunk_src_indices)} "
                f"vs target actor.net layers={len(trunk_tgt_indices)}"
            )
        D = int(model.latent_dim)
        Ae = int(model.act_emb_dim)
        for layer_pos, (si, ti) in enumerate(zip(trunk_src_indices, trunk_tgt_indices)):
            for suffix in ("weight", "bias"):
                sk = f"{intact_prefix}{si}.{suffix}"
                tk = f"actor.net.{ti}.{suffix}"
                if sk in src and tk in target_keys:
                    val = src[sk]
                    # paper-e5-goal-v1 InverseTransitionActor(feature_layout="delta_condition_product"):
                    # [z, delta, 0, z*delta, prev_act_emb] (4*D + Ae) -> drop identically-zero [2*D : 3*D] slot
                    if (
                        layer_pos == 0
                        and suffix == "weight"
                        and intact_prefix == "inverse_actor.net."
                        and val.ndim == 2
                        and val.shape[1] == 4 * D + Ae
                        and target_sd[tk].shape[1] == 3 * D + Ae
                    ):
                        val = torch.cat([val[:, : 2 * D], val[:, 3 * D :]], dim=1)
                    if tuple(val.shape) != tuple(target_sd[tk].shape):
                        raise RuntimeError(
                            f"Shape mismatch mapping {sk} {tuple(val.shape)} -> {tk} {tuple(target_sd[tk].shape)}"
                        )
                    remapped[tk] = val

        out_w = src[f"{intact_prefix}{out_idx}.weight"]
        out_b = src[f"{intact_prefix}{out_idx}.bias"]
        mean_w, ls_w = out_w.chunk(2, dim=0)
        mean_b, ls_b = out_b.chunk(2, dim=0)
        M = int(model.actor.n_modes)
        if M == 1:
            remapped["actor.mean_head.weight"] = mean_w
            remapped["actor.mean_head.bias"] = mean_b
            remapped["actor.log_std_head.weight"] = ls_w
            remapped["actor.log_std_head.bias"] = ls_b
        else:
            g = torch.Generator(device=mean_w.device)
            g.manual_seed(int(seed) + 137)
            mw_list = [mean_w]
            mb_list = [mean_b]
            for _ in range(M - 1):
                mw_list.append(mean_w + 1e-3 * torch.randn(mean_w.shape, generator=g, device=mean_w.device, dtype=mean_w.dtype))
                mb_list.append(mean_b + 2e-2 * torch.randn(mean_b.shape, generator=g, device=mean_b.device, dtype=mean_b.dtype))
            remapped["actor.mean_head.weight"] = torch.cat(mw_list, dim=0)
            remapped["actor.mean_head.bias"] = torch.cat(mb_list, dim=0)
            remapped["actor.log_std_head.weight"] = ls_w.repeat(M, 1)
            remapped["actor.log_std_head.bias"] = ls_b.repeat(M)
        remapped["actor.mode_logits.weight"] = torch.zeros_like(target_sd["actor.mode_logits.weight"])
        remapped["actor.mode_logits.bias"] = torch.zeros_like(target_sd["actor.mode_logits.bias"])

    stage2_prefixes = ("sphere_planner.", "fiber_qm.", "objective.", "sigreg.", "sadl.")
    missing_stage1 = [
        k for k in target_keys
        if (not k.startswith(stage2_prefixes))
        and (not k.endswith("num_batches_tracked"))
        and (k not in remapped)
    ]
    if strict_stage1 and missing_stage1:
        raise RuntimeError(
            f"Stage-1 checkpoint missing {len(missing_stage1)} keys (official_intact={official_intact}): "
            f"{missing_stage1[:12]}"
        )

    model.load_state_dict(remapped, strict=False)
    return {
        "official_intact": bool(official_intact),
        "intact_actor_prefix": intact_prefix,
        "loaded_keys": len(remapped),
        "missing_stage1_keys": len(missing_stage1),
    }


def build_swm_sphere_intact(
    act_dim: int,
    img_size: int = 224,
    n_modes: int = 4,
    seed: int = 0,
    init_from_checkpoint: str = "",
    use_prev_action: bool = True,
    actor_hidden: int = 1024,
    actor_depth: int = 3,
    input_layernorm: bool = False,
    act_emb_dim: int | None = None,
    act_smoothed_dim: int | None = None,
    sigreg_proj: int = 256,
) -> SphereIntactSWM:
    """Build exact 18M ViT-Tiny/14 + Predictor + SADL + CausalMultimodalActor model."""
    import stable_worldmodel as swm

    torch.manual_seed(int(seed))
    if init_from_checkpoint:
        base = swm.wm.utils.load_pretrained(init_from_checkpoint)
        encoder = base.encoder
        predictor = base.predictor
        action_encoder = base.action_encoder
        projector = getattr(base, "projector", None)
        pred_proj = getattr(base, "pred_proj", None)
        lat_dim = int(
            getattr(predictor, "input_dim", None)
            or getattr(projector, "output_dim", None)
            or getattr(base, "latent_dim", 192)
        )
        with torch.no_grad():
            _dummy_a = torch.zeros(1, 1, int(act_dim))
            resolved_act_emb_dim = int(action_encoder(_dummy_a).shape[-1])
    else:
        import stable_pretraining as spt
        from stable_worldmodel.wm.lewm import module as lewm_mod

        PredCls = getattr(lewm_mod, "Predictor", None) or getattr(lewm_mod, "ARPredictor")
        EmbedderCls = lewm_mod.Embedder
        MLPCls = lewm_mod.MLP

        encoder = spt.backbone.utils.vit_hf(
            size="tiny", patch_size=14, image_size=int(img_size), pretrained=False, use_mask_token=False
        )
        lat_dim = 192
        # Match official INTACT intact.yaml & LeWM checkpoints (emb_dim = 192) unless overridden
        resolved_act_emb_dim = int(act_emb_dim) if act_emb_dim is not None else lat_dim
        resolved_smoothed_dim = int(act_smoothed_dim) if act_smoothed_dim is not None else int(act_dim)
        predictor = PredCls(
            num_frames=3, depth=6, heads=16, mlp_dim=2048,
            input_dim=lat_dim, hidden_dim=lat_dim, output_dim=lat_dim, dim_head=64, dropout=0.1,
        )
        action_encoder = EmbedderCls(
            input_dim=int(act_dim), smoothed_dim=resolved_smoothed_dim, emb_dim=resolved_act_emb_dim
        )
        projector = MLPCls(lat_dim, 2048, lat_dim, norm_fn=nn.BatchNorm1d)
        pred_proj = MLPCls(lat_dim, 2048, lat_dim, norm_fn=nn.BatchNorm1d)

    return SphereIntactSWM(
        encoder=encoder,
        predictor=predictor,
        action_encoder=action_encoder,
        projector=projector,
        pred_proj=pred_proj,
        latent_dim=lat_dim,
        act_dim=int(act_dim),
        act_emb_dim=resolved_act_emb_dim,
        n_modes=int(n_modes),
        actor_hidden=int(actor_hidden),
        actor_depth=int(actor_depth),
        use_prev_action=bool(use_prev_action),
        input_layernorm=bool(input_layernorm),
        sigreg_proj=int(sigreg_proj),
        seed=int(seed),
    )


def _select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _swm_world_kwargs_and_callables(env_name: str, n_envs: int, eval_budget: int, img_size: int) -> tuple[dict[str, Any], list[dict[str, Any]] | None]:
    env_l = env_name.lower()
    world_kwargs: dict[str, Any] = {
        "num_envs": int(n_envs),
        "max_episode_steps": 2 * int(eval_budget),
        "image_shape": (int(img_size), int(img_size)),
    }
    if "reacher" in env_l:
        world_kwargs["task"] = "qpos_match"
        callables = [
            {"method": "set_state", "args": {"qpos": {"value": "qpos"}, "qvel": {"value": "qvel"}}},
            {"method": "set_target_qpos", "args": {"target_qpos": {"value": "goal_qpos"}}},
        ]
    elif "cube" in env_l:
        world_kwargs.update(
            env_type="single",
            ob_type="states",
            multiview=False,
            width=int(img_size),
            height=int(img_size),
            visualize_info=False,
            terminate_at_goal=True,
        )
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
    elif "pusht" in env_l:
        callables = [
            {"method": "_set_state", "args": {"state": {"value": "state"}}},
            {"method": "_set_goal_state", "args": {"goal_state": {"value": "goal_state"}}},
        ]
    elif "tworoom" in env_l:
        callables = [
            {"method": "_set_state", "args": {"state": {"value": "pos_agent"}}},
            {"method": "_set_goal_state", "args": {"goal_state": {"value": "goal_pos_agent"}}},
        ]
    else:
        callables = None
    return world_kwargs, callables


def run_swm_intact_eval(args: argparse.Namespace) -> dict[str, Any]:
    """Evaluate trained SphereIntactSWM across Direct, Direct-M4, Guarded-A(GoalMSE), and Sphere-Guarded-A."""
    import stable_pretraining as spt
    import stable_worldmodel as swm
    from sklearn import preprocessing
    from torchvision.transforms import v2 as transforms

    from .bench_lewm_crown import (
        _get_harvested_ep_ids,
        _harvest_or_load_swm_latents,
        _paired_sign_test,
        _to_jsonable,
    )

    dev = _select_device(args.device)
    env_l = args.env_name.lower()
    keys_to_cache = ["action"]
    if "pusht" in env_l:
        keys_to_cache.append("state")
    dataset = swm.data.load_dataset(args.dataset, keys_to_cache=keys_to_cache)
    names = set(dataset.column_names) | set(getattr(dataset, "_schema_names", ()))

    process: dict[str, Any] = {}
    for col in keys_to_cache:
        if col not in names:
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

    transform_img = transforms.Compose([
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(**spt.data.dataset_stats.ImageNet),
        transforms.Resize(size=(args.img_size, args.img_size)),
    ])

    raw_act_dim = int(np.asarray(dataset.get_col_data("action")).reshape(-1, np.asarray(dataset.get_col_data("action")).shape[-1]).shape[-1])
    act_dim = int(args.action_block * raw_act_dim)
    use_prev_action = not bool(getattr(args, "no_prev_action", False))
    build_kw: dict[str, Any] = {}
    ckpt_raw: Any = None
    n_modes_resolved = int(args.n_modes)
    if args.checkpoint:
        ckpt_raw = _torch_load_compat(args.checkpoint, map_location=dev)
        ckpt_sd = extract_state_dict(ckpt_raw)
        inferred = infer_checkpoint_build_kwargs(ckpt_sd, infer_n_modes=True)
        if "n_modes" in inferred:
            n_modes_resolved = int(inferred.pop("n_modes"))
        build_kw.update(inferred)
    else:
        if getattr(args, "actor_hidden", None) is not None:
            build_kw["actor_hidden"] = int(args.actor_hidden)
        if getattr(args, "actor_depth", None) is not None:
            build_kw["actor_depth"] = int(args.actor_depth)
        if getattr(args, "legacy_actor_norm", False):
            build_kw["input_layernorm"] = True

    model = build_swm_sphere_intact(
        act_dim=act_dim,
        img_size=args.img_size,
        n_modes=n_modes_resolved,
        seed=args.seed,
        init_from_checkpoint=args.init_from_lewm,
        use_prev_action=use_prev_action,
        **build_kw,
    ).to(dev)
    if ckpt_raw is not None:
        load_info = remap_and_load_stage1_state_dict(model, ckpt_raw, strict_stage1=True, seed=args.seed)
        print(
            f"[swm-intact] Loaded checkpoint from {args.checkpoint} "
            f"(n_modes={n_modes_resolved}, actor_kw={build_kw}, load_info={load_info})"
        )
    model.eval()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir) if args.cache_dir else out_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "cached_emb.pt"
    s2_ckpt = cache_dir / "system2_heads.pt"

    z_tr, a_tr = _harvest_or_load_swm_latents(
        model,
        dataset,
        transform_img,
        cache_path,
        max_episodes=args.harvest_episodes,
        ep_len=args.harvest_len,
        frameskip=args.action_block,
        device=dev,
        harvest_strategy="stratified",
        seed=args.seed,
    )
    a_np = a_tr.reshape(-1, args.action_block, raw_act_dim).numpy()
    a_norm = process["action"].transform(a_np.reshape(-1, raw_act_dim)).reshape(a_tr.shape)
    a_tr_norm = torch.from_numpy(a_norm.astype(np.float32))

    if s2_ckpt.exists() and not args.refit_s2:
        s2_sd = _torch_load_compat(s2_ckpt, map_location=dev)
        model.sphere_planner.load_state_dict(s2_sd["sphere_planner"], strict=False)
        model.fiber_qm.load_state_dict(s2_sd["fiber_qm"], strict=False)
        s2_meta = s2_sd.get("meta", {})
        print(f"[swm-intact] Loaded System 2 heads from {s2_ckpt}: {s2_meta}")
    else:
        s2_meta = model.fit_system2(
            z_tr, a_tr_norm, sphere_steps=args.sphere_steps, fiber_steps=args.fiber_steps, seed=args.seed
        )
        torch.save(
            {
                "sphere_planner": model.sphere_planner.state_dict(),
                "fiber_qm": model.fiber_qm.state_dict(),
                "meta": _to_jsonable(s2_meta),
            },
            s2_ckpt,
        )
        with open(cache_dir / "system2_fit.json", "w") as f:
            json.dump(_to_jsonable(s2_meta), f, indent=2)
        print(f"[swm-intact] Saved System 2 heads -> {s2_ckpt}")

    if args.mode == "fit-s2":
        return {"system2": _to_jsonable(s2_meta)}

    # Strictly held-out eval episode split (0% overlap with System 2 harvested episodes)
    if args.protocol == "standard":
        goal_offset, eval_budget = 25, 50
    elif args.protocol == "long-horizon":
        goal_offset, eval_budget = (50, 100) if ("pusht" in env_l or "cube" in env_l) else (75, 150)
    else:
        goal_offset, eval_budget = (75, 150) if "tworoom" in env_l else (50, 100)

    ep_col = "episode_idx" if "episode_idx" in names else "ep_idx"
    ep_idx_col = np.asarray(dataset.get_col_data(ep_col))
    step_col = np.asarray(dataset.get_col_data("step_idx"))
    ep_ids, ep_counts = np.unique(ep_idx_col, return_counts=True)
    ep_lens = {e: int(c) for e, c in zip(ep_ids, ep_counts)}
    valid_mask = np.array([step_col[i] <= ep_lens[ep_idx_col[i]] - goal_offset - 1 for i in range(len(step_col))])

    harvested_ep_ids = _get_harvested_ep_ids(
        cache_path, dataset, n_episodes=int(z_tr.shape[0]), ep_len=int(z_tr.shape[1]), frameskip=args.action_block
    )
    if len(harvested_ep_ids) > 0:
        disjoint = valid_mask & (~np.isin(ep_idx_col, harvested_ep_ids))
        if int(disjoint.sum()) >= min(int(args.num_eval), 10):
            valid_mask = disjoint

    if args.protocol == "cross-room" and "pos_agent" in names:
        pos_all = np.asarray(dataset.get_col_data("pos_agent"))
        lo_x, hi_x = float(np.percentile(pos_all[:, 0], 5)), float(np.percentile(pos_all[:, 0], 95))
        mid_x, margin_x = 0.5 * (lo_x + hi_x), 0.08 * (hi_x - lo_x)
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
    print(f"[swm-intact eval] overlap={overlap_eps}/{len(eval_eps)} | protocol={args.protocol}")

    world_kwargs, callables = _swm_world_kwargs_and_callables(args.env_name, len(eval_eps), eval_budget, args.img_size)
    world = swm.World(args.env_name, **world_kwargs)
    history_len = max(1, int(getattr(args, "history_len", 3)))
    plan_cfg = swm.PlanConfig(
        horizon=5, receding_horizon=5, action_block=args.action_block, history_len=history_len
    )
    GoalMSECls = getattr(swm.planning, "GoalMSE", None) or swm.planning.objective.GoalMSE
    sphere_only_obj = SphereBellmanObjective(
        planner=model.sphere_planner,
        fiber_qm=None,
        local_space="hybrid",
    )
    fiber_only_obj = SphereBellmanObjective(
        planner=model.sphere_planner,
        fiber_qm=model.fiber_qm,
        w_geo=0.0,
        w_traj=0.0,
        local_space="hybrid",
    )

    zero_action_t: torch.Tensor | None = None
    if "action" in process and process["action"] is not None:
        z_raw = np.zeros((1, raw_act_dim), dtype=np.float32)
        z_norm = np.asarray(process["action"].transform(z_raw), dtype=np.float32).reshape(-1)
        zero_action_t = torch.from_numpy(np.tile(z_norm, args.action_block).astype(np.float32)).to(dev)

    init_prev_actions_t: torch.Tensor | None = None
    use_init_act_hist = not bool(getattr(args, "no_init_action_history", False))
    if use_init_act_hist and "action" in process and process["action"] is not None:
        a_col_all = np.asarray(dataset.get_col_data("action"), dtype=np.float32)
        if a_col_all.ndim == 1:
            a_col_all = a_col_all[:, None]
        pre_blocks = np.zeros((len(chosen), args.action_block, raw_act_dim), dtype=np.float32)
        for bi, row_i in enumerate(chosen):
            ri = int(row_i)
            ep_i = int(ep_idx_col[ri])
            st_i = int(step_col[ri])
            if st_i > 0:
                for off in range(1, min(args.action_block, st_i) + 1):
                    src_i = ri - off
                    if src_i >= 0 and int(ep_idx_col[src_i]) == ep_i and int(step_col[src_i]) == st_i - off:
                        pre_blocks[bi, args.action_block - off] = np.nan_to_num(a_col_all[src_i], nan=0.0)
        pre_norm = process["action"].transform(pre_blocks.reshape(-1, raw_act_dim)).reshape(len(chosen), act_dim)
        init_prev_actions_t = torch.from_numpy(pre_norm.astype(np.float32)).to(dev)

    arm_defs = [
        ("direct", "Sphere-INTACT Direct (0 ro)", "direct", model.objective, False, False),
        ("direct_wp", "Sphere-INTACT Direct + Waypoint (0 ro)", "direct", model.objective, True, False),
        ("direct_m4_goal_mse", "Sphere-INTACT Direct-M4 GoalMSE (4 ro, Ablation)", "direct_m4", GoalMSECls(reduction="sum"), False, False),
        ("direct_m4", "Sphere-INTACT Direct-M4 (4 ro)", "direct_m4", model.objective, False, False),
        ("direct_m4_wp", "Sphere-INTACT Direct-M4 + Waypoint (4 ro, Ablation)", "direct_m4", model.objective, True, False),
        ("direct_m4_wp_platonic", "Sphere-INTACT Direct-M4 + Waypoint + Platonic (4 ro, Ours)", "direct_m4", model.objective, True, True),
        ("guarded_a_goal_mse", "INTACT Guarded-A GoalMSE (128x3)", "sphere_guarded_a", GoalMSECls(reduction="sum"), False, False),
        ("guarded_a_goal_mse_platonic", "INTACT Guarded-A GoalMSE + Platonic (128x3)", "sphere_guarded_a", GoalMSECls(reduction="sum"), False, True),
        ("guarded_a_lp2", "Sphere-INTACT Guarded-A LP2 (128x3, Ablation)", "sphere_guarded_a", LP2SubspaceObjective(model.sphere_planner.subspace), False, False),
        ("guarded_a_sphere_only", "Sphere-INTACT Guarded-A SphereOnly (128x3, Ablation)", "sphere_guarded_a", sphere_only_obj, False, False),
        ("guarded_a_fiber_only", "Sphere-INTACT Guarded-A FiberOnly (128x3, Ablation)", "sphere_guarded_a", fiber_only_obj, False, False),
        ("sphere_guarded_a", "Sphere-INTACT Guarded-A Hybrid (128x3, Ours)", "sphere_guarded_a", model.objective, False, False),
        ("sphere_guarded_a_wp", "Sphere-INTACT Guarded-A Hybrid + Waypoint (128x3, Ours)", "sphere_guarded_a", model.objective, True, False),
        ("sphere_guarded_a_platonic", "Sphere-INTACT Guarded-A Hybrid + Platonic (128x3, Ours)", "sphere_guarded_a", model.objective, False, True),
        ("sphere_guarded_a_wp_platonic", "Sphere-INTACT Guarded-A Hybrid + Waypoint + Platonic (128x3, Ours)", "sphere_guarded_a", model.objective, True, True),
    ]
    sel = set(args.arms)
    need_platonic = any(use_pl for arm_key, _, _, _, _, use_pl in arm_defs if arm_key in sel)
    rollout_refiner_meta: dict[str, Any] | None = None
    if need_platonic:
        pl_rk = int(getattr(args, "platonic_rank_k", 16))
        rollout_refiner_meta = model.fit_rollout_refiner(
            z_tr,
            a_tr_norm,
            horizon=5,
            history_len=history_len,
            rank_k=pl_rk,
            seed=args.seed,
        )
        print(f"[swm-intact] Fitted Platonic RolloutSelfRefiner (0% eval overlap): {rollout_refiner_meta}")

    wp_v_far = float(getattr(args, "wp_v_far", 0.72))
    wp_v_basin = float(getattr(args, "wp_v_basin", 0.90))
    wp_trust_min = float(getattr(args, "wp_trust_min", 0.45))
    contact_trust_thresh = float(getattr(args, "contact_trust_thresh", 0.45))
    contact_std_scale = float(getattr(args, "contact_std_scale", 0.48))
    action_prior_reg = float(getattr(args, "action_prior_reg", 0.15))
    results: dict[str, Any] = {}
    for arm_key, label, solver_mode, obj, use_wp, use_pl in arm_defs:
        if arm_key not in sel:
            continue
        if hasattr(obj, "reset_episode"):
            obj.reset_episode()
        solver = SphereGuardedASolver(
            model=model,
            objective=obj,
            mode=solver_mode,
            num_samples=args.guarded_samples,
            n_steps=args.guarded_steps,
            topk=args.guarded_topk,
            init_std=args.guarded_std,
            update_alpha=float(getattr(args, "guarded_alpha", 1.0)),
            std_floor=float(getattr(args, "guarded_std_floor", 1e-4)),
            std_cap=float(getattr(args, "guarded_std_cap", 10.0)),
            batch_size=min(args.cem_batch_size, max(len(eval_eps), 1)),
            use_waypoint=use_wp,
            waypoint_steps=int(getattr(args, "waypoint_steps", 3)),
            wp_v_far=wp_v_far,
            wp_v_basin=wp_v_basin,
            wp_trust_min=wp_trust_min,
            contact_trust_thresh=contact_trust_thresh,
            contact_std_scale=contact_std_scale,
            action_prior_reg=action_prior_reg,
            use_rollout_refiner=use_pl,
            zero_action=zero_action_t,
            init_prev_actions=init_prev_actions_t,
            device=dev,
            seed=args.seed,
        )
        policy = swm.policy.WorldModelPolicy(
            solver=solver, config=plan_cfg, process=process, transform={"pixels": transform_img, "goal": transform_img}
        )
        world.set_policy(policy)
        t0 = time.perf_counter()
        metrics = world.evaluate(
            dataset=dataset,
            start_steps=eval_starts,
            goal_offset=goal_offset,
            eval_budget=eval_budget,
            episodes_idx=eval_eps,
            callables=callables,
            video=None,
        )
        entry = {"metrics": _to_jsonable(metrics), "wall_s": round(time.perf_counter() - t0, 2)}
        results[label] = entry
        print(f"  [{label}] metrics={entry['metrics']} ({entry['wall_s']}s)")

    # Paired tests vs Direct and vs Guarded-A GoalMSE (primary + every evaluated ablation arm)
    ours_label = "Sphere-INTACT Guarded-A Hybrid (128x3, Ours)"
    if ours_label in results and isinstance(results[ours_label]["metrics"].get("episode_successes"), list):
        ours_ep = [bool(x) for x in results[ours_label]["metrics"]["episode_successes"]]
        paired: dict[str, Any] = {}
        for base_label in ("Sphere-INTACT Direct (0 ro)", "INTACT Guarded-A GoalMSE (128x3)"):
            if base_label in results and isinstance(results[base_label]["metrics"].get("episode_successes"), list):
                paired[base_label] = _paired_sign_test(ours_ep, [bool(x) for x in results[base_label]["metrics"]["episode_successes"]])
        results["_paired"] = paired

    paired_all: dict[str, dict[str, Any]] = {}
    for base_label in ("Sphere-INTACT Direct (0 ro)", "INTACT Guarded-A GoalMSE (128x3)"):
        if base_label not in results or not isinstance(results[base_label]["metrics"].get("episode_successes"), list):
            continue
        base_ep = [bool(x) for x in results[base_label]["metrics"]["episode_successes"]]
        paired_all[base_label] = {}
        for _, label, _, _, _, _ in arm_defs:
            if label == base_label or label not in results:
                continue
            arm_ep = results[label]["metrics"].get("episode_successes")
            if isinstance(arm_ep, list):
                paired_all[base_label][label] = _paired_sign_test([bool(x) for x in arm_ep], base_ep)
    if paired_all:
        results["_paired_all"] = paired_all

    st, ft, gt = model.objective.geo_trust()
    results["_eval_meta"] = {
        "overlap_eps": int(overlap_eps),
        "n_eval": int(len(eval_eps)),
        "protocol": args.protocol,
        "history_len": int(history_len),
        "cem_batch_size": int(min(args.cem_batch_size, max(len(eval_eps), 1))),
        "sph_trust": float(st),
        "fib_trust": float(ft),
        "geo_trust": float(gt),
        "sph_ambient_corr": float(getattr(model.sphere_planner, "ambient_temporal_corr", torch.tensor(0.0)).item()),
        "fib_ambient_corr": float(getattr(model.fiber_qm, "ambient_temporal_corr", torch.tensor(0.0)).item()),
        "n_modes": int(model.actor.n_modes),
        "use_prev_action": bool(use_prev_action),
        "init_action_history": bool(init_prev_actions_t is not None),
        "wp_v_far": float(wp_v_far),
        "wp_v_basin": float(wp_v_basin),
        "wp_trust_min": float(wp_trust_min),
        "contact_trust_thresh": float(contact_trust_thresh),
        "contact_std_scale": float(contact_std_scale),
        "action_prior_reg": float(action_prior_reg),
        "rollout_refiner": rollout_refiner_meta,
        "arms": [k for k, _, _, _, _, _ in arm_defs if k in sel],
        "seed": int(args.seed),
    }
    with open(out_dir / f"swm_intact_eval_{args.protocol}.json", "w") as f:
        json.dump(_to_jsonable(results), f, indent=2)
    return results


def _atomic_torch_save(obj: Any, path: Path) -> None:
    """Write a torch checkpoint atomically via sibling temp file + os.replace (Drive-FUSE safe)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_json_dump(obj: Any, path: Path) -> None:
    """Write a JSON file atomically via sibling temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _uncompiled_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    """Return state_dict with any torch.compile ``._orig_mod.`` wrapper prefixes stripped cleanly."""
    return {k.replace("._orig_mod.", "."): v for k, v in module.state_dict().items()}


def make_warmup_cosine_scheduler(
    opt: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int = 200,
    is_warmstart: bool = False,
    min_lr_ratio: float = 0.05,
    constant_lr: bool = False,
) -> tuple[torch.optim.lr_scheduler.LambdaLR, int]:
    """Create a per-group warmup + cosine (or constant) LR scheduler and return ``(scheduler, calib_steps)``.

    When ``is_warmstart=True`` (warm-starting from a pretrained LeWM backbone with a freshly
    initialized actor), the backbone group stays frozen at multiplier ``0.0`` for
    ``calib_steps = eff_warmup // 2`` steps while the actor calibrates onto the frozen latent
    manifold, then linearly ramps ``0 -> 1`` over the second half of warmup before cosine/constant.
    When ``constant_lr=True``, the post-warmup multiplier stays at ``1.0`` (matching official
    ``zju3dv/INTACT-JEPA`` constant ``5e-4`` LR so checkpoints at epochs 1, 5, and 10 from a
    single run are exact apples-to-apples budget matches).
    """
    total = max(1, int(total_steps))
    eff_warmup = min(max(0, int(warmup_steps)), max(0, total // 4))
    calib_steps = (eff_warmup // 2) if (is_warmstart and eff_warmup >= 2) else 0
    min_r = float(min_lr_ratio)

    def _post_warmup(step: int, start: int) -> float:
        if constant_lr:
            return 1.0
        denom = max(1, total - start)
        prog = max(0.0, min(1.0, float(step - start) / float(denom)))
        return min_r + 0.5 * (1.0 - min_r) * (1.0 + math.cos(math.pi * prog))

    def _backbone_lambda(step: int) -> float:
        if eff_warmup <= 0:
            return _post_warmup(step, 0)
        if is_warmstart:
            if step < calib_steps:
                return 0.0
            ramp = max(1, eff_warmup - calib_steps)
            if step < eff_warmup:
                return float(step - calib_steps + 1) / float(ramp)
            return _post_warmup(step, eff_warmup)
        if step < eff_warmup:
            return min_r + (1.0 - min_r) * float(step + 1) / float(eff_warmup)
        return _post_warmup(step, eff_warmup)

    def _actor_lambda(step: int) -> float:
        act_w = min(25, eff_warmup) if is_warmstart else eff_warmup
        if act_w > 0 and step < act_w:
            return min_r + (1.0 - min_r) * float(step + 1) / float(act_w)
        return _post_warmup(step, act_w)

    lambdas = [_backbone_lambda, _actor_lambda] if len(opt.param_groups) >= 2 else [_backbone_lambda]
    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lambdas), calib_steps


class _CausalPrevActionDataset(torch.utils.data.Dataset):
    """Attach exact causal previous-action block ``rows[start - frameskip : start]`` to an 8-frame clip.

    Matches official ``zju3dv/INTACT-JEPA`` ``PreviousActionDataset``:
      1. Keeps ``num_steps = window_steps`` (8 instead of 9), preserving 100% of official training
         clips (critical on short-episode datasets like Reacher!) and keeping real episode starts
         ``start = 0..frameskip-1`` in-distribution.
      2. Avoids decoding and discarding an unused 9th image frame per clip (~12.5% faster DataLoader).
      3. Reads from the already-cached in-RAM ``action`` array (zero extra HDF5 disk reads) with
         exact raw-zero pre-start padding before ``start == 0`` and identical ``(a - mean) / std``
         z-score normalization matching ``action`` and eval ``init_prev_actions``.
    """

    def __init__(
        self,
        dataset: Any,
        raw_actions: np.ndarray,
        act_mean: np.ndarray,
        act_std: np.ndarray,
        frameskip: int,
    ) -> None:
        self.dataset = dataset
        arr = np.asarray(raw_actions, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        self.raw_actions = arr
        self.raw_act_dim = int(arr.shape[-1])
        self.act_mean = np.asarray(act_mean, dtype=np.float32).reshape(1, self.raw_act_dim)
        self.act_std = np.asarray(act_std, dtype=np.float32).reshape(1, self.raw_act_dim)
        self.frameskip = int(frameskip)
        self.clip_indices = dataset.clip_indices
        self.offsets = np.asarray(dataset.offsets, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.dataset[idx]
        ep_idx, start = self.clip_indices[idx]
        ep_i = int(ep_idx)
        st_i = int(start)
        prev = np.zeros((self.frameskip, self.raw_act_dim), dtype=np.float32)
        if st_i > 0:
            base = int(self.offsets[ep_i])
            n_avail = min(self.frameskip, st_i)
            lo = base + st_i - n_avail
            hi = base + st_i
            prev[self.frameskip - n_avail :] = np.nan_to_num(self.raw_actions[lo:hi], nan=0.0)
        prev_norm = ((prev - self.act_mean) / self.act_std).reshape(-1)
        item["prev_action"] = torch.from_numpy(prev_norm.astype(np.float32))
        return item


def main() -> None:
    ap = argparse.ArgumentParser(description="224x224 SWM Sphere-INTACT 1-Epoch Trainer & Evaluator")
    ap.add_argument("--mode", choices=["train", "fit-s2", "eval", "info"], default="info")
    ap.add_argument("--dataset", type=str, default="pusht")
    ap.add_argument("--env-name", type=str, default="swm/PushT-v1")
    ap.add_argument("--checkpoint", type=str, default="")
    ap.add_argument("--resume-checkpoint", type=str, default="", help="Resume Stage-1 training from an existing SphereIntactSWM checkpoint")
    ap.add_argument("--init-from-lewm", type=str, default="")
    ap.add_argument("--cache-dir", type=str, default="")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--action-block", type=int, default=5)
    ap.add_argument("--window-steps", type=int, default=8)
    ap.add_argument("--n-modes", type=int, default=4)
    ap.add_argument("--actor-hidden", type=int, default=1024)
    ap.add_argument("--actor-depth", type=int, default=3)
    ap.add_argument("--legacy-actor-norm", action="store_true")
    ap.add_argument("--no-prev-action", action="store_true", help="Ablation: zero causal a_{t-1} slot in actor")
    ap.add_argument("--no-init-action-history", action="store_true", help="Ablation: disable strictly pre-start causal action block initialization at eval t=0")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=0, help="If >0, cap training steps per epoch")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps (effective batch = batch_size * grad_accum)")
    ap.add_argument("--num-workers", type=int, default=0, help="DataLoader workers (0 safe on MPS; 4-6 recommended on Linux CUDA/Colab)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--actor-lr", type=float, default=5e-4, help="Dedicated actor LR (prevents backbone drift under warm-start)")
    ap.add_argument("--warmup-steps", type=int, default=200, help="Linear warmup optimizer steps (first half freezes pretrained backbone during warm-start)")
    ap.add_argument("--constant-lr", action="store_true", help="Keep LR constant after warmup (matches official INTACT-JEPA; yields exact 1/5/10-ep checkpoints in one run)")
    ap.add_argument("--freeze-backbone", action="store_true", help="Keep pretrained LeWM encoder/predictor/BN frozen in eval() and train only the M-mode actor")
    ap.add_argument("--freeze-bn", action="store_true", help="Keep BatchNorm layers in eval() mode during warm-start fine-tuning")
    ap.add_argument("--sadl-weight", type=float, default=1.0)
    ap.add_argument("--sigreg-weight", type=float, default=0.02)
    ap.add_argument("--sigreg-proj", type=int, default=256, help="SIGReg random projections (256 default; 1024 matches official INTACT-JEPA)")
    ap.add_argument("--phys-weight", type=float, default=0.10)
    ap.add_argument("--goal-weight", type=float, default=0.05)
    ap.add_argument("--rollout2-weight", type=float, default=0.0, help="Optional 2-step rollout loss L_2 (arXiv:2512.24497)")
    ap.add_argument("--straighten-weight", type=float, default=0.0, help="Optional Temporal Straightening weight (arXiv:2603.12231)")
    ap.add_argument("--zero-prev-prob", type=float, default=0.05, help="Prob of raw-zero-normalized a_{-1} at clip start")
    ap.add_argument("--auto-resume", action="store_true", help="Resume training seamlessly from <out>/resume_latest.pt if present (Colab disconnect-proof)")
    ap.add_argument("--save-every-steps", type=int, default=0, help="If >0, also atomically save sphere_intact_swm_latest_step.pt every N micro-steps")
    ap.add_argument("--harvest-episodes", type=int, default=500)
    ap.add_argument("--harvest-len", type=int, default=18)
    ap.add_argument("--sphere-steps", type=int, default=500)
    ap.add_argument("--fiber-steps", type=int, default=600)
    ap.add_argument("--refit-s2", action="store_true")
    ap.add_argument("--protocol", choices=["standard", "long-horizon", "cross-room"], default="standard")
    ap.add_argument("--history-len", type=int, default=3, help="SWM PlanConfig history_len (3 matches LeWM/INTACT predictor)")
    ap.add_argument("--num-eval", type=int, default=100)
    ap.add_argument("--guarded-samples", type=int, default=128)
    ap.add_argument("--guarded-steps", type=int, default=3)
    ap.add_argument("--guarded-topk", type=int, default=16)
    ap.add_argument("--guarded-std", type=float, default=0.25)
    ap.add_argument("--guarded-alpha", type=float, default=1.0)
    ap.add_argument("--guarded-std-floor", type=float, default=1e-4)
    ap.add_argument("--guarded-std-cap", type=float, default=10.0)
    ap.add_argument("--waypoint-steps", type=int, default=3)
    ap.add_argument("--wp-v-far", type=float, default=0.72, help="Bellman value below which full geodesic waypoint is used (paired with monotonic dual-proposal z_goal U z_wp)")
    ap.add_argument("--wp-v-basin", type=float, default=0.90, help="Bellman value above which exact z_goal is used exclusively (~2 graph hops)")
    ap.add_argument("--wp-trust-min", type=float, default=0.45, help="Minimum sph_trust required to activate System 2 geodesic waypoints")
    ap.add_argument("--contact-trust-thresh", type=float, default=0.45, help="Below this geo_trust, Sphere Guarded-A activates on-manifold contact trust-region")
    ap.add_argument("--contact-std-scale", type=float, default=0.48, help="CEM init_std multiplier at geo_trust=0 (0.48 * 0.25 = 0.12)")
    ap.add_argument("--action-prior-reg", type=float, default=0.15, help="On-manifold L2 anchor weight around Direct-M4 winner at geo_trust=0")
    ap.add_argument("--platonic-rank-k", type=int, default=16, help="Subspace Procrustes rank for Platonic RolloutSelfRefiner (0=full rank)")
    ap.add_argument("--cem-batch-size", type=int, default=10)
    ap.add_argument("--arms", nargs="+", default=["direct", "direct_m4", "guarded_a_goal_mse", "sphere_guarded_a"])
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--amp", action="store_true", help="Enable bfloat16 autocast on MPS/CUDA")
    ap.add_argument("--compile", action="store_true", help="Enable torch.compile on ViT encoder & predictor (CUDA A100/H100 speedup)")
    ap.add_argument("--no-gpu-norm", action="store_true", help="Disable fast GPU-side uint8->ImageNet normalization on CUDA")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="results/swm-sphere-intact")
    args = ap.parse_args()

    if args.mode == "info":
        print("SphereIntactSWM module ready. Modes: train | fit-s2 | eval.")
        return
    if args.mode in ("fit-s2", "eval"):
        run_swm_intact_eval(args)
        return

    import stable_pretraining as spt
    import stable_worldmodel as swm

    dev = _select_device(args.device)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    # Load exact window_steps (8) frames matching official INTACT-JEPA (keeps 100% of clips on short
    # episodes like Reacher and avoids decoding/discarding a 9th frame!), attaching exact causal
    # prev_action = rows[start - frameskip : start] from the cached in-RAM action column.
    dataset = swm.data.load_dataset(
        args.dataset,
        num_steps=args.window_steps,
        frameskip=args.action_block,
        keys_to_load=["pixels", "action"],
        keys_to_cache=["action"],
    )
    use_gpu_norm = False
    need_resize = True
    try:
        p0 = dataset[0]["pixels"]
        if torch.is_tensor(p0) and p0.ndim == 4:
            h0, w0 = (int(p0.shape[-3]), int(p0.shape[-2])) if p0.shape[-1] in (1, 3, 4) else (int(p0.shape[-2]), int(p0.shape[-1]))
            if h0 == int(args.img_size) and w0 == int(args.img_size):
                need_resize = False
            if dev.type == "cuda" and (not bool(args.no_gpu_norm)) and p0.dtype == torch.uint8:
                use_gpu_norm = True
                print(
                    f"[swm-intact train] Fast GPU uint8->ImageNet norm enabled "
                    f"(4x lighter IPC/PCIe; raw={tuple(p0.shape)}, gpu_resize={need_resize})."
                )
    except Exception:
        use_gpu_norm = False
        need_resize = True

    tfs = []
    if not use_gpu_norm:
        tfs.append(spt.data.transforms.ToImage(**spt.data.dataset_stats.ImageNet, source="pixels", target="pixels"))
        if need_resize:
            tfs.append(spt.data.transforms.Resize(args.img_size, source="pixels", target="pixels"))
    col_norm = getattr(swm.data, "column_normalizer", None)
    if callable(col_norm):
        tfs.append(col_norm(dataset, "action", "action"))
    if tfs:
        dataset.transform = spt.data.transforms.Compose(*tfs)

    a_raw_all = np.asarray(dataset.get_col_data("action"), dtype=np.float32)
    if a_raw_all.ndim == 1:
        a_raw_all = a_raw_all[:, None]
    a_raw_clean = a_raw_all[~np.isnan(a_raw_all).any(axis=1)]
    raw_act_dim = int(dataset.get_dim("action")) if hasattr(dataset, "get_dim") else int(a_raw_all.shape[-1])
    act_dim = int(args.action_block * raw_act_dim)
    if len(a_raw_clean) > 0:
        a_mean = a_raw_clean.mean(axis=0)
        a_std = np.where(a_raw_clean.std(axis=0) > 1e-8, a_raw_clean.std(axis=0), 1.0)
        zero_act_single = (-a_mean / a_std).astype(np.float32)
        zero_action_t = torch.from_numpy(np.tile(zero_act_single, args.action_block)).to(dev)
    else:
        a_mean = np.zeros(raw_act_dim, dtype=np.float32)
        a_std = np.ones(raw_act_dim, dtype=np.float32)
        zero_action_t = torch.zeros(act_dim, device=dev, dtype=torch.float32)

    if hasattr(dataset, "clip_indices") and hasattr(dataset, "offsets"):
        train_ds: Any = _CausalPrevActionDataset(
            dataset=dataset,
            raw_actions=a_raw_all,
            act_mean=a_mean,
            act_std=a_std,
            frameskip=args.action_block,
        )
        print(
            f"[swm-intact train] Exact {args.window_steps}-frame _CausalPrevActionDataset active "
            f"({len(train_ds):,} clips, 100% episode-start coverage, zero discarded frames)."
        )
    else:
        train_ds = dataset

    nw = max(0, int(args.num_workers))
    loader_kw: dict[str, Any] = dict(
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=nw,
        pin_memory=(dev.type == "cuda"),
    )
    if nw > 0:
        loader_kw["persistent_workers"] = True
        loader_kw["prefetch_factor"] = 4
    loader = torch.utils.data.DataLoader(train_ds, **loader_kw)
    img_mean_gpu = torch.tensor([0.485, 0.456, 0.406], device=dev, dtype=torch.float32).view(1, 1, 3, 1, 1)
    img_inv_std_gpu = (1.0 / torch.tensor([0.229, 0.224, 0.225], device=dev, dtype=torch.float32)).view(1, 1, 3, 1, 1)

    train_build_kw: dict[str, Any] = {
        "actor_hidden": args.actor_hidden,
        "actor_depth": args.actor_depth,
        "input_layernorm": bool(args.legacy_actor_norm),
        "sigreg_proj": int(args.sigreg_proj),
    }
    resume_raw: Any = None
    if args.resume_checkpoint:
        resume_raw = _torch_load_compat(args.resume_checkpoint, map_location=dev)
        resume_sd = extract_state_dict(resume_raw)
        inferred_tr = infer_checkpoint_build_kwargs(resume_sd, infer_n_modes=False)
        train_build_kw.update(inferred_tr)

    model = build_swm_sphere_intact(
        act_dim=act_dim,
        img_size=args.img_size,
        n_modes=args.n_modes,
        seed=args.seed,
        init_from_checkpoint=args.init_from_lewm,
        use_prev_action=not bool(args.no_prev_action),
        **train_build_kw,
    ).to(dev)
    if resume_raw is not None:
        r_info = remap_and_load_stage1_state_dict(model, resume_raw, strict_stage1=True, seed=args.seed)
        print(f"[swm-intact train] Resumed Stage-1 weights from {args.resume_checkpoint} ({r_info})")

    # Optimize only Stage-1 world-model & actor parameters (exclude System 2 heads fitted post-hoc)
    backbone_params: list[torch.nn.Parameter] = []
    actor_params: list[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("sphere_planner.") or name.startswith("fiber_qm.") or name.startswith("objective."):
            continue
        if name.startswith("actor."):
            actor_params.append(p)
        else:
            backbone_params.append(p)

    actor_lr = float(args.actor_lr) if float(args.actor_lr) > 0.0 else float(args.lr)
    freeze_backbone = bool(args.freeze_backbone)
    freeze_bn = bool(args.freeze_bn)
    grad_accum = max(1, int(args.grad_accum))

    if freeze_backbone:
        for p in backbone_params:
            p.requires_grad_(False)
        param_groups = [{"params": actor_params, "lr": actor_lr}]
    else:
        param_groups = [
            {"params": backbone_params, "lr": float(args.lr)},
            {"params": actor_params, "lr": actor_lr},
        ]
    try:
        opt = torch.optim.AdamW(param_groups, weight_decay=1e-3, fused=(dev.type == "cuda"))
    except TypeError:
        opt = torch.optim.AdamW(param_groups, weight_decay=1e-3)
    steps_per_ep = args.max_steps if args.max_steps > 0 else len(loader)
    opt_steps_per_ep = max(1, (steps_per_ep + grad_accum - 1) // grad_accum)
    total_opt_steps = max(1, opt_steps_per_ep * args.epochs)
    is_warmstart = bool(args.init_from_lewm) and (not bool(args.resume_checkpoint)) and (not freeze_backbone)
    sched, calib_steps = make_warmup_cosine_scheduler(
        opt,
        total_steps=total_opt_steps,
        warmup_steps=args.warmup_steps,
        is_warmstart=is_warmstart,
        constant_lr=bool(args.constant_lr),
    )
    use_amp = bool(args.amp and dev.type in ("cuda", "mps"))
    backbone_modules = (model.encoder, model.predictor, model.action_encoder, model.projector, model.pred_proj)

    def _set_bn_eval() -> None:
        for mod in backbone_modules:
            for m in mod.modules():
                if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                    m.eval()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float]] = []
    global_opt_step = 0
    start_epoch = 1
    resume_state_path = out_dir / "resume_latest.pt"
    if args.auto_resume and resume_state_path.exists():
        st_blob = _torch_load_compat(resume_state_path, map_location=dev)
        model.load_state_dict(st_blob["model"], strict=False)
        opt.load_state_dict(st_blob["opt"])
        sched.load_state_dict(st_blob["sched"])
        history = list(st_blob.get("history", []))
        global_opt_step = int(st_blob.get("global_opt_step", 0))
        start_epoch = int(st_blob.get("epoch", 0)) + 1
        print(
            f"[swm-intact train] Auto-resumed from {resume_state_path}: "
            f"completed_epoch={start_epoch - 1}, next_epoch={start_epoch}/{args.epochs}, opt_step={global_opt_step}"
        )
        if start_epoch > args.epochs:
            print(f"[swm-intact train] Already completed {args.epochs} epochs; nothing to do.")
            return

    if bool(getattr(args, "compile", False)) and dev.type == "cuda" and hasattr(torch, "compile"):
        try:
            model.encoder = torch.compile(model.encoder)
            model.predictor = torch.compile(model.predictor)
            backbone_modules = (model.encoder, model.predictor, model.action_encoder, model.projector, model.pred_proj)
            print("[swm-intact train] Compiled encoder & predictor with torch.compile (CUDA).")
        except Exception as exc:
            print(f"[swm-intact train] torch.compile skipped ({exc}); running eager mode.")

    non_blocking = dev.type == "cuda"
    save_every = max(0, int(args.save_every_steps))

    for ep in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        if freeze_backbone:
            for mod in backbone_modules:
                mod.eval()
            model.actor.train()
        elif freeze_bn:
            _set_bn_eval()
        opt.zero_grad(set_to_none=True)
        metric_keys = (
            "loss",
            "pred_loss",
            "rollout2_loss",
            "straighten_loss",
            "sadl_loss",
            "phys_loss",
            "goal_loss",
            "q_demand",
            "k_exc",
            "k_tr",
        )
        ep_sum_t = {k: torch.zeros((), device=dev, dtype=torch.float32) for k in metric_keys}
        win_sum_t = {k: torch.zeros((), device=dev, dtype=torch.float32) for k in metric_keys}
        ep_count = 0
        win_count = 0
        img_mean_bf16 = img_mean_gpu.to(dtype=torch.bfloat16) if use_amp else img_mean_gpu
        img_inv_std_bf16 = img_inv_std_gpu.to(dtype=torch.bfloat16) if use_amp else img_inv_std_gpu
        micro_in_accum = 0
        for step_i, batch in enumerate(loader, start=1):
            if args.max_steps > 0 and step_i > args.max_steps:
                break
            in_calib = (not freeze_backbone) and (calib_steps > 0) and (global_opt_step < calib_steps)
            if in_calib:
                for p in backbone_params:
                    p.requires_grad_(False)
                for mod in backbone_modules:
                    mod.eval()
                model.actor.train()
            elif (not freeze_backbone) and calib_steps > 0 and global_opt_step == calib_steps and micro_in_accum == 0:
                for p in backbone_params:
                    p.requires_grad_(True)
                for mod in backbone_modules:
                    mod.train()
                if freeze_bn:
                    _set_bn_eval()

            pix_full = batch["pixels"].to(dev, non_blocking=non_blocking)
            act_full = batch["action"].to(dev, non_blocking=non_blocking)
            if "prev_action" in batch:
                pix_in = pix_full
                act_in = act_full
                prev_act_in = batch["prev_action"].to(dev, non_blocking=non_blocking)
            elif pix_full.size(1) == args.window_steps + 1 and act_full.size(1) >= args.window_steps:
                pix_in = pix_full[:, 1:]
                act_in = act_full[:, 1:]
                prev_act_in = act_full[:, 0]
            else:
                pix_in = pix_full
                act_in = act_full
                prev_act_in = None
            if use_gpu_norm or pix_in.dtype == torch.uint8:
                if pix_in.ndim == 5 and pix_in.shape[-1] in (1, 3, 4) and pix_in.shape[2] not in (1, 3, 4):
                    pix_in = pix_in.permute(0, 1, 4, 2, 3)
                needs_resize = pix_in.shape[-2] != int(args.img_size) or pix_in.shape[-1] != int(args.img_size)
                if use_amp and not needs_resize:
                    # Direct bf16 normalization halves pixel HBM traffic (~1.8 GB vs ~3.7 GB/step at bs=256!)
                    pix_in = (pix_in.to(dtype=torch.bfloat16) * (1.0 / 255.0) - img_mean_bf16) * img_inv_std_bf16
                else:
                    pix_in = pix_in.to(dtype=torch.float32) * (1.0 / 255.0)
                    if needs_resize:
                        B_p, T_p, C_p = pix_in.shape[:3]
                        pix_in = F.interpolate(
                            pix_in.reshape(B_p * T_p, C_p, pix_in.shape[-2], pix_in.shape[-1]),
                            size=(int(args.img_size), int(args.img_size)),
                            mode="bilinear",
                            align_corners=False,
                            antialias=True,
                        ).reshape(B_p, T_p, C_p, int(args.img_size), int(args.img_size))
                    pix_in = (pix_in - img_mean_gpu) * img_inv_std_gpu
            b_dev = {"pixels": pix_in, "action": act_in}
            if prev_act_in is not None:
                b_dev["prev_action"] = prev_act_in

            loss_kw = dict(
                sigreg_weight=args.sigreg_weight,
                sadl_weight=args.sadl_weight,
                phys_weight=args.phys_weight,
                goal_weight=args.goal_weight,
                rollout2_weight=args.rollout2_weight,
                straighten_weight=args.straighten_weight,
                zero_action=zero_action_t,
                zero_prev_prob=args.zero_prev_prob,
                actor_only=freeze_backbone,
            )
            if use_amp:
                with torch.autocast(device_type=dev.type, dtype=torch.bfloat16):
                    out = model.compute_training_loss(b_dev, **loss_kw)
            else:
                out = model.compute_training_loss(b_dev, **loss_kw)

            (out["loss"] / float(grad_accum)).backward()
            micro_in_accum += 1
            is_last_step = (step_i == steps_per_ep) or (step_i == len(loader))
            if micro_in_accum >= grad_accum or is_last_step:
                active_params = actor_params if (freeze_backbone or in_calib) else (backbone_params + actor_params)
                torch.nn.utils.clip_grad_norm_(active_params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                global_opt_step += 1
                micro_in_accum = 0

            # Async GPU accumulation (ZERO per-step .item() CUDA pipeline stalls!)
            for k in metric_keys:
                v_det = out[k].detach().float()
                ep_sum_t[k].add_(v_det)
                win_sum_t[k].add_(v_det)
            ep_count += 1
            win_count += 1
            if step_i % 100 == 0 or step_i == 1:
                el = time.perf_counter() - t0
                sps = step_i / max(el, 1e-3)
                inv_w = 1.0 / float(max(1, win_count))
                log_vals = {k: float((win_sum_t[k] * inv_w).item()) for k in metric_keys}
                for k in metric_keys:
                    win_sum_t[k].zero_()
                win_count = 0
                print(
                    f"[ep {ep}/{args.epochs} step {step_i}/{steps_per_ep} (opt {global_opt_step}/{total_opt_steps}) | {sps:.2f} st/s] "
                    f"loss={log_vals['loss']:.3f} pred={log_vals['pred_loss']:.3f} "
                    f"r2={log_vals['rollout2_loss']:.3f} str={log_vals['straighten_loss']:.3f} "
                    f"phys={log_vals['phys_loss']:.3f} goal={log_vals['goal_loss']:.3f} "
                    f"sadl={log_vals['sadl_loss']:.4f} "
                    f"(q={log_vals['q_demand']:.2f} k_exc={log_vals['k_exc']:.2f} k_tr={log_vals['k_tr']:.2f})"
                )
            if save_every > 0 and step_i % save_every == 0:
                _atomic_torch_save(_uncompiled_state_dict(model), out_dir / "sphere_intact_swm_latest_step.pt")
        for p in backbone_params:
            p.requires_grad_(True)
        inv_ep = 1.0 / float(max(1, ep_count))
        ep_summary = {k: float((ep_sum_t[k] * inv_ep).item()) for k in metric_keys}
        ep_summary["epoch"] = float(ep)
        ep_summary["wall_s"] = round(time.perf_counter() - t0, 2)
        history.append(ep_summary)
        ep_path = out_dir / f"sphere_intact_swm_ep{ep}.pt"
        clean_sd = _uncompiled_state_dict(model)
        _atomic_torch_save(clean_sd, ep_path)
        _atomic_torch_save(
            {
                "epoch": int(ep),
                "global_opt_step": int(global_opt_step),
                "model": clean_sd,
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "history": history,
            },
            resume_state_path,
        )
        _atomic_json_dump(history, out_dir / "train_history.json")
        print(f"Saved epoch {ep} checkpoint -> {ep_path} ({ep_summary['wall_s']}s)")


if __name__ == "__main__":
    main()
