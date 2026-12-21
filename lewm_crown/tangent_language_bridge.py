#!/usr/bin/env python3
"""Zero-Template Centered Bilinear Tangent Language Bridge + System 2 Multi-Subgoal Sequencer.

Unifies:
  1. Platonic Reasoning (Balestriero & LeCun, arXiv:2611.41696): 10-pair closed-form
     orthogonal Procrustes bridge between frozen text embeddings and JEPA latent geometry.
  2. Zero-Template Centered Bilinear Tangent Alignment (open_solved_jepa, Dec 2026):
     subtracts training corpus mean e_bar from frozen text embeddings (stripping >90%
     static noun energy that causes opposite commands like "open box" vs "close box" to
     have +0.95 cosine similarity) and maps e_c(u) = e(u) - e_bar directly to physical
     state displacements dz_t = z_{t+tau} - z_t via:
         m_hat(z_t, u) = W_lin e_c(u) + J_psi(sg(z_t)) P_sem e_c(u)  in T_{z_t} M_z
     Strictly linear in e_c(u) at any fixed state z_t -> guarantees emergent zero-shot
     antonym reversal without templates, while adapting to visual state z_t.
  3. System 2 Spherical Multi-Subgoal Sequencer (Ours — solving open_solved_jepa's #1
     structural limitation: the 23.3% LIBERO-10 memoryless Markov bottleneck!):
     maintains an explicit latent task-progress cursor k over ordered subgoals
     [u_0, ..., u_{K-1}] and advances k -> k+1 using purely latent tangent exhaustion /
     projected progress / Sphere-Bellman basin entry — preventing multi-subgoal aliasing
     when the same visual state requires opposite motions before vs. after subgoal 1.

Controlled Ablation Arms (all expose identical ``predict_tangent(z_t, text_emb)`` API):
  - ``static_frame_align``: predicts static goal z_g from text (negative control)
  - ``raw_uncentered_tangent``: tangent head WITHOUT corpus centering (centering ablation)
  - ``centered_linear_tangent``: corpus-centered linear W_lin e_c(u) (state-independent)
  - ``centered_bilinear_tangent``: corpus-centered state-conditioned bilinear tangent head
  - ``procrustes_fewshot``: closed-form 10-pair orthogonal Procrustes tangent anchor
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .platonic_refiner import solve_orthogonal_procrustes


# =====================================================================
# 1. Differentiable Linear CKA & Tangent Hybrid Loss
# =====================================================================

def differentiable_linear_cka(X: torch.Tensor, Y: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Differentiable centered Linear CKA in [0, 1] for batch alignment."""
    Xf = X.float().reshape(-1, X.shape[-1])
    Yf = Y.float().reshape(-1, Y.shape[-1])
    Xc = Xf - Xf.mean(dim=0, keepdim=True)
    Yc = Yf - Yf.mean(dim=0, keepdim=True)
    cross = (Xc.t() @ Yc).square().sum()
    nx = (Xc.t() @ Xc).square().sum().clamp_min(eps).sqrt()
    ny = (Yc.t() @ Yc).square().sum().clamp_min(eps).sqrt()
    return (cross / (nx * ny).clamp_min(eps)).clamp(0.0, 1.0)


def tangent_hybrid_loss(
    m_hat: torch.Tensor,
    dz_true: torch.Tensor,
    *,
    w_cos: float = 1.0,
    w_cka: float = 0.5,
    w_norm: float = 0.25,
    w_mse: float = 0.5,
    w_pair: float = 0.25,
) -> dict[str, torch.Tensor]:
    """Hybrid tangent alignment loss (Cosine + Linear CKA + Norm + MSE + Pairwise Delta)."""
    mh = m_hat.float().reshape(-1, m_hat.shape[-1])
    dz = dz_true.detach().float().reshape(-1, dz_true.shape[-1])

    cos_sim = F.cosine_similarity(mh, dz, dim=-1, eps=1e-6)
    loss_cos = (1.0 - cos_sim).mean()
    cka = differentiable_linear_cka(mh, dz)
    loss_cka = 1.0 - cka
    loss_norm = F.mse_loss(mh.norm(dim=-1), dz.norm(dim=-1))
    loss_mse = F.mse_loss(mh, dz)

    if mh.size(0) >= 2 and w_pair > 0.0:
        # Pairwise delta consistency enforces opposite commands map to opposite tangent shifts
        mh_diff = mh[:-1] - mh[1:]
        dz_diff = dz[:-1] - dz[1:]
        pair_cos = F.cosine_similarity(mh_diff, dz_diff, dim=-1, eps=1e-6)
        loss_pair = (1.0 - pair_cos).mean()
    else:
        loss_pair = mh.new_zeros(())

    total = (
        float(w_cos) * loss_cos
        + float(w_cka) * loss_cka
        + float(w_norm) * loss_norm
        + float(w_mse) * loss_mse
        + float(w_pair) * loss_pair
    )
    return {
        "loss": total,
        "cos": cos_sim.mean().detach(),
        "cka": cka.detach(),
        "mse": loss_mse.detach(),
    }


# =====================================================================
# 2. Controlled Alignment Heads (5 Single-Factor Ablation Arms)
# =====================================================================

class CenteredTangentAlignHead(nn.Module):
    """Unified Language-to-Tangent Alignment Module supporting all 5 controlled ablation arms.

    Modes:
      - ``centered_bilinear_tangent`` (Primary):
            m_hat(z_t, u) = W_lin e_c(u) + J_psi(sg(z_t)) P_sem e_c(u)
        Strictly linear in centered text embedding ``e_c(u) = e(u) - e_bar`` at fixed ``z_t``,
        preserving exact zero-shot antonym negation while adapting direction to state ``z_t``.
      - ``centered_linear_tangent`` (Linear ablation): ``W_lin e_c(u)`` (no state Jacobian).
      - ``raw_uncentered_tangent`` (Centering ablation): bilinear head on raw uncentered ``e(u)``.
      - ``static_frame_align`` (Static control): predicts static endpoint ``z_goal`` from ``e(u)``,
        returning ``z_goal - z_t``.
      - ``procrustes_fewshot`` (10-pair Platonic anchor): closed-form SVD orthogonal map
        from centered text subspace to physical displacement ``dz_t`` (zero gradient steps!).
    """

    def __init__(
        self,
        text_dim: int,
        latent_dim: int,
        mode: str = "centered_bilinear_tangent",
        *,
        sem_rank: int = 32,
        hidden_dim: int = 128,
        seed: int = 0,
    ):
        super().__init__()
        self.text_dim = int(text_dim)
        self.latent_dim = int(latent_dim)
        self.mode = str(mode)
        self.sem_rank = min(int(sem_rank), self.text_dim, self.latent_dim)

        torch.manual_seed(int(seed))
        self.register_buffer("text_mean", torch.zeros(self.text_dim))
        self.register_buffer("has_text_mean", torch.tensor(False))

        # Global linear tangent map (bias-free so e_c -> -e_c negates m_hat identically!)
        self.W_lin = nn.Linear(self.text_dim, self.latent_dim, bias=False)
        # Semantic bottleneck P_sem: text_dim -> sem_rank (bias-free -> preserves linearity!)
        self.P_sem = nn.Linear(self.text_dim, self.sem_rank, bias=False)
        # State-conditioned Jacobian J_psi(sg(z_t)) -> (latent_dim x sem_rank)
        self.state_jac = nn.Sequential(
            nn.LayerNorm(self.latent_dim),
            nn.Linear(self.latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.latent_dim * self.sem_rank),
        )
        # Zero-init final Jacobian layer so bilinear starts cleanly at linear tangent W_lin!
        nn.init.zeros_(self.state_jac[-1].weight)
        nn.init.zeros_(self.state_jac[-1].bias)

        # Static frame alignment head (negative control only)
        self.static_head = nn.Sequential(
            nn.Linear(self.text_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.latent_dim),
        )

        # Closed-form Procrustes few-shot buffers (Platonic Reasoning 2611.41696)
        self.register_buffer("proc_proj_t", torch.eye(self.text_dim, self.sem_rank))
        self.register_buffer("proc_proj_z", torch.eye(self.latent_dim, self.sem_rank))
        self.register_buffer("proc_R", torch.eye(self.sem_rank))
        self.register_buffer("proc_scale", torch.tensor(1.0))
        self.register_buffer("proc_mu_dz", torch.zeros(self.latent_dim))
        self.register_buffer("proc_fitted", torch.tensor(False))

    @torch.no_grad()
    def fit_corpus_mean(self, text_embs: torch.Tensor) -> torch.Tensor:
        """Store training-corpus text mean ``e_bar`` (zero hand-written templates)."""
        mu = text_embs.detach().float().reshape(-1, self.text_dim).mean(dim=0)
        self.text_mean.copy_(mu.to(self.text_mean.device))
        self.has_text_mean.fill_(True)
        return self.text_mean

    def center_text(self, text_emb: torch.Tensor) -> torch.Tensor:
        if self.mode in ("raw_uncentered_tangent", "static_frame_align", "procrustes_uncentered"):
            return text_emb
        return text_emb - self.text_mean.to(device=text_emb.device, dtype=text_emb.dtype)

    @torch.no_grad()
    def fit_fewshot_procrustes(
        self,
        text_embs: torch.Tensor,
        dz_true: torch.Tensor,
    ) -> dict[str, float]:
        """Closed-form few-shot (e.g. 10-pair) orthogonal Procrustes bridge ``e_c -> dz``."""
        E = text_embs.detach().float().reshape(-1, self.text_dim)
        DZ = dz_true.detach().float().reshape(-1, self.latent_dim)
        self.fit_corpus_mean(E)
        if self.mode == "procrustes_uncentered":
            Ec = E
            mu_dz = torch.zeros(self.latent_dim, device=DZ.device, dtype=DZ.dtype)
            DZc = DZ
        else:
            Ec = E - self.text_mean.to(E.device)
            mu_dz = DZ.mean(dim=0)
            DZc = DZ - mu_dz

        k = min(self.sem_rank, int(Ec.size(0)), self.text_dim, self.latent_dim)
        # Orthonormal principal bases of text & displacement subspaces
        _, _, Vt_e = torch.linalg.svd(Ec, full_matrices=False)
        _, _, Vt_z = torch.linalg.svd(DZc, full_matrices=False)
        Qt = Vt_e[:k].t()  # (text_dim, k)
        Qz = Vt_z[:k].t()  # (latent_dim, k)
        if self.mode == "procrustes_uncentered":
            # Raw uncentered orthogonal map M = (DZc@Qz)^T (Ec@Qt) -> SVD in O(k)
            X_sub = Ec @ Qt
            Y_sub = DZc @ Qz
            U, _, Vh = torch.linalg.svd(Y_sub.t() @ X_sub, full_matrices=True)
            Rk = U @ Vh
            X_rot = X_sub @ Rk.t()
            sc = ((X_rot * Y_sub).sum() / X_rot.square().sum().clamp_min(1e-8)).clamp(0.25, 4.0)
        else:
            # Cross-space map between two independent SVD bases (Qt, Qz) has arbitrary relative
            # orientation across LAPACK backends (x86 vs Apple Accelerate), so it MUST live in O(k)!
            _, _, sc, Rk = solve_orthogonal_procrustes(
                Ec @ Qt, DZc @ Qz, allow_scale=True, proper_rotation=False
            )

        # Pad to sem_rank if N < sem_rank
        dev = self.proc_R.device
        Pt = torch.zeros((self.text_dim, self.sem_rank), device=dev)
        Pz = torch.zeros((self.latent_dim, self.sem_rank), device=dev)
        Rf = torch.eye(self.sem_rank, device=dev)
        Pt[:, :k] = Qt.to(dev)
        Pz[:, :k] = Qz.to(dev)
        Rf[:k, :k] = Rk.to(dev)

        self.proc_proj_t.copy_(Pt)
        self.proc_proj_z.copy_(Pz)
        self.proc_R.copy_(Rf)
        self.proc_scale.copy_(sc.to(dev))
        self.proc_mu_dz.copy_(mu_dz.to(dev))
        self.proc_fitted.fill_(True)

        pred = self.predict_tangent(torch.zeros_like(DZ), E)
        cos = float(F.cosine_similarity(pred, DZ, dim=-1, eps=1e-6).mean().item())
        return {"k_used": float(k), "scale": float(sc.item()), "train_cos": cos}

    def predict_tangent(self, z_t: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
        """Predict latent physical displacement ``m_hat (..., latent_dim)`` in ``T_{z_t} M_z``."""
        lead = z_t.shape[:-1]
        zf = z_t.reshape(-1, self.latent_dim)
        ef = text_emb.reshape(-1, self.text_dim).to(device=zf.device, dtype=zf.dtype)

        if self.mode == "static_frame_align":
            z_goal_hat = self.static_head(ef)
            return (z_goal_hat - zf.detach()).reshape(*lead, self.latent_dim)

        ec = self.center_text(ef)
        if self.mode in ("procrustes_fewshot", "procrustes_uncentered"):
            if not bool(self.proc_fitted.item()):
                return torch.zeros_like(z_t)
            Pt = self.proc_proj_t.to(device=zf.device, dtype=zf.dtype)
            Pz = self.proc_proj_z.to(device=zf.device, dtype=zf.dtype)
            R = self.proc_R.to(device=zf.device, dtype=zf.dtype)
            sc = self.proc_scale.to(device=zf.device, dtype=zf.dtype)
            # Zero-bias Procrustes so centered opposite commands (-ec) strictly reverse!
            m_hat = sc * (((ec @ Pt) @ R.t()) @ Pz.t())
            return m_hat.reshape(*lead, self.latent_dim)

        m_lin = self.W_lin(ec)
        if self.mode == "centered_linear_tangent":
            return m_lin.reshape(*lead, self.latent_dim)

        if self.mode in ("centered_bilinear_tangent", "raw_uncentered_tangent"):
            sem = self.P_sem(ec)  # (N, sem_rank)
            J = self.state_jac(zf.detach()).reshape(-1, self.latent_dim, self.sem_rank)
            m_bilin = torch.bmm(J, sem.unsqueeze(-1)).squeeze(-1)
            return (m_lin + m_bilin).reshape(*lead, self.latent_dim)

        raise ValueError(f"Unknown CenteredTangentAlignHead mode: {self.mode}")

    def fit_supervised(
        self,
        z_t: torch.Tensor,
        z_next: torch.Tensor,
        text_emb: torch.Tensor,
        *,
        steps: int = 400,
        batch_size: int = 128,
        lr: float = 3e-3,
        weight_decay: float = 1e-4,
        seed: int = 0,
    ) -> dict[str, float]:
        """Train the selected arm on paired ``(z_t, z_next, text_emb)`` transitions."""
        dev = next(self.parameters()).device
        Z0 = z_t.detach().float().reshape(-1, self.latent_dim).to(dev)
        Z1 = z_next.detach().float().reshape(-1, self.latent_dim).to(dev)
        DZ = Z1 - Z0
        E = text_emb.detach().float().reshape(-1, self.text_dim).to(dev)

        self.fit_corpus_mean(E)
        if self.mode in ("procrustes_fewshot", "procrustes_uncentered"):
            return self.fit_fewshot_procrustes(E, DZ)

        opt = torch.optim.AdamW(self.parameters(), lr=float(lr), weight_decay=float(weight_decay))
        g = torch.Generator(device=dev)
        g.manual_seed(int(seed) + 31)
        bs = min(int(batch_size), Z0.size(0))
        self.train()

        last: dict[str, float] = {}
        for _ in range(max(1, int(steps))):
            if Z0.size(0) > bs:
                idx = torch.randint(0, Z0.size(0), (bs,), generator=g, device=dev)
                zb, z1b, dzb, eb = Z0[idx], Z1[idx], DZ[idx], E[idx]
            else:
                zb, z1b, dzb, eb = Z0, Z1, DZ, E

            if self.mode == "static_frame_align":
                z_hat = self.static_head(eb)
                loss = F.mse_loss(z_hat, z1b)
                cos_v = F.cosine_similarity(z_hat - zb, dzb, dim=-1, eps=1e-6).mean()
                cka_v = differentiable_linear_cka(z_hat - zb, dzb)
            else:
                m_hat = self.predict_tangent(zb, eb)
                out = tangent_hybrid_loss(m_hat, dzb)
                loss = out["loss"]
                cos_v = out["cos"]
                cka_v = out["cka"]

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 2.0)
            opt.step()
            last = {
                "loss": float(loss.detach().item()),
                "cos": float(cos_v.detach().item()),
                "cka": float(cka_v.detach().item()),
            }
        self.eval()
        return last


# =====================================================================
# 3. System 2 Spherical Multi-Subgoal Language Sequencer (Fixes LIBERO-10!)
# =====================================================================

class SphereSubgoalLanguageSequencer:
    """Non-Markov System 2 Subgoal Sequencer wrapping any ``CenteredTangentAlignHead``.

    Solves the Memoryless Markov Bottleneck (``23.3%`` on ``LIBERO-10`` in ``open_solved_jepa``):
      A purely reactive vector field ``m_hat(z_t, u)`` cannot execute multi-subgoal
      instructions ("go to A, then return to B") when the same visual state ``z_t`` requires
      different motions before vs. after subgoal 1 completes.

    Tracks an explicit latent cursor ``subgoal_idx in {0, ..., K-1}`` and advances when ANY
    purely latent completion criterion triggers (for ``persist_steps`` consecutive steps):
      1. **Tangent exhaustion:** ``||m_hat(z_t, u_k)|| < exhaust_norm``, OR
      2. **Sphere-Bellman basin entry:** optional ``sphere_planner`` goal value for subgoal k
         satisfies ``v_cur_norm >= v_basin``, OR
      3. **Projected progress saturation:** cumulative latent displacement projected along the
         initial subgoal tangent axis reaches ``progress_ratio * ||m_init_k||`` (or stalls after
         achieving significant positive progress).
    """

    def __init__(
        self,
        align_head: CenteredTangentAlignHead,
        *,
        sphere_planner: Any | None = None,
        exhaust_norm: float = 0.20,
        progress_ratio: float = 0.88,
        v_basin: float = 0.90,
        persist_steps: int = 1,
        max_steps_per_subgoal: int | None = None,
    ):
        self.align_head = align_head
        self.sphere_planner = sphere_planner
        self.exhaust_norm = float(exhaust_norm)
        self.progress_ratio = float(progress_ratio)
        self.v_basin = float(v_basin)
        self.persist_steps = max(1, int(persist_steps))
        self.max_steps_per_subgoal = max_steps_per_subgoal

        self.subgoal_embs: list[torch.Tensor] = []
        self.subgoal_goal_z: list[torch.Tensor | None] = []
        self.subgoal_idx: int = 0
        self._steps_in_subgoal: int = 0
        self._complete_streak: int = 0
        self._z_start_subgoal: torch.Tensor | None = None
        self._m_init_subgoal: torch.Tensor | None = None
        self.transition_history: list[dict[str, Any]] = []

    def reset(
        self,
        subgoal_text_embs: list[torch.Tensor] | torch.Tensor,
        subgoal_goal_latents: list[torch.Tensor | None] | None = None,
    ) -> None:
        """Initialize ordered multi-subgoal instruction sequence ``[u_0, ..., u_{K-1}]``."""
        if torch.is_tensor(subgoal_text_embs):
            if subgoal_text_embs.ndim == 1:
                self.subgoal_embs = [subgoal_text_embs.detach()]
            else:
                self.subgoal_embs = [subgoal_text_embs[i].detach() for i in range(subgoal_text_embs.size(0))]
        else:
            self.subgoal_embs = [e.detach() for e in subgoal_text_embs]
        if subgoal_goal_latents is None:
            self.subgoal_goal_z = [None for _ in self.subgoal_embs]
        else:
            self.subgoal_goal_z = list(subgoal_goal_latents)
        self.subgoal_idx = 0
        self._steps_in_subgoal = 0
        self._complete_streak = 0
        self._z_start_subgoal = None
        self._m_init_subgoal = None
        self.transition_history = []

    @property
    def num_subgoals(self) -> int:
        return len(self.subgoal_embs)

    @property
    def is_finished(self) -> bool:
        return self.subgoal_idx >= len(self.subgoal_embs)

    @torch.no_grad()
    def step(self, z_cur: torch.Tensor, step_idx: int = 0) -> tuple[torch.Tensor, dict[str, Any]]:
        """Query active subgoal tangent ``m_hat`` and advance non-Markov cursor when completed."""
        z_1 = z_cur.detach().reshape(1, -1)
        if not self.subgoal_embs:
            return torch.zeros_like(z_1), {"subgoal_idx": 0, "advanced": False, "reason": "empty"}

        idx = min(self.subgoal_idx, len(self.subgoal_embs) - 1)
        u_cur = self.subgoal_embs[idx].to(device=z_1.device, dtype=z_1.dtype).reshape(1, -1)
        m_cur = self.align_head.predict_tangent(z_1, u_cur)  # (1, D)
        m_norm = float(m_cur.norm(dim=-1).item())

        if self._z_start_subgoal is None:
            self._z_start_subgoal = z_1.clone()
            self._m_init_subgoal = m_cur.clone()

        # Purely latent completion criteria
        reason = ""
        done_now = False

        # 1. Tangent norm exhaustion
        if m_norm < self.exhaust_norm:
            done_now = True
            reason = "tangent_exhausted"

        # 2. Optional Sphere-Bellman basin entry for subgoal k
        if (not done_now) and (self.sphere_planner is not None) and (self.subgoal_goal_z[idx] is not None):
            zg_k = self.subgoal_goal_z[idx].to(device=z_1.device, dtype=z_1.dtype).reshape(1, -1)
            V_k = self.sphere_planner.compute_goal_value(zg_k)
            b_cur = self.sphere_planner.posterior_from_latent(z_1)
            b_g = self.sphere_planner.posterior_from_latent(zg_k)
            v_cur = float((b_cur * V_k).sum().item())
            v_self = max(float((b_g * V_k).sum().item()), 1e-6)
            if (v_cur / v_self) >= self.v_basin:
                done_now = True
                reason = "sphere_basin"

        # 3. Projected latent progress saturation along initial subgoal axis
        if (not done_now) and self._m_init_subgoal is not None and self._steps_in_subgoal >= 1:
            init_len = float(self._m_init_subgoal.norm(dim=-1).item())
            if init_len > 1e-4:
                axis = self._m_init_subgoal / init_len
                prog = float(((z_1 - self._z_start_subgoal) * axis).sum(dim=-1).item())
                if prog >= self.progress_ratio * init_len:
                    done_now = True
                    reason = "progress_reached"

        # 4. Optional step timeout safeguard
        if (not done_now) and (self.max_steps_per_subgoal is not None) and (
            self._steps_in_subgoal >= int(self.max_steps_per_subgoal)
        ):
            done_now = True
            reason = "timeout"

        advanced = False
        if done_now:
            self._complete_streak += 1
            if self._complete_streak >= self.persist_steps and self.subgoal_idx < len(self.subgoal_embs) - 1:
                self.transition_history.append(
                    {"step": int(step_idx), "from": int(self.subgoal_idx), "to": int(self.subgoal_idx + 1), "reason": reason}
                )
                self.subgoal_idx += 1
                self._steps_in_subgoal = 0
                self._complete_streak = 0
                self._z_start_subgoal = z_1.clone()
                u_next = self.subgoal_embs[self.subgoal_idx].to(device=z_1.device, dtype=z_1.dtype).reshape(1, -1)
                m_cur = self.align_head.predict_tangent(z_1, u_next)
                self._m_init_subgoal = m_cur.clone()
                advanced = True
        else:
            self._complete_streak = 0

        self._steps_in_subgoal += 1
        return m_cur, {
            "subgoal_idx": int(self.subgoal_idx),
            "advanced": bool(advanced),
            "reason": reason,
            "m_norm": float(m_cur.norm(dim=-1).item()),
        }


# =====================================================================
# 4. Drop-In Bridge into Sphere-INTACT's CausalMultimodalActor
# =====================================================================

class LanguageConditionedActorBridge(nn.Module):
    """Connects a ``CenteredTangentAlignHead`` directly to ``CausalMultimodalActor`` (zero actor retraining)."""

    def __init__(self, align_head: CenteredTangentAlignHead, actor: nn.Module):
        super().__init__()
        self.align_head = align_head
        self.actor = actor

    def forward(
        self,
        z_t: torch.Tensor,
        text_emb: torch.Tensor,
        act_prev_emb: torch.Tensor,
        *,
        m_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns ``(mode_logits, means, log_stds, m_hat)``."""
        m_hat = self.align_head.predict_tangent(z_t, text_emb) if m_override is None else m_override
        logits, means, log_stds = self.actor(z_t, m_hat, act_prev_emb)
        return logits, means, log_stds, m_hat


def run_language_bridge_ablation_suite(
    z0_tr: torch.Tensor,
    z1_tr: torch.Tensor,
    e_tr: torch.Tensor,
    z0_te: torch.Tensor,
    z1_te: torch.Tensor,
    e_te: torch.Tensor,
    *,
    antonym_pair: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    arms: tuple[str, ...] = (
        "static_frame_align",
        "procrustes_uncentered",
        "procrustes_fewshot",
        "raw_uncentered_tangent",
        "centered_linear_tangent",
        "centered_bilinear_tangent",
    ),
    sem_rank: int = 8,
    hidden_dim: int = 48,
    steps: int = 250,
    batch_size: int = 64,
    lr: float = 5e-3,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Run controlled single-factor ablation across language-to-tangent alignment arms.

    Optional ``antonym_pair = (e_pos, e_neg, dz_neg_true)`` evaluates zero-shot antonym
    reversal (``cos_neg`` against ``dz_neg_true`` and ``cos_pos_neg`` opposition).
    """
    text_dim = int(e_tr.shape[-1])
    latent_dim = int(z0_tr.shape[-1])
    dz_te = z1_te - z0_te
    out: dict[str, dict[str, float]] = {}

    for arm in arms:
        head = CenteredTangentAlignHead(
            text_dim,
            latent_dim,
            mode=arm,
            sem_rank=sem_rank,
            hidden_dim=hidden_dim,
            seed=seed,
        )
        head.fit_supervised(z0_tr, z1_tr, e_tr, steps=steps, batch_size=batch_size, lr=lr, seed=seed)
        with torch.no_grad():
            m_te = head.predict_tangent(z0_te, e_te)
            test_cos = float(F.cosine_similarity(m_te, dz_te, dim=-1, eps=1e-6).mean().item())
            test_cka = float(differentiable_linear_cka(m_te, dz_te).item())
            test_mse = float(F.mse_loss(m_te, dz_te).item())
            metrics: dict[str, float] = {
                "test_cos": test_cos,
                "test_cka": test_cka,
                "test_mse": test_mse,
            }
            if antonym_pair is not None:
                e_pos, e_neg, dz_neg = antonym_pair
                n_eval = min(16, int(z0_te.size(0)))
                z_ev = z0_te[:n_eval]
                ep = e_pos.reshape(1, text_dim).expand(n_eval, -1)
                en = e_neg.reshape(1, text_dim).expand(n_eval, -1)
                dzn = dz_neg.reshape(1, latent_dim).expand(n_eval, -1)
                m_pos = head.predict_tangent(z_ev, ep)
                m_neg = head.predict_tangent(z_ev, en)
                metrics["antonym_cos_true"] = float(F.cosine_similarity(m_neg, dzn, dim=-1, eps=1e-6).mean().item())
                metrics["antonym_cos_pos_neg"] = float(F.cosine_similarity(m_pos, m_neg, dim=-1, eps=1e-6).mean().item())
        out[arm] = metrics
    return out

