"""Full Final Sphere-WM (v1) System-2 Drop-In Wrapper.

Composes the exact, unsimplified System-2 modules from the Sphere-WM paper
(Muskus, 2026, doi:10.5281/zenodo.25522652) behind a single drop-in interface
that attaches to any frozen JEPA encoder + predictor with zero backbone drift:

  1. ``DynamicsSubspaceProjector`` (LP2 causal dynamics subspace, strips distractors)
  2. ``FisherRaoSpherePlanner`` (action-conditioned radius-2 Fisher-Rao Sphere HMM
     S^{S-1}(2) trained with collapse-immune predictive InfoNCE + Bellman geodesics
     + <0.05 ms closed-form zero-gradient ``adapt_on_surprise`` edge surgery)
  3. ``FiberQuasimetricHead`` (triangle-inequality asymmetric IQE fiber quasimetric
     on the continuous tangent fiber R^f)
  4. ``RolloutSelfRefiner`` (rank-16 closed-form SO(D) orthogonal Procrustes rollout
     refiner, self-gated ON iff held-out MSE ratio < 0.85)
  5. ``SphereBellmanObjective`` (unsupervised ``geo_trust`` gating + coupled
     Sphere-Bellman & Fiber Quasimetric first-hitting stopping-time cost J_reach)
"""

from __future__ import annotations

import time
from typing import Any

import torch
from torch import nn

from .fiber_quasimetric import FiberQuasimetricHead
from .platonic_refiner import RolloutSelfRefiner
from .sphere_planner import (
    FisherRaoSpherePlanner,
    SphereBellmanObjective,
)

__all__ = ["SphereWMSystem2"]


class SphereWMSystem2(nn.Module):
    """Full final Sphere-WM v1 System-2 stack for any frozen JEPA world model."""

    def __init__(
        self,
        latent_dim: int,
        act_dim: int,
        *,
        n_states: int = 64,
        k_dyn: int = 32,
        n_action_bases: int = 8,
        n_act_grid: int = 8,
        gamma: float = 0.95,
        rank_k: int = 16,
        min_mse_ratio: float = 0.85,
        local_space: str = "hybrid",
        window_k: int = 2,
        surprise_thresh: float = 3.2,
        stall_ratio: float = 0.35,
        adapt_lr: float = 0.90,
        row_thresh: float = 0.015,
        seed: int = 0,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.act_dim = int(act_dim)
        self.k_dyn = min(int(k_dyn), self.latent_dim)
        self.rank_k = min(int(rank_k), self.latent_dim)
        self.min_mse_ratio = float(min_mse_ratio)
        self.window_k = max(1, int(window_k))
        self.surprise_thresh = float(surprise_thresh)
        self.stall_ratio = float(stall_ratio)
        self.adapt_lr = float(adapt_lr)
        self.row_thresh = float(row_thresh)

        self.planner = FisherRaoSpherePlanner(
            latent_dim=self.latent_dim,
            act_dim=self.act_dim,
            n_states=int(n_states),
            k_dyn=self.k_dyn,
            n_basis=int(n_action_bases),
            n_act_grid=int(n_act_grid),
            use_subspace_encoder=True,
            seed=int(seed),
        )
        self.fiber_qm = FiberQuasimetricHead(
            latent_dim=self.latent_dim,
            subspace_dim=self.k_dyn,
            seed=int(seed),
        )
        self.objective = SphereBellmanObjective(
            planner=self.planner,
            fiber_qm=self.fiber_qm,
            gamma=float(gamma),
            local_space=str(local_space),
        )
        self.refiner: RolloutSelfRefiner | None = None
        self.refiner_active: bool = False
        self.refiner_mse_ratio: float = 1.0
        self.fast_basis: torch.Tensor | None = None
        self.has_adapted: bool = False
        self.surgery_events: list[dict[str, Any]] = []
        # Paper DualSystemController K-step open-loop surprise monitor state
        self._prev_z: torch.Tensor | None = None
        self._e_hist: list[torch.Tensor] = []
        self._b_hist: list[torch.Tensor] = []
        self._a_hist: list[torch.Tensor] = []
        self._zsub_hist: list[torch.Tensor] = []
        self._stall_streak: int = 0
        self._typical_disp: float | None = None

    def fit(
        self,
        z_trajs: torch.Tensor,
        act_trajs: torch.Tensor,
        *,
        z_pred_rollouts: torch.Tensor | None = None,
        z_true_rollouts: torch.Tensor | None = None,
        sphere_steps: int = 400,
        fiber_steps: int = 450,
        batch_size: int = 64,
        seed: int = 0,
        verbose: bool = False,
    ) -> dict[str, Any]:
        """Fit the full final System-2 stack post-hoc with zero backbone drift.

        Args:
            z_trajs: `(N_ep, T, D)` frozen encoder latents from harvested trajectories.
            act_trajs: `(N_ep, T - 1, A)` or `(N_ep, T, A)` actions aligned with `z_trajs`.
            z_pred_rollouts: Optional `(N_r, H, D)` or `(N, D)` imagined rollout latents
                for fitting the self-gated rank-16 `SO(D)` Procrustes refiner.
            z_true_rollouts: Optional `(N_r, H, D)` or `(N, D)` true target latents.
        """
        t0 = time.perf_counter()
        dev = self.planner.prototypes.device
        z_dev = z_trajs.detach().to(dev, dtype=torch.float32)
        a_dev = act_trajs.detach().to(dev, dtype=torch.float32)

        # 1. Fit LP2 causal subspace + action-conditioned Fisher-Rao Sphere HMM (InfoNCE)
        sph_info = self.planner.fit_from_trajectories(
            z_dev,
            a_dev,
            steps=int(sphere_steps),
            batch_size=int(batch_size),
            seed=int(seed),
            verbose=verbose,
        )

        # 2. Attach LP2 subspace to IQE FiberQuasimetricHead & fit continuous fiber quasimetric
        self.fiber_qm.attach_subspace(self.planner.subspace)
        fib_info = self.fiber_qm.fit_from_trajectories(
            z_dev,
            steps=int(fiber_steps),
            batch_size=min(256, max(32, z_dev.size(0) * 4)),
            seed=int(seed),
            verbose=verbose,
        )

        # 3. Fit self-gated SO(D) Orthogonal Procrustes RolloutSelfRefiner on 80/20 split
        self.refiner = None
        self.refiner_active = False
        self.refiner_mse_ratio = 1.0
        ref_info: dict[str, Any] = {"active": False, "mse_ratio": 1.0}
        if z_pred_rollouts is not None and z_true_rollouts is not None:
            zp = z_pred_rollouts.detach().cpu().float()
            zt = z_true_rollouts.detach().cpu().float()
            if zp.ndim == 2:
                zp = zp.unsqueeze(1)
                zt = zt.unsqueeze(1)
            n_r = zp.size(0)
            if n_r >= 10:
                n_val = max(2, round(0.2 * n_r))
                n_tr = n_r - n_val
                H = zp.size(1)
                val_ref = RolloutSelfRefiner(
                    self.latent_dim, horizon=H, mode="procrustes_global", rank_k=self.rank_k, seed=int(seed)
                )
                val_ref.fit_rollouts(zp[:n_tr], zt[:n_tr], seed=int(seed))
                with torch.no_grad():
                    z_va_ref = val_ref(zp[n_tr:])
                    raw_mse = float((zp[n_tr:] - zt[n_tr:]).pow(2).mean().item())
                    ref_mse = float((z_va_ref - zt[n_tr:]).pow(2).mean().item())
                    raw_cos = float(
                        torch.nn.functional.cosine_similarity(
                            zp[n_tr:].reshape(-1, self.latent_dim),
                            zt[n_tr:].reshape(-1, self.latent_dim),
                            dim=-1,
                        ).mean().item()
                    )
                    ref_cos = float(
                        torch.nn.functional.cosine_similarity(
                            z_va_ref.reshape(-1, self.latent_dim),
                            zt[n_tr:].reshape(-1, self.latent_dim),
                            dim=-1,
                        ).mean().item()
                    )
                mse_ratio = ref_mse / max(raw_mse, 1e-8)
                active = bool(
                    raw_mse > 1e-6 and mse_ratio < self.min_mse_ratio and ref_cos >= raw_cos - 0.01
                )
                self.refiner_mse_ratio = float(mse_ratio)
                self.refiner_active = active
                if active:
                    full_ref = RolloutSelfRefiner(
                        self.latent_dim, horizon=H, mode="procrustes_global", rank_k=self.rank_k, seed=int(seed)
                    )
                    full_ref.fit_rollouts(zp, zt, seed=int(seed))
                    self.refiner = full_ref.to(dev)
                ref_info = {
                    "active": active,
                    "mse_ratio": round(mse_ratio, 4),
                    "raw_val_mse": round(raw_mse, 6),
                    "ref_val_mse": round(ref_mse, 6),
                    "raw_val_cos": round(raw_cos, 4),
                    "ref_val_cos": round(ref_cos, 4),
                }

        self.reset_episode()
        sph_t, fib_t, geo_t = self.objective.geo_trust(use_fiber=True)
        norm_err = float((self.planner.basis_param.detach().norm(dim=-1) - 2.0).abs().max().item())
        return {
            "fit_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "sphere": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in sph_info.items()},
            "fiber": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in fib_info.items()},
            "refiner": ref_info,
            "sph_trust": round(sph_t, 4),
            "fib_trust": round(fib_t, 4),
            "geo_trust": round(geo_t, 4),
            "sphere_norm_err": norm_err,
        }

    def reset_episode(self, keep_surgery: bool = False) -> None:
        """Reset episode-local filter buffers (and optionally ephemeral surgery weights)."""
        if not keep_surgery or self.fast_basis is None:
            self.fast_basis = self.planner.basis_param.detach().clone()
            self.has_adapted = False
            self.surgery_events = []
            self._typical_disp = None
        self._prev_z = None
        self._e_hist = []
        self._b_hist = []
        self._a_hist = []
        self._zsub_hist = []
        self._stall_streak = 0
        self.objective.reset_episode()
        if self.fast_basis is not None and self.has_adapted:
            self.objective.set_fast_basis(self.fast_basis, adapted=True)

    @torch.no_grad()
    def belief_step(
        self,
        belief: torch.Tensor | None,
        z_obs: torch.Tensor,
        act_taken: torch.Tensor | None = None,
        *,
        is_blackout: bool = False,
        obs_temp: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-step Fisher-Rao HMM belief filter with exact Proposition 4 blackout immunity.

        When ``is_blackout=True``, missing sensor emits exact ``log r_s(0) = 0``, so belief
        propagates purely through the action-conditioned Fisher-Rao transition matrix ``T(a)``
        with zero corruption.

        Returns:
            ``(b_post, b_pred)`` each of shape ``(B, S)``.
        """
        zc = z_obs.unsqueeze(0) if z_obs.ndim == 1 else z_obs
        B = zc.size(0)
        dev = self.planner.prototypes.device
        zc = zc.to(dev, dtype=torch.float32)

        if belief is None:
            b_pred = torch.full((B, self.planner.n_states), 1.0 / self.planner.n_states, device=dev)
        else:
            b_prev = belief.unsqueeze(0) if belief.ndim == 1 else belief
            b_prev = b_prev.to(dev, dtype=torch.float32)
            if act_taken is not None:
                a_t = act_taken.to(dev, dtype=torch.float32).reshape(B, self.act_dim)
                T = self.planner.action_transitions(a_t, fast_basis=self.fast_basis)  # (B, S, S)
                b_pred = torch.bmm(b_prev.unsqueeze(1), T).squeeze(1)
            else:
                T_grid = self.planner.action_transitions(self.planner.act_grid, fast_basis=self.fast_basis)
                T_avg = T_grid.mean(dim=0)
                b_pred = b_prev @ T_avg
            b_pred = b_pred.clamp_min(1e-12)
            b_pred = b_pred / b_pred.sum(dim=-1, keepdim=True)

        if is_blackout:
            # Proposition 4: missing modality emits exact log r_s(0) = 0
            return b_pred, b_pred

        e_obs = self.planner.encode_sphere(zc)
        log_r = self.planner.log_density_ratios(e_obs, use_running=True) / max(float(obs_temp), 1e-4)
        log_post = torch.log(b_pred.clamp_min(1e-12)) + log_r
        b_post = torch.softmax(log_post, dim=-1)
        return b_post, b_pred

    @torch.no_grad()
    def propose_waypoint(
        self,
        z_cur: torch.Tensor,
        z_goal: torch.Tensor,
        *,
        k_steps: int = 3,
        v_far: float = 0.72,
        v_basin: float = 0.90,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute k-step Bellman geodesic waypoint ``(z_wp, v_cur_norm)`` using live ``fast_basis``."""
        return self.planner.compute_geodesic_waypoint(
            z_cur,
            z_goal,
            fast_basis=self.fast_basis,
            gamma=self.objective.gamma,
            k_steps=int(k_steps),
            v_far=float(v_far),
            v_basin=float(v_basin),
        )

    @torch.no_grad()
    def refine_rollouts(self, pred_traj: torch.Tensor) -> torch.Tensor:
        """Apply self-gated SO(D) Orthogonal Procrustes refiner if active (exact identity otherwise)."""
        if not self.refiner_active or self.refiner is None:
            return pred_traj
        orig_shape = pred_traj.shape
        if pred_traj.ndim == 4:
            B, S_c, H, D = orig_shape
            out = self.refiner(pred_traj.reshape(B * S_c, H, D))
            return out.reshape(orig_shape)
        return self.refiner(pred_traj)

    @torch.no_grad()
    def score_rollouts(
        self,
        pred_traj: torch.Tensor,
        z_goal: torch.Tensor,
        *,
        action_candidates: torch.Tensor | None = None,
        time_eps: float = 0.005,
    ) -> torch.Tensor:
        """Score imagined rollouts `(B, S_cand, H, D)` with Platonic refinement + coupled J_reach."""
        refined = self.refine_rollouts(pred_traj)
        info: dict[str, Any] = {
            self.objective.pred_key: refined,
            self.objective.goal_key: z_goal,
        }
        if action_candidates is not None:
            info["action_candidates"] = action_candidates
        return self.objective.first_hitting_cost(info, time_eps=float(time_eps))

    @torch.no_grad()
    def online_surgery(
        self,
        b_prev: torch.Tensor,
        act_t: torch.Tensor,
        b_obs_next: torch.Tensor,
        b_pred: torch.Tensor,
        surprise_val: float,
        *,
        surprise_thresh: float = 2.0,
        adapt_lr: float = 0.70,
    ) -> tuple[bool, float]:
        """Execute <0.05 ms closed-form zero-gradient Fisher-Rao edge surgery on action basis u(a)."""
        if self.fast_basis is None:
            self.fast_basis = self.planner.basis_param.detach().clone()
        t0 = time.perf_counter()
        new_basis, adapted = self.planner.adapt_on_surprise(
            self.fast_basis,
            b_prev,
            act_t,
            b_obs_next,
            b_pred,
            surprise_val=float(surprise_val),
            surprise_thresh=float(surprise_thresh),
            adapt_lr=float(adapt_lr),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if adapted:
            self.fast_basis = new_basis
            self.has_adapted = True
            self.objective.set_fast_basis(self.fast_basis, adapted=True)
            self.surgery_events.append({"surprise": round(float(surprise_val), 4), "ms": round(elapsed_ms, 4)})
        return adapted, elapsed_ms

    @torch.no_grad()
    def observe_and_adapt(
        self,
        z_cur: torch.Tensor,
        act_taken: torch.Tensor | None = None,
        *,
        is_blackout: bool = False,
        window_k: int | None = None,
    ) -> tuple[bool, float]:
        """Exact paper K-step open-loop Fisher-Rao surprise & stall check (DualSystemController).

        Rolls the sphere belief open-loop for ``K`` steps through ``T(a)`` and compares the
        imagined open-loop distribution ``b_ol`` against the live observation ratio ``r_t``.
        When sustained stall / topology blockage is detected, executes closed-form zero-gradient
        edge surgery on ``fast_basis`` while preserving exact ``||u_i(a)||_2 = 2``.
        """
        if is_blackout:
            return False, 0.0

        dev = self.planner.prototypes.device
        z_1 = z_cur.detach().to(dev, dtype=torch.float32).reshape(1, -1)
        e_cur = self.planner.encode_sphere(z_1)
        lr = self.planner.log_density_ratios(e_cur, use_running=True)
        mt = torch.max(lr, dim=-1, keepdim=True).values
        rt = torch.exp(lr - mt)
        b_obs = rt / rt.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        z_sub_cur = self.planner.subspace.project(z_1)

        if act_taken is None or self._prev_z is None or len(self._b_hist) == 0:
            self._e_hist = [e_cur[0].detach()]
            self._b_hist = [b_obs.detach()]
            self._zsub_hist = [z_sub_cur.detach()]
            self._a_hist = []
            self._prev_z = z_1
            return False, 0.0

        a_1 = act_taken.detach().to(dev, dtype=torch.float32).reshape(1, -1)
        act_mag = float(a_1.norm(dim=-1).item())
        z_sub_prev = self.planner.subspace.project(self._prev_z)
        disp = float((z_sub_cur - z_sub_prev).norm(dim=-1).item())

        if self._typical_disp is None:
            if act_mag > 0.20 and disp > 1e-3:
                self._typical_disp = disp
        elif act_mag > 0.20 and disp > 0.6 * self._typical_disp:
            self._typical_disp = 0.9 * self._typical_disp + 0.1 * disp

        is_stall = (
            act_mag > 0.25
            and self._typical_disp is not None
            and disp < self.stall_ratio * self._typical_disp
        )

        self._a_hist.append(a_1)
        self._b_hist.append(b_obs.detach())
        self._e_hist.append(e_cur[0].detach())
        self._zsub_hist.append(z_sub_cur.detach())
        K = max(1, int(self.window_k if window_k is None else window_k))
        if len(self._a_hist) > K + 1:
            self._a_hist = self._a_hist[-(K + 1) :]
            self._b_hist = self._b_hist[-(K + 2) :]
            self._e_hist = self._e_hist[-(K + 2) :]
            self._zsub_hist = self._zsub_hist[-(K + 2) :]

        if self.fast_basis is None:
            self.fast_basis = self.planner.basis_param.detach().clone()

        adapted_now = False
        elapsed_ms = 0.0
        if len(self._a_hist) >= K:
            t0 = time.perf_counter()
            b_ol = self._b_hist[-K - 1]
            ol_steps = []
            for j in range(-K, 0):
                Tj = self.planner.action_transitions(self._a_hist[j], fast_basis=self.fast_basis)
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

            consec_stall = is_stall and (self._stall_streak >= 1)
            trig_stall = consec_stall and (tv_p > 0.20) and (a_consist > 0.60)
            trig_sustained = consec_stall and (tv_p > 0.30) and (ed_k < 0.06) and (surp_k > 1.8)
            trig_osc = (
                self.has_adapted
                and self._typical_disp is not None
                and (net_disp_k < 0.45 * self._typical_disp)
                and (tv_p > 0.25)
                and (ed_k < 0.08)
                and (surp_k > 1.8)
            )
            if trig_stall or trig_sustained or trig_osc:
                b_src = torch.cat(self._b_hist[-K - 1 :], dim=0).mean(dim=0, keepdim=True)
                new_basis, did_adapt = self.planner.adapt_on_surprise(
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
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if did_adapt:
                    self.fast_basis = new_basis
                    self.has_adapted = True
                    self.objective.set_fast_basis(self.fast_basis, adapted=True)
                    self.surgery_events.append({"surprise": round(surp_k, 4), "ms": round(elapsed_ms, 4)})
                    self._e_hist = [e_cur[0].detach()]
                    self._b_hist = [b_obs.detach()]
                    self._zsub_hist = [z_sub_cur.detach()]
                    self._a_hist = []
                    adapted_now = True

        self._stall_streak = self._stall_streak + 1 if is_stall else 0
        self._prev_z = z_1
        return adapted_now, elapsed_ms
