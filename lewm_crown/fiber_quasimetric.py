"""Continuous Fiber Quasimetric Head, Multi-Horizon Subgoal-Action Prior & Prior-Guided CEM Solver.

Completes the unified Sphere-Fiber planning architecture on top of any frozen JEPA world model
(TwoRoom, Reacher, Push-T, OGBench Cube) with zero backbone retraining, zero rewards, and zero labels:

  1. ``FiberQuasimetricHead``: Asymmetric triangle-inequality quasimetric d_psi(z_a, z_b) >= 0
     (Euclidean symmetric distance + grouped max-ReLU directed asymmetric quasimetric) trained
     purely from harvested frozen trajectories (z_t, z_{t+Delta}) via temporal-step Huber
     regression, contrastive reachability InfoNCE, and expectile Bellman stitching.
     Eliminates monolithic discrete quantization limits in 5D-14D contact manipulation while
     preserving d(z, z) == 0 and d(a, c) <= d(a, b) + d(b, c) identically.
  2. ``SubgoalActionPrior``: Tiny self-supervised latent waypoint generator g(z_t, z_g) -> z_{t+H}
     plus multi-horizon Gaussian action-sequence prior pi(a_{1:H} | z_t, z_tgt) trained on the
     exact same harvested trajectories to cure CEM proposal starvation on long-horizon manipulation.
  3. ``PriorGuidedCEMSolver``: Drop-in ``stable_worldmodel`` CEMSolver replacement that seeds a
     fraction of step-0 CEM candidates from ``SubgoalActionPrior`` (automatically dialed down if
     online Fisher-Rao edge surgery has adapted the map) while scoring & refining every candidate
     identically through the frozen world model predictor at zero extra rollout cost.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FiberQuasimetricHead(nn.Module):
    """Exact triangle-inequality asymmetric temporal quasimetric d_psi(z_a, z_b) >= 0."""

    def __init__(
        self,
        latent_dim: int = 192,
        hidden_dim: int = 256,
        sym_dim: int = 32,
        asym_dim: int = 32,
        n_groups: int = 4,
        horizon_scale: float = 16.0,
        subspace_dim: int | None = None,
        seed: int = 0,
    ):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.subspace_dim = int(subspace_dim) if (subspace_dim is not None and int(subspace_dim) > 0) else 0
        self.in_dim = self.subspace_dim if self.subspace_dim > 0 else self.latent_dim
        self.hidden_dim = int(hidden_dim)
        self.sym_dim = int(sym_dim)
        self.asym_dim = int(asym_dim)
        self.n_groups = max(int(n_groups), 1)
        if self.asym_dim % self.n_groups != 0:
            self.n_groups = 1
        self.horizon_scale = float(horizon_scale)

        torch.manual_seed(int(seed))
        self.encoder = nn.Sequential(
            nn.Linear(self.in_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.sym_dim + self.asym_dim),
        )
        self.log_sym_scale = nn.Parameter(torch.tensor(-0.5, dtype=torch.float32))
        self.log_asym_scale = nn.Parameter(torch.tensor(-0.5, dtype=torch.float32))

        if self.subspace_dim > 0:
            self.register_buffer("sub_mu_z", torch.zeros(self.latent_dim, dtype=torch.float32))
            self.register_buffer("sub_P_dyn", torch.eye(self.latent_dim, self.subspace_dim, dtype=torch.float32))
            self.register_buffer("sub_inv_scale", torch.ones(self.subspace_dim, dtype=torch.float32))
            self.register_buffer("has_subspace", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("mu_z", torch.zeros(self.in_dim, dtype=torch.float32))
        self.register_buffer("std_z", torch.ones(self.in_dim, dtype=torch.float32))
        self.register_buffer("fitted", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("temporal_corr", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("ambient_temporal_corr", torch.tensor(0.0, dtype=torch.float32))

    @torch.no_grad()
    def attach_subspace(self, subspace: Any) -> None:
        """Copy fitted DynamicsSubspaceProjector buffers for self-contained SIGReg nuisance denoising."""
        if self.subspace_dim <= 0:
            return
        if int(subspace.latent_dim) != self.latent_dim or int(subspace.k_dyn) != self.subspace_dim:
            raise ValueError(
                f"Subspace shape mismatch: expected ({self.latent_dim}, {self.subspace_dim}), "
                f"got ({subspace.latent_dim}, {subspace.k_dyn})"
            )
        dev = self.mu_z.device
        self.sub_mu_z.copy_(subspace.mu_z.detach().to(dev, dtype=torch.float32))
        self.sub_P_dyn.copy_(subspace.P_dyn.detach().to(dev, dtype=torch.float32))
        self.sub_inv_scale.copy_(subspace.inv_scale.detach().to(dev, dtype=torch.float32))
        self.has_subspace.fill_(bool(getattr(subspace, "fitted", torch.tensor(True)).item()))

    def _project_raw(self, z: torch.Tensor) -> torch.Tensor:
        zf = z.float()
        if self.subspace_dim > 0 and bool(self.has_subspace.item()):
            zf = ((zf - self.sub_mu_z) @ self.sub_P_dyn) * self.sub_inv_scale
        return zf

    def encode(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Map latents z (..., D) -> (u_sym (..., sym_dim), bounded u_asym (..., asym_dim))."""
        zp = self._project_raw(z)
        zn = (zp - self.mu_z) / self.std_z.clamp_min(1e-3)
        h = self.encoder(zn)
        u_sym = h[..., : self.sym_dim]
        # Smoothly bound asymmetric coordinates to prevent -inf out-of-distribution sinks
        # while preserving exact d(z, z) == 0 and exact triangle inequality identically.
        u_asym = 3.0 * torch.tanh(h[..., self.sym_dim :] / 3.0)
        return u_sym, u_asym

    def distance_from_encoded(
        self,
        u_a: tuple[torch.Tensor, torch.Tensor],
        u_b: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Compute exact triangle-inequality quasimetric d(a, b) from pre-encoded embeddings."""
        ua_s, ua_a = u_a
        ub_s, ub_a = u_b
        # Symmetric L2 metric (exact 0 at u_a == u_b without sqrt(0) grad NaN).
        diff_s = ua_s - ub_s
        sq_s = torch.sum(diff_s * diff_s, dim=-1)
        d_sym = torch.where(sq_s > 0.0, torch.sqrt(sq_s.clamp_min(1e-12)), torch.zeros_like(sq_s))

        # Directed asymmetric MRN/IQE-style grouped max-ReLU quasimetric.
        diff_a = F.relu(ua_a - ub_a)
        g_dim = self.asym_dim // self.n_groups
        d_asym = diff_a.reshape(*diff_a.shape[:-1], self.n_groups, g_dim).amax(dim=-1).mean(dim=-1)

        s_sym = F.softplus(self.log_sym_scale)
        s_asym = F.softplus(self.log_asym_scale)
        return s_sym * d_sym + s_asym * d_asym

    def distance(self, z_a: torch.Tensor, z_b: torch.Tensor) -> torch.Tensor:
        """Compute directed quasimetric distance d_psi(z_a, z_b) with broadcasting across leading dims."""
        return self.distance_from_encoded(self.encode(z_a), self.encode(z_b))

    def pairwise_distance_matrix(self, z_a: torch.Tensor, z_b: torch.Tensor) -> torch.Tensor:
        """Compute pairwise quasimetric matrix D[i, j] = d_psi(z_a[i], z_b[j]) for (N, D), (M, D) -> (N, M)."""
        ua_s, ua_a = self.encode(z_a)
        ub_s, ub_a = self.encode(z_b)
        return self.distance_from_encoded(
            (ua_s[:, None, :], ua_a[:, None, :]),
            (ub_s[None, :, :], ub_a[None, :, :]),
        )

    def fit_from_trajectories(
        self,
        z_trajs: torch.Tensor,
        steps: int = 800,
        batch_size: int = 256,
        lr: float = 3e-3,
        nce_weight: float = 0.25,
        nce_temp: float = 5.0,
        stitch_weight: float = 0.15,
        subspace: Any = None,
        seed: int = 0,
        verbose: bool = True,
    ) -> dict[str, Any]:
        """Self-supervised training from frozen trajectories z_trajs (N_ep, T, D)."""
        t0 = time.perf_counter()
        dev = self.mu_z.device
        z_dev = z_trajs.detach().to(dev, dtype=torch.float32)
        n_ep, ep_len, lat_dim = z_dev.shape
        if lat_dim != self.latent_dim:
            raise ValueError(f"Expected latent_dim={self.latent_dim}, got {lat_dim}")
        if subspace is not None and self.subspace_dim > 0:
            self.attach_subspace(subspace)

        with torch.no_grad():
            zp_all = self._project_raw(z_dev)
            flat = zp_all.reshape(-1, self.in_dim)
            self.mu_z.copy_(flat.mean(dim=0))
            self.std_z.copy_(flat.std(dim=0).clamp_min(1e-2))

        n_tr = max(int(0.85 * n_ep), 1)
        z_tr = z_dev[:n_tr]
        z_va = z_dev[n_tr:] if n_tr < n_ep else z_dev
        rng = np.random.default_rng(int(seed) + 101)
        bs = min(int(batch_size), max(n_tr * max(ep_len - 1, 1), 32))
        opt = torch.optim.AdamW(self.parameters(), lr=float(lr), weight_decay=1e-4)

        self.train()
        final_loss, final_reg, final_nce = 0.0, 0.0, 0.0
        max_dt = max(ep_len - 1, 1)

        for step in range(1, int(steps) + 1):
            ep_idx = rng.integers(0, n_tr, size=bs)
            t1 = rng.integers(0, max_dt, size=bs)
            rem = ep_len - 1 - t1
            dt = (rng.integers(0, 10**6, size=bs) % np.maximum(rem, 1)) + 1
            t2 = np.minimum(t1 + dt, ep_len - 1)
            dt_actual = (t2 - t1).astype(np.float32)

            ep_t = torch.from_numpy(ep_idx).to(dev)
            t1_t = torch.from_numpy(t1).to(dev)
            t2_t = torch.from_numpy(t2).to(dev)
            z_a = z_tr[ep_t, t1_t]
            z_b = z_tr[ep_t, t2_t]
            y_dt = torch.from_numpy(dt_actual / self.horizon_scale).to(dev)

            opt.zero_grad(set_to_none=True)
            u_a = self.encode(z_a)
            u_b = self.encode(z_b)
            d_pos = self.distance_from_encoded(u_a, u_b)
            loss_reg = F.smooth_l1_loss(d_pos, y_dt, beta=0.15)

            # Contrastive reachability InfoNCE over short-to-medium future pairs.
            n_nce = min(bs, 96)
            d_mat = self.distance_from_encoded(
                (u_a[0][:n_nce, None, :], u_a[1][:n_nce, None, :]),
                (u_b[0][None, :n_nce, :], u_b[1][None, :n_nce, :]),
            )
            labels = torch.arange(n_nce, device=dev)
            loss_nce = F.cross_entropy(-float(nce_temp) * d_mat, labels)

            # Asymmetric expectile Bellman stitching across random cross-episode goals.
            loss_stitch = torch.zeros((), device=dev)
            if stitch_weight > 0.0 and ep_len >= 3:
                t1_nxt = torch.clamp(t1_t + 1, max=ep_len - 1)
                z_nxt = z_tr[ep_t, t1_nxt]
                perm = torch.randperm(bs, device=dev)
                u_g = (u_b[0][perm].detach(), u_b[1][perm].detach())
                d_cur_g = self.distance_from_encoded(u_a, u_g)
                with torch.no_grad():
                    u_nxt = self.encode(z_nxt)
                    d_nxt_g = self.distance_from_encoded(u_nxt, u_g)
                    bell_tgt = torch.clamp(d_nxt_g + (1.0 / self.horizon_scale), max=2.5)
                diff_b = d_cur_g - bell_tgt
                w_exp = torch.where(diff_b > 0.0, torch.full_like(diff_b, 0.85), torch.full_like(diff_b, 0.15))
                loss_stitch = (w_exp * (diff_b * diff_b)).mean()

            loss = loss_reg + float(nce_weight) * loss_nce + float(stitch_weight) * loss_stitch
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 2.0)
            opt.step()

            final_loss = float(loss.detach().item())
            final_reg = float(loss_reg.detach().item())
            final_nce = float(loss_nce.detach().item())
            if verbose and (step % max(steps // 4, 1) == 0 or step == steps):
                print(
                    f"  [FiberQM] step {step:4d}/{steps}: loss={final_loss:.4f} "
                    f"reg={final_reg:.4f} nce={final_nce:.3f} ({time.perf_counter()-t0:.1f}s)"
                )

        # Unsupervised held-out temporal correlation Corr(d_psi(z_t, z_{t+dt}), dt).
        self.eval()
        with torch.no_grad():
            n_val = z_va.shape[0]
            n_chk = min(512, max(n_val * max_dt, 32))
            ev_idx = rng.integers(0, n_val, size=n_chk)
            tv1 = rng.integers(0, max_dt, size=n_chk)
            rem_v = ep_len - 1 - tv1
            dtv = (rng.integers(0, 10**6, size=n_chk) % np.maximum(rem_v, 1)) + 1
            tv2 = np.minimum(tv1 + dtv, ep_len - 1)
            zv_a = z_va[torch.from_numpy(ev_idx).to(dev), torch.from_numpy(tv1).to(dev)]
            zv_b = z_va[torch.from_numpy(ev_idx).to(dev), torch.from_numpy(tv2).to(dev)]
            dv_pred = self.distance(zv_a, zv_b).detach().cpu().numpy().astype(np.float64)
            dv_amb = (zv_a - zv_b).norm(dim=-1).detach().cpu().numpy().astype(np.float64)
            dv_true = (tv2 - tv1).astype(np.float64)
            if np.std(dv_pred) > 1e-8 and np.std(dv_true) > 1e-8:
                t_corr = float(np.corrcoef(dv_pred, dv_true)[0, 1])
            else:
                t_corr = 0.0
            if np.std(dv_amb) > 1e-8 and np.std(dv_true) > 1e-8:
                amb_corr = float(np.corrcoef(dv_amb, dv_true)[0, 1])
            else:
                amb_corr = 0.0
            self.temporal_corr.fill_(t_corr)
            self.ambient_temporal_corr.fill_(amb_corr)
            self.fitted.fill_(True)

        return {
            "final_loss": final_loss,
            "final_reg": final_reg,
            "final_nce": final_nce,
            "temporal_corr": t_corr,
            "ambient_temporal_corr": amb_corr,
            "train_time_s": float(time.perf_counter() - t0),
        }


class SubgoalActionPrior(nn.Module):
    """Self-supervised latent waypoint generator + multi-horizon action-sequence proposal prior."""

    def __init__(
        self,
        latent_dim: int = 192,
        act_dim: int = 10,
        horizon: int = 5,
        hidden_dim: int = 256,
        subspace_dim: int | None = None,
        seed: int = 0,
    ):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.subspace_dim = int(subspace_dim) if (subspace_dim is not None and int(subspace_dim) > 0) else 0
        self.in_dim = self.subspace_dim if self.subspace_dim > 0 else self.latent_dim
        self.act_dim = int(act_dim)
        self.horizon = int(horizon)
        self.hidden_dim = int(hidden_dim)

        torch.manual_seed(int(seed))
        pair_dim = self.in_dim * 3  # [z_cur, z_tgt, z_tgt - z_cur]
        self.action_net = nn.Sequential(
            nn.Linear(pair_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, 2 * self.horizon * self.act_dim),
        )
        self.waypoint_net = nn.Sequential(
            nn.Linear(pair_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.in_dim),
        )

        if self.subspace_dim > 0:
            self.register_buffer("sub_mu_z", torch.zeros(self.latent_dim, dtype=torch.float32))
            self.register_buffer("sub_P_dyn", torch.eye(self.latent_dim, self.subspace_dim, dtype=torch.float32))
            self.register_buffer("sub_inv_scale", torch.ones(self.subspace_dim, dtype=torch.float32))
            self.register_buffer("has_subspace", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("mu_z", torch.zeros(self.in_dim, dtype=torch.float32))
        self.register_buffer("std_z", torch.ones(self.in_dim, dtype=torch.float32))
        self.register_buffer("act_min", torch.full((self.act_dim,), -3.0, dtype=torch.float32))
        self.register_buffer("act_max", torch.full((self.act_dim,), 3.0, dtype=torch.float32))
        self.register_buffer("fitted", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def attach_subspace(self, subspace: Any) -> None:
        """Copy fitted DynamicsSubspaceProjector buffers for self-contained SIGReg nuisance denoising."""
        if self.subspace_dim <= 0:
            return
        if int(subspace.latent_dim) != self.latent_dim or int(subspace.k_dyn) != self.subspace_dim:
            raise ValueError(
                f"Subspace shape mismatch: expected ({self.latent_dim}, {self.subspace_dim}), "
                f"got ({subspace.latent_dim}, {subspace.k_dyn})"
            )
        dev = self.mu_z.device
        self.sub_mu_z.copy_(subspace.mu_z.detach().to(dev, dtype=torch.float32))
        self.sub_P_dyn.copy_(subspace.P_dyn.detach().to(dev, dtype=torch.float32))
        self.sub_inv_scale.copy_(subspace.inv_scale.detach().to(dev, dtype=torch.float32))
        self.has_subspace.fill_(bool(getattr(subspace, "fitted", torch.tensor(True)).item()))

    def _project_raw(self, z: torch.Tensor) -> torch.Tensor:
        zf = z.float()
        if self.subspace_dim > 0 and bool(self.has_subspace.item()):
            zf = ((zf - self.sub_mu_z) @ self.sub_P_dyn) * self.sub_inv_scale
        return zf

    def _pair_features_proj(self, zp_cur: torch.Tensor, zp_tgt: torch.Tensor) -> torch.Tensor:
        zc = (zp_cur - self.mu_z) / self.std_z.clamp_min(1e-3)
        zt = (zp_tgt - self.mu_z) / self.std_z.clamp_min(1e-3)
        return torch.cat([zc, zt, zt - zc], dim=-1)

    def _predict_action_from_proj(self, zp_cur: torch.Tensor, zp_tgt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self._pair_features_proj(zp_cur, zp_tgt)
        out = self.action_net(feat)
        lead = feat.shape[:-1]
        out = out.reshape(*lead, 2, self.horizon, self.act_dim)
        mu = out[..., 0, :, :]
        log_std = out[..., 1, :, :].clamp(min=-3.0, max=0.5)
        std = torch.exp(log_std)
        return mu, std

    def _predict_waypoint_proj(self, zp_cur: torch.Tensor, zp_goal: torch.Tensor) -> torch.Tensor:
        feat = self._pair_features_proj(zp_cur, zp_goal)
        delta_n = self.waypoint_net(feat)
        return zp_cur + delta_n * self.std_z.clamp_min(1e-3)

    def predict_action_dist(self, z_cur: torch.Tensor, z_tgt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict Gaussian action sequence (mean, std) of shape (..., horizon, act_dim)."""
        return self._predict_action_from_proj(self._project_raw(z_cur), self._project_raw(z_tgt))

    def predict_waypoint(self, z_cur: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
        """Predict intermediate reachable waypoint ~H steps ahead in projected (in_dim) coordinates."""
        return self._predict_waypoint_proj(self._project_raw(z_cur), self._project_raw(z_goal))

    def fit_from_trajectories(
        self,
        z_trajs: torch.Tensor,
        act_trajs: torch.Tensor,
        steps: int = 800,
        batch_size: int = 256,
        lr: float = 3e-3,
        subspace: Any = None,
        seed: int = 0,
        verbose: bool = True,
    ) -> dict[str, Any]:
        """Train multi-horizon action prior and latent waypoint predictor from harvested trajectories."""
        t0 = time.perf_counter()
        dev = self.mu_z.device
        z_dev = z_trajs.detach().to(dev, dtype=torch.float32)
        a_dev = torch.nan_to_num(act_trajs.detach().to(dev, dtype=torch.float32), nan=0.0)
        n_ep, ep_len, lat_dim = z_dev.shape
        if lat_dim != self.latent_dim:
            raise ValueError(f"Expected latent_dim={self.latent_dim}, got {lat_dim}")
        H = self.horizon
        if ep_len <= H:
            raise ValueError(f"ep_len ({ep_len}) must exceed horizon ({H}) to fit SubgoalActionPrior")
        if subspace is not None and self.subspace_dim > 0:
            self.attach_subspace(subspace)

        with torch.no_grad():
            zp_all = self._project_raw(z_dev)
            flat_z = zp_all.reshape(-1, self.in_dim)
            self.mu_z.copy_(flat_z.mean(dim=0))
            self.std_z.copy_(flat_z.std(dim=0).clamp_min(1e-2))
            flat_a = a_dev.reshape(-1, self.act_dim)
            lo = torch.quantile(flat_a, 0.005, dim=0)
            hi = torch.quantile(flat_a, 0.995, dim=0)
            pad = 0.25 * (hi - lo).clamp_min(0.5)
            self.act_min.copy_(lo - pad)
            self.act_max.copy_(hi + pad)

        rng = np.random.default_rng(int(seed) + 211)
        bs = min(int(batch_size), max(n_ep * max(ep_len - H, 1), 32))
        opt = torch.optim.AdamW(self.parameters(), lr=float(lr), weight_decay=1e-4)

        self.train()
        final_act_loss, final_wp_loss = 0.0, 0.0
        max_start = ep_len - H  # valid t in [0, max_start - 1] so t + H <= ep_len - 1

        for step in range(1, int(steps) + 1):
            ep_idx = rng.integers(0, n_ep, size=bs)
            t0_arr = rng.integers(0, max_start, size=bs)
            rem = ep_len - 1 - t0_arr
            # Half exact-horizon goals (dt = H), half multi-plan goals (dt in [H, rem]).
            half = bs // 2
            dt_arr = np.empty(bs, dtype=np.int64)
            dt_arr[:half] = H
            span = np.maximum(rem[half:] - H + 1, 1)
            dt_arr[half:] = H + (rng.integers(0, 10**6, size=bs - half) % span)
            tg_arr = np.minimum(t0_arr + dt_arr, ep_len - 1)

            ep_t = torch.from_numpy(ep_idx).to(dev)
            t0_t = torch.from_numpy(t0_arr).to(dev)
            tg_t = torch.from_numpy(tg_arr).to(dev)
            zp_cur = zp_all[ep_t, t0_t]
            zp_tgt = zp_all[ep_t, tg_t]

            offsets = torch.arange(H, device=dev)[None, :]
            a_seq = a_dev[ep_t[:, None], t0_t[:, None] + offsets]  # (bs, H, act_dim)

            opt.zero_grad(set_to_none=True)
            mu_a, std_a = self._predict_action_from_proj(zp_cur, zp_tgt)
            nll_act = (0.5 * ((a_seq - mu_a) / std_a).pow(2) + torch.log(std_a)).mean()

            # Train latent waypoint generator on pairs separated by >= 2*H (or >= H+1 if short).
            wp_mask = (tg_t - t0_t) >= min(2 * H, max(H + 1, 2))
            if wp_mask.any():
                zp_wp_true = zp_all[ep_t[wp_mask], t0_t[wp_mask] + H]
                zp_wp_pred = self._predict_waypoint_proj(zp_cur[wp_mask], zp_tgt[wp_mask])
                inv_sd = 1.0 / self.std_z.clamp_min(1e-2)
                loss_wp = F.smooth_l1_loss(zp_wp_pred * inv_sd, zp_wp_true * inv_sd, beta=0.5)
            else:
                loss_wp = torch.zeros((), device=dev)

            loss = nll_act + 0.5 * loss_wp
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 2.0)
            opt.step()

            final_act_loss = float(nll_act.detach().item())
            final_wp_loss = float(loss_wp.detach().item())
            if verbose and (step % max(steps // 4, 1) == 0 or step == steps):
                print(
                    f"  [SubgoalPrior] step {step:4d}/{steps}: act_nll={final_act_loss:.4f} "
                    f"wp_loss={final_wp_loss:.4f} ({time.perf_counter()-t0:.1f}s)"
                )

        self.eval()
        self.fitted.fill_(True)
        return {
            "final_act_nll": final_act_loss,
            "final_wp_loss": final_wp_loss,
            "train_time_s": float(time.perf_counter() - t0),
        }

    @torch.no_grad()
    def propose(
        self,
        z_cur: torch.Tensor,
        z_goal: torch.Tensor,
        n_proposals: int,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Generate multi-horizon & waypoint-guided candidate action sequences -> (B, n_proposals, H, act_dim)."""
        B = int(z_cur.shape[0])
        n_p = int(n_proposals)
        if n_p <= 0:
            return torch.empty((B, 0, self.horizon, self.act_dim), device=z_cur.device, dtype=z_cur.dtype)

        zp_cur = self._project_raw(z_cur)
        zp_goal = self._project_raw(z_goal)
        zp_wp1 = self._predict_waypoint_proj(zp_cur, zp_goal)
        zp_wp2 = self._predict_waypoint_proj(zp_cur, zp_wp1)

        mu_dir, std_dir = self._predict_action_from_proj(zp_cur, zp_goal)
        mu_wp1, std_wp1 = self._predict_action_from_proj(zp_cur, zp_wp1)
        mu_wp2, std_wp2 = self._predict_action_from_proj(zp_cur, zp_wp2)

        n_dir = max(n_p // 2, 1)
        n_w1 = max((n_p - n_dir) // 2, 0)
        n_w2 = max(n_p - n_dir - n_w1, 0)

        def _sample_branch(mu: torch.Tensor, std: torch.Tensor, count: int) -> torch.Tensor:
            if count <= 0:
                return torch.empty((B, 0, self.horizon, self.act_dim), device=mu.device, dtype=mu.dtype)
            scales = torch.linspace(0.0, 1.40, steps=count, device=mu.device, dtype=mu.dtype)[None, :, None, None]
            eps = torch.randn(
                (B, count, self.horizon, self.act_dim),
                generator=generator,
                device=mu.device,
                dtype=mu.dtype,
            )
            eps[:, 0] = 0.0  # first proposal in each branch is exact mean
            std_eff = torch.clamp(std, min=0.35)
            return mu[:, None, :, :] + scales * std_eff[:, None, :, :] * eps

        parts = [
            _sample_branch(mu_dir, std_dir, n_dir),
            _sample_branch(mu_wp1, std_wp1, n_w1),
            _sample_branch(mu_wp2, std_wp2, n_w2),
        ]
        cands = torch.cat(parts, dim=1)[:, :n_p]
        lo = self.act_min.to(device=cands.device, dtype=cands.dtype)[None, None, None, :]
        hi = self.act_max.to(device=cands.device, dtype=cands.dtype)[None, None, None, :]
        return torch.clamp(cands, min=lo, max=hi).to(dtype=z_cur.dtype)


class PriorGuidedCEMSolver:
    """Drop-in stable_worldmodel CEMSolver seeded with SubgoalActionPrior proposals at zero extra rollouts."""

    def __init__(
        self,
        cost: Any,
        prior: SubgoalActionPrior | None = None,
        prior_frac: float = 0.35,
        batch_size: int = 5,
        num_samples: int = 300,
        n_steps: int = 30,
        topk: int = 30,
        var_scale: float = 1.0,
        device: str | torch.device = "cpu",
        seed: int = 0,
    ):
        self.cost = cost
        self.prior = prior
        self.prior_frac = float(prior_frac)
        self.batch_size = int(batch_size)
        self.num_samples = int(num_samples)
        self.n_steps = int(n_steps)
        self.topk = int(topk)
        self.var_scale = float(var_scale)
        self.device = torch.device(device)
        self.seed = int(seed)

        self._n_envs: int = 1
        self._action_dim: int = 1
        self._config: Any = None
        self._dtype: torch.dtype = torch.float32
        self.torch_gen = torch.Generator(device=self.device)
        self.torch_gen.manual_seed(self.seed)

    def configure(self, action_space: Any, n_envs: int, config: Any) -> None:
        self._n_envs = int(n_envs)
        self._config = config
        if hasattr(action_space, "shape") and action_space.shape is not None:
            # Official SWM WorldModelPolicy passes vectorized action_space with shape (n_envs, *single_act_shape).
            if len(action_space.shape) >= 2 and int(action_space.shape[0]) == self._n_envs:
                self._action_dim = int(np.prod(action_space.shape[1:]))
            else:
                self._action_dim = int(np.prod(action_space.shape))
        else:
            self._action_dim = 1
        model = getattr(self.cost, "model", self.cost)
        if hasattr(model, "parameters"):
            for p in model.parameters():
                if p.is_floating_point():
                    self._dtype = p.dtype
                    break

    @property
    def n_envs(self) -> int:
        return self._n_envs

    @property
    def action_dim(self) -> int:
        return self._action_dim * int(self._config.action_block)

    @property
    def horizon(self) -> int:
        return int(self._config.horizon)

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    def __call__(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return self.solve(*args, **kwargs)

    def init_action_distrib(
        self, n_envs: int, actions: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        var = self.var_scale * torch.ones([n_envs, self.horizon, self.action_dim], dtype=self.dtype)
        mean = (
            torch.zeros([n_envs, 0, self.action_dim], dtype=self.dtype)
            if actions is None
            else actions
        )
        remaining = self.horizon - mean.shape[1]
        if remaining > 0:
            new_mean = torch.zeros(
                [n_envs, remaining, self.action_dim],
                dtype=self.dtype,
                device=mean.device,
            )
            mean = torch.cat([mean, new_mean], dim=1).to(mean.device)
        return mean, var

    @torch.no_grad()
    def _encode_cur_and_goal(
        self, info_dict: dict[str, Any], start_idx: int, end_idx: int
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Extract frozen (z_cur, z_goal) for a batch slice without mutating info_dict."""
        if "emb" in info_dict and "goal_emb" in info_dict:
            zc = torch.as_tensor(info_dict["emb"][start_idx:end_idx], device=self.device, dtype=torch.float32)
            zg = torch.as_tensor(info_dict["goal_emb"][start_idx:end_idx], device=self.device, dtype=torch.float32)
            if zc.ndim == 3:
                zc = zc[:, -1, :]
            if zg.ndim == 3:
                zg = zg[:, -1, :]
            return zc, zg

        model = getattr(self.cost, "model", None)
        if model is None or "pixels" not in info_dict or "goal" not in info_dict:
            return None, None

        def _prep_frame(v: Any) -> torch.Tensor:
            t = torch.as_tensor(v[start_idx:end_idx], device=self.device)
            if t.is_floating_point():
                t = t.to(dtype=self.dtype)
            if t.ndim == 4:
                t = t.unsqueeze(1)
            elif t.ndim == 5:
                t = t[:, -1:]
            return t

        pix_cur = _prep_frame(info_dict["pixels"])
        pix_goal = _prep_frame(info_dict["goal"])
        enc_cur = model.encode({"pixels": pix_cur})["emb"][:, -1, :].float()
        enc_goal = model.encode({"pixels": pix_goal})["emb"][:, -1, :].float()
        return enc_cur, enc_goal

    @torch.inference_mode()
    def solve(self, info_dict: dict[str, Any], init_action: torch.Tensor | None = None) -> dict[str, Any]:
        start_time = time.time()
        outputs: dict[str, Any] = {"costs": [], "mean": [], "var": []}
        total_envs = len(next(iter(info_dict.values())))

        if init_action is not None:
            init_t = torch.as_tensor(init_action, device=self.device, dtype=self.dtype)
            if init_t.ndim == 2:
                init_t = init_t.unsqueeze(0)
            if init_t.shape[1] > self.horizon:
                init_t = init_t[:, : self.horizon]
        else:
            init_t = None

        mean, var = self.init_action_distrib(total_envs, init_t)
        mean = mean.to(self.device)
        var = var.to(self.device)

        # Dial down offline prior if online Fisher-Rao edge surgery has adapted the graph,
        # OR smoothly scale by unsupervised geodesic trust when global graph/fiber correlation is low!
        obj = getattr(self.cost, "objective", None)
        has_adapted = bool(getattr(obj, "has_adapted", False))
        if obj is not None and callable(getattr(obj, "geo_trust", None)):
            _, _, g_trust = obj.geo_trust()
        else:
            g_trust = 1.0
        eff_prior_frac = 0.05 if has_adapted else (self.prior_frac * float(g_trust))
        n_prior = (
            min(int(round(self.num_samples * eff_prior_frac)), max(self.num_samples - 2, 0))
            if (self.prior is not None and bool(self.prior.fitted.item()) and self.prior.horizon == self.horizon and self.prior.act_dim == self.action_dim)
            else 0
        )

        for start_idx in range(0, total_envs, self.batch_size):
            end_idx = min(start_idx + self.batch_size, total_envs)
            current_bs = end_idx - start_idx
            batch_mean = mean[start_idx:end_idx]
            batch_var = var[start_idx:end_idx]

            expanded_infos: dict[str, Any] = {}
            for k, v in info_dict.items():
                v_batch = v[start_idx:end_idx]
                if torch.is_tensor(v):
                    target_dtype = self.dtype if v_batch.is_floating_point() else None
                    v_batch = (
                        v_batch.to(device=self.device, dtype=target_dtype)
                        .unsqueeze(1)
                        .expand(current_bs, self.num_samples, *v_batch.shape[1:])
                    )
                elif isinstance(v, np.ndarray):
                    v_batch = np.repeat(v_batch[:, None, ...], self.num_samples, axis=1)
                expanded_infos[k] = v_batch

            prior_cands: torch.Tensor | None = None
            if n_prior > 0 and self.prior is not None:
                z_cur, z_goal = self._encode_cur_and_goal(info_dict, start_idx, end_idx)
                if z_cur is not None and z_goal is not None:
                    prior_cands = self.prior.propose(
                        z_cur, z_goal, n_proposals=n_prior, generator=self.torch_gen
                    ).to(device=self.device, dtype=self.dtype)

            final_batch_cost = None
            for step in range(self.n_steps):
                candidates = torch.randn(
                    current_bs,
                    self.num_samples,
                    self.horizon,
                    self.action_dim,
                    generator=self.torch_gen,
                    device=self.device,
                    dtype=self.dtype,
                )
                candidates = candidates * batch_var.unsqueeze(1) + batch_mean.unsqueeze(1)
                candidates[:, 0] = batch_mean

                if step == 0 and prior_cands is not None:
                    candidates[:, 1 : 1 + n_prior] = prior_cands

                costs = self.cost.get_cost(expanded_infos, candidates)
                topk_vals, topk_inds = torch.topk(costs, k=self.topk, dim=1, largest=False)
                batch_indices = (
                    torch.arange(current_bs, device=self.device)
                    .unsqueeze(1)
                    .expand(-1, self.topk)
                )
                topk_candidates = candidates[batch_indices, topk_inds]
                batch_mean = topk_candidates.mean(dim=1)
                batch_var = topk_candidates.std(dim=1, correction=0)
                final_batch_cost = topk_vals.mean(dim=1).cpu().tolist()

            mean[start_idx:end_idx] = batch_mean
            var[start_idx:end_idx] = batch_var
            if final_batch_cost is not None:
                outputs["costs"].extend(final_batch_cost)

        outputs["actions"] = mean.detach().cpu()
        outputs["mean"] = [mean.detach().cpu()]
        outputs["var"] = [var.detach().cpu()]
        print(f"PriorGuidedCEM solve time: {time.time() - start_time:.4f} seconds")
        return outputs
