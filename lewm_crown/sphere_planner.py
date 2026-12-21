"""PyTorch Fisher-Rao Sphere-Bellman Planner, LP2 Subspace Objective & <0.05 ms Surgery Wrapper.

Provides drop-in ``stable_worldmodel``-compatible planning objectives and closed-form
online world-shift adaptation on top of any frozen or end-to-end JEPA latent world model
(such as Meta's 15M LeWorldModel checkpoints ``quentinll/lewm-*``):

  1. ``DynamicsSubspaceProjector`` (LP2 baseline): fits linear state dynamics A and
     extracts the top-k_dyn predictable eigenvectors, discarding isotropic Gaussian noise
     added by SIGReg in low-intrinsic-dimension environments (e.g. TwoRoom).
  2. ``FisherRaoSpherePlanner``: learns an anisotropic vMF-clustered topological graph
     on the unit sphere S^{d_s-1} with radius-2 Fisher-Rao transitions T(a) = u(a)^2 / 4,
     trained with the exact collapse-immune HMM predictive InfoNCE loss (0.0 at collapse!).
  3. ``SphereBellmanObjective``: implements ``stable_worldmodel.protocols.Objective``
     (__call__(info_dict) -> (B, S)), scoring CEM/MPPI rollouts using exact Bellman
     shortest-path potential V*(s) blended with dynamics-subspace local precision.
  4. ``OnlineSurgeryPolicyWrapper``: monitors per-step Bayesian transition surprise +
     stall count and performs <0.05 ms closed-form Fisher-Rao geodesic surgery when a
     doorway moves or gets bricked shut — zero gradient retraining, zero forgetting.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def project_to_sphere_torch(u: torch.Tensor, radius: float = 2.0, eps: float = 1e-8) -> torch.Tensor:
    """Project vectors along the last axis onto the sphere ||u||_2 = radius."""
    norm = torch.sqrt(torch.sum(u * u, dim=-1, keepdim=True).clamp_min(eps))
    return (float(radius) / norm) * u


class DynamicsSubspaceProjector(nn.Module):
    """Fits a linear transition model A and extracts top-k predictable dynamics directions.

    Strips out uninformative isotropic Gaussian dimensions enforced by SIGReg so both
    Euclidean distances (LP2 baseline) and Sphere-Bellman local refinement operate on
    the true physical manifold.
    """

    def __init__(self, latent_dim: int, k_dyn: int = 32):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.k_dyn = min(int(k_dyn), self.latent_dim)

        self.register_buffer("mu_z", torch.zeros(self.latent_dim, dtype=torch.float32))
        self.register_buffer(
            "P_dyn",
            torch.eye(self.latent_dim, self.k_dyn, dtype=torch.float32),
        )
        self.register_buffer("inv_scale", torch.ones(self.k_dyn, dtype=torch.float32))
        self.register_buffer("fitted", torch.tensor(False, dtype=torch.bool))

    @torch.no_grad()
    def fit(
        self,
        z_trajs: torch.Tensor,
        act_trajs: torch.Tensor | None = None,
        ridge: float = 1e-2,
        lag: int | None = None,
        act_weight: float = 0.5,
    ) -> torch.Tensor:
        """Fit denoised slow + causal action-effect subspace from trajectories (N_ep, T, D).

        Uses whitened lag-autocorrelation^2 + action-effect correlation with empirical
        noise-bulk shrinkage so high-dimensional isotropic AR(1) nuisance collapses out.
        """
        dev, dtp = self.mu_z.device, self.mu_z.dtype
        z_cpu = z_trajs.detach().cpu().to(dtype=torch.float64)
        D = z_cpu.shape[-1]
        if D != self.latent_dim:
            raise ValueError(f"Expected latent_dim={self.latent_dim}, got {D}")

        flat = z_cpu.reshape(-1, D)
        mu = flat.mean(dim=0)
        Zc = z_cpu - mu
        Zflat = Zc.reshape(-1, D)

        C0 = (Zflat.t() @ Zflat) / float(max(Zflat.shape[0], 1))
        C0 = 0.5 * (C0 + C0.t())
        e0, U0 = torch.linalg.eigh(C0)
        med_e0 = float(e0[: max(D // 2, 1)].median().item())
        p_over_n = float(D) / float(max(Zflat.shape[0], 1))
        lam_w = 10.0 * (p_over_n ** 2) * max(med_e0, 0.0)
        floor0 = max(float(e0.max().item()) * 1e-4, 1e-6)
        inv_sqrt_C0 = U0 @ torch.diag(1.0 / torch.sqrt(e0.clamp_min(floor0) + lam_w)) @ U0.t()

        if Zc.ndim >= 3 and Zc.shape[1] >= 2:
            eff_lag = min(4, max(int(Zc.shape[1]) // 4, 1)) if lag is None else min(int(lag), int(Zc.shape[1]) - 1)
            eff_lag = max(eff_lag, 1)
            Xl = Zc[:, :-eff_lag, :].reshape(-1, D)
            Yl = Zc[:, eff_lag:, :].reshape(-1, D)
        else:
            Xl = Zflat[:-1]
            Yl = Zflat[1:]

        C_lag = 0.5 * (Xl.t() @ Yl + Yl.t() @ Xl) / float(max(Xl.shape[0], 1))
        R_lag = inv_sqrt_C0 @ C_lag @ inv_sqrt_C0
        R_lag = 0.5 * (R_lag + R_lag.t())
        rl_e, rl_U = torch.linalg.eigh(R_lag)
        rl_pos = rl_e.clamp_min(0.0).pow(2)
        R_lag2 = rl_U @ torch.diag(rl_pos) @ rl_U.t()
        R_lag2_norm = R_lag2 / max(float(rl_pos.max().item()), 1e-8)

        if act_trajs is not None and Zc.ndim >= 3 and Zc.shape[1] >= 2:
            dZ = (Zc[:, 1:, :] - Zc[:, :-1, :]).reshape(-1, D)
            a_cpu = torch.nan_to_num(
                act_trajs[:, : Zc.shape[1] - 1, :].detach().cpu().to(dtype=torch.float64),
                nan=0.0,
            )
            A_in = a_cpu.reshape(-1, a_cpu.shape[-1])
            n_act = A_in.shape[-1]
            ata = A_in.t() @ A_in + max(float(ridge) * A_in.shape[0], 1.0) * torch.eye(n_act, dtype=torch.float64)
            aty = A_in.t() @ dZ
            try:
                Wa = torch.linalg.solve(ata, aty)
            except RuntimeError:
                Wa = torch.linalg.pinv(ata) @ aty
            E_act = A_in @ Wa
            C_act = (E_act.t() @ E_act) / float(max(E_act.shape[0], 1))
            C_act = 0.5 * (C_act + C_act.t())
            R_act = inv_sqrt_C0 @ C_act @ inv_sqrt_C0
            R_act = 0.5 * (R_act + R_act.t())
            ra_e, _ = torch.linalg.eigh(R_act)
            S_comb = R_lag2_norm + float(act_weight) * R_act / max(float(ra_e[-1].item()), 1e-8)
        else:
            S_comb = R_lag2_norm

        S_comb = 0.5 * (S_comb + S_comb.t())
        evals, evecs_w = torch.linalg.eigh(S_comb)
        evals = evals.flip(dims=[0]).clamp_min(0.0)
        evecs_w = evecs_w.flip(dims=[1])
        P_raw = inv_sqrt_C0 @ evecs_w
        P_all = P_raw / P_raw.norm(dim=0, keepdim=True).clamp_min(1e-8)

        if D >= 8:
            med_tail = float(evals[D // 4 :].median().item())
            top_ev = float(evals[0].item())
            tau = max(3.0 * med_tail, 0.06 * top_ev) if med_tail <= 0.18 * top_ev else 0.0
        else:
            tau = 0.0
        excess = torch.clamp(evals[: self.k_dyn] - tau, min=0.0)
        if float(excess.max().item()) < 1e-6:
            excess = evals[: self.k_dyn].clamp_min(1e-8)
        w_dim = torch.sqrt(excess / excess.max().clamp_min(1e-8))

        P_k = P_all[:, : self.k_dyn]
        proj = Zflat @ P_k
        col_sd = proj.std(dim=0).clamp_min(0.15)
        inv_sc = w_dim / col_sd

        self.mu_z.copy_(mu.to(device=dev, dtype=dtp))
        self.P_dyn.copy_(P_k.to(device=dev, dtype=dtp))
        self.inv_scale.copy_(inv_sc.to(device=dev, dtype=dtp))
        self.fitted.fill_(True)
        return P_all.to(device=dev, dtype=dtp)

    def project(self, z: torch.Tensor) -> torch.Tensor:
        """Project latents z (..., D) into normalized dynamics subspace (..., k_dyn)."""
        zc = z - self.mu_z
        return (zc @ self.P_dyn) * self.inv_scale


class FisherRaoSpherePlanner(nn.Module):
    """Differentiable Radius-2 Fisher-Rao Sphere Macro-Graph & Bellman Value Planner."""

    def __init__(
        self,
        latent_dim: int = 192,
        sphere_dim: int = 32,
        act_dim: int = 10,
        n_states: int = 128,
        n_basis: int = 16,
        kappa: float = 10.0,
        n_act_grid: int = 32,
        tau: float = 2.5,
        k_dyn: int = 32,
        use_subspace_encoder: bool = True,
        seed: int = 0,
    ):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.sphere_dim = int(sphere_dim)
        self.act_dim = int(act_dim)
        self.n_states = int(n_states)
        self.n_basis = int(n_basis)
        self.kappa = float(kappa)
        self.n_act_grid = int(n_act_grid)
        self.use_subspace_encoder = bool(use_subspace_encoder)

        rng = np.random.default_rng(int(seed))

        self.subspace = DynamicsSubspaceProjector(self.latent_dim, k_dyn=k_dyn)
        self.enc_proj = nn.Linear(self.latent_dim, self.sphere_dim, bias=False)
        hidden_sub = max(64, self.sphere_dim * 2)
        self.enc_sub_mlp = nn.Sequential(
            nn.Linear(self.subspace.k_dyn, hidden_sub),
            nn.SiLU(),
            nn.Linear(hidden_sub, self.sphere_dim),
        )
        hidden_full = max(128, self.sphere_dim * 2)
        self.enc_full_mlp = nn.Sequential(
            nn.Linear(self.latent_dim, hidden_full),
            nn.SiLU(),
            nn.Linear(hidden_full, self.sphere_dim),
        )

        W0 = rng.normal(size=(self.n_states, self.sphere_dim)).astype(np.float32)
        W0 /= np.linalg.norm(W0, axis=-1, keepdims=True) + 1e-8
        self.prototypes = nn.Parameter(torch.from_numpy(W0))

        self.act_net = nn.Sequential(
            nn.Linear(self.act_dim, 64),
            nn.SiLU(),
            nn.Linear(64, self.n_basis),
        )

        alpha_dir = np.full(self.n_states, float(tau) / self.n_states, dtype=np.float64)
        P0 = np.empty((self.n_basis, self.n_states, self.n_states), dtype=np.float64)
        for m in range(self.n_basis):
            for s in range(self.n_states):
                P0[m, s] = rng.dirichlet(alpha_dir)
        u0 = 2.0 * np.sqrt(np.maximum(P0, 1e-12))
        u0 /= np.sqrt(np.sum(u0 * u0, axis=-1, keepdims=True) + 1e-12)
        self.basis_param = nn.Parameter(torch.from_numpy((2.0 * u0).astype(np.float32)))

        self.register_buffer("running_log_z", torch.zeros((1, self.n_states), dtype=torch.float32))
        self.register_buffer("has_running_log_z", torch.tensor(False, dtype=torch.bool))
        self.register_buffer("act_grid", torch.zeros((self.n_act_grid, self.act_dim), dtype=torch.float32))
        self.register_buffer("temporal_corr", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("ambient_temporal_corr", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("state_centroids", torch.zeros((self.n_states, self.latent_dim), dtype=torch.float32))
        self.register_buffer("has_state_centroids", torch.tensor(False, dtype=torch.bool))

    def encode_sphere(self, z: torch.Tensor) -> torch.Tensor:
        """Project latents onto unit sphere S^{sphere_dim - 1} using subspace or full-rank encoder."""
        if self.use_subspace_encoder and bool(self.subspace.fitted.item()):
            sub = self.subspace.project(z.float())
            return F.normalize(self.enc_sub_mlp(sub), p=2, dim=-1, eps=1e-8)
        if not self.use_subspace_encoder:
            zc = z.float() - self.subspace.mu_z
            return F.normalize(self.enc_full_mlp(zc), p=2, dim=-1, eps=1e-8)
        zc = z.float() - self.subspace.mu_z
        return F.normalize(self.enc_proj(zc), p=2, dim=-1, eps=1e-8)

    def unit_prototypes(self) -> torch.Tensor:
        return F.normalize(self.prototypes, p=2, dim=-1, eps=1e-8)

    @torch.no_grad()
    def project_params(self) -> None:
        self.basis_param.copy_(project_to_sphere_torch(self.basis_param, radius=2.0))
        self.prototypes.copy_(F.normalize(self.prototypes, p=2, dim=-1, eps=1e-8))

    def action_weights(self, acts: torch.Tensor) -> torch.Tensor:
        """Map continuous action vectors (..., act_dim) to convex basis weights (..., n_basis)."""
        lead = acts.shape[:-1]
        logits = self.act_net(acts.float().reshape(-1, self.act_dim))
        return F.softmax(logits, dim=-1).reshape(*lead, self.n_basis)

    def action_transitions(self, acts: torch.Tensor, fast_basis: torch.Tensor | None = None) -> torch.Tensor:
        """Compute Fisher-Rao stochastic transition matrices T(a) of shape (..., S, S)."""
        lead = acts.shape[:-1]
        M, S = self.n_basis, self.n_states
        bp = self.basis_param if fast_basis is None else fast_basis
        alpha = self.action_weights(acts).reshape(-1, M)
        raw = (alpha @ bp.reshape(M, S * S)).reshape(*lead, S, S)
        u2 = raw * raw
        return u2 / torch.sum(u2, dim=-1, keepdim=True).clamp_min(1e-12)

    def log_density_ratios(
        self,
        e: torch.Tensor,
        use_running: bool = False,
        update_running: bool = False,
    ) -> torch.Tensor:
        """Compute vMF log density ratios log r_s(e) = kappa <e, w_s> - log Z_s."""
        lead = e.shape[:-1]
        W = self.unit_prototypes()
        e_flat = e.reshape(-1, self.sphere_dim)
        scores = self.kappa * (e_flat @ W.t())  # (N, S)

        if use_running and bool(self.has_running_log_z.item()):
            log_z = self.running_log_z
        else:
            n_ref = max(float(scores.shape[0]), 1.0)
            log_z = torch.logsumexp(scores, dim=0, keepdim=True) - math.log(n_ref)
            if update_running:
                with torch.no_grad():
                    lz_det = log_z.detach()
                    if not bool(self.has_running_log_z.item()):
                        self.running_log_z.copy_(lz_det)
                        self.has_running_log_z.fill_(True)
                    else:
                        self.running_log_z.mul_(0.95).add_(0.05 * lz_det)
        return (scores - log_z).reshape(*lead, self.n_states)

    def posterior_from_latent(self, z: torch.Tensor, obs_temp: float = 1.0) -> torch.Tensor:
        """Single-frame state posterior b_obs(z) of shape (..., S)."""
        e = self.encode_sphere(z)
        lr = self.log_density_ratios(e, use_running=True)
        return F.softmax(float(obs_temp) * lr, dim=-1)

    def forward_filter(
        self,
        z_seq: torch.Tensor,
        act_seq: torch.Tensor,
        update_running: bool = False,
        return_beliefs: bool = False,
    ):
        """Exact sequential Bayesian HMM filter + collapse-immune vMF InfoNCE loss.

        Guarantees sphere_loss == 0.0 identically on a collapsed constant embedding z_seq.
        """
        e_seq = self.encode_sphere(z_seq)  # (B, L, sphere_dim)
        log_r = self.log_density_ratios(
            e_seq, use_running=False, update_running=update_running,
        )  # (B, L, S)
        T_seq = self.action_transitions(act_seq)  # (B, L-1, S, S)

        B, L, S = log_r.shape
        lr0 = log_r[:, 0, :]
        r0 = torch.exp(lr0 - torch.max(lr0, dim=-1, keepdim=True).values)
        b = r0 / torch.sum(r0, dim=-1, keepdim=True).clamp_min(1e-12)

        usage = torch.sum(b, dim=0)
        sphere_neg_pmi = torch.zeros((), device=z_seq.device, dtype=torch.float32)
        b_list = [b] if return_beliefs else None

        for t in range(L - 1):
            b_pred = torch.bmm(b.unsqueeze(1), T_seq[:, t, :, :]).squeeze(1)
            b_pred = b_pred / torch.sum(b_pred, dim=-1, keepdim=True).clamp_min(1e-12)

            lrt = log_r[:, t + 1, :]
            mt = torch.max(lrt, dim=-1, keepdim=True).values
            rt = torch.exp(lrt - mt)
            unnorm = b_pred * rt
            c_t = torch.sum(unnorm, dim=-1)
            log_ev = mt[:, 0] + torch.log(c_t.clamp_min(1e-12))
            sphere_neg_pmi = sphere_neg_pmi - torch.mean(log_ev)
            b = unnorm / torch.sum(unnorm, dim=-1, keepdim=True).clamp_min(1e-12)
            usage = usage + torch.sum(b, dim=0)
            if return_beliefs:
                b_list.append(b)

        sphere_loss = sphere_neg_pmi / max(L - 1, 1)
        sph_pmi_bits = float((-sphere_loss.detach()).item() / math.log(2.0))
        p_bar = usage / torch.sum(usage).clamp_min(1e-12)
        ent_usage = -torch.sum(p_bar * torch.log(p_bar.clamp_min(1e-12)))

        if return_beliefs:
            return sphere_loss, ent_usage, sph_pmi_bits, torch.stack(b_list, dim=1)
        return sphere_loss, ent_usage, sph_pmi_bits

    @torch.no_grad()
    def _init_geometry_and_actions(
        self,
        z_trajs: torch.Tensor,
        act_trajs: torch.Tensor,
        seed: int = 0,
        subspace_act_weight: float = 0.5,
    ) -> None:
        P_all = self.subspace.fit(z_trajs, act_trajs=act_trajs, act_weight=subspace_act_weight)  # (D, D)
        D = self.latent_dim
        m = min(self.sphere_dim, D)
        W_enc = torch.zeros((self.sphere_dim, D), device=self.enc_proj.weight.device, dtype=self.enc_proj.weight.dtype)
        W_enc[:m, :] = P_all[:, :m].t()
        self.enc_proj.weight.copy_(W_enc)

        # Farthest-point sampling in sphere space to tile prototypes cleanly from step 0.
        z_flat = z_trajs.reshape(-1, D).to(self.enc_proj.weight.device)
        n_total = z_flat.shape[0]
        rng = np.random.default_rng(int(seed) + 17)
        idx_sub = rng.choice(n_total, size=min(2048, n_total), replace=False)
        e_sub = self.encode_sphere(z_flat[torch.from_numpy(idx_sub).to(z_flat.device)])  # (N_sub, sphere_dim)

        chosen = [0]
        sim_max = e_sub @ e_sub[0]  # cosine similarity to nearest chosen center
        for _ in range(1, self.n_states):
            nxt = int(torch.argmin(sim_max).item())
            chosen.append(nxt)
            sim_new = e_sub @ e_sub[nxt]
            sim_max = torch.maximum(sim_max, sim_new)
        W_proto = F.normalize(e_sub[torch.tensor(chosen, device=e_sub.device)], p=2, dim=-1, eps=1e-8)
        self.prototypes.copy_(W_proto)

        # Simple k-means (15 iters) on normalized actions to build canonical action primitives for Bellman VI.
        a_flat = act_trajs.reshape(-1, self.act_dim).to(device="cpu", dtype=torch.float32)
        finite_mask = torch.isfinite(a_flat).all(dim=-1)
        a_flat = a_flat[finite_mask]
        if a_flat.shape[0] == 0:
            self.act_grid.zero_()
            return
        non_zero = a_flat[a_flat.norm(dim=-1) > 1e-3]
        pool = non_zero if non_zero.shape[0] >= self.n_act_grid else a_flat
        c_idx = rng.choice(pool.shape[0], size=self.n_act_grid, replace=pool.shape[0] < self.n_act_grid)
        centers = pool[torch.from_numpy(c_idx)].clone()
        if pool.shape[0] > 4096:
            p_sub = pool[torch.from_numpy(rng.choice(pool.shape[0], size=4096, replace=False))]
        else:
            p_sub = pool
        for _ in range(15):
            dists = torch.cdist(p_sub, centers)
            assign = torch.argmin(dists, dim=-1)
            for k in range(self.n_act_grid):
                mk = assign == k
                if mk.any():
                    centers[k] = p_sub[mk].mean(dim=0)
        self.act_grid.copy_(centers.to(device=self.act_grid.device, dtype=self.act_grid.dtype))

    def fit_from_trajectories(
        self,
        z_trajs: torch.Tensor,
        act_trajs: torch.Tensor,
        steps: int = 600,
        batch_size: int = 64,
        chunk_len: int = 16,
        lr: float = 5e-3,
        lr_sphere: float = 4e-2,
        ent_weight: float = 0.005,
        subspace_act_weight: float = 0.5,
        seed: int = 0,
        verbose: bool = True,
    ) -> dict[str, Any]:
        """Train Fisher-Rao sphere planner directly on frozen world-model trajectories.

        z_trajs: (N_ep, T, latent_dim)
        act_trajs: (N_ep, T - 1, act_dim) or (N_ep, T, act_dim)
        """
        t0 = time.perf_counter()
        dev = self.prototypes.device
        self._init_geometry_and_actions(z_trajs, act_trajs, seed=seed, subspace_act_weight=subspace_act_weight)

        n_ep, ep_len, _ = z_trajs.shape
        cl = min(int(chunk_len), ep_len)
        bs = min(int(batch_size), max(n_ep * 2, 16))
        rng = np.random.default_rng(int(seed) + 41)

        fit_sub = self.use_subspace_encoder and bool(self.subspace.fitted.item())
        sphere_params = [self.basis_param]
        other_params = []
        for n, p in self.named_parameters():
            if n == "basis_param":
                continue
            if self.use_subspace_encoder:
                if n.startswith("enc_full_mlp.") or (fit_sub and n.startswith("enc_proj.")):
                    continue
            else:
                if n.startswith("enc_sub_mlp.") or n.startswith("enc_proj."):
                    continue
            other_params.append(p)
        opt_other = torch.optim.Adam(other_params, lr=float(lr))
        opt_sphere = torch.optim.Adam(sphere_params, lr=float(lr_sphere))

        z_dev = z_trajs.detach().to(dev, dtype=torch.float32)
        a_dev = torch.nan_to_num(act_trajs.detach().to(dev, dtype=torch.float32), nan=0.0)

        self.train()
        ema_pmi = 0.0
        final_loss, final_pmi, final_ent = 0.0, 0.0, 0.0
        for step in range(1, int(steps) + 1):
            ep_idx = torch.from_numpy(rng.integers(0, n_ep, size=bs)).to(dev)
            max_start = max(ep_len - cl, 0)
            starts = rng.integers(0, max_start + 1, size=bs)

            bi = torch.stack([z_dev[int(ep_idx[i]), int(starts[i]) : int(starts[i]) + cl] for i in range(bs)], dim=0)
            ba = torch.stack([a_dev[int(ep_idx[i]), int(starts[i]) : int(starts[i]) + cl - 1] for i in range(bs)], dim=0)

            opt_other.zero_grad(set_to_none=True)
            opt_sphere.zero_grad(set_to_none=True)

            sp_loss, ent_u, sp_pmi = self.forward_filter(bi, ba, update_running=True)
            ew = float(ent_weight) if (step > int(0.4 * steps) and ema_pmi >= 1.5) else 0.0
            loss = sp_loss + ew * ent_u
            loss.backward()
            torch.nn.utils.clip_grad_norm_(other_params, 2.0)
            opt_other.step()
            opt_sphere.step()
            self.project_params()

            ema_pmi = 0.9 * ema_pmi + 0.1 * sp_pmi if step > 1 else sp_pmi
            final_loss = float(sp_loss.detach().item())
            final_pmi = sp_pmi
            final_ent = float(ent_u.detach().item())

            if verbose and (step % max(steps // 4, 1) == 0 or step == steps):
                print(
                    f"  [SpherePlanner] step {step:4d}/{steps}: loss={final_loss:.3f} "
                    f"pmi={final_pmi:.2f} bits H={final_ent:.2f} ({time.perf_counter()-t0:.1f}s)"
                )

        # Estimate active states across both stratified episodes and first-64 episodes,
        # plus empirical latent centroids E[z | s] for zero-label geodesic waypoint handoff.
        with torch.no_grad():
            n_chk = min(n_ep, 64)
            strat_idx = torch.from_numpy(np.linspace(0, max(n_ep - 1, 0), n_chk, dtype=int)).to(dev)
            _, _, _, bs_strat = self.forward_filter(
                z_dev[strat_idx], a_dev[strat_idx, : ep_len - 1], update_running=False, return_beliefs=True,
            )
            counts_strat = bs_strat.reshape(-1, self.n_states).sum(dim=0)
            active_states = int((counts_strat > 2.0).sum().item())

            # Empirical latent centroid per discrete sphere state (fallback to mu_z for unvisited states)
            z_all_flat = z_dev.reshape(-1, self.latent_dim)
            b_obs_all = self.posterior_from_latent(z_all_flat, obs_temp=1.0)  # (N_tot, S)
            b_mass = b_obs_all.sum(dim=0, keepdim=True).t()  # (S, 1)
            cent = (b_obs_all.t() @ z_all_flat) / b_mass.clamp_min(1e-6)  # (S, D)
            cent = torch.where(b_mass > 1e-4, cent, self.subspace.mu_z.unsqueeze(0).expand_as(cent))
            self.state_centroids.copy_(cent.to(device=self.state_centroids.device, dtype=self.state_centroids.dtype))
            self.has_state_centroids.fill_(True)

            _, _, _, bs_first = self.forward_filter(
                z_dev[:n_chk], a_dev[:n_chk, : ep_len - 1], update_running=False, return_beliefs=True,
            )
            counts_first = bs_first.reshape(-1, self.n_states).sum(dim=0)
            active_states_first64 = int((counts_first > 2.0).sum().item())

            T_grid_chk = self.action_transitions(self.act_grid)
            diag_mean = T_grid_chk.diagonal(dim1=-2, dim2=-1).mean(dim=0)
            act_mask = counts_strat > 2.0
            mean_self_loop = (
                float(diag_mean[act_mask].mean().item()) if act_mask.any() else float(diag_mean.mean().item())
            )

            # Unsupervised temporal reachability calibration:
            # compare Corr(log V_norm(z_t, z_{T-1}), -(T-1-t)) against raw Euclidean Corr(-||z_t - z_{T-1}||, -(T-1-t)).
            n_tc = min(n_ep, 32)
            tc_idx = torch.from_numpy(np.linspace(0, max(n_ep - 1, 0), n_tc, dtype=int)).to(dev)
            z_tc = z_dev[tc_idx]  # (n_tc, ep_len, D)
            z_tc_goal = z_tc[:, -1, :]
            V_tc = self.compute_goal_value(z_tc_goal, gamma=0.95, n_iters=60)
            b_tc = self.posterior_from_latent(z_tc, obs_temp=1.0)  # (n_tc, ep_len, S)
            v_tc = (b_tc * V_tc[:, None, :]).sum(dim=-1).clamp_min(1e-6)  # (n_tc, ep_len)
            v_tc_self = v_tc[:, -1:].clamp_min(1e-4)
            log_vn = torch.log((v_tc[:, :-1] / v_tc_self).clamp(min=1e-6, max=1.0)).detach().cpu().numpy().reshape(-1)
            neg_amb = (-(z_tc[:, :-1, :] - z_tc[:, -1:, :]).norm(dim=-1)).detach().cpu().numpy().reshape(-1)
            neg_dt = np.tile(-np.arange(ep_len - 1, 0, -1, dtype=np.float64), n_tc)
            if len(log_vn) >= 4 and np.std(log_vn) > 1e-8 and np.std(neg_dt) > 1e-8:
                sph_t_corr = float(np.corrcoef(log_vn, neg_dt)[0, 1])
            else:
                sph_t_corr = 0.0
            if len(neg_amb) >= 4 and np.std(neg_amb) > 1e-8 and np.std(neg_dt) > 1e-8:
                amb_t_corr = float(np.corrcoef(neg_amb, neg_dt)[0, 1])
            else:
                amb_t_corr = 0.0
            self.temporal_corr.fill_(sph_t_corr)
            self.ambient_temporal_corr.fill_(amb_t_corr)

        self.eval()
        return {
            "final_loss": final_loss,
            "final_pmi": final_pmi,
            "final_ent_usage": final_ent,
            "active_states": active_states,
            "active_states_rand64": active_states,
            "active_states_first64": active_states_first64,
            "mean_self_loop": mean_self_loop,
            "temporal_corr": sph_t_corr,
            "ambient_temporal_corr": amb_t_corr,
            "train_time_s": float(time.perf_counter() - t0),
        }

    @torch.no_grad()
    def compute_goal_value(
        self,
        z_goal: torch.Tensor,
        fast_basis: torch.Tensor | None = None,
        gamma: float = 0.97,
        n_iters: int = 80,
        edge_thresh: float = 0.03,
    ) -> torch.Tensor:
        """Vectorized batched Bellman value iteration across the pruned sphere macro-graph -> (B, S)."""
        if z_goal.ndim == 1:
            zg = z_goal.unsqueeze(0)
        elif z_goal.ndim == 3:
            zg = z_goal[:, -1, :]
        else:
            zg = z_goal

        e_g = self.encode_sphere(zg)
        lr_g = self.log_density_ratios(e_g, use_running=True)  # (B, S)
        r_norm = torch.exp(lr_g - torch.max(lr_g, dim=-1, keepdim=True).values)
        r_term = torch.where(r_norm >= 0.45, r_norm.pow(3), torch.zeros_like(r_norm))
        max_mask = r_norm >= (torch.max(r_norm, dim=-1, keepdim=True).values - 1e-6)
        has_term = r_term.sum(dim=-1, keepdim=True) > 1e-8
        r_term = torch.where(has_term, r_term, max_mask.to(r_term.dtype))

        T_grid = self.action_transitions(self.act_grid, fast_basis=fast_basis)  # (A, S, S)
        T_clean = torch.where(T_grid >= float(edge_thresh), T_grid, torch.zeros_like(T_grid))
        rs = T_clean.sum(dim=-1, keepdim=True)
        T_clean = torch.where(rs > 1e-6, T_clean / rs.clamp_min(1e-6), T_grid)

        V = r_term
        g = float(gamma)
        for _ in range(int(n_iters)):
            Q = torch.einsum("aij,bj->abi", T_clean, V)  # (A, B, S)
            V = torch.maximum(r_term, g * torch.max(Q, dim=0).values)
        return V  # (B, S)

    @torch.no_grad()
    def compute_geodesic_waypoint(
        self,
        z_cur: torch.Tensor,
        z_goal: torch.Tensor,
        *,
        fast_basis: torch.Tensor | None = None,
        gamma: float = 0.95,
        n_iters: int = 80,
        k_steps: int = 3,
        v_far: float = 0.72,
        v_basin: float = 0.90,
        obs_temp: float = 1.0,
        edge_thresh: float = 0.03,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Roll forward ``k_steps`` greedy Bellman steps on the sphere graph -> latent waypoint ``(z_wp, v_cur_norm)``.

        When ``z_cur`` is already inside the goal basin (``v_cur_norm >= v_basin``) or centroids are
        unfitted, hands off smoothly to the exact ``z_goal``.
        """
        single = z_cur.ndim == 1
        zc = z_cur.unsqueeze(0) if single else z_cur
        zg = z_goal.unsqueeze(0) if z_goal.ndim == 1 else (z_goal[:, -1, :] if z_goal.ndim == 3 else z_goal)
        B = zc.size(0)
        if not bool(self.has_state_centroids.item()):
            vn = torch.ones((B,), device=zc.device, dtype=zc.dtype)
            return (zg[0] if single else zg), (vn[0] if single else vn)

        V = self.compute_goal_value(zg, fast_basis=fast_basis, gamma=gamma, n_iters=n_iters, edge_thresh=edge_thresh)
        b_goal = self.posterior_from_latent(zg, obs_temp=obs_temp)
        v_self = (b_goal * V).sum(dim=-1, keepdim=True).clamp_min(1e-4)  # (B, 1)
        b = self.posterior_from_latent(zc, obs_temp=obs_temp)  # (B, S)
        v_cur_norm = ((b * V).sum(dim=-1, keepdim=True) / v_self).clamp(1e-6, 1.0)  # (B, 1)

        T_grid = self.action_transitions(self.act_grid, fast_basis=fast_basis)  # (A, S, S)
        T_clean = torch.where(T_grid >= float(edge_thresh), T_grid, torch.zeros_like(T_grid))
        rs = T_clean.sum(dim=-1, keepdim=True)
        T_clean = torch.where(rs > 1e-6, T_clean / rs.clamp_min(1e-6), T_grid)

        b_wp = b
        b_arange = torch.arange(B, device=zc.device)
        for _ in range(max(1, int(k_steps))):
            # Next belief for every action primitive: (B, A, S)
            b_next = torch.einsum("bi,aij->baj", b_wp, T_clean)
            q_val = (b_next * V[:, None, :]).sum(dim=-1)  # (B, A)
            best_a = q_val.argmax(dim=-1)  # (B,)
            b_step = b_next[b_arange, best_a]  # (B, S)
            b_step = b_step / b_step.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            # Only advance if Bellman value strictly increases (stops cleanly at goal state)
            v_old = (b_wp * V).sum(dim=-1, keepdim=True)
            v_new = (b_step * V).sum(dim=-1, keepdim=True)
            b_wp = torch.where(v_new > v_old + 1e-5, b_step, b_wp)

        z_wp_raw = (b_wp @ self.state_centroids.to(device=b_wp.device, dtype=b_wp.dtype)).to(dtype=zc.dtype)
        alpha = torch.clamp((v_cur_norm - float(v_far)) / max(float(v_basin - v_far), 0.05), 0.0, 1.0).to(dtype=zc.dtype)
        z_tgt = (1.0 - alpha) * z_wp_raw + alpha * zg
        z_tgt = torch.where((v_cur_norm >= float(v_basin)).to(dtype=torch.bool), zg, z_tgt)
        vn_out = v_cur_norm.squeeze(-1).to(dtype=zc.dtype)
        return (z_tgt[0] if single else z_tgt), (vn_out[0] if single else vn_out)

    @torch.no_grad()
    def adapt_on_surprise(
        self,
        fast_basis: torch.Tensor,
        b_prev: torch.Tensor,
        act_t: torch.Tensor,
        b_obs_next: torch.Tensor,
        b_pred: torch.Tensor | None,
        surprise_val: float,
        surprise_thresh: float = 2.0,
        adapt_lr: float = 0.70,
        row_thresh: float = 0.03,
    ) -> tuple[torch.Tensor, bool]:
        """<0.05 ms closed-form Fisher-Rao edge surgery on the radius-2 sphere!"""
        if float(surprise_val) < float(surprise_thresh):
            return fast_basis, False

        b_p = b_prev.reshape(1, self.n_states).detach()
        if float(torch.max(b_p).item()) < 0.15:
            return fast_basis, False

        alpha = self.action_weights(act_t.reshape(1, self.act_dim))[0]  # (M,)
        b_n = b_obs_next.reshape(1, self.n_states).detach()
        b_ref = b_pred.reshape(1, self.n_states).detach() if b_pred is not None else None

        m_mask = (alpha > 0.05).to(fast_basis.dtype)[:, None, None]
        row_mask = (b_p[0] > float(row_thresh)).to(fast_basis.dtype)[None, :, None]
        edit_mask = m_mask * row_mask

        u_base = fast_basis
        if b_ref is not None:
            ref_mask = (
                (b_ref[0] > 0.015)
                & (b_n[0] < 0.06)
                & ((b_p[0] < 0.06) | (b_ref[0] > 3.0 * b_p[0]))
            ).to(fast_basis.dtype)[None, None, :]
            u_cut = fast_basis * (1.0 - 0.98 * row_mask * ref_mask)
            u_base = torch.where(row_mask > 0.5, project_to_sphere_torch(u_cut, radius=2.0), fast_basis)

        u_obs = 2.0 * torch.sqrt(b_n[0].clamp_min(1e-12))[None, None, :]
        w_m = (float(adapt_lr) * (alpha / torch.max(alpha).clamp_min(1e-6)))[:, None, None]
        u_edited = (1.0 - 0.5 * w_m) * u_base + w_m * u_obs
        u_proj = project_to_sphere_torch(u_edited, radius=2.0)

        new_bp = torch.where(edit_mask > 0.5, u_proj, u_base)
        return new_bp, True


def _extract_goal_last(goal_emb: torch.Tensor, B: int) -> torch.Tensor:
    """Normalize goal_emb across both SWM (B, T_g, D) and LeWM (B, S, T_g, D) layouts -> (B, D)."""
    if goal_emb.ndim == 2:
        return goal_emb
    if goal_emb.ndim == 3:
        return goal_emb[:, -1, :]
    if goal_emb.ndim == 4:
        return goal_emb[:, 0, -1, :]
    raise ValueError(f"Unsupported goal_emb shape {tuple(goal_emb.shape)}")


class LP2SubspaceObjective(nn.Module):
    """Post-hoc LP2 baseline objective: Goal MSE restricted to the clean dynamics subspace."""

    def __init__(
        self,
        subspace: DynamicsSubspaceProjector,
        pred_key: str = "predicted_emb",
        goal_key: str = "goal_emb",
        reduction: str = "sum",
    ):
        super().__init__()
        self.subspace = subspace
        self.pred_key = pred_key
        self.goal_key = goal_key
        self.reduction = reduction

    def forward(self, info_dict: dict[str, Any]) -> torch.Tensor:
        pred_emb = info_dict[self.pred_key]  # (B, S, T_total, D)
        B = pred_emb.shape[0]
        z_term = pred_emb[:, :, -1, :]
        z_goal = _extract_goal_last(info_dict[self.goal_key], B).detach()

        zp_term = self.subspace.project(z_term)
        zp_goal = self.subspace.project(z_goal)[:, None, :]
        err = (zp_term - zp_goal).pow(2)
        return err.sum(dim=-1) if self.reduction == "sum" else err.mean(dim=-1)


class SphereBellmanObjective(nn.Module):
    """Drop-in ``stable_worldmodel`` Objective combining Sphere-Graph Bellman potential & local precision."""

    def __init__(
        self,
        planner: FisherRaoSpherePlanner,
        w_geo: float = 1.0,
        w_loc: float = 0.12,
        w_traj: float = 0.20,
        gamma: float = 0.95,
        n_iters: int = 80,
        obs_temp: float = 1.0,
        pred_key: str = "predicted_emb",
        goal_key: str = "goal_emb",
        local_space: str = "ambient",
        v_far: float = 0.72,
        v_basin: float = 0.90,
        w_loc_near: float = 2.0,
        fiber_qm: Any = None,
        w_fiber: float = 1.25,
        d_far: float = 0.45,
        d_basin: float = 0.18,
    ):
        super().__init__()
        self.planner = planner
        self.w_geo = float(w_geo)
        self.w_loc = float(w_loc)
        self.w_traj = float(w_traj)
        self.gamma = float(gamma)
        self.n_iters = int(n_iters)
        self.obs_temp = float(obs_temp)
        self.pred_key = pred_key
        self.goal_key = goal_key
        self.local_space = str(local_space)
        self.v_far = float(v_far)
        self.v_basin = float(v_basin)
        self.w_loc_near = float(w_loc_near)
        self.fiber_qm = fiber_qm
        self.w_fiber = float(w_fiber)
        self.d_far = float(d_far)
        self.d_basin = float(d_basin)

        self.fast_basis: torch.Tensor | None = None
        self.has_adapted: bool = False
        self._basis_version: int = 0
        self._cache_goal: torch.Tensor | None = None
        self._cache_basis_version: int = -1
        self._cache_V: torch.Tensor | None = None
        self._cache_v_self: torch.Tensor | None = None

    def reset_episode(self) -> None:
        self.fast_basis = None
        self.has_adapted = False
        self._basis_version += 1
        self._cache_goal = None
        self._cache_V = None
        self._cache_v_self = None

    def set_fast_basis(self, fast_basis: torch.Tensor | None, adapted: bool = True) -> None:
        self.fast_basis = fast_basis
        self.has_adapted = bool(adapted) and (fast_basis is not None)
        self._basis_version += 1
        self._cache_V = None
        self._cache_v_self = None

    def _get_goal_value_and_self(self, z_goal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self._cache_V is not None
            and self._cache_v_self is not None
            and self._cache_basis_version == self._basis_version
            and self._cache_goal is not None
            and self._cache_goal.shape == z_goal.shape
            and self._cache_goal.device == z_goal.device
            and torch.equal(self._cache_goal, z_goal)
        ):
            return self._cache_V, self._cache_v_self

        V = self.planner.compute_goal_value(
            z_goal, fast_basis=self.fast_basis, gamma=self.gamma, n_iters=self.n_iters,
        )
        b_goal = self.planner.posterior_from_latent(z_goal, obs_temp=self.obs_temp)
        v_self = (b_goal * V).sum(dim=-1, keepdim=True).clamp_min(1e-4)
        self._cache_goal = z_goal.detach().clone()
        self._cache_basis_version = self._basis_version
        self._cache_V = V
        self._cache_v_self = v_self
        return V, v_self

    def _get_goal_value(self, z_goal: torch.Tensor) -> torch.Tensor:
        V, _ = self._get_goal_value_and_self(z_goal)
        return V

    def forward(self, info_dict: dict[str, Any]) -> torch.Tensor:
        pred_emb = info_dict[self.pred_key]  # (B, S_cand, T_total, D)
        B, S_cand, T_tot, _ = pred_emb.shape
        z_goal = _extract_goal_last(info_dict[self.goal_key], B).detach()
        V, v_self = self._get_goal_value_and_self(z_goal)  # (B, n_states), (B, 1)

        act_cand = info_dict.get("action_candidates")
        if act_cand is not None:
            T_plan = int(act_cand.shape[2])
            start = max(T_tot - T_plan - 1, 0)
        else:
            T_plan = T_tot
            start = 0

        z_plan = pred_emb[:, :, -T_plan:, :] if act_cand is not None else pred_emb
        b_obs_all = self.planner.posterior_from_latent(z_plan, obs_temp=self.obs_temp)

        if self.has_adapted and self.fast_basis is not None and act_cand is not None:
            # Selective Geodesic Surgery Rollout: keep frozen predictor beliefs in unedited open
            # space while gating onto fast_basis transitions (plus blocked-edge penalty) where edited.
            T_orig = self.planner.action_transitions(act_cand, fast_basis=None)
            T_fast = self.planner.action_transitions(act_cand, fast_basis=self.fast_basis)
            row_diff = 0.5 * torch.abs(T_orig - T_fast).sum(dim=-1)
            b = self.planner.posterior_from_latent(pred_emb[:, :, start, :], obs_temp=self.obs_temp)
            b_steps = []
            blocked_pen = torch.zeros((B, S_cand), device=pred_emb.device, dtype=pred_emb.dtype)
            for k in range(T_plan):
                b_p = torch.einsum("bsi,bsij->bsj", b, T_fast[:, :, k])
                b_p = b_p / b_p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                ed_deg = torch.sum(b * row_diff[:, :, k], dim=-1)
                cut_mat = torch.clamp(T_orig[:, :, k] - T_fast[:, :, k], min=0.0)
                cut_mass = torch.einsum("bsi,bsij,bsj->bs", b, cut_mat, b_obs_all[:, :, k])
                gate = torch.clamp(ed_deg * 2.5 + cut_mass * 5.0, 0.0, 1.0).unsqueeze(-1)
                b = (1.0 - gate) * b_obs_all[:, :, k] + gate * b_p
                b = b / b.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                b_steps.append(b)
                blocked_pen = blocked_pen + cut_mass
            b_all = torch.stack(b_steps, dim=2)  # (B, S_cand, T_plan, n_states)
        else:
            b_all = b_obs_all
            blocked_pen = 0.0

        b_term = b_all[:, :, -1, :]  # (B, S_cand, n_states)
        v_term = torch.sum(b_term * V[:, None, :], dim=-1).clamp_min(1e-6)
        v_term_norm = (v_term / v_self).clamp(min=1e-6, max=1.0)

        v_traj = torch.sum(b_all * V[:, None, None, :], dim=-1).clamp_min(1e-6)
        v_traj_norm = (v_traj / v_self[:, :, None]).clamp(min=1e-6, max=1.0)

        v_cap = 0.94 if self.has_adapted else self.v_basin
        log_cap = math.log(max(min(v_cap, 0.999), 0.1))
        cost_geo = torch.relu(log_cap - torch.log(v_term_norm))
        cost_traj = torch.relu(log_cap - torch.log(v_traj_norm)).mean(dim=-1)

        use_fiber = (
            (self.fiber_qm is not None)
            and (not self.has_adapted)
            and bool(getattr(self.fiber_qm, "fitted", torch.tensor(True)).item())
        )
        sph_trust, fib_trust, geo_trust = self.geo_trust(use_fiber=use_fiber)

        z_term = pred_emb[:, :, -1, :]
        if self.local_space == "subspace":
            cost_loc = (self.planner.subspace.project(z_term) - self.planner.subspace.project(z_goal)[:, None, :]).pow(2).mean(dim=-1)
        elif self.local_space == "hybrid":
            c_sub = (self.planner.subspace.project(z_term) - self.planner.subspace.project(z_goal)[:, None, :]).pow(2).mean(dim=-1)
            c_amb = (z_term - z_goal[:, None, :]).pow(2).mean(dim=-1)
            # In high-trust low-DOF mazes (TwoRoom: geo_trust=1.0), uses 100% denoised subspace;
            # in low-trust high-DOF contact tasks (Push-T: geo_trust~0.24), preserves exact ambient precision!
            w_sub = 1.0 if self.has_adapted else geo_trust
            cost_loc = w_sub * c_sub + (1.0 - w_sub) * c_amb
        else:
            cost_loc = (z_term - z_goal[:, None, :]).pow(2).mean(dim=-1)

        z_cur_obs = pred_emb[:, :, start, :] if (act_cand is not None and T_tot > T_plan) else pred_emb[:, :, 0, :]
        v_cur = (self.planner.posterior_from_latent(z_cur_obs, obs_temp=self.obs_temp) * V[:, None, :]).sum(dim=-1)
        v_cur_norm = (v_cur / v_self).clamp(min=1e-6, max=1.0).mean(dim=1, keepdim=True)

        if self.has_adapted:
            alpha = torch.clamp((v_cur_norm - 0.82) / 0.12, 0.0, 1.0)
            w_loc_eff = self.w_loc_near * alpha
            w_geo_eff = self.w_geo
            w_traj_eff = self.w_traj
            return w_geo_eff * cost_geo + w_traj_eff * cost_traj + w_loc_eff * cost_loc + 4.0 * blocked_pen

        alpha_sph = torch.clamp((v_cur_norm - self.v_far) / max(self.v_basin - self.v_far, 0.05), 0.0, 1.0)
        if not use_fiber:
            if self.local_space == "hybrid":
                alpha = (1.0 - sph_trust) + sph_trust * alpha_sph
                w_loc_eff = self.w_loc + (self.w_loc_near - self.w_loc) * alpha
                w_geo_eff = sph_trust * self.w_geo * (1.0 - 0.85 * alpha)
                w_traj_eff = sph_trust * self.w_traj * (1.0 - 0.85 * alpha)
            else:
                w_loc_eff = self.w_loc + (self.w_loc_near - self.w_loc) * alpha_sph
                w_geo_eff = self.w_geo * (1.0 - 0.85 * alpha_sph)
                w_traj_eff = self.w_traj * (1.0 - 0.85 * alpha_sph)
            return w_geo_eff * cost_geo + w_traj_eff * cost_traj + w_loc_eff * cost_loc + 4.0 * blocked_pen

        # Unified Sphere + Continuous Fiber Quasimetric Geodesic Objective:
        # All mixing weights depend strictly on candidate-invariant (v_cur_norm, d_cur, trust) -> zero repulsive barriers!
        u_goal = self.fiber_qm.encode(z_goal)  # ((B, ds), (B, da))
        u_cur = self.fiber_qm.encode(z_cur_obs.mean(dim=1))
        d_cur = self.fiber_qm.distance_from_encoded(u_cur, u_goal).unsqueeze(-1)  # (B, 1)
        alpha_fib = torch.clamp((self.d_far - d_cur) / max(self.d_far - self.d_basin, 0.05), 0.0, 1.0)
        # Enter local refinement only when TRUSTED geodesic heads indicate we are outside the goal basin:
        # an untrusted head (e.g. fib_trust == 0 on Cube) has alpha_*_eff == 1.0 and NEVER vetoes local precision!
        alpha_sph_eff = (1.0 - sph_trust) + sph_trust * alpha_sph
        alpha_fib_eff = (1.0 - fib_trust) + fib_trust * alpha_fib
        alpha = torch.minimum(alpha_sph_eff, alpha_fib_eff)

        u_plan = self.fiber_qm.encode(z_plan)
        ug_plan = (u_goal[0][:, None, None, :], u_goal[1][:, None, None, :])
        d_plan = self.fiber_qm.distance_from_encoded(u_plan, ug_plan)  # (B, S_cand, T_plan)
        cost_fiber_term = d_plan[:, :, -1]
        cost_fiber_traj = d_plan.mean(dim=-1)

        w_loc_eff = self.w_loc + (self.w_loc_near - self.w_loc) * alpha
        w_geo_eff = sph_trust * self.w_geo * (1.0 - 0.85 * alpha)
        w_traj_eff = sph_trust * self.w_traj * (1.0 - 0.85 * alpha)
        w_fiber_eff = fib_trust * self.w_fiber * (1.0 - 0.80 * alpha)

        return (
            w_geo_eff * cost_geo
            + w_traj_eff * cost_traj
            + w_fiber_eff * (cost_fiber_term + 0.20 * cost_fiber_traj)
            + w_loc_eff * cost_loc
            + 4.0 * blocked_pen
        )

    def first_hitting_cost(
        self,
        info_dict: dict[str, Any],
        *,
        time_eps: float = 0.005,
    ) -> torch.Tensor:
        """Exact Bellman first-hitting stopping-time objective:

            J_reach(z_{1:H}, z_g) = min_{t in 1..H} ( d_S2(z_t, z_g) + eps_scale * t )

        Simultaneously:
          1. Eliminates the receding-horizon Zeno backwards-step paradox (arriving at t=1 strictly
             beats walking backwards and arriving at t=H, with zero post-goal drift penalty).
          2. Leaves non-myopic detours (e.g., orbiting behind a block on t=1..4 before pushing it
             to the goal on t=5..8) 100% unconstrained, with zero task-specific switches.
          3. Naturally avoids late-horizon stochastic smearing by locking onto the sharpest
             reachable step along the rollout.
        """
        pred_emb = info_dict[self.pred_key]  # (B, S_cand, T_total, D)
        B, S_cand, T_tot, _ = pred_emb.shape
        z_goal = _extract_goal_last(info_dict[self.goal_key], B).detach()
        V, v_self = self._get_goal_value_and_self(z_goal)

        act_cand = info_dict.get("action_candidates")
        if act_cand is not None:
            T_plan = int(act_cand.shape[2])
            start = max(T_tot - T_plan - 1, 0)
            z_plan = pred_emb[:, :, -T_plan:, :]
        else:
            T_plan = T_tot
            start = 0
            z_plan = pred_emb

        b_all = self.planner.posterior_from_latent(z_plan, obs_temp=self.obs_temp)
        v_traj = torch.sum(b_all * V[:, None, None, :], dim=-1).clamp_min(1e-6)
        v_traj_norm = (v_traj / v_self[:, :, None]).clamp(min=1e-6, max=1.0)
        v_cap = 0.94 if self.has_adapted else self.v_basin
        log_cap = math.log(max(min(v_cap, 0.999), 0.1))
        cost_geo_step = torch.relu(log_cap - torch.log(v_traj_norm))  # (B, K, H)

        use_fiber = (
            (self.fiber_qm is not None)
            and (not self.has_adapted)
            and bool(getattr(self.fiber_qm, "fitted", torch.tensor(True)).item())
        )
        sph_trust, fib_trust, geo_trust = self.geo_trust(use_fiber=use_fiber)

        if self.local_space == "subspace":
            cost_loc_step = (
                self.planner.subspace.project(z_plan)
                - self.planner.subspace.project(z_goal)[:, None, None, :]
            ).pow(2).mean(dim=-1)
        elif self.local_space == "hybrid":
            c_sub = (
                self.planner.subspace.project(z_plan)
                - self.planner.subspace.project(z_goal)[:, None, None, :]
            ).pow(2).mean(dim=-1)
            c_amb = (z_plan - z_goal[:, None, None, :]).pow(2).mean(dim=-1)
            w_sub = 1.0 if self.has_adapted else geo_trust
            cost_loc_step = w_sub * c_sub + (1.0 - w_sub) * c_amb
        else:
            cost_loc_step = (z_plan - z_goal[:, None, None, :]).pow(2).mean(dim=-1)

        z_cur_obs = pred_emb[:, :, start, :] if (act_cand is not None and T_tot > T_plan) else pred_emb[:, :, 0, :]
        v_cur = (self.planner.posterior_from_latent(z_cur_obs, obs_temp=self.obs_temp) * V[:, None, :]).sum(dim=-1)
        v_cur_norm = (v_cur / v_self).clamp(min=1e-6, max=1.0).mean(dim=1, keepdim=True)
        alpha_sph = torch.clamp((v_cur_norm - self.v_far) / max(self.v_basin - self.v_far, 0.05), 0.0, 1.0)

        if not use_fiber:
            alpha = (1.0 - sph_trust) + sph_trust * alpha_sph
            w_loc_eff = self.w_loc + (self.w_loc_near - self.w_loc) * alpha
            w_geo_eff = sph_trust * self.w_geo * (1.0 - 0.85 * alpha)
            d_step = w_geo_eff[:, :, None] * cost_geo_step + w_loc_eff[:, :, None] * cost_loc_step
            scale = w_geo_eff + w_loc_eff
        else:
            u_goal = self.fiber_qm.encode(z_goal)
            u_cur = self.fiber_qm.encode(z_cur_obs.mean(dim=1))
            d_cur = self.fiber_qm.distance_from_encoded(u_cur, u_goal).unsqueeze(-1)
            alpha_fib = torch.clamp((self.d_far - d_cur) / max(self.d_far - self.d_basin, 0.05), 0.0, 1.0)
            alpha_sph_eff = (1.0 - sph_trust) + sph_trust * alpha_sph
            alpha_fib_eff = (1.0 - fib_trust) + fib_trust * alpha_fib
            alpha = torch.minimum(alpha_sph_eff, alpha_fib_eff)

            u_plan = self.fiber_qm.encode(z_plan)
            ug_plan = (u_goal[0][:, None, None, :], u_goal[1][:, None, None, :])
            d_plan = self.fiber_qm.distance_from_encoded(u_plan, ug_plan)  # (B, K, H)

            w_loc_eff = self.w_loc + (self.w_loc_near - self.w_loc) * alpha
            w_geo_eff = sph_trust * self.w_geo * (1.0 - 0.85 * alpha)
            w_fiber_eff = fib_trust * self.w_fiber * (1.0 - 0.80 * alpha)
            d_step = (
                w_geo_eff[:, :, None] * cost_geo_step
                + w_fiber_eff[:, :, None] * d_plan
                + w_loc_eff[:, :, None] * cost_loc_step
            )
            scale = w_geo_eff + w_fiber_eff + w_loc_eff

        t_grid = torch.arange(1, T_plan + 1, device=pred_emb.device, dtype=d_step.dtype).view(1, 1, T_plan)
        eps_step = float(time_eps) * scale.clamp_min(0.1)[:, :, None] * t_grid
        return (d_step + eps_step).amin(dim=-1)

    def geo_trust(self, use_fiber: bool | None = None) -> tuple[float, float, float]:
        """Unsupervised geodesic trust scores ``(sph_trust, fib_trust, geo_trust)`` in ``[0, 1]``.

        Derived strictly from offline temporal-distance correlation buffers (zero labels):
          1. Base reliability: head must correlate positively with true temporal distance.
          2. Excess-geodesic check: when raw Euclidean L2 already strongly tracks temporal distance
             (``ambient_temporal_corr > 0.65``, e.g. barrier-free open kinematics like Reacher),
             require the geodesic head to exceed ambient L2 rather than adding quantization error.
          3. Pure fiber-only ablation (``self.w_geo <= 0``): forces ``sph_trust = 0.0`` identically.
        """
        if use_fiber is None:
            use_fiber = (
                (self.fiber_qm is not None)
                and (not self.has_adapted)
                and bool(getattr(self.fiber_qm, "fitted", torch.tensor(True)).item())
            )

        def _excess_gate(head_corr: float, amb_corr: float) -> float:
            if amb_corr <= 0.0:
                return 1.0  # legacy checkpoints saved before ambient_temporal_corr tracking
            # Gate strictly on excess temporal correlation over ambient Euclidean L2:
            #   excess <= -0.02 -> 0.0 (suppresses noisy discrete sphere on Push-T / open spaces)
            #   excess ==  0.00 -> 0.20 (gently damps zero-excess Reacher sphere -> waypoints OFF)
            #   excess >= +0.08 -> 1.00 (full trust on barrier/detour tasks like Two-Room & Reacher fiber)
            return max(0.0, min(1.0, ((head_corr - amb_corr) + 0.02) / 0.10))

        if self.w_geo > 0.0:
            sph_t_corr = float(getattr(self.planner, "temporal_corr", torch.tensor(1.0)).item())
            sph_amb_corr = float(getattr(self.planner, "ambient_temporal_corr", torch.tensor(0.0)).item())
            sph_trust = max(0.0, min(1.0, (sph_t_corr - 0.24) / 0.14)) * _excess_gate(sph_t_corr, sph_amb_corr)
        else:
            sph_trust = 0.0
        if use_fiber:
            fib_t_corr = float(getattr(self.fiber_qm, "temporal_corr", torch.tensor(1.0)).item())
            fib_amb_corr = float(getattr(self.fiber_qm, "ambient_temporal_corr", torch.tensor(0.0)).item())
            fib_trust = max(0.0, min(1.0, (fib_t_corr - 0.55) / 0.22)) * _excess_gate(fib_t_corr, fib_amb_corr)
        else:
            fib_trust = 0.0
        geo_trust = max(sph_trust, fib_trust)
        return sph_trust, fib_trust, geo_trust


class OnlineSurgeryPolicyWrapper:
    """Wraps any CEM/world-model policy with <0.05 ms Fisher-Rao world-shift surgery."""

    def __init__(
        self,
        base_policy: Any,
        planner: FisherRaoSpherePlanner,
        objective: SphereBellmanObjective,
        obs_temp: float = 0.80,
        surprise_thresh: float = 3.2,
        adapt_lr: float = 0.85,
        window_k: int = 3,
        ed_thresh: float = 0.10,
        tv_thresh: float = 0.25,
        require_stall: bool = False,
    ):
        self.base_policy = base_policy
        self.planner = planner
        self.objective = objective
        self.obs_temp = float(obs_temp)
        self.surprise_thresh = float(surprise_thresh)
        self.adapt_lr = float(adapt_lr)
        self.window_k = int(window_k)
        self.ed_thresh = float(ed_thresh)
        self.tv_thresh = float(tv_thresh)
        self.require_stall = bool(require_stall)

        self.fast_basis = planner.basis_param.detach().clone()
        self.prev_b: torch.Tensor | None = None
        self.prev_act: torch.Tensor | None = None
        self.stall_cnt: list[int] = []
        self._e_hist: list[list[torch.Tensor]] = []
        self._b_hist: list[list[torch.Tensor]] = []
        self._a_hist: list[list[torch.Tensor]] = []
        self._raw_act_block: list[np.ndarray] = []
        self.adapt_events: int = 0
        self.last_did_adapt: bool = False
        self.last_adapted_envs: list[int] = []

    def reset(self, n_envs: int = 1) -> None:
        self.fast_basis = self.planner.basis_param.detach().clone()
        self.objective.reset_episode()
        self.prev_b = None
        self.prev_act = None
        self.stall_cnt = [0] * int(n_envs)
        self._e_hist = []
        self._b_hist = []
        self._a_hist = []
        self._raw_act_block = []
        self.adapt_events = 0
        self.last_did_adapt = False
        self.last_adapted_envs = []

    def set_env(self, env: Any) -> None:
        if hasattr(self.base_policy, "set_env"):
            self.base_policy.set_env(env)
        n_envs = int(getattr(env, "num_envs", 1))
        self.reset(n_envs=n_envs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.base_policy, name)

    @torch.no_grad()
    def observe_and_adapt(self, z_cur: torch.Tensor, act_taken: torch.Tensor | None = None) -> torch.Tensor:
        """Monitor K-step open-loop rollout vs sphere stasis and trigger <0.05 ms surgery if world shifted."""
        if z_cur.ndim == 1:
            z_cur = z_cur.unsqueeze(0)
        B = int(z_cur.shape[0])
        self.last_did_adapt = False
        self.last_adapted_envs = []

        e_cur = self.planner.encode_sphere(z_cur)
        lr = self.planner.log_density_ratios(e_cur, use_running=True)  # (B, S)
        mt = torch.max(lr, dim=-1, keepdim=True).values
        rt = torch.exp(self.obs_temp * (lr - mt))  # unnormalized peak-1 likelihood
        b_obs = rt / rt.sum(dim=-1, keepdim=True).clamp_min(1e-12)  # (B, S)

        if act_taken is None or len(self._e_hist) != B:
            self._e_hist = [[e_cur[i].detach()] for i in range(B)]
            self._b_hist = [[b_obs[i : i + 1].detach()] for i in range(B)]
            self._a_hist = [[] for _ in range(B)]
            self.stall_cnt = [0] * B
            self.prev_b = b_obs
            return b_obs

        a_use = act_taken.reshape(B, self.planner.act_dim).to(self.fast_basis.device, dtype=torch.float32)
        K = self.window_k
        for i in range(B):
            self._a_hist[i].append(a_use[i : i + 1].detach())
            self._b_hist[i].append(b_obs[i : i + 1].detach())
            self._e_hist[i].append(e_cur[i].detach())
            if len(self._a_hist[i]) > K + 1:
                self._a_hist[i] = self._a_hist[i][-(K + 1) :]
                self._b_hist[i] = self._b_hist[i][-(K + 2) :]
                self._e_hist[i] = self._e_hist[i][-(K + 2) :]

            if len(self._a_hist[i]) >= K:
                b_ol = self._b_hist[i][-K - 1]
                ol_steps = []
                for j in range(-K, 0):
                    Tj = self.planner.action_transitions(self._a_hist[i][j], fast_basis=self.fast_basis)
                    b_ol = torch.bmm(b_ol.unsqueeze(1), Tj).squeeze(1)
                    b_ol = b_ol / b_ol.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                    ol_steps.append(b_ol)
                b_phantom = torch.stack(ol_steps, dim=0).mean(dim=0)

                surp_k = float(-torch.log((b_ol * rt[i : i + 1]).sum().clamp_min(1e-12)).item())
                ed_k = float(1.0 - torch.dot(self._e_hist[i][-1], self._e_hist[i][-K - 1]).item())
                tv_p = 0.5 * float(torch.abs(b_ol - self._b_hist[i][-K - 1]).sum().item())
                a_stack = torch.cat(self._a_hist[i][-K:], dim=0)
                a_mean = a_stack.mean(dim=0, keepdim=True)
                a_consist = float(a_mean.norm().item() / (a_stack.norm(dim=-1).mean().item() + 1e-6))

                trig_surp = surp_k > self.surprise_thresh
                trig_stall = (tv_p > self.tv_thresh) and (ed_k < self.ed_thresh) and (a_consist > 0.70)
                should_fire = trig_stall if self.require_stall else (trig_surp or trig_stall)
                if should_fire:
                    b_src = torch.cat(self._b_hist[i][-K:], dim=0).mean(dim=0, keepdim=True)
                    self.fast_basis, did_adapt = self.planner.adapt_on_surprise(
                        self.fast_basis,
                        b_src,
                        a_mean,
                        b_obs[i : i + 1],
                        b_phantom,
                        surprise_val=max(surp_k, self.surprise_thresh + 0.5),
                        surprise_thresh=self.surprise_thresh,
                        adapt_lr=self.adapt_lr,
                    )
                    if did_adapt:
                        self.adapt_events += 1
                        self.last_did_adapt = True
                        self.last_adapted_envs.append(i)
                        self.stall_cnt[i] = 0
                        self.objective.set_fast_basis(self.fast_basis, adapted=True)
                        self._e_hist[i] = [e_cur[i].detach()]
                        self._b_hist[i] = [b_obs[i : i + 1].detach()]
                        self._a_hist[i] = []

        self.prev_b = b_obs
        return b_obs

    def get_action(self, info_dict: dict[str, Any], **kwargs: Any) -> Any:
        # Support stable_worldmodel WorldModelPolicy seamlessly if wrapped.
        needs_flush = info_dict.get("_needs_flush")
        if needs_flush is not None and bool(np.asarray(needs_flush).all()):
            self._raw_act_block = []

        model = getattr(self.base_policy, "model", None) or getattr(
            getattr(getattr(self.base_policy, "solver", None), "cost", None), "model", None
        )
        action_block = max(int(getattr(getattr(self.base_policy, "cfg", None), "action_block", 1)), 1)

        if (
            model is not None
            and "pixels" in info_dict
            and (self.prev_b is None or len(self._raw_act_block) >= action_block)
        ):
            dev = next(model.parameters()).device
            if hasattr(self.base_policy, "_prepare_info"):
                prep = self.base_policy._prepare_info(dict(info_dict))
                pix = prep["pixels"]
                if not torch.is_tensor(pix):
                    pix = torch.as_tensor(pix)
            else:
                pix = info_dict["pixels"]
                if not torch.is_tensor(pix):
                    pix = torch.as_tensor(pix)
                if pix.ndim == 3:
                    pix = pix.unsqueeze(0)
                if pix.ndim == 4 and pix.shape[-1] in (1, 3) and pix.shape[1] not in (1, 3):
                    pix = pix.permute(0, 3, 1, 2)
                elif pix.ndim == 5 and pix.shape[-1] in (1, 3) and pix.shape[2] not in (1, 3):
                    pix = pix.permute(0, 1, 4, 2, 3)
                pix = pix.float() / 255.0 if pix.dtype == torch.uint8 else pix.float()

            if pix.ndim == 4:
                pix = pix.unsqueeze(1)  # (B, 1, C, H, W)
            elif pix.ndim == 5:
                pix = pix[:, -1:]  # (B, 1, C, H, W)

            with torch.no_grad():
                enc = model.encode({"pixels": pix.to(dev)})
                z_cur = enc["emb"][:, -1, :]

            if self.prev_b is None:
                self.observe_and_adapt(z_cur, None)
            else:
                act_seq = np.stack(self._raw_act_block[:action_block], axis=1)  # (B, action_block, raw_dim)
                b_act, t_act, d_act = act_seq.shape
                proc = getattr(self.base_policy, "process", None)
                if proc is not None and "action" in proc and proc["action"] is not None:
                    act_flat = proc["action"].transform(act_seq.reshape(-1, d_act))
                    act_seq = np.asarray(act_flat, dtype=np.float32).reshape(b_act, t_act, -1)
                act_block_t = torch.as_tensor(act_seq, dtype=z_cur.dtype, device=dev).reshape(b_act, -1)
                if act_block_t.shape[-1] > self.planner.act_dim:
                    act_block_t = act_block_t[:, : self.planner.act_dim]
                elif act_block_t.shape[-1] < self.planner.act_dim:
                    pad = torch.zeros(
                        (b_act, self.planner.act_dim - act_block_t.shape[-1]), dtype=z_cur.dtype, device=dev
                    )
                    act_block_t = torch.cat([act_block_t, pad], dim=-1)
                self.observe_and_adapt(z_cur, act_block_t)
                self._raw_act_block = []
                if self.last_did_adapt and self.last_adapted_envs:
                    buf = getattr(self.base_policy, "_action_buffer", None)
                    if buf is not None:
                        for env_i in self.last_adapted_envs:
                            if 0 <= env_i < len(buf) and hasattr(buf[env_i], "clear"):
                                buf[env_i].clear()

        act = self.base_policy.get_action(info_dict, **kwargs)
        act_np = act.detach().cpu().numpy().astype(np.float32) if torch.is_tensor(act) else np.asarray(act, dtype=np.float32)
        if act_np.ndim == 1:
            act_np = act_np[None, :]
        self._raw_act_block.append(act_np)
        self.prev_act = torch.from_numpy(act_np).reshape(act_np.shape[0], -1)[:, : self.planner.act_dim]
        return act


@torch.no_grad()
def diagnose_sphere_planner(
    planner: FisherRaoSpherePlanner,
    objective: SphereBellmanObjective,
    z_trajs: torch.Tensor,
    act_trajs: torch.Tensor,
    pos_trajs: np.ndarray | None = None,
    n_pairs: int = 32,
    seed: int = 0,
) -> dict[str, Any]:
    """Zero-CEM diagnostic suite checking active-state coverage, PosR2, Bellman value corr, and repulsive barriers."""
    was_training = planner.training
    planner.eval()
    dev = planner.prototypes.device
    z_dev = z_trajs.detach().to(dev, dtype=torch.float32)
    a_dev = torch.nan_to_num(act_trajs.detach().to(dev, dtype=torch.float32), nan=0.0)
    n_ep, ep_len, lat_dim = z_dev.shape
    n_chk = min(n_ep, 64)
    rng = np.random.default_rng(int(seed))

    strat_idx = torch.from_numpy(np.linspace(0, max(n_ep - 1, 0), n_chk, dtype=int)).to(dev)
    _, _, pmi_strat, bs_rand = planner.forward_filter(
        z_dev[strat_idx], a_dev[strat_idx, : ep_len - 1], update_running=False, return_beliefs=True,
    )
    counts_rand = bs_rand.reshape(-1, planner.n_states).sum(dim=0)
    active_states_rand64 = int((counts_rand > 2.0).sum().item())

    _, _, _, bs_first = planner.forward_filter(
        z_dev[:n_chk], a_dev[:n_chk, : ep_len - 1], update_running=False, return_beliefs=True,
    )
    counts_first = bs_first.reshape(-1, planner.n_states).sum(dim=0)
    active_states_first64 = int((counts_first > 2.0).sum().item())

    act_mask = counts_rand > 2.0
    T_grid = planner.action_transitions(planner.act_grid)  # (A, S, S)
    diag_mean = T_grid.diagonal(dim1=-2, dim2=-1).mean(dim=0)
    mean_self_loop = (
        float(diag_mean[act_mask].mean().item()) if act_mask.any() else float(diag_mean.mean().item())
    )
    if act_mask.any() and T_grid.shape[0] > 1:
        T_act = T_grid[:, act_mask, :]  # (A, S_act, S)
        A = int(T_act.shape[0])
        l1_sum = 0.0
        for i in range(A):
            l1_sum += float((T_act[i : i + 1] - T_act).abs().sum(dim=-1).mean().item())
        mean_act_L1 = l1_sum / max(A - 1, 1) * A / max(A, 1)
    else:
        mean_act_L1 = 0.0

    pos_r2: float | None = None
    x_r2: float | None = None
    y_r2: float | None = None
    corr_logV_negdist: float | None = None
    centroids_act: np.ndarray | None = None
    act_mask_np = act_mask.detach().cpu().numpy()

    if pos_trajs is not None:
        pos_arr = np.asarray(pos_trajs, dtype=np.float64)
        if pos_arr.ndim == 2:
            pos_arr = pos_arr[:, :, None]
        b_all = planner.posterior_from_latent(z_dev, obs_temp=objective.obs_temp).detach().cpu().numpy().astype(np.float64)
        n_tr = max(int(0.75 * n_ep), 1)
        X_tr = b_all[:n_tr].reshape(-1, planner.n_states)
        Y_tr = pos_arr[:n_tr].reshape(-1, pos_arr.shape[-1])
        X_va = b_all[n_tr:].reshape(-1, planner.n_states) if n_tr < n_ep else X_tr
        Y_va = pos_arr[n_tr:].reshape(-1, pos_arr.shape[-1]) if n_tr < n_ep else Y_tr

        Xb_tr = np.concatenate([X_tr, np.ones((X_tr.shape[0], 1), dtype=np.float64)], axis=1)
        Xb_va = np.concatenate([X_va, np.ones((X_va.shape[0], 1), dtype=np.float64)], axis=1)
        reg = np.eye(planner.n_states + 1, dtype=np.float64)
        reg[-1, -1] = 0.0
        try:
            W_ridge = np.linalg.solve(Xb_tr.T @ Xb_tr + 1.0 * reg, Xb_tr.T @ Y_tr)
        except np.linalg.LinAlgError:
            W_ridge = np.linalg.lstsq(Xb_tr.T @ Xb_tr + 1.0 * reg, Xb_tr.T @ Y_tr, rcond=None)[0]
        pred_va = Xb_va @ W_ridge
        ss_res = np.sum((Y_va - pred_va) ** 2, axis=0)
        ss_tot = np.sum((Y_va - Y_va.mean(axis=0, keepdims=True)) ** 2, axis=0)
        r2_cols = 1.0 - ss_res / np.maximum(ss_tot, 1e-12)
        pos_r2 = float(np.mean(r2_cols))
        if pos_arr.shape[-1] >= 2:
            x_r2 = float(r2_cols[0])
            y_r2 = float(r2_cols[1])

        if act_mask_np.any():
            b_strat_np = bs_rand.detach().cpu().numpy().astype(np.float64).reshape(-1, planner.n_states)[:, act_mask_np]
            p_strat_np = pos_arr[strat_idx.detach().cpu().numpy()].reshape(-1, pos_arr.shape[-1])
            denom = np.maximum(b_strat_np.sum(axis=0, keepdims=True).T, 1e-8)
            centroids_act = (b_strat_np.T @ p_strat_np) / denom

    n_p = min(int(n_pairs), max(n_ep * ep_len, 1))
    ep_w = rng.choice(n_ep, size=n_p, replace=(n_p > n_ep))
    z_w_start = z_dev[ep_w, 0]
    z_w_goal = z_dev[ep_w, -1]

    ep_c0 = rng.integers(0, n_ep, size=n_p)
    t_c0 = rng.integers(0, ep_len, size=n_p)
    ep_c1 = rng.integers(0, n_ep, size=n_p)
    t_c1 = rng.integers(0, ep_len, size=n_p)
    z_c_start = z_dev[ep_c0, t_c0]
    z_c_goal = z_dev[ep_c1, t_c1]

    V_w = planner.compute_goal_value(
        z_w_goal, fast_basis=objective.fast_basis, gamma=objective.gamma, n_iters=objective.n_iters,
    )
    b_wg = planner.posterior_from_latent(z_w_goal, obs_temp=objective.obs_temp)
    b_ws = planner.posterior_from_latent(z_w_start, obs_temp=objective.obs_temp)
    v_self_w = (b_wg * V_w).sum(dim=-1).clamp_min(1e-4)
    v_cur_w = (b_ws * V_w).sum(dim=-1)
    v_cur_norm_within = (v_cur_w / v_self_w).clamp(min=1e-6, max=1.0)

    V_c = planner.compute_goal_value(
        z_c_goal, fast_basis=objective.fast_basis, gamma=objective.gamma, n_iters=objective.n_iters,
    )
    b_cg = planner.posterior_from_latent(z_c_goal, obs_temp=objective.obs_temp)
    b_cs = planner.posterior_from_latent(z_c_start, obs_temp=objective.obs_temp)
    v_self_c = (b_cg * V_c).sum(dim=-1).clamp_min(1e-4)
    v_cur_c = (b_cs * V_c).sum(dim=-1)
    v_cur_norm_cross = (v_cur_c / v_self_c).clamp(min=1e-6, max=1.0)

    log_cap = math.log(max(min(objective.v_basin, 0.999), 0.1))
    cost_geo_cross = torch.relu(log_cap - torch.log(v_cur_norm_cross))
    _, _, gt_diag = objective.geo_trust() if callable(getattr(objective, "geo_trust", None)) else (1.0, 0.0, 1.0)
    if objective.local_space == "subspace":
        cost_loc_cross = (planner.subspace.project(z_c_start) - planner.subspace.project(z_c_goal)).pow(2).mean(dim=-1)
    elif objective.local_space == "hybrid":
        c_sub_c = (planner.subspace.project(z_c_start) - planner.subspace.project(z_c_goal)).pow(2).mean(dim=-1)
        c_amb_c = (z_c_start - z_c_goal).pow(2).mean(dim=-1)
        cost_loc_cross = gt_diag * c_sub_c + (1.0 - gt_diag) * c_amb_c
    else:
        cost_loc_cross = (z_c_start - z_c_goal).pow(2).mean(dim=-1)

    if centroids_act is not None and pos_trajs is not None:
        pos_arr = np.asarray(pos_trajs, dtype=np.float64)
        if pos_arr.ndim == 2:
            pos_arr = pos_arr[:, :, None]
        V_c_np = V_c.detach().cpu().numpy().astype(np.float64)[:, act_mask_np]
        corrs = []
        for i in range(min(n_p, 16)):
            pg = pos_arr[int(ep_c1[i]), int(t_c1[i])]
            dists = np.linalg.norm(centroids_act - pg[None, :], axis=-1)
            logV = np.log(np.clip(V_c_np[i], 1e-6, 1.0))
            if np.std(logV) > 1e-8 and np.std(dists) > 1e-8:
                corrs.append(float(np.corrcoef(logV, -dists)[0, 1]))
        corr_logV_negdist = float(np.mean(corrs)) if corrs else 0.0

    # Black-box objective monotonicity / repulsive-barrier test across real harvested candidates.
    m_bar = min(n_p, 16)
    s_pool = min(n_ep * ep_len, 48)
    z_flat = z_dev.reshape(-1, lat_dim)
    pool_idx = torch.from_numpy(np.linspace(0, z_flat.shape[0] - 1, s_pool, dtype=int)).to(dev)
    z_pool = z_flat[pool_idx]  # (S_pool, D)
    pred_bar = torch.cat(
        [
            z_c_start[:m_bar, None, None, :].expand(m_bar, s_pool, 1, lat_dim),
            z_pool[None, :, None, :].expand(m_bar, s_pool, 1, lat_dim),
        ],
        dim=2,
    )
    act_bar = torch.zeros((m_bar, s_pool, 1, planner.act_dim), device=dev, dtype=z_dev.dtype)
    total_bar = objective({"predicted_emb": pred_bar, "goal_emb": z_c_goal[:m_bar], "action_candidates": act_bar})
    b_pool = planner.posterior_from_latent(z_pool, obs_temp=objective.obs_temp)  # (S_pool, S)
    v_pool = (b_pool[None, :, :] @ V_c[:m_bar, :, None]).squeeze(-1)  # (m_bar, S_pool)
    v_pool_norm = (v_pool / v_self_c[:m_bar, None]).clamp(min=1e-6, max=1.0)
    if objective.local_space == "subspace":
        loc_bar = (
            planner.subspace.project(z_pool)[None, :, :] - planner.subspace.project(z_c_goal[:m_bar])[:, None, :]
        ).pow(2).mean(dim=-1)
    elif objective.local_space == "hybrid":
        loc_sub = (
            planner.subspace.project(z_pool)[None, :, :] - planner.subspace.project(z_c_goal[:m_bar])[:, None, :]
        ).pow(2).mean(dim=-1)
        loc_amb = (z_pool[None, :, :] - z_c_goal[:m_bar, None, :]).pow(2).mean(dim=-1)
        loc_bar = gt_diag * loc_sub + (1.0 - gt_diag) * loc_amb
    else:
        loc_bar = (z_pool[None, :, :] - z_c_goal[:m_bar, None, :]).pow(2).mean(dim=-1)

    fib_bar = None
    fiber_t_corr: float | None = None
    fiber_amb_corr: float | None = None
    if objective.fiber_qm is not None and bool(getattr(objective.fiber_qm, "fitted", torch.tensor(True)).item()):
        fib_bar = objective.fiber_qm.pairwise_distance_matrix(z_pool, z_c_goal[:m_bar]).t()  # (m_bar, s_pool)
        fiber_t_corr = float(getattr(objective.fiber_qm, "temporal_corr", torch.tensor(0.0)).item())
        fiber_amb_corr = float(getattr(objective.fiber_qm, "ambient_temporal_corr", torch.tensor(0.0)).item())

    barrier_violations = 0
    for i in range(m_bar):
        vn = v_pool_norm[i]
        lc = loc_bar[i]
        tc = total_bar[i]
        better = (vn[None, :] > vn[:, None] + 1e-3) & (lc[None, :] <= lc[:, None] + 1e-5)
        if fib_bar is not None:
            fb = fib_bar[i]
            better = better & (fb[None, :] <= fb[:, None] + 1e-5)
        viol = better & (tc[None, :] > tc[:, None] + 1e-5)
        barrier_violations += int(viol.sum().item())

    if was_training:
        planner.train()
    return {
        "use_subspace_encoder": bool(planner.use_subspace_encoder),
        "k_dyn": int(planner.subspace.k_dyn),
        "n_states": int(planner.n_states),
        "sphere_dim": int(planner.sphere_dim),
        "final_pmi_chk": float(pmi_strat),
        "active_states_rand64": active_states_rand64,
        "active_states_first64": active_states_first64,
        "mean_self_loop": mean_self_loop,
        "mean_act_L1": mean_act_L1,
        "pos_r2": pos_r2,
        "x_r2": x_r2,
        "y_r2": y_r2,
        "corr_logV_negdist": corr_logV_negdist,
        "sph_temporal_corr": float(getattr(planner, "temporal_corr", torch.tensor(0.0)).item()),
        "sph_ambient_corr": float(getattr(planner, "ambient_temporal_corr", torch.tensor(0.0)).item()),
        "fiber_temporal_corr": fiber_t_corr,
        "fiber_ambient_corr": fiber_amb_corr,
        "v_self_med": float(v_self_c.median().item()),
        "v_cur_norm_within_med": float(v_cur_norm_within.median().item()),
        "v_cur_norm_cross_med": float(v_cur_norm_cross.median().item()),
        "cost_geo_cross_med": float(cost_geo_cross.median().item()),
        "cost_loc_cross_med": float(cost_loc_cross.median().item()),
        "barrier_violations": int(barrier_violations),
    }
