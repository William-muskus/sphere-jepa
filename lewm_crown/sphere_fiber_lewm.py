"""End-to-End 15M SphereFiberLeWM + One-Sided SADL Supply Regularizer.

Combines LeWorldModel's ViT-Tiny + AdaLN-Zero ARPredictor capacity with:
  1. One-sided SADL Covariance Log-Det Supply Guard (prevents collapse WITHOUT
     crushing low-intrinsic-dimension manifolds like TwoRoom into 192D isotropic Gaussians).
  2. Integrated FisherRaoSpherePlanner + SphereBellmanObjective trained end-to-end
     alongside continuous next-latent prediction.
  3. Full ``stable_worldmodel`` Dynamics + Costable protocol compliance.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sphere_planner import FisherRaoSpherePlanner, SphereBellmanObjective


class SADLSupplyLoss(nn.Module):
    """One-sided log-det covariance supply guard (non-isotropic alternative to strong SIGReg)."""

    def __init__(self, target_logdet: float = -1.25, eps: float = 1e-2):
        super().__init__()
        self.target_logdet = float(target_logdet)
        self.eps = float(eps)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        D = int(z.shape[-1])
        zf = z.float().reshape(-1, D)
        zc = zf - zf.mean(dim=0, keepdim=True)
        n = max(int(zc.shape[0]) - 1, 1)
        cov = (zc.t() @ zc) / float(n) + self.eps * torch.eye(D, device=zc.device, dtype=torch.float32)
        cov = 0.5 * (cov + cov.t())
        _, logdet = torch.linalg.slogdet(cov)
        logdet_per_dim = logdet / float(D)
        return F.relu(self.target_logdet - logdet_per_dim)


class SIGRegTorch(nn.Module):
    """Lightweight Epps-Pulley random-projection isotropic Gaussian check."""

    def __init__(self, knots: int = 17, num_proj: int = 256):
        super().__init__()
        self.num_proj = int(num_proj)
        t = torch.linspace(0.0, 3.0, int(knots), dtype=torch.float32)
        dt = 3.0 / max(int(knots) - 1, 1)
        weights = torch.full((int(knots),), 2.0 * dt, dtype=torch.float32)
        weights[0] = dt
        weights[-1] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj: torch.Tensor) -> torch.Tensor:
        """proj: (T, B, D) in float32."""
        p = proj.float()
        A = torch.randn(p.size(-1), self.num_proj, device=p.device, dtype=torch.float32)
        A = A / A.norm(p=2, dim=0, keepdim=True).clamp_min(1e-8)
        x_t = (p @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        stat = (err @ self.weights) * float(p.size(-2))
        return stat.mean()


class SphereFiberLeWM(nn.Module):
    """15M ViT-Tiny / Custom JEPA + Integrated Fisher-Rao Sphere Macro-Graph Planner."""

    def __init__(
        self,
        encoder: nn.Module,
        predictor: nn.Module,
        action_encoder: nn.Module,
        latent_dim: int = 192,
        act_dim: int = 10,
        projector: nn.Module | None = None,
        pred_proj: nn.Module | None = None,
        sphere_dim: int = 32,
        n_states: int = 128,
        n_basis: int = 16,
        kappa: float = 10.0,
        sadl_target: float = -1.25,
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

        self.sadl = SADLSupplyLoss(target_logdet=sadl_target)
        self.sigreg = SIGRegTorch(knots=17, num_proj=256)
        self.sphere_planner = FisherRaoSpherePlanner(
            latent_dim=self.latent_dim,
            sphere_dim=sphere_dim,
            act_dim=self.act_dim,
            n_states=n_states,
            n_basis=n_basis,
            kappa=kappa,
            seed=seed,
        )
        self.objective = SphereBellmanObjective(self.sphere_planner)

    def _encode_frames(self, flat_pixels: torch.Tensor) -> torch.Tensor:
        """Supports HuggingFace-style (outputs .last_hidden_state[:, 0]) and plain tensor encoders."""
        try:
            out = self.encoder(flat_pixels, interpolate_pos_encoding=True)
        except TypeError:
            out = self.encoder(flat_pixels)
        if hasattr(out, "last_hidden_state"):
            return out.last_hidden_state[:, 0]
        if isinstance(out, dict) and "last_hidden_state" in out:
            return out["last_hidden_state"][:, 0]
        return out

    def encode(self, info: dict[str, Any]) -> dict[str, Any]:
        pixels = info["pixels"].to(next(self.encoder.parameters()).dtype)
        B = pixels.size(0)
        flat = pixels.reshape(-1, *pixels.shape[2:])
        raw = self._encode_frames(flat)
        emb = self.projector(raw)
        info["emb"] = emb.reshape(B, -1, self.latent_dim)
        if "action" in info:
            info["act_emb"] = self.action_encoder(info["action"])
        return info

    def predict(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        B = emb.size(0)
        preds = self.predictor(emb, act_emb)
        preds = self.pred_proj(preds.reshape(-1, preds.shape[-1]))
        return preds.reshape(B, -1, self.latent_dim)

    def rollout(self, info: dict[str, Any], action_sequence: torch.Tensor, history_size: int | None = None) -> dict[str, Any]:
        if history_size is None:
            history_size = int(getattr(self.predictor, "num_frames", 3))

        pixels = info["pixels"]
        H = pixels.size(2)
        B, S, T = action_sequence.shape[:3]
        act_past = info.get("action_history")
        if act_past is None:
            act_past = action_sequence.new_zeros(B, S, 0, action_sequence.size(-1))

        info["action"] = torch.cat([act_past, action_sequence[:, :, :1]], dim=2)
        if "emb" not in info:
            _init = {k: v[:, 0] for k, v in info.items() if torch.is_tensor(v)}
            _init = self.encode(_init)
            info["emb"] = _init["emb"].detach().unsqueeze(1).expand(B, S, -1, -1)

        emb_init = info["emb"].reshape(B * S, -1, self.latent_dim)
        all_act = torch.cat(
            [act_past.reshape(B * S, -1, self.act_dim), action_sequence.reshape(B * S, -1, self.act_dim)],
            dim=1,
        )
        all_act_emb = self.action_encoder(all_act)

        emb_list = list(emb_init.unbind(dim=1))
        for t in range(T):
            lo = max(0, H + t - history_size)
            emb_trunc = torch.stack(emb_list[lo:], dim=1)
            act_trunc = all_act_emb[:, lo : H + t]
            emb_list.append(self.predict(emb_trunc, act_trunc)[:, -1])

        emb = torch.stack(emb_list, dim=1)
        info["predicted_emb"] = emb.reshape(B, S, H + T, self.latent_dim)
        return info

    def criterion(self, info_dict: dict[str, Any]) -> torch.Tensor:
        return self.objective(info_dict)

    def get_cost(self, info_dict: dict[str, Any], action_candidates: torch.Tensor) -> torch.Tensor:
        dev = next(self.parameters()).device
        work = {
            k: (v.to(dev) if torch.is_tensor(v) else v)
            for k, v in info_dict.items()
        }
        if "goal_emb" not in work:
            goal = {k: v[:, 0] for k, v in work.items() if torch.is_tensor(v)}
            goal["pixels"] = goal["goal"]
            for k in list(work.keys()):
                if k.startswith("goal_") and k in goal:
                    goal[k[len("goal_") :]] = goal.pop(k)
            goal.pop("action", None)
            goal = self.encode(goal)
            work["goal_emb"] = goal["emb"]

        work = self.rollout(work, action_candidates.to(dev))
        work["action_candidates"] = action_candidates.to(dev)
        return self.criterion(work)

    def compute_training_loss(
        self,
        batch: dict[str, torch.Tensor],
        history_size: int = 3,
        num_preds: int = 1,
        sadl_weight: float = 0.05,
        sigreg_weight: float = 0.02,
        sphere_weight: float = 0.10,
        ent_weight: float = 0.015,
    ) -> dict[str, torch.Tensor]:
        """Compute joint prediction + SADL supply guard + light SIGReg + Sphere HMM training loss."""
        work = {
            "pixels": batch["pixels"],
            "action": torch.nan_to_num(batch["action"].float(), nan=0.0),
        }
        out = self.encode(work)
        emb = out["emb"]  # (B, T, D)
        act_emb = out["act_emb"]

        pred_emb = self.predict(emb[:, :history_size], act_emb[:, :history_size])
        tgt_emb = emb[:, num_preds : num_preds + pred_emb.size(1)]
        pred_loss = F.mse_loss(pred_emb, tgt_emb)

        sadl_loss = self.sadl(emb)
        sig_loss = self.sigreg(emb.transpose(0, 1)) if sigreg_weight > 0.0 else emb.new_zeros(())

        # Keep sphere_loss detached from pixel encoder until encoder representation warms up cleanly,
        # OR pass full gradients while sphere_loss=0.0 at collapse guarantees no collapse path!
        act_seq = work["action"][:, : emb.size(1) - 1, : self.act_dim]
        sp_loss, ent_usage, _ = self.sphere_planner.forward_filter(
            emb, act_seq, update_running=self.training,
        )

        # Keep running mean of subspace centered cleanly during e2e training.
        if self.training:
            with torch.no_grad():
                mu_b = emb.detach().float().reshape(-1, self.latent_dim).mean(dim=0)
                if not bool(self.sphere_planner.subspace.fitted.item()):
                    self.sphere_planner.subspace.mu_z.copy_(mu_b)
                    self.sphere_planner.subspace.fitted.fill_(True)
                else:
                    self.sphere_planner.subspace.mu_z.mul_(0.95).add_(0.05 * mu_b)

        total = (
            pred_loss
            + float(sadl_weight) * sadl_loss
            + float(sigreg_weight) * sig_loss
            + float(sphere_weight) * sp_loss
            + float(ent_weight) * ent_usage
        )
        return {
            "loss": total,
            "pred_loss": pred_loss,
            "sadl_loss": sadl_loss,
            "sigreg_loss": sig_loss,
            "sphere_loss": sp_loss,
            "ent_usage": ent_usage,
        }

    def project_params(self) -> None:
        self.sphere_planner.project_params()
