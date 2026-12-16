"""Visual Pixel-to-Sphere Belief-JEPA (VisualSBJEPA) in pure MLX (NHWC).

Bridges the pixel-only thesis of "Pixel is All You Need" (arXiv:2611.22820)
with JEPA representation invariance and Fisher-Rao spherical world models:
  - Input: ONLY raw continuous RGB pixel frames I_t in R^{H x W x 3} (default
    16x16x3 = 768 pixels) with continuous lighting/contrast jitter, sensor noise,
    and unpredictable moving colored distractor sprites!
  - Zero text tokens, zero discrete observation IDs, zero oracle support masks,
    and ZERO pixel decoder in the JEPA arms.
  - Pure-pixel Conv2d encoder maps (B, L, H, W, 3) -> unit hypersphere S^{d-1},
    feeding exact self-normalized vMF density-ratio Bayes filtering over
    Fisher-Rao spherical dynamics (||u|| = 2) with belief renormalization.

Includes 4 matched-CNN-encoder baselines for controlled A/B comparison:
  1. VisualPixelReconGRU:  Conv encoder + ConvTranspose2d pixel decoder (MSE) +
                           GRU latent dynamics (tests pixel-reconstruction trap
                           under moving visual distractors + lighting jitter!).
  2. VisualFlatJEPA:       Conv encoder + action predictor + InfoNCE (no memory).
  3. VisualGRUJEPA:        Conv encoder + action-conditioned GRU + InfoNCE.
  4. VisualSBJEPA:         Conv encoder + vMF density-ratio + Sphere vs Softmax T.
"""

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from sphere_gate import project_to_sphere


def _l2_normalize(x, eps=1e-8):
    return x / mx.sqrt(mx.sum(x * x, axis=-1, keepdims=True) + eps)


class PixelConvEncoder(nn.Module):
    """Lightweight pure-pixel NHWC CNN mapping (..., H, W, 3) -> R^{emb_dim} (or S^{emb_dim-1}).

    Uses 3 stride-2 convs for img_size < 64 (e.g. 16x16 -> 2x2x48) and 4 stride-2
    convs for img_size >= 64 (e.g. 64x64 -> 4x4x64) for full spatial receptive field.
    """

    def __init__(
        self,
        emb_dim=16,
        img_size=16,
        in_channels=3,
        hidden_dim=64,
        normalize=True,
        use_coord_conv=False,
        n_keypoints=8,
    ):
        super().__init__()
        self.emb_dim = int(emb_dim)
        self.img_size = int(img_size)
        self.in_channels = int(in_channels)
        self.normalize = bool(normalize)
        self.use_coord_conv = bool(use_coord_conv)
        self.n_keypoints = int(n_keypoints) if self.use_coord_conv else 0
        self.use_conv4 = self.img_size >= 64
        # 16x16x3 -> 8x8x24 -> 4x4x48 -> 2x2x48
        # 64x64x3 -> 32x32x24 -> 16x16x48 -> 8x8x64 -> 4x4x64
        c_in = self.in_channels + (2 if self.use_coord_conv else 0)
        c3 = 64 if self.use_conv4 else 48
        self.conv1 = nn.Conv2d(c_in, 24, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(48, c3, kernel_size=3, stride=2, padding=1)
        if self.use_conv4:
            self.conv4 = nn.Conv2d(c3, 64, kernel_size=3, stride=2, padding=1)
            grid = max(self.img_size // 16, 1)
            c_last = 64
        else:
            grid = max(self.img_size // 8, 1)
            c_last = 48
        flat_dim = grid * grid * c_last + 2 * self.n_keypoints
        if self.use_coord_conv:
            # Differentiable 2D Spatial Soft-Argmax keypoint head (exact perspective landmark coords!)
            self.kp_conv = nn.Conv2d(c_last, self.n_keypoints, kernel_size=1)
            # Precompute static normalized pixel & feature-grid coordinates
            g_in = np.linspace(-1.0, 1.0, self.img_size, dtype=np.float32)
            uu_i, vv_i = np.meshgrid(g_in, g_in)
            self._in_coords = mx.array(np.stack([uu_i, vv_i], axis=-1)[None])  # (1, H, W, 2)
            g_kp = np.linspace(-1.0, 1.0, grid, dtype=np.float32)
            uu_k, vv_k = np.meshgrid(g_kp, g_kp)
            self._kp_u = mx.array(uu_k.reshape(1, grid * grid, 1))
            self._kp_v = mx.array(vv_k.reshape(1, grid * grid, 1))
        self.ln = nn.LayerNorm(flat_dim)
        self.fc1 = nn.Linear(flat_dim, int(hidden_dim))
        self.fc2 = nn.Linear(int(hidden_dim), emb_dim)

    def __call__(self, imgs):
        """imgs: (..., H, W, C) float32 -> (..., emb_dim)."""
        lead = imgs.shape[:-3]
        H, W, C = imgs.shape[-3], imgs.shape[-2], imgs.shape[-1]
        x = imgs.reshape(-1, H, W, C)
        if self.use_coord_conv:
            cc = mx.broadcast_to(self._in_coords, (x.shape[0], H, W, 2))
            x = mx.concatenate([x, cc], axis=-1)
        x = nn.silu(self.conv1(x))
        x = nn.silu(self.conv2(x))
        x = nn.silu(self.conv3(x))
        if self.use_conv4:
            x = nn.silu(self.conv4(x))
        flat = x.reshape(x.shape[0], -1)
        if self.use_coord_conv:
            # Spatial soft-argmax keypoints: (N, Gh*Gw, K) -> expected (u_k, v_k) in [-1, 1]
            kp_logits = self.kp_conv(x).reshape(x.shape[0], -1, self.n_keypoints)
            kp_w = mx.softmax(kp_logits, axis=1)
            ku = mx.sum(kp_w * self._kp_u, axis=1)  # (N, K)
            kv = mx.sum(kp_w * self._kp_v, axis=1)  # (N, K)
            flat = mx.concatenate([flat, ku, kv], axis=-1)
        x = nn.silu(self.fc1(self.ln(flat)))
        out = self.fc2(x)
        if self.normalize:
            out = _l2_normalize(out)
        return out.reshape(lead + (self.emb_dim,))


class PixelConvDecoder(nn.Module):
    """Matched lightweight pixel decoder for the Pixel-Reconstruction baseline."""

    def __init__(self, in_dim, img_size=16, out_channels=3):
        super().__init__()
        self.img_size = int(img_size)
        self.use_deconv4 = self.img_size >= 64
        if self.use_deconv4:
            self.grid = max(self.img_size // 16, 1)
            self.ch = 64
            self.fc = nn.Linear(in_dim, self.grid * self.grid * 64)
            self.deconv0 = nn.ConvTranspose2d(64, 64, kernel_size=4, stride=2, padding=1)
            self.deconv1 = nn.ConvTranspose2d(64, 48, kernel_size=4, stride=2, padding=1)
            self.deconv2 = nn.ConvTranspose2d(48, 24, kernel_size=4, stride=2, padding=1)
            self.deconv3 = nn.ConvTranspose2d(24, out_channels, kernel_size=4, stride=2, padding=1)
        else:
            self.grid = max(self.img_size // 8, 1)
            self.ch = 48
            self.fc = nn.Linear(in_dim, self.grid * self.grid * 48)
            self.deconv1 = nn.ConvTranspose2d(48, 48, kernel_size=4, stride=2, padding=1)
            self.deconv2 = nn.ConvTranspose2d(48, 24, kernel_size=4, stride=2, padding=1)
            self.deconv3 = nn.ConvTranspose2d(24, out_channels, kernel_size=4, stride=2, padding=1)

    def __call__(self, z):
        lead = z.shape[:-1]
        x = nn.silu(self.fc(z.reshape(-1, z.shape[-1])))
        x = x.reshape(x.shape[0], self.grid, self.grid, self.ch)
        if self.use_deconv4:
            x = nn.silu(self.deconv0(x))
        x = nn.silu(self.deconv1(x))
        x = nn.silu(self.deconv2(x))
        out = mx.sigmoid(self.deconv3(x))
        return out.reshape(lead + out.shape[1:])


# ----------------------------------------- Visual Spherical / Softmax Belief-JEPA

class VisualSBJEPA(nn.Module):
    """End-to-end Raw-RGB-Pixel -> Spherical Belief-JEPA (zero labels, zero decoder)."""

    def __init__(
        self,
        img_size=16,
        in_channels=3,
        emb_dim=16,
        n_actions=3,
        n_states=144,
        trans_mode="sphere",
        kappa=8.0,
        tau=2.5,
        seed=0,
    ):
        super().__init__()
        self.img_size = int(img_size)
        self.in_channels = int(in_channels)
        self.emb_dim = int(emb_dim)
        self.n_actions = int(n_actions)
        self.n_states = int(n_states)
        self.trans_mode = trans_mode
        self._fixed_kappa = float(kappa)

        rng = np.random.default_rng(seed)
        self.enc = PixelConvEncoder(emb_dim=emb_dim, img_size=img_size, in_channels=in_channels)

        W0 = rng.normal(size=(n_states, emb_dim)).astype(np.float32)
        W0 /= np.linalg.norm(W0, axis=-1, keepdims=True) + 1e-8
        self.prototypes = mx.array(W0)

        alpha_dir = np.full(n_states, float(tau) / n_states, dtype=np.float64)
        P0 = np.empty((n_actions, n_states, n_states), dtype=np.float64)
        for a in range(n_actions):
            for s in range(n_states):
                P0[a, s] = rng.dirichlet(alpha_dir)

        if trans_mode == "sphere":
            u0 = 2.0 * np.sqrt(np.maximum(P0, 1e-12))
            u0 /= np.sqrt(np.sum(u0 * u0, axis=-1, keepdims=True) + 1e-12)
            self.trans_param = mx.array((2.0 * u0).astype(np.float32))
        elif trans_mode == "softmax":
            z0 = np.log(np.maximum(P0, 1e-12))
            z0 -= z0.mean(axis=-1, keepdims=True)
            self.trans_param = mx.array(z0.astype(np.float32))
        else:
            raise ValueError(f"unknown trans_mode: {trans_mode}")

    def kappa(self):
        return mx.array(self._fixed_kappa, dtype=mx.float32)

    def encode(self, imgs):
        return self.enc(imgs)

    def unit_prototypes(self):
        return _l2_normalize(self.prototypes)

    def transition_probs(self):
        if self.trans_mode == "sphere":
            u2 = self.trans_param * self.trans_param
            return u2 / (mx.sum(u2, axis=-1, keepdims=True) + 1e-12)
        return mx.softmax(self.trans_param, axis=-1)

    def project_params(self):
        if self.trans_mode == "sphere":
            self.trans_param = project_to_sphere(self.trans_param, radius=2.0)
        self.prototypes = _l2_normalize(self.prototypes)

    def log_density_ratios(self, e_chunks, ref_e=None):
        B, L, d = e_chunks.shape
        W = self.unit_prototypes()
        kap = self._fixed_kappa
        e_flat = e_chunks.reshape(-1, d)
        scores = kap * (e_flat @ W.T)
        ref_scores = scores if ref_e is None else kap * (ref_e.reshape(-1, d) @ W.T)
        n_ref = float(ref_scores.shape[0])
        log_z = mx.logsumexp(ref_scores, axis=0, keepdims=True) - math.log(max(n_ref, 1.0))
        return (scores - log_z).reshape(B, L, self.n_states)

    def forward_filter(self, img_chunks, act_chunks, ref_e=None, return_beliefs=False):
        e_chunks = self.encode(img_chunks)  # (B, L, d)
        log_r = self.log_density_ratios(e_chunks, ref_e=ref_e)
        T = self.transition_probs()
        B, L, S = log_r.shape
        A = self.n_actions

        lr0 = log_r[:, 0, :]
        m0 = mx.max(lr0, axis=-1, keepdims=True)
        r0 = mx.exp(lr0 - m0)
        b = r0 / mx.maximum(mx.sum(r0, axis=-1, keepdims=True), 1e-12)

        T_flat = mx.transpose(T, (1, 0, 2)).reshape(S, A * S)
        oh_a = mx.eye(A, dtype=mx.float32)[act_chunks]

        usage = mx.sum(b, axis=0)
        total_neg_pmi = mx.array(0.0, dtype=mx.float32)
        belief_list = [b] if return_beliefs else None

        for t in range(L - 1):
            all_next = (b @ T_flat).reshape(B, A, S)
            b_pred = mx.sum(all_next * oh_a[:, t, :, None], axis=1)
            b_pred = b_pred / mx.maximum(mx.sum(b_pred, axis=-1, keepdims=True), 1e-12)

            lrt = log_r[:, t + 1, :]
            mt = mx.max(lrt, axis=-1, keepdims=True)
            rt = mx.exp(lrt - mt)
            unnorm = b_pred * rt
            c_t = mx.sum(unnorm, axis=-1)
            log_ev = mt[:, 0] + mx.log(mx.maximum(c_t, 1e-12))
            total_neg_pmi = total_neg_pmi - mx.mean(log_ev)

            b = unnorm / mx.maximum(c_t[:, None], 1e-12)
            usage = usage + mx.sum(b, axis=0)
            if return_beliefs:
                belief_list.append(b)

        pred_loss = total_neg_pmi / max(L - 1, 1)
        p_bar = usage / mx.maximum(mx.sum(usage), 1e-12)
        ent_usage = -mx.sum(p_bar * mx.log(mx.maximum(p_bar, 1e-12)))
        if return_beliefs:
            return pred_loss, ent_usage, e_chunks, mx.stack(belief_list, axis=1)
        return pred_loss, ent_usage, e_chunks


# ----------------------------------------- Visual Continuous Baselines

class VisualFlatJEPA(nn.Module):
    """Single-frame pure-pixel JEPA (matched Conv2d encoder + InfoNCE, no memory)."""

    def __init__(self, img_size=16, in_channels=3, emb_dim=16, n_actions=3, kappa=8.0):
        super().__init__()
        self.emb_dim = int(emb_dim)
        self._fixed_kappa = float(kappa)
        self.enc = PixelConvEncoder(emb_dim=emb_dim, img_size=img_size, in_channels=in_channels)
        self.act_emb = nn.Embedding(n_actions, emb_dim)
        self.pred = nn.Sequential(nn.Linear(2 * emb_dim, 64), nn.SiLU(), nn.Linear(64, emb_dim))

    def encode(self, imgs):
        return self.enc(imgs)

    def forward_sequence(self, img_chunks, act_chunks):
        e_chunks = self.encode(img_chunks)
        a_emb = self.act_emb(act_chunks)
        e_hat = _l2_normalize(self.pred(mx.concatenate([e_chunks[:, :-1, :], a_emb], axis=-1)))
        d = self.emb_dim
        e_bank = e_chunks.reshape(-1, d)
        eh_f = e_hat.reshape(-1, d)
        et_f = e_chunks[:, 1:, :].reshape(-1, d)
        kap = self._fixed_kappa
        pos = kap * mx.sum(eh_f * et_f, axis=-1)
        log_z = mx.logsumexp(kap * (eh_f @ e_bank.T), axis=-1) - math.log(float(e_bank.shape[0]))
        return -mx.mean(pos - log_z), e_chunks, e_hat

    def imagine_k_steps(self, img_hist, a_hist, a_future):
        del a_hist
        e_cur = self.encode(img_hist[:, -1])
        preds = []
        for step in range(int(a_future.shape[1])):
            e_cur = _l2_normalize(self.pred(mx.concatenate([e_cur, self.act_emb(a_future[:, step])], axis=-1)))
            preds.append(e_cur)
        return mx.stack(preds, axis=1)


class VisualGRUJEPA(nn.Module):
    """Recurrent pure-pixel JEPA (matched Conv2d encoder + GRU + InfoNCE)."""

    def __init__(self, img_size=16, in_channels=3, emb_dim=16, hidden_dim=144, n_actions=3, kappa=8.0):
        super().__init__()
        self.emb_dim = int(emb_dim)
        self.hidden_dim = int(hidden_dim)
        self._fixed_kappa = float(kappa)
        self.enc = PixelConvEncoder(emb_dim=emb_dim, img_size=img_size, in_channels=in_channels)
        self.act_emb = nn.Embedding(n_actions, emb_dim)
        self.gru = nn.GRU(2 * emb_dim, hidden_dim)
        self.pred_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, emb_dim))

    def encode(self, imgs):
        return self.enc(imgs)

    def forward_sequence(self, img_chunks, act_chunks):
        e_chunks = self.encode(img_chunks)
        a_emb = self.act_emb(act_chunks)
        h_seq = self.gru(mx.concatenate([e_chunks[:, :-1, :], a_emb], axis=-1))
        e_hat = _l2_normalize(self.pred_head(h_seq))
        d = self.emb_dim
        e_bank = e_chunks.reshape(-1, d)
        eh_f = e_hat.reshape(-1, d)
        et_f = e_chunks[:, 1:, :].reshape(-1, d)
        kap = self._fixed_kappa
        pos = kap * mx.sum(eh_f * et_f, axis=-1)
        log_z = mx.logsumexp(kap * (eh_f @ e_bank.T), axis=-1) - math.log(float(e_bank.shape[0]))
        return -mx.mean(pos - log_z), e_chunks, h_seq, e_hat

    def imagine_k_steps(self, img_hist, a_hist, a_future):
        e_hist = self.encode(img_hist)
        a_emb = self.act_emb(a_hist)
        h_all = self.gru(mx.concatenate([e_hist[:, :-1, :], a_emb], axis=-1))
        h = h_all[:, -1, :]
        e_cur = e_hist[:, -1, :]
        preds = []
        for step in range(int(a_future.shape[1])):
            inp = mx.concatenate([e_cur, self.act_emb(a_future[:, step])], axis=-1)[:, None, :]
            h = self.gru(inp, hidden=h)[:, 0, :]
            e_cur = _l2_normalize(self.pred_head(h))
            preds.append(e_cur)
        return mx.stack(preds, axis=1)


class VisualPixelReconGRU(nn.Module):
    """Pixel-space predictive reconstruction baseline (Conv encoder + GRU + ConvTranspose2d decoder).

    Directly tests the pixel-prediction paradigm (next-frame pixel MSE) against
    representation-space JEPA under moving visual distractors and lighting jitter!
    """

    def __init__(self, img_size=16, in_channels=3, emb_dim=16, hidden_dim=144, n_actions=3):
        super().__init__()
        self.emb_dim = int(emb_dim)
        self.hidden_dim = int(hidden_dim)
        self.enc = PixelConvEncoder(emb_dim=emb_dim, img_size=img_size, in_channels=in_channels)
        self.act_emb = nn.Embedding(n_actions, emb_dim)
        self.gru = nn.GRU(2 * emb_dim, hidden_dim)
        self.pred_emb = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, emb_dim))
        self.dec = PixelConvDecoder(emb_dim, img_size=img_size, out_channels=in_channels)

    def encode(self, imgs):
        return self.enc(imgs)

    def forward_sequence(self, img_chunks, act_chunks):
        e_chunks = self.encode(img_chunks)
        a_emb = self.act_emb(act_chunks)
        h_seq = self.gru(mx.concatenate([e_chunks[:, :-1, :], a_emb], axis=-1))
        e_hat = _l2_normalize(self.pred_emb(h_seq))
        # Pixel reconstruction of BOTH current frame (autoencoding) and next frame (world prediction)!
        recon_cur = self.dec(e_chunks)
        pred_next = self.dec(e_hat)
        mse_cur = mx.mean((recon_cur - img_chunks) ** 2)
        mse_next = mx.mean((pred_next - img_chunks[:, 1:]) ** 2)
        return mse_next + 0.25 * mse_cur, e_chunks, h_seq, e_hat

    def imagine_k_steps(self, img_hist, a_hist, a_future):
        e_hist = self.encode(img_hist)
        a_emb = self.act_emb(a_hist)
        h_all = self.gru(mx.concatenate([e_hist[:, :-1, :], a_emb], axis=-1))
        h = h_all[:, -1, :]
        e_cur = e_hist[:, -1, :]
        preds = []
        for step in range(int(a_future.shape[1])):
            inp = mx.concatenate([e_cur, self.act_emb(a_future[:, step])], axis=-1)[:, None, :]
            h = self.gru(inp, hidden=h)[:, 0, :]
            e_cur = _l2_normalize(self.pred_emb(h))
            preds.append(e_cur)
        return mx.stack(preds, axis=1)


# ========================================= Continuous-Action Visual SB-JEPA


class ContinuousActionVisualSBJEPA(nn.Module):
    """Pure-pixel, continuous-action Spherical (or Softmax) Belief-JEPA.

    Replaces discrete action tables T_a with an amplitude-basis Fisher-Rao
    spherical transition operator conditioned on continuous action vectors
    a_t in R^{act_dim}:

        u(s, .; a_t) = sum_{m=1}^{M} alpha_m(a_t) U_m(s, .)
        T(s' | s, a_t) = u(s, s'; a_t)^2 / ||u(s, .; a_t)||_2^2      (sphere)
        T(s' | s, a_t) = softmax(sum_m alpha_m(a_t) Z_m(s, .))       (softmax)

    Supports arbitrary continuous actions a_t in R^{act_dim}, batched single-GEMM
    transition synthesis across (B, L-1), optional open-loop rollout training
    (rollout_steps > 0), and vectorized belief-space MPC imagination!
    """

    def __init__(
        self,
        img_size=16,
        in_channels=3,
        emb_dim=16,
        act_dim=2,
        n_states=96,
        n_basis=12,
        trans_mode="sphere",
        kappa=8.0,
        tau=2.5,
        seed=0,
    ):
        super().__init__()
        self.img_size = int(img_size)
        self.in_channels = int(in_channels)
        self.emb_dim = int(emb_dim)
        self.act_dim = int(act_dim)
        self.n_states = int(n_states)
        self.n_basis = int(n_basis)
        self.trans_mode = trans_mode
        self._fixed_kappa = float(kappa)

        rng = np.random.default_rng(seed)
        self.enc = PixelConvEncoder(emb_dim=emb_dim, img_size=img_size, in_channels=in_channels)

        W0 = rng.normal(size=(n_states, emb_dim)).astype(np.float32)
        W0 /= np.linalg.norm(W0, axis=-1, keepdims=True) + 1e-8
        self.prototypes = mx.array(W0)

        # Action-to-basis coefficient network (outputs smooth continuous weights).
        self.act_fc1 = nn.Linear(act_dim, 32)
        self.act_fc2 = nn.Linear(32, n_basis)

        # Initialize M diverse basis transition operators (S x S each).
        alpha_dir = np.full(n_states, float(tau) / n_states, dtype=np.float64)
        P0 = np.empty((n_basis, n_states, n_states), dtype=np.float64)
        for m in range(n_basis):
            for s in range(n_states):
                P0[m, s] = rng.dirichlet(alpha_dir)

        if trans_mode == "sphere":
            u0 = 2.0 * np.sqrt(np.maximum(P0, 1e-12))
            u0 /= np.sqrt(np.sum(u0 * u0, axis=-1, keepdims=True) + 1e-12)
            self.basis_param = mx.array((2.0 * u0).astype(np.float32))
        elif trans_mode == "softmax":
            z0 = np.log(np.maximum(P0, 1e-12))
            z0 -= z0.mean(axis=-1, keepdims=True)
            self.basis_param = mx.array(z0.astype(np.float32))
        else:
            raise ValueError(f"unknown trans_mode: {trans_mode}")

    def encode(self, imgs):
        return self.enc(imgs)

    def unit_prototypes(self):
        return _l2_normalize(self.prototypes)

    def project_params(self):
        if self.trans_mode == "sphere":
            self.basis_param = project_to_sphere(self.basis_param, radius=2.0)
        self.prototypes = _l2_normalize(self.prototypes)

    def action_transitions(self, acts):
        """Synthesize row-stochastic transition matrices T(a) for continuous actions.

        Args:
          acts: (..., act_dim) float32 continuous action vectors.

        Returns:
          T: (..., S, S) valid row-stochastic transition matrices.
        """
        lead = acts.shape[:-1]
        M, S = self.n_basis, self.n_states
        a_flat = acts.reshape(-1, self.act_dim)
        # Softmax-normalized basis weights ensure the linear combination is well-scaled
        # across the entire continuous action space while allowing rich amplitude mixing.
        alpha = mx.softmax(self.act_fc2(nn.silu(self.act_fc1(a_flat))), axis=-1)  # (N, M)
        raw = (alpha @ self.basis_param.reshape(M, S * S)).reshape(lead + (S, S))
        if self.trans_mode == "sphere":
            u2 = raw * raw
            return u2 / (mx.sum(u2, axis=-1, keepdims=True) + 1e-12)
        return mx.softmax(raw, axis=-1)

    def log_density_ratios(self, e_chunks, ref_e=None):
        B, L, d = e_chunks.shape
        W = self.unit_prototypes()
        kap = self._fixed_kappa
        e_flat = e_chunks.reshape(-1, d)
        scores = kap * (e_flat @ W.T)
        ref_scores = scores if ref_e is None else kap * (ref_e.reshape(-1, d) @ W.T)
        n_ref = float(ref_scores.shape[0])
        log_z = mx.logsumexp(ref_scores, axis=0, keepdims=True) - math.log(max(n_ref, 1.0))
        return (scores - log_z).reshape(B, L, self.n_states)

    def forward_filter(self, img_chunks, act_chunks, ref_e=None, return_beliefs=False, rollout_steps=0):
        """Run exact continuous-action Bayes filtering (+ optional open-loop rollout tail).

        Args:
          img_chunks:    (B, L, H, W, C) float32 RGB frames.
          act_chunks:    (B, L-1, act_dim) float32 continuous actions.
          ref_e:         optional (N_ref, d) reference embedding bank.
          return_beliefs: return (B, L, S) posterior belief sequence.
          rollout_steps: number of final transitions run open-loop (zero obs reset).
        """
        e_chunks = self.encode(img_chunks)  # (B, L, d)
        log_r = self.log_density_ratios(e_chunks, ref_e=ref_e)
        T_seq = self.action_transitions(act_chunks)  # (B, L-1, S, S)
        B, L, S = log_r.shape
        roll_h = max(0, min(int(rollout_steps), max(L - 2, 0)))
        roll_start = (L - 1) - roll_h

        lr0 = log_r[:, 0, :]
        m0 = mx.max(lr0, axis=-1, keepdims=True)
        r0 = mx.exp(lr0 - m0)
        b = r0 / mx.maximum(mx.sum(r0, axis=-1, keepdims=True), 1e-12)

        usage = mx.sum(b, axis=0)
        total_neg_pmi = mx.array(0.0, dtype=mx.float32)
        belief_list = [b] if return_beliefs else None

        for t in range(L - 1):
            b_pred = mx.matmul(b[:, None, :], T_seq[:, t, :, :])[:, 0, :]
            b_pred = b_pred / mx.maximum(mx.sum(b_pred, axis=-1, keepdims=True), 1e-12)

            lrt = log_r[:, t + 1, :]
            mt = mx.max(lrt, axis=-1, keepdims=True)
            rt = mx.exp(lrt - mt)
            unnorm = b_pred * rt
            c_t = mx.sum(unnorm, axis=-1)
            log_ev = mt[:, 0] + mx.log(mx.maximum(c_t, 1e-12))
            total_neg_pmi = total_neg_pmi - mx.mean(log_ev)

            if t < roll_start:
                b = unnorm / mx.maximum(c_t[:, None], 1e-12)
            else:
                b = b_pred
            usage = usage + mx.sum(b, axis=0)
            if return_beliefs:
                belief_list.append(b)

        pred_loss = total_neg_pmi / max(L - 1, 1)
        p_bar = usage / mx.maximum(mx.sum(usage), 1e-12)
        ent_usage = -mx.sum(p_bar * mx.log(mx.maximum(p_bar, 1e-12)))
        if return_beliefs:
            return pred_loss, ent_usage, e_chunks, mx.stack(belief_list, axis=1)
        return pred_loss, ent_usage, e_chunks

    def imagine_k_steps(self, b_start, a_future):
        """Pure open-loop continuous-action imagination in belief space.

        Args:
          b_start:  (M, S) initial belief states.
          a_future: (M, K, act_dim) continuous action sequences.

        Returns:
          (M, K, S) imagined belief trajectory.
        """
        T_seq = self.action_transitions(a_future)  # (M, K, S, S)
        b = b_start
        rolls = []
        for step in range(int(a_future.shape[1])):
            b = mx.matmul(b[:, None, :], T_seq[:, step, :, :])[:, 0, :]
            b = b / mx.maximum(mx.sum(b, axis=-1, keepdims=True), 1e-12)
            rolls.append(b)
        return mx.stack(rolls, axis=1)


class VisualContFlatJEPA(nn.Module):
    """Single-frame continuous-action pure-pixel JEPA (no memory)."""

    def __init__(self, img_size=16, in_channels=3, emb_dim=16, act_dim=2, kappa=8.0):
        super().__init__()
        self.emb_dim = int(emb_dim)
        self.act_dim = int(act_dim)
        self._fixed_kappa = float(kappa)
        self.enc = PixelConvEncoder(emb_dim=emb_dim, img_size=img_size, in_channels=in_channels)
        self.act_proj = nn.Linear(act_dim, emb_dim)
        self.pred = nn.Sequential(nn.Linear(2 * emb_dim, 64), nn.SiLU(), nn.Linear(64, emb_dim))

    def encode(self, imgs):
        return self.enc(imgs)

    def forward_sequence(self, img_chunks, act_chunks):
        e_chunks = self.encode(img_chunks)
        a_emb = self.act_proj(act_chunks)
        e_hat = _l2_normalize(self.pred(mx.concatenate([e_chunks[:, :-1, :], a_emb], axis=-1)))
        d = self.emb_dim
        e_bank = e_chunks.reshape(-1, d)
        eh_f = e_hat.reshape(-1, d)
        et_f = e_chunks[:, 1:, :].reshape(-1, d)
        kap = self._fixed_kappa
        pos = kap * mx.sum(eh_f * et_f, axis=-1)
        log_z = mx.logsumexp(kap * (eh_f @ e_bank.T), axis=-1) - math.log(float(e_bank.shape[0]))
        return -mx.mean(pos - log_z), e_chunks, e_hat

    def imagine_k_steps(self, img_hist, a_hist, a_future):
        del a_hist
        e_cur = self.encode(img_hist[:, -1])
        preds = []
        for step in range(int(a_future.shape[1])):
            e_cur = _l2_normalize(self.pred(mx.concatenate([e_cur, self.act_proj(a_future[:, step])], axis=-1)))
            preds.append(e_cur)
        return mx.stack(preds, axis=1)


class VisualContGRUJEPA(nn.Module):
    """Recurrent continuous-action pure-pixel JEPA (matched Conv2d + GRU + rollout InfoNCE)."""

    def __init__(
        self,
        img_size=16,
        in_channels=3,
        emb_dim=16,
        hidden_dim=96,
        act_dim=2,
        kappa=8.0,
        enc_hidden=64,
        use_coord_conv=False,
    ):
        super().__init__()
        self.emb_dim = int(emb_dim)
        self.hidden_dim = int(hidden_dim)
        self.act_dim = int(act_dim)
        self._fixed_kappa = float(kappa)
        self.enc = PixelConvEncoder(
            emb_dim=emb_dim,
            img_size=img_size,
            in_channels=in_channels,
            hidden_dim=int(enc_hidden),
            use_coord_conv=bool(use_coord_conv),
        )
        self.act_proj = nn.Linear(act_dim, emb_dim)
        self.gru = nn.GRU(2 * emb_dim, hidden_dim)
        self.pred_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, emb_dim))

    def encode(self, imgs):
        return self.enc(imgs)

    def forward_sequence(self, img_chunks, act_chunks, rollout_steps=0):
        e_chunks = self.encode(img_chunks)
        a_emb = self.act_proj(act_chunks)
        L = int(img_chunks.shape[1])
        roll_h = max(0, min(int(rollout_steps), max(L - 2, 0)))
        if roll_h == 0:
            h_seq = self.gru(mx.concatenate([e_chunks[:, :-1, :], a_emb], axis=-1))
            e_hat = _l2_normalize(self.pred_head(h_seq))
        else:
            pre = (L - 1) - roll_h
            h_pre = self.gru(mx.concatenate([e_chunks[:, :pre, :], a_emb[:, :pre, :]], axis=-1))
            e_pre = _l2_normalize(self.pred_head(h_pre))
            h = h_pre[:, -1, :]
            e_cur = e_pre[:, -1, :]
            h_tail, e_tail = [], []
            for t in range(pre, L - 1):
                inp = mx.concatenate([e_cur, a_emb[:, t, :]], axis=-1)[:, None, :]
                h = self.gru(inp, hidden=h)[:, 0, :]
                e_cur = _l2_normalize(self.pred_head(h))
                h_tail.append(h)
                e_tail.append(e_cur)
            h_seq = mx.concatenate([h_pre, mx.stack(h_tail, axis=1)], axis=1)
            e_hat = mx.concatenate([e_pre, mx.stack(e_tail, axis=1)], axis=1)

        d = self.emb_dim
        e_bank = e_chunks.reshape(-1, d)
        eh_f = e_hat.reshape(-1, d)
        et_f = e_chunks[:, 1:, :].reshape(-1, d)
        kap = self._fixed_kappa
        pos = kap * mx.sum(eh_f * et_f, axis=-1)
        log_z = mx.logsumexp(kap * (eh_f @ e_bank.T), axis=-1) - math.log(float(e_bank.shape[0]))
        return -mx.mean(pos - log_z), e_chunks, h_seq, e_hat

    def imagine_k_steps(self, img_hist, a_hist, a_future, return_hidden=False):
        e_hist = self.encode(img_hist)
        a_emb = self.act_proj(a_hist)
        h_all = self.gru(mx.concatenate([e_hist[:, :-1, :], a_emb], axis=-1))
        h = h_all[:, -1, :]
        e_cur = e_hist[:, -1, :]
        preds, h_list = [], []
        for step in range(int(a_future.shape[1])):
            inp = mx.concatenate([e_cur, self.act_proj(a_future[:, step])], axis=-1)[:, None, :]
            h = self.gru(inp, hidden=h)[:, 0, :]
            e_cur = _l2_normalize(self.pred_head(h))
            preds.append(e_cur)
            if return_hidden:
                h_list.append(h)
        if return_hidden:
            return mx.stack(preds, axis=1), mx.stack(h_list, axis=1)
        return mx.stack(preds, axis=1)


class VisualContPixelReconGRU(nn.Module):
    """Continuous-action pixel-reconstruction baseline (Conv2d + GRU + ConvTranspose2d MSE)."""

    def __init__(self, img_size=16, in_channels=3, emb_dim=16, hidden_dim=96, act_dim=2):
        super().__init__()
        self.emb_dim = int(emb_dim)
        self.hidden_dim = int(hidden_dim)
        self.act_dim = int(act_dim)
        self.enc = PixelConvEncoder(emb_dim=emb_dim, img_size=img_size, in_channels=in_channels)
        self.act_proj = nn.Linear(act_dim, emb_dim)
        self.gru = nn.GRU(2 * emb_dim, hidden_dim)
        self.pred_emb = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, emb_dim))
        self.dec = PixelConvDecoder(emb_dim, img_size=img_size, out_channels=in_channels)

    def encode(self, imgs):
        return self.enc(imgs)

    def forward_sequence(self, img_chunks, act_chunks):
        e_chunks = self.encode(img_chunks)
        a_emb = self.act_proj(act_chunks)
        h_seq = self.gru(mx.concatenate([e_chunks[:, :-1, :], a_emb], axis=-1))
        e_hat = _l2_normalize(self.pred_emb(h_seq))
        recon_cur = self.dec(e_chunks)
        pred_next = self.dec(e_hat)
        mse_cur = mx.mean((recon_cur - img_chunks) ** 2)
        mse_next = mx.mean((pred_next - img_chunks[:, 1:]) ** 2)
        return mse_next + 0.25 * mse_cur, e_chunks, h_seq, e_hat

    def imagine_from_state(self, h_start, e_start, a_future, return_hidden=False):
        h, e_cur = h_start, e_start
        preds, h_list = [], []
        for step in range(int(a_future.shape[1])):
            inp = mx.concatenate([e_cur, self.act_proj(a_future[:, step])], axis=-1)[:, None, :]
            h = self.gru(inp, hidden=h)[:, 0, :]
            e_cur = _l2_normalize(self.pred_emb(h))
            preds.append(e_cur)
            if return_hidden:
                h_list.append(h)
        if return_hidden:
            return mx.stack(preds, axis=1), mx.stack(h_list, axis=1)
        return mx.stack(preds, axis=1)

    def imagine_k_steps(self, img_hist, a_hist, a_future, return_hidden=False):
        e_hist = self.encode(img_hist)
        a_emb = self.act_proj(a_hist)
        h_all = self.gru(mx.concatenate([e_hist[:, :-1, :], a_emb], axis=-1))
        return self.imagine_from_state(h_all[:, -1, :], e_hist[:, -1, :], a_future, return_hidden=return_hidden)


# ========================================= Compositional Raw-RGB Visual FSB-JEPA


class VisualFactoredSBJEPA(nn.Module):
    """End-to-end Raw-RGB-Pixel -> Coupled Factored Spherical Belief-JEPA (Visual FSB-JEPA).

    Fuses a pure-pixel NHWC Conv2d trunk with FactoredSphericalBeliefJEPA:
      - Input: ONLY raw (B, L, H, W, 3) RGB frames + discrete actions (zero text,
        zero bounding boxes, zero factor labels, zero pixel decoder!).
      - Capacity: S^K joint visual states (e.g., 64^5 = 1.07B) evaluated with
        EXACT O(S^K) compositional InfoNCE in O(K*M*N*S) via the distributive law!
      - Default-autonomous sparse spherical cross-factor gates + open-loop rollout.
    """

    def __init__(
        self,
        img_size=16,
        in_channels=3,
        n_factors=5,
        n_states=64,
        factor_dim=8,
        n_actions=3,
        n_modes=4,
        trans_mode="sphere",
        kappa=6.0,
        tau=2.5,
        enc_hidden=96,
        seed=0,
    ):
        super().__init__()
        from factored_spherical_jepa import FactoredSphericalBeliefJEPA

        self.core = FactoredSphericalBeliefJEPA(
            obs_dim=4,  # placeholder replaced immediately by PixelConvEncoder below
            n_factors=n_factors,
            n_states=n_states,
            factor_dim=factor_dim,
            n_actions=n_actions,
            n_modes=n_modes,
            trans_mode=trans_mode,
            kappa=kappa,
            tau=tau,
            seed=seed,
        )
        # Replace vector MLP encoder with pure-pixel NHWC Conv2d trunk (zero unused params).
        self.core.enc = PixelConvEncoder(
            emb_dim=n_factors * factor_dim,
            img_size=img_size,
            in_channels=in_channels,
            hidden_dim=enc_hidden,
            normalize=False,
        )
        self.img_size = int(img_size)
        self.in_channels = int(in_channels)
        self.n_factors = int(n_factors)
        self.n_states = int(n_states)
        self.factor_dim = int(factor_dim)
        self.n_actions = int(n_actions)
        self.n_modes = int(n_modes)
        self.trans_mode = trans_mode
        self._fixed_kappa = float(kappa)

    def encode(self, imgs):
        """imgs: (..., H, W, C) -> (..., K, d_k) per-factor unit-norm embeddings."""
        lead = imgs.shape[:-3]
        raw = self.core.enc(imgs)
        return _l2_normalize(raw.reshape(lead + (self.n_factors, self.factor_dim)))

    def project_params(self):
        self.core.project_params()

    def forward_filter(
        self,
        img_chunks,
        act_chunks,
        ref_e=None,
        return_beliefs=False,
        return_gate_activity=False,
        rollout_steps=0,
    ):
        # Temporarily delegate encoding through PixelConvEncoder -> (B, L, K, d_k)
        # by calling core's encode on imgs? Core's encode expects x.shape[:-1];
        # override cleanly via a lightweight helper that mirrors core.forward_filter.
        core = self.core
        e_chunks = self.encode(img_chunks)  # (B, L, K, d_k)
        B, L, K, _ = e_chunks.shape
        S, A, R = core.n_states, core.n_actions, core.n_modes
        roll_h = max(0, min(int(rollout_steps), max(L - 2, 0)))
        roll_start = (L - 1) - roll_h

        log_r, log_r_kns, bank_scores_k = core._per_factor_log_density_ratios(e_chunks, ref_e=ref_e)
        T = core.transition_probs()
        T_flat = mx.transpose(T, (0, 3, 1, 2, 4)).reshape(K, S, R * A * S)
        oh_a = mx.eye(A, dtype=mx.float32)[act_chunks]

        lr0 = log_r[:, 0, :, :]
        m0 = mx.max(lr0, axis=-1, keepdims=True)
        r0 = mx.exp(lr0 - m0)
        b = r0 / mx.maximum(mx.sum(r0, axis=-1, keepdims=True), 1e-12)

        usage = mx.sum(b, axis=0)
        interact_sum = mx.zeros((K,), dtype=mx.float32)
        pred_beliefs = []
        belief_list = [b] if return_beliefs else None

        for t in range(L - 1):
            oh_at = oh_a[:, t, :]
            c_t = core._mode_weights(b, oh_at)
            if R > 1:
                interact_sum = interact_sum + mx.mean(mx.sum(c_t[:, :, 1:], axis=-1), axis=0)

            b_kb = mx.transpose(b, (1, 0, 2))
            all_next = mx.matmul(b_kb, T_flat).reshape(K, B, R, A, S)
            all_next = mx.transpose(all_next, (1, 0, 2, 3, 4))
            act_next = mx.sum(all_next * oh_at[:, None, None, :, None], axis=3)
            b_pred = mx.sum(act_next * c_t[:, :, :, None], axis=2)
            b_pred = b_pred / mx.maximum(mx.sum(b_pred, axis=-1, keepdims=True), 1e-12)
            pred_beliefs.append(b_pred)

            if t < roll_start:
                lrt = log_r[:, t + 1, :, :]
                mt = mx.max(lrt, axis=-1, keepdims=True)
                rt = mx.exp(lrt - mt)
                unnorm = b_pred * rt
                b = unnorm / mx.maximum(mx.sum(unnorm, axis=-1, keepdims=True), 1e-12)
            else:
                b = b_pred
            usage = usage + mx.sum(b, axis=0)
            if return_beliefs:
                belief_list.append(b)

        b_pred_all = mx.stack(pred_beliefs, axis=1)
        M = B * (L - 1)
        bp_k = mx.transpose(b_pred_all.reshape(M, K, S), (1, 0, 2))

        if ref_e is None:
            pos_idx = (mx.arange(B, dtype=mx.int32)[:, None] * L + mx.arange(1, L, dtype=mx.int32)[None, :]).reshape(M)
        else:
            pos_idx = None

        s_max = mx.max(bank_scores_k, axis=-1, keepdims=True)
        exp_bank = mx.exp(bank_scores_k - s_max)
        mix_k = mx.matmul(bp_k, mx.transpose(exp_bank, (0, 2, 1)))
        log_p_joint = mx.sum(mx.transpose(s_max, (0, 2, 1)) + mx.log(mx.maximum(mix_k, 1e-12)), axis=0)

        N_bank = float(bank_scores_k.shape[1])
        log_z_joint = mx.logsumexp(log_p_joint, axis=-1) - math.log(max(N_bank, 1.0))

        if pos_idx is not None:
            pos_log_p = mx.take_along_axis(log_p_joint, pos_idx[:, None], axis=-1)[:, 0]
        else:
            pos_scores_k = log_r_kns.reshape(K, B, L, S)[:, :, 1:, :].reshape(K, M, S)
            ps_max = mx.max(pos_scores_k, axis=-1, keepdims=True)
            pos_mix = mx.sum(bp_k * mx.exp(pos_scores_k - ps_max), axis=-1)
            pos_log_p = mx.sum(ps_max[:, :, 0] + mx.log(mx.maximum(pos_mix, 1e-12)), axis=0)

        joint_nce_loss = -mx.mean(pos_log_p - log_z_joint)
        p_bar = usage / mx.maximum(mx.sum(usage, axis=-1, keepdims=True), 1e-12)
        ent_usage = -mx.mean(mx.sum(p_bar * mx.log(mx.maximum(p_bar, 1e-12)), axis=-1))
        gate_activity = interact_sum / max(L - 1, 1)

        out = (joint_nce_loss, ent_usage, e_chunks)
        if return_beliefs:
            out = out + (mx.stack(belief_list, axis=1),)
        if return_gate_activity:
            out = out + (gate_activity,)
        return out

    def imagine_k_steps(self, b_start, a_future):
        return self.core.imagine_k_steps(b_start, a_future)


# ========================================= Factored Continuous-Action Visual SB-JEPA


class FactoredContinuousActionVisualSBJEPA(nn.Module):
    """Factored K-sphere continuous-action visual SB-JEPA (S^K resolution in O(K*S)!).

    Instead of tiling a continuous 2D manifold with 1 coarse sphere (S=96 -> ~10x10),
    factors belief space into K continuous-action amplitude-basis spheres (e.g.
    K=2, S=48 -> 48^2 = 2,304 effective spatial states in O(96) width!), trained
    with exact O(S^K) distributive-law compositional InfoNCE and open-loop rollouts.
    """

    def __init__(
        self,
        img_size=16,
        in_channels=3,
        n_factors=2,
        n_states=48,
        factor_dim=8,
        act_dim=2,
        n_basis=12,
        trans_mode="sphere",
        kappa=8.0,
        tau=2.5,
        seed=0,
    ):
        super().__init__()
        self.img_size = int(img_size)
        self.in_channels = int(in_channels)
        self.n_factors = int(n_factors)
        self.n_states = int(n_states)
        self.factor_dim = int(factor_dim)
        self.act_dim = int(act_dim)
        self.n_basis = int(n_basis)
        self.trans_mode = trans_mode
        self._fixed_kappa = float(kappa)

        rng = np.random.default_rng(seed)
        self.enc = PixelConvEncoder(
            emb_dim=n_factors * factor_dim, img_size=img_size, in_channels=in_channels, normalize=False,
        )
        W0 = rng.normal(size=(n_factors, n_states, factor_dim)).astype(np.float32)
        W0 /= np.linalg.norm(W0, axis=-1, keepdims=True) + 1e-8
        self.prototypes = mx.array(W0)

        self.act_fc1 = nn.Linear(act_dim, 32)
        self.act_fc2 = nn.Linear(32, n_factors * n_basis)

        alpha_dir = np.full(n_states, float(tau) / n_states, dtype=np.float64)
        P0 = np.empty((n_factors, n_basis, n_states, n_states), dtype=np.float64)
        for k in range(n_factors):
            for m in range(n_basis):
                for s in range(n_states):
                    P0[k, m, s] = rng.dirichlet(alpha_dir)

        if trans_mode == "sphere":
            u0 = 2.0 * np.sqrt(np.maximum(P0, 1e-12))
            u0 /= np.sqrt(np.sum(u0 * u0, axis=-1, keepdims=True) + 1e-12)
            self.basis_param = mx.array((2.0 * u0).astype(np.float32))
        elif trans_mode == "softmax":
            z0 = np.log(np.maximum(P0, 1e-12))
            z0 -= z0.mean(axis=-1, keepdims=True)
            self.basis_param = mx.array(z0.astype(np.float32))
        else:
            raise ValueError(f"unknown trans_mode: {trans_mode}")

    def encode(self, imgs):
        lead = imgs.shape[:-3]
        raw = self.enc(imgs)
        return _l2_normalize(raw.reshape(lead + (self.n_factors, self.factor_dim)))

    def unit_prototypes(self):
        return _l2_normalize(self.prototypes)  # (K, S, d_k)

    def project_params(self):
        if self.trans_mode == "sphere":
            self.basis_param = project_to_sphere(self.basis_param, radius=2.0)
        self.prototypes = _l2_normalize(self.prototypes)

    def action_transitions(self, acts):
        """Synthesize per-factor continuous-action transition matrices T(a) of shape (..., K, S, S)."""
        lead = acts.shape[:-1]
        K, M, S = self.n_factors, self.n_basis, self.n_states
        a_flat = acts.reshape(-1, self.act_dim)
        N = a_flat.shape[0]
        logits = self.act_fc2(nn.silu(self.act_fc1(a_flat))).reshape(N, K, M)
        alpha = mx.softmax(logits, axis=-1)  # (N, K, M)
        # Batched over K: (K, N, M) @ (K, M, S*S) -> (K, N, S*S) -> (..., K, S, S)
        alpha_k = mx.transpose(alpha, (1, 0, 2))
        raw_k = mx.matmul(alpha_k, self.basis_param.reshape(K, M, S * S))
        raw = mx.transpose(raw_k, (1, 0, 2)).reshape(lead + (K, S, S))
        if self.trans_mode == "sphere":
            u2 = raw * raw
            return u2 / (mx.sum(u2, axis=-1, keepdims=True) + 1e-12)
        return mx.softmax(raw, axis=-1)

    def _per_factor_log_density_ratios(self, e_chunks, ref_e=None):
        B, L, K, d_k = e_chunks.shape
        W = self.unit_prototypes()
        kap = self._fixed_kappa
        e_k = mx.transpose(e_chunks.reshape(-1, K, d_k), (1, 0, 2))
        scores = kap * mx.matmul(e_k, mx.transpose(W, (0, 2, 1)))
        if ref_e is None:
            ref_scores = scores
        else:
            ref_k = mx.transpose(ref_e.reshape(-1, K, d_k), (1, 0, 2))
            ref_scores = kap * mx.matmul(ref_k, mx.transpose(W, (0, 2, 1)))
        n_ref = float(ref_scores.shape[1])
        log_z = mx.logsumexp(ref_scores, axis=1, keepdims=True) - math.log(max(n_ref, 1.0))
        log_r = scores - log_z
        ref_log_r = ref_scores - log_z
        return mx.transpose(log_r, (1, 0, 2)).reshape(B, L, K, self.n_states), log_r, ref_log_r

    def forward_filter(self, img_chunks, act_chunks, ref_e=None, return_beliefs=False, rollout_steps=0):
        e_chunks = self.encode(img_chunks)  # (B, L, K, d_k)
        B, L, K, _ = e_chunks.shape
        S = self.n_states
        roll_h = max(0, min(int(rollout_steps), max(L - 2, 0)))
        roll_start = (L - 1) - roll_h

        log_r, log_r_kns, bank_scores_k = self._per_factor_log_density_ratios(e_chunks, ref_e=ref_e)
        T_seq = self.action_transitions(act_chunks)  # (B, L-1, K, S, S)

        lr0 = log_r[:, 0, :, :]
        m0 = mx.max(lr0, axis=-1, keepdims=True)
        r0 = mx.exp(lr0 - m0)
        b = r0 / mx.maximum(mx.sum(r0, axis=-1, keepdims=True), 1e-12)  # (B, K, S)

        usage = mx.sum(b, axis=0)
        pred_beliefs = []
        belief_list = [b] if return_beliefs else None

        for t in range(L - 1):
            b_pred = mx.matmul(b[:, :, None, :], T_seq[:, t, :, :, :])[:, :, 0, :]  # (B, K, S)
            b_pred = b_pred / mx.maximum(mx.sum(b_pred, axis=-1, keepdims=True), 1e-12)
            pred_beliefs.append(b_pred)
            if t < roll_start:
                lrt = log_r[:, t + 1, :, :]
                mt = mx.max(lrt, axis=-1, keepdims=True)
                rt = mx.exp(lrt - mt)
                unnorm = b_pred * rt
                b = unnorm / mx.maximum(mx.sum(unnorm, axis=-1, keepdims=True), 1e-12)
            else:
                b = b_pred
            usage = usage + mx.sum(b, axis=0)
            if return_beliefs:
                belief_list.append(b)

        # Exact O(S^K) compositional InfoNCE in O(K*M*N*S).
        b_pred_all = mx.stack(pred_beliefs, axis=1)
        M = B * (L - 1)
        bp_k = mx.transpose(b_pred_all.reshape(M, K, S), (1, 0, 2))
        if ref_e is None:
            pos_idx = (mx.arange(B, dtype=mx.int32)[:, None] * L + mx.arange(1, L, dtype=mx.int32)[None, :]).reshape(M)
        else:
            pos_idx = None

        s_max = mx.max(bank_scores_k, axis=-1, keepdims=True)
        exp_bank = mx.exp(bank_scores_k - s_max)
        mix_k = mx.matmul(bp_k, mx.transpose(exp_bank, (0, 2, 1)))
        log_p_joint = mx.sum(mx.transpose(s_max, (0, 2, 1)) + mx.log(mx.maximum(mix_k, 1e-12)), axis=0)

        N_bank = float(bank_scores_k.shape[1])
        log_z_joint = mx.logsumexp(log_p_joint, axis=-1) - math.log(max(N_bank, 1.0))

        if pos_idx is not None:
            pos_log_p = mx.take_along_axis(log_p_joint, pos_idx[:, None], axis=-1)[:, 0]
        else:
            pos_scores_k = log_r_kns.reshape(K, B, L, S)[:, :, 1:, :].reshape(K, M, S)
            ps_max = mx.max(pos_scores_k, axis=-1, keepdims=True)
            pos_mix = mx.sum(bp_k * mx.exp(pos_scores_k - ps_max), axis=-1)
            pos_log_p = mx.sum(ps_max[:, :, 0] + mx.log(mx.maximum(pos_mix, 1e-12)), axis=0)

        joint_nce = -mx.mean(pos_log_p - log_z_joint)
        p_bar = usage / mx.maximum(mx.sum(usage, axis=-1, keepdims=True), 1e-12)
        ent_usage = -mx.mean(mx.sum(p_bar * mx.log(mx.maximum(p_bar, 1e-12)), axis=-1))
        if return_beliefs:
            return joint_nce, ent_usage, e_chunks, mx.stack(belief_list, axis=1)
        return joint_nce, ent_usage, e_chunks

    def imagine_k_steps(self, b_start, a_future):
        """Open-loop continuous-action imagination over K spheres: (M, K, S) -> (M, H, K, S)."""
        T_seq = self.action_transitions(a_future)  # (M, H, K, S, S)
        b = b_start
        rolls = []
        for step in range(int(a_future.shape[1])):
            b = mx.matmul(b[:, :, None, :], T_seq[:, step, :, :, :])[:, :, 0, :]
            b = b / mx.maximum(mx.sum(b, axis=-1, keepdims=True), 1e-12)
            rolls.append(b)
        return mx.stack(rolls, axis=1)


# ========================================= Unified Fiber-Bundle Spherical Belief-JEPA


class FiberSBJEPA(nn.Module):
    """Unified Fiber-Bundle Spherical Belief-JEPA on Delta^{S-1} x R^{fiber_dim}.

    Combines BOTH worlds in one decoder-free, EMA-free, SIGReg-free JEPA:
      1. Base Manifold (Fisher-Rao Sphere b_t in Delta^{S-1}):
         Exact multimodal Bayes filtering + amplitude-basis continuous-action
         spherical transitions T(a_t) = u(a_t)^2 / ||u(a_t)||^2. Handles
         perceptual aliasing, landmarks, and supplies observation-entropy
         confidence H_obs(e_t) to the continuous fiber!
      2. Smooth Continuous Fiber (z_t in R^{fiber_dim}):
         Residual continuous dynamics z_{t+1|t} = c * z_t + Delta(z_t, b_t, a_t)
         with ZERO spatial quantization error, updated by an information-gated
         Kalman filter z_{t+1} = (1 - g) * z_{t+1|t} + g * y(I_{t+1}).
         Inside aliased zones, g -> 0 so z coasts smoothly on dead-reckoning;
         at landmarks, g -> 1 to eliminate drift!
      3. Bayesian Missing-Observation Rollouts (g = 0):
         Unlike GRU-JEPA, open-loop rollouts NEVER feed predicted embeddings
         e_hat back into the encoder/recurrence — they simply set g = 0 and
         evolve (b, z) contractively!
    """

    def __init__(
        self,
        img_size=16,
        in_channels=3,
        emb_dim=16,
        fiber_dim=32,
        act_dim=2,
        n_states=64,
        n_basis=12,
        kappa=8.0,
        tau=2.5,
        enc_hidden=96,
        fiber_decay=0.98,
        fiber_bound=2.5,
        fiber_step_scale=0.5,
        init_identity=False,
        use_sphere=True,
        causal_enc=False,
        use_coord_conv=False,
        seed=0,
    ):
        super().__init__()
        self.img_size = int(img_size)
        self.in_channels = int(in_channels)
        self.emb_dim = int(emb_dim)
        self.fiber_dim = int(fiber_dim)
        self.act_dim = int(act_dim)
        self.n_states = int(n_states)
        self.n_basis = int(n_basis)
        self._fixed_kappa = float(kappa)
        self._fiber_decay = float(fiber_decay)
        self._fiber_bound = float(fiber_bound)
        self._fiber_step_scale = float(fiber_step_scale)
        self.use_sphere = bool(use_sphere)
        self.causal_enc = bool(causal_enc)
        self.use_coord_conv = bool(use_coord_conv)

        rng = np.random.default_rng(seed)
        # Shared CNN encoder: when causal_enc=True, outputs pure emb_dim and obs_fc maps e -> y
        # so passive world-model losses can stop-grad e without starving y of gradients!
        enc_out = emb_dim if self.causal_enc else (emb_dim + fiber_dim)
        self.enc = PixelConvEncoder(
            emb_dim=enc_out, img_size=img_size, in_channels=in_channels,
            hidden_dim=int(enc_hidden), normalize=False, use_coord_conv=self.use_coord_conv,
        )
        if self.causal_enc:
            self._enc_mean = mx.zeros((1, emb_dim), dtype=mx.float32)
            self._has_enc_mean = False
            self.obs_fc1 = nn.Linear(emb_dim, 48)
            self.obs_fc2 = nn.Linear(48, fiber_dim)

        # ---- Base Fisher-Rao sphere parameters ----
        W0 = rng.normal(size=(n_states, emb_dim)).astype(np.float32)
        W0 /= np.linalg.norm(W0, axis=-1, keepdims=True) + 1e-8
        self.prototypes = mx.array(W0)

        self.act_fc1 = nn.Linear(act_dim, 32)
        self.act_fc2 = nn.Linear(32, n_basis)

        alpha_dir = np.full(n_states, float(tau) / n_states, dtype=np.float64)
        P0 = np.empty((n_basis, n_states, n_states), dtype=np.float64)
        for m in range(n_basis):
            for s in range(n_states):
                P0[m, s] = rng.dirichlet(alpha_dir)
        u0 = 2.0 * np.sqrt(np.maximum(P0, 1e-12))
        u0 /= np.sqrt(np.sum(u0 * u0, axis=-1, keepdims=True) + 1e-12)
        self.basis_param = mx.array((2.0 * u0).astype(np.float32))

        # ---- Smooth continuous fiber dynamics & information-gated Kalman update ----
        self.b_proj = nn.Linear(n_states, 16)
        self.act_lin = nn.Linear(act_dim, fiber_dim)  # direct smooth Euclidean action integrator!
        self.dyn_fc1 = nn.Linear(fiber_dim + 16 + act_dim, 64)
        self.dyn_fc2 = nn.Linear(64, fiber_dim)
        if init_identity:
            # Start continuous fiber dynamics near identity so z_pred matches z_filt scale from step 0.
            self.dyn_fc2.weight = mx.zeros_like(self.dyn_fc2.weight)
            self.dyn_fc2.bias = mx.zeros_like(self.dyn_fc2.bias)
            self.act_lin.weight = self.act_lin.weight * 0.1
            self.act_lin.bias = mx.zeros_like(self.act_lin.bias)

        # Kalman gain gate conditioned on [z_pred, y_obs, b_post_proj, H_obs_norm].
        self.gate_fc1 = nn.Linear(2 * fiber_dim + 16 + 1, 48)
        self.gate_fc2 = nn.Linear(48, fiber_dim)

        # Joint fiber + sphere predictive readout -> S^{emb_dim - 1}.
        self.read_fc1 = nn.Linear(fiber_dim + 16, 64)
        self.read_fc2 = nn.Linear(64, emb_dim)

        # Lightweight training-only Inverse Dynamics heads (1-step & 4-step cumulative action)
        # for Causal-Decoupled anti-nuisance training (never used at inference!).
        self.idm_fc1 = nn.Linear(2 * emb_dim, 32)
        self.idm_fc2 = nn.Linear(32, act_dim)
        self.idm_fc2.weight = self.idm_fc2.weight * 0.05
        self.idm_fc2.bias = mx.zeros_like(self.idm_fc2.bias)
        self.midm_fc1 = nn.Linear(2 * emb_dim, 32)
        self.midm_fc2 = nn.Linear(32, act_dim)
        self.midm_fc2.weight = self.midm_fc2.weight * 0.05
        self.midm_fc2.bias = mx.zeros_like(self.midm_fc2.bias)

    def _encode_causal_raw(self, imgs):
        raw = self.enc(imgs)
        lead = raw.shape[:-1]
        raw_f = raw.reshape(-1, self.emb_dim)
        if self.training and raw_f.shape[0] > 1:
            mu = mx.mean(raw_f, axis=0, keepdims=True)
            mu_det = mx.stop_gradient(mu)
            if not self._has_enc_mean:
                self._enc_mean = mu_det
                self._has_enc_mean = True
            else:
                self._enc_mean = 0.95 * self._enc_mean + 0.05 * mu_det
            raw_f = raw_f - mu
        elif self._has_enc_mean:
            raw_f = raw_f - self._enc_mean
        return _l2_normalize(raw_f.reshape(lead + (self.emb_dim,)))

    def encode_both(self, imgs):
        """imgs: (..., H, W, C) -> (e in S^{emb_dim-1}, y in (-2, 2)^{fiber_dim})."""
        if self.causal_enc:
            e = self._encode_causal_raw(imgs)
            y = 2.0 * mx.tanh(self.obs_fc2(nn.silu(self.obs_fc1(e))))
        else:
            raw = self.enc(imgs)
            e = _l2_normalize(raw[..., :self.emb_dim])
            y = 2.0 * mx.tanh(raw[..., self.emb_dim:])
        return e, y

    def encode(self, imgs):
        return self.encode_both(imgs)[0]

    def unit_prototypes(self):
        return _l2_normalize(self.prototypes)

    def project_params(self):
        self.basis_param = project_to_sphere(self.basis_param, radius=2.0)
        self.prototypes = _l2_normalize(self.prototypes)

    def action_transitions(self, acts):
        lead = acts.shape[:-1]
        M, S = self.n_basis, self.n_states
        a_flat = acts.reshape(-1, self.act_dim)
        alpha = mx.softmax(self.act_fc2(nn.silu(self.act_fc1(a_flat))), axis=-1)
        raw = (alpha @ self.basis_param.reshape(M, S * S)).reshape(lead + (S, S))
        u2 = raw * raw
        return u2 / (mx.sum(u2, axis=-1, keepdims=True) + 1e-12)

    def _fiber_predict(self, z, b, a_t):
        """Smooth contractive continuous-fiber step conditioned on belief b and action a_t."""
        bp = nn.silu(self.b_proj(b)) if self.use_sphere else mx.zeros((z.shape[0], 16), dtype=z.dtype)
        delta = self.act_lin(a_t) + self.dyn_fc2(nn.silu(self.dyn_fc1(mx.concatenate([z, bp, a_t], axis=-1))))
        # Gentle contractive bound keeps open-loop rollouts strictly bounded & stable!
        bnd = self._fiber_bound
        return bnd * mx.tanh((self._fiber_decay * z + self._fiber_step_scale * delta) / bnd)

    def _fiber_readout(self, z, b):
        bp = nn.silu(self.b_proj(b)) if self.use_sphere else mx.zeros((z.shape[0], 16), dtype=z.dtype)
        return _l2_normalize(self.read_fc2(nn.silu(self.read_fc1(mx.concatenate([z, bp], axis=-1)))))

    def log_density_ratios(self, e_chunks, ref_e=None):
        B, L, d = e_chunks.shape
        W = self.unit_prototypes()
        kap = self._fixed_kappa
        e_flat = e_chunks.reshape(-1, d)
        scores = kap * (e_flat @ W.T)
        ref_scores = scores if ref_e is None else kap * (ref_e.reshape(-1, d) @ W.T)
        n_ref = float(ref_scores.shape[0])
        log_z = mx.logsumexp(ref_scores, axis=0, keepdims=True) - math.log(max(n_ref, 1.0))
        return (scores - log_z).reshape(B, L, self.n_states)

    def forward_filter(
        self,
        img_chunks,
        act_chunks,
        ref_e=None,
        return_states=False,
        rollout_steps=0,
        align_weight=0.0,
        idm_weight=0.0,
        ac_weight=0.0,
        ac4_weight=0.0,
        passive_enc_scale=0.15,
    ):
        """Joint Fisher-Rao sphere + Kalman-gated continuous fiber filtering (+ missing-obs rollout).

        Args:
          align_weight: if > 0, adds stop-grad Kalman innovation MSE(z_pred_dyn, sg(z_post))
            on filtered steps so open-loop z_pred shares the exact coordinate scale of
            filtered z_post without leaking collapse/slowness gradients into the encoder.
          idm_weight: if > 0, adds normalized 1-step + 4-step inverse dynamics loss on e_raw.
          ac_weight:  if > 0, adds vectorized Action-Counterfactual CMI (true vs rolled actions)
            directly against e_raw (0.0 identically on collapse and on action-independent nuisances!).
          ac4_weight: if > 0, adds vectorized 4-step open-loop Action-Counterfactual CMI against e_raw
            to incentivize multi-step contact dynamics (e.g. Push-T block) without nuisance leak.
          passive_enc_scale: straight-through gradient multiplier (default 0.15) on passive forward
            PMI into the CNN encoder when causal_enc=True — retains static/contact objects (Push-T)
            while letting IDM+AC-CMI overpower autocorrelated lighting (Two-Room)!

        Returns:
          total_pred_loss: sphere_nce + fiber_nce (+ optional align / IDM / AC-CMI)
          ent_usage:       marginal sphere belief entropy for state consolidation
          e_chunks:        (B, L, emb_dim) unit observation embeddings
          (optional if return_states): b_seq (B, L, S), z_seq (B, L, fiber_dim)
        """
        if self.causal_enc:
            e_raw = self._encode_causal_raw(img_chunks)
            if idm_weight > 0.0 or ac_weight > 0.0 or ac4_weight > 0.0:
                a_p = float(passive_enc_scale)
                e_chunks = a_p * e_raw + (1.0 - a_p) * mx.stop_gradient(e_raw)
            else:
                e_chunks = e_raw
            y_chunks = 2.0 * mx.tanh(self.obs_fc2(nn.silu(self.obs_fc1(e_chunks))))
        else:
            e_raw, y_chunks = self.encode_both(img_chunks)
            e_chunks = e_raw

        B, L, _ = e_chunks.shape
        S = self.n_states
        inv_log_s = 1.0 / max(math.log(float(S)), 1.0)
        roll_h = max(0, min(int(rollout_steps), max(L - 2, 0)))
        roll_start = (L - 1) - roll_h

        if self.use_sphere:
            log_r = self.log_density_ratios(e_chunks, ref_e=ref_e)
            T_seq = self.action_transitions(act_chunks)  # (B, L-1, S, S)
            lr0 = log_r[:, 0, :]
            m0 = mx.max(lr0, axis=-1, keepdims=True)
            r0 = mx.exp(lr0 - m0)
            b = r0 / mx.maximum(mx.sum(r0, axis=-1, keepdims=True), 1e-12)
        else:
            b = mx.full((B, S), 1.0 / float(S), dtype=mx.float32)
        z = y_chunks[:, 0, :]

        usage = mx.sum(b, axis=0)
        sphere_neg_pmi = mx.array(0.0, dtype=mx.float32)
        align_sum = mx.array(0.0, dtype=mx.float32)
        n_align = 0
        e_hat_list = []
        need_traj = return_states or (ac_weight > 0.0) or (ac4_weight > 0.0)
        b_list = [b] if need_traj else None
        z_list = [z] if need_traj else None

        for t in range(L - 1):
            b_prev, z_prev = b, z
            if self.use_sphere:
                b_pred = mx.matmul(b[:, None, :], T_seq[:, t, :, :])[:, 0, :]
                b_pred = b_pred / mx.maximum(mx.sum(b_pred, axis=-1, keepdims=True), 1e-12)
            else:
                b_pred = b
            z_pred = self._fiber_predict(z, b, act_chunks[:, t, :])
            e_hat_list.append(self._fiber_readout(z_pred, b_pred))

            if self.use_sphere:
                lrt = log_r[:, t + 1, :]
                mt = mx.max(lrt, axis=-1, keepdims=True)
                rt = mx.exp(lrt - mt)
                unnorm = b_pred * rt
                c_t = mx.sum(unnorm, axis=-1)
                log_ev = mt[:, 0] + mx.log(mx.maximum(c_t, 1e-12))
                sphere_neg_pmi = sphere_neg_pmi - mx.mean(log_ev)

            if t < roll_start:
                yt = y_chunks[:, t + 1, :]
                if self.use_sphere:
                    b = unnorm / mx.maximum(c_t[:, None], 1e-12)
                    p_obs = rt / mx.maximum(mx.sum(rt, axis=-1, keepdims=True), 1e-12)
                    h_obs = (-mx.sum(p_obs * mx.log(mx.maximum(p_obs, 1e-12)), axis=-1, keepdims=True)) * inv_log_s
                    bp_post = nn.silu(self.b_proj(b))
                else:
                    h_obs = mx.zeros((B, 1), dtype=mx.float32)
                    bp_post = mx.zeros((B, 16), dtype=mx.float32)
                g = mx.sigmoid(self.gate_fc2(nn.silu(self.gate_fc1(mx.concatenate([z_pred, yt, bp_post, h_obs], axis=-1)))))
                z = (1.0 - g) * z_pred + g * yt
                if align_weight > 0.0:
                    # Stop-grad inputs so alignment ONLY calibrates fiber dynamics (ZERO collapse/slowness gradient into encoder!).
                    z_pred_dyn = self._fiber_predict(mx.stop_gradient(z_prev), mx.stop_gradient(b_prev), act_chunks[:, t, :])
                    align_sum = align_sum + mx.mean((z_pred_dyn - mx.stop_gradient(z)) ** 2)
                    n_align += 1
            else:
                # Bayesian missing-observation open-loop rollout (g = 0, zero feedback instability!).
                b = b_pred
                z = z_pred

            usage = usage + mx.sum(b, axis=0)
            if need_traj:
                b_list.append(b)
                z_list.append(z)

        sphere_loss = sphere_neg_pmi / max(L - 1, 1)
        self._last_sphere_pmi = -mx.stop_gradient(sphere_loss) / math.log(2.0)

        # Joint fiber + sphere InfoNCE prediction loss (provably 0.0 on collapsed encoder!).
        e_hat = mx.stack(e_hat_list, axis=1)  # (B, L-1, d)
        d = self.emb_dim
        e_bank = e_chunks.reshape(-1, d) if ref_e is None else ref_e.reshape(-1, d)
        eh_f = e_hat.reshape(-1, d)
        et_f = e_chunks[:, 1:, :].reshape(-1, d)
        kap = self._fixed_kappa
        pos = kap * mx.sum(eh_f * et_f, axis=-1)
        log_z = mx.logsumexp(kap * (eh_f @ e_bank.T), axis=-1) - math.log(float(e_bank.shape[0]))
        fiber_loss = -mx.mean(pos - log_z)

        total_pred_loss = (0.5 * sphere_loss + 0.5 * fiber_loss) if self.use_sphere else fiber_loss
        if align_weight > 0.0 and n_align > 0:
            total_pred_loss = total_pred_loss + float(align_weight) * (align_sum / float(n_align))

        # Optional action-causal encoder objectives (0.0 reward for autocorrelated exogenous nuisances!).
        self._last_idm_loss = mx.array(0.0, dtype=mx.float32)
        if idm_weight > 0.0:
            a_hat = self.idm_fc2(nn.silu(self.idm_fc1(mx.concatenate([e_raw[:, :-1], e_raw[:, 1:]], axis=-1))))
            a_var = mx.maximum(mx.mean(act_chunks * act_chunks), 1e-4)
            idm_l = mx.mean((a_hat - act_chunks) ** 2) / a_var
            if L >= 6:
                k_m = 4
                a_cum = (
                    act_chunks[:, : L - k_m]
                    + act_chunks[:, 1 : L - k_m + 1]
                    + act_chunks[:, 2 : L - k_m + 2]
                    + act_chunks[:, 3 : L - k_m + 3]
                )
                ac_hat = self.midm_fc2(nn.silu(self.midm_fc1(mx.concatenate([e_raw[:, : L - k_m], e_raw[:, k_m:]], axis=-1))))
                ac_var = mx.maximum(mx.mean(a_cum * a_cum), 1e-4)
                idm_l = idm_l + mx.mean((ac_hat - a_cum) ** 2) / ac_var
            self._last_idm_loss = mx.stop_gradient(idm_l)
            total_pred_loss = total_pred_loss + float(idm_weight) * idm_l

        if ac_weight > 0.0 and B >= 2:
            b_prev_seq = mx.stop_gradient(mx.stack(b_list[:-1], axis=1))  # (B, L-1, S)
            z_prev_seq = mx.stop_gradient(mx.stack(z_list[:-1], axis=1))  # (B, L-1, F)
            k_cf = min(5, B - 1)
            a_all = mx.stack([act_chunks] + [mx.roll(act_chunks, shift=k, axis=0) for k in range(1, k_cf + 1)], axis=0)
            b_exp = mx.broadcast_to(b_prev_seq[None], (k_cf + 1, B, L - 1, S))
            z_exp = mx.broadcast_to(z_prev_seq[None], (k_cf + 1, B, L - 1, self.fiber_dim))
            n_all = (k_cf + 1) * B * (L - 1)
            if self.use_sphere:
                T_all = self.action_transitions(a_all)
                bp_all = mx.matmul(b_exp.reshape(n_all, 1, S), T_all.reshape(n_all, S, S))[:, 0, :]
                bp_all = bp_all / mx.maximum(mx.sum(bp_all, axis=-1, keepdims=True), 1e-12)
            else:
                bp_all = b_exp.reshape(n_all, S)
            zp_all = self._fiber_predict(z_exp.reshape(n_all, self.fiber_dim), b_exp.reshape(n_all, S), a_all.reshape(n_all, self.act_dim))
            eh_cf = self._fiber_readout(zp_all, bp_all).reshape(k_cf + 1, B, L - 1, d)
            logits_cf = kap * mx.sum(eh_cf * e_raw[None, :, 1:, :], axis=-1)
            ac_loss = -mx.mean(logits_cf[0] - mx.logsumexp(logits_cf, axis=0) + math.log(float(k_cf + 1)))
            total_pred_loss = total_pred_loss + float(ac_weight) * ac_loss

        if ac4_weight > 0.0 and B >= 2 and L >= 6:
            starts = list(range(0, L - 4, 4))
            M_a = len(starts)
            b_seq_all = mx.stop_gradient(mx.stack(b_list, axis=1))  # (B, L, S)
            z_seq_all = mx.stop_gradient(mx.stack(z_list, axis=1))  # (B, L, F)
            b0 = mx.stack([b_seq_all[:, s] for s in starts], axis=1)              # (B, M_a, S)
            z0 = mx.stack([z_seq_all[:, s] for s in starts], axis=1)              # (B, M_a, F)
            e_tgt = mx.stack([e_raw[:, s + 4] for s in starts], axis=1)           # (B, M_a, d)
            a_win = mx.stack([act_chunks[:, s : s + 4] for s in starts], axis=1)  # (B, M_a, 4, act_dim)

            k_cf = min(5, B - 1)
            a_cf = mx.stack([a_win] + [mx.roll(a_win, shift=k, axis=0) for k in range(1, k_cf + 1)], axis=0)
            n_cf = (k_cf + 1) * B * M_a
            b0_flat = mx.broadcast_to(b0[None], (k_cf + 1, B, M_a, S)).reshape(n_cf, S)
            z0_flat = mx.broadcast_to(z0[None], (k_cf + 1, B, M_a, self.fiber_dim)).reshape(n_cf, self.fiber_dim)
            a_flat = a_cf.reshape(n_cf, 4, self.act_dim)
            _, _, e_rolls = self.imagine_k_steps(b0_flat, z0_flat, a_flat)
            eh_cf4 = e_rolls[:, -1, :].reshape(k_cf + 1, B, M_a, d)
            logits_cf4 = kap * mx.sum(eh_cf4 * e_tgt[None], axis=-1)
            ac4_loss = -mx.mean(logits_cf4[0] - mx.logsumexp(logits_cf4, axis=0) + math.log(float(k_cf + 1)))
            total_pred_loss = total_pred_loss + float(ac4_weight) * ac4_loss

        p_bar = usage / mx.maximum(mx.sum(usage), 1e-12)
        ent_usage = -mx.sum(p_bar * mx.log(mx.maximum(p_bar, 1e-12)))

        if return_states:
            return total_pred_loss, ent_usage, e_raw, mx.stack(b_list, axis=1), mx.stack(z_list, axis=1)
        return total_pred_loss, ent_usage, e_raw

    def imagine_k_steps(self, b_start, z_start, a_future):
        """Pure open-loop (g=0) continuous-action rollout on Delta^{S-1} x R^{fiber_dim}.

        Returns (b_rolls (M, H, S), z_rolls (M, H, F), e_rolls (M, H, d)).
        """
        T_seq = self.action_transitions(a_future) if self.use_sphere else None  # (M, H, S, S)
        b, z = b_start, z_start
        b_rolls, z_rolls, e_rolls = [], [], []
        for step in range(int(a_future.shape[1])):
            if self.use_sphere:
                b_next = mx.matmul(b[:, None, :], T_seq[:, step, :, :])[:, 0, :]
                b_next = b_next / mx.maximum(mx.sum(b_next, axis=-1, keepdims=True), 1e-12)
            else:
                b_next = b
            z_next = self._fiber_predict(z, b, a_future[:, step, :])
            e_next = self._fiber_readout(z_next, b_next)
            b, z = b_next, z_next
            b_rolls.append(b)
            z_rolls.append(z)
            e_rolls.append(e_next)
        return mx.stack(b_rolls, axis=1), mx.stack(z_rolls, axis=1), mx.stack(e_rolls, axis=1)



