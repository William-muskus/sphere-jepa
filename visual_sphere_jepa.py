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
    """Lightweight pure-pixel NHWC CNN mapping (..., 16, 16, 3) -> S^{emb_dim-1}."""

    def __init__(self, emb_dim=16, img_size=16, in_channels=3):
        super().__init__()
        self.emb_dim = int(emb_dim)
        self.img_size = int(img_size)
        self.in_channels = int(in_channels)
        # 16x16x3 -> 8x8x24 -> 4x4x48 -> global + spatial summary -> emb_dim
        self.conv1 = nn.Conv2d(in_channels, 24, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(48, 48, kernel_size=3, stride=2, padding=1)
        grid = max(img_size // 8, 1)
        flat_dim = grid * grid * 48
        self.ln = nn.LayerNorm(flat_dim)
        self.fc1 = nn.Linear(flat_dim, 64)
        self.fc2 = nn.Linear(64, emb_dim)

    def __call__(self, imgs):
        """imgs: (..., H, W, C) float32 -> (..., emb_dim) unit-norm embeddings."""
        lead = imgs.shape[:-3]
        H, W, C = imgs.shape[-3], imgs.shape[-2], imgs.shape[-1]
        x = imgs.reshape(-1, H, W, C)
        x = nn.silu(self.conv1(x))
        x = nn.silu(self.conv2(x))
        x = nn.silu(self.conv3(x))
        x = x.reshape(x.shape[0], -1)
        x = nn.silu(self.fc1(self.ln(x)))
        e = _l2_normalize(self.fc2(x))
        return e.reshape(lead + (self.emb_dim,))


class PixelConvDecoder(nn.Module):
    """Matched lightweight pixel decoder for the Pixel-Reconstruction baseline."""

    def __init__(self, in_dim, img_size=16, out_channels=3):
        super().__init__()
        self.grid = max(img_size // 8, 1)
        self.fc = nn.Linear(in_dim, self.grid * self.grid * 48)
        self.deconv1 = nn.ConvTranspose2d(48, 48, kernel_size=4, stride=2, padding=1)
        self.deconv2 = nn.ConvTranspose2d(48, 24, kernel_size=4, stride=2, padding=1)
        self.deconv3 = nn.ConvTranspose2d(24, out_channels, kernel_size=4, stride=2, padding=1)

    def __call__(self, z):
        lead = z.shape[:-1]
        x = nn.silu(self.fc(z.reshape(-1, z.shape[-1])))
        x = x.reshape(x.shape[0], self.grid, self.grid, 48)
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
