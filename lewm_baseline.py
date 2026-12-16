"""Faithful MLX implementation of LeWorldModel (SIGReg) & TC-LeWM (Temporally Centered SIGReg).

References:
  - LeWorldModel (Maes, LeCun, Balestriero et al., Mar 2026, arXiv:2603.19312; lucas-maes/le-wm):
      L_LeWM = MSE(z_hat_{t+1}, z_{t+1}) + lambda * SIGReg(Z)
    where SIGReg applies the Epps-Pulley univariate normality test along M random
    unit directions u^{(m)} in S^{d-1} using folded trapezoidal quadrature on [0, t_max]
    with Gaussian frequency weight exp(-t^2 / 2).
  - TC-LeWM (Liu et al., Aug 2026, arXiv:2607.26924):
      L_TC = MSE(z_hat_{t+1}, z_{t+1}) + lambda * SIGReg(R),  R_t = z_t - mean_{W}(z)
    which fixes Raw LeWM's persistent-variance allocation bias while retaining
    exact SIGReg anti-collapse.

Uses the EXACT SAME PixelConvEncoder architecture as FiberSBJEPA so any comparison
on 64x64 Push-T and Two-Room isolates world-model geometry & objective (not backbone).
"""

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from visual_sphere_jepa import PixelConvEncoder


def _make_epps_pulley_grid(t_max=3.0, n_points=17):
    """Precompute knots, target Gaussian CF phi_0(t), and folded trapezoidal weights.

    Matches official galilai-group/lejepa (EppsPulley(t_max=3.0, n_points=17)):
      - knots t_k = k * t_max / (K - 1) on [0, t_max]
      - trapezoid weights on [0, t_max], doubled for the even [-t_max, 0) half
      - multiplied by Gaussian window exp(-t_k^2 / 2)
    """
    t = np.linspace(0.0, float(t_max), int(n_points), dtype=np.float32)
    dt = float(t_max) / max(int(n_points) - 1, 1)
    trap = np.full(int(n_points), dt, dtype=np.float32)
    trap[0] = 0.5 * dt
    trap[-1] = 0.5 * dt
    # Folded symmetric rule on [-t_max, t_max]: double interior/end weights; at t=0
    # the integrand is identically 0 anyway (cos(0)-1 = 0, sin(0) = 0).
    sym_w = 2.0 * trap
    sym_w[0] = dt
    phi = np.exp(-0.5 * t * t).astype(np.float32)
    weights = (sym_w * phi).astype(np.float32)
    return mx.array(t), mx.array(phi), mx.array(weights)


_EP_CACHE = {}


def sigreg_loss(z, num_slices=256, t_max=3.0, n_points=17):
    """Exact Sketched Isotropic Gaussian Regularizer (SIGReg, Epps-Pulley test).

    Args:
      z: (..., N, D) embeddings where the second-to-last axis N is the sample/batch
         axis over which empirical characteristic functions are averaged.
         For (B, T, D) sequences, transpose to (T, B, D) so N=B per timestep
         (matching official LeWorldModel).
      num_slices: number of random unit projection vectors u^{(m)} in S^{D-1}.
      t_max, n_points: Epps-Pulley frequency grid parameters (official defaults: 3.0, 17).

    Returns:
      Scalar mean Epps-Pulley statistic across slices (and leading dims).
      At z ~ N(0, I_D), E[SIGReg] = O(1); at collapsed z = c, SIGReg = O(N) >> 1.
    """
    key = (float(t_max), int(n_points))
    if key not in _EP_CACHE:
        _EP_CACHE[key] = _make_epps_pulley_grid(t_max=t_max, n_points=n_points)
    t_knots, phi_target, weights = _EP_CACHE[key]

    D = int(z.shape[-1])
    N = int(z.shape[-2])
    # Draw M random unit directions u^{(m)} in S^{D-1}.
    dirs = mx.random.normal((D, int(num_slices)))
    dirs = dirs / mx.sqrt(mx.sum(dirs * dirs, axis=0, keepdims=True) + 1e-12)

    # Project: (..., N, D) @ (D, M) -> (..., N, M)
    h = z @ dirs
    # Evaluate empirical CF at all K knots: (..., N, M, 1) * (K,) -> (..., N, M, K)
    phase = h[..., None] * t_knots
    ecf_real = mx.mean(mx.cos(phase), axis=-3)  # (..., M, K)
    ecf_imag = mx.mean(mx.sin(phase), axis=-3)  # (..., M, K)

    sq_err = (ecf_real - phi_target) ** 2 + ecf_imag ** 2
    # Epps-Pulley statistic per slice: N * sum_k w_k * |phi_N(t_k) - phi_0(t_k)|^2
    stat = float(N) * mx.sum(sq_err * weights, axis=-1)  # (..., M)
    return mx.mean(stat)


class CausalAdaLNBlock(nn.Module):
    """Causal Transformer block with AdaLN-Zero action conditioning (LeWorldModel style)."""

    def __init__(self, dim, act_dim, n_heads=4, mlp_ratio=2):
        super().__init__()
        self.dim = int(dim)
        self.n_heads = int(n_heads)
        self.head_dim = self.dim // self.n_heads
        assert self.head_dim * self.n_heads == self.dim

        self.norm1 = nn.LayerNorm(self.dim, affine=False)
        self.norm2 = nn.LayerNorm(self.dim, affine=False)
        self.qkv = nn.Linear(self.dim, 3 * self.dim)
        self.proj = nn.Linear(self.dim, self.dim)

        hidden = int(self.dim * mlp_ratio)
        self.mlp_fc1 = nn.Linear(self.dim, hidden)
        self.mlp_fc2 = nn.Linear(hidden, self.dim)

        # AdaLN modulation: (shift1, scale1, gate1, shift2, scale2, gate2)
        self.adaln = nn.Sequential(
            nn.Linear(act_dim, self.dim),
            nn.SiLU(),
            nn.Linear(self.dim, 6 * self.dim),
        )

    def __call__(self, x, a_emb, causal_mask):
        """x: (B, T, D), a_emb: (B, T, act_dim), causal_mask: (1, 1, T, T)."""
        B, T, D = x.shape
        mod = self.adaln(a_emb)
        s1, sc1, g1, s2, sc2, g2 = mx.split(mod, 6, axis=-1)

        # Modulated Causal Self-Attention
        h = self.norm1(x) * (1.0 + sc1) + s1
        qkv = self.qkv(h).reshape(B, T, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(0, 2, 1, 3)  # (B, nh, T, hd)
        k = qkv[:, :, 1].transpose(0, 2, 1, 3)
        v = qkv[:, :, 2].transpose(0, 2, 1, 3)
        scale = 1.0 / math.sqrt(float(self.head_dim))
        attn = (q @ k.transpose(0, 1, 3, 2)) * scale + causal_mask
        attn = mx.softmax(attn, axis=-1)
        out = (attn @ v).transpose(0, 2, 1, 3).reshape(B, T, D)
        x = x + mx.tanh(g1) * self.proj(out)

        # Modulated Feed-Forward
        h2 = self.norm2(x) * (1.0 + sc2) + s2
        ff = self.mlp_fc2(nn.gelu(self.mlp_fc1(h2)))
        x = x + mx.tanh(g2) * ff
        return x


class CausalAdaLNPredictor(nn.Module):
    """Action-conditioned Causal AdaLN Transformer dynamics predictor (LeWM backbone)."""

    def __init__(self, latent_dim=64, act_dim=2, n_layers=2, n_heads=4, max_len=32):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.act_dim = int(act_dim)
        self.max_len = int(max_len)
        self.act_proj = nn.Sequential(nn.Linear(act_dim, latent_dim), nn.SiLU(), nn.Linear(latent_dim, latent_dim))
        self.pos_emb = mx.random.normal((1, max_len, latent_dim)) * 0.02
        self.blocks = [CausalAdaLNBlock(latent_dim, latent_dim, n_heads=n_heads) for _ in range(int(n_layers))]
        self.out_norm = nn.LayerNorm(latent_dim)
        self.out_proj = nn.Linear(latent_dim, latent_dim)
        # AdaLN-Zero style residual init: predictor starts at clean identity dynamics z_{t+1} = z_t
        self.out_proj.weight = mx.zeros_like(self.out_proj.weight)
        self.out_proj.bias = mx.zeros_like(self.out_proj.bias)

    def __call__(self, z_seq, a_seq, return_hidden=False):
        """z_seq: (B, T, D), a_seq: (B, T, act_dim) -> predicted next z_hat: (B, T, D)."""
        _, T, _ = z_seq.shape
        a_emb = self.act_proj(a_seq)
        h = z_seq + self.pos_emb[:, :T, :]
        # Causal additive mask: 0 on j <= i, -1e9 on j > i
        idx = mx.arange(T)
        mask = mx.where(idx[None, :] <= idx[:, None], 0.0, -1e9).astype(mx.float32)[None, None, :, :]
        for blk in self.blocks:
            h = blk(h, a_emb, mask)
        h_out = self.out_norm(h)
        # Residual dynamics prediction: z_{t+1} = z_t + delta
        z_hat = z_seq + self.out_proj(h_out)
        if return_hidden:
            return z_hat, h_out
        return z_hat


class LeWorldModel(nn.Module):
    """End-to-end Pixel LeWorldModel (Raw SIGReg or Temporally-Centered TC-LeWM).

    Matches Maes/LeCun/Balestriero (2026, arXiv:2603.19312) and TC-LeWM (Aug 2026,
    arXiv:2607.26924):
      - Shared pure-pixel PixelConvEncoder + BatchNorm projector -> z_t in R^D
        (BatchNorm is required by LeWM so MSE + weight decay cannot drive z -> 0,
        which is an exact zero-gradient saddle point of the Epps-Pulley SIGReg test!)
      - Causal AdaLN-Zero Transformer predictor over temporal history window
      - Two-term loss: MSE(z_hat_{t+1}, z_{t+1}) + lam * SIGReg(target)
        (no EMA, no stop-grad, no pixel decoder)
    """

    def __init__(
        self,
        img_size=64,
        in_channels=3,
        latent_dim=64,
        act_dim=2,
        n_layers=2,
        n_heads=4,
        enc_hidden=128,
        sigreg_lambda=0.09,
        num_slices=256,
        tc_window=0,
        max_len=36,
        use_coord_conv=False,
    ):
        super().__init__()
        self.img_size = int(img_size)
        self.latent_dim = int(latent_dim)
        self.act_dim = int(act_dim)
        self.sigreg_lambda = float(sigreg_lambda)
        self.num_slices = int(num_slices)
        self.tc_window = int(tc_window)  # 0 => Raw LeWM; >=2 (e.g. 4) => TC-LeWM

        self.enc = PixelConvEncoder(
            emb_dim=latent_dim, img_size=img_size, in_channels=in_channels,
            hidden_dim=int(enc_hidden), normalize=False, use_coord_conv=bool(use_coord_conv),
        )
        # Faithful LeWM projector with BatchNorm (prevents SIGReg z=0 saddle collapse!).
        self.proj_fc1 = nn.Linear(latent_dim, latent_dim)
        self.proj_bn1 = nn.BatchNorm(latent_dim)
        self.proj_fc2 = nn.Linear(latent_dim, latent_dim)
        self.proj_bn2 = nn.BatchNorm(latent_dim, affine=False)

        self.pred = CausalAdaLNPredictor(
            latent_dim=latent_dim, act_dim=act_dim, n_layers=n_layers, n_heads=n_heads, max_len=max_len,
        )

    def encode(self, imgs):
        lead = imgs.shape[:-3]
        h = self.enc(imgs).reshape(-1, self.latent_dim)
        h = nn.silu(self.proj_bn1(self.proj_fc1(h)))
        z = self.proj_bn2(self.proj_fc2(h))
        return z.reshape(lead + (self.latent_dim,))

    def _temporal_center(self, z_seq):
        """Compute local temporal-window residual r_t = z_t - mean_{W}(z) for TC-LeWM."""
        B, L, D = z_seq.shape
        W = min(max(self.tc_window, 2), L)
        half = W // 2
        res_list = []
        for t in range(L):
            lo = max(0, t - half)
            hi = min(L, lo + W)
            lo = max(0, hi - W)
            z_bar = mx.mean(z_seq[:, lo:hi, :], axis=1)
            res_list.append(z_seq[:, t, :] - z_bar)
        return mx.stack(res_list, axis=1)

    def forward_sequence(self, img_chunks, act_chunks, return_hidden=False):
        """Teacher-forced causal sequence training (exact LeWM / TC-LeWM protocol).

        Returns: (total_loss, pred_mse, reg_loss, z_chunks, z_hat[, h_seq])
        """
        z_chunks = self.encode(img_chunks)  # (B, L, D)
        if return_hidden:
            z_hat, h_seq = self.pred(z_chunks[:, :-1, :], act_chunks, return_hidden=True)
        else:
            z_hat = self.pred(z_chunks[:, :-1, :], act_chunks)  # (B, L-1, D)
        z_tgt = z_chunks[:, 1:, :]
        pred_mse = mx.mean((z_hat - z_tgt) ** 2)

        if self.tc_window >= 2:
            # TC-LeWM (arXiv:2607.26924): apply SIGReg to temporally centered residuals
            # across the batch dimension (N = B per timestep, averaged over T).
            reg_in = self._temporal_center(z_chunks).transpose(1, 0, 2)  # (L, B, D)
        else:
            # Raw LeWM (arXiv:2603.19312): apply SIGReg to latent embeddings per timestep.
            reg_in = z_chunks.transpose(1, 0, 2)  # (L, B, D)

        reg_loss = sigreg_loss(reg_in, num_slices=self.num_slices)
        total_loss = pred_mse + self.sigreg_lambda * reg_loss
        if return_hidden:
            return total_loss, pred_mse, reg_loss, z_chunks, z_hat, h_seq
        return total_loss, pred_mse, reg_loss, z_chunks, z_hat

    def imagine_from_latents(self, z_hist, a_hist, a_future, ctx_len=6):
        """Autoregressive causal-Transformer latent rollout from pre-encoded z_hist (M, T_h, D)."""
        K = int(a_future.shape[1])
        max_ctx = min(int(ctx_len), self.pred.max_len - 1)
        if z_hist.shape[1] > max_ctx:
            z_buf = z_hist[:, -max_ctx:, :]
            a_buf = a_hist[:, -(max_ctx - 1):, :] if max_ctx > 1 else a_hist[:, :0, :]
        else:
            z_buf = z_hist
            a_buf = a_hist

        preds = []
        for step in range(K):
            a_step = a_future[:, step : step + 1, :]
            a_in = mx.concatenate([a_buf, a_step], axis=1) if a_buf.shape[1] > 0 else a_step
            z_out = self.pred(z_buf, a_in)
            z_next = z_out[:, -1:, :]
            preds.append(z_next[:, 0, :])
            z_buf = mx.concatenate([z_buf, z_next], axis=1)
            a_buf = a_in
            if z_buf.shape[1] > max_ctx:
                z_buf = z_buf[:, -max_ctx:, :]
                a_buf = a_buf[:, -(max_ctx - 1):, :] if max_ctx > 1 else a_buf[:, :0, :]
        return mx.stack(preds, axis=1)

    def imagine_k_steps(self, img_hist, a_hist, a_future, ctx_len=6):
        """Autoregressive causal-Transformer latent rollout (exact LeWM planning rollout)."""
        z_hist = self.encode(img_hist)  # (M, T_h, D)
        return self.imagine_from_latents(z_hist, a_hist, a_future, ctx_len=ctx_len)
