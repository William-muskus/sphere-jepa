"""Factored / Compositional Spherical Belief-JEPA (FSB-JEPA) in pure MLX.

Breaks the O(S^2) flat-state bottleneck of single-sphere world models while
preserving Fisher-Rao spherical natural-gradient geometry, zero-oracle
continuous observation learning, and cross-factor causal coupling:

  1. Exponentially Compositional Belief Space (S^K joint states in O(K*S)):
     Maintains K factor beliefs b_t^{(k)} in Delta^{S-1} (k = 1..K).
     E.g. K=3, S=32 -> 32,768 compositional states; K=4, S=16 -> 65,536 states.
  2. Exact Joint Compositional InfoNCE in O(K * M * N * S) (not O(S^K)!):
     Encoder f_theta: R^D -> (S^{d_k-1})^K produces K unit-norm factor views.
     By the distributive law (sum_{s^{1:K}} prod_k = prod_k sum_{s_k}), the
     exact joint mixture log-likelihood over all S^K joint states is:
       log p_tilde_t(x_j) = sum_{k=1}^K log( sum_s b_pred_t^{(k)}(s) exp(kappa <e_j^{(k)}, w_s^{(k)}>) )
     Normalizing JOINTLY over full batch observations x_j forces different
     factors k = 1..K to capture DIFFERENT predictive world variables (copying
     an already-captured factor gives zero extra joint NCE separation!), while
     still giving exact 0.0 loss for a collapsed encoder.
  3. Coupled Cross-Factor Spherical Dynamics:
     Each factor k owns R spherical transition modes T^{(k, r)}(a) on ||u||=2
     (r = 1..R), mixed by a SphericalGate conditioned on the OTHER factors'
     beliefs b_t^{(-k)} and action a_t:
       c_t^{(k)} = SphericalGate_k(b_t^{(-k)}, a_t) in Delta^{R-1}
       b_pred_{t+1}^{(k)} = sum_r c_{t, r}^{(k)} (b_t^{(k)} @ T^{(k, r)}(a_t))
     Setting R=1 gives the uncoupled factored ablation; setting trans_mode="softmax"
     gives the matched softmax factored ablation.
"""

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from sphere_gate import project_to_sphere, sphere_probs


def _l2_normalize(x, eps=1e-8):
    return x / mx.sqrt(mx.sum(x * x, axis=-1, keepdims=True) + eps)


class FactoredSphericalBeliefJEPA(nn.Module):
    """Compositional K-factor Coupled Spherical Belief-JEPA (zero discrete labels).

    Args:
      obs_dim:     Continuous observation dimension D.
      n_factors:   Number of latent spherical factors K.
      n_states:    States S per factor (total joint capacity = S^K).
      factor_dim:  Unit-sphere embedding dimension d_k per factor.
      n_actions:   Number of discrete actions A.
      n_modes:     Number of coupled transition modes R per factor (R=1 uncoupled,
                   R>1 cross-factor coupled via spherical/softmax context gate).
      trans_mode:  "sphere" (Fisher-Rao ||u||=2) or "softmax" (controlled A/B).
      kappa:       vMF concentration per factor.
      tau:         Dirichlet init concentration for transition rows.
      seed:        RNG seed.
    """

    def __init__(
        self,
        obs_dim,
        n_factors=3,
        n_states=32,
        factor_dim=8,
        n_actions=3,
        n_modes=4,
        trans_mode="sphere",
        kappa=6.0,
        tau=2.5,
        seed=0,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.n_factors = int(n_factors)
        self.n_states = int(n_states)
        self.factor_dim = int(factor_dim)
        self.n_actions = int(n_actions)
        self.n_modes = int(n_modes)
        self.trans_mode = trans_mode
        self._fixed_kappa = float(kappa)

        rng = np.random.default_rng(seed)
        hidden = max(96, 2 * obs_dim)
        # Shared trunk -> K factor unit-sphere embeddings of dim d_k.
        self.enc = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, n_factors * factor_dim),
        )

        # K x S x d_k unit-norm prototypes.
        W0 = rng.normal(size=(n_factors, n_states, factor_dim)).astype(np.float32)
        W0 /= np.linalg.norm(W0, axis=-1, keepdims=True) + 1e-8
        self.prototypes = mx.array(W0)

        # Coupled transition parameter tensor: (K, R, A, S, S).
        alpha_dir = np.full(n_states, float(tau) / n_states, dtype=np.float64)
        P0 = np.empty((n_factors, n_modes, n_actions, n_states, n_states), dtype=np.float64)
        for k in range(n_factors):
            for r in range(n_modes):
                for a in range(n_actions):
                    for s in range(n_states):
                        P0[k, r, a, s] = rng.dirichlet(alpha_dir)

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

        # Cross-factor context gates (only used when n_modes > 1 and n_factors > 1).
        # For each factor k, maps [other factors' beliefs ((K-1)*S), action_onehot (A)] -> R mode weights.
        if self.n_modes > 1 and self.n_factors > 1:
            ctx_in = (n_factors - 1) * n_states + n_actions
            gate_h = max(32, n_states)
            self.gate_w1 = mx.array(
                rng.normal(scale=1.0 / math.sqrt(ctx_in), size=(n_factors, ctx_in, gate_h)).astype(np.float32)
            )
            self.gate_b1 = mx.zeros((n_factors, gate_h), dtype=mx.float32)
            self.gate_w2 = mx.array(
                rng.normal(scale=0.1 / math.sqrt(gate_h), size=(n_factors, gate_h, n_modes)).astype(np.float32)
            )
            # Default-Autonomous prior (p0=0.90 on autonomous mode 0, 0.10/(R-1) on
            # sparse interaction modes). On the Fisher-Rao sphere, small interaction
            # modes revive in O(log(1/p)) ONLY for genuinely coupled factors while
            # autonomous factors (Pose, Beacon) stay unfragmented!
            p_def = 0.90
            p_int = (1.0 - p_def) / max(n_modes - 1, 1)
            p_init = np.array([p_def] + [p_int] * (n_modes - 1), dtype=np.float32)
            if trans_mode == "sphere":
                b2_row = 2.0 * np.sqrt(p_init)
            else:
                b2_row = np.log(p_init)
                b2_row = b2_row - b2_row.mean()
            self.gate_b2 = mx.array(np.tile(b2_row[None, :], (n_factors, 1)).astype(np.float32))

    def encode(self, x):
        """Map (..., D) -> (..., K, d_k) unit-norm factor embeddings."""
        raw = self.enc(x)
        e = raw.reshape(x.shape[:-1] + (self.n_factors, self.factor_dim))
        return _l2_normalize(e)

    def unit_prototypes(self):
        return _l2_normalize(self.prototypes)  # (K, S, d_k)

    def transition_probs(self):
        """Return transition tensor T of shape (K, R, A, S, S)."""
        if self.trans_mode == "sphere":
            u2 = self.trans_param * self.trans_param
            return u2 / (mx.sum(u2, axis=-1, keepdims=True) + 1e-12)
        return mx.softmax(self.trans_param, axis=-1)

    def project_params(self):
        """Project spherical transition rows onto ||u|| = 2 and prototypes onto ||w|| = 1."""
        if self.trans_mode == "sphere":
            self.trans_param = project_to_sphere(self.trans_param, radius=2.0)
        self.prototypes = _l2_normalize(self.prototypes)

    def _mode_weights(self, b_cur, oh_a_t):
        """Compute cross-factor mode mixing weights c_t of shape (B, K, R).

        Args:
          b_cur:  (B, K, S) current factor beliefs.
          oh_a_t: (B, A) one-hot action at step t.
        """
        B, K, S = b_cur.shape
        R = self.n_modes
        if R == 1 or K == 1:
            return mx.ones((B, K, 1), dtype=mx.float32)

        # Build leave-one-out context for each factor k: (B, K, (K-1)*S + A).
        ctxs = []
        for k in range(K):
            others = [b_cur[:, j, :] for j in range(K) if j != k]
            others.append(oh_a_t)
            ctxs.append(mx.concatenate(others, axis=-1))  # (B, ctx_in)
        ctx = mx.stack(ctxs, axis=1)  # (B, K, ctx_in)

        # Batched MLP over K factors: (K, B, ctx_in) @ (K, ctx_in, H) -> (K, B, H)
        ctx_kb = mx.transpose(ctx, (1, 0, 2))
        h = nn.silu(mx.matmul(ctx_kb, self.gate_w1) + self.gate_b1[:, None, :])
        u = mx.matmul(h, self.gate_w2) + self.gate_b2[:, None, :]  # (K, B, R)
        u = mx.transpose(u, (1, 0, 2))  # (B, K, R)
        if self.trans_mode == "sphere":
            return sphere_probs(project_to_sphere(u, radius=2.0))
        return mx.softmax(u, axis=-1)

    def _per_factor_log_density_ratios(self, e_chunks, ref_e=None):
        """Compute per-factor self-normalized vMF log density ratios (B, L, K, S) and (K, N, S)."""
        B, L, K, d_k = e_chunks.shape
        W = self.unit_prototypes()  # (K, S, d_k)
        kap = self._fixed_kappa
        # Reshape e_chunks to (K, N, d_k) for batched GEMM against W^T (K, d_k, S).
        e_k = mx.transpose(e_chunks.reshape(-1, K, d_k), (1, 0, 2))  # (K, N, d_k)
        scores = kap * mx.matmul(e_k, mx.transpose(W, (0, 2, 1)))  # (K, N, S)
        if ref_e is None:
            ref_scores = scores
        else:
            ref_k = mx.transpose(ref_e.reshape(-1, K, d_k), (1, 0, 2))
            ref_scores = kap * mx.matmul(ref_k, mx.transpose(W, (0, 2, 1)))
        n_ref = float(ref_scores.shape[1])
        log_z = mx.logsumexp(ref_scores, axis=1, keepdims=True) - math.log(max(n_ref, 1.0))  # (K, 1, S)
        log_r = scores - log_z  # (K, N, S)
        ref_log_r = ref_scores - log_z  # (K, N_ref, S)
        return mx.transpose(log_r, (1, 0, 2)).reshape(B, L, K, self.n_states), log_r, ref_log_r

    def forward_filter(
        self,
        x_chunks,
        act_chunks,
        ref_e=None,
        return_beliefs=False,
        return_gate_activity=False,
        rollout_steps=0,
    ):
        """Run exact factored Bayes filtering (+ optional H-step open-loop rollout) & Joint InfoNCE.

        When ``rollout_steps > 0``, the final ``rollout_steps`` transitions of each
        chunk omit the observation posterior update (``b = b_pred``), directly
        training multi-step open-loop transitions and cross-factor causal gates
        through the exact same O(K*M*N*S) compositional InfoNCE objective.

        Returns:
          joint_nce_loss: Exact InfoNCE over the S^K joint mixture model (0.0 if collapsed;
                          strictly penalizes redundant/copied factors!).
          ent_usage:      Mean per-factor marginal belief entropy for entropic consolidation.
          e_chunks:       (B, L, K, d_k) factor embeddings.
          beliefs:        Optional (B, L, K, S) posterior factor beliefs (if return_beliefs).
          gate_activity:  Optional (K,) mean non-default mode mass per factor (if return_gate_activity).
        """
        e_chunks = self.encode(x_chunks)  # (B, L, K, d_k)
        B, L, K, d_k = e_chunks.shape
        S, A, R = self.n_states, self.n_actions, self.n_modes
        roll_h = max(0, min(int(rollout_steps), max(L - 2, 0)))
        roll_start = (L - 1) - roll_h

        log_r, log_r_kns, bank_scores_k = self._per_factor_log_density_ratios(e_chunks, ref_e=ref_e)
        T = self.transition_probs()  # (K, R, A, S, S)
        # Pre-transpose T ONCE: (K, R, A, S, S) -> (K, S, R*A*S) for a single batched GEMM per step!
        T_flat = mx.transpose(T, (0, 3, 1, 2, 4)).reshape(K, S, R * A * S)
        oh_a = mx.eye(A, dtype=mx.float32)[act_chunks]  # (B, L-1, A)

        # t = 0: condition uniform factor priors on x_0.
        lr0 = log_r[:, 0, :, :]  # (B, K, S)
        m0 = mx.max(lr0, axis=-1, keepdims=True)
        r0 = mx.exp(lr0 - m0)
        b = r0 / mx.maximum(mx.sum(r0, axis=-1, keepdims=True), 1e-12)  # (B, K, S)

        usage = mx.sum(b, axis=0)  # (K, S)
        interact_sum = mx.zeros((K,), dtype=mx.float32)
        pred_beliefs = []
        belief_list = [b] if return_beliefs else None

        for t in range(L - 1):
            oh_at = oh_a[:, t, :]  # (B, A)
            c_t = self._mode_weights(b, oh_at)  # (B, K, R)
            if R > 1:
                interact_sum = interact_sum + mx.mean(mx.sum(c_t[:, :, 1:], axis=-1), axis=0)

            # Single batched GEMM over K factors: (K, B, S) @ (K, S, R*A*S) -> (K, B, R, A, S)
            b_kb = mx.transpose(b, (1, 0, 2))  # (K, B, S)
            all_next = mx.matmul(b_kb, T_flat).reshape(K, B, R, A, S)
            all_next = mx.transpose(all_next, (1, 0, 2, 3, 4))  # (B, K, R, A, S)
            # Select action a_t -> (B, K, R, S), then mix modes with c_t -> (B, K, S).
            act_next = mx.sum(all_next * oh_at[:, None, None, :, None], axis=3)  # (B, K, R, S)
            b_pred = mx.sum(act_next * c_t[:, :, :, None], axis=2)  # (B, K, S)
            # Renormalize against Metal GPU fp32 matmul drift (~3.6e-4/step).
            b_pred = b_pred / mx.maximum(mx.sum(b_pred, axis=-1, keepdims=True), 1e-12)
            pred_beliefs.append(b_pred)

            if t < roll_start:
                # Exact factored Bayes posterior update at t+1.
                lrt = log_r[:, t + 1, :, :]  # (B, K, S)
                mt = mx.max(lrt, axis=-1, keepdims=True)
                rt = mx.exp(lrt - mt)
                unnorm = b_pred * rt
                b = unnorm / mx.maximum(mx.sum(unnorm, axis=-1, keepdims=True), 1e-12)
            else:
                # Open-loop imagination step: carry predicted belief with zero obs reset!
                b = b_pred
            usage = usage + mx.sum(b, axis=0)
            if return_beliefs:
                belief_list.append(b)

        # ---- Exact Joint Compositional InfoNCE over all S^K joint states in O(K*M*N*S) ----
        # b_pred_all: (B, L-1, K, S) -> (K, M, S) where M = B * (L - 1)
        b_pred_all = mx.stack(pred_beliefs, axis=1)  # (B, L-1, K, S)
        M = B * (L - 1)
        bp_k = mx.transpose(b_pred_all.reshape(M, K, S), (1, 0, 2))  # (K, M, S)

        if ref_e is None:
            pos_idx = (mx.arange(B, dtype=mx.int32)[:, None] * L + mx.arange(1, L, dtype=mx.int32)[None, :]).reshape(M)
        else:
            pos_idx = None

        # Numerically stable per-factor log-mixture over exact density ratios:
        #   log sum_s b_pred(s) r_s(e_j) = s_max_j + log sum_s b_pred(s) exp(log_r_{j,s} - s_max_j)
        s_max = mx.max(bank_scores_k, axis=-1, keepdims=True)  # (K, N_bank, 1)
        exp_bank = mx.exp(bank_scores_k - s_max)  # (K, N_bank, S) in (0, 1]

        # Batched GEMM across K: (K, M, S) @ (K, S, N_bank) -> (K, M, N_bank)
        mix_k = mx.matmul(bp_k, mx.transpose(exp_bank, (0, 2, 1)))  # (K, M, N_bank)
        # Joint log-likelihood matrix (M, N_bank) = sum_k (s_max_k + log(mix_k))!
        log_p_joint = mx.sum(mx.transpose(s_max, (0, 2, 1)) + mx.log(mx.maximum(mix_k, 1e-12)), axis=0)  # (M, N_bank)

        N_bank = float(bank_scores_k.shape[1])
        log_z_joint = mx.logsumexp(log_p_joint, axis=-1) - math.log(max(N_bank, 1.0))  # (M,)

        if pos_idx is not None:
            pos_log_p = mx.take_along_axis(log_p_joint, pos_idx[:, None], axis=-1)[:, 0]  # (M,)
        else:
            pos_scores_k = log_r_kns.reshape(K, B, L, S)[:, :, 1:, :].reshape(K, M, S)
            ps_max = mx.max(pos_scores_k, axis=-1, keepdims=True)
            pos_mix = mx.sum(bp_k * mx.exp(pos_scores_k - ps_max), axis=-1)
            pos_log_p = mx.sum(ps_max[:, :, 0] + mx.log(mx.maximum(pos_mix, 1e-12)), axis=0)

        joint_nce_loss = -mx.mean(pos_log_p - log_z_joint)

        # Mean marginal factor belief entropy H(p_bar^{(k)}) for entropic consolidation.
        p_bar = usage / mx.maximum(mx.sum(usage, axis=-1, keepdims=True), 1e-12)  # (K, S)
        ent_usage = -mx.mean(mx.sum(p_bar * mx.log(mx.maximum(p_bar, 1e-12)), axis=-1))
        gate_activity = interact_sum / max(L - 1, 1)  # (K,) mean non-default mode mass per factor

        out = (joint_nce_loss, ent_usage, e_chunks)
        if return_beliefs:
            out = out + (mx.stack(belief_list, axis=1),)
        if return_gate_activity:
            out = out + (gate_activity,)
        return out

    @staticmethod
    def cross_factor_cov_loss(e_chunks):
        """SVD-free cross-factor covariance penalty discouraging redundant factor copies.

        Penalizes ||Cov(e^{(k)}, e^{(j)})||_F^2 averaged over all unordered pairs k != j.
        Zero labels, O(K^2 * N * d_k^2), compatible with coupled cross-factor dynamics.
        """
        K, d_k = int(e_chunks.shape[-2]), int(e_chunks.shape[-1])
        if K <= 1:
            return mx.array(0.0, dtype=mx.float32)
        E = e_chunks.reshape(-1, K, d_k)  # (N, K, d_k)
        N = float(E.shape[0])
        Ec = E - mx.mean(E, axis=0, keepdims=True)
        # Flatten (K, d_k) -> (K*d_k), compute full Gram C = Ec^T Ec / N, zero out K diagonal blocks.
        flat = Ec.reshape(int(N), K * d_k)
        C = (flat.T @ flat) / max(N, 1.0)  # (K*d_k, K*d_k)
        C_blocks = C.reshape(K, d_k, K, d_k)
        off_mask = 1.0 - mx.eye(K, dtype=mx.float32)  # (K, K)
        sq = mx.sum(C_blocks * C_blocks, axis=(1, 3)) * off_mask  # (K, K)
        return mx.sum(sq) / max(float(K * (K - 1)), 1.0)

    def imagine_k_steps(self, b_start, act_future):
        """Open-loop coupled belief imagination for k steps with ZERO observations.

        Args:
          b_start:    (B, K, S) starting factor beliefs.
          act_future: (B, k) integer action sequence.

        Returns:
          (B, k, K, S) imagined factor beliefs at steps 1..k.
        """
        B, K, S = b_start.shape
        A, R = self.n_actions, self.n_modes
        T = self.transition_probs()
        T_flat = mx.transpose(T, (0, 3, 1, 2, 4)).reshape(K, S, R * A * S)
        oh_a = mx.eye(A, dtype=mx.float32)[act_future]  # (B, k, A)

        b = b_start
        out = []
        for step in range(int(act_future.shape[1])):
            oh_at = oh_a[:, step, :]
            c_t = self._mode_weights(b, oh_at)  # (B, K, R)
            b_kb = mx.transpose(b, (1, 0, 2))
            all_next = mx.transpose(mx.matmul(b_kb, T_flat).reshape(K, B, R, A, S), (1, 0, 2, 3, 4))
            act_next = mx.sum(all_next * oh_at[:, None, None, :, None], axis=3)
            b = mx.sum(act_next * c_t[:, :, :, None], axis=2)
            b = b / mx.maximum(mx.sum(b, axis=-1, keepdims=True), 1e-12)
            out.append(b)
        return mx.stack(out, axis=1)
