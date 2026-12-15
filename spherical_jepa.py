"""Continuous-to-Spherical Belief-JEPA (SB-JEPA) in pure MLX.

Bridges continuous-observation JEPA (no discrete observation IDs, no oracle
support mask, no pixel decoder) with Fisher-Rao spherical world-model dynamics
(Astera Institute, Dec 2026):

  1. Continuous encoder f_theta: R^D -> S^{d-1} maps noisy continuous
     observations (including unpredictable nuisance distractors) onto the unit
     hypersphere.
  2. Exact self-normalized von Mises-Fisher density-ratio emission:
       log r_s(e_t) = kappa * <e_t, w_s> - (logsumexp_j(kappa * <e_j, w_s>) - log N)
     Because each latent state s has its own partition function Z_s over the
     batch, (a) multiple latent states can freely clone the same continuous
     observation cluster without competing via softmax-over-states, (b) unaligned
     prototypes do not vanish (r_s ~ 1.0 until recruited), and (c) collapsed
     encoders (e_t = const) strictly get 0.0 predictive mutual information.
  3. Unmasked action-conditioned transitions T(a, s, s') parameterized on the
     Fisher-Rao sphere ||u_{a,s}||_2 = 2 (p = u^2 / ||u||^2) vs. matched softmax
     baseline, trained end-to-end with exact log-space forward belief filtering
     and optional entropic consolidation H(p_bar).
  4. Direct zero-shot shortest-path planning purely from continuous start
     observations and a continuous goal observation (no discrete labels).

Also provides two strong continuous baselines for controlled A/B comparison:
  - FlatContinuousJEPA: single-frame encoder + action predictor (LeWM-style).
  - RecurrentContinuousJEPA: GRU belief encoder + action predictor + exact NCE
    (strong continuous recurrent world model baseline).
"""

import collections
import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from sphere_gate import project_to_sphere, supply_metrics_svd_free


def _l2_normalize(x, eps=1e-8):
    return x / mx.sqrt(mx.sum(x * x, axis=-1, keepdims=True) + eps)


# ----------------------------------------- Arm: Spherical / Softmax Belief-JEPA

class SphericalBeliefJEPA(nn.Module):
    """End-to-end Continuous-to-Spherical Belief-JEPA (zero discrete labels).

    Args:
      obs_dim:    Dimension D of raw continuous observations x_t.
      emb_dim:    Hypersphere embedding dimension d (e_t, w_s in S^{d-1}).
      n_actions:  Number of discrete actions A.
      n_states:   Total latent state budget S (unpartitioned; clones emerge
                  automatically from continuous data!).
      trans_mode: "sphere" (Fisher-Rao ||u||=2) or "softmax" (controlled A/B).
      kappa:      von Mises-Fisher concentration parameter (or init if learnable).
      learn_kappa: Whether to learn log(kappa) clamped to [2.0, 14.0].
      tau:        Dirichlet init concentration for transition rows.
      seed:       RNG seed for reproducible initialization.
    """

    def __init__(
        self,
        obs_dim,
        emb_dim=16,
        n_actions=3,
        n_states=96,
        trans_mode="sphere",
        kappa=8.0,
        learn_kappa=False,
        tau=2.5,
        seed=0,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.emb_dim = int(emb_dim)
        self.n_actions = int(n_actions)
        self.n_states = int(n_states)
        self.trans_mode = trans_mode
        self.learn_kappa = bool(learn_kappa)
        self._fixed_kappa = float(kappa)

        rng = np.random.default_rng(seed)
        hidden = max(64, 2 * obs_dim)
        self.enc = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, emb_dim),
        )
        # Unit-norm latent state prototypes W in R^{S x d}.
        W0 = rng.normal(size=(n_states, emb_dim)).astype(np.float32)
        W0 /= np.linalg.norm(W0, axis=-1, keepdims=True) + 1e-8
        self.prototypes = mx.array(W0)

        if self.learn_kappa:
            self.log_kappa = mx.array(math.log(float(kappa)), dtype=mx.float32)

        # Unmasked Dirichlet transition initialization over all S states (NO oracle mask!).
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
        if self.learn_kappa:
            return mx.clip(mx.exp(self.log_kappa), 2.0, 14.0)
        return mx.array(self._fixed_kappa, dtype=mx.float32)

    def encode(self, x):
        """Map continuous observations (..., D) -> unit hypersphere (..., d)."""
        return _l2_normalize(self.enc(x))

    def unit_prototypes(self):
        return _l2_normalize(self.prototypes)

    def transition_probs(self):
        """Return unmasked transition tensor T of shape (A, S, S)."""
        if self.trans_mode == "sphere":
            u2 = self.trans_param * self.trans_param
            return u2 / (mx.sum(u2, axis=-1, keepdims=True) + 1e-12)
        return mx.softmax(self.trans_param, axis=-1)

    def project_params(self):
        """Project spherical transition rows onto ||u|| = 2 and prototypes onto ||w|| = 1."""
        if self.trans_mode == "sphere":
            self.trans_param = project_to_sphere(self.trans_param, radius=2.0)
        self.prototypes = _l2_normalize(self.prototypes)

    def log_density_ratios(self, e_chunks, ref_e=None):
        """Compute exact self-normalized vMF log density ratios log r_s(e_t).

        Args:
          e_chunks: (B, L, d) unit-norm observation embeddings.
          ref_e:    Optional (N_ref, d) reference bank for partition function Z_s.
                    Defaults to all B * L embeddings in the batch.

        Returns:
          log_r: (B, L, S) where r_s(e_t) = exp(kappa * <e_t, w_s>) / Z_s.
        """
        B, L, d = e_chunks.shape
        W = self.unit_prototypes()  # (S, d)
        kap = self.kappa()
        e_flat = e_chunks.reshape(-1, d)  # (N, d)
        scores = kap * (e_flat @ W.T)  # (N, S)
        if ref_e is None:
            ref_scores = scores
        else:
            ref_scores = kap * (ref_e.reshape(-1, d) @ W.T)
        n_ref = float(ref_scores.shape[0])
        log_z = mx.logsumexp(ref_scores, axis=0, keepdims=True) - math.log(max(n_ref, 1.0))  # (1, S)
        return (scores - log_z).reshape(B, L, self.n_states)

    def forward_filter(self, x_chunks, act_chunks, ref_e=None, return_beliefs=False):
        """Exact log-space Bayesian belief filter on continuous chunks (B, L, D).

        Returns:
          pred_loss:  -mean_{t=1..L-1} log(sum_s b_pred_t(s) * r_s(e_t))
                      (strictly 0.0 for collapsed constant encoder; negative when
                      predictive mutual information > 0).
          ent_usage:  H(p_bar), marginal belief entropy over the S states for
                      entropic consolidation.
          e_chunks:   (B, L, d) unit embeddings (for optional diagnostics/guard).
          beliefs:    optional (B, L, S) posterior belief sequence.
        """
        e_chunks = self.encode(x_chunks)  # (B, L, d)
        log_r = self.log_density_ratios(e_chunks, ref_e=ref_e)  # (B, L, S)
        T = self.transition_probs()  # (A, S, S)
        B, L, S = log_r.shape

        # t = 0: condition uniform prior on x_0 (no discrete obs ID!).
        lr0 = log_r[:, 0, :]
        m0 = mx.max(lr0, axis=-1, keepdims=True)
        r0 = mx.exp(lr0 - m0)
        b = r0 / mx.maximum(mx.sum(r0, axis=-1, keepdims=True), 1e-12)  # (B, S)

        # Pre-transpose T ONCE per step: (A, S, S) -> (S, A*S) so each time step
        # is a single dense 2D GEMM (B, S) @ (S, A*S) with zero T[a_t] copies!
        A = self.n_actions
        T_flat = mx.transpose(T, (1, 0, 2)).reshape(S, A * S)
        oh_a = mx.eye(A, dtype=mx.float32)[act_chunks]  # (B, L-1, A)

        usage = mx.sum(b, axis=0)  # (S,)
        total_neg_pmi = mx.array(0.0, dtype=mx.float32)
        belief_list = [b] if return_beliefs else None

        for t in range(L - 1):
            # Single dense 2D GEMM -> (B, A, S) -> action select -> (B, S).
            all_next = (b @ T_flat).reshape(B, A, S)
            b_pred = mx.sum(all_next * oh_a[:, t, :, None], axis=1)
            # Renormalize to guard against Metal GPU fp32 matmul drift (~3.6e-4/step).
            b_pred = b_pred / mx.maximum(mx.sum(b_pred, axis=-1, keepdims=True), 1e-12)

            # Numerically stable log-evidence & Bayes posterior update.
            lrt = log_r[:, t + 1, :]
            mt = mx.max(lrt, axis=-1, keepdims=True)  # (B, 1)
            rt = mx.exp(lrt - mt)  # (B, S) in (0, 1]
            unnorm = b_pred * rt
            c_t = mx.sum(unnorm, axis=-1)  # (B,)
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


# ----------------------------------------- Arm: Recurrent Continuous JEPA (GRU)

class RecurrentContinuousJEPA(nn.Module):
    """Strong continuous recurrent JEPA baseline (encoder + action-conditioned GRU + NCE).

    Uses the EXACT same encoder architecture, embedding dimension, and InfoNCE
    predictive objective as SphericalBeliefJEPA, but replaces the structured
    spherical belief filter with a continuous GRU recurrent state.
    """

    def __init__(self, obs_dim, emb_dim=16, hidden_dim=96, n_actions=3, kappa=8.0, seed=0):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.emb_dim = int(emb_dim)
        self.hidden_dim = int(hidden_dim)
        self.n_actions = int(n_actions)
        self._fixed_kappa = float(kappa)

        enc_h = max(64, 2 * obs_dim)
        self.enc = nn.Sequential(
            nn.Linear(obs_dim, enc_h),
            nn.LayerNorm(enc_h),
            nn.SiLU(),
            nn.Linear(enc_h, enc_h),
            nn.SiLU(),
            nn.Linear(enc_h, emb_dim),
        )
        self.act_emb = nn.Embedding(n_actions, emb_dim)
        self.gru = nn.GRU(emb_dim * 2, hidden_dim)
        self.pred_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, emb_dim),
        )

    def encode(self, x):
        return _l2_normalize(self.enc(x))

    def forward_sequence(self, x_chunks, act_chunks, rollout_steps=0):
        """Run action-conditioned GRU over (B, L, D) chunks (+ optional open-loop rollout tail).

        Returns:
          pred_loss: InfoNCE predictive loss matching SB-JEPA's exact scale
                     (-mean_t log [exp(kappa <e_hat_{t+1}, e_{t+1}>) / mean_j exp(kappa <e_hat_{t+1}, e_j>)]).
          e_chunks:  (B, L, d) encoded observations.
          h_seq:     (B, L-1, H) recurrent belief states after observing (x_t, a_t).
          e_hat:     (B, L-1, d) predicted unit embeddings for t+1.
        """
        e_chunks = self.encode(x_chunks)  # (B, L, d)
        a_emb = self.act_emb(act_chunks)  # (B, L-1, d)
        L = int(x_chunks.shape[1])
        roll_h = max(0, min(int(rollout_steps), max(L - 2, 0)))

        if roll_h == 0:
            gru_in = mx.concatenate([e_chunks[:, :-1, :], a_emb], axis=-1)  # (B, L-1, 2d)
            h_seq = self.gru(gru_in)  # (B, L-1, H)
            e_hat = _l2_normalize(self.pred_head(h_seq))  # (B, L-1, d)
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

        B, Lm1, d = e_hat.shape
        e_bank = e_chunks.reshape(-1, d)  # (N_bank, d)
        e_hat_flat = e_hat.reshape(-1, d)  # (M, d)
        e_tgt_flat = e_chunks[:, 1:, :].reshape(-1, d)  # (M, d)

        kap = self._fixed_kappa
        pos = kap * mx.sum(e_hat_flat * e_tgt_flat, axis=-1)  # (M,)
        all_scores = kap * (e_hat_flat @ e_bank.T)  # (M, N_bank)
        log_z = mx.logsumexp(all_scores, axis=-1) - math.log(float(e_bank.shape[0]))
        pred_loss = -mx.mean(pos - log_z)
        return pred_loss, e_chunks, h_seq, e_hat

    def imagine_k_steps(self, x_hist, a_hist, a_future):
        """Open-loop imagination for k steps using predicted embeddings fed back into GRU."""
        e_hist = self.encode(x_hist)  # (B, Lh, d)
        a_emb = self.act_emb(a_hist)  # (B, Lh-1, d)
        # First advance through observed history up to x_{Lh-1}, a_{Lh-2}.
        gru_in = mx.concatenate([e_hist[:, :-1, :], a_emb], axis=-1)
        h_all = self.gru(gru_in)
        h = h_all[:, -1, :]  # state after (x_{Lh-2}, a_{Lh-2})
        e_cur = e_hist[:, -1, :]  # observed x_{Lh-1}
        preds = []
        k = int(a_future.shape[1])
        for step in range(k):
            a_f = self.act_emb(a_future[:, step])
            inp = mx.concatenate([e_cur, a_f], axis=-1)[:, None, :]
            h = self.gru(inp, hidden=h)[:, 0, :]
            e_cur = _l2_normalize(self.pred_head(h))
            preds.append(e_cur)
        return mx.stack(preds, axis=1)  # (B, k, d)


# ----------------------------------------- Arm: Flat Single-Frame Continuous JEPA

class FlatContinuousJEPA(nn.Module):
    """Single-frame continuous JEPA baseline (no history/belief state)."""

    def __init__(self, obs_dim, emb_dim=16, n_actions=3, kappa=8.0):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.emb_dim = int(emb_dim)
        self.n_actions = int(n_actions)
        self._fixed_kappa = float(kappa)

        enc_h = max(64, 2 * obs_dim)
        self.enc = nn.Sequential(
            nn.Linear(obs_dim, enc_h),
            nn.LayerNorm(enc_h),
            nn.SiLU(),
            nn.Linear(enc_h, enc_h),
            nn.SiLU(),
            nn.Linear(enc_h, emb_dim),
        )
        self.act_emb = nn.Embedding(n_actions, emb_dim)
        self.pred = nn.Sequential(
            nn.Linear(2 * emb_dim, enc_h),
            nn.SiLU(),
            nn.Linear(enc_h, emb_dim),
        )

    def encode(self, x):
        return _l2_normalize(self.enc(x))

    def forward_sequence(self, x_chunks, act_chunks):
        e_chunks = self.encode(x_chunks)
        a_emb = self.act_emb(act_chunks)
        e_hat = _l2_normalize(self.pred(mx.concatenate([e_chunks[:, :-1, :], a_emb], axis=-1)))
        d = self.emb_dim
        e_bank = e_chunks.reshape(-1, d)
        e_hat_flat = e_hat.reshape(-1, d)
        e_tgt_flat = e_chunks[:, 1:, :].reshape(-1, d)
        kap = self._fixed_kappa
        pos = kap * mx.sum(e_hat_flat * e_tgt_flat, axis=-1)
        log_z = mx.logsumexp(kap * (e_hat_flat @ e_bank.T), axis=-1) - math.log(float(e_bank.shape[0]))
        return -mx.mean(pos - log_z), e_chunks, e_hat

    def imagine_k_steps(self, x_hist, a_hist, a_future):
        del a_hist
        e_cur = self.encode(x_hist[:, -1, :])
        preds = []
        for step in range(int(a_future.shape[1])):
            a_f = self.act_emb(a_future[:, step])
            e_cur = _l2_normalize(self.pred(mx.concatenate([e_cur, a_f], axis=-1)))
            preds.append(e_cur)
        return mx.stack(preds, axis=1)


# ----------------------- NumPy exact filtering & zero-shot continuous planner

def filter_beliefs_numpy(T_np, W_np, e_seq, act_seq, kappa, ref_e=None):
    """Exact NumPy forward belief filter on continuous embeddings (N, d).

    Uses the exact same vMF density ratio as MLX forward_filter.
    Returns beliefs (N, S), mean predictive log-ratio (nats), and log_r (N, S).
    """
    N, _ = e_seq.shape
    S = T_np.shape[1]
    bank = e_seq if ref_e is None else ref_e
    ref_scores = kappa * (bank @ W_np.T)  # (N_ref, S)
    ref_max = np.max(ref_scores, axis=0, keepdims=True)
    log_z = ref_max + np.log(np.mean(np.exp(ref_scores - ref_max), axis=0, keepdims=True) + 1e-30)

    scores = kappa * (e_seq @ W_np.T)  # (N, S)
    log_r = scores - log_z

    beliefs = np.zeros((N, S), dtype=np.float64)
    m0 = float(np.max(log_r[0]))
    r0 = np.exp(log_r[0] - m0)
    b = r0 / max(float(r0.sum()), 1e-30)
    beliefs[0] = b

    pmi_sum = 0.0
    for t in range(N - 1):
        b_pred = b @ T_np[act_seq[t]]
        mt = float(np.max(log_r[t + 1]))
        rt = np.exp(log_r[t + 1] - mt)
        unnorm = b_pred * rt
        ct = float(unnorm.sum())
        pmi_sum += mt + math.log(max(ct, 1e-30))
        b = unnorm / max(ct, 1e-30) if ct > 1e-30 else np.full(S, 1.0 / S)
        beliefs[t + 1] = b
    return beliefs, pmi_sum / max(N - 1, 1), log_r


def imagine_beliefs_k_steps_numpy(T_np, b_start, act_future):
    """Open-loop rollout of beliefs b_{t+1..t+k} = b_t T(a_t) ... T(a_{t+k-1})."""
    b = b_start.copy()
    out = []
    for a in act_future:
        b = b @ T_np[int(a)]
        out.append(b.copy())
    return np.stack(out, axis=0)  # (k, S)


def plan_continuous_shortest_path(T_np, W_np, start_belief, goal_emb, kappa=8.0,
                                  edge_thr=0.25, goal_cos_thr=0.85, max_steps=40):
    """Zero-shot BFS shortest-path planner purely from continuous beliefs & goal embedding.

    Finds the shortest action sequence on the learned spherical transition graph
    from argmax(start_belief) to any state s whose prototype matches goal_emb
    (cosine similarity >= goal_cos_thr, or top compatible states if none exceed).
    """
    A, S, _ = T_np.shape
    s_start = int(np.argmax(start_belief))
    cos_goal = W_np @ goal_emb  # (S,)
    goal_states = set(int(i) for i in np.where(cos_goal >= goal_cos_thr)[0])
    if not goal_states:
        top_k = max(1, min(4, S))
        goal_states = set(int(i) for i in np.argsort(cos_goal)[-top_k:])
    if s_start in goal_states:
        return []

    # Build deterministic high-probability edges (also include greedy argmax per action if >= edge_thr).
    adj = [[] for _ in range(S)]
    for s in range(S):
        for a in range(A):
            row = T_np[a, s]
            nxt = int(np.argmax(row))
            if row[nxt] >= edge_thr:
                adj[s].append((a, nxt))

    q = collections.deque([(s_start, [])])
    visited = {s_start}
    while q:
        cur, path = q.popleft()
        if len(path) >= max_steps:
            continue
        for a, nxt in adj[cur]:
            if nxt in goal_states:
                return path + [a]
            if nxt not in visited:
                visited.add(nxt)
                q.append((nxt, path + [a]))
    return None
