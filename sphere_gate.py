"""Reusable MLX Stage 2 & Stage 3 primitives + Latent-Credit Gate A/B benchmark.

Implements:
  1. SphericalGate / SoftmaxGate: square-root coordinates on the sphere of
     radius 2 (p_k = u_k^2 / ||u||^2, ||u|| = 2; Astera Institute, Dec 2026)
     vs. standard softmax for discrete latent routing under latent credit, with
     optional straight-through hard selection.
  2. entropic_consolidation_loss: marginal-belief entropy H(p_bar) to retire
     redundant skip plans into a small set of compiled MLX graphs.
  3. exact_topk_tail_kl: exact (k+1)-bucket forward KL for Stage 2 top-k
     cached teacher logits using masked logsumexp (no float32 cancellation).
  4. supply_guard_loss: Stage 3 frozen base-RMS-normalized, SVD-free supply
     guard (Participation Ratio + varying-energy f, plus optional Cholesky
     SADL F_exc) with one-sided hinge [log((q_base + eps)/(k_live + eps))]_+^2.

Run directly to execute the controlled Stage 3 Latent-Credit Gate Revival &
Entropic Consolidation A/B test (SoftmaxGate vs. SphericalGate):

    python sphere_gate.py
"""

import argparse
from functools import partial
import math

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np


# ----------------------------------------- spherical & softmax latent gates

def project_to_sphere(u, radius=2.0, eps=1e-12):
    """Project vectors along last axis onto sphere of given radius (default 2.0)."""
    norm = mx.sqrt(mx.sum(u * u, axis=-1, keepdims=True) + eps)
    return u * (radius / norm)


def sphere_probs(u, eps=1e-12):
    """Square-root coordinates on the sphere: p_k = u_k^2 / (||u||^2 + eps)."""
    u2 = u * u
    return u2 / (mx.sum(u2, axis=-1, keepdims=True) + eps)


def straight_through_choice(p, hard=True):
    """Straight-through discrete argmax choice preserving gradients of p."""
    if not hard:
        return p
    idx = mx.argmax(p, axis=-1)
    oh = mx.eye(p.shape[-1], dtype=p.dtype)[idx]
    return oh + (p - mx.stop_gradient(p))


class SphericalGate(nn.Module):
    """Discrete latent branch router parameterized in square-root coordinates on S(r=2).

    When in_dim is None, holds free parameters u on the sphere ||u|| = 2 (call
    `project_params()` after each optimizer step to stay on the Fisher-Rao sphere).
    When in_dim is given, maps token features x -> u(x) projected onto ||u|| = 2,
    initialized to match `init_probs` exactly at step 0.
    """

    def __init__(self, n_branches, in_dim=None, init_probs=None, radius=2.0):
        super().__init__()
        self.n_branches = int(n_branches)
        self.in_dim = in_dim
        self.radius = float(radius)
        if init_probs is None:
            p0 = np.full(n_branches, 1.0 / n_branches, dtype=np.float32)
        else:
            p0 = np.asarray(init_probs, dtype=np.float32)
            p0 = np.maximum(p0, 1e-12)
            p0 = p0 / p0.sum()
        u0 = self.radius * np.sqrt(p0)
        if in_dim is None:
            self.u = mx.array(u0)
        else:
            self.proj = nn.Linear(in_dim, n_branches, bias=True)
            self.proj.weight = mx.zeros((n_branches, in_dim), dtype=mx.float32)
            self.proj.bias = mx.array(u0)

    def project_params(self):
        """Rescale free sphere parameters back onto ||u|| = radius after an optimizer step."""
        if self.in_dim is None:
            self.u = project_to_sphere(self.u, radius=self.radius)

    def probs(self, x=None):
        if self.in_dim is None:
            p = sphere_probs(self.u)
            if x is not None and x.ndim >= 2:
                return mx.broadcast_to(p, x.shape[:-1] + (self.n_branches,))
            return p
        u = project_to_sphere(self.proj(x), radius=self.radius)
        return sphere_probs(u)

    def __call__(self, x=None, hard=False):
        return straight_through_choice(self.probs(x), hard=hard)


class SoftmaxGate(nn.Module):
    """Matched-parameter softmax baseline for controlled A/B against SphericalGate."""

    def __init__(self, n_branches, in_dim=None, init_probs=None):
        super().__init__()
        self.n_branches = int(n_branches)
        self.in_dim = in_dim
        if init_probs is None:
            z0 = np.zeros(n_branches, dtype=np.float32)
        else:
            p0 = np.asarray(init_probs, dtype=np.float32)
            p0 = np.maximum(p0, 1e-12)
            p0 = p0 / p0.sum()
            z0 = np.log(p0)
            z0 = z0 - z0.mean()
        if in_dim is None:
            self.logits = mx.array(z0)
        else:
            self.proj = nn.Linear(in_dim, n_branches, bias=True)
            self.proj.weight = mx.zeros((n_branches, in_dim), dtype=mx.float32)
            self.proj.bias = mx.array(z0)

    def project_params(self):
        pass

    def probs(self, x=None):
        if self.in_dim is None:
            p = mx.softmax(self.logits, axis=-1)
            if x is not None and x.ndim >= 2:
                return mx.broadcast_to(p, x.shape[:-1] + (self.n_branches,))
            return p
        return mx.softmax(self.proj(x), axis=-1)

    def __call__(self, x=None, hard=False):
        return straight_through_choice(self.probs(x), hard=hard)


def entropic_consolidation_loss(probs, eps=1e-12):
    """Marginal-usage entropy H(p_bar) to retire redundant branches/skip plans (Astera Sec. 5)."""
    flat = probs.reshape(-1, probs.shape[-1])
    p_bar = mx.mean(flat, axis=0)
    return -mx.sum(p_bar * mx.log(mx.maximum(p_bar, eps)))


# --------------------------------- Stage 2: exact top-k + tail forward KL

@mx.compile
def _topk_tail_kl_chunk(flat_z, flat_idx, flat_p, flat_pt, eps):
    """Compiled exact (k+1)-bucket forward KL on a chunk of rows (zero float32 cancellation)."""
    N, V = flat_z.shape[0], flat_z.shape[1]
    lse_all = mx.logsumexp(flat_z, axis=-1, keepdims=True)  # (N, 1)
    z_topk = mx.take_along_axis(flat_z, flat_idx, axis=-1)  # (N, k)
    log_q_k = z_topk - lse_all                              # (N, k)

    # Mask top-k entries out of flat_z and take logsumexp over V \ I_k.
    mask = mx.zeros((N, V), dtype=mx.bool_)
    rows = mx.broadcast_to(mx.arange(N)[:, None], flat_idx.shape)
    mask = mask.at[rows, flat_idx].add(mx.ones(flat_idx.shape, dtype=mx.bool_))
    masked_z = mx.where(mask, mx.array(-1e30, dtype=mx.float32), flat_z)
    log_q_tail = mx.logsumexp(masked_z, axis=-1) - lse_all[:, 0]

    ce = -mx.sum(flat_p * log_q_k, axis=-1) - flat_pt * log_q_tail
    h_teacher = -mx.sum(flat_p * mx.log(mx.maximum(flat_p, eps)), axis=-1) - flat_pt * mx.log(flat_pt)
    kl = mx.maximum(ce - h_teacher, 0.0)
    return mx.sum(kl), mx.sum(ce)


def exact_topk_tail_kl(student_logits, teacher_idx, teacher_p, teacher_p_tail,
                       eps=1e-12, max_chunk_elems=16_000_000):
    """Exact (k+1)-bucket forward KL(P || Q_theta) without float32 cancellation.

    Chunks along tokens when N * V > max_chunk_elems so even at Qwen4 V=248k
    peak mask + masked_z memory stays ~64 MB inside compiled Metal kernels.

    Args:
      student_logits: (..., V) raw student logits.
      teacher_idx:    (..., k) integer top-k vocab indices from frozen teacher.
      teacher_p:      (..., k) exact teacher probabilities for teacher_idx.
      teacher_p_tail: (...)    exact residual tail mass 1 - sum_j teacher_p_j.

    Returns:
      (kl_mean, ce_loss): exact non-negative coarse-grained forward KL (strict
      lower bound on full-vocab KL by data processing inequality) and the
      cross-entropy training loss (identical gradient up to teacher entropy).
    """
    z = student_logits.astype(mx.float32)
    V = z.shape[-1]
    flat_z = z.reshape(-1, V)
    flat_idx = teacher_idx.reshape(-1, teacher_idx.shape[-1])
    flat_p = teacher_p.reshape(-1, teacher_p.shape[-1]).astype(mx.float32)
    flat_pt = mx.maximum(teacher_p_tail.reshape(-1).astype(mx.float32), eps)
    N = int(flat_z.shape[0])
    eps_arr = mx.array(eps, dtype=mx.float32)

    chunk_n = max(16, int(max_chunk_elems // max(int(V), 1)))
    if N <= chunk_n:
        kl_sum, ce_sum = _topk_tail_kl_chunk(flat_z, flat_idx, flat_p, flat_pt, eps_arr)
        return kl_sum / N, ce_sum / N

    kl_sum = mx.array(0.0, dtype=mx.float32)
    ce_sum = mx.array(0.0, dtype=mx.float32)
    for s in range(0, N, chunk_n):
        e = min(s + chunk_n, N)
        ks, cs = _topk_tail_kl_chunk(flat_z[s:e], flat_idx[s:e], flat_p[s:e], flat_pt[s:e], eps_arr)
        kl_sum = kl_sum + ks
        ce_sum = ce_sum + cs
    return kl_sum / N, ce_sum / N


# --------------------- Stage 3: frozen-RMS SVD-free supply guard (SADL)

def supply_metrics_svd_free(H, channel_rms, gamma=10.0, eps=1e-8, compute_f_exc=False):
    """Compute frozen-base-RMS-normalized, SVD-free supply statistics on pre-norm H.

    Args:
      H:           (..., d) pre-norm residual stream batch.
      channel_rms: (d,) frozen base-model per-channel uncentered RMS from Stage 1
                   (saved in channel_rms.npz; treated as stop-gradient constant).

    Returns dict with:
      f:     varying-energy fraction ||H_bar||_F^2 / (||H_tilde||_F^2 + eps)
      pr:    Participation Ratio ||H_bar||_F^4 / (||H_bar H_bar^T||_F^2 + eps)
      f_exc: optional SADL Eq. (3) Cholesky log-det excitation on N x N Gram matrix
    """
    d = H.shape[-1]
    H_flat = H.reshape(-1, d).astype(mx.float32)
    s_base = mx.stop_gradient(mx.maximum(channel_rms.astype(mx.float32), 1e-6))
    H_tilde = H_flat / s_base
    mu = mx.mean(H_tilde, axis=0, keepdims=True)
    H_bar = H_tilde - mu

    var_energy = mx.sum(H_bar * H_bar)
    tot_energy = mx.sum(H_tilde * H_tilde)
    f_live = var_energy / (tot_energy + eps)

    # Use small N x N Gram matrix (or d x d if N > d) for O(min(N,d)^2 * max(N,d)).
    N = H_bar.shape[0]
    G = (H_bar @ H_bar.T) if N <= d else (H_bar.T @ H_bar)
    tr_sq = mx.sum(G * G)
    pr_live = (var_energy * var_energy) / (tr_sq + eps)

    out = {"f": f_live, "pr": pr_live}
    if compute_f_exc:
        e_u = mx.maximum(tot_energy / (N * d), eps)
        m_u = min(d, max(N - 1, 1))
        M = mx.eye(G.shape[0], dtype=mx.float32) + (gamma / (N * e_u)) * G
        L = mx.linalg.cholesky(M, stream=mx.cpu)
        logdet = 2.0 * mx.sum(mx.log(mx.maximum(mx.diag(L), eps)))
        denom = m_u * math.log(1.0 + gamma * d / m_u)
        out["f_exc"] = logdet / denom
    return out


def supply_guard_loss(H, channel_rms, f_base, pr_base, eps=1e-6):
    """One-sided SADL hinge on frozen-RMS-normalized f and SVD-free PR.

    Active ONLY when live supply drops below the base model's Stage 1 reference;
    zero gradient when the model maintains or exceeds base-model diversity.
    """
    m = supply_metrics_svd_free(H, channel_rms, compute_f_exc=False)
    pen_f = mx.maximum(mx.log((f_base + eps) / (m["f"] + eps)), 0.0) ** 2
    pen_pr = mx.maximum(mx.log((pr_base + eps) / (m["pr"] + eps)), 0.0) ** 2
    return pen_f + pen_pr, m


# ------------------- Experiment 1: Latent-Credit Gate Revival & Consolidation A/B

def run_gate_revival_ab(n_branches=8, init_cold=1e-4, steps=400, consol_steps=150,
                        lr=0.05, seed=0, verbose=True):
    """Controlled Stage-3 A/B: reviving cold cheap skip branches under latent credit.

    Models a multi-branch sublayer router choosing among:
      - branch 0: expensive full sublayer (byte cost 1.0, exact teacher output)
      - branches 1..3: three redundant cheap predictors (byte cost 0.05, exact on
                       easy tokens, slightly noisy on hard tokens)
      - branches 4..K-1: bad cheap predictors (byte cost 0.05, high KL error)

    At step 0, branch 0 (full) starts at p = 1 - (K-1)*init_cold (so the
    pretrained model is undisturbed at init), and all cheap branches start at
    p = init_cold. Supervised ONLY by downstream KL + byte budget (latent credit).
    """
    rng = np.random.default_rng(seed)
    N, d, V = 256, 16, 32
    W_head = mx.array(rng.normal(scale=0.5, size=(d, V)).astype(np.float32))
    # 70% routine tokens (where branches 1..3 match teacher), 30% hard tokens.
    is_routine = (rng.random(N) < 0.70)
    h_base = rng.normal(size=(N, d)).astype(np.float32)
    y_full = rng.normal(scale=0.8, size=(N, d)).astype(np.float32)

    # Build branch outputs (N, K, d) and byte costs (K,).
    branch_outs = np.zeros((N, n_branches, d), dtype=np.float32)
    branch_outs[:, 0] = y_full
    costs = np.full(n_branches, 0.05, dtype=np.float32)
    costs[0] = 1.0
    for k in range(1, min(4, n_branches)):
        # Good cheap predictors on routine tokens (redundant copies to test consolidation!).
        noise = rng.normal(scale=0.02, size=(N, d)).astype(np.float32)
        hard_err = rng.normal(scale=1.5, size=(N, d)).astype(np.float32)
        branch_outs[:, k] = y_full + np.where(is_routine[:, None], noise, hard_err)
    for k in range(4, n_branches):
        branch_outs[:, k] = y_full + rng.normal(scale=2.0, size=(N, d)).astype(np.float32)

    # Routine-token slice isolates the latent-credit revival problem cleanly.
    X_r = mx.array(h_base[is_routine])
    B_r = mx.array(branch_outs[is_routine])  # (Nr, K, d)
    costs_mx = mx.array(costs)

    teacher_logits = (X_r + B_r[:, 0]) @ W_head
    teacher_lp = nn.log_softmax(teacher_logits, axis=-1)
    teacher_p = mx.exp(teacher_lp)
    mx.eval(teacher_lp, teacher_p)

    init_p = np.full(n_branches, init_cold, dtype=np.float32)
    init_p[0] = 1.0 - (n_branches - 1) * init_cold

    results = {}
    for arm_name, use_sphere, use_consol in (
        ("softmax", False, False),
        ("sphere", True, False),
        ("sphere+consol", True, True),
    ):
        gate = SphericalGate(n_branches, in_dim=None, init_probs=init_p) if use_sphere else SoftmaxGate(n_branches, in_dim=None, init_probs=init_p)
        opt = optim.Adam(learning_rate=lr)

        def loss_fn(g, lam_cons=0.0):
            p = g.probs()  # (K,)
            y_mix = mx.sum(B_r * p[None, :, None], axis=1)
            stud_lp = nn.log_softmax((X_r + y_mix) @ W_head, axis=-1)
            kl = mx.mean(mx.sum(teacher_p * (teacher_lp - stud_lp), axis=-1))
            exp_cost = mx.sum(p * costs_mx)
            # Byte-saving objective: push expected cost down while keeping KL tiny.
            loss = kl + 0.15 * exp_cost
            if lam_cons > 0.0:
                loss = loss + lam_cons * (-mx.sum(p * mx.log(mx.maximum(p, 1e-12))))
            return loss, (kl, exp_cost, p)

        vg = nn.value_and_grad(gate, loss_fn)
        state = [gate.state, opt.state]

        @partial(mx.compile, inputs=state, outputs=state)
        def train_step():
            (loss, (kl, exp_cost, p)), grads = vg(gate, 0.0)
            opt.update(gate, grads)
            gate.project_params()
            return loss, kl, exp_cost, p

        revival_step = None
        for step in range(1, steps + 1):
            loss, kl, exp_cost, p = train_step()
            mx.eval(state, kl, exp_cost, p)
            if revival_step is None and float(mx.sum(p[1:4]).item()) >= 0.5:
                revival_step = step

        if use_consol:
            opt_c = optim.Adam(learning_rate=lr * 0.2)
            state_c = [gate.state, opt_c.state]

            @partial(mx.compile, inputs=state_c, outputs=state_c)
            def consol_step():
                (loss, (kl, exp_cost, p)), grads = vg(gate, 0.05)
                opt_c.update(gate, grads)
                gate.project_params()
                return loss, kl, exp_cost, p

            for _ in range(consol_steps):
                loss, kl, exp_cost, p = consol_step()
                mx.eval(state_c, kl, exp_cost, p)

        p_final = np.asarray(gate.probs())
        active_plans = int(np.sum(p_final > 0.05))
        results[arm_name] = {
            "revival_step": revival_step,
            "final_kl": float(kl.item()),
            "bytes_saved_pct": float(100.0 * (1.0 - float(exp_cost.item()))),
            "cheap_mass": float(p_final[1:4].sum()),
            "active_plans": active_plans,
            "entropy_nats": float(-np.sum(p_final * np.log(np.maximum(p_final, 1e-12)))),
        }

    if verbose:
        print(f"=== Stage 3 Latent-Credit Gate Revival A/B (K={n_branches}, init_cold={init_cold:.0e}, steps={steps}) ===")
        print(f"  {'arm':15s} {'revive step':>12s} {'cheap mass':>11s} {'bytes saved':>12s} {'final KL':>10s} {'active plans':>13s}")
        for name, r in results.items():
            rs = str(r["revival_step"]) if r["revival_step"] is not None else f">{steps} (STALLED)"
            print(f"  {name:15s} {rs:>12s} {r['cheap_mass']:11.3f} {r['bytes_saved_pct']:11.1f}% "
                  f"{r['final_kl']:10.5f} {r['active_plans']:13d}")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-branches", type=int, default=8)
    ap.add_argument("--init-cold", type=float, default=1e-4)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run_gate_revival_ab(args.n_branches, args.init_cold, args.steps, lr=args.lr, seed=args.seed)
