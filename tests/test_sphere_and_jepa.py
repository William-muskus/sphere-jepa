"""Verification suite for MLX Stage 2/3 primitives (sphere_gate.py) and Sphere-CSCG.

    python tests/test_sphere_and_jepa.py
"""

import math
import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import probe
import sphere_gate as sg
from experiments.jepa_sphere_cscg import AliasedRoomEnv, DifferentiableCSCG, _build_support_mask


def test_exact_topk_tail_kl():
    """Verify exact (k+1)-bucket KL against brute-force coarse KL, zero at match, and finite grads."""
    rng = np.random.default_rng(1)
    N, V, k = 8, 64, 8
    z_t = rng.normal(scale=2.0, size=(N, V)).astype(np.float32)
    z_s = rng.normal(scale=2.0, size=(N, V)).astype(np.float32)

    p_t = np.exp(z_t - np.log(np.sum(np.exp(z_t), axis=-1, keepdims=True)))
    top_idx = np.argsort(-p_t, axis=-1)[:, :k].astype(np.int32)
    top_p = np.take_along_axis(p_t, top_idx, axis=-1)
    p_tail = np.maximum(1.0 - top_p.sum(axis=-1), 1e-12)

    # Brute-force reference in float64.
    q_s = np.exp(z_s.astype(np.float64) - np.log(np.sum(np.exp(z_s.astype(np.float64)), axis=-1, keepdims=True)))
    top_q = np.take_along_axis(q_s, top_idx, axis=-1)
    q_tail = np.maximum(1.0 - top_q.sum(axis=-1), 1e-12)
    ref_kl = np.mean(np.sum(top_p * np.log(top_p / top_q), axis=-1) + p_tail * np.log(p_tail / q_tail))

    kl, ce = sg.exact_topk_tail_kl(mx.array(z_s), mx.array(top_idx), mx.array(top_p), mx.array(p_tail))
    mx.eval(kl, ce)
    assert abs(float(kl.item()) - ref_kl) < 1e-5, f"KL mismatch: {float(kl.item())} vs {ref_kl}"

    # Zero KL when student == teacher.
    kl0, _ = sg.exact_topk_tail_kl(mx.array(z_t), mx.array(top_idx), mx.array(top_p), mx.array(p_tail))
    mx.eval(kl0)
    assert float(kl0.item()) < 1e-6, f"expected 0 KL when student==teacher, got {float(kl0.item())}"

    # Extreme peaked student logits (no float32 cancellation in tail!) + chunked parity.
    z_peak = z_t * 25.0
    grad_fn = mx.grad(lambda z: sg.exact_topk_tail_kl(z, mx.array(top_idx), mx.array(top_p), mx.array(p_tail))[1])
    g = grad_fn(mx.array(z_peak))
    mx.eval(g)
    assert bool(np.all(np.isfinite(np.asarray(g)))), "gradients must stay finite under extreme logits"

    # Multi-chunk parity check (N=40, V=64, max_chunk_elems=1024 -> chunk_n=16 -> 3 chunks).
    z_big = mx.array(rng.normal(scale=2.0, size=(40, V)).astype(np.float32))
    idx_big = mx.array(np.tile(top_idx, (5, 1)))
    p_big = mx.array(np.tile(top_p, (5, 1)))
    pt_big = mx.array(np.tile(p_tail, 5))
    kl_1, ce_1 = sg.exact_topk_tail_kl(z_big, idx_big, p_big, pt_big, max_chunk_elems=10_000_000)
    kl_c, ce_c = sg.exact_topk_tail_kl(z_big, idx_big, p_big, pt_big, max_chunk_elems=1024)
    mx.eval(kl_1, ce_1, kl_c, ce_c)
    assert abs(float(kl_1.item()) - float(kl_c.item())) < 1e-6
    assert abs(float(ce_1.item()) - float(ce_c.item())) < 1e-6
    print(f"[PASS] exact_topk_tail_kl (matches float64 ref to {abs(float(kl.item()) - ref_kl):.1e}, chunked parity, finite grads)")


def test_supply_guard_frozen_rms_and_hinge():
    """Verify SVD-free PR & F_exc match exact spectral formulas and one-sided hinge works."""
    rng = np.random.default_rng(2)
    N, d = 64, 24
    H = rng.normal(size=(N, d)).astype(np.float32)
    # Massive activations in channels 0, 1.
    H[:, 0] = 250.0 + rng.normal(scale=40.0, size=N)
    H[:, 1] = -180.0 + rng.normal(scale=30.0, size=N)

    rs = probe.ResidualStats()
    rs.add(mx.array(H))
    prof, ch_rms = probe.residual_diagnostics(rs)

    m = sg.supply_metrics_svd_free(mx.array(H), mx.array(ch_rms), compute_f_exc=True)
    mx.eval(m["f"], m["pr"], m["f_exc"])
    nr = prof["rms_normed"]
    assert abs(float(m["f"].item()) - nr["f"]) < 2e-3
    assert abs(float(m["pr"].item()) - nr["pr"]) < 5e-2
    assert abs(float(m["f_exc"].item()) - nr["f_exc"]) < 2e-3

    # One-sided hinge: zero when live >= base, positive + finite grad when collapsed!
    loss_ok, _ = sg.supply_guard_loss(mx.array(H), mx.array(ch_rms), nr["f"] * 0.9, nr["pr"] * 0.9)
    mx.eval(loss_ok)
    assert float(loss_ok.item()) == 0.0, f"hinge must be 0 above demand, got {float(loss_ok.item())}"

    H_collapsed = mx.array(H * 0.05 + H.mean(0, keepdims=True) * 0.95)
    g_fn = mx.grad(lambda x: sg.supply_guard_loss(x, mx.array(ch_rms), nr["f"], nr["pr"])[0])
    loss_bad, _ = sg.supply_guard_loss(H_collapsed, mx.array(ch_rms), nr["f"], nr["pr"])
    grad_bad = g_fn(H_collapsed)
    mx.eval(loss_bad, grad_bad)
    assert float(loss_bad.item()) > 0.1
    assert bool(np.all(np.isfinite(np.asarray(grad_bad)))) and float(mx.sum(mx.abs(grad_bad)).item()) > 0
    print("[PASS] Stage 3 frozen-RMS SVD-free SupplyGuard (matches exact PR/F_exc, one-sided hinge + finite grads)")


def test_spherical_vs_softmax_latent_credit_ratio():
    """Verify Astera Eq. (8): under latent credit, sphere log-prob velocity beats softmax by ~1/p."""
    rho = 1e-4
    p0 = [1.0 - rho, rho]
    r = mx.array([1.0, 2.0], dtype=mx.float32)  # branch 1 has 2x evidence!
    eta = 1e-3

    g_sph = sg.SphericalGate(2, init_probs=p0)
    g_sm = sg.SoftmaxGate(2, init_probs=p0)

    def latent_loss(g):
        # Latent credit: linear in p (bounded derivative r_k = -g_k as p_k -> 0).
        return -mx.sum(g.probs() * r)

    # Single plain GD step on both.
    _, grad_sph = nn.value_and_grad(g_sph, latent_loss)(g_sph)
    _, grad_sm = nn.value_and_grad(g_sm, latent_loss)(g_sm)
    g_sph.u = sg.project_to_sphere(g_sph.u - eta * grad_sph["u"], radius=2.0)
    g_sm.logits = g_sm.logits - eta * grad_sm["logits"]
    mx.eval(g_sph.u, g_sm.logits)

    dlogp_sph = math.log(float(g_sph.probs()[1].item()) / rho)
    dlogp_sm = math.log(float(g_sm.probs()[1].item()) / rho)
    ratio = dlogp_sph / max(dlogp_sm, 1e-12)
    assert ratio > 1000.0, f"expected ~1/rho={1/rho:.0f}x faster log-p velocity, got {ratio:.1f}x"
    assert abs(float(mx.sqrt(mx.sum(g_sph.u * g_sph.u)).item()) - 2.0) < 1e-5
    print(f"[PASS] Fisher-Rao spherical natural gradient ({ratio:.0f}x faster d(log p)/dt than softmax at p={rho:.0e})")


def test_gate_revival_and_consolidation_ab():
    """Verify SphericalGate revives faster than SoftmaxGate and consolidation collapses active plans to 1."""
    res = sg.run_gate_revival_ab(n_branches=8, init_cold=1e-6, steps=200, consol_steps=120, lr=0.05, seed=0, verbose=False)
    assert res["sphere"]["revival_step"] is not None
    assert res["sphere"]["revival_step"] < res["softmax"]["revival_step"]
    assert res["sphere+consol"]["active_plans"] == 1
    assert res["sphere+consol"]["bytes_saved_pct"] > 90.0
    print(f"[PASS] Latent-credit revival A/B (sphere={res['sphere']['revival_step']} vs softmax={res['softmax']['revival_step']} steps; "
          f"consolidation {res['sphere']['active_plans']} -> {res['sphere+consol']['active_plans']} active plan)")


def test_sphere_cscg_mechanics():
    """Verify Sphere-CSCG transition normalization, support masking, and finite gradients."""
    env = AliasedRoomEnv(rows=4, cols=5, seed=0)
    _, obs, acts, _ = env.sample_walk(1000, seed=1)
    sup = _build_support_mask(obs, acts, env.n_obs, env.n_actions)
    m = DifferentiableCSCG(env.n_obs, env.n_actions, n_clones=8, support_mask=sup, mode="sphere", seed=0)
    T = m.transition_probs()
    row_sums = np.asarray(mx.sum(T, axis=(3, 4)))
    # Every valid (a, o) row sums to 1.0.
    for a in range(env.n_actions):
        for o in range(env.n_obs):
            if sup[a, o].any():
                assert np.allclose(row_sums[a, o], 1.0, atol=1e-5)
    ob = mx.array(np.stack([obs[i:i + 16] for i in range(0, 64, 16)]))
    ac = mx.array(np.stack([acts[i:i + 15] for i in range(0, 64, 16)]))
    (loss, _), grads = nn.value_and_grad(m, lambda mod: mod.chunk_nll_and_belief_entropy(ob, ac))(m)
    mx.eval(loss, grads)
    assert np.isfinite(float(loss.item())) and bool(np.all(np.isfinite(np.asarray(grads["param"]))))
    print("[PASS] Differentiable Sphere-CSCG normalization & gradient mechanics")


def test_sbg_jepa_non_collapse_and_parity():
    """Verify SB-JEPA collapse-immunity (loss==0 on constant obs), grads, and MLX/NumPy filter parity."""
    import spherical_jepa as sj

    mx.random.seed(5)
    rng = np.random.default_rng(5)
    B, L, D, d, S, A = 4, 12, 16, 8, 16, 3

    for mode in ("sphere", "softmax"):
        m = sj.SphericalBeliefJEPA(obs_dim=D, emb_dim=d, n_actions=A, n_states=S, trans_mode=mode, kappa=6.0, seed=5)
        # 1. Collapsed constant input MUST yield pred_loss == 0.0 (zero reward for representation collapse!).
        x_const = mx.ones((B, L, D), dtype=mx.float32)
        acts = mx.array(rng.integers(0, A, size=(B, L - 1), dtype=np.int32))
        loss_c, _, _ = m.forward_filter(x_const, acts)
        mx.eval(loss_c)
        assert abs(float(loss_c.item())) < 1e-5, f"{mode}: collapsed input should give 0.0 loss, got {float(loss_c.item())}"

        # 2. Varied continuous input gives finite non-zero gradients to enc, prototypes, and trans_param.
        x_var = mx.array(rng.normal(size=(B, L, D)).astype(np.float32))
        (loss_v, ent_v), grads = nn.value_and_grad(
            m, lambda mod: mod.forward_filter(x_var, acts)[:2]
        )(m)
        mx.eval(loss_v, ent_v, grads)
        assert math.isfinite(float(loss_v.item()))
        assert bool(np.all(np.isfinite(np.asarray(grads["prototypes"]))))
        assert bool(np.all(np.isfinite(np.asarray(grads["trans_param"]))))
        assert float(mx.sum(mx.abs(grads["trans_param"])).item()) > 0.0

        # 3. Projection preserves ||u||=2 and ||w||=1.
        m.project_params()
        mx.eval(m.trans_param, m.prototypes)
        w_norms = np.linalg.norm(np.asarray(m.prototypes), axis=-1)
        assert np.allclose(w_norms, 1.0, atol=1e-5)
        if mode == "sphere":
            u_norms = np.linalg.norm(np.asarray(m.trans_param), axis=-1)
            assert np.allclose(u_norms, 2.0, atol=1e-5)

        # 4. Exact MLX vs NumPy forward filter parity on single sequence (B=1).
        x1 = x_var[:1]
        a1 = acts[:1]
        pred_l, _, e1, b_mx = m.forward_filter(x1, a1, return_beliefs=True)
        mx.eval(pred_l, e1, b_mx)
        T_np = np.asarray(m.transition_probs(), dtype=np.float64)
        W_np = np.asarray(m.unit_prototypes(), dtype=np.float64)
        b_np, pmi_np, _ = sj.filter_beliefs_numpy(
            T_np, W_np, np.asarray(e1[0], dtype=np.float64), np.asarray(a1[0]), float(m.kappa().item())
        )
        assert abs(-float(pred_l.item()) - pmi_np) < 1e-3, f"{mode} PMI mismatch: {-float(pred_l.item())} vs {pmi_np}"
        assert np.max(np.abs(np.asarray(b_mx[0]) - b_np)) < 1e-3

    print("[PASS] Continuous SB-JEPA collapse immunity, finite grads, sphere projection, and MLX/NumPy filter parity")


def test_sbg_continuous_planner():
    """Verify zero-shot continuous-observation BFS planner finds exact shortest path on learned graph."""
    import spherical_jepa as sj

    # 6-state ring: action 0 = +1 mod 6, action 1 = -1 mod 6.
    S, A, d = 6, 2, 8
    T = np.zeros((A, S, S), dtype=np.float64)
    for s in range(S):
        T[0, s, (s + 1) % S] = 1.0
        T[1, s, (s - 1) % S] = 1.0
    rng = np.random.default_rng(7)
    W = rng.normal(size=(S, d))
    W /= np.linalg.norm(W, axis=-1, keepdims=True)
    b_start = np.zeros(S)
    b_start[0] = 1.0
    # Goal is state 4 (shortest path is 2 steps via action 1: 0 -> 5 -> 4), with noisy goal embedding!
    goal_emb = W[4] + rng.normal(scale=0.05, size=(d,))
    goal_emb /= np.linalg.norm(goal_emb)
    plan = sj.plan_continuous_shortest_path(T, W, b_start, goal_emb)
    assert plan == [1, 1], f"expected shortest path [1, 1], got {plan}"
    print("[PASS] Zero-shot continuous-observation shortest-path planner")


def test_factored_sbg_distributive_law_and_grads():
    """Verify FSB-JEPA O(K*M*N*S) Joint InfoNCE matches brute-force O(S^K) joint mixture exactly,
    is strictly 0.0 under encoder collapse, and flows finite grads through coupled spherical gates."""
    import factored_spherical_jepa as fsj

    mx.random.seed(11)
    rng = np.random.default_rng(11)
    B, L, D, K, S, d_k, A, R = 2, 6, 12, 2, 4, 6, 3, 2

    for mode in ("sphere", "softmax"):
        m = fsj.FactoredSphericalBeliefJEPA(
            obs_dim=D, n_factors=K, n_states=S, factor_dim=d_k,
            n_actions=A, n_modes=R, trans_mode=mode, kappa=5.0, seed=11,
        )
        acts = mx.array(rng.integers(0, A, size=(B, L - 1), dtype=np.int32))

        # 1. Exact collapse immunity: constant input -> exact 0.0 loss!
        x_const = mx.ones((B, L, D), dtype=mx.float32)
        loss_c, _, _ = m.forward_filter(x_const, acts)
        mx.eval(loss_c)
        assert abs(float(loss_c.item())) < 1e-5, f"{mode} collapsed loss={float(loss_c.item())}"

        # 2. Exact distributive-law check vs. brute-force enumeration of all S^K = 16 joint states!
        x_var = mx.array(rng.normal(size=(B, L, D)).astype(np.float32))
        loss_fast, ent_fast, e_ch, b_ch = m.forward_filter(x_var, acts, return_beliefs=True)
        mx.eval(loss_fast, ent_fast, e_ch, b_ch)

        # Reconstruct brute-force S^K joint likelihood from predicted beliefs and per-factor log_r.
        log_r, _, _ = m._per_factor_log_density_ratios(e_ch)
        mx.eval(log_r)
        log_r_np = np.asarray(log_r, dtype=np.float64)  # (B, L, K, S)
        r_np = np.exp(log_r_np)
        T_np = np.asarray(m.transition_probs(), dtype=np.float64)  # (K, R, A, S, S)
        b_np = np.asarray(b_ch, dtype=np.float64)  # (B, L, K, S)
        acts_np = np.asarray(acts)

        # Compute predicted factor beliefs b_pred for each (b, t) and compare brute-force S^K sum!
        N_bank = B * L
        r_bank = r_np.reshape(N_bank, K, S)
        nce_terms = []
        for bi in range(B):
            for t in range(L - 1):
                oh_a = mx.eye(A, dtype=mx.float32)[acts[bi:bi + 1, t]]
                c_t = np.asarray(m._mode_weights(b_ch[bi:bi + 1, t], oh_a)[0], dtype=np.float64)  # (K, R)
                bp = np.zeros((K, S), dtype=np.float64)
                for k in range(K):
                    for r_i in range(R):
                        bp[k] += c_t[k, r_i] * (b_np[bi, t, k] @ T_np[k, r_i, acts_np[bi, t]])
                # Brute-force sum over all S^K = 16 joint states (s0, s1) for every bank obs j!
                joint_p = np.zeros(N_bank, dtype=np.float64)
                for s0 in range(S):
                    for s1 in range(S):
                        joint_p += (bp[0, s0] * bp[1, s1]) * (r_bank[:, 0, s0] * r_bank[:, 1, s1])
                log_p = np.log(np.maximum(joint_p, 1e-30))
                pos_i = bi * L + (t + 1)
                mx_lp = np.max(log_p)
                log_z = mx_lp + math.log(float(np.mean(np.exp(log_p - mx_lp))))
                nce_terms.append(-(log_p[pos_i] - log_z))
        loss_brute = float(np.mean(nce_terms))
        assert abs(float(loss_fast.item()) - loss_brute) < 5e-4, (
            f"{mode} distributive-law mismatch: fast={float(loss_fast.item())} vs brute={loss_brute}"
        )
        cov_l = m.cross_factor_cov_loss(e_ch)
        mx.eval(cov_l)
        assert math.isfinite(float(cov_l.item())) and float(cov_l.item()) >= 0.0

        # 3. Finite non-zero gradients through encoder, prototypes, transitions, AND coupled gates!
        (lv, _), grads = nn.value_and_grad(m, lambda mod: mod.forward_filter(x_var, acts)[:2])(m)
        mx.eval(lv, grads)
        assert math.isfinite(float(lv.item()))
        for key in ("prototypes", "trans_param", "gate_w1", "gate_w2"):
            g = np.asarray(grads[key])
            assert bool(np.all(np.isfinite(g))) and float(np.sum(np.abs(g))) > 0.0, f"{mode} bad grad for {key}"

        # 4. Projection invariants.
        m.project_params()
        mx.eval(m.trans_param, m.prototypes)
        assert np.allclose(np.linalg.norm(np.asarray(m.prototypes), axis=-1), 1.0, atol=1e-5)
        if mode == "sphere":
            assert np.allclose(np.linalg.norm(np.asarray(m.trans_param), axis=-1), 2.0, atol=1e-5)

        # 5. Open-loop imagine_k_steps preserves probability simplex.
        fut = m.imagine_k_steps(b_ch[:, 0], acts[:, :3])
        mx.eval(fut)
        assert np.allclose(np.asarray(mx.sum(fut, axis=-1)), 1.0, atol=1e-5)

    print("[PASS] Factored SB-JEPA exact O(S^K) distributive-law parity, collapse immunity, coupled-gate grads & rollout")


def test_visual_sbg_jepa_pixels_and_grads():
    """Verify VisualSBJEPA (raw 16x16x3 RGB Conv2d) collapse immunity, finite grads, and PixelReconGRU."""
    import visual_sphere_jepa as vsj

    mx.random.seed(17)
    rng = np.random.default_rng(17)
    B, L, H, W, C, S, A = 2, 6, 16, 16, 3, 12, 3
    acts = mx.array(rng.integers(0, A, size=(B, L - 1), dtype=np.int32))
    imgs_const = mx.full((B, L, H, W, C), 0.5, dtype=mx.float32)
    imgs_var = mx.array(rng.uniform(0.0, 1.0, size=(B, L, H, W, C)).astype(np.float32))

    for mode in ("sphere", "softmax"):
        m = vsj.VisualSBJEPA(img_size=H, in_channels=C, emb_dim=8, n_actions=A, n_states=S, trans_mode=mode, seed=17)
        loss_c, _, _ = m.forward_filter(imgs_const, acts)
        mx.eval(loss_c)
        assert abs(float(loss_c.item())) < 1e-5, f"{mode}: collapsed pixel loss={float(loss_c.item())}"

        (loss_v, ent_v), grads = nn.value_and_grad(m, lambda mod: mod.forward_filter(imgs_var, acts)[:2])(m)
        mx.eval(loss_v, ent_v, grads)
        assert math.isfinite(float(loss_v.item()))
        assert bool(np.all(np.isfinite(np.asarray(grads["trans_param"]))))
        assert float(mx.sum(mx.abs(grads["trans_param"])).item()) > 0.0
        m.project_params()
        mx.eval(m.trans_param, m.prototypes)
        if mode == "sphere":
            assert np.allclose(np.linalg.norm(np.asarray(m.trans_param), axis=-1), 2.0, atol=1e-5)

    # Also verify PixelReconGRU decoder output shape & finite grad.
    pr = vsj.VisualPixelReconGRU(img_size=H, in_channels=C, emb_dim=8, hidden_dim=16, n_actions=A)
    loss_p, grads_p = nn.value_and_grad(pr, lambda mod: mod.forward_sequence(imgs_var, acts)[0])(pr)
    mx.eval(loss_p, grads_p)
    assert math.isfinite(float(loss_p.item())) and float(loss_p.item()) > 0.0
    print("[PASS] Visual Pixel-to-Sphere JEPA (16x16x3 RGB Conv2d collapse immunity, grads, PixelReconGRU)")


def test_open_loop_rollout_training_fsb_and_gru():
    """Verify open-loop rollout_steps > 0 on FactoredSBJEPA and RecurrentContinuousJEPA."""
    import factored_spherical_jepa as fsj
    import spherical_jepa as sj

    mx.random.seed(23)
    rng = np.random.default_rng(23)
    B, L, D, K, S, A, R = 3, 10, 12, 3, 6, 3, 2
    x = mx.array(rng.normal(size=(B, L, D)).astype(np.float32))
    acts = mx.array(rng.integers(0, A, size=(B, L - 1), dtype=np.int32))

    # 1. FactoredSBJEPA rollout_steps=4: collapse immune, distinct from rollout=0, finite gate/trans grads.
    m = fsj.FactoredSphericalBeliefJEPA(obs_dim=D, n_factors=K, n_states=S, factor_dim=4, n_actions=A, n_modes=R, seed=23)
    x_const = mx.ones((B, L, D), dtype=mx.float32) * 0.25
    l_const, _, _ = m.forward_filter(x_const, acts, rollout_steps=4)
    l0, _, _, b0 = m.forward_filter(x, acts, return_beliefs=True, rollout_steps=0)
    l4, _, _, b4 = m.forward_filter(x, acts, return_beliefs=True, rollout_steps=4)
    mx.eval(l_const, l0, l4, b0, b4)
    assert abs(float(l_const.item())) < 1e-4, f"rollout collapse loss={float(l_const.item())}"
    assert b0.shape == b4.shape == (B, L, K, S)
    # Prefix beliefs match identically while rollout tail diverges from observation-filtered beliefs.
    assert np.allclose(np.asarray(b0)[:, :6], np.asarray(b4)[:, :6], atol=1e-5)
    assert float(np.max(np.abs(np.asarray(b0)[:, -1] - np.asarray(b4)[:, -1]))) > 1e-3

    loss_r, grads_r = nn.value_and_grad(m, lambda mod: mod.forward_filter(x, acts, rollout_steps=4)[0])(m)
    mx.eval(loss_r, grads_r)
    assert math.isfinite(float(loss_r.item()))
    for key in ("trans_param", "gate_w1", "gate_w2"):
        assert bool(np.all(np.isfinite(np.asarray(grads_r[key]))))
        assert float(mx.sum(mx.abs(grads_r[key])).item()) > 0.0

    # 2. RecurrentContinuousJEPA rollout_steps=4: matched shapes & finite grads.
    g = sj.RecurrentContinuousJEPA(obs_dim=D, emb_dim=8, hidden_dim=16, n_actions=A, seed=23)
    lg0, _, h0, e0 = g.forward_sequence(x, acts, rollout_steps=0)
    lg4, grads_g = nn.value_and_grad(g, lambda mod: mod.forward_sequence(x, acts, rollout_steps=4)[0])(g)
    _, _, h4, e4 = g.forward_sequence(x, acts, rollout_steps=4)
    mx.eval(lg0, lg4, h0, e0, h4, e4, grads_g)
    assert h4.shape == h0.shape and e4.shape == e0.shape
    assert math.isfinite(float(lg4.item()))
    assert np.allclose(np.asarray(h0)[:, :5], np.asarray(h4)[:, :5], atol=1e-5)
    print("[PASS] Open-loop rollout training (FSB-JEPA + GRU-JEPA prefix parity, tail divergence & finite grads)")


def test_continuous_action_visual_sbg_jepa():
    """Verify ContinuousActionVisualSBJEPA (amplitude-basis sphere & softmax) + continuous baselines."""
    import visual_sphere_jepa as vsj

    mx.random.seed(29)
    rng = np.random.default_rng(29)
    B, L, H, W, C, S, M, act_dim = 2, 8, 16, 16, 3, 12, 6, 2
    acts = mx.array(rng.uniform(-0.4, 0.4, size=(B, L - 1, act_dim)).astype(np.float32))
    imgs_const = mx.full((B, L, H, W, C), 0.4, dtype=mx.float32)
    imgs_var = mx.array(rng.uniform(0.0, 1.0, size=(B, L, H, W, C)).astype(np.float32))

    for mode in ("sphere", "softmax"):
        m = vsj.ContinuousActionVisualSBJEPA(
            img_size=H, in_channels=C, emb_dim=8, act_dim=act_dim,
            n_states=S, n_basis=M, trans_mode=mode, seed=29,
        )
        # 1. Valid row-stochastic transitions that depend smoothly on continuous action vector.
        T_seq = m.action_transitions(acts)
        mx.eval(T_seq)
        T_np = np.asarray(T_seq)
        assert T_np.shape == (B, L - 1, S, S)
        assert float(np.min(T_np)) >= 0.0
        assert np.allclose(T_np.sum(axis=-1), 1.0, atol=1e-4)
        assert float(np.max(np.abs(T_np[0, 0] - T_np[0, 1]))) > 1e-4

        # 2. Collapse immunity on constant RGB frames.
        loss_c, _, _ = m.forward_filter(imgs_const, acts, rollout_steps=3)
        mx.eval(loss_c)
        assert abs(float(loss_c.item())) < 1e-4, f"{mode}: collapsed cont-action loss={float(loss_c.item())}"

        # 3. Finite grads through Conv2d, action MLP, basis_param, and prototypes with rollout_steps=3.
        (loss_v, ent_v), grads = nn.value_and_grad(
            m, lambda mod: mod.forward_filter(imgs_var, acts, rollout_steps=3)[:2]
        )(m)
        mx.eval(loss_v, ent_v, grads)
        assert math.isfinite(float(loss_v.item()))
        assert bool(np.all(np.isfinite(np.asarray(grads["basis_param"]))))
        assert float(mx.sum(mx.abs(grads["basis_param"])).item()) > 0.0
        assert float(mx.sum(mx.abs(grads["act_fc1"]["weight"])).item()) > 0.0

        m.project_params()
        mx.eval(m.basis_param, m.prototypes)
        if mode == "sphere":
            assert np.allclose(np.linalg.norm(np.asarray(m.basis_param), axis=-1), 2.0, atol=1e-5)

        # 4. Open-loop continuous-action imagination preserves simplex.
        _, _, _, b_seq = m.forward_filter(imgs_var, acts, return_beliefs=True)
        b_roll = m.imagine_k_steps(b_seq[:, 0], acts[:, :4])
        mx.eval(b_roll)
        assert b_roll.shape == (B, 4, S)
        assert np.allclose(np.asarray(mx.sum(b_roll, axis=-1)), 1.0, atol=1e-4)

    # 5. Continuous-action VisualContGRUJEPA (with rollout + return_hidden) & VisualContPixelReconGRU.
    g = vsj.VisualContGRUJEPA(img_size=H, in_channels=C, emb_dim=8, hidden_dim=16, act_dim=act_dim)
    lg, gg = nn.value_and_grad(g, lambda mod: mod.forward_sequence(imgs_var, acts, rollout_steps=3)[0])(g)
    e_r, h_r = g.imagine_k_steps(imgs_var[:, :4], acts[:, :3], acts[:, 3:6], return_hidden=True)
    mx.eval(lg, gg, e_r, h_r)
    assert math.isfinite(float(lg.item())) and e_r.shape == (B, 3, 8) and h_r.shape == (B, 3, 16)

    pr = vsj.VisualContPixelReconGRU(img_size=H, in_channels=C, emb_dim=8, hidden_dim=16, act_dim=act_dim)
    lp, gp = nn.value_and_grad(pr, lambda mod: mod.forward_sequence(imgs_var, acts)[0])(pr)
    mx.eval(lp, gp)
    assert math.isfinite(float(lp.item())) and float(lp.item()) > 0.0
    print("[PASS] Continuous-Action Visual SB-JEPA (amplitude-basis T(a), collapse immunity, rollout grads, MPC imagine)")


def test_visual_factored_and_cont_factored_sbg_jepa():
    """Verify VisualFactoredSBJEPA (raw RGB compositional) and FactoredContinuousActionVisualSBJEPA (K=2)."""
    import visual_sphere_jepa as vsj

    mx.random.seed(31)
    rng = np.random.default_rng(31)
    B, L, H, W, C = 2, 8, 16, 16, 3
    imgs_const = mx.full((B, L, H, W, C), 0.35, dtype=mx.float32)
    imgs_var = mx.array(rng.uniform(0.0, 1.0, size=(B, L, H, W, C)).astype(np.float32))

    # 1. VisualFactoredSBJEPA (raw RGB -> K coupled spheres + rollout + exact O(S^K) InfoNCE)
    d_acts = mx.array(rng.integers(0, 3, size=(B, L - 1), dtype=np.int32))
    vf = vsj.VisualFactoredSBJEPA(
        img_size=H, in_channels=C, n_factors=3, n_states=8, factor_dim=4,
        n_actions=3, n_modes=2, trans_mode="sphere", seed=31,
    )
    lc, _, _ = vf.forward_filter(imgs_const, d_acts, rollout_steps=3)
    mx.eval(lc)
    assert abs(float(lc.item())) < 1e-4, f"VisualFactoredSBJEPA collapse loss={float(lc.item())}"

    (lv, ent_v), gv = nn.value_and_grad(
        vf, lambda mod: mod.forward_filter(imgs_var, d_acts, rollout_steps=3)[:2]
    )(vf)
    mx.eval(lv, ent_v, gv)
    assert math.isfinite(float(lv.item()))
    assert float(mx.sum(mx.abs(gv["core"]["trans_param"])).item()) > 0.0
    assert float(mx.sum(mx.abs(gv["core"]["gate_w1"])).item()) > 0.0
    vf.project_params()
    _, _, _, bf = vf.forward_filter(imgs_var, d_acts, return_beliefs=True)
    bf_roll = vf.imagine_k_steps(bf[:, 0], d_acts[:, :3])
    mx.eval(bf_roll)
    assert bf_roll.shape == (B, 3, 3, 8)
    assert np.allclose(np.asarray(mx.sum(bf_roll, axis=-1)), 1.0, atol=1e-4)

    # 2. FactoredContinuousActionVisualSBJEPA (K=2 continuous-action spheres, S^2 resolution in O(2*S))
    c_acts = mx.array(rng.uniform(-0.4, 0.4, size=(B, L - 1, 2)).astype(np.float32))
    fc = vsj.FactoredContinuousActionVisualSBJEPA(
        img_size=H, in_channels=C, n_factors=2, n_states=10, factor_dim=4,
        act_dim=2, n_basis=6, trans_mode="sphere", seed=31,
    )
    T_fc = fc.action_transitions(c_acts)
    lc2, _, _ = fc.forward_filter(imgs_const, c_acts, rollout_steps=3)
    (lv2, ent2), gv2 = nn.value_and_grad(
        fc, lambda mod: mod.forward_filter(imgs_var, c_acts, rollout_steps=3)[:2]
    )(fc)
    _, _, _, bc = fc.forward_filter(imgs_var, c_acts, return_beliefs=True)
    bc_roll = fc.imagine_k_steps(bc[:, 0], c_acts[:, :4])
    mx.eval(T_fc, lc2, lv2, ent2, gv2, bc_roll)
    assert T_fc.shape == (B, L - 1, 2, 10, 10)
    assert np.allclose(np.asarray(mx.sum(T_fc, axis=-1)), 1.0, atol=1e-4)
    assert abs(float(lc2.item())) < 1e-4, f"FactoredContVisualSBJEPA collapse loss={float(lc2.item())}"
    assert math.isfinite(float(lv2.item()))
    assert float(mx.sum(mx.abs(gv2["basis_param"])).item()) > 0.0
    assert bc_roll.shape == (B, 4, 2, 10)
    assert np.allclose(np.asarray(mx.sum(bc_roll, axis=-1)), 1.0, atol=1e-4)
    print("[PASS] VisualFactoredSBJEPA & FactoredContinuousActionVisualSBJEPA (collapse immunity, rollout grads & simplex)")


def test_fiber_sbg_jepa_collapse_and_grads():
    """Verify FiberSBJEPA (Delta^{S-1} x R^F) collapse immunity, Kalman-gate grads, and g=0 rollout."""
    import visual_sphere_jepa as vsj

    mx.random.seed(37)
    rng = np.random.default_rng(37)
    B, L, H, W, C, S, F, M = 2, 8, 16, 16, 3, 12, 8, 6
    acts = mx.array(rng.uniform(-0.4, 0.4, size=(B, L - 1, 2)).astype(np.float32))
    imgs_const = mx.full((B, L, H, W, C), 0.45, dtype=mx.float32)
    imgs_var = mx.array(rng.uniform(0.0, 1.0, size=(B, L, H, W, C)).astype(np.float32))

    m = vsj.FiberSBJEPA(
        img_size=H, in_channels=C, emb_dim=8, fiber_dim=F, act_dim=2,
        n_states=S, n_basis=M, seed=37,
    )
    # 1. Provable collapse immunity: constant frames -> total_pred_loss == 0.0
    #    (CPU < 1e-6; Metal GPU fp32 GEMM reduction noise is ~4.6e-4 at kap=8.0, so tol=1e-3).
    lc, _, _ = m.forward_filter(imgs_const, acts, rollout_steps=3)
    mx.eval(lc)
    assert abs(float(lc.item())) < 1e-3, f"FiberSBJEPA collapsed loss={float(lc.item())}"

    # 2. Finite nonzero gradients through sphere basis_param, fiber act_lin, and Kalman gate!
    (lv, ent), grads = nn.value_and_grad(
        m, lambda mod: mod.forward_filter(imgs_var, acts, rollout_steps=3)[:2]
    )(m)
    mx.eval(lv, ent, grads)
    assert math.isfinite(float(lv.item()))
    assert float(mx.sum(mx.abs(grads["basis_param"])).item()) > 0.0
    assert float(mx.sum(mx.abs(grads["act_lin"]["weight"])).item()) > 0.0
    assert float(mx.sum(mx.abs(grads["gate_fc2"]["weight"])).item()) > 0.0

    m.project_params()
    mx.eval(m.basis_param, m.prototypes)
    assert np.allclose(np.linalg.norm(np.asarray(m.basis_param), axis=-1), 2.0, atol=1e-5)

    # 3. Open-loop g=0 imagination preserves simplex and stays strictly bounded.
    _, _, _, b_seq, z_seq = m.forward_filter(imgs_var, acts, return_states=True)
    b_r, z_r, e_r = m.imagine_k_steps(b_seq[:, 0], z_seq[:, 0], acts[:, :4])
    mx.eval(b_r, z_r, e_r)
    assert b_r.shape == (B, 4, S) and z_r.shape == (B, 4, F) and e_r.shape == (B, 4, 8)
    assert np.allclose(np.asarray(mx.sum(b_r, axis=-1)), 1.0, atol=1e-4)
    assert float(np.max(np.abs(np.asarray(z_r)))) <= 2.51
    print("[PASS] Unified FiberSBJEPA (collapse immunity, sphere+Kalman+fiber grads, bounded g=0 rollout)")


def test_lewm_sigreg_and_64x64_envs():
    """Verify exact SIGReg Epps-Pulley anti-collapse, LeWM/TC-LeWM, 64x64 FiberSBJEPA, Two-Room & Push-T."""
    import lewm_baseline as lb
    import visual_sphere_jepa as vsj
    from experiments.lewm_64x64_showdown import PushT64Env, TwoRoom64Env

    mx.random.seed(41)
    rng = np.random.default_rng(41)

    # 1. Exact SIGReg Epps-Pulley sanity: N(0, I) -> O(1), collapsed constant -> >> 5x larger!
    z_gauss = mx.array(rng.normal(size=(64, 32)).astype(np.float32))
    z_const = mx.full((64, 32), 0.7, dtype=mx.float32)
    s_gauss = lb.sigreg_loss(z_gauss, num_slices=128)
    s_const = lb.sigreg_loss(z_const, num_slices=128)
    mx.eval(s_gauss, s_const)
    assert float(s_gauss.item()) < 2.5, f"SIGReg on N(0,I) too large: {float(s_gauss.item())}"
    assert float(s_const.item()) > 10.0 * float(s_gauss.item()), (
        f"SIGReg failed to penalize collapse: const={float(s_const.item())}, gauss={float(s_gauss.item())}"
    )

    # 2. End-to-end 64x64 forward/backward/rollout for Raw LeWM, TC-LeWM, and FiberSBJEPA (sphere & no-sphere).
    B, L, H, W, C = 2, 6, 64, 64, 3
    imgs = mx.array(rng.uniform(0.0, 1.0, size=(B, L, H, W, C)).astype(np.float32))
    acts = mx.array(rng.uniform(-0.1, 0.1, size=(B, L - 1, 2)).astype(np.float32))

    for tc_w in (0, 4):
        lewm = lb.LeWorldModel(img_size=64, latent_dim=32, act_dim=2, n_layers=2, n_heads=4, num_slices=64, tc_window=tc_w)
        lewm.train()
        loss, grads = nn.value_and_grad(lewm, lambda mod: mod.forward_sequence(imgs, acts)[0])(lewm)
        lewm.eval()
        z_single = lewm.encode(imgs[:1, :1])  # BatchNorm eval mode on B=1 goal frame!
        rolls = lewm.imagine_k_steps(imgs[:, :3], acts[:, :2], acts[:, 2:5], ctx_len=3)
        mx.eval(loss, grads, z_single, rolls)
        assert math.isfinite(float(loss.item())) and math.isfinite(float(mx.sum(mx.abs(z_single)).item()))
        assert rolls.shape == (B, 3, 32)
        assert float(mx.sum(mx.abs(grads["enc"]["conv4"]["weight"])).item()) > 0.0

    imgs_const64 = mx.full((B, L, H, W, C), 0.45, dtype=mx.float32)
    for use_sph in (False, True):
        fib = vsj.FiberSBJEPA(
            img_size=64, emb_dim=16, fiber_dim=16, act_dim=2, n_states=16, n_basis=6,
            enc_hidden=64, fiber_decay=0.99, fiber_bound=3.0, fiber_step_scale=0.25,
            init_identity=True, use_sphere=use_sph, seed=41,
        )
        # Collapse immunity must still hold identically with align_weight > 0!
        # (CPU < 1e-5; Metal GPU fp32 GEMM noise on 64x64 CNN outputs is ~1.25e-3 at kap=8.0, so tol=2.5e-3.)
        lc_f, _, _ = fib.forward_filter(imgs_const64, acts, rollout_steps=2, align_weight=0.25)
        loss_f, grads_f = nn.value_and_grad(
            fib, lambda mod: mod.forward_filter(imgs, acts, rollout_steps=2, align_weight=0.25)[0]
        )(fib)
        _, _, _, bs, zs = fib.forward_filter(imgs, acts, return_states=True)
        br, zr, er = fib.imagine_k_steps(bs[:, 0], zs[:, 0], acts[:, :3])
        mx.eval(lc_f, loss_f, grads_f, br, zr, er)
        assert abs(float(lc_f.item())) < 2.5e-3, f"FiberSBJEPA(align) collapse loss={float(lc_f.item())}"
        assert math.isfinite(float(loss_f.item()))
        assert br.shape == (B, 3, 16) and zr.shape == (B, 3, 16) and er.shape == (B, 3, 16)
        assert float(np.max(np.abs(np.asarray(zr)))) <= 3.01

    # 3. Physics checks: TwoRoom blocks dividing wall outside doorway; Push-T rotates & translates T-block!
    tr_env = TwoRoom64Env(img_size=64, seed=0)
    p_blocked = tr_env.step_pos(np.array([1.75, 0.80], dtype=np.float32), np.array([0.32, 0.0], dtype=np.float32))
    assert p_blocked[0] < tr_env.wall_x, f"TwoRoom allowed wall pass-through: {p_blocked}"
    p_door = tr_env.step_pos(np.array([1.85, 2.00], dtype=np.float32), np.array([0.32, 0.0], dtype=np.float32))
    assert p_door[0] > tr_env.wall_x, f"TwoRoom blocked valid doorway crossing: {p_door}"

    pt_env = PushT64Env(img_size=64, seed=0)
    # Place pusher left of the upper crossbar (off-center!) and push right -> must translate AND rotate!
    st0 = np.array([0.34, 0.57, 0.50, 0.50, 0.0], dtype=np.float32)
    st = st0.copy()
    for _ in range(4):
        st = pt_env.step_state(st, np.array([0.06, 0.0], dtype=np.float32))
    assert st[2] > st0[2] + 0.02, f"Push-T failed to translate T-block: {st0} -> {st}"
    assert abs(st[4] - st0[4]) > 0.05, f"Push-T failed to rotate T-block on off-center push: {st0} -> {st}"
    print("[PASS] SIGReg / LeWorldModel / TC-LeWM / 64x64 FiberSBJEPA / Two-Room & Push-T physics")


def test_adaptive_bundle_parallel_transport_adapt_and_bellman():
    """Verify AdaptiveBundleSBJEPA: multimodal parallel transport, streaming log_Z, 1-shot Fisher-Rao adapt, Bellman."""
    import adaptive_bundle_jepa as abj

    mx.random.seed(53)
    rng = np.random.default_rng(53)
    B, L, S, f, M = 2, 7, 8, 4, 4
    imgs_const = mx.full((B, L, 16, 16, 3), 0.42, dtype=mx.float32)
    imgs_var = mx.array(rng.uniform(0.0, 1.0, size=(B, L, 16, 16, 3)).astype(np.float32))
    acts = mx.array(rng.uniform(-0.3, 0.3, size=(B, L - 1, 2)).astype(np.float32))

    m = abj.AdaptiveBundleSBJEPA(img_size=16, emb_dim=8, tangent_dim=f, act_dim=2, n_states=S, n_basis=M, seed=53)

    # 1. Exact collapse immunity (including belief-weighted innovation alignment).
    lc, _, _ = m.forward_filter(imgs_const, acts, rollout_steps=2, align_weight=0.20)
    mx.eval(lc)
    assert abs(float(lc.item())) < 2.5e-3, f"AdaptiveBundle collapse loss={float(lc.item())}"

    # 2. Finite gradients + streaming EMA log_Z (works on single frame with ZERO ref_e!).
    (lv, ent), grads = nn.value_and_grad(
        m, lambda mod: mod.forward_filter(imgs_var, acts, update_running_log_z=True, rollout_steps=2)[:2]
    )(m)
    mx.eval(lv, ent, grads)
    assert math.isfinite(float(lv.item()))
    assert float(mx.sum(mx.abs(grads["basis_param"])).item()) > 0.0
    assert float(mx.sum(mx.abs(grads["gate_fc2"]["weight"])).item()) > 0.0
    assert m._has_running_log_z
    lr_single = m.log_density_ratios(m.encode(imgs_var[:1, :1]), use_running=True)
    mx.eval(lr_single)
    assert lr_single.shape == (1, 1, S) and math.isfinite(float(mx.sum(mx.abs(lr_single)).item()))

    # 3. Multimodal Parallel Transport preserves disjoint room hypotheses WITHOUT averaging them!
    b_bi = np.zeros((1, S), dtype=np.float32)
    b_bi[0, 0] = 0.5
    b_bi[0, 4] = 0.5
    Z_bi = np.zeros((1, S, f), dtype=np.float32)
    Z_bi[0, 0, 0] = 1.5   # Left-room tangent coordinate
    Z_bi[0, 4, 0] = -1.5  # Right-room tangent coordinate
    T_id = np.eye(S, dtype=np.float32)[None]  # disjoint rooms stay disjoint
    b_p, Z_p = m._parallel_transport(mx.array(b_bi), mx.array(Z_bi), mx.array(T_id), mx.zeros((1, 2)))
    mx.eval(b_p, Z_p)
    z0_out = float(Z_p[0, 0, 0].item())
    z4_out = float(Z_p[0, 4, 0].item())
    assert z0_out > 1.0 and z4_out < -1.0, f"Parallel transport blurred modes: z0={z0_out}, z4={z4_out}"

    # 4. 1-Shot Fisher-Rao Fast-Weight Adaptation: boosts observed transition with ZERO forgetting on unvisited states!
    bp_init = m.basis_param * 1.0
    b_prev = mx.array(np.eye(S, dtype=np.float32)[0:1])   # visited state 0 ONLY
    b_pred_ref = mx.array(np.eye(S, dtype=np.float32)[0:1])  # predicted staying at 0 (refuted!)
    b_obs_new = mx.array(np.eye(S, dtype=np.float32)[3:4])   # unexpected transition 0 -> 3!
    a_test = mx.array([[0.25, 0.0]], dtype=mx.float32)
    T_before = m.action_transitions(a_test, fast_basis=bp_init)[0]
    bp_new, did_ad = m.adapt_on_surprise(
        bp_init, b_prev, a_test, b_obs_new, surprise_val=3.5, surprise_thresh=1.2, b_pred=b_pred_ref, n_steps=3,
    )
    T_after = m.action_transitions(a_test, fast_basis=bp_new)[0]
    mx.eval(T_before, T_after, bp_new)
    assert did_ad
    assert float(T_after[0, 3].item()) > float(T_before[0, 3].item()) + 0.05, "1-shot Fisher-Rao adapt failed to boost 0->3"
    assert float(T_after[0, 0].item()) < float(T_before[0, 0].item()), "Refuted-edge suppression failed to reduce 0->0"
    # Unvisited state rows (1..S-1) must be 100% untouched (zero catastrophic forgetting!).
    diff_unvisited = float(mx.max(mx.abs(T_after[1:] - T_before[1:])).item())
    assert diff_unvisited < 1e-6, f"Catastrophic forgetting on unvisited rows: max diff={diff_unvisited}"

    # 5. Global Sphere-Graph Bellman Value Iteration propagates monotonically along chain 0->1->2->3.
    P_chain = np.full((M, S, S), 1e-6, dtype=np.float32)
    for m_i in range(M):
        for s_i in range(S):
            nxt = min(s_i + 1, 3) if s_i <= 3 else s_i
            P_chain[m_i, s_i, nxt] = 1.0
    P_chain /= P_chain.sum(axis=-1, keepdims=True)
    bp_chain = mx.array(2.0 * np.sqrt(P_chain))
    r_goal = mx.array(np.eye(S, dtype=np.float32)[3])
    V = m.compute_global_goal_value(r_goal, fast_basis=bp_chain, gamma=0.90, n_iters=10)
    a_bell = m.plan_bellman_action(mx.array(np.eye(S, dtype=np.float32)[0:1]), V, fast_basis=bp_chain)
    mx.eval(V)
    v_np = np.asarray(V)
    assert v_np[3] > v_np[2] > v_np[1] > v_np[0] > 0.5, f"Bellman chain values invalid: {v_np[:4]}"
    assert a_bell.shape == (2,) and np.all(np.isfinite(a_bell)), f"Invalid Bellman action: {a_bell}"
    print("[PASS] AdaptiveBundleSBJEPA (multimodal parallel transport, streaming log_Z, closed-form Fisher-Rao surgery, Bellman Q)")


def test_parallel_hmm_scan_and_factored_adaptive_bundle():
    """Verify O(log L) parallel prefix-scan HMM parity & FactoredAdaptiveBundleJEPA (Gaps #2, #3, #5b, #7)."""
    import factored_bundle_jepa as fbj

    mx.random.seed(61)
    rng = np.random.default_rng(61)

    # 1. Exact O(log L) parallel associative prefix-scan HMM parity vs sequential filter (L=33, S=24).
    B, L, S = 3, 33, 24
    T_np = rng.dirichlet(np.ones(S) * 0.5, size=(B, L - 1, S)).astype(np.float32)
    lr_np = rng.normal(scale=2.5, size=(B, L, S)).astype(np.float32)
    T_mx, lr_mx = mx.array(T_np), mx.array(lr_np)

    b_par, ev_par = fbj.parallel_hmm_filter(T_mx, lr_mx)

    # Reference sequential Bayes filter
    lr0 = lr_mx[:, 0]
    r0 = mx.exp(lr0 - mx.max(lr0, axis=-1, keepdims=True))
    b = r0 / mx.sum(r0, axis=-1, keepdims=True)
    b_seq_list, ev_seq_list = [b], []
    for t in range(L - 1):
        bp = mx.matmul(b[:, None, :], T_mx[:, t])[:, 0]
        lrt = lr_mx[:, t + 1]
        mt = mx.max(lrt, axis=-1, keepdims=True)
        rt = mx.exp(lrt - mt)
        un = bp * rt
        ct = mx.sum(un, axis=-1)
        ev_seq_list.append(mt[:, 0] + mx.log(mx.maximum(ct, 1e-30)))
        b = un / mx.maximum(ct[:, None], 1e-30)
        b_seq_list.append(b)
    b_seq = mx.stack(b_seq_list, axis=1)
    ev_seq = mx.stack(ev_seq_list, axis=1)

    # Also verify exact gradients flow through parallel_hmm_filter!
    g_T, g_lr = mx.grad(lambda t_in, lr_in: -mx.mean(fbj.parallel_hmm_filter(t_in, lr_in)[1]), argnums=(0, 1))(T_mx, lr_mx)
    mx.eval(b_par, ev_par, b_seq, ev_seq, g_T, g_lr)

    b_diff = float(mx.max(mx.abs(b_par - b_seq)).item())
    ev_diff = float(mx.max(mx.abs(ev_par - ev_seq)).item())
    assert b_diff < 5e-4, f"Parallel HMM belief mismatch vs sequential: {b_diff}"
    assert ev_diff < 2e-3, f"Parallel HMM log-evidence mismatch vs sequential: {ev_diff}"
    assert math.isfinite(float(mx.sum(mx.abs(g_T)).item())) and float(mx.sum(mx.abs(g_T)).item()) > 0.0
    assert math.isfinite(float(mx.sum(mx.abs(g_lr)).item())) and float(mx.sum(mx.abs(g_lr)).item()) > 0.0

    # 2. Grand Unified FactoredAdaptiveBundleJEPA with HIGH-DOF act_dim=14 and K=8 factors!
    B2, L2, K, S2, f, act_dim = 2, 6, 8, 12, 4, 14
    imgs_const = mx.full((B2, L2, 16, 16, 3), 0.37, dtype=mx.float32)
    imgs_var = mx.array(rng.uniform(0.0, 1.0, size=(B2, L2, 16, 16, 3)).astype(np.float32))
    acts_hi = mx.array(rng.uniform(-0.5, 0.5, size=(B2, L2 - 1, act_dim)).astype(np.float32))

    m = fbj.FactoredAdaptiveBundleJEPA(
        obs_dim=0, img_size=16, n_factors=K, n_states=S2, factor_dim=6, tangent_dim=f,
        act_dim=act_dim, n_modes=3, act_rank=8, slot_dim=16, seed=61,
    )

    # Collapse immunity on constant pixels (including learnable kappa_k & Kalman alignment)
    lc, _, cg_c = m.forward_filter(imgs_const, acts_hi, rollout_steps=2, align_weight=0.20)
    mx.eval(lc, cg_c)
    assert abs(float(lc.item())) < 2.5e-3, f"FactoredAdaptiveBundle collapse loss={float(lc.item())}"

    # Default-autonomous O(Kd) SlotCausalGate: zero diagonal, row sums <= 1, starts autonomous (< 0.25)
    cg_np = np.asarray(cg_c)
    assert cg_np.shape == (K, K)
    assert float(np.max(np.abs(np.diag(cg_np)))) < 1e-6, f"Causal graph diagonal non-zero: {np.diag(cg_np)}"
    assert float(np.mean(cg_np.sum(axis=-1))) < 0.25, f"SlotCausalGate not default-autonomous: {cg_np.sum(axis=-1)}"

    # Full forward/backward with streaming log_Z, learnable kappa_k, low-rank high-DOF actions & aleatoric sigma_t
    (lv, ent), grads = nn.value_and_grad(
        m, lambda mod: mod.forward_filter(imgs_var, acts_hi, update_running_log_z=True, rollout_steps=2)[:2]
    )(m)
    kaps = m.kappas()
    mx.eval(lv, ent, grads, kaps)
    assert math.isfinite(float(lv.item()))
    assert float(mx.min(kaps).item()) >= m.kappa_min and float(mx.max(kaps).item()) <= m.kappa_max
    for key in ("u_base", "u_P", "u_Q", "kappa_logit"):
        assert float(mx.sum(mx.abs(grads[key])).item()) > 0.0, f"Zero grad for {key}"
    assert float(mx.sum(mx.abs(grads["causal_gate"]["q_proj"]["weight"])).item()) > 0.0
    assert float(mx.sum(mx.abs(grads["dyn_sigma"]["weight"])).item()) > 0.0
    assert m._has_running_log_z

    # Streaming single-frame log_density_ratios (zero ref_e!)
    lr1, _ = m.per_factor_log_density_ratios(m.encode(imgs_var[:1, :1]), use_running=True)
    mx.eval(lr1)
    assert lr1.shape == (1, 1, K, S2) and math.isfinite(float(mx.sum(mx.abs(lr1)).item()))
    print("[PASS] O(log L) parallel HMM scan (exact parity) & FactoredAdaptiveBundleJEPA (act_dim=14, K=8 slot gate, kappa_k, sigma_t)")


def test_causal_decoupled_encoder_and_zero_align_leak():
    """Verify (1) sg_dyn alignment leaks ZERO gradient into encoder, and (2) Causal-Decoupled IDM+AC-CMI."""
    import adaptive_bundle_jepa as abj
    import visual_sphere_jepa as vsj

    mx.random.seed(61)
    rng = np.random.default_rng(61)
    B, L, H, W, C = 3, 7, 16, 16, 3
    imgs = mx.array(rng.uniform(0.0, 1.0, size=(B, L, H, W, C)).astype(np.float32))
    imgs_const = mx.full((B, L, H, W, C), 0.37, dtype=mx.float32)
    acts = mx.array(rng.uniform(-0.3, 0.3, size=(B, L - 1, 2)).astype(np.float32))

    # 1. Zero encoder gradient leak from align_weight on FiberSBJEPA (no-sphere)!
    fib_ns = vsj.FiberSBJEPA(
        img_size=16, emb_dim=8, fiber_dim=8, act_dim=2, n_states=8, n_basis=4,
        init_identity=True, use_sphere=False, seed=61,
    )
    g0 = nn.value_and_grad(fib_ns, lambda mod: mod.forward_filter(imgs, acts, align_weight=0.0)[0])(fib_ns)[1]
    g1 = nn.value_and_grad(fib_ns, lambda mod: mod.forward_filter(imgs, acts, align_weight=2.0)[0])(fib_ns)[1]
    mx.eval(g0, g1)
    enc_diff = float(mx.max(mx.abs(g1["enc"]["conv1"]["weight"] - g0["enc"]["conv1"]["weight"])).item())
    dyn_diff = float(mx.max(mx.abs(g1["dyn_fc2"]["weight"] - g0["dyn_fc2"]["weight"])).item())
    assert enc_diff < 1e-6, f"align_weight leaked gradient into encoder: max diff={enc_diff}"
    assert dyn_diff > 1e-5, f"align_weight failed to train dynamics: max diff={dyn_diff}"

    # 2. Causal-Decoupled FiberSBJEPA & AdaptiveBundleSBJEPA: AC-CMI collapse immunity + full causal grads!
    for name, mod in [
        ("FiberSBJEPA(causal)", vsj.FiberSBJEPA(img_size=16, emb_dim=8, fiber_dim=8, act_dim=2, n_states=8, n_basis=4, init_identity=True, causal_enc=True, seed=61)),
        ("AdaptiveBundle(causal)", abj.AdaptiveBundleSBJEPA(img_size=16, emb_dim=8, tangent_dim=4, act_dim=2, n_states=8, n_basis=4, causal_enc=True, seed=61)),
    ]:
        # With idm_weight=0, ac_weight=1: collapsed input still has loss == 0.0 (within Metal fp32 tol)!
        lc, _, _ = mod.forward_filter(imgs_const, acts, align_weight=0.2, idm_weight=0.0, ac_weight=1.0)
        # With idm_weight=1, ac_weight=1: all heads (enc, obs_fc, basis_param, idm_fc, midm_fc) get nonzero grads!
        loss_v, grads_v = nn.value_and_grad(
            mod, lambda m: m.forward_filter(imgs, acts, rollout_steps=2, align_weight=0.2, idm_weight=1.0, ac_weight=1.0)[0]
        )(mod)
        mx.eval(lc, loss_v, grads_v, mod._last_sphere_pmi)
        assert abs(float(lc.item())) < 2.5e-3, f"{name} AC-CMI collapse loss={float(lc.item())}"
        assert math.isfinite(float(loss_v.item()))
        assert math.isfinite(float(mod._last_sphere_pmi.item())), f"{name} non-finite _last_sphere_pmi"
        assert float(mx.sum(mx.abs(grads_v["enc"]["conv1"]["weight"])).item()) > 0.0, f"{name} zero enc grad"
        assert float(mx.sum(mx.abs(grads_v["obs_fc2"]["weight"])).item()) > 0.0, f"{name} zero obs_fc grad"
        assert float(mx.sum(mx.abs(grads_v["basis_param"])).item()) > 0.0, f"{name} zero sphere grad"
        assert float(mx.sum(mx.abs(grads_v["idm_fc2"]["weight"])).item()) > 0.0, f"{name} zero idm grad"
        assert float(mx.sum(mx.abs(grads_v["midm_fc2"]["weight"])).item()) > 0.0, f"{name} zero midm grad"
    print("[PASS] Zero align_weight encoder leak & Causal-Decoupled (sg passive + IDM(1+4) + AC-CMI) on Fiber & AdaptiveBundle")


def test_minidoom_env_and_coordconv_bundle():
    """Verify 3D textured MiniDoomEnv (SE(2), 100% Oracle, slammed door) + CoordConv keypoints + act_dim=3 models."""
    import adaptive_bundle_jepa as abj
    import lewm_baseline as lwm
    from minidoom_env import MiniDoomEnv

    mx.random.seed(67)
    env = MiniDoomEnv(img_size=64)
    data = env.collect_episodes(n_episodes=3, ep_len=8, seed=67, slam_north_door=False)
    assert data["imgs"].shape == (3, 8, 64, 64, 3)
    assert data["acts"].shape == (3, 7, 3)
    assert float(data["imgs"].min()) >= 0.0 and float(data["imgs"].max()) <= 1.0
    assert float(data["imgs"].std()) > 0.05, "Rendered 3D Doom frames lack visual contrast"

    # Slammed North door must physically differ visually when looking East down the North passage (y=9.4)!
    p_door = np.array([3.6, 9.4, 0.0], dtype=np.float32)
    f_open = env.render_frame(p_door, slam_north_door=False)
    f_slam = env.render_frame(p_door, slam_north_door=True)
    assert float(np.mean(np.abs(f_open - f_slam))) > 0.02, "Slammed blast door not visible in 3D render"

    # Oracle must achieve 100% on both CrossNav and Slammed BlastDoor!
    base = env.eval_oracle_and_random(n_tasks=6, seed=67)
    assert base["CrossNav"]["Oracle%"] == 100.0, f"MiniDoom CrossNav Oracle failed: {base}"
    assert base["BlastDoor"]["Oracle%"] == 100.0, f"MiniDoom BlastDoor Oracle failed: {base}"

    # CoordConv + 8-keypoint Spatial Soft-Argmax on act_dim=3 AdaptiveBundle & LeWM!
    imgs_mx = mx.array(data["imgs"][:2, :6])
    acts_mx = mx.array(data["acts"][:2, :5])

    bun = abj.AdaptiveBundleSBJEPA(
        img_size=64, emb_dim=16, tangent_dim=6, act_dim=3, n_states=12, n_basis=6,
        enc_hidden=48, causal_enc=True, use_coord_conv=True, seed=67,
    )
    loss_b, grads_b = nn.value_and_grad(
        bun, lambda m: m.forward_filter(imgs_mx, acts_mx, update_running_log_z=True, rollout_steps=2, idm_weight=1.0, ac_weight=1.0)[0]
    )(bun)
    V_se2 = bun.compute_global_goal_value(mx.ones((12,), dtype=mx.float32), gamma=0.94, n_iters=8, act_lim=env.act_lim)
    mx.eval(loss_b, grads_b, V_se2)
    assert math.isfinite(float(loss_b.item()))
    assert float(mx.sum(mx.abs(grads_b["enc"]["kp_conv"]["weight"])).item()) > 0.0, "Zero grad on CoordConv keypoint head"
    assert V_se2.shape == (12,) and math.isfinite(float(mx.sum(V_se2).item()))

    lewm = lwm.LeWorldModel(
        img_size=64, latent_dim=32, act_dim=3, n_layers=1, n_heads=2,
        enc_hidden=48, num_slices=32, use_coord_conv=True,
    )
    loss_l, grads_l = nn.value_and_grad(lewm, lambda m: m.forward_sequence(imgs_mx, acts_mx)[0])(lewm)
    mx.eval(loss_l, grads_l)
    assert math.isfinite(float(loss_l.item()))
    assert float(mx.sum(mx.abs(grads_l["enc"]["kp_conv"]["weight"])).item()) > 0.0, "Zero grad on LeWM CoordConv keypoint head"
    print("[PASS] MiniDoomEnv 3D raycaster (SE(2), 100% Oracle, slammed door) + CoordConv keypoints + act_dim=3 Bundle & LeWM")


def test_rockets_a_b_c_end_to_end():
    """Verify Rocket A (CoordConv Fiber + _last_idm_loss), Rocket B (HighDOF Env + FactoredBundle imagine),
    and Rocket C (stage2_draft.py: 4-bit QuantizedLinear lm_head, top-K+tail KL, SVD-free PR, 3 draft heads, live verify)."""
    import visual_sphere_jepa as vsj
    import factored_bundle_jepa as fbj
    import stage2_draft as s2
    from experiments.factored_bundle_showdown import HighDOFMultiObjectEnv

    mx.random.seed(73)
    rng = np.random.default_rng(73)

    # --- Rocket A: CoordConv FiberSBJEPA + _last_idm_loss exposure
    fib = vsj.FiberSBJEPA(
        img_size=64, emb_dim=16, fiber_dim=16, act_dim=2, n_states=12, n_basis=6,
        enc_hidden=48, init_identity=True, use_sphere=True, causal_enc=True, use_coord_conv=True, seed=73,
    )
    imgs64 = mx.array(rng.uniform(0.0, 1.0, size=(2, 6, 64, 64, 3)).astype(np.float32))
    acts2 = mx.array(rng.uniform(-0.3, 0.3, size=(2, 5, 2)).astype(np.float32))
    loss_a, grads_a = nn.value_and_grad(
        fib, lambda m: m.forward_filter(imgs64, acts2, rollout_steps=2, idm_weight=1.0, ac_weight=1.0, passive_enc_scale=0.15)[0]
    )(fib)
    mx.eval(loss_a, grads_a, fib._last_idm_loss)
    assert math.isfinite(float(loss_a.item()))
    assert float(fib._last_idm_loss.item()) > 0.0, "FiberSBJEPA._last_idm_loss must be positive when idm_weight > 0"
    assert float(mx.sum(mx.abs(grads_a["enc"]["kp_conv"]["weight"])).item()) > 0.0, "Zero grad on Fiber CoordConv kp_conv"

    # --- Rocket B: HighDOFMultiObjectEnv (act_dim=10) + FactoredAdaptiveBundleJEPA(use_coord_conv=True).imagine()
    env_b = HighDOFMultiObjectEnv(img_size=16, act_dim=10, seed=73)
    ep = env_b.collect_episodes(n_ep=3, ep_len=12, seed=73)
    assert ep["imgs"].shape == (3, 12, 16, 16, 3) and ep["acts"].shape == (3, 11, 10)
    fb = fbj.FactoredAdaptiveBundleJEPA(
        obs_dim=0, img_size=16, in_channels=3, n_factors=4, n_states=12, factor_dim=6, tangent_dim=4,
        act_dim=10, n_modes=3, act_rank=6, slot_dim=12, enc_hidden=48, use_coord_conv=True, seed=73,
    )
    _, _, _, b_seq, Z_seq = fb.forward_filter(
        mx.array(ep["imgs"][:2, :8]), mx.array(ep["acts"][:2, :7]),
        update_running_log_z=True, return_states=True,
    )
    b_im, Z_im = fb.imagine(b_seq[:, 3], Z_seq[:, 3], mx.array(ep["acts"][:2, 3:7]))
    feat_im = fb.bundle_features(b_im, Z_im)
    mx.eval(b_im, Z_im, feat_im)
    assert b_im.shape == (2, 4, 4, 12) and Z_im.shape == (2, 4, 4, 12, 4)
    assert feat_im.shape == (2, 4, 4 * (12 + 4))
    assert math.isfinite(float(mx.sum(mx.abs(feat_im)).item()))

    # --- Rocket C: stage2_draft.py harvest, exact top-K+tail KL, SVD-free PR, 3 draft heads + live verify
    mock_m = s2.MockQwen4DraftBackbone(vocab=96, d=64, n_layers=2, seed=73)
    fit_b = s2._make_mock_batches(vocab=96, n_seq=8, seq_len=24, batch_size=4, seed=74)
    val_b = s2._make_mock_batches(vocab=96, n_seq=4, seq_len=24, batch_size=4, seed=75)
    tr_d = s2.harvest_teacher_dataset(mock_m, fit_b, top_k=32, max_chunk_tokens=32)
    va_d = s2.harvest_teacher_dataset(mock_m, val_b, top_k=32, max_chunk_tokens=32)
    assert tr_d["rms_c"].max() / float(np.median(tr_d["rms_c"])) > 20.0, "Massive channels not reflected in rms_c"

    # Exact top-K + tail KL == 0 on teacher's own logits!
    z_self = mock_m.lm_head(mx.array(va_d["h"][:1, :4])).astype(mx.float32)
    kl_self = s2.topk_tail_kl_loss(
        z_self, mx.array(va_d["top_ids"][:1, :4]), mx.array(va_d["top_p"][:1, :4]), mx.array(va_d["p_tail"][:1, :4]),
    )
    mx.eval(kl_self)
    assert float(kl_self.item()) < 1e-5, f"topk_tail_kl_loss self-KL nonzero: {float(kl_self.item())}"

    # SVD-free Participation Ratio matches exact NumPy SVD PR!
    h_norm_sample = tr_d["h"][0] / tr_d["rms_c"][None, :]
    pr_mx = float(s2.participation_ratio(mx.array(h_norm_sample)).item())
    _, pr_np = s2.true_effective_rank_np(h_norm_sample)
    assert abs(pr_mx - pr_np) < 1e-3, f"SVD-free PR mismatch: {pr_mx} vs {pr_np}"

    # All 3 draft heads train through 4-bit QuantizedLinear lm_head and pass open-loop + live verify!
    embed = s2._find_embed_tokens(mock_m)
    for cls, kw in [
        (s2.EagleMLPDraft, {"dim": 64, "bottleneck": 32}),
        (s2.GRULatentDraft, {"dim": 64, "bottleneck": 32}),
        (s2.SphericalBeliefDraft, {"dim": 64, "bottleneck": 32, "n_states": 12}),
    ]:
        dm = cls(**kw, seed=73)
        meta = s2.train_draft_head(dm, mock_m.lm_head, embed, tr_d, k_train=3, steps=4, batch_size=4, seed=73)
        ev = s2.evaluate_speculative_draft(dm, mock_m.lm_head, embed, va_d, meta, k_max=6, n_eval_starts=8, seed=73)
        live = s2.evaluate_live_speculative_verify(mock_m, dm, mock_m.lm_head, embed, va_d, meta, ks=(4,), n_prompts=4, prefix_len=10, seed=73)
        assert 0.0 <= ev["alpha1_sample"] <= 100.0 and ev["erank_pred"] > 1.0
        assert 1.0 <= live["live_tau_k4"] <= 5.0
    print("[PASS] Rockets A (CoordConv Fiber), B (HighDOF FactoredBundle), C (Stage 2 Qwen4 4-bit Draft World Models)")


def test_rocket_fixes_qwen4_capture_and_factor_indep():
    """Verify Step 1-3 fixes: Rocket C (pos2d + batch-variant lm_head_hook zero-matmul capture),
    Rocket B (per-factor act_lin_W/factor_emb, joint_fiber InfoNCE, cross-factor MI+CC penalty),
    and Rocket A (small-init idm_fc2/midm_fc2 bounded step-1 IDM loss)."""
    from types import SimpleNamespace
    import factored_bundle_jepa as fbj
    import probe
    import stage2_draft as s2
    import visual_sphere_jepa as vsj

    mx.random.seed(79)
    rng = np.random.default_rng(79)

    # --- Rocket C (Mock A): inner requires position_ids (B, T) when cache=None, outer forbids skip_logits
    class _StrictPos2DInner(nn.Module):
        def __init__(self, vocab=32, d=32):
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab, d)
            self.layers = [nn.Linear(d, d, bias=False)]
            self.norm = nn.RMSNorm(d)

        def __call__(self, ids, position_ids=None, cache=None):
            if position_ids is None and cache is None:
                raise AttributeError("'NoneType' object has no attribute 'offset'")
            pos_bias = 0.05 * position_ids.astype(mx.float32)[:, :, None] if position_ids is not None else 0.0
            h = self.embed_tokens(ids) + pos_bias
            for blk in self.layers:
                h = h + 0.2 * nn.silu(blk(h))
            return self.norm(h)

    class _StrictPos2DQwen4Mock(nn.Module):
        def __init__(self, vocab=32, d=32):
            super().__init__()
            self.args = SimpleNamespace(model_type="mock_qwen4_strict", hidden_size=d, vocab_size=vocab)
            self.model = _StrictPos2DInner(vocab=vocab, d=d)
            self.lm_head = nn.Linear(d, vocab, bias=False)

        def __call__(self, ids):
            B, T = int(ids.shape[0]), int(ids.shape[1])
            pos = mx.broadcast_to(mx.arange(T, dtype=mx.int32)[None, :], (B, T))
            h = self.model(ids, position_ids=pos)
            return SimpleNamespace(logits=self.lm_head(h))

    mock_a = _StrictPos2DQwen4Mock(vocab=32, d=32)
    fit_a = s2._make_mock_batches(vocab=32, n_seq=8, seq_len=16, batch_size=4, seed=79)
    h_a = s2._extract_pre_head_hidden(mock_a, fit_a[0], verbose=False)
    z_a_from_h = mock_a.lm_head(h_a).astype(mx.float32)
    z_a_ref = probe.raw_logits(mock_a, fit_a[0]).astype(mx.float32)
    mx.eval(h_a, z_a_from_h, z_a_ref)
    assert s2._get_cached_strategy(mock_a) == "inner_pos2d", f"Unexpected strategy: {s2._get_cached_strategy(mock_a)}"
    assert float(mx.max(mx.abs(z_a_from_h - z_a_ref)).item()) < 1e-4
    harv_a = s2.harvest_teacher_dataset(mock_a, fit_a, top_k=16, max_chunk_tokens=32)
    assert harv_a["h"].shape == (8, 16, 32)

    # --- Rocket C (Mock B): inner always crashes, outer adds batch-size-dependent offset,
    #     so lm_head_hook must fire, restore lm_head, and skip lm_head matmul once cached.
    class _CountingHead(nn.Module):
        def __init__(self, d, vocab):
            super().__init__()
            self.proj = nn.Linear(d, vocab, bias=False)
            self.calls = 0

        def __call__(self, x):
            self.calls += 1
            return self.proj(x)

    class _CrashingInner(nn.Module):
        def __init__(self, vocab=32, d=32):
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab, d)
            self.layers = []

        def __call__(self, *args, **kwargs):
            raise AttributeError("'NoneType' object has no attribute 'offset'")

    class _HookOnlyBatchVariantMock(nn.Module):
        def __init__(self, vocab=32, d=32):
            super().__init__()
            self.args = SimpleNamespace(model_type="mock_qwen4_batchvar", hidden_size=d, vocab_size=vocab)
            self.model = _CrashingInner(vocab=vocab, d=d)
            self.norm = nn.RMSNorm(d)
            self.lm_head = _CountingHead(d, vocab)

        def __call__(self, ids):
            B = int(ids.shape[0])
            h = self.norm(self.model.embed_tokens(ids)) + 3.0 * float(B - 1)
            return SimpleNamespace(logits=self.lm_head(h))

    mock_b = _HookOnlyBatchVariantMock(vocab=32, d=32)
    orig_head = mock_b.lm_head
    ids_b4 = fit_a[0]
    assert int(ids_b4.shape[0]) == 4
    h_b1 = s2._extract_pre_head_hidden(mock_b, ids_b4, verbose=False)
    mx.eval(h_b1)
    assert s2._get_cached_strategy(mock_b) == "lm_head_hook", f"Expected lm_head_hook, got {s2._get_cached_strategy(mock_b)}"
    assert mock_b.lm_head is orig_head, "lm_head was not restored after hook capture"

    calls_before = orig_head.calls
    h_b2 = s2._extract_pre_head_hidden(mock_b, ids_b4, verbose=False)
    mx.eval(h_b2)
    assert orig_head.calls == calls_before, f"Cached lm_head_hook still executed lm_head matmul ({orig_head.calls - calls_before} calls)"
    assert mock_b.lm_head is orig_head
    z_b_from_h = orig_head(h_b2).astype(mx.float32)
    z_b_ref = probe.raw_logits(mock_b, ids_b4).astype(mx.float32)
    mx.eval(z_b_from_h, z_b_ref)
    assert float(mx.max(mx.abs(z_b_from_h - z_b_ref)).item()) < 1e-4

    # --- Rocket B: per-factor act_lin_W / factor_emb, joint_fiber, and cross-factor independence
    B2, L2, K, S2, f_dim, act_dim = 3, 8, 4, 12, 4, 10
    imgs_const = mx.full((B2, L2, 16, 16, 3), 0.42, dtype=mx.float32)
    imgs_var = mx.array(rng.uniform(0.0, 1.0, size=(B2, L2, 16, 16, 3)).astype(np.float32))
    acts_hi = mx.array(rng.uniform(-0.4, 0.4, size=(B2, L2 - 1, act_dim)).astype(np.float32))

    fb = fbj.FactoredAdaptiveBundleJEPA(
        obs_dim=0, img_size=16, n_factors=K, n_states=S2, factor_dim=6, tangent_dim=f_dim,
        act_dim=act_dim, use_coord_conv=True, seed=79,
    )
    lc, _, _ = fb.forward_filter(imgs_const, acts_hi, rollout_steps=2, joint_fiber=True, factor_indep_weight=0.5)
    mx.eval(lc, fb._last_factor_mi)
    assert abs(float(lc.item())) < 2.5e-3, f"Collapse loss failed under joint_fiber+factor_indep: {float(lc.item())}"
    assert float(fb._last_factor_mi.item()) < 1e-3, f"Nonzero constant-input factor MI: {float(fb._last_factor_mi.item())}"

    l0, _, _ = fb.forward_filter(imgs_var, acts_hi, rollout_steps=2, joint_fiber=True, factor_indep_weight=0.0)
    (l1, _, _), grads_b = nn.value_and_grad(
        fb, lambda m: m.forward_filter(imgs_var, acts_hi, rollout_steps=2, joint_fiber=True, factor_indep_weight=0.5)
    )(fb)
    mx.eval(l0, l1, grads_b, fb._last_factor_mi)
    assert math.isfinite(float(l1.item()))
    assert float(l1.item()) > float(l0.item()), f"Expected factor_indep penalty > 0: l1={float(l1.item())}, l0={float(l0.item())}"
    for key in ("act_lin_W", "factor_emb", "u_base", "u_P", "u_Q", "kappa_logit"):
        assert float(mx.sum(mx.abs(grads_b[key])).item()) > 0.0, f"Zero grad on Rocket B param {key}"
    assert float(mx.sum(mx.abs(grads_b["dyn_sigma"]["weight"])).item()) > 0.0
    assert float(mx.sum(mx.abs(grads_b["enc"]["conv1"]["weight"])).item()) > 0.0

    # --- Rocket A: small-init IDM heads + enc_bn de-clustering on sparse frames & eval() single-frame check
    fib = vsj.FiberSBJEPA(
        img_size=16, emb_dim=12, fiber_dim=12, act_dim=2, n_states=8, n_basis=4,
        init_identity=True, causal_enc=True, seed=79,
    )
    assert float(mx.max(mx.abs(fib.idm_fc2.weight)).item()) < 0.1
    assert float(mx.max(mx.abs(fib.midm_fc2.weight)).item()) < 0.1
    fib.train()
    small_acts = mx.array(rng.normal(0.0, 0.1, size=(B2, L2 - 1, 2)).astype(np.float32))
    la, _, _ = fib.forward_filter(imgs_var, small_acts, rollout_steps=0, idm_weight=1.0, ac_weight=1.0, passive_enc_scale=0.8)
    mx.eval(la, fib._last_idm_loss)
    assert float(fib._last_idm_loss.item()) < 3.5, f"Unbounded step-1 IDM loss on small actions: {float(fib._last_idm_loss.item())}"

    sparse_np = np.full((B2, L2, 16, 16, 3), 0.97, dtype=np.float32)
    for b_i in range(B2):
        for t_i in range(L2):
            ry = int((b_i * 4 + t_i * 2) % 14)
            rx = int((b_i * 3 + t_i * 3) % 14)
            sparse_np[b_i, t_i, ry : ry + 2, rx : rx + 2] = [0.15, 0.45, 0.90]
    sparse_mx = mx.array(sparse_np)
    e_sparse = fib._encode_causal_raw(sparse_mx)
    mx.eval(e_sparse, fib.parameters())
    e_sp_np = np.asarray(e_sparse).reshape(-1, 12)
    mean_cos_sp = float(np.mean(e_sp_np @ e_sp_np.T))
    assert mean_cos_sp < 0.25, f"enc_bn failed to prevent white-canvas cone collapse: mean_cos={mean_cos_sp}"

    lc_fib, _, _ = fib.forward_filter(imgs_const, small_acts, align_weight=0.2, idm_weight=0.0, ac_weight=1.0)
    mx.eval(lc_fib)
    assert abs(float(lc_fib.item())) < 2.5e-3, f"Fiber collapse immunity broken with enc_bn: {float(lc_fib.item())}"

    fib.eval()
    e_single = fib.encode(sparse_mx[:1, :1])
    mx.eval(e_single)
    assert e_single.shape == (1, 1, 12)
    e_single_np = np.asarray(e_single)
    assert np.all(np.isfinite(e_single_np)), f"Non-finite eval() single-frame encoding: {e_single_np}"
    assert abs(float(np.linalg.norm(e_single_np)) - 1.0) < 1e-4
    print("[PASS] Rocket fixes: Qwen4 pos2d+batch-variant hook capture, FactoredBundle factor_indep+act_lin_W, Fiber enc_bn+small-init IDM")


def test_rocket_v3_mean_center_ac4_probe_and_draft_prefix():
    """Verify v3 fixes across Rockets A, B, and C."""
    from types import SimpleNamespace
    from experiments.factored_bundle_showdown import _fit_ridge_cv, _predict_ridge, _r2_score
    import factored_bundle_jepa as fbj
    import probe
    import stage2_draft as s2
    import visual_sphere_jepa as vsj

    mx.random.seed(83)
    rng = np.random.default_rng(83)

    # --- 1. Rocket A: Mean-Only Centering (no enc_bn) + >100x nuisance suppression preservation + ac4 CMI
    fib = vsj.FiberSBJEPA(
        img_size=16, emb_dim=12, fiber_dim=8, act_dim=2, n_states=16, n_basis=6,
        init_identity=True, causal_enc=True, use_coord_conv=True, seed=83,
    )
    assert not hasattr(fib, "enc_bn"), "enc_bn should be replaced by mean-only running centering"

    # Simulate pre-norm raw channels where causal dims have unit variance and nuisance dims are 100x suppressed
    x_sig = rng.normal(0.0, 1.0, size=(128, 6)).astype(np.float32) + 4.0
    x_nuis = rng.normal(0.0, 0.01, size=(128, 6)).astype(np.float32) + 4.0
    raw_mix = mx.array(np.concatenate([x_sig, x_nuis], axis=1))
    e_mc = vsj._l2_normalize(raw_mix - mx.mean(raw_mix, axis=0, keepdims=True))
    e_bn = vsj._l2_normalize((raw_mix - mx.mean(raw_mix, axis=0, keepdims=True)) / mx.sqrt(mx.var(raw_mix, axis=0, keepdims=True) + 1e-5))
    nuis_e_mc = float(mx.mean(mx.sum(e_mc[:, 6:] ** 2, axis=-1)).item())
    nuis_e_bn = float(mx.mean(mx.sum(e_bn[:, 6:] ** 2, axis=-1)).item())
    assert nuis_e_mc * 100.0 < nuis_e_bn, f"Mean centering must suppress nuisance >100x more than BN: {nuis_e_mc} vs {nuis_e_bn}"

    # White-canvas Push-T-like frames stay well-spread under _encode_causal_raw
    B, L = 3, 8
    sparse_np = np.full((B, L, 16, 16, 3), 0.93, dtype=np.float32)
    for bi in range(B):
        for ti in range(L):
            ry = int((bi * 4 + ti * 2) % 13)
            rx = int((bi * 3 + ti * 3) % 13)
            sparse_np[bi, ti, ry : ry + 3, rx : rx + 3] = [0.24, 0.50, 0.58]
    fib.train()
    e_sp = fib._encode_causal_raw(mx.array(sparse_np))
    mx.eval(e_sp, fib._enc_mean)
    e_sp_np = np.asarray(e_sp).reshape(-1, 12)
    assert float(np.mean(e_sp_np @ e_sp_np.T)) < 0.25

    imgs_const = mx.full((B, L, 16, 16, 3), 0.93, dtype=mx.float32)
    imgs_var = mx.array(rng.uniform(0.0, 1.0, size=(B, L, 16, 16, 3)).astype(np.float32))
    acts = mx.array(rng.uniform(-0.2, 0.2, size=(B, L - 1, 2)).astype(np.float32))
    lc_ac4, _, _ = fib.forward_filter(imgs_const, acts, rollout_steps=2, align_weight=0.25, idm_weight=0.0, ac_weight=1.0, ac4_weight=0.75, passive_enc_scale=0.28)
    lv_ac4, g_ac4 = nn.value_and_grad(
        fib, lambda m: m.forward_filter(imgs_var, acts, rollout_steps=2, align_weight=0.25, idm_weight=0.60, ac_weight=1.0, ac4_weight=0.75, passive_enc_scale=0.28)[0],
    )(fib)
    mx.eval(lc_ac4, lv_ac4, g_ac4, fib._enc_mean)
    assert abs(float(lc_ac4.item())) < 1e-4, f"ac4 collapse immunity broken: {float(lc_ac4.item())}"
    assert float(mx.sum(mx.abs(g_ac4["enc"]["conv1"]["weight"])).item()) > 0.0
    assert float(mx.sum(mx.abs(g_ac4["basis_param"])).item()) > 0.0
    assert float(mx.sum(mx.abs(g_ac4["dyn_fc2"]["weight"])).item()) > 0.0

    fib.eval()
    e_single = fib.encode(mx.array(sparse_np[:1, :1]))
    mx.eval(e_single)
    assert e_single.shape == (1, 1, 12) and np.all(np.isfinite(np.asarray(e_single)))

    # --- 2. Rocket B: exact GEMM collapse immunity (<1e-4) + dead-column ridge stability
    fb = fbj.FactoredAdaptiveBundleJEPA(
        obs_dim=0, img_size=16, n_factors=4, n_states=16, factor_dim=6, tangent_dim=4,
        act_dim=10, n_modes=3, act_rank=8, slot_dim=12, kappa_max=12.0, seed=83,
    )
    acts_b = mx.array(rng.uniform(-0.3, 0.3, size=(B, L - 1, 10)).astype(np.float32))
    lc_fb, _, _ = fb.forward_filter(imgs_const, acts_b, rollout_steps=2, align_weight=0.20, joint_fiber=True, per_factor_weight=0.5, act_sparse_weight=0.0)
    mx.eval(lc_fb)
    assert abs(float(lc_fb.item())) < 1e-4, f"FactoredAdaptiveBundle collapse loss too high: {float(lc_fb.item())}"

    # Dead columns (std ~ 1e-4) in calibration must not blow up extrapolated open-loop predictions
    X_cal_dead = np.zeros((160, 12), dtype=np.float64)
    X_cal_dead[:, :4] = rng.normal(0.0, 0.4, size=(160, 4))
    X_cal_dead[:, 4:] = rng.normal(0.0, 1e-4, size=(160, 8))  # dead columns!
    Y_cal = X_cal_dead[:, :2] * 1.5 + 0.02 * rng.normal(size=(160, 2))
    ridge_p = _fit_ridge_cv(X_cal_dead, Y_cal)
    X_te_extrap = np.zeros((32, 12), dtype=np.float64)
    X_te_extrap[:, :4] = rng.normal(0.0, 0.4, size=(32, 4))
    X_te_extrap[:, 4] = 0.8  # imagined state activates formerly dead simplex column!
    Y_te_true = X_te_extrap[:, :2] * 1.5
    pred_extrap = _predict_ridge(ridge_p, X_te_extrap)
    r2_extrap = _r2_score(Y_te_true, pred_extrap)
    assert r2_extrap > 0.90, f"Dead-column ridge exploded during extrapolation: R2={r2_extrap}"

    # --- 3. Rocket C: exact-B=4 parity probe + EagleAttnDraft / GRU / SB-Draft prefix warmup + skip_logit grads
    class _B1ValidB4BrokenInner(nn.Module):
        def __init__(self, vocab=32, d=32):
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab, d)
            self.layers = []
            self.norm = nn.RMSNorm(d)

        def __call__(self, ids, position_ids=None):
            B_in = int(ids.shape[0])
            h = self.norm(self.embed_tokens(ids))
            # Matches outer model at B=1, but diverges sharply at B>=2!
            return h + (2.5 if B_in > 1 else 0.0)

    class _B4ExactOuter(nn.Module):
        def __init__(self, vocab=32, d=32):
            super().__init__()
            self.args = SimpleNamespace(model_type="mock_b4_var", hidden_size=d, vocab_size=vocab)
            self.model = _B1ValidB4BrokenInner(vocab=vocab, d=d)
            self.lm_head = nn.Linear(d, vocab, bias=False)

        def __call__(self, ids):
            h = self.model.norm(self.model.embed_tokens(ids))
            return SimpleNamespace(logits=self.lm_head(h))

    b4_mock = _B4ExactOuter()
    ids_4 = s2._make_mock_batches(vocab=32, n_seq=4, seq_len=16, batch_size=4, seed=83)[0]
    h_4 = s2._extract_pre_head_hidden(b4_mock, ids_4, verbose=False)
    mx.eval(h_4)
    assert s2._get_cached_strategy(b4_mock) == "lm_head_hook", f"Expected B=4 parity check to reject inner_pos2d and select lm_head_hook, got {s2._get_cached_strategy(b4_mock)}"

    mock_m = s2.MockQwen4DraftBackbone(vocab=64, d=64, n_layers=2, seed=83)
    fit_b = s2._make_mock_batches(vocab=64, n_seq=8, seq_len=24, batch_size=4, seed=84)
    val_b = s2._make_mock_batches(vocab=64, n_seq=8, seq_len=24, batch_size=4, seed=85)
    tr_d = s2.harvest_teacher_dataset(mock_m, fit_b, top_k=24, max_chunk_tokens=32)
    va_d = s2.harvest_teacher_dataset(mock_m, val_b, top_k=24, max_chunk_tokens=32)
    embed = s2._find_embed_tokens(mock_m)

    for cls, kw in [
        (s2.EagleAttnDraft, {"dim": 64, "bottleneck": 32}),
        (s2.GRULatentDraft, {"dim": 64, "bottleneck": 32}),
        (s2.SphericalBeliefDraft, {"dim": 64, "bottleneck": 32, "n_states": 12}),
    ]:
        dm = cls(**kw, seed=83)
        # Verify init_from_prefix & skip_logit gradient flow
        h_pre = mx.ones((2, 6, 64), dtype=mx.float32) * 0.2
        e_pre = mx.ones((2, 6, 64), dtype=mx.float32) * 0.2
        h_cur = mx.ones((2, 64), dtype=mx.float32) * 0.2
        e_cur = mx.ones((2, 64), dtype=mx.float32) * 0.2
        g_dm = nn.value_and_grad(
            dm,
            lambda m: mx.mean(m.step(h_cur, e_cur, m.init_from_prefix(h_pre, e_pre))[0] ** 2),
        )(dm)[1]
        mx.eval(g_dm)
        assert float(mx.sum(mx.abs(g_dm["skip_logit"])).item()) > 0.0, f"{cls.__name__} skip_logit received zero grad"

        meta = s2.train_draft_head(dm, mock_m.lm_head, embed, tr_d, k_train=3, steps=4, batch_size=4, seed=83, prefix_len=8)
        ev = s2.evaluate_speculative_draft(dm, mock_m.lm_head, embed, va_d, meta, k_max=6, n_eval_starts=8, seed=83, prefix_len=8)
        live = s2.evaluate_live_speculative_verify(mock_m, dm, mock_m.lm_head, embed, va_d, meta, ks=(4,), n_prompts=6, prefix_len=10, verify_batch_size=4, seed=83)
        assert "draft_only_ms" in ev and ev["draft_only_ms"] > 0.0
        assert "speedup_shortlist16k_sample" in ev["spec"]["k=4"]
        assert 1.0 <= live["live_tau_k4"] <= 5.0

    print("[PASS] Rocket v3 fixes: Fiber mean-center+ac4, FactoredBundle GEMM-collapse+ridge, Draft prefix+EagleAttn+skip_logit+B4 parity")


if __name__ == "__main__":
    test_exact_topk_tail_kl()
    test_supply_guard_frozen_rms_and_hinge()
    test_spherical_vs_softmax_latent_credit_ratio()
    test_gate_revival_and_consolidation_ab()
    test_sphere_cscg_mechanics()
    test_sbg_jepa_non_collapse_and_parity()
    test_sbg_continuous_planner()
    test_factored_sbg_distributive_law_and_grads()
    test_visual_sbg_jepa_pixels_and_grads()
    test_open_loop_rollout_training_fsb_and_gru()
    test_continuous_action_visual_sbg_jepa()
    test_visual_factored_and_cont_factored_sbg_jepa()
    test_fiber_sbg_jepa_collapse_and_grads()
    test_lewm_sigreg_and_64x64_envs()
    test_adaptive_bundle_parallel_transport_adapt_and_bellman()
    test_parallel_hmm_scan_and_factored_adaptive_bundle()
    test_causal_decoupled_encoder_and_zero_align_leak()
    test_minidoom_env_and_coordconv_bundle()
    test_rockets_a_b_c_end_to_end()
    test_rocket_fixes_qwen4_capture_and_factor_indep()
    test_rocket_v3_mean_center_ac4_probe_and_draft_prefix()
    print("\nALL SPHERE & JEPA TESTS PASSED")
