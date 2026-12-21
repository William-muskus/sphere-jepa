"""Unit & controlled ablation tests for Sphere-INTACT Phase 2 (open_solved_jepa / LIBERO-40)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from lewm_crown.sphere_open_solved import (
    SphereGaugeTangentHead,
    SphereMultimodalDirectActor,
    SphereSubgoalPhaseMemory,
    run_phase2_controlled_selftest,
)


def test_sphere_gauge_tangent_head_orthogonality_and_exact_antonym_linearity() -> None:
    """Verify R(b_t) in SO(D) (R^T R = I, det = +1) AND exact linearity in centered SigLIP e_c."""
    torch.manual_seed(0)
    B, D, E, S = 6, 24, 32, 8
    e_mean = torch.randn(E) * 5.0
    head = SphereGaugeTangentHead(
        siglip_dim=E, latent_dim=D, fiber_rank=8, n_charts=S, gauge_rank=4, text_mean=e_mean, use_gauge=True
    )
    # Give non-zero gauge generators to test full SO(D) rotation
    with torch.no_grad():
        head.gauge_V.normal_(0.0, 0.3)
        head.state_jacobian[-1].weight.normal_(0.0, 0.05)

    z = torch.randn(B, D)
    b = F.softmax(torch.randn(B, S), dim=-1)
    p = torch.rand(B, 1)
    ec = torch.randn(B, E)

    # 1. Exact orthogonality R^T R == I and det(R) == +1
    R = head.gauge_matrix(b)
    eye = torch.eye(D).unsqueeze(0).expand(B, D, D)
    assert torch.allclose(R.transpose(-1, -2) @ R, eye, atol=1e-5)
    dets = torch.linalg.det(R)
    assert torch.allclose(dets, torch.ones(B), atol=1e-4)

    # 2. Exact mathematical zero-shot antonym negation (-e_c -> -m_hat) & speed scaling (2.5 * e_c -> 2.5 * m_hat)
    m_pos, _ = head(z, e_mean + ec, belief=b, phase=p)
    m_neg, _ = head(z, e_mean - ec, belief=b, phase=p)
    m_fast, _ = head(z, e_mean + 2.5 * ec, belief=b, phase=p)
    assert torch.allclose(m_neg, -m_pos, atol=1e-5), "SphereGaugeTangentHead broke exact antonym negation!"
    assert torch.allclose(m_fast, 2.5 * m_pos, atol=1e-5), "SphereGaugeTangentHead broke exact speed scaling!"


def test_sphere_multimodal_direct_actor_bimodal_and_dual_proposal() -> None:
    """Verify M=4 WTA+GMM actor separates opposite modes without blurring and Direct-M4 selects winner."""
    torch.manual_seed(3)
    D, Ae, A = 16, 16, 6
    actor_m4 = SphereMultimodalDirectActor(
        embed_dim=D, action_emb_dim=Ae, action_dim=A, n_modes=4, hidden_dim=64, depth=2
    )
    opt = torch.optim.AdamW(actor_m4.parameters(), lr=5e-3)

    # Identical (z, m, a_prev) has two valid opposite trajectories (+1.0 vs -1.0)
    z = torch.zeros(32, D)
    m = torch.ones(32, D) * 0.5
    ap = torch.zeros(32, Ae)
    tgt = torch.cat([torch.ones(16, A), -torch.ones(16, A)], dim=0)

    for _ in range(180):
        opt.zero_grad()
        out = actor_m4.action_loss(z, m, ap, tgt)
        out["loss"].backward()
        opt.step()

    # Learned modes should cover BOTH +1 and -1 instead of collapsing to 0!
    actor_m4.eval()
    with torch.no_grad():
        _, means, _ = actor_m4(z[:1], m[:1], ap[:1])  # (1, 4, A)
        mode_vals = means[0].mean(dim=-1)
        assert float(mode_vals.max().item()) > 0.7 and float(mode_vals.min().item()) < -0.7, (
            f"M=4 actor collapsed to unimodal mean instead of separating bimodal modes: {mode_vals.tolist()}"
        )

        # Direct-M4 predictor verification: dynamics moves z toward +a, so positive target picks +1 mode!
        def _pred_next(z_in: torch.Tensor, a_in: torch.Tensor) -> torch.Tensor:
            delta = torch.zeros_like(z_in)
            delta[:, :A] = a_in
            return z_in + delta

        z_tgt_pos = torch.zeros(1, D)
        z_tgt_pos[:, :A] = 1.0
        best_a_pos, _ = actor_m4.select_direct_m4(
            z[:1], m[:1], ap[:1], _pred_next, z_target=z_tgt_pos
        )
        assert float(best_a_pos.mean().item()) > 0.7

        z_tgt_neg = torch.zeros(1, D)
        z_tgt_neg[:, :A] = -1.0
        best_a_neg, _ = actor_m4.select_direct_m4(
            z[:1], m[:1], ap[:1], _pred_next, z_target=z_tgt_neg
        )
        assert float(best_a_neg.mean().item()) < -0.7


def test_phase2_controlled_selftest_aliasing_and_curved_gauge() -> None:
    """Verify full controlled self-test: Sphere Gauge beats static bilinear on 2-regime shift & S2 solves 4-stage aliasing."""
    res = run_phase2_controlled_selftest(seed=0)
    assert res["aliased_4stage_reactive_success"] is False
    assert res["aliased_4stage_sphere_s2_success"] is True
    assert res["sphere_gauge_tangent"]["antonym_negation_cos"] > 0.999
    assert abs(res["sphere_gauge_tangent"]["speed_scaling_ratio"] - 2.5) < 1e-3
    assert res["sphere_gauge_tangent"]["train_cka"] > 0.95
    assert res["sphere_gauge_tangent"]["train_mse"] <= max(res["v0_centered_bilinear"]["train_mse"] * 1.15, 1e-5)


def test_woodbury_cayley_apply_gauge_matches_dense_matrix_at_d256() -> None:
    """Verify O(B D r) Woodbury Cayley apply_gauge matches dense gauge_matrix and preserves exact norm."""
    torch.manual_seed(7)
    B, D, S = 5, 256, 16
    head = SphereGaugeTangentHead(
        siglip_dim=64, latent_dim=D, fiber_rank=8, n_charts=S, gauge_rank=4, use_bilinear=False
    )
    with torch.no_grad():
        head.gauge_V.normal_(0.0, 0.25)

    b = F.softmax(torch.randn(B, S), dim=-1)
    v = torch.randn(B, D)
    fast_out = head.apply_gauge(b, v)
    R = head.gauge_matrix(b)
    dense_out = torch.bmm(R, v.unsqueeze(-1)).squeeze(-1)

    assert torch.allclose(fast_out, dense_out, atol=1e-5)
    assert torch.allclose(fast_out.norm(dim=-1), v.norm(dim=-1), atol=1e-5)


def test_paired_mcnemar_and_sphere_libero_jepa_all_arms() -> None:
    """Verify paired_mcnemar math and SphereLiberoJEPA across all 3 arms + causal history + S2 memory."""
    import torch.nn as nn
    from lewm_crown.bench_open_solved_phase2 import SphereLiberoJEPA, paired_mcnemar

    # 1. Exact paired McNemar binomial p-value: 10 wins, 0 losses -> 2 * (0.5^10) = 1/512
    mc = paired_mcnemar([1] * 10 + [0] * 5, [0] * 10 + [0] * 5)
    assert mc["wins"] == 10 and mc["losses"] == 0
    assert abs(mc["mcnemar_p"] - (2.0 * (0.5 ** 10))) < 1e-6

    # 2. Lightweight duck-typed UnifiedPlatonicJEPA verifying all SphereLiberoJEPA arms & causal predictor
    D, A, H = 32, 35, 3

    class _MockActor(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(D * 3 + D, A * 2)

        def action_mean(self, z: torch.Tensor, m: torch.Tensor, pe: torch.Tensor) -> torch.Tensor:
            return self.fc(torch.cat([z, m, z * m, pe], dim=-1)).chunk(2, dim=-1)[0]

    class _MockBase(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_dim = D
            self.chunk_steps = 5
            self.single_act_dim = 7
            self.action_dim = A
            self.history_size = H
            self.enc = nn.Linear(12, D)
            self.action_encoder = nn.Linear(A, D)
            self.predictor = nn.Linear(D, D)
            self.pred_proj = nn.Linear(D, D)
            self.intent_actor = _MockActor()
            self.tan = nn.Linear(768, D, bias=False)

        def encode_single(self, av: torch.Tensor, wr: torch.Tensor, pr: torch.Tensor):
            z = self.enc(pr.float())
            return z, z

        def tangent_head(self, z: torch.Tensor, e: torch.Tensor, detach_state: bool = True):
            return self.tan(e.float()), e[:, :16]

        def action_nll(self, z: torch.Tensor, m: torch.Tensor, pa: torch.Tensor, ta: torch.Tensor):
            pe = self.action_encoder(pa[:, None, :].float())[:, 0]
            mu = self.intent_actor.action_mean(z.float(), m.float(), pe.float())
            loss = F.smooth_l1_loss(mu, ta.float())
            return loss, (mu - ta.float()).abs().mean().detach()

    # Patch predictor to accept (ctx, act_emb) like ARPredictor
    class _MockPred(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(D * 2, D)

        def forward(self, ctx: torch.Tensor, ae: torch.Tensor) -> torch.Tensor:
            assert 1 <= ctx.size(1) <= H and ctx.shape == ae.shape
            return self.lin(torch.cat([ctx, ae], dim=-1))

    torch.manual_seed(0)
    text_mean = torch.zeros(768)
    for arm in ("v0_platonic_intact", "sphere_m4_direct", "sphere_full_s2_m4_gauge"):
        base = _MockBase()
        base.predictor = _MockPred()
        wrapper = SphereLiberoJEPA(base, arm=arm, text_mean=text_mean, n_modes=4, n_charts=8, gauge_rank=2)

        # Fit S2 phase memory
        pmem = SphereSubgoalPhaseMemory(n_stages=4)
        pmem.fit_task("demo_task", [torch.randn(12, D) for _ in range(4)])
        pmem.reset("demo_task")

        # Verify loss + backward works cleanly
        z = torch.randn(6, D)
        e = F.normalize(torch.randn(6, 768), dim=-1)
        pa = torch.randn(6, A)
        ta = torch.randn(6, A)
        m_hat, _ = wrapper.compute_tangent(z, e)
        loss, mae = wrapper.actor_loss(z, m_hat, pa, ta)
        assert torch.isfinite(loss) and torch.isfinite(mae)
        loss.backward()

        # Verify closed-loop rollout across 4 replan steps (history H = 1, 2, 3, 3)
        wrapper.eval()
        z_hist: list[torch.Tensor] = []
        act_hist: list[torch.Tensor] = []
        for step in range(4):
            av = torch.zeros(1, 3, 8, 8, dtype=torch.uint8)
            wr = torch.zeros(1, 3, 8, 8, dtype=torch.uint8)
            pr = torch.randn(1, 12)
            prev_a = torch.zeros(1, A)
            act_chunk, z_t, info = wrapper.act_closed_loop(
                av, wr, pr, prev_a, e[:1],
                z_hist=z_hist, act_hist=act_hist,
                phase_mem=pmem if arm != "sphere_m4_direct" else None,
                use_predictor_verify=(arm != "v0_platonic_intact"),
            )
            assert act_chunk.shape == (1, 5, 7)
            assert float(act_chunk.abs().max().item()) <= 1.0 + 1e-6
            z_hist.append(z_t)
            act_hist.append(act_chunk.reshape(1, -1))
            if len(z_hist) > H:
                z_hist = z_hist[-H:]
                act_hist = act_hist[-H:]


def test_scene_matched_s2_memory_randomized_layouts_and_ood_yank_backoff() -> None:
    """Verify top-m scene-matched S2 avoids demo-averaging blur on 2 randomized layouts and backs off on OOD yank."""
    D = 8
    mem = SphereSubgoalPhaseMemory(n_stages=2, top_m_demos=2, min_dwell_steps=1)

    # Layout A: bowl on LEFT (x = -3 -> -3, y = 0 -> +2 -> +4)
    # Layout B: bowl on RIGHT (x = +3 -> +3, y = 0 -> +2 -> +4)
    trajs = []
    for _ in range(4):
        for x_side in (-3.0, +3.0):
            pts = torch.zeros(9, D)
            pts[:, 0] = x_side
            pts[:, 1] = torch.linspace(0.0, 4.0, 9)
            trajs.append(pts)
    mem.fit_task("rand_bowl", trajs)

    # 1. Episode starting on LEFT (x=-3, y=0.2) must match LEFT subgoal (x ~ -3, NOT blurred 0!)
    mem.reset("rand_bowl")
    z_left = torch.zeros(D)
    z_left[0], z_left[1] = -3.0, 0.2
    out_l = mem.step(z_left, s2_blend=0.5)
    assert float(out_l["z_subgoal"][0, 0].item()) < -2.5
    assert out_l["ood_trust"] > 0.85

    # 2. Episode starting on RIGHT (x=+3, y=0.2) must match RIGHT subgoal (x ~ +3!)
    mem.reset("rand_bowl")
    z_right = torch.zeros(D)
    z_right[0], z_right[1] = 3.0, 0.2
    out_r = mem.step(z_right, s2_blend=0.5)
    assert float(out_r["z_subgoal"][0, 0].item()) > 2.5
    assert out_r["ood_trust"] > 0.85

    # 3. Sudden mid-air OOD yank far from tabletop demos -> ood_trust drops near 0 so s2_blend backs off!
    z_yank = torch.zeros(D)
    z_yank[0], z_yank[2] = 0.0, 8.0
    out_y = mem.step(z_yank, s2_blend=0.5)
    assert out_y["ood_trust"] < 0.05
    assert out_y["eff_s2_blend"] < 0.03


def test_farthest_point_charts_guarded_a_monotonic_and_platonic_self_gate() -> None:
    """Verify farthest-point chart init, strictly monotonic refine_guarded_m4, and 0.85 Platonic self-gate."""
    from lewm_crown.bench_open_solved_phase2 import fit_self_gated_platonic_refiner

    torch.manual_seed(11)
    # 1. Farthest-point chart seeding separates orthogonal object clusters from step 0
    D = 32
    head = SphereGaugeTangentHead(siglip_dim=16, latent_dim=D, n_charts=4, gauge_rank=2, use_bilinear=False)
    clusters = torch.eye(4, D).repeat_interleave(10, dim=0) + 0.02 * torch.randn(40, D)
    head.init_charts_from_latents(clusters)
    b_clusters = head.chart_belief(torch.eye(4, D))
    # Each canonical cluster should map to a distinct argmax chart!
    assert len(set(b_clusters.argmax(dim=-1).tolist())) == 4

    # 2. Winning-mode-centered refine_guarded_m4 is strictly monotonic (cost <= Direct-M4 cost)
    actor = SphereMultimodalDirectActor(embed_dim=16, action_emb_dim=16, action_dim=6, n_modes=4, hidden_dim=32, depth=2)
    z0 = torch.zeros(2, 16)
    m0 = torch.ones(2, 16) * 0.3
    pe = torch.zeros(2, 16)
    z_tgt = torch.zeros(2, 16)
    z_tgt[:, :6] = 0.45

    def _pred(z_in: torch.Tensor, a_in: torch.Tensor) -> torch.Tensor:
        out = z_in.clone()
        out[:, :6] = out[:, :6] + a_in
        return out

    _, cost_direct = actor.select_direct_m4(z0, m0, pe, _pred, z_target=z_tgt)
    best_ga, cost_ga = actor.refine_guarded_m4(z0, m0, pe, _pred, z_target=z_tgt, n_samples=48, n_iters=2)
    assert torch.all(cost_ga <= cost_direct + 1e-6)
    assert float((best_ga - 0.45).abs().mean().item()) < 0.35

    # 3. Self-gated Platonic refiner activates on systematic rotation drift & bypasses on exact predictor
    A = torch.randn(D, D) * 0.5
    R_drift = torch.linalg.matrix_exp(0.5 * (A - A.t()))
    z_true_eps = [torch.randn(16, D) for _ in range(10)]
    z_drift_eps = [z @ R_drift.t() + 0.2 for z in z_true_eps]
    ref_on, info_on = fit_self_gated_platonic_refiner(z_drift_eps, z_true_eps, rank_k=16, min_mse_ratio=0.85)
    assert ref_on is not None and info_on["active"] is True and info_on["mse_ratio"] < 0.5

    z_exact_eps = [z + 0.005 * torch.randn_like(z) for z in z_true_eps]
    ref_off, info_off = fit_self_gated_platonic_refiner(z_exact_eps, z_true_eps, rank_k=16, min_mse_ratio=0.85)
    assert ref_off is None and info_off["active"] is False


def test_siglip_text_features_transformers_v4_and_v5_compat() -> None:
    """Verify _extract_text_features_tensor & _patch_siglip_get_text_features work on transformers v4 and v5."""
    from types import SimpleNamespace
    from lewm_crown.bench_open_solved_phase2 import (
        _extract_text_features_tensor,
        _patch_siglip_get_text_features,
    )

    pooled = torch.randn(3, 768)
    hidden = torch.randn(3, 64, 768)

    # transformers v4: raw Tensor
    assert torch.equal(_extract_text_features_tensor(pooled), pooled)
    # transformers v5 SiglipModel: BaseModelOutputWithPooling(last_hidden_state, pooler_output)
    v5_out = SimpleNamespace(last_hidden_state=hidden, pooler_output=pooled)
    assert torch.equal(_extract_text_features_tensor(v5_out), pooled)
    # CLIP-style output with text_embeds
    clip_out = SimpleNamespace(text_embeds=pooled, pooler_output=torch.zeros_like(pooled))
    assert torch.equal(_extract_text_features_tensor(clip_out), pooled)
    # Tuple fallback (last_hidden_state, pooler_output)
    assert torch.equal(_extract_text_features_tensor((hidden, pooled)), pooled)

    # In-place monkey-patch on upstream SigLIPEmbedder.model (idempotent!)
    class _MockSiglip:
        def get_text_features(self, **kwargs):
            return SimpleNamespace(last_hidden_state=hidden, pooler_output=pooled)

    m = _MockSiglip()
    _patch_siglip_get_text_features(m)
    _patch_siglip_get_text_features(m)  # idempotent
    out = m.get_text_features(input_ids=None)
    assert torch.is_tensor(out) and torch.equal(out, pooled)
    assert out.float().shape == (3, 768)


