"""Controlled ablation tests for Centered Bilinear Tangent Language Bridge & S2 Multi-Subgoal Sequencer."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from lewm_crown.swm_sphere_intact import CausalMultimodalActor
from lewm_crown.tangent_language_bridge import (
    CenteredTangentAlignHead,
    LanguageConditionedActorBridge,
    SphereSubgoalLanguageSequencer,
    run_language_bridge_ablation_suite,
)


def test_zero_shot_emergent_antonym_reversal_and_centering_ablation():
    """Verify corpus-centered tangent heads emerge zero-shot antonym reversal across 6 controlled arms.

    Simulates frozen SigLIP text geometry where opposite verbs ("open box" vs "close box") share
    >94% static noun energy (raw cosine > +0.94). Trains on 3 axes + ONLY the positive half of
    axis 3 ("open"), holding out unseen "close" strictly for zero-shot reversal testing.

    Single-factor centering ablations verified in the realistic few-shot regime (7 paired anchors):
      - ``procrustes_fewshot`` (centered) vs ``procrustes_uncentered`` (uncentered 1-SVD)
      - ``centered_bilinear_tangent`` (centered) vs ``raw_uncentered_tangent`` (uncentered)
      - ``centered_bilinear_tangent`` vs ``static_frame_align`` (static goal negative control)
    """
    torch.manual_seed(5)
    E_dim, D = 24, 16
    # Dominant shared static noun vector (causes raw antonym cosine > +0.94!)
    noun = F.normalize(torch.randn(E_dim), dim=0) * 6.0
    # 4 orthogonal semantic verb axes in text space & 4 physical displacement axes in latent space
    Q_text, _ = torch.linalg.qr(torch.randn(E_dim, 4))
    Q_lat, _ = torch.linalg.qr(torch.randn(D, 4))
    # Make noun orthogonal to the 4 verb axes so centering isolates pure verb geometry cleanly
    Q_text = Q_text - (Q_text * noun[:, None]).sum(dim=0, keepdim=True) * noun[:, None] / noun.square().sum()
    Q_text, _ = torch.linalg.qr(Q_text)

    # Pairs 0, 1, 2 have BOTH directions in training; Pair 3 ("open" / "close") trains ONLY on +3 ("open")!
    e_open = noun + 1.0 * Q_text[:, 3]
    e_close = noun - 1.0 * Q_text[:, 3]
    raw_antonym_cos = float(F.cosine_similarity(e_open[None], e_close[None]).item())
    assert raw_antonym_cos > 0.94, f"Expected SigLIP-like noun dominance >0.94, got {raw_antonym_cos}"

    # Build 7-anchor few-shot training set (1 anchor per training command) & held-out test split
    z0_few, z1_few, e_few = [], [], []
    z0_te, z1_te, e_te = [], [], []
    for ax in (0, 1, 2):
        for sign in (+1.0, -1.0):
            z0 = torch.randn(1, D) * 0.5
            z0_few.append(z0)
            z1_few.append(z0 + sign * Q_lat[:, ax])
            e_few.append((noun + sign * Q_text[:, ax])[None])

            zt = torch.randn(8, D) * 0.5
            z0_te.append(zt)
            z1_te.append(zt + (sign * Q_lat[:, ax])[None].expand(8, -1))
            e_te.append((noun + sign * Q_text[:, ax])[None].expand(8, -1))
    # Only +1 ("open") on axis 3 — "close" (-1) is 100% UNSEEN!
    z0_op = torch.randn(1, D) * 0.5
    z0_few.append(z0_op)
    z1_few.append(z0_op + Q_lat[:, 3])
    e_few.append(e_open[None])

    Z0_few, Z1_few, E_few = torch.cat(z0_few), torch.cat(z1_few), torch.cat(e_few)
    Z0_te, Z1_te, E_te = torch.cat(z0_te), torch.cat(z1_te), torch.cat(e_te)

    # 1. Full 6-arm single-factor ablation suite in the 7-anchor few-shot regime
    res_few = run_language_bridge_ablation_suite(
        Z0_few,
        Z1_few,
        E_few,
        Z0_te,
        Z1_te,
        E_te,
        antonym_pair=(e_open, e_close, -Q_lat[:, 3]),
        sem_rank=4,
        hidden_dim=48,
        steps=250,
        batch_size=64,
        lr=5e-3,
        seed=5,
    )
    # Centered 1-SVD Procrustes reverses unseen antonym cleanly while uncentered Procrustes fails!
    assert res_few["procrustes_fewshot"]["antonym_cos_true"] > 0.80, f"Centered Procrustes failed: {res_few}"
    assert res_few["procrustes_fewshot"]["antonym_cos_pos_neg"] < -0.80
    assert (
        res_few["procrustes_fewshot"]["antonym_cos_true"]
        > res_few["procrustes_uncentered"]["antonym_cos_true"] + 0.50
    ), f"Centered Procrustes must crush uncentered Procrustes: {res_few}"

    # Centered Linear & Centered 1-SVD Procrustes dominate few-shot (7 anchors) over static & uncentered!
    assert res_few["centered_linear_tangent"]["antonym_cos_true"] > 0.90
    assert (
        res_few["centered_linear_tangent"]["antonym_cos_true"]
        > res_few["static_frame_align"]["antonym_cos_true"] + 0.50
    )

    # Centered Bilinear reverses unseen antonym while Raw Uncentered & Static collapse!
    assert res_few["centered_bilinear_tangent"]["antonym_cos_pos_neg"] < -0.90
    assert (
        res_few["centered_bilinear_tangent"]["antonym_cos_true"]
        > res_few["raw_uncentered_tangent"]["antonym_cos_true"] + 0.50
    ), f"Centered bilinear must crush raw uncentered in few-shot regime: {res_few}"
    assert (
        res_few["centered_bilinear_tangent"]["test_cos"]
        > res_few["static_frame_align"]["test_cos"] + 0.50
    )

    # 2. Abundant-data regime (N=224): centered bilinear achieves near-exact zero-shot reversal (>0.90)
    Z0_big = Z0_few.repeat(32, 1) + 0.3 * torch.randn(7 * 32, D)
    Z1_big = Z0_big + (Z1_few - Z0_few).repeat(32, 1)
    E_big = E_few.repeat(32, 1)
    bilin = CenteredTangentAlignHead(E_dim, D, mode="centered_bilinear_tangent", sem_rank=8, hidden_dim=48, seed=5)
    bilin.fit_supervised(Z0_big, Z1_big, E_big, steps=300, batch_size=64, lr=5e-3, seed=5)
    m_open = bilin.predict_tangent(Z0_te[:16], e_open[None].expand(16, -1))
    m_close = bilin.predict_tangent(Z0_te[:16], e_close[None].expand(16, -1))
    cos_close_bilin = float(F.cosine_similarity(m_close, (-Q_lat[:, 3])[None].expand(16, -1), dim=-1).mean().item())
    cos_rev_bilin = float(F.cosine_similarity(m_open, m_close, dim=-1).mean().item())
    assert cos_close_bilin > 0.85, f"Expected near-exact reversal on abundant data, got {cos_close_bilin}"
    assert cos_rev_bilin < -0.85, f"Expected opposite open/close tangents, got {cos_rev_bilin}"

    stat_big = CenteredTangentAlignHead(E_dim, D, mode="static_frame_align", sem_rank=8, hidden_dim=48, seed=5)
    stat_big.fit_supervised(Z0_big, Z1_big, E_big, steps=250, batch_size=64, lr=5e-3, seed=5)
    m_close_stat = stat_big.predict_tangent(Z0_te[:16], e_close[None].expand(16, -1))
    cos_close_stat = float(F.cosine_similarity(m_close_stat, (-Q_lat[:, 3])[None].expand(16, -1), dim=-1).mean().item())
    assert cos_close_bilin > cos_close_stat + 0.50




def test_bilinear_head_beats_global_linear_on_state_conditioned_manipulation():
    """When the same command requires opposite motions from left vs right state, bilinear crushes linear."""
    torch.manual_seed(17)
    E_dim, D = 12, 8
    N = 240
    # Command u = "move to center": from z[0] < 0 -> dz[0] = +1; from z[0] > 0 -> dz[0] = -1!
    e_center = F.one_hot(torch.tensor(0), E_dim).float()
    e_away = F.one_hot(torch.tensor(1), E_dim).float()

    z0 = torch.randn(N, D)
    z0[: N // 2, 0] = -1.5 - 0.2 * torch.rand(N // 2)
    z0[N // 2 :, 0] = +1.5 + 0.2 * torch.rand(N - N // 2)
    is_center = (torch.arange(N) % 2 == 0)
    E = torch.where(is_center[:, None], e_center[None], e_away[None])

    dz = torch.zeros(N, D)
    sign_to_center = -torch.sign(z0[:, 0])
    dz[:, 0] = torch.where(is_center, sign_to_center, -sign_to_center)
    z1 = z0 + dz

    lin = CenteredTangentAlignHead(E_dim, D, mode="centered_linear_tangent", sem_rank=4, hidden_dim=32, seed=17)
    bilin = CenteredTangentAlignHead(E_dim, D, mode="centered_bilinear_tangent", sem_rank=4, hidden_dim=48, seed=17)
    lin.fit_supervised(z0, z1, E, steps=250, batch_size=64, lr=5e-3, seed=17)
    bilin.fit_supervised(z0, z1, E, steps=250, batch_size=64, lr=5e-3, seed=17)

    cos_lin = float(F.cosine_similarity(lin.predict_tangent(z0, E), dz, dim=-1).mean().item())
    cos_bilin = float(F.cosine_similarity(bilin.predict_tangent(z0, E), dz, dim=-1).mean().item())
    assert cos_bilin > 0.90, f"Bilinear head must master state-conditioned tangent, got {cos_bilin}"
    assert cos_lin < 0.25, f"State-independent linear head cannot flip sign by state, got {cos_lin}"
    assert cos_bilin > cos_lin + 0.65


def test_sphere_subgoal_sequencer_solves_non_markov_two_subgoal_aliasing_and_plugs_into_actor():
    """Verify System 2 SphereSubgoalLanguageSequencer solves 2-subgoal round-trip (100% vs 0% reactive)
    and plugs directly into Sphere-INTACT's CausalMultimodalActor with zero retraining."""
    torch.manual_seed(23)
    E_dim, D, A, Ae = 8, 8, 4, 8

    # Construct exact calibrated linear head: e_east -> (+2, 0, ...), e_west -> (-2, 0, ...)
    head = CenteredTangentAlignHead(E_dim, D, mode="centered_linear_tangent", sem_rank=4, seed=23)
    with torch.no_grad():
        head.text_mean.zero_()
        head.W_lin.weight.zero_()
        head.W_lin.weight[0, 0] = 2.0  # dim 0 encodes signed East/West command

    e_east = torch.zeros(E_dim); e_east[0] = +1.0
    e_west = torch.zeros(E_dim); e_west[0] = -1.0
    # Reactive memoryless average of "go East to x=2, then return West to x=0" cancels to 0!
    e_combined = 0.5 * (e_east + e_west)

    # Task: start at x=0, MUST visit x >= 1.8 (subgoal 0), THEN return to x <= 0.2 (subgoal 1)!
    # 1. Memoryless reactive baseline (single combined command) aliases & stalls -> 0% success
    z_m = torch.zeros(1, D)
    visited_a_m, finished_b_m = False, False
    for _ in range(16):
        m = head.predict_tangent(z_m, e_combined[None])
        z_m = z_m + 0.25 * m.clamp(-1.0, 1.0)
        if float(z_m[0, 0].item()) >= 1.8:
            visited_a_m = True
        if visited_a_m and float(z_m[0, 0].item()) <= 0.2:
            finished_b_m = True
    assert not finished_b_m, "Memoryless reactive baseline must fail non-Markov round-trip!"

    # 2. System 2 SphereSubgoalLanguageSequencer: tracks non-Markov cursor & advances cleanly -> 100%!
    seq = SphereSubgoalLanguageSequencer(head, progress_ratio=0.90, exhaust_norm=0.05, persist_steps=1)
    seq.reset([e_east, e_west])
    z_s = torch.zeros(1, D)
    visited_a_s, finished_b_s = False, False
    for t in range(20):
        m, info = seq.step(z_s, step_idx=t)
        z_s = z_s + 0.25 * m.clamp(-1.0, 1.0)
        if float(z_s[0, 0].item()) >= 1.8:
            visited_a_s = True
        if visited_a_s and float(z_s[0, 0].item()) <= 0.2:
            finished_b_s = True
            break
    assert visited_a_s and finished_b_s, f"Sequencer must complete both subgoals! transitions={seq.transition_history}"
    assert seq.subgoal_idx == 1 and len(seq.transition_history) == 1

    # 3. Direct drop-in into Sphere-INTACT's CausalMultimodalActor (zero actor modification!)
    actor = CausalMultimodalActor(latent_dim=D, act_dim=A, act_emb_dim=Ae, n_modes=4, hidden_dim=32, depth=2)
    bridge = LanguageConditionedActorBridge(head, actor)
    logits, means, log_stds, m_hat = bridge(torch.randn(3, D), e_east[None].expand(3, -1), torch.zeros(3, Ae))
    assert tuple(logits.shape) == (3, 4)
    assert tuple(means.shape) == (3, 4, A)
    assert tuple(log_stds.shape) == (3, 4, A)
    assert tuple(m_hat.shape) == (3, D)
    assert torch.isfinite(means).all()
