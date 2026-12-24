"""Known-answer mathematical invariant tests for the zero-dependency drop-in module
`lewm_crown.sphere_geometry` (pure PyTorch: CausalSubspace, RolloutProcrustesRefiner,
FisherRaoSphereMap + zero-gradient edge_surgery, and first_hitting_cost).
"""

from __future__ import annotations

import torch

from lewm_crown.sphere_geometry import (
    CausalSubspace,
    FisherRaoSphereMap,
    RolloutProcrustesRefiner,
    first_hitting_cost,
)


def test_causal_subspace_annihilates_background_and_gates_lp2_cost():
    """Prop 5(ii): LP2 isolates action-controllable coordinates and strips distractor noise from cost."""
    torch.manual_seed(0)
    n, d_ctrl, d_bg = 300, 2, 4
    y_t = torch.randn(n, d_ctrl)
    a_t = torch.randn(n, d_ctrl)
    y_next = y_t + 0.5 * a_t
    # High-variance exogenous background independent of actions.
    b_t = 3.0 * torch.randn(n, d_bg)
    b_next = 0.9 * b_t + 0.5 * torch.randn(n, d_bg)

    z_t = torch.cat([y_t, b_t], dim=1)
    z_next = torch.cat([y_next, b_next], dim=1)

    sub = CausalSubspace(k_dyn=d_ctrl, ridge=1e-3).fit(z_t, a_t, z_next)
    assert sub.fitted and sub.basis is not None and sub.basis.shape == (d_ctrl + d_bg, d_ctrl)
    assert sub.basis[:d_ctrl].pow(2).sum().item() > 1.98
    assert sub.basis[d_ctrl:].pow(2).sum().item() < 0.02
    assert sub.exog_ratio > 0.50 and sub.lp2_active is True

    goal = torch.zeros(1, 1, d_ctrl + d_bg)
    cand_good_noisy_bg = torch.tensor([[0.0, 0.0, 10.0, -10.0, 8.0, -8.0]]).unsqueeze(0)
    cand_bad_clean_bg = torch.tensor([[2.0, 2.0, 0.0, 0.0, 0.0, 0.0]]).unsqueeze(0)
    traj = torch.stack([cand_good_noisy_bg, cand_bad_clean_bg], dim=1)
    costs_lp2 = first_hitting_cost(traj, goal, eps0=0.0, subspace=sub)
    assert costs_lp2[0, 0] < costs_lp2[0, 1]


def test_procrustes_refiner_recovers_known_rotation_and_self_gates():
    """SVD Procrustes recovers an exact SO(k) drift and self-gates OFF on already-aligned latents."""
    torch.manual_seed(0)
    n, d = 80, 6
    z_true = torch.randn(n, d)

    rot_true = torch.eye(d)
    rot_true[0, 0], rot_true[0, 1] = 0.0, -1.0
    rot_true[1, 0], rot_true[1, 1] = 1.0, 0.0
    z_drifted = z_true @ rot_true

    ref = RolloutProcrustesRefiner(rank_k=d, min_mse_ratio=0.85).fit(z_drifted, z_true)
    assert ref.active is True
    assert ref.mse_ratio < 1e-4
    assert torch.allclose(ref.refine(z_drifted), z_true, atol=1e-4)

    z_clean = z_true + 1e-3 * torch.randn_like(z_true)
    ref_off = RolloutProcrustesRefiner(rank_k=d, min_mse_ratio=0.85).fit(z_clean, z_true)
    assert ref_off.active is False
    assert torch.equal(ref_off.refine(z_clean), z_clean)


def test_fisher_rao_sphere_radius2_collapse_immunity_basin_gate_and_surgery():
    """Prop 1 & Surgery: ||u_i||_2 = 2, collapse -> 0, basin hysteresis, and zero-grad rerouting."""
    dirs = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],  # state 0 (start)
            [0.0, 1.0, 0.0, 0.0],  # state 1 (top door)
            [0.0, 0.0, 1.0, 0.0],  # state 2 (south tunnel)
            [0.0, 0.0, 0.0, 1.0],  # state 3 (goal)
        ]
    )
    ep_top = dirs[[0, 1, 3]]
    ep_bot = dirs[[0, 2, 3]]
    sphere = FisherRaoSphereMap(
        n_states=4, kappa=20.0, gamma=0.9, vi_iters=32, wp_trust_min=0.0, k_steps=1, v_basin=0.95, seed=0
    )
    sphere.fit([ep_top, ep_top, ep_bot], [ep_top, ep_top, ep_bot])

    row_norms = sphere.u_trans.norm(p=2, dim=-1)
    assert torch.allclose(row_norms, torch.full_like(row_norms, 2.0), atol=1e-5)
    assert torch.allclose(sphere.transition_matrix.sum(dim=-1), torch.ones(4), atol=1e-5)
    assert sphere.ambient_centroids is not None and sphere.ambient_centroids.shape == (4, 4)

    # Collapse immunity: identical/zero inputs yield uniform belief (log_r = 0).
    log_r = sphere.log_density_ratio(torch.zeros(3, 4))
    assert torch.allclose(log_r, torch.zeros_like(log_r), atol=1e-6)

    # Basin hysteresis gate: returns None when already inside goal basin.
    wp_in_basin, _, _ = sphere.propose_waypoint(dirs[3:4], dirs[3:4])
    assert wp_in_basin is None

    # Closed-form zero-gradient edge surgery preserves ||u_i||_2 = 2 and flips Bellman geodesic.
    s0 = int(sphere.posterior(dirs[0:1]).argmax(dim=-1).item())
    s_top = int(sphere.posterior(dirs[1:2]).argmax(dim=-1).item())
    s_bot = int(sphere.posterior(dirs[2:3]).argmax(dim=-1).item())
    assert s0 != s_top and s_top != s_bot

    sphere.edge_surgery(s0, s_top, damp=0.0)
    assert torch.allclose(sphere.u_trans.norm(p=2, dim=-1), torch.full((4,), 2.0), atol=1e-5)
    assert sphere.transition_matrix[s0, s_top].item() == 0.0

    wp_sub, wp_amb, active_mask = sphere.propose_waypoint(dirs[0:1], dirs[3:4], k_steps=1)
    assert wp_sub is not None and wp_amb is not None and active_mask is not None
    assert bool(active_mask[0].item()) is True
    assert int(sphere.posterior(wp_sub).argmax(dim=-1).item()) == s_bot


def test_first_hitting_cost_prefers_early_goal_arrival_over_terminal_drift():
    """J_reach prefers reaching the goal at t=1 and drifting vs. never reaching it."""
    goal = torch.zeros(1, 1, 2)
    c0 = torch.tensor([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    c1 = torch.tensor([[0.5, 0.0], [0.5, 0.0], [0.5, 0.0]])
    traj = torch.stack([c0, c1], dim=0).unsqueeze(0)

    costs = first_hitting_cost(traj, goal, eps0=5e-3)
    assert costs.shape == (1, 2)
    assert torch.isclose(costs[0, 0], torch.tensor(5e-3), atol=1e-6)
    assert torch.isclose(costs[0, 1], torch.tensor(0.125 + 5e-3), atol=1e-6)
    assert costs[0, 0] < costs[0, 1]


def test_dropin_pipeline_end_to_end():
    """Verifies the README drop-in snippet works end-to-end with pure torch tensors."""
    torch.manual_seed(42)
    episodes_z = [torch.randn(16, 24) for _ in range(10)]
    episodes_a = [torch.randn(15, 2) for _ in range(10)]
    z_t = torch.cat([ep[:-1] for ep in episodes_z], dim=0)
    z_next = torch.cat([ep[1:] for ep in episodes_z], dim=0)
    a_t = torch.cat(episodes_a, dim=0)

    sub = CausalSubspace(k_dyn=8).fit(z_t, a_t, z_next)
    z_pred = z_next @ torch.linalg.qr(torch.randn(24, 24)).Q
    refiner = RolloutProcrustesRefiner(rank_k=16).fit(z_pred, z_next)
    sphere = FisherRaoSphereMap(n_states=16).fit([sub.project(ep) for ep in episodes_z], episodes_z)

    wp_sub, _, wp_mask = sphere.propose_waypoint(
        sub.project(episodes_z[0][0:1]), sub.project(episodes_z[0][-1:])
    )
    cand_traj = torch.randn(1, 32, 5, 24)
    goal_emb = episodes_z[0][-1:].unsqueeze(1)
    costs = first_hitting_cost(
        cand_traj, goal_emb, refiner=refiner, subspace=sub,
        waypoint_sub=wp_sub, waypoint_mask=wp_mask, wp_weight=0.35,
    )
    assert costs.shape == (1, 32) and torch.isfinite(costs).all()
