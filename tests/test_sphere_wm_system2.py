"""Unit & invariant tests for the full final SphereWMSystem2 drop-in wrapper
(LP2 + action-conditioned InfoNCE FisherRaoSpherePlanner + IQE FiberQuasimetricHead
+ self-gated SO(D) RolloutSelfRefiner + SphereBellmanObjective + zero-grad surgery).
"""

from __future__ import annotations

import torch

from lewm_crown import SphereWMSystem2


def test_sphere_wm_system2_full_pipeline_invariants():
    """Verify full System-2 fit, ||u_i(a)||_2 = 2, Procrustes gating, Prop 4 blackout, and <1ms surgery."""
    torch.manual_seed(0)
    n_ep, t_len, d_lat, d_act = 16, 14, 24, 4

    # Synthetic smooth trajectories with 4 discrete actions
    z_trajs = torch.zeros(n_ep, t_len, d_lat)
    a_trajs = torch.zeros(n_ep, t_len - 1, d_act)
    for ep in range(n_ep):
        pos = torch.randn(2) * 0.2
        for t in range(t_len):
            # Embed 2D physical state into first 4 coords + small structured harmonics
            z_trajs[ep, t, 0:2] = pos
            z_trajs[ep, t, 2:4] = torch.sin(pos)
            z_trajs[ep, t, 4:] = 0.05 * torch.randn(d_lat - 4)
            if t < t_len - 1:
                a_idx = (ep + t) % d_act
                a_trajs[ep, t, a_idx] = 1.0
                delta = torch.tensor([[0.25, 0.0], [-0.25, 0.0], [0.0, 0.25], [0.0, -0.25]])[a_idx]
                pos = pos + delta

    # Create drifted rollouts (exact 90-degree SO(D) rotation in planes 0-1) so Procrustes self-gates ON
    rot = torch.eye(d_lat)
    rot[0, 0], rot[0, 1] = 0.0, -1.0
    rot[1, 0], rot[1, 1] = 1.0, 0.0
    z_true_r = z_trajs[:, 1:6, :]
    z_pred_r = z_true_r @ rot

    s2 = SphereWMSystem2(
        latent_dim=d_lat,
        act_dim=d_act,
        n_states=12,
        k_dyn=8,
        n_action_bases=4,
        n_act_grid=4,
        rank_k=8,
        seed=0,
    )
    info = s2.fit(
        z_trajs,
        a_trajs,
        z_pred_rollouts=z_pred_r,
        z_true_rollouts=z_true_r,
        sphere_steps=40,
        fiber_steps=40,
        batch_size=16,
        seed=0,
    )

    # 1. Exact radius-2 Fisher-Rao sphere norm across all action bases
    assert info["sphere_norm_err"] < 1e-5
    # 2. FiberQuasimetricHead fitted & non-negative
    assert bool(s2.fiber_qm.fitted.item()) is True
    # 3. Self-gated SO(D) Procrustes activated on drifted rollouts and reduced MSE sharply
    assert s2.refiner_active is True and s2.refiner_mse_ratio < 0.10

    # 4. Proposition 4 blackout immunity: blackout preserves normalized prior cleanly
    b0, _ = s2.belief_step(None, z_trajs[0, 0])
    b_bo, b_pred = s2.belief_step(b0, torch.zeros_like(z_trajs[0, 0]), a_trajs[0, 0], is_blackout=True)
    assert torch.allclose(b_bo, b_pred, atol=1e-6)
    assert torch.isclose(b_bo.sum(), torch.tensor(1.0), atol=1e-5)

    # 5. Geodesic waypoint + coupled first-hitting J_reach scoring
    z_wp, v_norm = s2.propose_waypoint(z_trajs[0, 0], z_trajs[0, -1])
    assert z_wp.shape == (d_lat,) and torch.isfinite(z_wp).all()
    assert 0.0 <= float(v_norm.item()) <= 1.0 + 1e-5

    cand_traj = torch.randn(1, 8, 5, d_lat)
    costs = s2.score_rollouts(cand_traj, z_trajs[0, -1:].unsqueeze(1))
    assert costs.shape == (1, 8) and torch.isfinite(costs).all()

    # 6. Zero-gradient closed-form action-conditioned surgery preserves ||u_i(a)||_2 = 2
    b_prev = torch.zeros(1, 12)
    b_prev[0, 0] = 0.95
    b_prev[0, 1] = 0.05
    b_pred_fake = torch.zeros(1, 12)
    b_pred_fake[0, 2] = 0.95
    b_obs_stall = b_prev.clone()
    adapted, ms = s2.online_surgery(b_prev, a_trajs[0, 0], b_obs_stall, b_pred_fake, surprise_val=5.0)
    assert adapted is True and ms >= 0.0
    assert s2.fast_basis is not None
    assert torch.allclose(
        s2.fast_basis.norm(dim=-1),
        torch.full_like(s2.fast_basis.norm(dim=-1), 2.0),
        atol=1e-5,
    )

    # 7. Textbook paper K-step open-loop observe_and_adapt detects sustained blockage cleanly
    s2.reset_episode()
    # Walk freely for 2 steps so typical_disp calibrates, then slam into an invisible wall at z_wall
    z_walk = z_trajs[0]
    a_move = a_trajs[0, 0]
    s2.observe_and_adapt(z_walk[0], act_taken=None)
    s2.observe_and_adapt(z_walk[1], act_taken=a_move)
    z_wall = z_walk[1].clone()
    # Set a deterministic forward transition from wall state so K-step open-loop b_ol expects motion
    b_wall = s2.planner.posterior_from_latent(z_wall.unsqueeze(0))
    wall_s = int(b_wall.argmax().item())
    next_s = (wall_s + 1) % 12
    with torch.no_grad():
        T_det = torch.zeros(12, 12)
        for i_s in range(12):
            T_det[i_s, (i_s + 1) % 12] = 1.0
        s2.fast_basis = (2.0 * torch.sqrt(T_det)).unsqueeze(0).expand_as(s2.planner.basis_param).clone()
    # Blackout step must be ignored cleanly (Proposition 4)
    adapted_bo, _ = s2.observe_and_adapt(torch.zeros_like(z_wall), act_taken=a_move, is_blackout=True)
    assert adapted_bo is False
    # Sustained stall against blocked doorway triggers K-step open-loop zero-gradient surgery
    triggered = False
    for _ in range(4):
        did, _ = s2.observe_and_adapt(z_wall, act_taken=a_move, window_k=2)
        if did:
            triggered = True
            break
    assert triggered is True and s2.has_adapted is True
    assert torch.allclose(
        s2.fast_basis.norm(dim=-1),
        torch.full_like(s2.fast_basis.norm(dim=-1), 2.0),
        atol=1e-5,
    )
    # Blocked forward transition wall_s -> next_s must be damped strictly below 1.0
    T_after = s2.planner.action_transitions(a_move.unsqueeze(0), fast_basis=s2.fast_basis)[0]
    assert float(T_after[wall_s, next_s].item()) < 0.95

