"""Unit tests for Sphere-INTACT JEPA (System 1 Multimodal + System 2 Sphere-Fiber + Surgery)."""

from __future__ import annotations

import numpy as np
import torch

from lewm_crown.bench_intact_sphere import TwoDoorPixelEnv, collect_suboptimal_dataset
from lewm_crown.intact_sphere_lewm import (
    CoordConvPixelEncoder,
    DualSystemController,
    MultimodalIntentHead,
    ResidualLatentPredictor,
    SphereIntactJEPA,
)


def test_multimodal_intent_head_separates_bimodal_detours():
    """Multimodal head (M=4) captures +/-0.8 bimodal actions instead of averaging to 0."""
    torch.manual_seed(0)
    D, A, H = 16, 2, 3
    z_cur = torch.zeros(64, D)
    z_goal = torch.ones(64, D) * 0.5
    # Half trajectories go North (+0.85), half go South (-0.85)
    a_chunk = torch.zeros(64, H, A)
    a_chunk[:32, :, 1] = 0.85
    a_chunk[32:, :, 1] = -0.85

    multi = MultimodalIntentHead(D, A, horizon=H, n_modes=4, hidden_dim=64)
    uni = MultimodalIntentHead(D, A, horizon=H, n_modes=1, hidden_dim=64)

    for head in (multi, uni):
        opt = torch.optim.Adam(head.parameters(), lr=5e-3)
        for _ in range(180):
            loss = head.goal_chunk_nll(z_cur, z_goal, a_chunk, mode_entropy_bonus=0.02)
            opt.zero_grad()
            loss.backward()
            opt.step()

    with torch.no_grad():
        _, m_means, _ = multi.predict_mixture(z_cur[:1], z_goal[:1])  # (1, 4, H, A)
        _, u_means, _ = uni.predict_mixture(z_cur[:1], z_goal[:1])    # (1, 1, H, A)
        m_y = m_means[0, :, 0, 1]
        u_y = float(u_means[0, 0, 0, 1].item())
        nll_m = float(multi.goal_chunk_nll(z_cur, z_goal, a_chunk, mode_entropy_bonus=0.0).item())
        nll_u = float(uni.goal_chunk_nll(z_cur, z_goal, a_chunk, mode_entropy_bonus=0.0).item())

    # Unimodal head averages into the wall (~0.0); multimodal captures BOTH branches!
    assert abs(u_y) < 0.25, f"Expected unimodal mean near 0, got {u_y}"
    assert float(m_y.max().item()) > 0.65 and float(m_y.min().item()) < -0.65, f"Modes failed to split: {m_y}"
    assert nll_m < nll_u - 0.3, f"Expected multimodal NLL ({nll_m:.3f}) << unimodal ({nll_u:.3f})"


def test_intact_gradient_routing_attached_phys_vs_detached_goal():
    """Attached local physical call shapes encoder; detached goal call does NOT backprop to encoder."""
    torch.manual_seed(1)
    enc = CoordConvPixelEncoder(in_channels=3, latent_dim=24, base_ch=12, n_keypoints=4)
    pred = ResidualLatentPredictor(latent_dim=24, act_dim=2, hidden_dim=48)
    model = SphereIntactJEPA(enc, pred, latent_dim=24, act_dim=2, horizon=4, n_modes=4, n_states=16, k_dyn=8)

    px = torch.rand(4, 7, 3, 32, 32)
    act = torch.rand(4, 6, 2) * 2.0 - 1.0

    # Goal-only loss must NOT touch encoder weights
    model.zero_grad(set_to_none=True)
    out_goal = model.compute_training_loss(px, act, fwd_weight=0.0, reg_weight=0.0, phys_weight=0.0, goal_weight=1.0)
    out_goal["loss"].backward()
    enc_grad_goal = sum(
        float(p.grad.abs().sum().item()) for p in model.encoder.parameters() if p.grad is not None
    )
    assert enc_grad_goal == 0.0, f"Detached goal call leaked gradient to encoder: {enc_grad_goal}"

    # Attached physical displacement call MUST send gradients to encoder
    model.zero_grad(set_to_none=True)
    out_phys = model.compute_training_loss(px, act, fwd_weight=0.0, reg_weight=0.0, phys_weight=1.0, goal_weight=0.0)
    out_phys["loss"].backward()
    enc_grad_phys = sum(
        float(p.grad.abs().sum().item()) for p in model.encoder.parameters() if p.grad is not None
    )
    assert enc_grad_phys > 1e-5, f"Attached physical call sent zero gradient to encoder: {enc_grad_phys}"


def test_sphere_intact_full_pipeline_all_controller_modes_and_surgery():
    """End-to-end smoke test: train -> fit_system2 -> distill -> all 6 controller modes + surgery."""
    torch.manual_seed(2)
    data = collect_suboptimal_dataset(n_episodes=16, ep_len=12, img_size=32, seed=2)
    enc = CoordConvPixelEncoder(in_channels=3, latent_dim=24, base_ch=12, n_keypoints=4)
    pred = ResidualLatentPredictor(latent_dim=24, act_dim=2, hidden_dim=48)
    model = SphereIntactJEPA(
        enc,
        pred,
        latent_dim=24,
        act_dim=2,
        horizon=4,
        n_modes=4,
        sphere_dim=12,
        n_states=16,
        n_basis=6,
        k_dyn=8,
        seed=2,
    )

    px = torch.from_numpy(data["pixels"])
    ac = torch.from_numpy(data["actions"])
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    for _ in range(3):
        losses = model.compute_training_loss(px[:4], ac[:4])
        opt.zero_grad(set_to_none=True)
        losses["loss"].backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        z_trajs = model.encode_frames(px)

    s2 = model.fit_system2(z_trajs, ac, sphere_steps=20, fiber_steps=20, seed=2)
    assert "sphere" in s2 and "fiber" in s2
    dist = model.distill_system2_to_system1(z_trajs, ac, steps=10, batch_size=16, n_stitch_candidates=8, seed=2)
    assert np.isfinite(dist["distill_loss"]) and np.isfinite(dist["stitch_loss"])

    z_cur = z_trajs[0, 0]
    z_goal = z_trajs[1, -1]
    expected_min_ro = {
        "intact_direct": 0,
        "system1_arb": 4,
        "dual_guarded": 9,
        "guarded_goal_mse": 16,
        "cem_goal_mse": 16,
        "cem_sphere_bellman": 16,
    }
    for mode, min_ro in expected_min_ro.items():
        ctrl = DualSystemController(
            model,
            mode=mode,
            fast_samples=8,
            guarded_samples=16,
            guarded_iters=2,
            cem_samples=16,
            cem_iters=2,
            seed=2,
        )
        ctrl.reset_world()
        act = ctrl.select_action(z_cur, z_goal)
        assert act.shape == (2,)
        assert torch.isfinite(act).all()
        assert float(act.abs().max().item()) <= 1.0 + 1e-5
        if mode == "intact_direct":
            assert ctrl.total_rollouts == 0
        elif mode == "system1_arb":
            assert ctrl.total_rollouts == 4
        else:
            assert ctrl.total_rollouts >= min_ro

    # Verify reset_episode preserves surgical fast_basis while reset_world clears it
    ctrl = DualSystemController(model, mode="dual_guarded", enable_surgery=True, seed=2)
    ctrl.fast_basis = model.sphere_planner.basis_param.detach().clone() * 0.99
    ctrl.has_adapted = True
    ctrl.reset_episode()
    assert ctrl.has_adapted is True and ctrl.fast_basis is not None
    assert model.objective.has_adapted is True
    ctrl.reset_world()
    assert ctrl.has_adapted is False and ctrl.fast_basis is None
    assert model.objective.has_adapted is False

    # Verify enable_surgery=False is a pure surgery ablation: stall_streak still increments for S2 escalation, 0 edits!
    ctrl_nosurg = DualSystemController(model, mode="dual_guarded", enable_surgery=False, seed=2)
    ctrl_nosurg.reset_world()
    ctrl_nosurg.typical_disp = 1.0
    ctrl_nosurg.observe_and_adapt(z_cur, act_taken=None)
    ctrl_nosurg.observe_and_adapt(z_cur, act_taken=torch.tensor([1.0, 0.0]))
    ctrl_nosurg.observe_and_adapt(z_cur, act_taken=torch.tensor([1.0, 0.0]))
    assert ctrl_nosurg.stall_streak >= 2
    assert ctrl_nosurg.surgery_edits == 0
    assert ctrl_nosurg.has_adapted is False


def test_two_door_pixel_env_physics_and_bricking():
    """Verify open vs bricked Door 1 collision physics and RGB pixel bounds."""
    env_open = TwoDoorPixelEnv(img_size=32, bricked_door=None, seed=0)
    # Cross through Door 1 (South, y=0.95)
    env_open.reset(np.array([1.70, 0.95], dtype=np.float32))
    for _ in range(4):
        res = env_open.step(np.array([1.0, 0.0], dtype=np.float32))
    assert res.pos[0] > 2.20, f"Open Door 1 should allow crossing, got x={res.pos[0]}"
    assert res.pixels.shape == (3, 32, 32)
    assert float(res.pixels.min()) >= 0.0 and float(res.pixels.max()) <= 1.0

    # Brick Door 1 -> blocked at South, still open at North (Door 2, y=3.05)!
    env_brick = TwoDoorPixelEnv(img_size=32, bricked_door=1, seed=0)
    env_brick.reset(np.array([1.70, 0.95], dtype=np.float32))
    for _ in range(4):
        res_s = env_brick.step(np.array([1.0, 0.0], dtype=np.float32))
    assert res_s.pos[0] < 1.90, f"Bricked Door 1 must block crossing, got x={res_s.pos[0]}"

    env_brick.reset(np.array([1.70, 3.05], dtype=np.float32))
    for _ in range(4):
        res_n = env_brick.step(np.array([1.0, 0.0], dtype=np.float32))
    assert res_n.pos[0] > 2.20, f"Door 2 must stay open when Door 1 is bricked, got x={res_n.pos[0]}"
