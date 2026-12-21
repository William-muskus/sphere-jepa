"""End-to-end unit tests for the CleanJepa Grid9 Sphere-INTACT benchmark harness."""

from __future__ import annotations

from pathlib import Path
import torch

from lewm_crown.bench_grid9_cleanjepa import (
    GRID9_LEVELS,
    Grid9CausalClipDataset,
    SphereIntactGrid9,
    build_grid9_mosaic_video,
    evaluate_grid9_level,
    fit_grid9_system2,
    format_grid9_leaderboard,
    generate_synthetic_grid9_episodes,
    make_grid9_world,
    record_grid9_rollout_videos,
    train_grid9_stage1,
)


def test_grid9_all_six_worlds_render_and_step() -> None:
    """Every Grid9 level L0-L5 renders exact (B, 3, 72, 72) uint8 frames and steps cleanly."""
    for lv in GRID9_LEVELS:
        world, _ = make_grid9_world(level=lv, num_tasks=6, walk=8, seed=0)
        world.reset()
        g = world.goal_frames()
        f0 = world.render()
        assert g.shape == (6, 3, 72, 72) and g.dtype == torch.uint8
        assert f0.shape == (6, 3, 72, 72) and f0.dtype == torch.uint8
        act = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0], [0.0, 0.0], [0.8, 0.1]])
        realized = world.step(act, active=torch.ones(6, dtype=torch.bool))
        assert realized.shape == (6, 2)
        succ = world.success()
        assert succ.shape == (6,) and succ.dtype == torch.bool


def test_grid9_sphere_intact_train_fit_s2_and_eval_4arms(tmp_path: Path) -> None:
    """Full CPU smoke test: Stage-1 cos10 training -> Post-hoc LP2/Sphere/Fiber/Platonic -> 4-arm MPC + MP4 videos."""
    pixels, actions = generate_synthetic_grid9_episodes("l2", n_episodes=16, ep_len=16, seed=0)
    ds = Grid9CausalClipDataset(pixels, actions, window_steps=6)
    px0, act0, prev0 = ds[0]
    assert px0.shape == (6, 3, 72, 72)
    assert act0.shape == (5, 2)
    assert prev0.shape == (2,)

    model = SphereIntactGrid9(
        img_size=72,
        patch_size=8,
        latent_dim=32,
        act_dim=2,
        enc_depth=2,
        enc_heads=2,
        pred_depth=2,
        pred_heads=2,
        history_size=3,
        n_modes=4,
        actor_hidden=64,
        actor_depth=2,
        n_states=16,
        sphere_dim=16,
        k_dyn=12,
        sigreg_proj=32,
        seed=0,
    )
    train_stats = train_grid9_stage1(
        model,
        pixels,
        actions,
        epochs=1,
        batch_size=8,
        lr=5e-4,
        warmup_steps=2,
        window_steps=6,
        use_amp=False,
        num_workers=0,
        device="cpu",
        seed=0,
    )
    assert train_stats["loss"] == train_stats["loss"]  # finite

    s2_stats = fit_grid9_system2(
        model,
        pixels,
        actions,
        n_harvest=12,
        harvest_len=12,
        sphere_steps=10,
        fiber_steps=10,
        device="cpu",
        seed=0,
    )
    assert "geo_trust" in s2_stats and "lp2_exog_ratio" in s2_stats
    assert 0.0 <= float(s2_stats["lp2_exog_ratio"]) <= 1.0
    assert model.objective.local_space == "ambient"
    assert bool(model.sphere.subspace.fitted.item())

    # Regression proof: under receding_horizon=1 < H, arriving at z_goal on step 1 MUST strictly
    # beat walking backwards at step 0 and arriving on step 4 (no Zeno horizon oscillation!).
    z_g = torch.randn(2, 32)
    z_away = -z_g
    z_fast = z_g[:, None, :].expand(2, 4, 32).clone()
    z_zeno = torch.stack([z_away, z_away, z_away, z_g], dim=1)
    z_pair = torch.stack([z_fast, z_zeno], dim=1)  # (2, 2, 4, 32)
    c_pair = model.s2_cost(z_pair, z_g)
    assert bool((c_pair[:, 0] < c_pair[:, 1]).all().item())

    ev = evaluate_grid9_level(
        model,
        "l2",
        arms=("direct", "direct_m4_ambient", "direct_m4_s2_nowp_nopl", "direct_m4_wp_pl", "guarded_a_mse", "full"),
        num_eval=4,
        horizon=4,
        budget=5,
        cem_samples=8,
        cem_steps=2,
        seed=0,
        device="cpu",
    )
    assert {"random", "direct", "direct_m4_wp_pl", "guarded_a_mse", "full"}.issubset(ev["arms"].keys())
    board = format_grid9_leaderboard({"l2": ev})
    assert "Sphere-INTACT FULL (Ours)" in board and "DINO-WM" in board

    vid = record_grid9_rollout_videos(
        model,
        "l2",
        tmp_path / "videos",
        arm="full",
        num_videos=1,
        num_candidates=4,
        horizon=4,
        budget=5,
        cem_samples=8,
        cem_steps=2,
        seed=0,
        device="cpu",
    )
    assert len(vid["mp4_paths"]) == 1 and Path(vid["mp4_paths"][0]).stat().st_size > 1000
    assert (tmp_path / "videos" / "grid9_l2_filmstrip.png").exists()
    mosaic = build_grid9_mosaic_video({"l2": vid["mosaic_frames"]}, tmp_path / "videos" / "grid9_all6_mosaic.mp4")
    assert mosaic is not None and mosaic.stat().st_size > 1000


def test_grid9_anytime_first_hitting_planner_contract() -> None:
    """Verify exact first-hitting non-myopic detour invariance and continuous anytime stopping (0..R_max rounds)."""
    from lewm_crown.bench_grid9_cleanjepa import _plan_step

    model = SphereIntactGrid9(
        img_size=72,
        patch_size=8,
        latent_dim=16,
        act_dim=2,
        enc_depth=1,
        enc_heads=2,
        pred_depth=1,
        pred_heads=2,
        history_size=3,
        n_modes=4,
        actor_hidden=32,
        actor_depth=2,
        n_states=8,
        sphere_dim=8,
        k_dyn=8,
        sigreg_proj=16,
        seed=0,
    ).eval()

    # 1. Exact first-hitting objective leaves non-myopic detours (stepping away at t=1..3,
    #    reaching z_goal at t=4) strictly preferred over myopic partial progress that never arrives!
    z_g = torch.ones(2, 16)
    z_away = -2.0 * z_g
    z_half = 0.2 * z_g
    z_detour = torch.stack([z_away, z_away, z_away, z_g], dim=1)  # steps away, hits goal at t=4
    z_myopic = torch.stack([z_half, z_half, z_half, z_half], dim=1)  # closer early, never arrives
    c_det = model.s2_cost(torch.stack([z_detour, z_myopic], dim=1), z_g)
    assert bool((c_det[:, 0] < c_det[:, 1]).all().item())

    z_hist = torch.zeros(2, 3, 16)
    act_hist = torch.zeros(2, 2, 2)
    prev_act = torch.zeros(2, 2)
    z_goal_far = torch.full((2, 16), 50.0)

    # 2. High System-1 residual (u ~ 1.0 >= u_done=0.20) runs anytime CEM rounds >= 1
    st_hard: dict[str, float] = {}
    out_hard = _plan_step(
        model,
        z_hist,
        act_hist,
        z_goal_far,
        prev_act,
        arm="full",
        horizon=4,
        cem_samples=8,
        cem_steps=2,
        u_done=0.20,
        step_stats=st_hard,
    )
    assert out_hard.shape == (2, 4, 2)
    assert st_hard["mean_rounds"] >= 1.0
    assert st_hard["mean_rollouts"] > 4.0

    # 3. Round-0 early exit when System 1 already lands inside goal basin (u < u_done) -> 0 CEM rounds!
    st_easy: dict[str, float] = {}
    out_easy = _plan_step(
        model,
        z_hist,
        act_hist,
        z_goal_far,
        prev_act,
        arm="full",
        horizon=4,
        cem_samples=8,
        cem_steps=2,
        u_done=1.01,
        step_stats=st_easy,
    )
    assert out_easy.shape == (2, 4, 2)
    assert st_easy["mean_rounds"] == 0.0
    assert st_easy["mean_rollouts"] == 4.0


