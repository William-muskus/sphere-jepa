"""Unit & mathematical-invariant tests for Real Doom (ViZDoom) Sphere-WM suite.

Tests run cleanly on CPU with zero GPU required. ViZDoom engine integration tests
automatically skip if `vizdoom` is not installed in the active environment.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pytest
import torch

from lewm_crown.bench_vizdoom_sphere import (
    DoomFisherRaoBundle,
    DoomSphereJEPA,
    NUM_ACTIONS,
    _compose_speedrun_frame,
    build_closed_door_mwh_wad,
)


def _make_diamond_bundle() -> DoomFisherRaoBundle:
    """Build an analytic 5-state diamond graph on S^{4}(2):
      State 0 (Hub) -> State 1 (North Corridor, shorter) -> State 4 (Goal)
      State 0 (Hub) -> State 2 (East Corridor, detour)   -> State 3 -> State 4 (Goal)
    """
    b = DoomFisherRaoBundle(n_states=5, gamma=0.90, kappa=8.0)
    d = 16
    b.mean = torch.zeros(d)
    b.P_sub = torch.eye(d, 8)
    b.centroids_sub = torch.eye(5, 8)
    b.centroids_amb = torch.eye(5, d)
    b.centroids_xy = np.array([[0, 0], [0, 100], [100, 0], [100, 100], [50, 200]], dtype=np.float32)

    P = torch.full((5, 5), 1e-5)
    # North route (2 hops: 0 -> 1 -> 4, higher probability)
    P[0, 1] = 0.65
    P[1, 4] = 0.90
    # East route (3 hops: 0 -> 2 -> 3 -> 4, valid detour)
    P[0, 2] = 0.35
    P[2, 3] = 0.90
    P[3, 4] = 0.90
    P[4, 4] = 1.0
    P = P / P.sum(dim=-1, keepdim=True)

    b.u_base = 2.0 * torch.sqrt(P)
    b.u_live = b.u_base.clone()
    b.goal_states = [4]
    b.solve_bellman()
    return b


def test_radius2_sphere_norm_and_zero_grad_surgery_reroute() -> None:
    """Verify ||u_i||_2 == 2 before & after edge_surgery, and exact detour flip."""
    b = _make_diamond_bundle()
    assert torch.allclose(b.u_live.norm(dim=-1), torch.full((5,), 2.0), atol=1e-5)

    belief_hub = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0])
    _, path_before = b.geodesic_waypoint(belief_hub, k_steps=1)
    assert path_before[:3] == [0, 1, 4], f"Expected North shortcut [0,1,4], got {path_before}"

    # Zero-gradient edge surgery severing blocked North corridor (0 -> 1)
    ms = b.edge_surgery(0, [1], damp=0.001)
    assert ms >= 0.0
    assert torch.allclose(b.u_live.norm(dim=-1), torch.full((5,), 2.0), atol=1e-5)

    _, path_after = b.geodesic_waypoint(belief_hub, k_steps=1)
    assert path_after[:4] == [0, 2, 3, 4], f"Expected East detour [0,2,3,4], got {path_after}"


def test_blackout_collapse_immunity_exact_zero_noise() -> None:
    """Verify Proposition 4: under is_blackout=True, arbitrary corrupted pixels produce
    zero likelihood corruption (pure prior dynamics propagation)."""
    b = _make_diamond_bundle()
    prior_belief = torch.tensor([0.7, 0.1, 0.1, 0.05, 0.05])
    z_garbage_a = torch.randn(16) * 100.0
    z_garbage_b = -torch.randn(16) * 500.0

    post_a = b.belief_update(prior_belief, z_garbage_a, is_blackout=True)
    post_b = b.belief_update(prior_belief, z_garbage_b, is_blackout=True)
    assert torch.allclose(post_a, post_b, atol=1e-7)
    assert abs(float(post_a.sum().item()) - 1.0) < 1e-6


def test_doom_sphere_jepa_forward_and_livesplit_frame() -> None:
    """Verify DoomSphereJEPA forward shapes and 1080p LiveSplit HUD frame composition."""
    m = DoomSphereJEPA(z_dim=64, n_actions=NUM_ACTIONS, n_modes=4).eval()
    x = torch.rand(2, 3, 64, 64)
    z = m.encode(x)
    assert z.shape == (2, 64)
    z_nxt = m.predict_next(z, z, torch.tensor([0, 5]))
    assert z_nxt.shape == (2, 64)
    logits, mix = m.actor_modes(z, z, z, torch.tensor([0, 1]))
    assert logits.shape == (2, 4, NUM_ACTIONS) and mix.shape == (2, 4)

    b = _make_diamond_bundle()
    fr = _compose_speedrun_frame(
        frame_hi=np.zeros((480, 640, 3), dtype=np.uint8),
        automap=np.zeros((480, 640, 3), dtype=np.uint8),
        level_names=["E1M1", "E1M4", "E2M3"],
        cur_level_idx=1,
        completed_splits={"E1M1": (14.25, True)},
        level_elapsed_s=6.80,
        total_elapsed_s=21.05,
        bundle=b,
        geodesic_xy=[(0.0, 0.0), (0.0, 100.0), (50.0, 200.0)],
        cur_xy=(0.0, 0.0),
        episode_title="TEST EPISODE",
        keys_needed=["blue", "yellow"],
    )
    assert fr.shape == (1080, 1920, 3) and fr.dtype == np.uint8


def test_vizdoom_wad_solver_and_closed_door_builder(tmp_path: pathlib.Path) -> None:
    """If ViZDoom is installed, verify real WAD multi-level solver & closed-door WAD."""
    vzd = pytest.importorskip("vizdoom")
    from lewm_crown.doom_wad_solver import solve_wad_level, verify_plan_in_vizdoom

    pkg = pathlib.Path(vzd.__file__).parent
    plan = solve_wad_level(pkg / "freedoom1.wad", "E1M1")
    assert plan is not None and len(plan.waypoints) >= 5
    ok, steps, _ = verify_plan_in_vizdoom(plan, max_steps=350)
    assert ok and steps < 350

    closed_wad = build_closed_door_mwh_wad(tmp_path / "mwh_closed.wad", block_sector=13)
    assert closed_wad.exists() and closed_wad.stat().st_size > 1000
