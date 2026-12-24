"""Unit tests for the 3D MuJoCo Dual-Arm 3x3 Rubik's Cube benchmark & Sphere-WM integration."""

from __future__ import annotations

import numpy as np
import pytest
import torch

mujoco = pytest.importorskip("mujoco")

from lewm_crown.bench_mujoco_rubiks import (  # noqa: E402
    RubiksJEPA,
    enumerate_cayley_ball,
)
from lewm_crown.mujoco_rubiks_env import (  # noqa: E402
    ACTION_NAMES,
    INVERSE_ACTION,
    NUM_ACTIONS,
    DualArmRubiksEnv,
    apply_night_vision,
)


def test_rubiks_group_invariants_and_jam_physics() -> None:
    """Verify exact 3x3 Rubik's Cube group laws (R^4 = I, U R F' -> F R' U') and jam freeze."""
    env = DualArmRubiksEnv(obs_size=64, hi_res=(160, 120), anim_frames=2)
    try:
        obs0 = env.reset()
        assert obs0.shape == (64, 64, 3) and obs0.dtype == np.uint8
        assert env.is_solved()
        sig0 = env.state_signature()

        # C_4 cycle: 4 quarter turns of any face returns strictly to solved
        for a in range(NUM_ACTIONS):
            env.reset()
            for _ in range(4):
                res = env.step(a, record_video=False)
                assert not res.jammed
            assert env.is_solved(), f"{ACTION_NAMES[a]}^4 failed to return to solved!"
            assert env.state_signature() == sig0

        # Non-commutative 3-move inverse: U R F' undone by F R' U'
        scramble = [0, 2, 5]  # U, R, F'
        env.reset(scramble_moves=scramble)
        assert not env.is_solved()
        for a in reversed(scramble):
            env.step(INVERSE_ACTION[a], record_video=False)
        assert env.is_solved()

        # Jammed actuator: R scrambled, R' jammed -> R' leaves state unchanged, R^3 solves!
        env.reset(scramble_moves=[2], jammed_actions={3})
        sig_before = env.state_signature()
        res_jam = env.step(3, record_video=False)
        assert res_jam.jammed
        assert env.state_signature() == sig_before
        for _ in range(3):
            res_detour = env.step(2, record_video=False)
            assert not res_detour.jammed
        assert env.is_solved()
    finally:
        env.close()


def test_cayley_ball_radius2_size_and_night_vision() -> None:
    """Verify QTM radius-2 Cayley ball has 34 exact states and Night-Vision preserves shape."""
    paths, sig_to_id, trans = enumerate_cayley_ball(max_depth=2)
    assert len(paths) == 34
    assert len(sig_to_id) == 34
    assert len(trans) == 72

    img = np.full((120, 160, 3), 128, dtype=np.uint8)
    nv = apply_night_vision(img, step_idx=5)
    assert nv.shape == img.shape and nv.dtype == np.uint8
    # Green phosphor channel dominates red & blue in Night Vision
    assert float(nv[:, :, 1].mean()) > float(nv[:, :, 0].mean()) * 2.0
    assert float(nv[:, :, 1].mean()) > float(nv[:, :, 2].mean()) * 2.0


@pytest.mark.parametrize("trunk", ["tiny_cnn", "compact_cnn", "resnet_mini", "vit_tiny"])
def test_all_four_rubiks_jepa_trunks_forward(trunk: str) -> None:
    """Verify all 4 pluggable base JEPA trunks encode 64x64 RGB and predict next latent."""
    torch.manual_seed(0)
    model = RubiksJEPA(trunk=trunk, z_dim=128)
    x = torch.randn(4, 3, 64, 64)
    a = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    h, z = model.encode_with_feat(x)
    assert z.shape == (4, 128)
    assert h.ndim == 2 and h.size(0) == 4
    z_next = model.predict_next(z, a)
    assert z_next.shape == (4, 128)
    assert torch.isfinite(z_next).all()
