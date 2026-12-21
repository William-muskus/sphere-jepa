"""Controlled ablation tests for Platonic Self-Refinement & State-Dependent Sphere Gauge Rotations."""

from __future__ import annotations

import math

import torch

from lewm_crown.platonic_refiner import (
    OrthogonalProcrustesRefiner,
    RolloutSelfRefiner,
    SphereGaugeRefiner,
    evaluate_refiner_metrics,
    run_refiner_ablation_suite,
)


def _random_so_matrix(dim: int, seed: int, angle_scale: float = 1.0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    A = torch.randn((dim, dim), generator=g) * (angle_scale / math.sqrt(dim))
    skew = A - A.t()
    return torch.linalg.matrix_exp(skew)


def test_procrustes_beats_identity_mean_shift_and_shuffled_control_on_rigid_shift():
    """On a rigid SO(d) + shift + scale domain distortion, 1-SVD Procrustes recovers exact geometry."""
    torch.manual_seed(7)
    D = 24
    N_tr, N_te = 200, 120
    Z_clean_all = torch.randn(N_tr + N_te, D)
    R_true = _random_so_matrix(D, seed=101, angle_scale=1.8)
    shift_true = torch.randn(D) * 0.8
    scale_true = 1.35
    Z_noisy_all = (Z_clean_all - shift_true) @ R_true / scale_true + 0.01 * torch.randn_like(Z_clean_all)

    res = run_refiner_ablation_suite(
        Z_noisy_all[:N_tr],
        Z_clean_all[:N_tr],
        Z_noisy_all[N_tr:],
        Z_clean_all[N_tr:],
        n_states=8,
        lie_rank=4,
        gauge_steps=40,
        seed=7,
    )
    # 1. Exact orthogonality of Procrustes & SphereGauge
    assert res["procrustes_global"]["ortho_err"] < 1e-4
    assert res["sphere_gauge"]["ortho_err"] < 1e-4
    assert res["sphere_gauge"]["det_min"] > 0.999

    # 2. Procrustes crushes identity, 1D mean_shift, and shuffled negative control
    assert res["procrustes_global"]["mse"] < 1e-2
    assert res["procrustes_global"]["cosine"] > 0.99
    assert res["procrustes_global"]["r1"] > 0.98
    assert res["procrustes_global"]["mse"] < 0.05 * res["mean_shift"]["mse"]
    assert res["procrustes_global"]["mse"] < 0.05 * res["identity"]["mse"]
    assert res["shuffled_procrustes"]["r1"] < 0.10, "Shuffled-pair control must collapse retrieval!"

    # 3. Rank-k subspace Procrustes stays strictly orthogonal too
    rk = OrthogonalProcrustesRefiner(D, rank_k=8)
    rk_stats = rk.fit(Z_noisy_all[:N_tr], Z_clean_all[:N_tr])
    assert rk_stats["ortho_err"] < 1e-4
    assert abs(rk_stats["det_R"] - 1.0) < 1e-4


def test_sphere_gauge_strictly_beats_global_procrustes_on_curved_two_regime_shift():
    """When Left vs Right regimes undergo opposite rotations, state-dependent R(b_t) beats any single R."""
    torch.manual_seed(19)
    D = 16
    N_half_tr, N_half_te = 160, 80

    # Two separated spherical regimes (Left hemisphere vs Right hemisphere)
    c_left = torch.zeros(D); c_left[0] = -2.5
    c_right = torch.zeros(D); c_right[0] = +2.5
    R_left = _random_so_matrix(D, seed=201, angle_scale=2.4)
    R_right = _random_so_matrix(D, seed=202, angle_scale=2.4)

    def _make_split(n_half: int, s: int):
        g = torch.Generator().manual_seed(s)
        zl_clean = c_left + 0.45 * torch.randn((n_half, D), generator=g)
        zr_clean = c_right + 0.45 * torch.randn((n_half, D), generator=g)
        zl_noisy = (zl_clean - c_left) @ R_left + c_left
        zr_noisy = (zr_clean - c_right) @ R_right + c_right
        z_noisy = torch.cat([zl_noisy, zr_noisy], dim=0)
        z_clean = torch.cat([zl_clean, zr_clean], dim=0)
        # Clean regime beliefs (2 active landmarks out of 4)
        b_l = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(n_half, -1)
        b_r = torch.tensor([[0.0, 1.0, 0.0, 0.0]]).expand(n_half, -1)
        return z_noisy, z_clean, torch.cat([b_l, b_r], dim=0)

    xn_tr, xc_tr, b_tr = _make_split(N_half_tr, 11)
    xn_te, xc_te, b_te = _make_split(N_half_te, 22)

    res = run_refiner_ablation_suite(
        xn_tr, xc_tr, xn_te, xc_te,
        beliefs_tr=b_tr, beliefs_te=b_te,
        n_states=4, lie_rank=8, gauge_steps=250, seed=19,
    )
    # State-dependent Lie-algebra sphere gauge strictly beats global Procrustes & preserves SO(d)!
    assert res["sphere_gauge"]["ortho_err"] < 1e-4
    assert res["sphere_gauge"]["det_min"] > 0.999
    assert res["sphere_gauge"]["mse"] < 0.20 * res["procrustes_global"]["mse"], (
        f"Expected SphereGauge to crush Global Procrustes on 2-regime curved shift: {res}"
    )
    assert res["sphere_gauge"]["r1"] > res["procrustes_global"]["r1"] + 0.25


def test_rollout_self_refiner_repairs_multistep_drift():
    """Verify RolloutSelfRefiner repairs horizon-dependent accumulating rotational drift."""
    torch.manual_seed(31)
    D, H, N_tr, N_te = 16, 4, 120, 60
    Z_true_all = torch.randn(N_tr + N_te, H, D)
    R_step = _random_so_matrix(D, seed=303, angle_scale=0.65)
    Z_imag_list = []
    R_pow = torch.eye(D)
    for h in range(H):
        R_pow = R_pow @ R_step
        Z_imag_list.append(Z_true_all[:, h] @ R_pow + 0.02 * torch.randn(N_tr + N_te, D))
    Z_imag_all = torch.stack(Z_imag_list, dim=1)

    raw_m = evaluate_refiner_metrics(Z_imag_all[N_tr:], Z_true_all[N_tr:])
    ref_proc = RolloutSelfRefiner(D, horizon=H, mode="procrustes_global")
    ref_proc.fit_rollouts(Z_imag_all[:N_tr], Z_true_all[:N_tr])
    proc_m = evaluate_refiner_metrics(ref_proc(Z_imag_all[N_tr:]), Z_true_all[N_tr:])

    assert proc_m["mse"] < 0.05 * raw_m["mse"]
    assert proc_m["cosine"] > 0.99


def test_bench_platonic_ood_helpers_and_rollout_harness():
    """Verify bench_platonic_ood visual OOD shifts and 5-arm rollout-drift harness run cleanly."""
    from lewm_crown.bench_platonic_ood import (
        apply_visual_ood_shift,
        evaluate_rollout_drift_ablations,
    )

    torch.manual_seed(42)
    imgs = torch.rand(8, 3, 32, 32)
    for st in ("color_contrast", "spatial_roll", "blur_dim", "two_regime_lighting"):
        shifted = apply_visual_ood_shift(imgs, st, severity=1.0)
        assert shifted.shape == imgs.shape
        assert torch.isfinite(shifted).all()
        assert (shifted - imgs).abs().mean().item() > 1e-3

    # 5-arm rollout-drift ablation harness on synthetic horizon=3 rotational drift
    D, H = 12, 3
    Z_true = torch.randn(90, H, D)
    R_step = _random_so_matrix(D, seed=404, angle_scale=0.7)
    Z_imag = torch.stack(
        [Z_true[:, h] @ torch.linalg.matrix_power(R_step, h + 1) + 0.01 * torch.randn(90, D) for h in range(H)],
        dim=1,
    )
    out = evaluate_rollout_drift_ablations(
        Z_imag[:60], Z_true[:60], Z_imag[60:], Z_true[60:], n_states=4, lie_rank=4, gauge_steps=20, seed=42
    )
    assert set(out["arms"].keys()) == {
        "identity",
        "mean_shift",
        "shuffled_procrustes",
        "procrustes_global",
        "sphere_gauge",
    }
    assert out["arms"]["procrustes_global"]["overall"]["mse"] < 0.05 * out["arms"]["identity"]["overall"]["mse"]
    per_h_r1 = [m["r1"] for m in out["arms"]["identity"]["per_horizon"]]
    assert abs(out["arms"]["identity"]["overall"]["r1"] - sum(per_h_r1) / len(per_h_r1)) < 1e-6


def test_platonic_fewshot_rank_k_and_clip_indices_disjoint():
    """Verify _extract_clip_episode_ids, _resolve_eff_rank_k, and rank_k few-shot regularization."""
    from types import SimpleNamespace
    import numpy as np
    from lewm_crown.bench_platonic_ood import _extract_clip_episode_ids, _resolve_eff_rank_k

    # 1. _extract_clip_episode_ids prefers clip_indices (fixes Push-T ep_idx KeyError & row/clip mismatch)
    class _FakeDS:
        def __init__(self):
            self.clip_indices = [(10, 0), (10, 5), (22, 0), (22, 5)]
        def __len__(self):
            return len(self.clip_indices)
        def get_col_data(self, col):
            raise KeyError(col)

    ep_ids = _extract_clip_episode_ids(_FakeDS())
    assert ep_ids.tolist() == [10, 10, 22, 22]

    # Fallback when clip_indices is absent: probes episode_idx before ep_idx
    class _FallbackDS:
        def __len__(self):
            return 3
        def get_col_data(self, col):
            if col == "episode_idx":
                return np.array([0, 1, 2, 3])
            raise KeyError(col)

    assert _extract_clip_episode_ids(_FallbackDS()).tolist() == [0, 1, 2]

    # 2. _resolve_eff_rank_k caps rank when N < D, respects explicit rank_k and 0=full-rank
    assert _resolve_eff_rank_k(None, n_samples=32, latent_dim=192) == 8
    assert _resolve_eff_rank_k(None, n_samples=256, latent_dim=192) is None
    assert _resolve_eff_rank_k(0, n_samples=32, latent_dim=192) is None
    assert _resolve_eff_rank_k(12, n_samples=32, latent_dim=192) == 12

    # 3. Few-shot N=16 < D=64 isotropic SIGReg latent with 4D rotation shift:
    #    full-rank Procrustes scrambles the 48 null-space dims (collapsing R@1),
    #    while rank_k=8 leaves the orthogonal complement untouched!
    torch.manual_seed(99)
    D, N_tr, N_te = 64, 16, 80
    Z_clean = torch.randn(N_tr + N_te, D) * 0.8
    Q, _ = torch.linalg.qr(torch.randn(D, 4))
    Z_clean = Z_clean + (torch.randn(N_tr + N_te, 4) * 1.5) @ Q.t()
    R_sub = _random_so_matrix(4, seed=505, angle_scale=1.2)
    R_true = torch.eye(D) + Q @ (R_sub - torch.eye(4)) @ Q.t()
    Z_noisy = Z_clean @ R_true + 0.05 * torch.randn(N_tr + N_te, D)

    res_full = run_refiner_ablation_suite(
        Z_noisy[:N_tr], Z_clean[:N_tr], Z_noisy[N_tr:], Z_clean[N_tr:],
        n_states=4, lie_rank=4, rank_k=None, gauge_steps=30, seed=0,
    )
    res_rk = run_refiner_ablation_suite(
        Z_noisy[:N_tr], Z_clean[:N_tr], Z_noisy[N_tr:], Z_clean[N_tr:],
        n_states=4, lie_rank=4, rank_k=8, gauge_steps=30, seed=0,
    )
    assert res_rk["procrustes_global"]["r1"] > res_full["procrustes_global"]["r1"] + 0.25
    assert res_rk["procrustes_global"]["mse"] < res_full["procrustes_global"]["mse"]

