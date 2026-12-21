"""Unit tests for Proposition 1(ii): Additive Fisher-Rao Log-Density-Ratio Multimodal Fusion."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from lewm_crown.bench_multimodal_fusion import ModalityVMFHead


def test_absent_and_zero_energy_modality_emit_exact_zero_log_ratio() -> None:
    torch.manual_seed(0)
    head = ModalityVMFHead(in_dim=8, sphere_dim=16, n_states=12, kappa=10.0)
    x = torch.randn(4, 8)
    # 1. Explicit present_mask = 0 -> exact 0.0
    lr_masked = head.log_density_ratio(x, present_mask=torch.zeros(4, 1))
    assert torch.all(lr_masked == 0.0)

    # 2. Zero-energy / silent / dark sensor input -> exact 0.0 without needing a mask!
    lr_dark = head.log_density_ratio(torch.zeros(4, 8))
    assert torch.all(lr_dark == 0.0)


def test_collapsed_constant_encoder_emits_exact_zero_log_ratio() -> None:
    """Proposition 1(ii): if an encoder collapses to any constant vector c on S^{d-1}, log r_s == 0."""
    torch.manual_seed(1)
    head = ModalityVMFHead(in_dim=6, sphere_dim=16, n_states=10, kappa=12.0)
    # Force constant encoder output e(x) == c for all inputs x
    with torch.no_grad():
        for m in head.net.modules():
            if isinstance(m, torch.nn.Linear):
                m.weight.zero_()
                m.bias.fill_(0.5)
        x_ref = torch.randn(64, 6)
        e_ref = head.embed(x_ref)
        sim = head.kappa * (e_ref @ head.prototypes.T)
        head.log_z.copy_(torch.logsumexp(sim, dim=0) - torch.log(torch.tensor(float(x_ref.size(0)))))

    lr = head.log_density_ratio(torch.randn(8, 6))
    assert float(lr.abs().max().item()) < 1e-5


def test_additive_fusion_is_strictly_invariant_to_missing_modalities() -> None:
    """Adding absent or silent modalities leaves log r_s^{fused} = sum_m log r_s^{(m)} bit-for-bit unchanged."""
    torch.manual_seed(2)
    h_vis = ModalityVMFHead(in_dim=12, sphere_dim=16, n_states=8, kappa=10.0)
    h_prop = ModalityVMFHead(in_dim=6, sphere_dim=16, n_states=8, kappa=10.0)
    h_touch = ModalityVMFHead(in_dim=6, sphere_dim=16, n_states=8, kappa=10.0)

    x_vis = torch.randn(5, 12)
    x_prop = torch.randn(5, 6)
    x_touch_silent = torch.zeros(5, 6)

    fused_2 = h_vis.log_density_ratio(x_vis) + h_prop.log_density_ratio(x_prop)
    fused_3 = fused_2 + h_touch.log_density_ratio(x_touch_silent)
    assert torch.allclose(fused_2, fused_3, atol=0.0, rtol=0.0)
