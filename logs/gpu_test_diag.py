"""Read-only diagnostics for the GPU-only test failures (no repo code edited).

(a) test_sbg_jepa_non_collapse_and_parity: loss_c for sphere and softmax, max|scores - scores[0]| and
    max|log_r| on x_const, on GPU and CPU (same setup as the test).
(b) test_qwen4_mlx_vlm_compat: (z_raw.dtype, diff, kl_err) from _probe_wbar on the test's lm_head, on GPU.
Usage: python -I logs/gpu_test_diag.py   (from the repo root)
"""
import math
import sys

sys.path.insert(0, ".")
import numpy as np
import mlx.core as mx
import mlx.nn as nn

import spherical_jepa as sj
import probe


def diag_a(device):
    mx.set_default_device(device)
    mx.random.seed(5)
    rng = np.random.default_rng(5)
    B, L, D, d, S, A = 4, 12, 16, 8, 16, 3
    for mode in ("sphere", "softmax"):
        m = sj.SphericalBeliefJEPA(obs_dim=D, emb_dim=d, n_actions=A, n_states=S, trans_mode=mode, kappa=6.0, seed=5)
        x_const = mx.ones((B, L, D), dtype=mx.float32)
        acts = mx.array(rng.integers(0, A, size=(B, L - 1), dtype=np.int32))
        rec = {}
        orig = m.log_density_ratios

        def wrapped(e_chunks, ref_e=None, _orig=orig):
            W = m.unit_prototypes()
            scores = m.kappa() * (e_chunks.reshape(-1, e_chunks.shape[-1]) @ W.T)
            out = _orig(e_chunks, ref_e=ref_e)
            rec["scores_spread"] = float(mx.max(mx.abs(scores - scores[0])).item())
            rec["log_r_max"] = float(mx.max(mx.abs(out)).item())
            return out

        m.log_density_ratios = wrapped
        loss_c, _, _ = m.forward_filter(x_const, acts)
        mx.eval(loss_c)
        print(f"(a) {str(device):10s} {mode:7s} loss_c={float(loss_c.item()):+.3e}  "
              f"max|scores-scores[0]|={rec['scores_spread']:.3e}  max|log_r|={rec['log_r_max']:.3e}")
        # consume the same rng draws as the test does after this point is not needed for (a)


def instrumented_probe_wbar(self):
    h_bf = (mx.random.normal((1, 4, self.d)) * 3.0).astype(mx.bfloat16)
    z_raw = self.lm_head(h_bf)
    diff = kl_err = float("nan")
    if z_raw.dtype == mx.float32:
        h_t = mx.random.normal((1, 4, self.d)).astype(mx.float32) * 3.0
        z_t = self.lm_head(h_t).astype(mx.float32)
        lp_t = nn.log_softmax(z_t, axis=-1)
        p_t = mx.exp(lp_t)
        neg_ent = mx.sum(p_t * lp_t, axis=-1)
        z0, (w_t,) = mx.vjp(lambda u: self.lm_head(u).astype(mx.float32), [mx.zeros_like(h_t)], [p_t])
        b_bar = mx.sum(p_t * z0[0], axis=-1)
        dot_exact = mx.sum(p_t * z_t, axis=-1)
        dot_wbar = mx.sum(h_t * w_t.astype(mx.float32), axis=-1) + b_bar
        self_kl = neg_ent + mx.logsumexp(z_t, axis=-1) - dot_wbar
        diff = float(mx.max(mx.abs(dot_exact - dot_wbar)).item())
        kl_err = float(mx.max(mx.abs(self_kl)).item())
    print(f"(b) {mx.default_device()} lm_head={type(self.lm_head).__name__} "
          f"z_raw.dtype={z_raw.dtype} diff={diff:.3e} kl_err={kl_err:.3e} (thresholds in probe.py: < 1e-3 each)")
    ORIG_PROBE(self)


if __name__ == "__main__":
    diag_a(mx.gpu)
    diag_a(mx.cpu)
    mx.set_default_device(mx.gpu)
    import pytest
    ORIG_PROBE = probe.BaseCache._probe_wbar
    probe.BaseCache._probe_wbar = instrumented_probe_wbar
    pytest.main(["-q", "-s", "-p", "no:cacheprovider", "tests/test_stage1.py::test_qwen4_mlx_vlm_compat"])
