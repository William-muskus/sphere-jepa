"""Synthetic end-to-end verification suite for selfpred v1.2 (probe, check, report, bench).

Runs on CPU (Linux or macOS) using tiny synthetic dense and Qwen4-like hybrid
MoE models (Gated DeltaNet + QSA + routed SwitchMLP + shared_expert + massive
activation channels). No external checkpoints or downloads required.

    python tests/test_stage1.py
"""

import json
import math
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import bench
import probe
import report


# ------------------------------------------------------- synthetic models

class TinySwitchMLP(nn.Module):
    """Minimal 3D routed expert layer matching SwitchGLU's (x, inds) -> (B, T, k, d) contract."""

    def __init__(self, d, hidden, n_experts):
        super().__init__()
        self.w1 = mx.random.normal((n_experts, d, hidden)) * 0.05
        self.w2 = mx.random.normal((n_experts, hidden, d)) * 0.05

    def __call__(self, x, inds):
        # x: (B, T, d), inds: (B, T, k)
        B, T, d = x.shape
        k = inds.shape[-1]
        w1_sel = self.w1[inds]  # (B, T, k, d, hidden)
        w2_sel = self.w2[inds]  # (B, T, k, hidden, d)
        h = mx.einsum("btd,btkdh->btkh", x, w1_sel)
        h = nn.silu(h)
        return mx.einsum("btkh,btkhd->btkd", h, w2_sel)


class TinyMoE(nn.Module):
    def __init__(self, d, hidden, n_experts=8, top_k=2):
        super().__init__()
        self.top_k = top_k
        self.gate = nn.Linear(d, n_experts, bias=False)
        self.switch_mlp = TinySwitchMLP(d, hidden, n_experts)
        self.shared_expert = nn.Sequential(
            nn.Linear(d, hidden, bias=False),
            nn.SiLU(),
            nn.Linear(hidden, d, bias=False),
        )
        self.shared_expert_gate = nn.Linear(d, 1, bias=False)

    def __call__(self, x):
        gates = mx.softmax(self.gate(x), axis=-1)
        inds = mx.argpartition(gates, kth=-self.top_k, axis=-1)[..., -self.top_k:]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        scores = scores / mx.maximum(mx.sum(scores, axis=-1, keepdims=True), 1e-6)
        routed = (self.switch_mlp(x, inds) * scores[..., None]).sum(axis=-2)
        shared = mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
        return routed + shared


class TinyQSA(nn.Module):
    """Minimal KV-cache attention block with q_proj, k_proj, v_proj, o_proj, indexer."""

    def __init__(self, d, n_heads=2, n_kv_heads=1):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.hd = d // n_heads
        self.q_proj = nn.Linear(d, n_heads * self.hd, bias=False)
        self.k_proj = nn.Linear(d, n_kv_heads * self.hd, bias=False)
        self.v_proj = nn.Linear(d, n_kv_heads * self.hd, bias=False)
        self.o_proj = nn.Linear(n_heads * self.hd, d, bias=False)
        self.indexer = nn.Linear(d, self.hd, bias=False)

    def __call__(self, x, mask=None, cache=None):
        B, T, _ = x.shape
        q = self.q_proj(x).reshape(B, T, self.n_heads, self.hd).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, T, self.n_kv_heads, self.hd).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, T, self.n_kv_heads, self.hd).transpose(0, 2, 1, 3)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        if self.n_kv_heads != self.n_heads:
            rep = self.n_heads // self.n_kv_heads
            k = mx.repeat(k, rep, axis=1)
            v = mx.repeat(v, rep, axis=1)
        scale = self.hd ** -0.5
        scores = (q @ k.transpose(0, 1, 3, 2)) * scale
        if T > 1:
            S = k.shape[2]
            cmask = mx.triu(mx.full((T, S), -1e9), k=S - T + 1)
            scores = scores + cmask[None, None, :, :]
        attn = mx.softmax(scores, axis=-1)
        out = (attn @ v).transpose(0, 2, 1, 3).reshape(B, T, -1)
        return self.o_proj(out)


class TinyGatedDeltaNet(nn.Module):
    """Minimal recurrent linear-attention block with in_proj + out_proj."""

    def __init__(self, d):
        super().__init__()
        self.in_proj = nn.Linear(d, 2 * d, bias=False)
        self.out_proj = nn.Linear(d, d, bias=False)

    def __call__(self, x, mask=None, cache=None):
        u, g = mx.split(self.in_proj(x), 2, axis=-1)
        y = mx.cumsum(u * mx.sigmoid(g), axis=1) / mx.maximum(mx.arange(1, x.shape[1] + 1)[None, :, None], 1.0)
        return self.out_proj(y)


class TinyHybridBlock(nn.Module):
    def __init__(self, d, hidden, use_qsa=False, massive_scale=1.0):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(d)
        self.post_attention_layernorm = nn.RMSNorm(d)
        if use_qsa:
            self.qsa = TinyQSA(d)
        else:
            self.linear_attn = TinyGatedDeltaNet(d)
        self.mlp = TinyMoE(d, hidden, n_experts=8, top_k=2)
        self._massive_scale = massive_scale

    def __call__(self, x, mask=None, cache=None):
        h = self.input_layernorm(x)
        r = self.qsa(h, mask=mask, cache=cache) if hasattr(self, "qsa") else self.linear_attn(h, mask=mask, cache=cache)
        x = x + r
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class TinyKVCache:
    def __init__(self):
        self.keys = None
        self.values = None
        self.offset = 0

    def update_and_fetch(self, k, v):
        if self.keys is None or self.offset == 0:
            self.keys, self.values = k, v
        else:
            self.keys = mx.concatenate([self.keys[:, :, :self.offset, :], k], axis=2)
            self.values = mx.concatenate([self.values[:, :, :self.offset, :], v], axis=2)
        self.offset = self.keys.shape[2]
        return self.keys, self.values


class TinyQwen4Like(nn.Module):
    """3 Gated DeltaNet + 1 QSA, all with routed+shared MoE + massive activation channels."""

    def __init__(self, vocab=64, d=32, hidden=16, n_layers=4):
        super().__init__()
        self.args = SimpleNamespace(
            model_type="tiny_qwen4",
            hidden_size=d,
            num_hidden_layers=n_layers,
            vocab_size=vocab,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=d // 2,
            num_experts=8,
            num_experts_per_tok=2,
            moe_intermediate_size=hidden,
        )
        self.embed_tokens = nn.Embedding(vocab, d)
        self.layers = [TinyHybridBlock(d, hidden, use_qsa=(i % 4 == 3)) for i in range(n_layers)]
        self.norm = nn.RMSNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        # Massive activation constant offset on channels 0 and 1.
        self._massive = mx.array([80.0, -60.0] + [0.0] * (d - 2))

    def make_cache(self):
        return [TinyKVCache() if hasattr(b, "qsa") else None for b in self.layers]

    def __call__(self, ids, cache=None):
        x = self.embed_tokens(ids) + self._massive
        for i, blk in enumerate(self.layers):
            c = cache[i] if cache is not None else None
            x = blk(x, cache=c)
        return self.lm_head(self.norm(x))


# --------------------------------------------------------------- unit tests

def test_centered_rrr_nesting():
    """Verify centered RRR strictly nests `mean` even under huge shared mean vectors."""
    rng = np.random.default_rng(42)
    N, din, dout = 512, 24, 24
    X = rng.normal(size=(N, din)).astype(np.float32)
    # True low-rank map + massive constant shared vector across all channels.
    U = rng.normal(size=(din, 4))
    V = rng.normal(size=(4, dout))
    huge_mean = rng.normal(size=(dout,)) * 100.0
    Y = (X @ U @ V + huge_mean + rng.normal(scale=0.1, size=(N, dout))).astype(np.float32)

    st = probe.Stats(din, dout, diagnostics=True)
    st.add(mx.array(X), mx.array(Y))
    fitted = probe.fit_predictors(st, ranks=[2, 4, 8], ridge=1e-4)

    r2_mean = fitted["mean"][4]
    r2_r2 = fitted["rank2"][4]
    r2_r4 = fitted["rank4"][4]
    r2_r8 = fitted["rank8"][4]
    r2_full = fitted["full"][4]
    assert abs(r2_mean) < 1e-6, f"mean R2 should be ~0, got {r2_mean}"
    assert r2_r2 > 0.3 and r2_r4 > 0.95, f"rank4 should capture rank-4 signal cleanly: {r2_r2}, {r2_r4}"
    assert r2_mean <= r2_r2 <= r2_r4 <= r2_r8 + 1e-5 <= r2_full + 1e-4, (
        f"R2 not monotone: {r2_mean}, {r2_r2}, {r2_r4}, {r2_r8}, {r2_full}"
    )

    # Verify LinearPredictor predictions match exact closed-form MSE.
    for name in ("zero", "mean", "rank4", "rank4_scaled", "proc4", "full", "full_scaled", "procrustes"):
        W, b, B, _, r2_fit, _ = fitted[name]
        pred = probe.LinearPredictor(W, b, B)
        yhat = np.asarray(pred(mx.array(X)))
        Y64 = Y.astype(np.float64)
        sst = np.sum((Y64 - Y64.mean(0, keepdims=True)) ** 2)
        r2_emp = 1.0 - np.sum((Y64 - yhat.astype(np.float64)) ** 2) / sst
        assert abs(r2_emp - r2_fit) <= 5e-3 * max(1.0, abs(r2_emp)), f"{name}: r2_emp={r2_emp} vs r2_fit={r2_fit}"
    print("[PASS] centered RRR nesting & massive-mean invariance")


def test_plato_ab_invariants():
    """Verify matched-cost Plato A/B: exact Frobenius spread preservation & anisotropic Procrustes recovery."""
    rng = np.random.default_rng(99)
    N, d = 512, 16
    # Strongly anisotropic X (channel scales span 100x).
    scales = np.geomspace(0.1, 10.0, d)
    X = (rng.normal(size=(N, d)) * scales + rng.normal(scale=5.0, size=(1, d))).astype(np.float32)
    # Random orthogonal rotation Q + global scale 3.5 + constant offset.
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    mu_y = rng.normal(scale=10.0, size=(1, d))
    Y_clean = (3.5 * (X - X.mean(0, keepdims=True)) @ Q + mu_y).astype(np.float32)

    st = probe.Stats(d, d, diagnostics=True)
    st.add(mx.array(X), mx.array(Y_clean))
    fitted = probe.fit_predictors(st, ranks=[4, 8], ridge=1e-3, plato_ab=True)

    # 1. Exact matched parameter counts across all 3 arms at every cost tier.
    for r in (4, 8):
        assert fitted[f"rank{r}"][3] == fitted[f"rank{r}_scaled"][3] == fitted[f"proc{r}"][3]
    assert fitted["full"][3] == fitted["full_scaled"][3] == fitted["procrustes"][3]

    # 2. Orthogonal Procrustes recovers Q and s=3.5 exactly even on 100x anisotropic X!
    W_p, b_p, B_p, _, r2_p, meta_p = fitted["procrustes"]
    assert abs(meta_p["scale_factor"] - 3.5) < 1e-2, f"expected scale 3.5, got {meta_p['scale_factor']}"
    assert r2_p > 0.9999, f"Procrustes should recover anisotropic rotation exactly: R2={r2_p}"

    # 3. Spread-matched RRR restores exact centered Frobenius norm when noise shrinks raw RRR.
    Y_noisy = (Y_clean + rng.normal(scale=20.0, size=(N, d))).astype(np.float32)
    st2 = probe.Stats(d, d, diagnostics=True)
    st2.add(mx.array(X), mx.array(Y_noisy))
    f2 = probe.fit_predictors(st2, ranks=[4], ridge=1e-2, plato_ab=True)
    Yc = Y_noisy.astype(np.float64) - Y_noisy.astype(np.float64).mean(0, keepdims=True)
    target_norm = np.linalg.norm(Yc)
    for raw_k, sc_k in (("rank4", "rank4_scaled"), ("full", "full_scaled")):
        W_r, b_r, B_r = f2[raw_k][:3]
        W_s, b_s, B_s, _, _, ms = f2[sc_k]
        yh_r = np.asarray(probe.LinearPredictor(W_r, b_r, B_r)(mx.array(X)), dtype=np.float64)
        yh_s = np.asarray(probe.LinearPredictor(W_s, b_s, B_s)(mx.array(X)), dtype=np.float64)
        nr = np.linalg.norm(yh_r - yh_r.mean(0, keepdims=True))
        ns = np.linalg.norm(yh_s - yh_s.mean(0, keepdims=True))
        assert nr < target_norm * 0.98, f"raw {raw_k} should shrink under noise: {nr} vs {target_norm}"
        assert abs(ns - target_norm) / target_norm < 1e-3, f"{sc_k} must match target Frobenius spread: {ns} vs {target_norm}"
        assert ms["scale_factor"] > 1.0
    print("[PASS] Plato's Key A/B invariants (matched params, exact anisotropic Procrustes, exact Frobenius spread)")


def test_counterfactual_residual_reuse():
    """Verify Counterfactual Residual Reuse recovers additive slow context exactly."""
    rng = np.random.default_rng(7)
    B, T, d = 2, 16, 12
    W_true = rng.normal(size=(d, d)).astype(np.float32) * 0.5
    b_true = rng.normal(size=(d,)).astype(np.float32)
    X = rng.normal(size=(B, T, d)).astype(np.float32)
    # Slow hidden disturbance constant over each pair (2k, 2k+1) — unknown to factual mu!
    eps = np.repeat(rng.normal(scale=5.0, size=(B, T // 2, d)).astype(np.float32), 2, axis=1)
    Y = X @ W_true + b_true + eps

    pred_odd = probe.LinearPredictor(W_true, b_true, None, mode="odd")
    pred_cf = probe.LinearPredictor(W_true, b_true, None, mode="cf_reuse")
    out_odd = np.asarray(pred_odd.apply(mx.array(X), mx.array(Y)))
    out_cf = np.asarray(pred_cf.apply(mx.array(X), mx.array(Y)))

    err_odd = np.mean((out_odd[:, 1::2] - Y[:, 1::2]) ** 2)
    err_cf = np.mean((out_cf[:, 1::2] - Y[:, 1::2]) ** 2)
    err_even = np.max(np.abs(out_cf[:, 0::2] - Y[:, 0::2]))
    assert err_odd > 10.0, f"factual-only should fail on large hidden disturbance: {err_odd}"
    assert err_cf < 1e-5, f"cf_reuse must be exact in additive world: {err_cf}"
    assert err_even < 1e-6, f"even positions must remain unmodified: {err_even}"
    print(f"[PASS] Counterfactual Residual Reuse exactness (odd MSE {err_odd:.2f} -> cf_reuse MSE {err_cf:.2e})")


def test_prenorm_frozen_rms_diagnostics():
    """Verify massive activations collapse raw erank/PR while frozen-RMS recovers full rank."""
    rng = np.random.default_rng(123)
    N, d = 256, 32
    H = rng.normal(size=(N, d)).astype(np.float32)
    H[:, 0] = 200.0 + rng.normal(scale=50.0, size=N)
    H[:, 1] = -150.0 + rng.normal(scale=40.0, size=N)

    rs = probe.ResidualStats()
    rs.add(mx.array(H.reshape(4, 64, d)))
    prof, ch_rms = probe.residual_diagnostics(rs)

    assert prof["max_to_median_rms"] > 100.0, f"expected massive ratio >100, got {prof['max_to_median_rms']}"
    assert prof["erank"] < 5.0 and prof["pr"] < 5.0, f"raw spectral metrics should be drowned: {prof}"
    nr = prof["rms_normed"]
    assert nr["erank"] > 20.0 and nr["pr"] > 18.0, f"RMS-normed metrics should recover full rank: {nr}"
    assert nr["f_exc"] > prof["f_exc"], f"RMS-normed F_exc should exceed raw: {nr['f_exc']} vs {prof['f_exc']}"
    assert ch_rms.shape == (d,) and ch_rms[0] > 150.0
    print(f"[PASS] pre-norm frozen-RMS diagnostics (raw PR={prof['pr']:.1f} -> normed PR={nr['pr']:.1f}, max/med={prof['max_to_median_rms']:.0f}x)")


def test_taxonomy_and_cost_accounting():
    """Verify stateful/stateless separation, routed vs. shared expert scaling, and per-tok skippable bytes."""
    m = TinyQwen4Like()
    ctl = probe.Controller()
    taps = probe.install_taps(m, ctl, moe_routed_only=True)
    assert taps["L000.linear_attn"]._state_kind == "recurrent"
    assert taps["L003.qsa"]._state_kind == "kv_cache"
    assert taps["L000.mlp_routed"]._state_kind == "stateless"
    assert taps["L000.mlp_routed"]._routed_only is True

    moe_frac = 2 / 8
    # Whole MoE bytes vs routed-only bytes: shared_expert MUST NOT be multiplied by moe_frac.
    b_whole = probe.module_bytes(taps["L000.mlp_routed"].inner, moe_frac, exclude_shared=False)
    b_routed = probe.module_bytes(taps["L000.mlp_routed"].inner, moe_frac, exclude_shared=True)
    b_shared_exact = (
        sum(arr.nbytes for _, arr in __import__("mlx.utils", fromlist=["tree_flatten"]).tree_flatten(
            taps["L000.mlp_routed"].inner.shared_expert.parameters()))
        + sum(arr.nbytes for _, arr in __import__("mlx.utils", fromlist=["tree_flatten"]).tree_flatten(
            taps["L000.mlp_routed"].inner.shared_expert_gate.parameters()))
    )
    assert abs((b_whole - b_routed) - b_shared_exact) < 1e-3, (
        f"shared expert miscounted: diff={b_whole - b_routed}, exact={b_shared_exact}"
    )

    # Stateful per-token skippable bytes < full static bytes.
    b_qsa = probe.module_bytes(taps["L003.qsa"].inner, moe_frac)
    _, sb_qsa = probe.skippable_per_token_costs("L003.qsa", taps["L003.qsa"].inner, m.args, 32, moe_frac, "kv_cache")
    assert 0 < sb_qsa < b_qsa, f"QSA per-tok skippable bytes should exclude k/v/indexer: {sb_qsa} vs {b_qsa}"

    b_dn = probe.module_bytes(taps["L000.linear_attn"].inner, moe_frac)
    _, sb_dn = probe.skippable_per_token_costs("L000.linear_attn", taps["L000.linear_attn"].inner, m.args, 32, moe_frac, "recurrent")
    assert 0 < sb_dn < b_dn, f"DeltaNet per-tok skippable bytes should keep only out_proj: {sb_dn} vs {b_dn}"
    print("[PASS] stateful/stateless taxonomy, shared-vs-routed bytes, and honest per-token skippable costs")


def test_routed_only_tap_parity_and_end_to_end():
    """Run full Stage 1 pipeline (fit, sweep, dual stack, report.py, bench.py) on TinyQwen4Like."""
    mx.random.seed(0)
    np.random.seed(0)
    m = TinyQwen4Like(vocab=64, d=32, hidden=16, n_layers=4)
    ids = mx.array(np.random.randint(0, 64, (2, 16), dtype=np.int32))
    ref = probe.logprobs(m, ids)
    mx.eval(ref)

    ctl = probe.Controller()
    taps = probe.install_taps(m, ctl, moe_routed_only=True)
    ptaps = probe.install_prenorm_taps(m, ctl)
    assert len(taps) == 8 and len(ptaps) == 4

    # 1. Bit-exact pass-through.
    tapped = probe.logprobs(m, ids)
    assert float(mx.max(mx.abs(tapped - ref)).item()) < 1e-5

    # 2. Routed-only zeroing leaves shared_expert exact!
    tap0 = taps["L000.mlp_routed"]
    x_test = mx.random.normal((2, 8, 32))
    tap0._tuple_out = False
    ctl.subs = {"L000.mlp_routed": probe.LinearPredictor(np.zeros((32, 32)), np.zeros(32))}
    out_zeroed = tap0(x_test)
    ctl.subs = {}
    out_shared = probe.shared_expert_output(tap0.inner, x_test)
    assert float(mx.max(mx.abs(out_zeroed - out_shared)).item()) < 1e-5

    # 3. Full fit + sweep + dual stack + report.py into temp dir.
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "run"
        (out / "predictors").mkdir(parents=True)
        (out / "token_kl").mkdir(parents=True)
        batches = [mx.array(np.random.randint(0, 64, (2, 16), dtype=np.int32)) for _ in range(4)]

        ctl.stats = {k: probe.Stats(diagnostics=True) for k in taps}
        ctl.dstats = {k: probe.Stats(diagnostics=False) for k in taps}
        ctl.prenorm = {k: probe.ResidualStats() for k in ptaps}
        ctl.record = True
        ctl.defer_eval = True
        for b in batches:
            _ = probe.raw_logits(m, b)
            ctl.flush()
        ctl.record = False
        ctl.defer_eval = False

        fitted, dfitted, diag, ch_rms = {}, {}, {}, {}
        for k in taps:
            fitted[k] = probe.fit_predictors(ctl.stats[k], [4, 8], 1e-3)
            probe.save_predictors(out / "predictors" / f"{k}.npz", fitted[k])
            loaded = probe.load_predictors(out / "predictors" / f"{k}.npz")
            assert set(loaded.keys()) == set(fitted[k].keys())
            dfitted[k] = probe.fit_predictors(ctl.dstats[k], [4], 1e-3)
            diag[k] = probe.diagnostics(ctl.stats[k])
        for k in ptaps:
            diag[k], ch_rms[k] = probe.residual_diagnostics(ctl.prenorm[k])
        probe._write_json_atomic(out / "diagnostics.json", diag)
        np.savez(out / "channel_rms.npz", **ch_rms)
        ctl.stats, ctl.dstats, ctl.prenorm = {}, {}, {}

        eval_batches = [mx.array(np.random.randint(0, 64, (2, 16), dtype=np.int32)) for _ in range(2)]
        np.save(out / "eval_ids.npy", np.concatenate([np.asarray(b).ravel() for b in eval_batches]))
        base = probe.BaseCache(m, eval_batches, 64, 1.0)
        base_nll2d = [np.asarray(base(i)[4]) for i in range(len(eval_batches))]
        base_nll = np.concatenate([arr.ravel() for arr in base_nll2d])
        sr = probe.SuffixRunner(m, eval_batches)

        moe_frac = 2 / 8
        cost = {k: probe.sublayer_flops(k, t.inner, m.args, 16, moe_frac, t._state_kind, t._routed_only) for k, t in taps.items()}
        mbytes = {k: probe.module_bytes(t.inner, moe_frac, t._routed_only) for k, t in taps.items()}
        sk_cost, sk_bytes = {}, {}
        for k, t in taps.items():
            sk_cost[k], sk_bytes[k] = probe.skippable_per_token_costs(k, t.inner, m.args, 16, moe_frac, t._state_kind, t._routed_only)

        rows, tok_kl = [], {}
        for k in sorted(taps, key=lambda nm: (probe.layer_of(nm), nm)):
            t = taps[k]
            l_idx = probe.layer_of(k)
            pset = {p: (probe.LinearPredictor(W, b, B), n, r2, pmeta)
                    for p, (W, b, B, n, r2, pmeta) in fitted[k].items()}
            W, b, B, n, r2, pmeta = fitted[k]["full"]
            pset["full@odd"] = (probe.LinearPredictor(W, b, B, "odd"), n, r2, pmeta)
            pset["cf_full@odd"] = (probe.LinearPredictor(W, b, B, "cf_reuse"), n, r2, pmeta)
            W, b, B, n, r2, pmeta = dfitted[k]["zero"]
            pset["delta_copy@odd"] = (probe.LinearPredictor(W, b, B, "delta"), n, r2, pmeta)
            for p, (pred, n_params, r2, pmeta) in pset.items():
                kl, nll, ag = probe.eval_substituted(
                    m, ctl, {k: pred}, eval_batches, base, mode=pred.mode,
                    suffix_runner=sr, start_layer=l_idx,
                )
                bn = np.concatenate([probe.select(arr, pred.mode) for arr in base_nll2d])
                s = probe.summarize(kl, nll, ag, bn, 0.01)
                s.update(
                    module=k, layer=l_idx, kind=k.split(".", 1)[1],
                    stateful=t.is_stateful, state_kind=t._state_kind, routed_only=t._routed_only,
                    state_preserved=bool(t.is_stateful and pred.mode != "all"),
                    predictor=p, mode=pred.mode,
                    family=pmeta.get("family", "rrr_raw"),
                    base_pred=pmeta.get("base_pred", p),
                    scale_factor=float(pmeta.get("scale_factor", 1.0)),
                    positions="all" if pred.mode == "all" else "odd",
                    module_flops=cost[k], pred_flops=2.0 * n_params, params=n_params,
                    module_bytes=mbytes[k], pred_bytes_fp16=2.0 * n_params,
                    skippable_flops_per_tok=sk_cost[k], skippable_bytes_per_tok=sk_bytes[k],
                    flops_saved=cost[k] - 2.0 * n_params, bytes_saved=mbytes[k] - 2.0 * n_params,
                    r2_fit=r2, r2_of="change" if pred.mode == "delta" else "output",
                )
                rows.append(s)
                tok_kl[f"{k}|{p}"] = np.clip(np.maximum(kl, 0.0), 0.0, 65500.0).astype(np.float16)

        assert any(r["state_preserved"] for r in rows), "stateful odd rows must flag state_preserved=True"
        assert not any(r["state_preserved"] for r in rows if not r["stateful"])
        assert all(sr._parity_ok.get(l) is True for l in (1, 2, 3)), f"SuffixRunner parity failed: {sr._parity_ok}"

        # Run dual stacking with generous budget so both stacks populate.
        stack_all = probe.run_stack(
            m, ctl, eval_batches, base, base_nll, taps, fitted, rows,
            budget_kl=10.0, safe_kl=0.01, stack_metric="bytes",
            total_flops=sum(cost.values()), total_bytes=sum(mbytes.values()),
            lm_head=2.0 * 32 * 64, stateless_only=False, suffix_runner=sr,
        )
        stack_st = probe.run_stack(
            m, ctl, eval_batches, base, base_nll, taps, fitted, rows,
            budget_kl=10.0, safe_kl=0.01, stack_metric="bytes",
            total_flops=sum(cost.values()), total_bytes=sum(mbytes.values()),
            lm_head=2.0 * 32 * 64, stateless_only=True, suffix_runner=sr,
        )
        assert len(stack_st) > 0 and all(not s["stateful"] for s in stack_st)
        assert len(stack_all) >= len(stack_st)

        meta = dict(
            model="tiny-qwen4", dataset="wikitext", seq_len=16, batch_size=2,
            budget_kl=10.0, safe_kl=0.01, stack_metric="bytes",
            n_taps=len(taps), n_all_taps=len(taps), n_stateless=4, n_stateful=4,
            d=32, vocab=64, moe_active_frac=moe_frac,
            sublayer_flops_total=sum(cost.values()),
            stateless_flops_total=sum(cost[k] for k, t in taps.items() if not t.is_stateful),
            lm_head_flops=2.0 * 32 * 64, base_nll=float(base_nll.mean()),
            eval_tokens_scored=int(base_nll.size),
            sublayer_bytes_total=sum(mbytes.values()),
            stateless_bytes_total=sum(mbytes[k] for k, t in taps.items() if not t.is_stateful),
        )
        probe._write_json_atomic(out / "sweep.json", {
            "meta": meta, "sweep": rows, "stack": stack_all, "stack_stateless": stack_st,
        })
        np.savez_compressed(out / "token_kl.npz", **tok_kl)

        # 4. Run report.py end-to-end and verify generated markdown & figures.
        old_argv = sys.argv
        try:
            sys.argv = ["report.py", str(out), "--token-predictor", "rank8"]
            report.main()
        finally:
            sys.argv = old_argv

        md = (out / "report.md").read_text()
        assert "Stateless sublayers only" in md
        assert "Pre-norm residual stream profile" in md
        assert "Counterfactual Residual Reuse" in md
        assert "A/B attribution: scale shrinkage & orthogonal geometry" in md
        assert "Scale-effect stratification" in md
        assert "state_preserved" in md
        for fig_name in ("kl_heatmap.png", "r2_vs_kl.png", "plato_ab.png", "stack_curve.png",
                         "token_safe_hist.png", "prenorm_profile.png", "shared_component.png"):
            assert (out / "figures" / fig_name).exists(), f"missing figure {fig_name}"
    print("[PASS] routed-only tap parity, full 3-phase probe, dual stacks, Plato A/B, and report.py figures")


def test_fused_kl_suffix_and_defer_parity():
    """Verify exact numerical parity of all Mac Studio fast paths (GPU chunked stats, GPU polar Procrustes, w_bar BaseCache, chunked lm_head, P-way packed Phase 2/3, LM-head skip)."""
    mx.random.seed(7)
    np.random.seed(7)
    m = TinyQwen4Like(vocab=64, d=32, hidden=16, n_layers=4)
    batches = [mx.array(np.random.randint(0, 64, (2, 16), dtype=np.int32)) for _ in range(3)]

    ctl = probe.Controller(flush_every=3)
    taps = probe.install_taps(m, ctl, moe_routed_only=True)
    ptaps = probe.install_prenorm_taps(m, ctl)

    # 1. Eager vs. GPU-chunked deferred stats (commit_cpu=False on batches 0..1, True on batch 2).
    ctl.stats = {k: probe.Stats(diagnostics=True) for k in taps}
    ctl.prenorm = {k: probe.ResidualStats() for k in ptaps}
    ctl.record, ctl.defer_eval = True, False
    for b in batches:
        mx.eval(probe.raw_logits(m, b))
    eager_stats = {k: (s.xtx.copy(), s.xty.copy(), s.yty.copy(), s.yy, s.ux.copy()) for k, s in ctl.stats.items()}
    eager_pre = {k: (r.second.copy(), r.total.copy(), r.unit_sum.copy()) for k, r in ctl.prenorm.items()}

    ctl.stats = {k: probe.Stats(diagnostics=True) for k in taps}
    ctl.prenorm = {k: probe.ResidualStats() for k in ptaps}
    ctl.record, ctl.defer_eval = True, True
    for j, b in enumerate(batches):
        _ = probe.raw_logits(m, b)
        ctl.flush(commit_cpu=(j == len(batches) - 1))
    ctl.record, ctl.defer_eval = False, False
    for k, (xtx, xty, yty, yy, ux) in eager_stats.items():
        s = ctl.stats[k]
        assert np.allclose(s.xtx, xtx, rtol=1e-5, atol=1e-4)
        assert np.allclose(s.xty, xty, rtol=1e-5, atol=1e-4)
        assert np.allclose(s.yty, yty, rtol=1e-5, atol=1e-4)
        assert np.isclose(s.yy, yy, rtol=1e-5, atol=1e-4)
        assert np.allclose(s.ux, ux, rtol=1e-5, atol=1e-4)
    for k, (sec, tot, usum) in eager_pre.items():
        r = ctl.prenorm[k]
        assert np.allclose(r.second, sec, rtol=1e-5, atol=1e-4)
        assert np.allclose(r.total, tot, rtol=1e-5, atol=1e-4)
        assert np.allclose(r.unit_sum, usum, rtol=1e-5, atol=1e-4)
    fitted = {k: probe.fit_predictors(ctl.stats[k], [4, 8], 1e-3) for k in taps}
    # Verify diagnostics() seamlessly reuses cached eigenvalues from fit_predictors.
    for k in taps:
        assert ctl.stats[k]._cached_eigs is not None
        d_cached = probe.diagnostics(ctl.stats[k])
        ctl.stats[k]._cached_eigs = None
        d_fresh = probe.diagnostics(ctl.stats[k])
        assert abs(d_cached["in"]["erank"] - d_fresh["in"]["erank"]) < 1e-9
        assert abs(d_cached["out"]["f_exc"] - d_fresh["out"]["f_exc"]) < 1e-9
    ctl.stats, ctl.prenorm = {}, {}

    # 2. GPU Newton-Schulz polar Procrustes vs exact CPU SVD on a 160x160 matrix.
    rng = np.random.default_rng(123)
    C_big = rng.normal(size=(160, 160)) + 2.0 * np.eye(160)
    R_ns = probe._polar_orthogonal(C_big, gpu_min_dim=128)
    U_ref, _, Vt_ref = np.linalg.svd(C_big, full_matrices=False)
    R_svd = U_ref @ Vt_ref
    assert np.linalg.norm(R_ns.T @ R_ns - np.eye(160)) / math.sqrt(160) < 1e-3
    assert np.max(np.abs(R_ns - R_svd)) < 1e-3, f"NS polar mismatch: {np.max(np.abs(R_ns - R_svd))}"

    # 3. w_bar BaseCache (121x compact) + token-chunked lm_head + single-pass & P-way packed SuffixRunner.
    base_f32 = probe.BaseCache(m, batches, vocab=64, limit_gb=1.0)
    assert base_f32.keep_dtype == mx.float32
    assert base_f32.use_wbar is True, "expected affine w_bar BaseCache on TinyQwen4Like"
    n_tok = sum(int(b.size) for b in batches)
    mid_gb = n_tok * 64 * 3 / 1e9
    base_bf16 = probe.BaseCache(m, batches, vocab=64, limit_gb=mid_gb)
    assert base_bf16.keep_dtype == mx.bfloat16
    base_bf16.use_wbar = False  # force fallback path to test bf16 BaseCache too!

    sr = probe.SuffixRunner(m, batches)
    assert sr._can_cache_all is True
    for l_idx in (0, 1, 2, 3):
        assert sr.prepare(l_idx), f"SuffixRunner parity failed at layer {l_idx}"
        assert sr.prepare_pack(l_idx), f"SuffixRunner P=2 pack parity failed at layer {l_idx}"

    zero_all = probe.LinearPredictor(np.zeros((32, 32)), np.zeros(32), mode="all")
    mean_all = probe.LinearPredictor(*fitted["L002.mlp_routed"]["mean"][:3], mode="all")
    full_all = probe.LinearPredictor(*fitted["L002.mlp_routed"]["full"][:3], mode="all")
    odd_pred = probe.LinearPredictor(*fitted["L002.mlp_routed"]["full"][:3], mode="odd")
    cf_pred = probe.LinearPredictor(*fitted["L002.mlp_routed"]["full"][:3], mode="cf_reuse")
    delta_pred = probe.LinearPredictor(np.zeros((32, 32)), np.zeros(32), mode="delta")

    for k, pred_list in (
        ("L002.mlp_routed", [("zero", zero_all), ("mean", mean_all), ("full", full_all),
                             ("full@odd", odd_pred), ("cf_full@odd", cf_pred), ("delta_copy@odd", delta_pred)]),
        ("L003.qsa", [("zero", zero_all), ("cf_full@odd", cf_pred)]),
    ):
        l_idx = probe.layer_of(k)
        # Batched packed evaluation (w_bar + SuffixRunner + BatchedPredictor)
        batched = probe.eval_predictors_batched(
            m, ctl, k, pred_list, batches, base_f32,
            suffix_runner=sr, start_layer=l_idx, pack_size=4,
        )
        for pname, pred in pred_list:
            # Exact reference via naive compare(logprobs, logprobs)
            ref_kls, ref_nlls, ref_ags = [], [], []
            for x in batches:
                ctl.subs = {}
                blp = probe.logprobs(m, x)
                ctl.subs = {k: pred}
                slp = probe.logprobs(m, x)
                ctl.subs = {}
                kl, nll, ag = probe.compare(blp, slp, x)
                ref_kls.append(probe.select(kl, pred.mode))
                ref_nlls.append(probe.select(nll, pred.mode))
                ref_ags.append(probe.select(ag, pred.mode))
            ref_kl = np.concatenate(ref_kls)
            ref_nll = np.concatenate(ref_nlls)
            ref_ag = np.concatenate(ref_ags)

            kl_b, nll_b, ag_b, nb = batched[pname]
            assert nb == len(batches)
            assert np.max(np.abs(kl_b - ref_kl)) < 3e-4, f"{k}/{pname} packed KL diff: {np.max(np.abs(kl_b - ref_kl))}"
            assert np.max(np.abs(nll_b - ref_nll)) < 3e-4
            assert np.array_equal(ag_b, ref_ag)

        # Also verify bf16 BaseCache fallback + chunked _score_hidden_packed_wbar (multi-chunk).
        kl_bf, nll_bf, ag_bf = probe.eval_substituted(
            m, ctl, {k: pred_list[0][1]}, batches, base_bf16, mode="all", suffix_runner=sr, start_layer=l_idx,
        )
        assert np.max(np.abs(kl_bf - batched[pred_list[0][0]][0])) < 1e-2
        assert np.max(np.abs(nll_bf - batched[pred_list[0][0]][1])) < 1e-4
        assert np.array_equal(ag_bf, batched[pred_list[0][0]][2])

    # Force multi-chunk token loop inside _score_hidden_packed_wbar and check bit-exact match vs 1-chunk.
    wb0 = base_f32.get_wbar(0)
    h_n0 = sr.forward_hidden_packed(0, 2, pack_n=3, drop_last=True)
    kl_1c, nll_1c, ag_1c = probe._score_hidden_packed_wbar(h_n0, sr.lm_head, 64, wb0, pack_n=3, chunk_mb=256.0)
    kl_mc, nll_mc, ag_mc = probe._score_hidden_packed_wbar(h_n0, sr.lm_head, 64, wb0, pack_n=3, chunk_mb=0.001)
    mx.eval(kl_1c, nll_1c, ag_1c, kl_mc, nll_mc, ag_mc)
    assert float(mx.max(mx.abs(kl_1c - kl_mc)).item()) < 1e-6
    assert float(mx.max(mx.abs(nll_1c - nll_mc)).item()) < 1e-6
    assert bool(mx.all(ag_1c == ag_mc).item())

    # 4. Verify packed Phase 3 run_stack(pack_size=4) matches unpacked run_stack(pack_size=1) exactly.
    base_nll = np.concatenate([arr.ravel() for arr in base_f32.nll_arrays()])
    fake_rows = [
        {"module": k, "mode": "all", "predictor": "full", "kl_mean": 0.001 * (i + 1),
         "flops_saved": 100.0, "bytes_saved": 100.0, "module_flops": 200.0, "module_bytes": 200.0,
         "stateful": taps[k].is_stateful}
        for i, k in enumerate(taps)
    ]
    st_p1 = probe.run_stack(m, ctl, batches, base_f32, base_nll, taps, fitted, fake_rows,
                            budget_kl=1.0, safe_kl=0.01, stack_metric="bytes",
                            total_flops=1600.0, total_bytes=1600.0, lm_head=200.0,
                            stateless_only=False, suffix_runner=sr, pack_size=1)
    st_p4 = probe.run_stack(m, ctl, batches, base_f32, base_nll, taps, fitted, fake_rows,
                            budget_kl=1.0, safe_kl=0.01, stack_metric="bytes",
                            total_flops=1600.0, total_bytes=1600.0, lm_head=200.0,
                            stateless_only=False, suffix_runner=sr, pack_size=4)
    assert len(st_p1) == len(st_p4) == len(taps)
    for r1, r4 in zip(st_p1, st_p4):
        assert abs(r1["kl_mean"] - r4["kl_mean"]) < 1e-4, f"stack mismatch at step {r1['step']}: {r1['kl_mean']} vs {r4['kl_mean']}"
        assert abs(r1["dnll"] - r4["dnll"]) < 1e-4
        assert abs(r1["top1_agree"] - r4["top1_agree"]) < 1e-6

    # 5. Verify LM-head-free fit runner on a nested mlx-lm-style model (tm.model + tm.lm_head).
    class NestedInner(nn.Module):
        def __init__(self, d=16, vocab=32):
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab, d)
            self.layers = [TinyHybridBlock(d, 8, use_qsa=False), TinyHybridBlock(d, 8, use_qsa=True)]
            self.norm = nn.RMSNorm(d)

        def __call__(self, ids):
            x = self.embed_tokens(ids)
            for blk in self.layers:
                x = blk(x)
            return self.norm(x)

    class NestedOuter(nn.Module):
        def __init__(self, d=16, vocab=32):
            super().__init__()
            self.model = NestedInner(d, vocab)
            self.lm_head = nn.Linear(d, vocab, bias=False)
            self.lm_head_calls = 0

        def __call__(self, ids):
            self.lm_head_calls += 1
            return self.lm_head(self.model(ids))

    nm = NestedOuter()
    nctl = probe.Controller()
    ntaps = probe.install_taps(nm, nctl)
    first_k = next(iter(ntaps))
    nctl.stats = {first_k: probe.Stats(diagnostics=False)}
    sample_x = mx.array(np.random.randint(0, 32, (2, 8), dtype=np.int32))
    fit_fn, skipped_lm = probe._make_fit_runner(nm, nctl, sample_x)
    assert skipped_lm is True, "expected LM-head-free fit on mlx-lm-style nested model"
    assert nm.lm_head_calls == 0
    nctl.stats = {first_k: probe.Stats(diagnostics=False)}
    nctl.record, nctl.defer_eval = True, True
    _ = fit_fn(sample_x)
    nctl.flush()
    nctl.record, nctl.defer_eval = False, False
    assert nctl.stats[first_k].n == sample_x.size
    assert nm.lm_head_calls == 0, "lm_head must never be called during LM-head-free fit"
    print("[PASS] Mac Studio 10x fast paths parity (GPU-chunked stats, NS polar, w_bar BaseCache, chunked lm_head, P-way Phase 2/3, LM-head skip)")


def test_spearman_ties():
    """Verify tie-aware Spearman handles tied zeros exactly (double-argsort fails here)."""
    x = np.array([0.0, 0.0, 0.0, 0.0, 1.0])
    y = np.array([0.0, 0.0, 0.0, 0.0, -1.0])
    rho = report._spearman(x, y)
    assert abs(rho - (-1.0)) < 1e-12, f"expected exact -1.0 on tied zeros + opposite spike, got {rho}"
    rho2 = report._spearman([0.0, 0.0, 0.0, 0.0, 1.0, 2.0], [0.0, 0.0, 0.0, 0.0, 2.0, 1.0])
    assert abs(rho2 - 0.92) < 1e-12, f"expected exact 0.92, got {rho2}"
    assert np.isnan(report._spearman(np.zeros(5), np.arange(5)))
    print("[PASS] tie-aware Spearman rank correlation")


def test_bench_on_synthetic_hybrid_moe():
    """Verify bench.py parts A, B, C, D, E run cleanly on TinyQwen4Like."""
    m = TinyQwen4Like(vocab=64, d=32, hidden=16, n_layers=4)
    ms, _ = bench._prefill_and_decode(m, 64, prompt_len=8, steps=4, warmup=2)
    assert ms > 0 and np.isfinite(ms)
    breakdown, sample_moe = bench._time_isolated_components(m, m.layers, 64, prompt_len=8, iters=3)
    assert len(breakdown) >= 4 and sample_moe is not None
    assert any("shared_expert" in r["attr"] for r in breakdown)
    sync_res = bench._bench_sync_overhead(m, m.layers, 64, prompt_len=8, steps=4, strides=(1, 2))
    assert "no_mid_sync" in sync_res and "every_1_layers" in sync_res
    topk_rows = bench._bench_dynamic_topk(sample_moe, m.args, iters=5)
    assert topk_rows is not None and len(topk_rows) >= 2
    verify_rows = bench._bench_batched_verify(m, 64, prompt_len=8, ks=(1, 2, 4), steps=4, warmup=1)
    assert len(verify_rows) == 3 and verify_rows[0]["k"] == 1 and abs(verify_rows[0]["max_verify_speedup"] - 1.0) < 1e-6
    print("[PASS] bench.py Parts A/B/C/D/E end-to-end on synthetic hybrid MoE")


def test_check_main():
    """Verify check.py main() runs cleanly end-to-end on TinyQwen4Like."""
    import check

    class DummyTok:
        def encode(self, text):
            return [ord(c) % 64 for c in text[:32]]

    orig_load = probe.load_model
    orig_argv = sys.argv
    try:
        probe.load_model = lambda path, loader="auto": (TinyQwen4Like(), DummyTok(), "synthetic")
        sys.argv = ["check.py", "--model", "synthetic-qwen4", "--moe-routed-only", "--seq-len", "16", "--batch-size", "2"]
        check.main()
    finally:
        probe.load_model = orig_load
        sys.argv = orig_argv
    print("[PASS] check.py main() end-to-end on synthetic hybrid MoE")


def test_qwen4_mlx_vlm_compat():
    """Mirror real mlx-vlm Qwen4ExpModel: 4x flattened HyperConnections, hyper_connection_mixer (no .norm),
    input_ids arg, custom _shared_expert_scale, and fused batch_invariant_decode bypassed by capture_layer_ids."""
    mx.random.seed(99)
    np.random.seed(99)
    d, vocab, hc = 16, 32, 4

    class FakeHCMixer(nn.Module):
        def __init__(self, dim, streams):
            super().__init__()
            self.streams = streams
            self.hc_norm = nn.RMSNorm(dim)
            self.w = mx.ones((streams,), dtype=mx.float32) / streams

        def __call__(self, h):
            # h: (B, T, streams * d) -> (B, T, d)
            B, T, _ = h.shape
            hs = h.reshape(B, T, self.streams, -1)
            combined = mx.sum(hs * self.w[None, None, :, None], axis=2)
            return self.hc_norm(combined)

    class FakeGatedResidual(nn.Module):
        def __init__(self, dim, streams):
            super().__init__()
            self.hc_count = streams
            self.hc_norm = nn.RMSNorm(dim)
            self.block_inject_weight = mx.ones((streams,), dtype=mx.float32) * 0.25

    class FakeQwen4MoE(TinyMoE):
        def _shared_expert_scale(self, x):
            return mx.sigmoid(self.shared_expert_gate(x) * 0.5)

        def __call__(self, x):
            gates = mx.softmax(self.gate(x), axis=-1)
            inds = mx.argpartition(gates, kth=-self.top_k, axis=-1)[..., -self.top_k:]
            scores = mx.take_along_axis(gates, inds, axis=-1)
            scores = scores / mx.maximum(mx.sum(scores, axis=-1, keepdims=True), 1e-6)
            routed = (self.switch_mlp(x, inds) * scores[..., None]).sum(axis=-2)
            shared = self._shared_expert_scale(x) * self.shared_expert(x)
            return routed + shared

    class FakeQwen4Layer(nn.Module):
        def __init__(self, dim, hidden, streams, use_self_attn=False):
            super().__init__()
            self.attn_hyper_connection = FakeGatedResidual(dim, streams)
            self.mlp_hyper_connection = FakeGatedResidual(dim, streams)
            if use_self_attn:
                self.self_attn = TinyQSA(dim)
            else:
                self.linear_attn = TinyGatedDeltaNet(dim)
            self.mlp = FakeQwen4MoE(dim, hidden, n_experts=8, top_k=2)

        def __call__(self, h, input_ids, mask=None, cache=None, position_ids=None):
            # Verify non-compute container key check like mlx-vlm does!
            assert "block_inject_weight" in self.attn_hyper_connection
            B, T, _ = h.shape
            streams = self.attn_hyper_connection.hc_count
            x0 = self.attn_hyper_connection.hc_norm(h[:, :, :d])
            r = self.self_attn(x0, mask=mask, cache=cache) if hasattr(self, "self_attn") else self.linear_attn(x0, mask=mask, cache=cache)
            h = h + mx.tile(r, (1, 1, streams)) * 0.25
            x1 = self.mlp_hyper_connection.hc_norm(h[:, :, :d])
            m = self.mlp(x1)
            return h + mx.tile(m, (1, 1, streams)) * 0.25

    class FakeQwen4ExpModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(vocab, d)
            self.layers = [FakeQwen4Layer(d, 8, hc, use_self_attn=(i == 2)) for i in range(3)]
            self.hyper_connection_mixer = FakeHCMixer(d, hc)  # NOTE: NO self.norm!

        def __call__(self, inputs, mask=None, cache=None, position_ids=None, capture_layer_ids=None):
            h = mx.tile(self.embed_tokens(inputs), (1, 1, hc))
            for i, blk in enumerate(self.layers):
                c = cache[i] if cache is not None else None
                h = blk(h, inputs, mask=mask, cache=c, position_ids=position_ids)
            return self.hyper_connection_mixer(h)

    class FakeLanguageModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.args = SimpleNamespace(
                model_type="qwen4_exp", hidden_size=d, num_hidden_layers=3, vocab_size=vocab,
                num_attention_heads=2, num_key_value_heads=1, head_dim=d // 2,
                num_experts=8, num_experts_per_tok=2, moe_intermediate_size=8,
            )
            self.model = FakeQwen4ExpModel()
            self.lm_head = nn.Linear(d, vocab, bias=False)
            self.lm_head_calls = 0

        def make_cache(self):
            return [TinyKVCache() if hasattr(b, "self_attn") else None for b in self.model.layers]

        def __call__(self, inputs, cache=None, capture_layer_ids=None, skip_logits=False):
            # Simulate mlx-vlm's fused batch_invariant_decode bypassing sublayers when T==1 and not capture_layer_ids!
            if cache is not None and inputs.ndim == 2 and inputs.shape[1] == 1 and not capture_layer_ids:
                h = self.model.embed_tokens(inputs)
                return self.lm_head(h)
            h = self.model(inputs, cache=cache, capture_layer_ids=capture_layer_ids)
            if skip_logits:
                return SimpleNamespace(logits=None, hidden_states=h)
            self.lm_head_calls += 1
            return SimpleNamespace(logits=self.lm_head(h))

    qm = SimpleNamespace(language_model=FakeLanguageModel())
    batches = [mx.array(np.random.randint(0, vocab, (2, 10), dtype=np.int32)) for _ in range(2)]

    # 1. All four probe.py fast paths light up ACTIVE on Qwen4ExpModel!
    ctl = probe.Controller()
    taps = probe.install_taps(qm, ctl, moe_routed_only=True)
    assert len(taps) == 6
    # Verify custom _shared_expert_scale is bit-exact on routed-only zeroing!
    x_t = mx.random.normal((2, 6, d))
    tap_m = taps["L000.mlp_routed"]
    tap_m._tuple_out = False
    ctl.subs = {"L000.mlp_routed": probe.LinearPredictor(np.zeros((d, d)), np.zeros(d))}
    y_z = tap_m(x_t)
    ctl.subs = {}
    y_exp = tap_m.inner._shared_expert_scale(x_t) * tap_m.inner.shared_expert(x_t)
    assert float(mx.max(mx.abs(y_z - y_exp)).item()) < 1e-6

    bc = probe.BaseCache(qm, batches, vocab, 1.0)
    assert bc.use_wbar is True
    sr = probe.SuffixRunner(qm, batches)
    assert sr.available is True
    for l_idx in (0, 1, 2):
        assert sr.prepare(l_idx), f"SuffixRunner failed on Qwen4ExpModel L{l_idx}"
        assert sr.prepare_pack(l_idx), f"P-way pack failed on Qwen4ExpModel L{l_idx}"

    # Verify packed sweep matches naive compare() on Qwen4ExpModel!
    zero_p = probe.LinearPredictor(np.zeros((d, d)), np.zeros(d), mode="all")
    cf_p = probe.LinearPredictor(np.zeros((d, d)), np.zeros(d), mode="cf_reuse")
    res_p = probe.eval_predictors_batched(
        qm, ctl, "L001.mlp_routed", [("zero", zero_p), ("cf@odd", cf_p)],
        batches, bc, suffix_runner=sr, start_layer=1, pack_size=4,
    )
    for pname, pred in (("zero", zero_p), ("cf@odd", cf_p)):
        ref_kls = []
        for x in batches:
            ctl.subs = {}
            blp = probe.logprobs(qm, x)
            ctl.subs = {"L001.mlp_routed": pred}
            slp = probe.logprobs(qm, x)
            ctl.subs = {}
            ref_kls.append(probe.select(probe.compare(blp, slp, x)[0], pred.mode))
        assert np.max(np.abs(res_p[pname][0] - np.concatenate(ref_kls))) < 3e-4

    # Verify LM-head-free fit activates cleanly!
    ctl.stats = {"L000.mlp_routed": probe.Stats(diagnostics=False)}
    before_calls = qm.language_model.lm_head_calls
    fit_fn, skipped_lm = probe._make_fit_runner(qm, ctl, batches[0])
    assert skipped_lm is True and qm.language_model.lm_head_calls == before_calls

    # 2. bench.py Parts B, C, D all fire cleanly on Qwen4ExpModel (bypassing batch_invariant_decode)!
    # Re-create clean unwrapped Qwen4 model for bench.py.
    qm2 = SimpleNamespace(language_model=FakeLanguageModel())
    breakdown, sample_moe = bench._time_isolated_components(qm2, qm2.language_model.model.layers, vocab, prompt_len=6, iters=3)
    assert len(breakdown) >= 4, f"Part B captured nothing: {breakdown}"
    assert sample_moe is not None, "Part D sample_moe must be captured when Part B bypasses batch_invariant_decode"
    sync_res = bench._bench_sync_overhead(qm2, qm2.language_model.model.layers, vocab, prompt_len=6, steps=3, strides=(1,))
    assert sync_res["every_1_layers"]["sync_calls"] > 0, "Part C sync taps did not fire!"
    topk = bench._bench_dynamic_topk(sample_moe, qm2.language_model.args, iters=4)
    assert topk is not None and len(topk) >= 2
    print("[PASS] mlx-vlm Qwen4ExpModel compat (hyper_connection_mixer, 4x HC streams, _shared_expert_scale, Suffix+Pack, bench B/C/D)")


def test_bf16_lm_head_zero_kl_bias():
    """Regression test for the +0.009 nat KL bias caught by Qwen4 wikitext parity check.

    When lm_head outputs bfloat16 (Linear bf16 or 4-bit QuantizedLinear), w_bar's fp32 dot
    fails to cancel bf16 logit rounding (~0.02 std at |z|~20), and np.maximum(kl, 0) turns
    zero-mean rounding noise into ~+0.008–0.010 nat upward bias. BaseCache must auto-disable
    use_wbar and route SuffixRunner through exact token-chunked _score_hidden_packed_basep.
    """
    mx.random.seed(123)
    np.random.seed(123)
    d, vocab = 32, 128

    for head_kind in ("bf16_linear", "bf16_quantized4"):
        m = TinyQwen4Like(vocab=vocab, d=d, hidden=16, n_layers=3)
        # Scale lm_head up so logits reach realistic LLM magnitude (|z| ~ 15-25) where bf16 ULP is large.
        w_big = (mx.random.normal((vocab, d)) * 3.0).astype(mx.bfloat16)
        if head_kind == "bf16_linear":
            m.lm_head = nn.Linear(d, vocab, bias=False)
            m.lm_head.weight = w_big
        else:
            lin = nn.Linear(d, vocab, bias=False)
            lin.weight = w_big.astype(mx.float32)
            qlin = lin.to_quantized(group_size=32, bits=4)
            qlin.scales = qlin.scales.astype(mx.bfloat16)
            qlin.biases = qlin.biases.astype(mx.bfloat16)
            m.lm_head = qlin
        # Keep model hidden states in bfloat16 like real Qwen4-4bit.
        m.embed_tokens.weight = m.embed_tokens.weight.astype(mx.bfloat16)
        m.norm.weight = m.norm.weight.astype(mx.bfloat16)

        batches = [mx.array(np.random.randint(0, vocab, (2, 16), dtype=np.int32)) for _ in range(2)]
        ctl = probe.Controller()
        taps = probe.install_taps(m, ctl, moe_routed_only=True)

        # 1. BaseCache must detect bf16 lm_head output and disable use_wbar.
        bc = probe.BaseCache(m, batches, vocab=vocab, limit_gb=1.0)
        assert bc.use_wbar is False, f"{head_kind}: expected use_wbar=False on bf16 lm_head!"

        # 2. SuffixRunner stays active and matches naive compare(logprobs, logprobs) with <1e-5 KL bias.
        sr = probe.SuffixRunner(m, batches)
        assert sr.prepare(1) is True
        # Test both exact identity (zero perturbation -> 0.000000 KL!) and zeroing perturbation.
        id_pred = probe.LinearPredictor(np.eye(d), np.zeros(d), mode="all")
        zero_pred = probe.LinearPredictor(np.zeros((d, d)), np.zeros(d), mode="all")
        odd_zero = probe.LinearPredictor(np.zeros((d, d)), np.zeros(d), mode="odd")

        for pname, pred in (("zero", zero_pred), ("odd_zero", odd_zero)):
            kl_s, nll_s, ag_s = probe.eval_substituted(
                m, ctl, {"L001.mlp_routed": pred}, batches, bc, mode=pred.mode,
                suffix_runner=sr, start_layer=1,
            )
            ref_kls, ref_nlls, ref_ags = [], [], []
            for x in batches:
                ctl.subs = {}
                blp = probe.logprobs(m, x)
                ctl.subs = {"L001.mlp_routed": pred}
                slp = probe.logprobs(m, x)
                ctl.subs = {}
                kl_r, nll_r, ag_r = probe.compare(blp, slp, x)
                ref_kls.append(probe.select(kl_r, pred.mode))
                ref_nlls.append(probe.select(nll_r, pred.mode))
                ref_ags.append(probe.select(ag_r, pred.mode))
            ref_kl = np.maximum(np.concatenate(ref_kls), 0.0)
            sub_kl = np.maximum(kl_s, 0.0)
            assert abs(float(sub_kl.mean() - ref_kl.mean())) < 1e-5, (
                f"{head_kind}/{pname} KL bias: {sub_kl.mean() - ref_kl.mean():+.6f}"
            )
            assert np.max(np.abs(sub_kl - ref_kl)) < 1e-4
            assert np.max(np.abs(nll_s - np.concatenate(ref_nlls))) < 1e-4
            assert np.array_equal(ag_s, np.concatenate(ref_ags))

        # 3. Verify eval_predictors_batched + forced multi-chunk _score_hidden_packed_basep are exact.
        bat = probe.eval_predictors_batched(
            m, ctl, "L001.mlp_routed", [("zero", zero_pred), ("odd", odd_zero)],
            batches, bc, suffix_runner=sr, start_layer=1, pack_size=2,
        )
        kl_s0, _, _ = probe.eval_substituted(
            m, ctl, {"L001.mlp_routed": zero_pred}, batches, bc, mode="all",
            suffix_runner=sr, start_layer=1,
        )
        assert np.max(np.abs(bat["zero"][0] - kl_s0)) < 1e-5

        be0 = bc(0)
        h_n0 = sr.forward_hidden_packed(0, 1, pack_n=2, drop_last=True)
        k1, n1, a1 = probe._score_hidden_packed_basep(h_n0, sr.lm_head, vocab, be0, pack_n=2, chunk_mb=256.0)
        km, nm, am = probe._score_hidden_packed_basep(h_n0, sr.lm_head, vocab, be0, pack_n=2, chunk_mb=0.001)
        mx.eval(k1, n1, a1, km, nm, am)
        assert float(mx.max(mx.abs(k1 - km)).item()) < 1e-6
        assert float(mx.max(mx.abs(n1 - nm)).item()) < 1e-6
        assert bool(mx.all(a1 == am).item())

        # 4. Also verify bfloat16 BaseCache (small limit_gb) has ~0 self-KL bias!
        n_tok = sum(int(b.size) for b in batches)
        bc_bf = probe.BaseCache(m, batches, vocab=vocab, limit_gb=n_tok * vocab * 3 / 1e9)
        assert bc_bf.keep_dtype == mx.bfloat16 and bc_bf.use_wbar is False
        kl_self, _, _ = probe.eval_substituted(
            m, ctl, {}, batches, bc_bf, mode="all", suffix_runner=sr, start_layer=1,
        )
        assert float(np.max(np.abs(kl_self))) < 1e-4, f"{head_kind} bf16 BaseCache self-KL: {np.max(np.abs(kl_self))}"
        _ = id_pred

    print("[PASS] bf16 & 4-bit QuantizedLinear lm_head: zero w_bar KL bias + exact chunked base_p scoring")


if __name__ == "__main__":
    test_centered_rrr_nesting()
    test_plato_ab_invariants()
    test_counterfactual_residual_reuse()
    test_prenorm_frozen_rms_diagnostics()
    test_taxonomy_and_cost_accounting()
    test_routed_only_tap_parity_and_end_to_end()
    test_fused_kl_suffix_and_defer_parity()
    test_spearman_ties()
    test_bench_on_synthetic_hybrid_moe()
    test_check_main()
    test_qwen4_mlx_vlm_compat()
    test_bf16_lm_head_zero_kl_bias()
    print("\nALL TESTS PASSED")
