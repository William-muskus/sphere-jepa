"""Apple Silicon / MLX decode profiling & sync microbenchmark (Stage 1.5).

Run right after check.py on the Mac Studio, before committing to a long
probe.py or Stage 2 run:

    python bench.py --model mlx-community/Qwen4-35B-A3B-4bit
    python bench.py --model mlx-community/Qwen3-0.6B-4bit --prompt-lens 256,2048

Measures:
  A. True pipelined batch-1 autoregressive decode speed (1 mx.eval / token)
     with real KV / DeltaNet caches at configurable prompt lengths.
  B. Isolated component decode breakdown (routed MoE vs. shared expert vs.
     Gated DeltaNet vs. QSA/self-attn vs. n-gram/PLE vs. norms vs. LM head)
     timed cleanly without polluting end-to-end pipelining with syncs.
  C. Per-layer CPU-GPU sync overhead: 1 sync/token vs. scalar mx.eval().item()
     branching every 1, 4, and 8 layers (directly quantifying the Metal stall
     risk of per-layer Python gating).
  D. Cold-cache dynamic top-k MoE microbenchmark (k = full, 4, 2, 1 vs. a
     rank-64 bypass MLP) sampling fresh random expert indices each step to
     reflect real Apple Silicon SLC/L2 cache thrashing.
  E. Batched-verify scaling (k = 1, 2, 4, 8 tokens per forward step against a
     live KV/DeltaNet cache): quantifies the Apple Silicon memory-bandwidth
     ceiling for self-speculation (selfpred / Qwen4 MTP batch-1 draft +
     batched verify).
"""

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

import probe


def _sync():
    fn = getattr(mx, "synchronize", None)
    if fn is not None:
        fn()


def _make_cache(model):
    """Create a prompt cache via mlx_lm if supported, else return None."""
    tm = probe.text_model(model)
    try:
        from mlx_lm.models.cache import make_prompt_cache
        return make_prompt_cache(tm)
    except Exception:  # noqa: BLE001
        pass
    if hasattr(tm, "make_cache"):
        try:
            return tm.make_cache()
        except Exception:  # noqa: BLE001
            pass
    return None


def _forward_step(model, ids, cache=None, force_eager_sublayers=False):
    tm = probe.text_model(model)
    if cache is not None:
        if force_eager_sublayers:
            # Passing capture_layer_ids=[0] disables mlx-vlm's fused batch_invariant_decode
            # fast path so real sublayer nn.Modules are invoked for Parts B & C.
            try:
                out = tm(ids, cache=cache, capture_layer_ids=[0])
            except TypeError:
                try:
                    out = tm(ids, cache=cache)
                except TypeError:
                    out = tm(ids)
        else:
            try:
                out = tm(ids, cache=cache)
            except TypeError:
                out = tm(ids)
    else:
        out = tm(ids)
    if isinstance(out, tuple):
        out = out[0]
    if hasattr(out, "logits"):
        out = out.logits
    return out


def _prefill_and_decode(model, vocab, prompt_len, steps, warmup=4, force_eager_sublayers=False):
    """Run prefill + batch-1 decode with 1 mx.eval/token; return (ms/tok, cache)."""
    cache = _make_cache(model)
    hi = min(vocab, 32000)
    prompt = mx.array(np.random.randint(0, hi, (1, prompt_len), dtype=np.int32))
    logits = _forward_step(model, prompt, cache=cache)
    mx.eval(logits)
    _sync()

    tok = mx.array([[1]], dtype=mx.int32)
    for _ in range(warmup):
        logits = _forward_step(model, tok, cache=cache, force_eager_sublayers=force_eager_sublayers)
        mx.eval(logits)
    _sync()

    t0 = time.perf_counter()
    for s in range(steps):
        tok = mx.array([[(s + 2) % hi]], dtype=mx.int32)
        logits = _forward_step(model, tok, cache=cache, force_eager_sublayers=force_eager_sublayers)
        mx.eval(logits)
    _sync()
    ms_per_tok = 1e3 * (time.perf_counter() - t0) / steps
    return ms_per_tok, cache


class _PassthroughTap(nn.Module):
    """Base for taps: forwards missing attribute lookups to the wrapped inner module."""

    def __getattr__(self, key):
        try:
            return super().__getattr__(key)
        except AttributeError:
            return getattr(super().__getattr__("inner"), key)


class _SyncTap(_PassthroughTap):
    """Simulates a per-layer Python gate branch: scalar mx.eval + host .item()."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        object.__setattr__(self, "_active", False)
        object.__setattr__(self, "_calls", 0)
        object.__setattr__(self, "_hits", 0)

    def __call__(self, x, *args, **kwargs):
        if self._active:
            object.__setattr__(self, "_calls", self._calls + 1)
            cond = mx.mean(x) > 0.0
            mx.eval(cond)
            if bool(cond.item()):
                object.__setattr__(self, "_hits", self._hits + 1)
        return self.inner(x, *args, **kwargs)


class _CaptureTap(_PassthroughTap):
    """Passively captures one batch-1 decode call's (x, args, kwargs)."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        object.__setattr__(self, "_capture", False)
        object.__setattr__(self, "_captured", None)

    def __call__(self, x, *args, **kwargs):
        if self._capture and self._captured is None:
            object.__setattr__(self, "_captured", (x, args, dict(kwargs)))
        return self.inner(x, *args, **kwargs)


def _time_fn(fn, iters=20, warmup=5, inner_reps=1):
    """Time fn(); when inner_reps > 1, chains inner_reps calls into 1 mx.eval to amortize Metal's ~0.17 ms sync floor."""
    if inner_reps <= 1:
        for _ in range(warmup):
            y = fn()
            mx.eval(y)
        _sync()
        t0 = time.perf_counter()
        for _ in range(iters):
            y = fn()
            mx.eval(y)
        _sync()
        return 1e3 * (time.perf_counter() - t0) / iters

    def _run_batch():
        dep = mx.array(0.0, dtype=mx.float32)
        y = None
        for _ in range(inner_reps):
            y = fn(dep)
            dep = mx.mean(y.astype(mx.float32)) * 1e-9
        return y

    for _ in range(warmup):
        mx.eval(_run_batch())
    _sync()
    t0 = time.perf_counter()
    for _ in range(iters):
        mx.eval(_run_batch())
    _sync()
    return 1e3 * (time.perf_counter() - t0) / (iters * inner_reps)


def _find_lm_head(model):
    tm = probe.text_model(model)
    for obj in (tm, getattr(tm, "model", None)):
        if obj is None:
            continue
        if hasattr(obj, "lm_head") and getattr(obj, "lm_head") is not None:
            return obj.lm_head
        emb = getattr(obj, "embed_tokens", None)
        if emb is not None and hasattr(emb, "as_linear"):
            return emb.as_linear
    return None


def _time_isolated_components(model, layers, vocab, prompt_len, iters):
    """Capture real batch-1 inputs per unique sublayer kind and time them standalone."""
    # Group compute sublayers & norms by (attr_name, module_class); skip non-compute
    # weight containers (e.g. Qwen4 gated-residual / PLE) that fused paths read directly.
    groups = {}
    for i, blk in enumerate(layers):
        for name, child in blk.children().items():
            if not isinstance(child, nn.Module):
                continue
            if name not in probe.DEFAULT_SUBLAYERS and "norm" not in name.lower():
                continue
            key = (name, type(child).__name__)
            groups.setdefault(key, []).append((i, blk, name, child))

    # Install a capture tap on one representative layer per group.
    installed = []
    for key, entries in groups.items():
        i, blk, name, child = entries[0]
        cap = _CaptureTap(child)
        cap._capture = True
        setattr(blk, name, cap)
        installed.append((key, len(entries), blk, name, cap))

    cache = _make_cache(model)
    hi = min(vocab, 32000)
    prompt = mx.array(np.random.randint(0, hi, (1, prompt_len), dtype=np.int32))
    mx.eval(_forward_step(model, prompt, cache=cache))
    # Clear prefill capture so we capture a true batch-1 decode step (bypassing fused decode).
    for _, _, _, _, cap in installed:
        object.__setattr__(cap, "_captured", None)
    tok = mx.array([[1]], dtype=mx.int32)
    mx.eval(_forward_step(model, tok, cache=cache, force_eager_sublayers=True))
    _sync()

    # Restore original modules immediately before timing.
    for _, _, blk, name, cap in installed:
        object.__setattr__(cap, "_capture", False)
        setattr(blk, name, cap.inner)

    breakdown = []
    sample_x = None
    sample_moe = None
    stateless_reps = 16
    for (name, cls), count, _, _, cap in installed:
        captured = cap._captured
        if captured is None:
            continue
        x, c_args, c_kwargs = captured
        mx.eval(x)
        if sample_x is None and x.ndim == 3:
            sample_x = x
        mod = cap.inner
        state_kind = probe.classify_sublayer(name, mod)
        # Preserve KV cache offset if present so repeated isolated calls stay at prompt_len.
        kv_obj = c_kwargs.get("cache")
        if kv_obj is None:
            for arg in c_args:
                if hasattr(arg, "offset"):
                    kv_obj = arg
                    break
        saved_offset = getattr(kv_obj, "offset", None) if kv_obj is not None else None

        if state_kind == "stateless" and kv_obj is None:
            def run_mod_batched(dep, m=mod, xx=x, ca=c_args, ck=c_kwargs):
                out = m(xx + dep.astype(xx.dtype), *ca, **ck)
                return out[0] if isinstance(out, tuple) else out
            try:
                ms_each = _time_fn(run_mod_batched, iters=iters, inner_reps=stateless_reps)
            except Exception:  # noqa: BLE001
                continue
        else:
            def run_mod(m=mod, xx=x, ca=c_args, ck=c_kwargs, kv=kv_obj, off=saved_offset):
                if kv is not None and off is not None:
                    kv.offset = off
                out = m(xx, *ca, **ck)
                return out[0] if isinstance(out, tuple) else out
            try:
                ms_each = _time_fn(run_mod, iters=iters, inner_reps=1)
            except Exception:  # noqa: BLE001
                continue
            if kv_obj is not None and saved_offset is not None:
                kv_obj.offset = saved_offset

        breakdown.append({
            "component": f"{name} ({cls})",
            "attr": name,
            "state_kind": state_kind,
            "count": count,
            "ms_each": ms_each,
            "ms_total": ms_each * count,
        })

        # If this is an MoE block with a shared_expert, also isolate shared_expert time (sync-amortized).
        if probe.has_shared_expert(mod):
            sample_moe = (mod, x, count)
            ms_sh = _time_fn(
                lambda dep, m=mod, xx=x: probe.shared_expert_output(m, xx + dep.astype(xx.dtype)),
                iters=iters, inner_reps=stateless_reps,
            )
            breakdown.append({
                "component": f"  └─ shared_expert (inside {name})",
                "attr": f"{name}.shared_expert",
                "state_kind": "stateless",
                "count": count,
                "ms_each": ms_sh,
                "ms_total": ms_sh * count,
                "subcomponent": True,
            })
            breakdown.append({
                "component": f"  └─ routed_experts+router (est.)",
                "attr": f"{name}.routed_est",
                "state_kind": "stateless",
                "count": count,
                "ms_each": max(ms_each - ms_sh, 0.0),
                "ms_total": max(ms_each - ms_sh, 0.0) * count,
                "subcomponent": True,
            })
        elif sample_moe is None and any(hasattr(mod, k) and getattr(mod, k) is not None for k in probe.EXPERT_KEYS):
            sample_moe = (mod, x, count)

    # Time LM head standalone (sync-amortized).
    lm_head = _find_lm_head(model)
    if lm_head is not None and sample_x is not None:
        ms_lm = _time_fn(
            lambda dep, lh=lm_head, xx=sample_x: lh(xx + dep.astype(xx.dtype)),
            iters=iters, inner_reps=stateless_reps,
        )
        breakdown.append({
            "component": "lm_head",
            "attr": "lm_head",
            "state_kind": "unskippable",
            "count": 1,
            "ms_each": ms_lm,
            "ms_total": ms_lm,
        })

    return breakdown, sample_moe


def _bench_sync_overhead(model, layers, vocab, prompt_len, steps, strides=(1, 4, 8)):
    """Measure ms/token overhead of host-sync mx.eval().item() every `stride` layers.

    Uses force_eager_sublayers=True (capture_layer_ids=[0] when supported) for both
    baseline and synced regimes so sublayer taps actually fire on mlx-vlm models
    that otherwise use a fused batch_invariant_decode path.
    """
    taps = []
    for blk in layers:
        target_nm = None
        for nm in probe.PRENORM_NAMES + probe.DEFAULT_SUBLAYERS:
            if nm in blk and isinstance(blk[nm], nn.Module):
                target_nm = nm
                break
        if target_nm is None:
            for nm, ch in blk.children().items():
                if isinstance(ch, nn.Module):
                    target_nm = nm
                    break
        if target_nm is not None:
            st = _SyncTap(blk[target_nm])
            setattr(blk, target_nm, st)
            taps.append((blk, target_nm, st))

    results = {}
    try:
        # Baseline: 0 mid-pass syncs (only 1 mx.eval per token, same eager sublayer path).
        for _, _, st in taps:
            object.__setattr__(st, "_active", False)
            object.__setattr__(st, "_calls", 0)
        base_ms, _ = _prefill_and_decode(model, vocab, prompt_len, steps, force_eager_sublayers=True)
        results["no_mid_sync"] = {
            "syncs_per_tok": 1, "ms_per_tok": base_ms, "overhead_ms": 0.0,
            "slowdown_pct": 0.0, "sync_calls": 0,
        }

        for stride in strides:
            if stride > len(taps):
                continue
            active_count = 0
            for idx, (_, _, st) in enumerate(taps):
                on = (idx % stride == 0)
                object.__setattr__(st, "_active", on)
                object.__setattr__(st, "_calls", 0)
                if on:
                    active_count += 1
            ms, _ = _prefill_and_decode(model, vocab, prompt_len, steps, force_eager_sublayers=True)
            total_calls = sum(st._calls for _, _, st in taps)
            ov = ms - base_ms
            results[f"every_{stride}_layers"] = {
                "syncs_per_tok": 1 + active_count,
                "ms_per_tok": ms,
                "overhead_ms": ov,
                "slowdown_pct": 100.0 * ov / max(base_ms, 1e-6),
                "sync_calls": total_calls,
            }
    finally:
        for blk, nm, st in taps:
            setattr(blk, nm, st.inner)
    return results


@mx.compile
def _rank64_bypass_compiled(xf, W1, W2, b2):
    return nn.silu(xf @ W1) @ W2 + b2


def _bench_dynamic_topk(sample_moe, a, iters=30, inner_reps=16):
    """Cold-cache dynamic top-k benchmark on a real switch_mlp layer vs. compiled rank-64 MLP.

    Chains `inner_reps` distinct random expert selections per Metal submission so
    L2/SLC stays cold while amortizing Apple Silicon's ~0.17 ms sync floor by 16x.
    """
    if sample_moe is None:
        return None
    mod, x, n_layers = sample_moe
    sw = getattr(mod, "switch_mlp", None)
    if sw is None:
        return None
    n_exp = (probe.cfg(a, "num_experts") or probe.cfg(a, "n_routed_experts")
             or probe.cfg(a, "num_routed_experts") or probe.cfg(a, "num_local_experts"))
    k_full = probe.cfg(a, "num_experts_per_tok") or probe.cfg(a, "top_k")
    if not n_exp or not k_full:
        return None

    ks = sorted({k for k in (k_full, 4, 2, 1) if 1 <= k <= k_full}, reverse=True)
    rows = []
    n_outer = max(4, iters // 2)
    n_warm = 3
    total_draws = (n_outer + n_warm) * inner_reps
    for k in ks:
        idx_list = [mx.array(np.random.choice(n_exp, size=(1, 1, k), replace=False), dtype=mx.uint32)
                    for _ in range(total_draws)]
        scores = mx.full((1, 1, k, 1), 1.0 / k, dtype=x.dtype)

        def _run_batch(start_idx):
            dep = mx.array(0.0, dtype=mx.float32)
            y = None
            for r in range(inner_reps):
                y = (sw(x + dep.astype(x.dtype), idx_list[start_idx + r]) * scores).sum(axis=-2)
                dep = mx.mean(y.astype(mx.float32)) * 1e-9
            return y

        for w in range(n_warm):
            mx.eval(_run_batch(w * inner_reps))
        _sync()
        t0 = time.perf_counter()
        for it in range(n_outer):
            mx.eval(_run_batch((n_warm + it) * inner_reps))
        _sync()
        ms = 1e3 * (time.perf_counter() - t0) / (n_outer * inner_reps)
        rows.append({"label": f"top-{k} routed (cold)", "k": k, "ms_each": ms, "ms_all_layers": ms * n_layers})

    # Compare against a compiled rank-64 fp16 bypass MLP (d -> 64 -> d), same sync amortization.
    d = int(x.shape[-1])
    W1 = mx.random.normal((d, 64), dtype=mx.float16) * 0.02
    W2 = mx.random.normal((64, d), dtype=mx.float16) * 0.02
    b2 = mx.zeros((d,), dtype=mx.float16)
    mx.eval(W1, W2, b2)
    xf = x.astype(mx.float16)
    ms_bypass = _time_fn(
        lambda dep: _rank64_bypass_compiled(xf + dep.astype(mx.float16), W1, W2, b2),
        iters=n_outer, warmup=n_warm, inner_reps=inner_reps,
    )
    rows.append({"label": "rank-64 MLP bypass (fp16)", "k": 0, "ms_each": ms_bypass,
                 "ms_all_layers": ms_bypass * n_layers})
    return rows


def _bench_batched_verify(model, vocab, prompt_len, ks=(1, 2, 4, 8, 16), steps=16, warmup=3):
    """Measure ms/step and ms/token for verifying k draft tokens in one forward pass."""
    hi = min(vocab, 32000)
    rows = []
    base_step_ms = None
    for k in ks:
        cache = _make_cache(model)
        prompt = mx.array(np.random.randint(0, hi, (1, prompt_len), dtype=np.int32))
        mx.eval(_forward_step(model, prompt, cache=cache))
        _sync()

        chunk = mx.array(np.random.randint(0, hi, (1, k), dtype=np.int32))
        for _ in range(warmup):
            mx.eval(_forward_step(model, chunk, cache=cache))
        _sync()

        t0 = time.perf_counter()
        for s in range(steps):
            chunk = mx.array([[(s * k + j + 2) % hi for j in range(k)]], dtype=mx.int32)
            logits = _forward_step(model, chunk, cache=cache)
            mx.eval(logits)
        _sync()
        ms_step = 1e3 * (time.perf_counter() - t0) / steps
        ms_tok = ms_step / k
        if base_step_ms is None:
            base_step_ms = ms_step
        rows.append({
            "k": int(k),
            "ms_per_step": ms_step,
            "ms_per_tok": ms_tok,
            "step_cost_vs_k1": ms_step / max(base_step_ms, 1e-6),
            "max_verify_speedup": base_step_ms / max(ms_tok, 1e-6),
        })
        del cache
        probe._clear_cache()
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--loader", default="auto", choices=["auto", "mlx_lm", "mlx_vlm"])
    ap.add_argument("--prompt-lens", default="256,2048", help="comma-separated prompt lengths for batch-1 decode")
    ap.add_argument("--steps", type=int, default=32, help="decode steps per benchmark measurement")
    ap.add_argument("--comp-iters", type=int, default=20, help="iterations per isolated component timing")
    ap.add_argument("--verify-ks", default="1,2,4,8,16", help="comma-separated draft lengths for batched-verify scaling")
    ap.add_argument("--out", default=None, help="optional JSON output path")
    args = ap.parse_args()

    model, _, loader = probe.load_model(args.model, args.loader)
    a = probe.model_args(model)
    layers = probe.get_layers(model)
    vocab = probe.cfg(a, "vocab_size")
    prompt_lens = [int(p) for p in args.prompt_lens.split(",") if p]
    verify_ks = [int(k) for k in args.verify_ks.split(",") if k]

    print(f"loaded {args.model} via {loader} ({len(layers)} layers, d={probe.cfg(a, 'hidden_size')}, vocab={vocab})")
    report = {"model": args.model, "loader": loader, "n_layers": len(layers), "decode": {}, "sync": {}}

    # ---- A. Pipelined batch-1 decode baseline
    print("\n=== A. Pipelined batch-1 decode (1 mx.eval/token) ===")
    for pl in prompt_lens:
        ms, _ = _prefill_and_decode(model, vocab, pl, args.steps)
        tps = 1000.0 / max(ms, 1e-6)
        report["decode"][str(pl)] = {"ms_per_tok": ms, "tok_per_sec": tps}
        print(f"  prompt_len={pl:5d}: {ms:7.2f} ms/tok  ({tps:6.1f} tok/s)")
        probe._clear_cache()

    # ---- B. Isolated component decode breakdown (at first prompt_len)
    pl0 = prompt_lens[0]
    base_ms0 = report["decode"][str(pl0)]["ms_per_tok"]
    print(f"\n=== B. Isolated component breakdown (batch-1 decode @ prompt_len={pl0}) ===")
    breakdown, sample_moe = _time_isolated_components(model, layers, vocab, pl0, args.comp_iters)
    report["breakdown_prompt_len"] = pl0
    report["breakdown"] = breakdown
    top_sum = sum(r["ms_total"] for r in breakdown if not r.get("subcomponent"))
    print(f"  {'component':42s} {'state':11s} {'cnt':>4s} {'ms/call':>8s} {'ms*cnt':>8s} {'% base':>7s}")
    for r in breakdown:
        pct = 100.0 * r["ms_total"] / max(base_ms0, 1e-6)
        print(f"  {r['component']:42s} {r['state_kind']:11s} {r['count']:4d} "
              f"{r['ms_each']:8.3f} {r['ms_total']:8.2f} {pct:6.1f}%")
    print(f"  {'sum of top-level isolated components':42s} {'':11s} {'':4s} {'':8s} "
          f"{top_sum:8.2f} {100.0 * top_sum / max(base_ms0, 1e-6):6.1f}%  (pipelined={base_ms0:.2f} ms/tok)")
    probe._clear_cache()

    # ---- C. Per-layer mx.eval CPU-GPU sync overhead
    print(f"\n=== C. Per-layer mx.eval().item() sync overhead (@ prompt_len={pl0}) ===")
    sync_res = _bench_sync_overhead(model, layers, vocab, pl0, args.steps)
    report["sync"] = sync_res
    print(f"  {'regime':20s} {'syncs/tok':>9s} {'ms/tok':>8s} {'+ms/tok':>8s} {'slowdown':>9s} {'fired':>7s}")
    for name, r in sync_res.items():
        warn = "  [WARN: taps bypassed!]" if (name != "no_mid_sync" and r.get("sync_calls", 0) == 0) else ""
        print(f"  {name:20s} {r['syncs_per_tok']:9d} {r['ms_per_tok']:8.2f} "
              f"{r['overhead_ms']:+8.2f} {r['slowdown_pct']:+8.1f}% {r.get('sync_calls', 0):7d}{warn}")
    probe._clear_cache()

    # ---- D. Cold-cache dynamic top-k MoE microbenchmark
    topk_rows = _bench_dynamic_topk(sample_moe, a, iters=max(args.comp_iters, 25))
    if topk_rows:
        report["dynamic_topk"] = topk_rows
        base_k = topk_rows[0]["ms_each"]
        print("\n=== D. Cold-cache routed MoE dynamic top-k vs. rank-64 MLP bypass ===")
        print(f"  {'variant':28s} {'ms/layer':>9s} {'ms*L':>8s} {'speedup':>8s}")
        for r in topk_rows:
            sp = base_k / max(r["ms_each"], 1e-6)
            print(f"  {r['label']:28s} {r['ms_each']:9.3f} {r['ms_all_layers']:8.2f} {sp:7.2f}x")
    else:
        print("\n=== D. Dynamic top-k MoE benchmark skipped (no switch_mlp detected; dense model) ===")
    probe._clear_cache()

    # ---- E. Batched-verify scaling (self-speculation / MTP ceiling)
    if verify_ks:
        verify_rows = _bench_batched_verify(
            model, vocab, pl0, ks=verify_ks, steps=max(8, args.steps // 2),
        )
        report["batched_verify"] = verify_rows
        print(f"\n=== E. Batched-verify scaling (k tokens/step @ prompt_len={pl0}) ===")
        print(f"  {'k_tokens':>8s} {'ms/step':>9s} {'ms/tok':>9s} {'cost/k1':>9s} {'ceiling':>9s}")
        for r in verify_rows:
            print(f"  {r['k']:8d} {r['ms_per_step']:9.2f} {r['ms_per_tok']:9.2f} "
                  f"{r['step_cost_vs_k1']:8.2f}x {r['max_verify_speedup']:8.2f}x")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
