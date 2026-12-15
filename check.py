"""Preflight for probe.py: run this first on the machine that will do the run.

It loads the model, prints one transformer block's structure and the
sublayers probe.py will tap, verifies that tapping leaves the logits unchanged
and that substitution works, then times a forward pass and estimates the full
run's duration and memory.

    python check.py --model mlx-community/Qwen4-35B-A3B-4bit
"""

import argparse
import time

import mlx.core as mx
import numpy as np

import probe


def peak_mem_gb():
    for f in (getattr(mx, "get_peak_memory", None), getattr(getattr(mx, "metal", None), "get_peak_memory", None)):
        if f is not None:
            return f() / 1e9
    return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--loader", default="auto", choices=["auto", "mlx_lm", "mlx_vlm"])
    ap.add_argument("--sublayers", default=",".join(probe.DEFAULT_SUBLAYERS))
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--fit-tokens", type=int, default=131072)
    ap.add_argument("--eval-tokens", type=int, default=4096)
    ap.add_argument("--n-predictors", type=int, default=6, help="zero, mean, 3 ranks, full")
    args = ap.parse_args()

    model, tok, loader = probe.load_model(args.model, args.loader)
    a = probe.model_args(model)
    layers = probe.get_layers(model)
    print(f"loaded via {loader}; {len(layers)} blocks")
    keys = ["model_type", "hidden_size", "num_hidden_layers", "vocab_size", "num_attention_heads",
            "num_key_value_heads", "head_dim", "num_experts", "num_experts_per_tok", "n_routed_experts",
            "intermediate_size", "moe_intermediate_size"]
    print("config:", {k: probe.cfg(a, k) for k in keys if probe.cfg(a, k) is not None})

    print("\nblock 0 children (attribute: type):")
    for name, child in layers[0].children().items():
        print(f"  {name}: {type(child).__name__}")
    kinds = {}
    for blk in layers:
        sig = tuple(sorted(blk.children().keys()))
        kinds[sig] = kinds.get(sig, 0) + 1
    if len(kinds) > 1:
        print("\nblocks differ in structure (hybrid model):")
        for sig, n in kinds.items():
            print(f"  {n:3d} blocks with children {list(sig)}")

    # Reference logits before any tap is installed.
    text = "The history of the city begins in the Roman period, when a small settlement grew around the river crossing."
    ids = mx.array([list(tok.encode(text))])
    ref = probe.logprobs(model, ids)
    mx.eval(ref)

    ctl = probe.Controller()
    taps = probe.install_taps(model, ctl, tuple(args.sublayers.split(",")))
    by_kind = {}
    for k in taps:
        by_kind.setdefault(k.split(".", 1)[1], []).append(probe.layer_of(k))
    print(f"\n{len(taps)} taps:")
    for kind, ls in by_kind.items():
        print(f"  {kind}: {len(ls)} layers ({min(ls)}..{max(ls)})")
    untapped = set()
    for blk in layers:
        for name, child in blk.children().items():
            if name not in by_kind and "norm" not in name.lower():
                untapped.add(name)
    if untapped:
        print(f"  not tapped (check these are not compute sublayers you want): {sorted(untapped)}")

    # 1. Tapping must not change anything.
    tapped = probe.logprobs(model, ids)
    diff = float(mx.max(mx.abs(tapped - ref)).item())
    print(f"\n[1] tapped vs untapped max |dlogprob| = {diff:.2e}  {'OK' if diff < 1e-3 else 'MISMATCH'}")

    # 2. Recording works and shapes match.
    first = next(iter(taps))
    d = probe.cfg(a, "hidden_size")
    ctl.stats = {first: probe.Stats(d, d)}
    ctl.record = True
    mx.eval(probe.logprobs(model, ids))
    ctl.record = False
    st = ctl.stats.pop(first)
    ok2 = st.n == ids.size
    print(f"[2] recorded {st.n} rows for {first} (expected {ids.size})  {'OK' if ok2 else 'MISMATCH'}")
    print(f"    sublayer output kind: {'tuple' if taps[first]._tuple_out else 'array'}")

    # 3. Substitution changes the output, stays finite.
    zero = probe.LinearPredictor(np.zeros((d + 1, d)), None)
    for k in (first, list(taps)[len(taps) // 2]):
        ctl.subs = {k: zero}
        sub = probe.logprobs(model, ids)
        ctl.subs = {}
        kl, _, agree = probe.compare(ref, sub, ids)
        finite = bool(np.all(np.isfinite(kl)))
        print(f"[3] zeroing {k}: mean KL {kl.mean():.4f}, top-1 agree {agree.mean():.2f}, "
              f"finite={finite}  {'OK' if finite and kl.mean() > 0 else 'CHECK'}")

    # 4. Anchored delta mode: copying the previous token's output at odd positions.
    copy = probe.LinearPredictor(np.zeros((d + 1, d)), None, mode="delta")
    ctl.subs = {first: copy}
    sub = probe.logprobs(model, ids)
    ctl.subs = {}
    kl, _, _ = probe.compare(ref, sub, ids)
    odd = probe.select(kl, "delta")
    even_first = float(kl[0, 0])
    ok4 = bool(np.all(np.isfinite(odd))) and abs(even_first) < 1e-3
    print(f"[4] delta-copy on {first}: mean KL at odd positions {odd.mean():.4f}, "
          f"KL at position 0 {even_first:.1e} (must be ~0)  {'OK' if ok4 else 'CHECK'}")

    # FLOPs bookkeeping.
    n_exp = probe.cfg(a, "num_experts") or probe.cfg(a, "n_routed_experts") or probe.cfg(a, "num_local_experts")
    k_exp = probe.cfg(a, "num_experts_per_tok")
    moe_frac = (k_exp / n_exp) if (n_exp and k_exp) else 1.0
    print(f"\nFLOPs/token by sublayer kind (moe_active_frac={moe_frac:.4f}):")
    for kind, ls in by_kind.items():
        k = f"L{ls[0]:03d}.{kind}"
        f = probe.sublayer_flops(k, taps[k].inner, a, args.seq_len, moe_frac)
        print(f"  {kind}: {f / 1e6:.1f} MFLOP each (layer {ls[0]})")
    print("  full linear predictor:", f"{2 * (d + 1) * d / 1e6:.1f} MFLOP")

    # Timing and run estimate.
    x = mx.array(np.random.randint(0, probe.cfg(a, "vocab_size"), (args.batch_size, args.seq_len)))
    mx.eval(probe.logprobs(model, x))
    t = time.time()
    for _ in range(3):
        mx.eval(probe.logprobs(model, x))
    fwd = (time.time() - t) / 3
    per_batch = args.batch_size * args.seq_len
    per_tap = probe.Stats.nbytes(d, d, True) + probe.Stats.nbytes(d, d, False)
    stats_gb = per_tap * len(taps) / 1e9
    passes = max(1, int(np.ceil(stats_gb / 12.0)))
    n_fit = (args.fit_tokens // per_batch) * passes
    n_eval = max(1, args.eval_tokens // per_batch)
    sweep = len(taps) * (args.n_predictors + 4) * n_eval  # + full@odd and 3 delta predictors
    stack = len(taps) * n_eval
    total = (n_fit + sweep + stack) * fwd
    print(f"\nforward pass ({args.batch_size}x{args.seq_len}): {fwd:.2f} s; peak memory so far {peak_mem_gb():.1f} GB")
    print(f"fit statistics (with delta predictors): {stats_gb:.1f} GB total; "
          f"{passes} pass(es) over the fit text at the default --stats-gb 12")
    print(f"estimated run: fit {n_fit} + sweep {sweep} + stack <= {stack} forwards "
          f"= ~{total / 3600:.1f} h (fit also adds statistics time)")
    mb = sum(probe.module_bytes(t.inner, moe_frac) for t in taps.values())
    print(f"weights loaded per decode token by tapped sublayers: {mb / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
