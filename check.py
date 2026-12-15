"""Preflight for probe.py (v1.2): run this first on the machine that will do the run.

It loads the model, prints 2-level transformer block structure (including MoE
internals, QSA/DeltaNet, HyperConnections/Gated Residual, Engram n-gram, and
MTP detection), classifies taps into stateless vs. stateful (kv_cache /
recurrent), verifies tapping/recording/substitution/pre-norm capture, and
estimates run duration and memory.

    python check.py --model mlx-community/Qwen4-35B-A3B-4bit
    python bench.py --model mlx-community/Qwen4-35B-A3B-4bit   # run next!
"""

import argparse
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np

import probe


def peak_mem_gb():
    for f in (getattr(mx, "get_peak_memory", None), getattr(getattr(mx, "metal", None), "get_peak_memory", None)):
        if f is not None:
            return f() / 1e9
    return float("nan")


def _child_summary(mod):
    if not isinstance(mod, nn.Module):
        return ""
    kids = [f"{k}:{type(v).__name__}" for k, v in mod.children().items() if isinstance(v, nn.Module)]
    return f"  [{', '.join(kids)}]" if kids else ""


def _detect_special_features(model, layers):
    """Flag Qwen4-like features: Engram/PLE n-gram tables, HyperConnections, MTP."""
    found = {"ngram_or_ple": [], "hyperconnection_or_gated_res": [], "mtp": []}
    for label, obj in (("model", model), ("text_model", probe.text_model(model)),
                       ("text_model.model", getattr(probe.text_model(model), "model", None))):
        if obj is None or not hasattr(obj, "children"):
            continue
        for name, child in obj.children().items():
            low = name.lower()
            cls = type(child).__name__.lower()
            if any(k in low or k in cls for k in ("ngram", "engram", "per_layer", "ple")):
                found["ngram_or_ple"].append(f"{label}.{name} ({type(child).__name__})")
            if "mtp" in low or "mtp" in cls:
                found["mtp"].append(f"{label}.{name} ({type(child).__name__})")
    for i, blk in enumerate(layers):
        for name, child in blk.children().items():
            low = name.lower()
            cls = type(child).__name__.lower()
            if any(k in low or k in cls for k in ("ngram", "engram", "per_layer", "ple")):
                found["ngram_or_ple"].append(f"L{i:03d}.{name} ({type(child).__name__})")
            if any(k in low or k in cls for k in ("hyper", "gated_res", "hc_", "residual_gate")):
                found["hyperconnection_or_gated_res"].append(f"L{i:03d}.{name} ({type(child).__name__})")
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--loader", default="auto", choices=["auto", "mlx_lm", "mlx_vlm"])
    ap.add_argument("--sublayers", default=",".join(probe.DEFAULT_SUBLAYERS))
    ap.add_argument("--stateful-kinds", default=None)
    ap.add_argument("--moe-routed-only", action="store_true")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--fit-tokens", type=int, default=131072)
    ap.add_argument("--eval-tokens", type=int, default=4096)
    ap.add_argument("--ranks", default="16,64,256")
    ap.add_argument("--no-delta", action="store_true")
    ap.add_argument("--no-cf", action="store_true")
    ap.add_argument("--no-plato-ab", action="store_true")
    args = ap.parse_args()

    model, tok, loader = probe.load_model(args.model, args.loader)
    a = probe.model_args(model)
    layers = probe.get_layers(model)
    print(f"loaded via {loader}; {len(layers)} blocks")
    keys = [
        "model_type", "hidden_size", "num_hidden_layers", "vocab_size",
        "num_attention_heads", "num_key_value_heads", "head_dim",
        "num_experts", "num_experts_per_tok", "n_routed_experts", "num_routed_experts",
        "intermediate_size", "moe_intermediate_size", "shared_expert_intermediate_size",
    ]
    print("config:", {k: probe.cfg(a, k) for k in keys if probe.cfg(a, k) is not None})

    print("\nblock 0 children (2-level view):")
    for name, child in layers[0].children().items():
        print(f"  {name}: {type(child).__name__}{_child_summary(child)}")

    kinds = {}
    for i, blk in enumerate(layers):
        sig = tuple(sorted((k, type(v).__name__) for k, v in blk.children().items()))
        kinds.setdefault(sig, []).append(i)
    if len(kinds) > 1:
        print("\nblocks differ in structure (hybrid model):")
        for sig, idxs in kinds.items():
            names = [f"{k}:{t}" for k, t in sig]
            print(f"  {len(idxs):3d} blocks (e.g. L{idxs[0]:03d}..L{idxs[-1]:03d}): {names}")

    special = _detect_special_features(model, layers)
    if any(special.values()):
        print("\ndetected special architecture features:")
        for feat, hits in special.items():
            if hits:
                sample = hits[:4] + (["..."] if len(hits) > 4 else [])
                print(f"  {feat} ({len(hits)}): {sample}")

    # Reference logits before any tap is installed.
    text = "The history of the city begins in the Roman period, when a small settlement grew around the river crossing."
    ids = mx.array([list(tok.encode(text))])
    ref = probe.logprobs(model, ids)
    mx.eval(ref)

    ctl = probe.Controller()
    stateful_override = set(args.stateful_kinds.split(",")) if args.stateful_kinds else None
    taps = probe.install_taps(
        model, ctl, tuple(args.sublayers.split(",")),
        moe_routed_only=args.moe_routed_only,
        stateful_override=stateful_override,
    )
    ptaps = probe.install_prenorm_taps(model, ctl)

    by_kind = {}
    for k, tap in taps.items():
        kind = k.split(".", 1)[1]
        by_kind.setdefault(kind, []).append((probe.layer_of(k), tap))
    print(f"\n{len(taps)} sublayer taps, {len(ptaps)} pre-norm residual taps:")
    for kind, entries in by_kind.items():
        ls = [i for i, _ in entries]
        sk = entries[0][1]._state_kind
        ro = " [routed_only]" if entries[0][1]._routed_only else ""
        print(f"  {kind:20s}: {len(ls):3d} layers ({min(ls)}..{max(ls)})  state={sk}{ro}")
    untapped = set()
    tapped_attr_names = {k.split(".", 1)[1].removesuffix("_routed") for k in taps}
    for blk in layers:
        for name, child in blk.children().items():
            if name not in tapped_attr_names and "norm" not in name.lower():
                untapped.add(f"{name}:{type(child).__name__}")
    if untapped:
        print(f"  not tapped (check these are not compute sublayers you want): {sorted(untapped)}")

    # 1. Tapping must not change anything.
    tapped = probe.logprobs(model, ids)
    diff = float(mx.max(mx.abs(tapped - ref)).item())
    print(f"\n[1] tapped vs untapped max |dlogprob| = {diff:.2e}  {'OK' if diff < 1e-3 else 'MISMATCH'}")

    # 2. Recording works (sublayer stats + pre-norm residual stream).
    first = next(iter(taps))
    d = probe.cfg(a, "hidden_size")
    ctl.stats = {first: probe.Stats(diagnostics=True)}
    first_pre = next(iter(ptaps), None)
    if first_pre is not None:
        ctl.prenorm = {first_pre: probe.ResidualStats()}
    ctl.record = True
    mx.eval(probe.logprobs(model, ids))
    ctl.record = False
    st = ctl.stats.pop(first)
    ok2 = st.n == ids.size
    print(f"[2] recorded {st.n} rows for {first} (expected {ids.size}, dims {st.d_in}->{st.d_out})  "
          f"{'OK' if ok2 else 'MISMATCH'}")
    print(f"    sublayer output kind: {'tuple' if taps[first]._tuple_out else 'array'}, "
          f"state={taps[first]._state_kind}, routed_only={taps[first]._routed_only}")
    if first_pre is not None:
        rs = ctl.prenorm.pop(first_pre)
        prof, _ = probe.residual_diagnostics(rs)
        print(f"    pre-norm {first_pre}: n={rs.n}, ndim={rs.raw_ndim}, stream_shape={rs.stream_shape}, "
              f"max/med channel RMS={prof['max_to_median_rms']:.1f}x")

    # 3. Substitution changes the output and stays finite.
    zero = probe.LinearPredictor(np.zeros((st.d_in, st.d_out)), np.zeros(st.d_out))
    check_keys = [first]
    mid = list(taps)[len(taps) // 2]
    if mid != first:
        check_keys.append(mid)
    for k in check_keys:
        ctl.subs = {k: zero}
        sub = probe.logprobs(model, ids)
        ctl.subs = {}
        kl, _, agree = probe.compare(ref, sub, ids)
        kl = np.maximum(kl, 0.0)
        finite = bool(np.all(np.isfinite(kl)))
        print(f"[3] zeroing {k} ({taps[k]._state_kind}): mean KL {kl.mean():.4f}, "
              f"top-1 agree {agree.mean():.2f}, finite={finite}  {'OK' if finite and kl.mean() > 0 else 'CHECK'}")

    # 4. Odd-position Counterfactual Residual Reuse & delta-copy check.
    cf_copy = probe.LinearPredictor(np.zeros((st.d_in, st.d_out)), np.zeros(st.d_out), mode="cf_reuse")
    ctl.subs = {first: cf_copy}
    sub = probe.logprobs(model, ids)
    ctl.subs = {}
    kl, _, _ = probe.compare(ref, sub, ids)
    odd = np.maximum(probe.select(kl, "cf_reuse"), 0.0)
    even_first = float(max(kl[0, 0], 0.0))
    ok4 = bool(np.all(np.isfinite(odd))) and abs(even_first) < 1e-3
    caveat = "  [NOTE: stateful -> state_preserved=True in parallel pass]" if taps[first].is_stateful else ""
    print(f"[4] cf_reuse-copy on {first}: odd mean KL {odd.mean():.4f}, pos-0 KL {even_first:.1e}  "
          f"{'OK' if ok4 else 'CHECK'}{caveat}")

    # 5. Mac Studio fast-path checks: SuffixRunner (single-pass + P=2 pack), w_bar BaseCache, LM-head-free fit.
    mid_l = max(1, len(layers) // 2) if len(layers) > 1 else 0
    sr = probe.SuffixRunner(model, [ids])
    suffix_ok = sr.prepare(mid_l) if len(layers) > 0 else False
    pack_ok = sr.prepare_pack(mid_l) if suffix_ok else False
    bc = probe.BaseCache(model, [ids], probe.cfg(a, "vocab_size"), 1.0)
    ctl.stats = {first: probe.Stats(diagnostics=False)}
    _, lm_skipped = probe._make_fit_runner(model, ctl, ids)
    ctl.stats = {}
    print(f"[5] Mac Studio fast paths: SuffixRunner@L{mid_l}={'ACTIVE' if suffix_ok else 'FALLBACK'}, "
          f"P-way pack={'ACTIVE' if pack_ok else 'FALLBACK'}, "
          f"KL scoring={'w_bar (121x compact)' if bc.use_wbar else 'exact chunked base_p'}, "
          f"LM-head-free fit={'ACTIVE' if lm_skipped else 'FALLBACK'}")

    # 6. Honest FLOPs and decode weight bytes bookkeeping (static drop vs per-token skippable).
    n_exp = (probe.cfg(a, "num_experts") or probe.cfg(a, "n_routed_experts")
             or probe.cfg(a, "num_routed_experts") or probe.cfg(a, "num_local_experts"))
    k_exp = probe.cfg(a, "num_experts_per_tok") or probe.cfg(a, "top_k")
    moe_frac = (k_exp / n_exp) if (n_exp and k_exp) else 1.0
    print(f"\nPer-sublayer costs (moe_active_frac={moe_frac:.4f}):")
    print(f"  {'kind':20s} {'state':10s} {'MFLOP/tok':>10s} {'MB static':>10s} {'MB per-tok':>11s}")
    tot_b, stateless_b, skippable_b = 0.0, 0.0, 0.0
    for kind, entries in by_kind.items():
        l0, tap0 = entries[0]
        k0 = f"L{l0:03d}.{kind}"
        f0 = probe.sublayer_flops(k0, tap0.inner, a, args.seq_len, moe_frac,
                                  state_kind=tap0._state_kind, exclude_shared=tap0._routed_only)
        b0 = probe.module_bytes(tap0.inner, moe_frac, exclude_shared=tap0._routed_only)
        _, sb0 = probe.skippable_per_token_costs(k0, tap0.inner, a, args.seq_len, moe_frac,
                                                 state_kind=tap0._state_kind, exclude_shared=tap0._routed_only)
        print(f"  {kind:20s} {tap0._state_kind:10s} {f0 / 1e6:10.1f} {b0 / 1e6:10.2f} {sb0 / 1e6:11.2f}")
    for k, tap in taps.items():
        b = probe.module_bytes(tap.inner, moe_frac, exclude_shared=tap._routed_only)
        _, sb = probe.skippable_per_token_costs(k, tap.inner, a, args.seq_len, moe_frac,
                                                state_kind=tap._state_kind, exclude_shared=tap._routed_only)
        tot_b += b
        skippable_b += sb
        if not tap.is_stateful:
            stateless_b += b
    print(f"  {'full linear (fp16)':20s} {'predictor':10s} {2 * d * (d + 1) / 1e6:10.1f} "
          f"{2 * d * (d + 1) / 1e6:10.2f}")
    print(f"\ntotal tapped decode weight bytes: {tot_b / 1e9:.2f} GB "
          f"(stateless: {stateless_b / 1e9:.2f} GB, honest per-tok skippable: {skippable_b / 1e9:.2f} GB)")

    # Timing and run estimate (prefill forward pass used by probe.py).
    x = mx.array(np.random.randint(0, min(probe.cfg(a, "vocab_size"), 32000), (args.batch_size, args.seq_len)))
    mx.eval(probe.raw_logits(model, x))
    t = time.time()
    for _ in range(3):
        mx.eval(probe.raw_logits(model, x))
    fwd = (time.time() - t) / 3

    ranks = [int(r) for r in args.ranks.split(",") if r]
    n_all_preds = 3 + len(ranks)  # zero, mean, ranks..., full
    if not args.no_plato_ab:
        n_all_preds += 2 * (len(ranks) + 1)  # *_scaled and proc*/procrustes
    n_odd_preds = 0
    if not args.no_cf or not args.no_delta:
        n_odd_preds += 1  # full@odd
    if not args.no_cf:
        n_odd_preds += 2  # cf_rank, cf_full
    if not args.no_delta:
        n_odd_preds += 3  # delta_copy, delta_rank, delta_full

    per_batch = args.batch_size * args.seq_len
    use_delta = not args.no_delta
    per_tap = probe.Stats.nbytes(d, d, True) + (probe.Stats.nbytes(d, d, False) if use_delta else 0)
    stats_gb = (per_tap * len(taps) + probe.ResidualStats.nbytes(d) * len(ptaps)) / 1e9
    passes = max(1, int(np.ceil(stats_gb / 12.0)))
    n_fit = (args.fit_tokens // per_batch) * passes
    n_eval = max(1, args.eval_tokens // per_batch)
    sweep_raw = len(taps) * (n_all_preds + n_odd_preds) * n_eval
    # Average suffix executes (L+1)/(2L) of the layers when SuffixRunner is active.
    suffix_factor = ((len(layers) + 1) / (2.0 * len(layers))) if suffix_ok else 1.0
    sweep_eff = sweep_raw * suffix_factor
    stack = (len(taps) + sum(1 for t in taps.values() if not t.is_stateful)) * n_eval
    total = (n_fit + sweep_eff + stack) * fwd
    print(f"\nprefill forward ({args.batch_size}x{args.seq_len}): {fwd:.2f} s; peak memory {peak_mem_gb():.1f} GB")
    print(f"fit statistics: {stats_gb:.1f} GB total; {passes} pass(es) at default --stats-gb 12")
    print(f"estimated probe.py run ({n_all_preds} all + {n_odd_preds} odd predictors/tap): "
          f"fit {n_fit} + sweep {sweep_raw} (eff {sweep_eff:.0f} w/ suffix={suffix_ok}) + stack <= {stack} "
          f"= ~{total / 3600:.2f} h")
    print("\nnext step: run `python bench.py --model " + args.model + "` to measure batch-1 decode breakdown, mx.eval sync overhead, and batched-verify scaling.")


if __name__ == "__main__":
    main()
