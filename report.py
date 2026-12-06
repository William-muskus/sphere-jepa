"""Turn a probe.py run into report.md plus figures.

    python report.py results/qwen4 [--model <same model, to decode tokens>]
"""

import argparse
import json
from pathlib import Path

import numpy as np


def fmt(x, n=4):
    return f"{x:.{n}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="the --out directory of probe.py")
    ap.add_argument("--model", default=None, help="model path, to decode example tokens")
    ap.add_argument("--token-predictor", default="rank64",
                    help="predictor used for the token-level analysis (falls back to stack choices)")
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run = Path(args.run)
    data = json.load(open(run / "sweep.json"))
    meta, rows, stack = data["meta"], data["sweep"], data.get("stack", [])
    tok_kl = dict(np.load(run / "token_kl.npz")) if (run / "token_kl.npz").exists() else {}
    figs = run / "figures"
    figs.mkdir(exist_ok=True)
    md = []
    w = md.append

    kinds = sorted({r["kind"] for r in rows})
    preds = []
    for r in rows:
        if r["predictor"] not in preds:
            preds.append(r["predictor"])
    layers = sorted({r["layer"] for r in rows})
    budget, safe = meta["budget_kl"], meta["safe_kl"]

    w(f"# Sublayer predictability: {meta['model']}\n")
    w(f"- eval tokens scored: {meta['eval_tokens_scored']}, baseline NLL {fmt(meta['base_nll'])} nats/token")
    w(f"- tapped sublayers: {meta['n_taps']} ({', '.join(kinds)}), hidden size {meta['d']}, "
      f"MoE active fraction {meta['moe_active_frac']:.4f}")
    w(f"- sublayer FLOPs/token {meta['sublayer_flops_total'] / 1e9:.2f} G, LM head {meta['lm_head_flops'] / 1e9:.2f} G")
    w(f"- single-substitution budget: mean KL <= {budget}; a token counts as unaffected below KL {safe}\n")

    # ---- headline from the stack
    w("## Headline\n")
    if stack:
        def best_under(key, lim):
            ok = [s for s in stack if s[key] <= lim]
            return max(ok, key=lambda s: s["frac_sublayer_flops_saved"]) if ok else None
        for key, lim, label in (("kl_mean", 0.01, "mean KL <= 0.01"), ("kl_mean", 0.05, "mean KL <= 0.05"),
                                ("dnll", 0.01, "NLL increase <= 0.01 nats"), ("dnll", 0.05, "NLL increase <= 0.05 nats")):
            b = best_under(key, lim)
            if b:
                w(f"- {label}: {b['step']} sublayers replaced, {100 * b['frac_sublayer_flops_saved']:.1f}% of sublayer "
                  f"FLOPs saved ({100 * b['frac_total_flops_saved']:.1f}% incl. LM head), top-1 agreement "
                  f"{100 * b['top1_agree']:.1f}%")
            else:
                w(f"- {label}: no stack prefix qualifies")
        last = stack[-1]
        w(f"- all {last['step']} qualifying sublayers replaced: {100 * last['frac_sublayer_flops_saved']:.1f}% saved, "
          f"mean KL {fmt(last['kl_mean'])}, NLL {last['dnll']:+.4f}, top-1 agreement {100 * last['top1_agree']:.1f}%\n")
    else:
        w("- no stack phase in this run\n")

    # ---- per kind x predictor
    w("## One sublayer at a time\n")
    w("Median over layers of mean KL, and how many layers pass the budget.\n")
    w("| kind | " + " | ".join(preds) + " |")
    w("|---|" + "---|" * len(preds))
    for kind in kinds:
        cells = []
        for p in preds:
            sel = [r for r in rows if r["kind"] == kind and r["predictor"] == p]
            if not sel:
                cells.append("")
                continue
            kl = np.median([r["kl_mean"] for r in sel])
            npass = sum(r["kl_mean"] <= budget for r in sel)
            cells.append(f"{kl:.3g} ({npass}/{len(sel)})")
        w(f"| {kind} | " + " | ".join(cells) + " |")
    w("")
    cost_row = {p: np.median([r["pred_flops"] / r["module_flops"] for r in rows if r["predictor"] == p]) for p in preds}
    w("Predictor cost as a fraction of the sublayer it replaces (median): " +
      ", ".join(f"{p} {100 * c:.1f}%" for p, c in cost_row.items()) + "\n")

    # heatmaps
    fig, axes = plt.subplots(1, len(kinds), figsize=(4 * len(kinds), max(4, len(layers) * 0.12)), squeeze=False)
    for ax, kind in zip(axes[0], kinds):
        M = np.full((len(layers), len(preds)), np.nan)
        for r in rows:
            if r["kind"] == kind:
                M[layers.index(r["layer"]), preds.index(r["predictor"])] = np.log10(max(r["kl_mean"], 1e-6))
        im = ax.imshow(M, aspect="auto", cmap="viridis_r", vmin=-4, vmax=1)
        ax.set_xticks(range(len(preds)), preds, rotation=45)
        ax.set_yticks(range(0, len(layers), max(1, len(layers) // 12)),
                      [layers[i] for i in range(0, len(layers), max(1, len(layers) // 12))])
        ax.set_title(kind)
        ax.set_ylabel("layer")
    fig.colorbar(im, ax=axes[0].tolist(), label="log10 mean KL (lower = safer to replace)")
    fig.savefig(figs / "kl_heatmap.png", dpi=130, bbox_inches="tight")
    w("![KL by layer and predictor](figures/kl_heatmap.png)\n")

    # value-predictability vs harmlessness
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for kind in kinds:
        sel = [r for r in rows if r["kind"] == kind and r["predictor"] not in ("zero",)]
        ax.scatter([r["r2_fit"] for r in sel], [max(r["kl_mean"], 1e-6) for r in sel], s=8, label=kind, alpha=0.6)
    ax.set_yscale("log")
    ax.set_xlabel("R² of predicted sublayer output (fit set)")
    ax.set_ylabel("mean KL when substituted (eval set)")
    ax.axhline(budget, ls="--", lw=0.8, c="grey")
    ax.legend()
    fig.savefig(figs / "r2_vs_kl.png", dpi=130, bbox_inches="tight")
    r2s = np.array([r["r2_fit"] for r in rows if r["predictor"] != "zero"])
    kls = np.array([np.log(max(r["kl_mean"], 1e-6)) for r in rows if r["predictor"] != "zero"])
    rho = np.corrcoef(np.argsort(np.argsort(r2s)), np.argsort(np.argsort(kls)))[0, 1]
    w("## Does an accurate prediction mean a harmless one?\n")
    w(f"Spearman correlation between predictor R² and substitution KL: {rho:+.2f} "
      "(strongly negative = accuracy tells you harmlessness; weak = the two come apart).\n")
    w("![R2 vs KL](figures/r2_vs_kl.png)\n")

    # per-layer best
    w("## Cheapest passing predictor per sublayer\n")
    w("| sublayer | predictor | mean KL | tokens unaffected | FLOPs saved | R² |")
    w("|---|---|---|---|---|---|")
    choice = {}
    for k in sorted({r["module"] for r in rows}):
        ok = [r for r in rows if r["module"] == k and r["kl_mean"] <= budget and r["flops_saved"] > 0]
        if ok:
            b = max(ok, key=lambda r: r["flops_saved"])
            choice[k] = b["predictor"]
            w(f"| {k} | {b['predictor']} | {b['kl_mean']:.4f} | {100 * b['frac_tokens_safe']:.1f}% | "
              f"{100 * b['flops_saved'] / b['module_flops']:.0f}% | {b['r2_fit']:.3f} |")
        else:
            best = min((r for r in rows if r["module"] == k), key=lambda r: r["kl_mean"])
            w(f"| {k} | none (best: {best['predictor']} KL {best['kl_mean']:.3f}) | | "
              f"{100 * best['frac_tokens_safe']:.1f}% | | {best['r2_fit']:.3f} |")
    w("")

    # stack curve
    if stack:
        fig, ax1 = plt.subplots(figsize=(6.5, 4.5))
        xs = [100 * s["frac_sublayer_flops_saved"] for s in stack]
        ax1.plot(xs, [s["kl_mean"] for s in stack], "o-", ms=3, label="mean KL")
        ax1.plot(xs, [s["dnll"] for s in stack], "s-", ms=3, label="NLL increase (nats)")
        ax1.set_yscale("symlog", linthresh=1e-3)
        ax1.set_xlabel("% of sublayer FLOPs replaced by predictors")
        ax1.set_ylabel("quality cost")
        ax2 = ax1.twinx()
        ax2.plot(xs, [100 * s["top1_agree"] for s in stack], "g--", lw=1, label="top-1 agreement %")
        ax2.set_ylabel("top-1 agreement with full model (%)")
        ax1.legend(loc="upper left")
        fig.savefig(figs / "stack_curve.png", dpi=130, bbox_inches="tight")
        w("## Stacking substitutions (errors compound)\n")
        w("![stack curve](figures/stack_curve.png)\n")
        w("| step | added | predictor | single KL | stacked KL | NLL change | top-1 | sublayer FLOPs saved |")
        w("|---|---|---|---|---|---|---|---|")
        for s in stack:
            w(f"| {s['step']} | {s['added']} | {s['predictor']} | {s['single_kl']:.4f} | {s['kl_mean']:.4f} | "
              f"{s['dnll']:+.4f} | {100 * s['top1_agree']:.1f}% | {100 * s['frac_sublayer_flops_saved']:.1f}% |")
        w("")

    # ---- token level
    if tok_kl:
        w("## Token level: are the easy tokens the same everywhere?\n")
        mods = sorted({r["module"] for r in rows})
        keys = []
        for k in mods:
            p = args.token_predictor if f"{k}|{args.token_predictor}" in tok_kl else choice.get(k)
            if p and f"{k}|{p}" in tok_kl:
                keys.append(f"{k}|{p}")
        K = np.stack([tok_kl[k].astype(np.float32) for k in keys])  # (modules, tokens)
        safe_count = (K < safe).sum(0)
        w(f"Using predictor `{args.token_predictor}` where available ({len(keys)} sublayers). "
          f"Per token, the number of sublayers whose substitution leaves it unaffected (KL < {safe}):\n")
        qs = np.quantile(safe_count, [0.1, 0.5, 0.9])
        w(f"- 10th / 50th / 90th percentile: {qs[0]:.0f} / {qs[1]:.0f} / {qs[2]:.0f} of {len(keys)}")
        ranks = np.argsort(np.argsort(K, axis=1), axis=1).astype(np.float32)
        C = np.corrcoef(ranks)
        off = C[~np.eye(len(keys), dtype=bool)]
        w(f"- mean pairwise Spearman correlation of per-token KL across sublayers: {off.mean():+.2f} "
          "(high = some tokens are easy for every sublayer, so one cheap per-token gate could route them)\n")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.hist(safe_count, bins=40)
        ax.set_xlabel(f"sublayers that can be replaced for this token (of {len(keys)})")
        ax.set_ylabel("tokens")
        fig.savefig(figs / "token_safe_hist.png", dpi=130, bbox_inches="tight")
        w("![per-token](figures/token_safe_hist.png)\n")

        ids = np.load(run / "eval_ids.npy")
        seq = meta["seq_len"]
        n_seq = len(ids) // seq
        targets_pos = np.concatenate([np.arange(s * seq, s * seq + seq - 1) for s in range(n_seq)])
        decode = None
        if args.model:
            try:
                from transformers import AutoTokenizer
                from huggingface_hub import snapshot_download
                path = args.model if Path(args.model).exists() else snapshot_download(args.model, allow_patterns=["*.json", "*.txt", "*.model"])
                t = AutoTokenizer.from_pretrained(path)
                decode = lambda a: t.decode(list(a)).replace("\n", " ").replace("|", "/")
            except Exception as e:  # noqa: BLE001
                w(f"(could not load tokenizer for decoding: {e!r})\n")
        if decode:
            order = np.argsort(safe_count)
            for title, idx in (("most routine", order[::-1][:15]), ("least routine", order[:15])):
                w(f"**{title} positions** (context up to the position; the next token is predicted from here)\n")
                w("| replaceable | context | current token |")
                w("|---|---|---|")
                for i in idx:
                    pos = targets_pos[i]
                    ctx = decode(ids[max(0, pos - 12):pos + 1])
                    w(f"| {safe_count[i]}/{len(keys)} | …{ctx} | `{decode(ids[pos:pos + 1])}` |")
                w("")

    (run / "report.md").write_text("\n".join(md))
    print(f"wrote {run / 'report.md'}")


if __name__ == "__main__":
    main()
