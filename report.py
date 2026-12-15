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
    meta, all_rows, stack = data["meta"], data["sweep"], data.get("stack", [])
    # Main analyses use predictors that replace every position; the odd-position
    # rows (anchored delta comparison) get their own section.
    rows = [r for r in all_rows if r.get("mode", "all") == "all"]
    odd_rows = [r for r in all_rows if r.get("mode", "all") != "all"]
    diag = json.load(open(run / "diagnostics.json")) if (run / "diagnostics.json").exists() else {}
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
    if "sublayer_bytes_total" in meta:
        w(f"- weights loaded per decode token by tapped sublayers: {meta['sublayer_bytes_total'] / 1e9:.2f} GB")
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
                bytes_part = (f", {100 * b['frac_sublayer_bytes_saved']:.1f}% of sublayer weight bytes"
                              if "frac_sublayer_bytes_saved" in b else "")
                w(f"- {label}: {b['step']} sublayers replaced, {100 * b['frac_sublayer_flops_saved']:.1f}% of sublayer "
                  f"FLOPs saved ({100 * b['frac_total_flops_saved']:.1f}% incl. LM head){bytes_part}, top-1 agreement "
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

    # ---- shared-component profile (SADL diagnostic)
    if diag:
        w("## Shared component and rank (SADL diagnostic)\n")
        w("Per sublayer, over all fit tokens: **f** = fraction of energy that varies across tokens "
          "(1 - f is held by a component shared by all tokens), effective rank, mean pairwise cosine. "
          "Medians over layers.\n")
        w("| kind | f in | f out | erank in | erank out | cos in | cos out |")
        w("|---|---|---|---|---|---|---|")
        dk = {}
        for k, v in diag.items():
            dk.setdefault(k.split(".", 1)[1], []).append(v)
        for kind, vs in sorted(dk.items()):
            med = lambda side, key: np.median([v[side][key] for v in vs])
            w(f"| {kind} | {med('in', 'f'):.3f} | {med('out', 'f'):.3f} | {med('in', 'erank'):.1f} | "
              f"{med('out', 'erank'):.1f} | {med('in', 'mean_cos'):.3f} | {med('out', 'mean_cos'):.3f} |")
        w("")
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        for kind, vs in sorted(dk.items()):
            ks = sorted(k for k in diag if k.split(".", 1)[1] == kind)
            ls = [int(k[1:k.index(".")]) for k in ks]
            axes[0].plot(ls, [diag[k]["out"]["f"] for k in ks], "o-", ms=3, label=f"{kind} out")
            axes[0].plot(ls, [diag[k]["in"]["f"] for k in ks], ":", lw=1, label=f"{kind} in")
            axes[1].plot(ls, [diag[k]["out"]["erank"] for k in ks], "o-", ms=3, label=f"{kind} out")
        axes[0].set_ylabel("f (varying share of energy)"); axes[0].set_xlabel("layer"); axes[0].legend(fontsize=7)
        axes[1].set_ylabel("effective rank of output"); axes[1].set_xlabel("layer")
        fig.savefig(figs / "shared_component.png", dpi=130, bbox_inches="tight")
        w("![shared component by layer](figures/shared_component.png)\n")
        # Does a large shared component explain where the constant predictor works?
        pairs = [(diag[r["module"]]["out"]["f"], np.log(max(r["kl_mean"], 1e-6)))
                 for r in rows if r["predictor"] == "mean" and r["module"] in diag]
        if len(pairs) > 3:
            a = np.array(pairs)
            rho = np.corrcoef(np.argsort(np.argsort(a[:, 0])), np.argsort(np.argsort(a[:, 1])))[0, 1]
            w(f"Spearman correlation between output f and the KL of the constant (`mean`) predictor: "
              f"{rho:+.2f}. Positive means: the more an output varies across tokens, the more replacing "
              f"it with a constant costs.\n")

    # ---- anchored delta vs from scratch (Counterfactual World Models)
    if odd_rows:
        w("## Anchored to the previous token vs. predicted from scratch\n")
        w("All rows below replace the sublayer output at odd positions only and score those positions. "
          "`full@odd` predicts from the current input alone; `delta_*` predict the change from the previous "
          "token's measured output (`delta_copy` = reuse it unchanged). Median mean KL over layers, and how "
          "many sublayers each beats `full@odd` on.\n")
        opreds = []
        for r in odd_rows:
            if r["predictor"] not in opreds:
                opreds.append(r["predictor"])
        w("| kind | " + " | ".join(opreds) + " |")
        w("|---|" + "---|" * len(opreds))
        okinds = sorted({r["kind"] for r in odd_rows})
        for kind in okinds:
            ref = {r["module"]: r["kl_mean"] for r in odd_rows if r["kind"] == kind and r["predictor"] == "full@odd"}
            cells = []
            for p in opreds:
                sel = [r for r in odd_rows if r["kind"] == kind and r["predictor"] == p]
                if not sel:
                    cells.append("")
                    continue
                med = np.median([r["kl_mean"] for r in sel])
                if p == "full@odd":
                    cells.append(f"{med:.3g}")
                else:
                    wins = sum(r["kl_mean"] < ref.get(r["module"], np.inf) for r in sel)
                    cells.append(f"{med:.3g} (beats {wins}/{len(sel)})")
            w(f"| {kind} | " + " | ".join(cells) + " |")
        w("")

    (run / "report.md").write_text("\n".join(md))
    print(f"wrote {run / 'report.md'}")


if __name__ == "__main__":
    main()
