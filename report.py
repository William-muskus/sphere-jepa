"""Turn a probe.py run into report.md plus figures (v1.2).

    python report.py results/qwen4 [--model <same model, to decode tokens>]
"""

import argparse
import json
from pathlib import Path

import numpy as np


def fmt(x, n=4):
    return f"{x:.{n}f}"


def _rankdata(a):
    """Average-rank assignment with exact tie handling (no scipy required)."""
    a = np.asarray(a, dtype=np.float64)
    n = a.size
    if n == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(a, kind="mergesort")
    sa = a[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sa[j] == sa[i]:
            j += 1
        avg = 0.5 * (i + j - 1)
        ranks[order[i:j]] = avg
        i = j
    return ranks


def _spearman(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 2 or np.all(x == x[0]) or np.all(y == y[0]):
        return float("nan")
    rx, ry = _rankdata(x), _rankdata(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def _spearman_matrix(M):
    """Row-wise tie-aware Spearman correlation matrix for (m, n) array M."""
    m = M.shape[0]
    if m < 2:
        return np.full((m, m), np.nan)
    R = np.stack([_rankdata(M[i]) for i in range(m)], axis=0)
    stds = R.std(axis=1)
    valid = stds > 0
    C = np.full((m, m), np.nan)
    if valid.sum() >= 2:
        sub = np.corrcoef(R[valid])
        idx = np.where(valid)[0]
        C[np.ix_(idx, idx)] = sub
    return C


def _headline_block(w, stack, title, denom_label="sublayer", stateless_mode=False):
    w(f"### {title}\n")
    if not stack:
        w("- no qualifying stack entries\n")
        return
    metric_key = "frac_sublayer_bytes_saved" if "frac_sublayer_bytes_saved" in stack[0] else "frac_sublayer_flops_saved"

    def best_under(key, lim):
        ok = [s for s in stack if s[key] <= lim]
        return max(ok, key=lambda s: s[metric_key]) if ok else None

    for key, lim, label in (
        ("kl_mean", 0.01, "mean KL <= 0.01"),
        ("kl_mean", 0.05, "mean KL <= 0.05"),
        ("dnll", 0.01, "NLL increase <= 0.01 nats"),
        ("dnll", 0.05, "NLL increase <= 0.05 nats"),
    ):
        b = best_under(key, lim)
        if b:
            bytes_part = (f", {100 * b['frac_sublayer_bytes_saved']:.1f}% of all sublayer weight bytes"
                          if "frac_sublayer_bytes_saved" in b else "")
            st_part = ""
            if stateless_mode and b.get("frac_stateless_bytes_saved") is not None:
                st_part = (f" (**{100 * b['frac_stateless_bytes_saved']:.1f}%** of stateless bytes, "
                           f"{100 * b['frac_stateless_flops_saved']:.1f}% of stateless FLOPs)")
            w(f"- {label}: {b['step']} sublayers replaced{st_part}, "
              f"{100 * b['frac_sublayer_flops_saved']:.1f}% of {denom_label} FLOPs "
              f"({100 * b['frac_total_flops_saved']:.1f}% incl. LM head){bytes_part}, "
              f"top-1 agreement {100 * b['top1_agree']:.1f}%")
        else:
            w(f"- {label}: no stack prefix qualifies")
    last = stack[-1]
    n_st = sum(1 for s in stack if s.get("stateful", False))
    mix = f" ({last['step'] - n_st} stateless, {n_st} stateful)" if not stateless_mode else ""
    w(f"- all {last['step']} qualifying sublayers{mix}: "
      f"{100 * last['frac_sublayer_flops_saved']:.1f}% FLOPs"
      + (f" / {100 * last['frac_sublayer_bytes_saved']:.1f}% bytes" if "frac_sublayer_bytes_saved" in last else "")
      + f" saved, mean KL {fmt(last['kl_mean'])}, NLL {last['dnll']:+.4f}, "
      f"top-1 agreement {100 * last['top1_agree']:.1f}%\n")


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
    with open(run / "sweep.json") as f:
        data = json.load(f)
    meta = data["meta"]
    all_rows = data["sweep"]
    stack_all = data.get("stack", [])
    stack_stateless = data.get("stack_stateless", [])
    rows = [r for r in all_rows if r.get("mode", "all") == "all"]
    odd_rows = [r for r in all_rows if r.get("mode", "all") != "all"]

    diag_path = run / "diagnostics.json"
    diag = json.load(open(diag_path)) if diag_path.exists() else {}
    tok_path = run / "token_kl.npz"
    tok_kl = dict(np.load(tok_path)) if tok_path.exists() else {}
    if not tok_kl and (run / "token_kl").is_dir():
        for shard in sorted((run / "token_kl").glob("*.npz")):
            tok_kl.update(dict(np.load(shard)))

    figs = run / "figures"
    figs.mkdir(exist_ok=True)
    md = []
    w = md.append

    kinds = sorted({r["kind"] for r in rows})
    kind_state = {}
    for r in rows:
        kind_state.setdefault(r["kind"], r.get("state_kind", "stateful" if r.get("stateful") else "stateless"))
    preds = []
    for r in rows:
        if r["predictor"] not in preds:
            preds.append(r["predictor"])
    layers = sorted({r["layer"] for r in rows})
    budget, safe = meta["budget_kl"], meta["safe_kl"]

    w(f"# Sublayer predictability: {meta['model']}\n")
    w(f"- dataset / text: `{meta.get('dataset', 'wikitext')}`"
      + (f" (fit={meta['fit_text']})" if meta.get("fit_text") else "")
      + (f" (eval={meta['eval_text']})" if meta.get("eval_text") else ""))
    w(f"- eval tokens scored: {meta['eval_tokens_scored']}, baseline NLL {fmt(meta['base_nll'])} nats/token")
    subset_note = (f" (subset of {meta['n_all_taps']} total)"
                   if meta.get("n_all_taps") and meta["n_all_taps"] != meta["n_taps"] else "")
    kinds_str = ", ".join(f"{k}[{kind_state.get(k, '?')}]" for k in kinds)
    w(f"- tapped sublayers: {meta['n_taps']}{subset_note} "
      f"({meta.get('n_stateless', '?')} stateless, {meta.get('n_stateful', '?')} stateful; "
      f"kinds: {kinds_str}), "
      f"hidden size {meta['d']}, MoE active fraction {meta['moe_active_frac']:.4f}")
    w(f"- sublayer FLOPs/token: {meta['sublayer_flops_total'] / 1e9:.2f} G "
      + (f"(stateless {meta['stateless_flops_total'] / 1e9:.2f} G), " if "stateless_flops_total" in meta else "")
      + f"LM head {meta['lm_head_flops'] / 1e9:.2f} G")
    if "sublayer_bytes_total" in meta:
        sb_str = (f" (stateless {meta['stateless_bytes_total'] / 1e9:.2f} GB)"
                  if "stateless_bytes_total" in meta else "")
        w(f"- decode weight bytes loaded per token by tapped sublayers: "
          f"{meta['sublayer_bytes_total'] / 1e9:.2f} GB{sb_str}")
    w(f"- single-substitution budget: mean KL <= {budget} (stack metric: `{meta.get('stack_metric', 'flops')}`); "
      f"unaffected token threshold KL < {safe}\n")

    # ---- headline from dual stacks
    w("## Headline\n")
    if stack_stateless or stack_all:
        if stack_stateless:
            _headline_block(w, stack_stateless,
                            "Stateless sublayers only (MoE / routed experts / MLP — clean per-token skip target)",
                            stateless_mode=True)
        _headline_block(w, stack_all,
                        "All sublayers (valid for permanent static full-layer drop)",
                        stateless_mode=False)
    else:
        w("- no stack phase in this run\n")

    # ---- one sublayer at a time
    w("## One sublayer at a time\n")
    w("Median over layers of mean KL, and how many layers pass the budget. "
      "Stateful sublayers (`kv_cache`, `recurrent`) can only be replaced whole in static drop (`mode=all`); "
      "`MB/tok (per-tok)` lists the honest per-token skippable weight bytes (retaining KV writes / recurrent state).\n")
    w("| kind | state | MB static | MB per-tok | " + " | ".join(preds) + " |")
    w("|---|---|---|---|" + "---|" * len(preds))
    for kind in kinds:
        ksel = [r for r in rows if r["kind"] == kind]
        mb_stat = np.median([r.get("module_bytes", 0.0) for r in ksel]) / 1e6 if ksel else 0.0
        mb_sk = np.median([r.get("skippable_bytes_per_tok", r.get("module_bytes", 0.0)) for r in ksel]) / 1e6 if ksel else 0.0
        cells = []
        for p in preds:
            sel = [r for r in ksel if r["predictor"] == p]
            if not sel:
                cells.append("")
                continue
            kl = np.median([r["kl_mean"] for r in sel])
            npass = sum(r["kl_mean"] <= budget for r in sel)
            cells.append(f"{kl:.3g} ({npass}/{len(sel)})")
        w(f"| {kind} | {kind_state[kind]} | {mb_stat:.2f} | {mb_sk:.2f} | " + " | ".join(cells) + " |")
    w("")
    cost_parts = []
    for p in preds:
        ratios = [r["pred_flops"] / r["module_flops"] for r in rows
                  if r["predictor"] == p and r.get("module_flops", 0.0) > 0]
        if ratios:
            cost_parts.append(f"{p} {100 * np.median(ratios):.1f}%")
    if cost_parts:
        w("Predictor FLOP cost as a fraction of the sublayer it replaces (median): " + ", ".join(cost_parts) + "\n")

    # heatmaps
    if kinds and layers and preds:
        panel_w = max(4.2, 0.36 * len(preds))
        fig, axes = plt.subplots(1, len(kinds), figsize=(panel_w * len(kinds) + 1.2, max(4.5, len(layers) * 0.16)), squeeze=False)
        im = None
        for ax, kind in zip(axes[0], kinds):
            M = np.full((len(layers), len(preds)), np.nan)
            for r in rows:
                if r["kind"] == kind:
                    M[layers.index(r["layer"]), preds.index(r["predictor"])] = np.log10(max(r["kl_mean"], 1e-6))
            im = ax.imshow(M, aspect="auto", cmap="viridis_r", vmin=-4, vmax=1)
            ax.set_xticks(range(len(preds)), preds, rotation=50, ha="right", fontsize=8)
            step_y = max(1, len(layers) // 12)
            ax.set_yticks(range(0, len(layers), step_y), [layers[i] for i in range(0, len(layers), step_y)])
            ax.set_title(f"{kind} ({kind_state[kind]})")
            ax.set_ylabel("layer")
        if im is not None:
            fig.colorbar(im, ax=axes[0].tolist(), label="log10 mean KL (lower = safer to replace)")
        fig.savefig(figs / "kl_heatmap.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        w("![KL by layer and predictor](figures/kl_heatmap.png)\n")

    # value-predictability vs harmlessness
    nz_rows = [r for r in rows if r["predictor"] != "zero"]
    if nz_rows:
        fig, ax = plt.subplots(figsize=(6, 4.5))
        for kind in kinds:
            sel = [r for r in nz_rows if r["kind"] == kind]
            if sel:
                ax.scatter([r["r2_fit"] for r in sel], [max(r["kl_mean"], 1e-6) for r in sel],
                           s=10, label=f"{kind} ({kind_state[kind]})", alpha=0.6)
        ax.set_yscale("log")
        ax.set_xlabel("R² of predicted sublayer output (fit set)")
        ax.set_ylabel("mean KL when substituted (eval set)")
        ax.axhline(budget, ls="--", lw=0.8, c="grey")
        ax.legend(fontsize=8)
        fig.savefig(figs / "r2_vs_kl.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        rho = _spearman([r["r2_fit"] for r in nz_rows], [np.log(max(r["kl_mean"], 1e-6)) for r in nz_rows])
        w("## Does an accurate prediction mean a harmless one?\n")
        w(f"Tie-aware Spearman correlation between predictor R² and substitution KL: {rho:+.2f} "
          "(strongly negative = accuracy tracks harmlessness; weak = INTACT regime where KL training is needed).\n")
        w("![R2 vs KL](figures/r2_vs_kl.png)\n")

    # ---- Plato's Key A/B attribution: scale shrinkage & orthogonal geometry
    by_mod_pred = {(r["module"], r["predictor"]): r for r in rows}
    ab_tiers = []
    for base_p in preds:
        if f"{base_p}_scaled" in preds:
            proc_p = "procrustes" if base_p == "full" else f"proc{base_p.removeprefix('rank')}"
            ab_tiers.append((base_p, f"{base_p}_scaled", proc_p if proc_p in preds else None))

    if ab_tiers:
        w("## A/B attribution: scale shrinkage & orthogonal geometry (Plato's Key)\n")
        w("Matched-cost paired A/B comparisons at identical parameter count, FLOPs, and decode bytes:\n"
          "- **Scale effect (`scaled` vs. `raw`)**: exact same subspace $W_r$, rescaled by Frobenius spread "
          "$s = \\sqrt{\\mathrm{tr}(\\Sigma_Y)/\\mathrm{tr}(\\Sigma_{\\hat{Y}})}$ to remove MSE norm shrinkage.\n"
          "- **Geometry effect (`proc` vs. `scaled`)**: orthogonal Procrustes rotation vs. unconstrained linear map "
          "at identical cost and Frobenius spread.\n"
          "- **Combined (`proc` vs. `raw`)**: directly tests *Plato's Key* Fig. 2b inside a single LLM's sublayers.\n")

        def _paired_stats(pairs_list):
            if not pairs_list:
                return None
            kl_a = np.array([a["kl_mean"] for a, _ in pairs_list], dtype=np.float64)
            kl_b = np.array([b["kl_mean"] for _, b in pairs_list], dtype=np.float64)
            dr2 = np.array([b["r2_fit"] - a["r2_fit"] for a, b in pairs_list], dtype=np.float64)
            layer_wins = int(np.sum(kl_b < kl_a))
            rel = (kl_b - kl_a) / np.maximum(kl_a, 1e-6)
            tok_wins, tok_tot = 0, 0
            for a, b in pairs_list:
                ka = tok_kl.get(f"{a['module']}|{a['predictor']}")
                kb = tok_kl.get(f"{b['module']}|{b['predictor']}")
                if ka is not None and kb is not None and ka.size == kb.size:
                    tok_wins += int(np.sum(kb < ka))
                    tok_tot += int(ka.size)
            tok_str = f"{100.0 * tok_wins / tok_tot:.1f}%" if tok_tot > 0 else "n/a"
            return {
                "n": len(pairs_list),
                "layer_win_str": f"{layer_wins}/{len(pairs_list)} ({100.0 * layer_wins / len(pairs_list):.0f}%)",
                "tok_win_str": tok_str,
                "med_rel_pct": float(100.0 * np.median(rel)),
                "med_dr2": float(np.median(dr2)),
            }

        w("### Matched-cost summary (all tapped sublayers)\n")
        w("| tier | comparison | layer wins (B < A) | paired token wins | median ΔKL % | median ΔR² |")
        w("|---|---|---|---|---|---|")
        scale_pts, geom_pts = [], []
        mods_all = sorted({r["module"] for r in rows})
        for base_p, sc_p, pr_p in ab_tiers:
            sc_pairs = [(by_mod_pred[(m, base_p)], by_mod_pred[(m, sc_p)])
                        for m in mods_all if (m, base_p) in by_mod_pred and (m, sc_p) in by_mod_pred]
            st_sc = _paired_stats(sc_pairs)
            if st_sc:
                w(f"| {base_p} | `{sc_p}` vs `{base_p}` (scale) | {st_sc['layer_win_str']} | "
                  f"{st_sc['tok_win_str']} | {st_sc['med_rel_pct']:+.1f}% | {st_sc['med_dr2']:+.3f} |")
            for a, b in sc_pairs:
                scale_pts.append((a["r2_fit"], np.log10(max(b["kl_mean"], 1e-6) / max(a["kl_mean"], 1e-6)),
                                  bool(a.get("stateful", False)), base_p))
            if pr_p:
                gm_pairs = [(by_mod_pred[(m, sc_p)], by_mod_pred[(m, pr_p)])
                            for m in mods_all if (m, sc_p) in by_mod_pred and (m, pr_p) in by_mod_pred]
                st_gm = _paired_stats(gm_pairs)
                if st_gm:
                    w(f"| {base_p} | `{pr_p}` vs `{sc_p}` (geometry) | {st_gm['layer_win_str']} | "
                      f"{st_gm['tok_win_str']} | {st_gm['med_rel_pct']:+.1f}% | {st_gm['med_dr2']:+.3f} |")
                for a, b in gm_pairs:
                    raw_r = by_mod_pred.get((a["module"], base_p), a)
                    geom_pts.append((raw_r["r2_fit"], np.log10(max(b["kl_mean"], 1e-6) / max(a["kl_mean"], 1e-6)),
                                     bool(a.get("stateful", False)), base_p))
                cb_pairs = [(by_mod_pred[(m, base_p)], by_mod_pred[(m, pr_p)])
                            for m in mods_all if (m, base_p) in by_mod_pred and (m, pr_p) in by_mod_pred]
                st_cb = _paired_stats(cb_pairs)
                if st_cb:
                    w(f"| {base_p} | `{pr_p}` vs `{base_p}` (combined) | {st_cb['layer_win_str']} | "
                      f"{st_cb['tok_win_str']} | {st_cb['med_rel_pct']:+.1f}% | {st_cb['med_dr2']:+.3f} |")
        w("")

        # Stratified by stateless/stateful and raw R² bucket to guard against Simpson's paradox.
        w("### Scale-effect stratification (`scaled` vs `raw`, pooled across ranks)\n")
        w("| stratum | pairs | layer wins | paired token wins | median ΔKL % | median scale s |")
        w("|---|---|---|---|---|---|")
        all_sc_pairs = []
        for base_p, sc_p, _ in ab_tiers:
            for m in mods_all:
                if (m, base_p) in by_mod_pred and (m, sc_p) in by_mod_pred:
                    all_sc_pairs.append((by_mod_pred[(m, base_p)], by_mod_pred[(m, sc_p)]))
        strata = [
            ("stateless", [p for p in all_sc_pairs if not p[0].get("stateful", False)]),
            ("stateful", [p for p in all_sc_pairs if p[0].get("stateful", False)]),
            ("raw R² < 0.25 (low signal)", [p for p in all_sc_pairs if p[0]["r2_fit"] < 0.25]),
            ("0.25 <= raw R² < 0.60", [p for p in all_sc_pairs if 0.25 <= p[0]["r2_fit"] < 0.60]),
            ("raw R² >= 0.60 (high signal)", [p for p in all_sc_pairs if p[0]["r2_fit"] >= 0.60]),
        ]
        for lbl, plist in strata:
            st = _paired_stats(plist)
            if st:
                med_s = float(np.median([b.get("scale_factor", 1.0) for _, b in plist]))
                w(f"| {lbl} | {st['n']} | {st['layer_win_str']} | {st['tok_win_str']} | "
                  f"{st['med_rel_pct']:+.1f}% | {med_s:.2f}x |")
        w("")

        if scale_pts:
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
            for ax, pts, title, ylabel in (
                (axes[0], scale_pts, "Scale effect: scaled RRR vs. raw RRR", "log10(KL_scaled / KL_raw)  [<0 = scaled wins]"),
                (axes[1], geom_pts, "Geometry effect: Procrustes vs. scaled RRR", "log10(KL_proc / KL_scaled)  [<0 = Procrustes wins]"),
            ):
                for is_st, lbl, mk in ((False, "stateless", "o"), (True, "stateful", "^")):
                    sub = [p for p in pts if p[2] == is_st]
                    if sub:
                        ax.scatter([p[0] for p in sub], [p[1] for p in sub], s=14, alpha=0.65, marker=mk, label=lbl)
                ax.axhline(0.0, ls="--", lw=0.9, c="grey")
                ax.set_xlabel("raw R² (fit set)")
                ax.set_ylabel(ylabel)
                ax.set_title(title)
                ax.legend(fontsize=8)
            fig.savefig(figs / "plato_ab.png", dpi=130, bbox_inches="tight")
            plt.close(fig)
            w("![Plato's Key A/B attribution](figures/plato_ab.png)\n")

    # per-layer best
    w("## Cheapest passing predictor per sublayer\n")
    w("| sublayer | state | predictor | mean KL | tokens unaffected | bytes saved | FLOPs saved | R² |")
    w("|---|---|---|---|---|---|---|---|")
    choice = {}
    stack_metric = meta.get("stack_metric", "bytes")
    for k in sorted({r["module"] for r in rows}):
        mod_rows = [r for r in rows if r["module"] == k]
        sk = mod_rows[0].get("state_kind", "stateless")
        ok = [r for r in mod_rows if r["kl_mean"] <= budget and r["flops_saved"] > 0
              and (stack_metric != "bytes" or r.get("bytes_saved", 1.0) > 0)]
        if ok:
            key_fn = (lambda r: (r.get("bytes_saved", r["flops_saved"]), -r["kl_mean"])) if stack_metric == "bytes" else (lambda r: (r["flops_saved"], -r["kl_mean"]))
            b = max(ok, key=key_fn)
            choice[k] = b["predictor"]
            bs_pct = (100 * b["bytes_saved"] / b["module_bytes"]) if b.get("module_bytes", 0) > 0 else 0.0
            fs_pct = (100 * b["flops_saved"] / b["module_flops"]) if b.get("module_flops", 0) > 0 else 0.0
            w(f"| {k} | {sk} | {b['predictor']} | {b['kl_mean']:.4f} | {100 * b['frac_tokens_safe']:.1f}% | "
              f"{bs_pct:.0f}% | {fs_pct:.0f}% | {b['r2_fit']:.3f} |")
        else:
            best = min(mod_rows, key=lambda r: r["kl_mean"])
            w(f"| {k} | {sk} | none (best: {best['predictor']} KL {best['kl_mean']:.3f}) | | "
              f"{100 * best['frac_tokens_safe']:.1f}% | | | {best['r2_fit']:.3f} |")
    w("")

    # stack curves (all vs stateless-only)
    if stack_all or stack_stateless:
        fig, ax1 = plt.subplots(figsize=(7.0, 4.5))
        use_bytes_x = any("frac_sublayer_bytes_saved" in s for s in (stack_all or stack_stateless))
        xkey = "frac_sublayer_bytes_saved" if use_bytes_x else "frac_sublayer_flops_saved"
        xlabel = "% of total sublayer decode weight bytes saved" if use_bytes_x else "% of sublayer FLOPs saved"
        if stack_stateless:
            xs = [100 * s[xkey] for s in stack_stateless]
            ax1.plot(xs, [s["kl_mean"] for s in stack_stateless], "o-", ms=4, label="stateless-only mean KL")
            ax1.plot(xs, [s["dnll"] for s in stack_stateless], "o--", ms=3, alpha=0.7, label="stateless-only ΔNLL")
        if stack_all:
            xs = [100 * s[xkey] for s in stack_all]
            ax1.plot(xs, [s["kl_mean"] for s in stack_all], "s-", ms=3, label="all-sublayers (static) mean KL")
            ax1.plot(xs, [s["dnll"] for s in stack_all], "s--", ms=3, alpha=0.6, label="all-sublayers ΔNLL")
        ax1.set_yscale("symlog", linthresh=1e-3)
        ax1.set_xlabel(xlabel)
        ax1.set_ylabel("quality cost")
        ax1.legend(loc="upper left", fontsize=8)
        fig.savefig(figs / "stack_curve.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        w("## Stacking substitutions (errors compound)\n")
        w("![stack curve](figures/stack_curve.png)\n")
        for label, st_rows in (("Stateless-only stack", stack_stateless), ("All-sublayers stack (static drop)", stack_all)):
            if not st_rows:
                continue
            w(f"### {label}\n")
            w("| step | added | state | predictor | single KL | stacked KL | ΔNLL | top-1 | bytes saved | FLOPs saved |")
            w("|---|---|---|---|---|---|---|---|---|---|")
            for s in st_rows:
                bs = f"{100 * s['frac_sublayer_bytes_saved']:.1f}%" if "frac_sublayer_bytes_saved" in s else ""
                w(f"| {s['step']} | {s['added']} | {s.get('state_kind', 'stateless')} | {s['predictor']} | "
                  f"{s['single_kl']:.4f} | {s['kl_mean']:.4f} | {s['dnll']:+.4f} | {100 * s['top1_agree']:.1f}% | "
                  f"{bs} | {100 * s['frac_sublayer_flops_saved']:.1f}% |")
            w("")

    # ---- token level (all vs stateless-only)
    if tok_kl and rows:
        w("## Token level: are the easy tokens the same everywhere?\n")
        mods = sorted({r["module"] for r in rows})
        mod_is_stateful = {r["module"]: bool(r.get("stateful", False)) for r in rows}

        def _collect_keys(mod_list):
            ks = []
            for k in mod_list:
                p = args.token_predictor if f"{k}|{args.token_predictor}" in tok_kl else choice.get(k)
                if p is None:
                    cands = [r["predictor"] for r in rows if r["module"] == k and f"{k}|{r['predictor']}" in tok_kl]
                    p = cands[0] if cands else None
                if p and f"{k}|{p}" in tok_kl:
                    ks.append(f"{k}|{p}")
            return ks

        all_keys = _collect_keys(mods)
        st_keys = _collect_keys([m for m in mods if not mod_is_stateful.get(m, False)])
        if all_keys:
            for lbl, ks in (("All tapped sublayers", all_keys), ("Stateless sublayers only", st_keys)):
                if not ks:
                    continue
                K = np.stack([tok_kl[k].astype(np.float32) for k in ks])
                sc = (K < safe).sum(0)
                qs = np.quantile(sc, [0.1, 0.5, 0.9])
                C = _spearman_matrix(K)
                off = C[~np.eye(len(ks), dtype=bool)]
                off = off[np.isfinite(off)]
                mean_rho = float(off.mean()) if off.size else float("nan")
                w(f"- **{lbl}** ({len(ks)} sublayers, target `{args.token_predictor}`): "
                  f"10th / 50th / 90th percentile unaffected = {qs[0]:.0f} / {qs[1]:.0f} / {qs[2]:.0f}; "
                  f"mean pairwise Spearman rho = {mean_rho:+.2f}")
            w("")
            plot_keys = st_keys if st_keys else all_keys
            plot_lbl = "stateless sublayers" if st_keys else "sublayers"
            K = np.stack([tok_kl[k].astype(np.float32) for k in plot_keys])
            safe_count = (K < safe).sum(0)
            fig, ax = plt.subplots(figsize=(6, 3.5))
            ax.hist(safe_count, bins=min(40, len(plot_keys) + 1))
            ax.set_xlabel(f"{plot_lbl} replaceable for this token (of {len(plot_keys)})")
            ax.set_ylabel("tokens")
            fig.savefig(figs / "token_safe_hist.png", dpi=130, bbox_inches="tight")
            plt.close(fig)
            w("![per-token](figures/token_safe_hist.png)\n")

            eval_ids_path = run / "eval_ids.npy"
            if args.model and eval_ids_path.exists():
                ids = np.load(eval_ids_path)
                seq = meta["seq_len"]
                n_seq = len(ids) // seq
                targets_pos = np.concatenate([np.arange(s * seq, s * seq + seq - 1) for s in range(n_seq)])
                decode = None
                try:
                    from transformers import AutoTokenizer
                    from huggingface_hub import snapshot_download
                    path = args.model if Path(args.model).exists() else snapshot_download(
                        args.model, allow_patterns=["*.json", "*.txt", "*.model"]
                    )
                    t = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
                    decode = lambda arr: t.decode(list(arr)).replace("\n", " ").replace("|", "/")
                except Exception as e:  # noqa: BLE001
                    w(f"(could not load tokenizer for decoding: {e!r})\n")
                if decode and len(targets_pos) == len(safe_count):
                    order = np.argsort(safe_count)
                    for title, idx in (("most routine", order[::-1][:15]), ("least routine", order[:15])):
                        w(f"**{title} positions** ({plot_lbl})\n")
                        w("| replaceable | context | current token |")
                        w("|---|---|---|")
                        for i in idx:
                            pos = targets_pos[i]
                            ctx = decode(ids[max(0, pos - 12):pos + 1])
                            w(f"| {safe_count[i]}/{len(plot_keys)} | …{ctx} | `{decode(ids[pos:pos + 1])}` |")
                        w("")

    # ---- pre-norm residual stream diagnostics (Stage 3 reference)
    prenorm_diag = {k: v for k, v in diag.items() if k.endswith(".prenorm")}
    sub_diag = {k: v for k, v in diag.items() if not k.endswith(".prenorm")}
    if prenorm_diag:
        w("## Pre-norm residual stream profile (Stage 3 supply-guard reference)\n")
        w("Captured before each block's entry layernorm. Comparing **raw** vs. **base-RMS-normalized** "
          "(each channel divided by the frozen Stage 1 per-channel RMS saved in `channel_rms.npz`) shows "
          "how massive-activation channels skew raw `f`/`erank`/`PR`.\n")
        pks = sorted(prenorm_diag, key=lambda k: int(k[1:k.index(".")]))
        pls = [int(k[1:k.index(".")]) for k in pks]
        raw_f = [prenorm_diag[k]["f"] for k in pks]
        raw_er = [prenorm_diag[k]["erank"] for k in pks]
        raw_pr = [prenorm_diag[k].get("pr", float("nan")) for k in pks]
        raw_fe = [prenorm_diag[k].get("f_exc", float("nan")) for k in pks]
        mmr = [prenorm_diag[k].get("max_to_median_rms", float("nan")) for k in pks]
        nf = [prenorm_diag[k].get("rms_normed", {}).get("f", float("nan")) for k in pks]
        ner = [prenorm_diag[k].get("rms_normed", {}).get("erank", float("nan")) for k in pks]
        npr = [prenorm_diag[k].get("rms_normed", {}).get("pr", float("nan")) for k in pks]
        nfe = [prenorm_diag[k].get("rms_normed", {}).get("f_exc", float("nan")) for k in pks]
        w("| quantity (median over layers) | raw pre-norm | base-RMS-normalized |")
        w("|---|---|---|")
        w(f"| f (varying energy fraction) | {np.nanmedian(raw_f):.3f} | {np.nanmedian(nf):.3f} |")
        w(f"| effective rank (erank) | {np.nanmedian(raw_er):.1f} | {np.nanmedian(ner):.1f} |")
        w(f"| Participation Ratio (PR, SVD-free) | {np.nanmedian(raw_pr):.1f} | {np.nanmedian(npr):.1f} |")
        w(f"| SADL excitation (F_exc, Cholesky) | {np.nanmedian(raw_fe):.3f} | {np.nanmedian(nfe):.3f} |")
        w(f"| max / median channel RMS (massive activations) | {np.nanmedian(mmr):.1f}x | 1.0x |")
        w("")
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        axes[0].plot(pls, raw_f, "o--", ms=3, label="raw f")
        axes[0].plot(pls, nf, "s-", ms=3, label="RMS-normed f")
        axes[0].plot(pls, nfe, "^-", ms=3, label="RMS-normed F_exc")
        axes[0].set_ylabel("fraction / score"); axes[0].set_xlabel("layer"); axes[0].legend(fontsize=8)
        axes[1].plot(pls, raw_er, "o--", ms=3, label="raw erank")
        axes[1].plot(pls, ner, "s-", ms=3, label="RMS-normed erank")
        axes[1].plot(pls, npr, "^-", ms=3, label="RMS-normed PR")
        axes[1].set_ylabel("effective dimensionality"); axes[1].set_xlabel("layer"); axes[1].legend(fontsize=8)
        fig.savefig(figs / "prenorm_profile.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        w("![pre-norm residual profile](figures/prenorm_profile.png)\n")

    # ---- sublayer shared-component profile (SADL diagnostic)
    if sub_diag:
        w("## Sublayer input/output shared component and rank\n")
        w("Medians over layers. Note: sublayer inputs sit *after* block RMSNorm; use the pre-norm section "
          "above for Stage 3 residual-stream references.\n")
        w("| kind | f in | f out | erank in | erank out | PR out | F_exc out | cos out |")
        w("|---|---|---|---|---|---|---|---|")
        dk = {}
        for k, v in sub_diag.items():
            dk.setdefault(k.split(".", 1)[1], []).append(v)
        for kind, vs in sorted(dk.items()):
            med = lambda side, key: np.nanmedian([v[side].get(key, float("nan")) for v in vs])
            w(f"| {kind} | {med('in', 'f'):.3f} | {med('out', 'f'):.3f} | {med('in', 'erank'):.1f} | "
              f"{med('out', 'erank'):.1f} | {med('out', 'pr'):.1f} | {med('out', 'f_exc'):.3f} | "
              f"{med('out', 'mean_cos'):.3f} |")
        w("")
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        for kind in sorted(dk):
            ks = sorted((k for k in sub_diag if k.split(".", 1)[1] == kind),
                        key=lambda k: int(k[1:k.index(".")]))
            ls = [int(k[1:k.index(".")]) for k in ks]
            axes[0].plot(ls, [sub_diag[k]["out"]["f"] for k in ks], "o-", ms=3, label=f"{kind} out")
            axes[0].plot(ls, [sub_diag[k]["in"]["f"] for k in ks], ":", lw=1, label=f"{kind} in")
            axes[1].plot(ls, [sub_diag[k]["out"]["erank"] for k in ks], "o-", ms=3, label=f"{kind} out")
        axes[0].set_ylabel("f (varying share of energy)"); axes[0].set_xlabel("layer"); axes[0].legend(fontsize=7)
        axes[1].set_ylabel("effective rank of output"); axes[1].set_xlabel("layer"); axes[1].legend(fontsize=7)
        fig.savefig(figs / "shared_component.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
        w("![shared component by layer](figures/shared_component.png)\n")
        pairs = [(sub_diag[r["module"]]["out"]["f"], np.log(max(r["kl_mean"], 1e-6)))
                 for r in rows if r["predictor"] == "mean" and r["module"] in sub_diag]
        if len(pairs) > 3:
            a = np.array(pairs)
            rho = _spearman(a[:, 0], a[:, 1])
            w(f"Tie-aware Spearman correlation between output `f` and constant (`mean`) predictor KL: {rho:+.2f}.\n")

    # ---- Counterfactual Residual Reuse & anchored delta vs from-scratch
    if odd_rows:
        w("## Counterfactual Residual Reuse & anchored delta vs. from-scratch (odd positions)\n")
        w("All rows below replace the sublayer output at odd positions only and score those positions:\n"
          "- `full@odd`: factual linear predictor $\\mu(x_t)$ from scratch.\n"
          "- `cf_*@odd`: **Counterfactual Residual Reuse** (arXiv:2611.24778 Eq. 6), "
          "$\\hat{y}_t = \\mu(x_t) + (y_{t-1} - \\mu(x_{t-1}))$ using the factual predictor with zero extra params.\n"
          "- `delta_*@odd`: difference-fitted $\\hat{y}_t = y_{t-1} + W(x_t - x_{t-1}) + b$.\n\n"
          "> [!NOTE]\n"
          "> Rows marked `state_preserved` are stateful (`kv_cache` / `recurrent`): in the parallel eval pass, "
          "their real KV writes / recurrent state updates still ran on odd positions.\n")
        opreds = []
        for r in odd_rows:
            if r["predictor"] not in opreds:
                opreds.append(r["predictor"])
        w("| kind | state | " + " | ".join(opreds) + " |")
        w("|---|---|" + "---|" * len(opreds))
        okinds = sorted({r["kind"] for r in odd_rows})
        for kind in okinds:
            ksel = [r for r in odd_rows if r["kind"] == kind]
            ref = {r["module"]: r["kl_mean"] for r in ksel if r["predictor"] == "full@odd"}
            st_lbl = ksel[0].get("state_kind", "stateless")
            if any(r.get("state_preserved") for r in ksel):
                st_lbl += " (state_preserved)"
            cells = []
            for p in opreds:
                sel = [r for r in ksel if r["predictor"] == p]
                if not sel:
                    cells.append("")
                    continue
                med = np.median([r["kl_mean"] for r in sel])
                if p == "full@odd":
                    cells.append(f"{med:.3g}")
                else:
                    wins = sum(r["kl_mean"] < ref.get(r["module"], np.inf) for r in sel)
                    cells.append(f"{med:.3g} (beats {wins}/{len(sel)})")
            w(f"| {kind} | {st_lbl} | " + " | ".join(cells) + " |")
        w("")

    (run / "report.md").write_text("\n".join(md))
    print(f"wrote {run / 'report.md'}")


if __name__ == "__main__":
    main()
