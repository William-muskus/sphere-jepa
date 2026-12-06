"""Per-operation predictability probe for a pretrained LM, in MLX.

Question: which sublayer outputs (attention / MLP / MoE residual updates) can
be replaced by a much cheaper learned predictor without changing the model's
next-token distribution?

Phases
  1. fit    Run the model on fit text. For every tapped sublayer, accumulate
            sufficient statistics of (sublayer input -> sublayer output) and
            fit closed-form predictors: zero (skip), mean, reduced-rank linear
            at several ranks, full linear.
  2. sweep  On held-out text, substitute ONE sublayer at a time with each
            predictor. Measure per-token KL(full || substituted) of the
            next-token distribution, change in NLL, top-1 agreement.
  3. stack  Per sublayer, pick the cheapest predictor whose single-substitution
            KL stays under a budget. Substitute sublayers cumulatively, best
            first, and measure quality against compute saved, so errors can
            compound.

Outputs (in --out): sweep.json (all metrics), token_kl.npz (per-token KL for
every sublayer x predictor, for token-level analysis), eval_ids.npy,
predictors/*.npz (so --resume skips the fit).

Run `python check.py` first, then `python probe.py --help`.
"""

import argparse
import json
import math
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

DEFAULT_SUBLAYERS = (
    "self_attn", "linear_attn", "attn", "attention",
    "mlp", "feed_forward", "block_sparse_moe",
)
EXPERT_KEYS = ("switch_mlp", "experts")
ATTN_KEYS = ("self_attn", "attn", "attention")


# ------------------------------------------------------------------ loading

def load_model(path, loader="auto"):
    """Load with mlx-lm, falling back to mlx-vlm for multimodal checkpoints."""
    errors = []
    if loader in ("auto", "mlx_lm"):
        try:
            from mlx_lm import load
            model, tok = load(path)
            return model, tok, "mlx_lm"
        except Exception as e:  # noqa: BLE001
            errors.append(f"mlx_lm: {e!r}")
            if loader == "mlx_lm":
                raise
    if loader in ("auto", "mlx_vlm"):
        try:
            from mlx_vlm import load
            model, proc = load(path)
            tok = getattr(proc, "tokenizer", proc)
            return model, tok, "mlx_vlm"
        except Exception as e:  # noqa: BLE001
            errors.append(f"mlx_vlm: {e!r}")
    raise RuntimeError("could not load model:\n  " + "\n  ".join(errors))


def text_model(model):
    """The callable that maps token ids -> logits (strips a vision wrapper)."""
    return getattr(model, "language_model", model)


def cfg(a, key, default=None):
    if isinstance(a, dict):
        return a.get(key, default)
    return getattr(a, key, default)


def model_args(model):
    """The text model's config (hidden_size, vocab_size, heads, experts...)."""
    for obj in (model, text_model(model), getattr(text_model(model), "model", None)):
        a = getattr(obj, "args", None) or getattr(obj, "config", None)
        if a is None:
            continue
        if cfg(a, "hidden_size") is None and cfg(a, "text_config") is not None:
            a = cfg(a, "text_config")
        if cfg(a, "hidden_size") is not None:
            return a
    raise RuntimeError("could not find model args/config with hidden_size")


def get_layers(model):
    tm = text_model(model)
    for obj in (tm, getattr(tm, "model", None)):
        if obj is not None and hasattr(obj, "layers"):
            return obj.layers
    raise RuntimeError("could not find transformer layers on model")


# --------------------------------------------------------------------- taps

class Controller:
    """Shared, non-module state for all taps."""

    def __init__(self):
        self.record = False
        self.subs = {}       # tap name -> predictor (callable on mx array)
        self.stats = {}      # tap name -> Stats


class Tap(nn.Module):
    """Wraps one sublayer. Records (input, output) or replaces the output."""

    def __init__(self, inner, name, ctl):
        super().__init__()
        self.inner = inner
        object.__setattr__(self, "_tap_name", name)
        object.__setattr__(self, "_ctl", ctl)
        object.__setattr__(self, "_tuple_out", None)

    def __call__(self, x, *args, **kwargs):
        ctl, name = self._ctl, self._tap_name
        pred = ctl.subs.get(name)
        if pred is not None and self._tuple_out is False:
            # Plain-array sublayer: skip it entirely.
            return pred(x).astype(x.dtype)
        y = self.inner(x, *args, **kwargs)
        is_tuple = isinstance(y, tuple)
        if self._tuple_out is None:
            object.__setattr__(self, "_tuple_out", is_tuple)
        main = y[0] if is_tuple else y
        if pred is not None:
            # Sublayer returns extra outputs (aux loss, cache...): keep them,
            # replace the main output. Quality is measured the same way.
            new = pred(x).astype(main.dtype)
            return (new,) + tuple(y[1:]) if is_tuple else new
        if ctl.record and name in ctl.stats:
            ctl.stats[name].add(x, main)
        return y


def install_taps(model, ctl, sublayer_names=DEFAULT_SUBLAYERS):
    taps = {}
    for i, block in enumerate(get_layers(model)):
        for nm in sublayer_names:
            if nm in block and isinstance(block[nm], nn.Module) and not isinstance(block[nm], Tap):
                name = f"L{i:03d}.{nm}"
                tap = Tap(block[nm], name, ctl)
                setattr(block, nm, tap)
                taps[name] = tap
    if not taps:
        raise RuntimeError("no sublayers found; pass --sublayers with this architecture's names "
                           "(run check.py to print the block structure)")
    return taps


def layer_of(tap_name):
    return int(tap_name[1:tap_name.index(".")])


# -------------------------------------------------------------------- costs

def weight_params(module, moe_active_frac):
    """Active weight parameters per token (matmul weights only, estimate)."""
    total = 0.0
    for name, m in module.named_modules():
        w = m.get("weight") if isinstance(m, dict) else None
        if not isinstance(w, mx.array) or w.ndim < 2 or "embed" in name:
            continue
        n = float(w.size)
        if "scales" in m:  # quantized: weights packed into uint32
            n = n * 32 / getattr(m, "bits", 4)
        if any(k in name for k in EXPERT_KEYS):
            n *= moe_active_frac
        total += n
    return total


def sublayer_flops(tap_name, module, a, seq_len, moe_active_frac):
    """FLOPs per token for one sublayer: weight matmuls (+ full-attention scores).

    Attention score cost assumes standard softmax attention over mean context
    T/2. For linear / sparse attention variants this is an overestimate of the
    score term; the weight term dominates at the default seq_len anyway.
    """
    f = 2.0 * weight_params(module, moe_active_frac)
    if tap_name.split(".", 1)[1] in ATTN_KEYS:
        heads = cfg(a, "num_attention_heads", 0) or 0
        hd = cfg(a, "head_dim", None) or cfg(a, "hidden_size") // max(heads, 1)
        f += 2 * 2 * heads * hd * (seq_len / 2)
    return f


# --------------------------------------------------------------- statistics

class Stats:
    """Running sums for least squares of y on [x, 1] (float64, on CPU)."""

    def __init__(self, d_in, d_out):
        self.n = 0
        self.xtx = np.zeros((d_in + 1, d_in + 1))
        self.xty = np.zeros((d_in + 1, d_out))
        self.yy = 0.0
        self.ysum = np.zeros(d_out)

    def add(self, x, y):
        # Per-batch products on the GPU in float32, accumulated in float64.
        x = x.reshape(-1, x.shape[-1]).astype(mx.float32)
        y = y.reshape(-1, y.shape[-1]).astype(mx.float32)
        xa = mx.concatenate([x, mx.ones((x.shape[0], 1))], axis=1)
        xtx, xty = xa.T @ xa, xa.T @ y
        yy, ysum = mx.sum(y * y), mx.sum(y, axis=0)
        mx.eval(xtx, xty, yy, ysum)
        self.n += x.shape[0]
        self.xtx += np.asarray(xtx, dtype=np.float64)
        self.xty += np.asarray(xty, dtype=np.float64)
        self.yy += float(yy.item())
        self.ysum += np.asarray(ysum, dtype=np.float64)


def fit_predictors(st, ranks, ridge):
    """Closed-form predictors from sufficient statistics.

    Returns {name: (A, B, n_params, r2_fit)}; prediction = [x,1] @ A (@ B).
    Reduced-rank regression: project the ridge solution onto the top-r
    principal directions of its fitted outputs (optimal rank-r linear map).
    """
    d1, dout = st.xty.shape
    n = st.n
    mean = st.ysum / n
    sst = st.yy - n * float(mean @ mean)

    # Ridge in per-dimension RMS-standardized coordinates, so a few
    # high-magnitude input dimensions do not set the penalty for all others.
    D = np.sqrt(np.maximum(np.diag(st.xtx) / n, 1e-12))
    D[-1] = 1.0
    G = st.xtx / np.outer(D, D)
    reg = ridge * n * np.eye(d1)
    reg[-1, -1] = 0.0
    W = np.linalg.solve(G + reg, st.xty / D[:, None]) / D[:, None]

    def r2(Wp):
        sse = st.yy - 2 * np.sum(Wp * st.xty) + np.sum(Wp * (st.xtx @ Wp))
        return float(1.0 - sse / sst)

    out = {}
    zero = np.zeros_like(W)
    out["zero"] = (zero, None, 0, r2(zero))
    Wm = np.zeros_like(W)
    Wm[-1] = mean
    out["mean"] = (Wm, None, dout, r2(Wm))

    evals, evecs = np.linalg.eigh(W.T @ st.xtx @ W)
    order = np.argsort(evals)[::-1]
    for r in ranks:
        if r >= min(d1 - 1, dout):
            continue
        V = evecs[:, order[:r]]
        A = W @ V
        out[f"rank{r}"] = (A, V.T, d1 * r + r * dout, r2(A @ V.T))
    out["full"] = (W, None, d1 * dout, r2(W))
    return out


class LinearPredictor:
    """prediction = x @ W + b (@ B)."""

    def __init__(self, A, B):
        A = np.asarray(A, dtype=np.float32)
        self.zero = not np.any(A)
        self.W = mx.array(A[:-1])
        self.b = mx.array(A[-1])
        self.B = None if B is None else mx.array(np.asarray(B, dtype=np.float32))

    def __call__(self, x):
        out_dim = self.b.shape[0] if self.B is None else self.B.shape[1]
        if self.zero:
            return mx.zeros(x.shape[:-1] + (out_dim,))
        h = x.astype(mx.float32) @ self.W + self.b
        return h if self.B is None else h @ self.B


def save_predictors(path, fitted):
    arrays, info = {}, {}
    for p, (A, B, n, r2) in fitted.items():
        arrays[f"{p}__A"] = A.astype(np.float32)
        if B is not None:
            arrays[f"{p}__B"] = B.astype(np.float32)
        info[p] = {"params": int(n), "r2_fit": r2}
    np.savez(path, **arrays, __info__=np.array(json.dumps(info)))


def load_predictors(path):
    z = np.load(path)
    info = json.loads(str(z["__info__"]))
    return {p: (z[f"{p}__A"], z[f"{p}__B"] if f"{p}__B" in z else None, v["params"], v["r2_fit"])
            for p, v in info.items()}


# --------------------------------------------------------------------- data

def load_tokens(tokenizer, split, n_tokens, text_file=None):
    if text_file:
        text = Path(text_file).read_text()
    else:
        from datasets import load_dataset
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split=split)
        parts, total = [], 0
        for row in ds:
            t = row["text"]
            if t.strip():
                parts.append(t)
                total += len(t)
            if total > n_tokens * 8:
                break
        text = "".join(parts)
    ids = list(tokenizer.encode(text))
    if len(ids) < n_tokens:
        raise RuntimeError(f"only {len(ids)} tokens available from {split}, need {n_tokens}")
    return ids[:n_tokens]


def make_batches(ids, seq_len, batch_size):
    n_seq = len(ids) // seq_len
    seqs = np.array(ids[: n_seq * seq_len]).reshape(n_seq, seq_len)
    return [mx.array(seqs[i:i + batch_size]) for i in range(0, n_seq, batch_size)]


# ---------------------------------------------------------------- measuring

def logprobs(model, x):
    out = text_model(model)(x)
    if isinstance(out, tuple):
        out = out[0]
    if hasattr(out, "logits"):
        out = out.logits
    return nn.log_softmax(out.astype(mx.float32), axis=-1)


def compare(base_lp, lp, x):
    """Per-token KL(base || sub), NLL of the true next token, top-1 agreement.

    The last position of each sequence has no target and is dropped.
    """
    targets = x[:, 1:]
    b, s = base_lp[:, :-1], lp[:, :-1]
    kl = mx.sum(mx.exp(b) * (b - s), axis=-1)
    nll = -mx.take_along_axis(s, targets[..., None], axis=-1)[..., 0]
    agree = mx.argmax(b, -1) == mx.argmax(s, -1)
    mx.eval(kl, nll, agree)
    return np.asarray(kl).ravel(), np.asarray(nll).ravel(), np.asarray(agree).ravel()


def summarize(kl, nll, agree, base_nll, safe_thr):
    kl = np.maximum(kl, 0.0)
    return {
        "kl_mean": float(kl.mean()),
        "kl_p50": float(np.median(kl)),
        "kl_p95": float(np.quantile(kl, 0.95)),
        "frac_tokens_safe": float((kl < safe_thr).mean()),
        "top1_agree": float(agree.mean()),
        "dnll": float(nll.mean() - base_nll.mean()),
    }


class BaseCache:
    """Unsubstituted log-probs per eval batch; kept in memory if it fits."""

    def __init__(self, model, batches, vocab, limit_gb):
        self.model, self.batches = model, batches
        n_tok = sum(int(b.size) for b in batches)
        self.keep = n_tok * vocab * 4 / 1e9 < limit_gb
        self.cache = {}

    def __call__(self, i):
        if i in self.cache:
            return self.cache[i]
        lp = logprobs(self.model, self.batches[i])
        mx.eval(lp)
        if self.keep:
            self.cache[i] = lp
        return lp


# --------------------------------------------------------------------- main

def parse_layers(spec):
    keep = set()
    for part in spec.split(","):
        a, _, b = part.partition("-")
        keep.update(range(int(a), int(b or a) + 1))
    return keep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF repo id or local path of an MLX checkpoint")
    ap.add_argument("--loader", default="auto", choices=["auto", "mlx_lm", "mlx_vlm"])
    ap.add_argument("--sublayers", default=",".join(DEFAULT_SUBLAYERS),
                    help="block attribute names to tap (see check.py output)")
    ap.add_argument("--out", default="results/run")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--fit-tokens", type=int, default=131072)
    ap.add_argument("--eval-tokens", type=int, default=4096)
    ap.add_argument("--ranks", default="16,64,256")
    ap.add_argument("--ridge", type=float, default=1e-3)
    ap.add_argument("--safe-kl", type=float, default=0.01,
                    help="per-token KL (nats) below which a token counts as unaffected")
    ap.add_argument("--budget-kl", type=float, default=0.01,
                    help="max mean KL a single substitution may cost to enter the stack")
    ap.add_argument("--layers", default=None, help="subset of layers, e.g. 0-3,10 (default: all)")
    ap.add_argument("--fit-text", default=None, help="plain-text file instead of WikiText-103 validation")
    ap.add_argument("--eval-text", default=None, help="plain-text file instead of WikiText-103 test")
    ap.add_argument("--base-cache-gb", type=float, default=8.0,
                    help="keep baseline log-probs in memory if they fit in this many GB")
    ap.add_argument("--skip-stack", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="reuse saved predictors and finished sweep rows in --out")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "predictors").mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def log(*a):
        print(f"[{(time.time() - t0) / 60:6.1f} min]", *a, flush=True)

    model, tok, loader = load_model(args.model, args.loader)
    a = model_args(model)
    ctl = Controller()
    all_taps = install_taps(model, ctl, tuple(args.sublayers.split(",")))
    taps = all_taps
    if args.layers:
        keep = parse_layers(args.layers)
        taps = {k: v for k, v in all_taps.items() if layer_of(k) in keep}
    n_exp = cfg(a, "num_experts") or cfg(a, "n_routed_experts") or cfg(a, "num_local_experts")
    k_exp = cfg(a, "num_experts_per_tok")
    moe_frac = (k_exp / n_exp) if (n_exp and k_exp) else 1.0
    d = cfg(a, "hidden_size")
    vocab = cfg(a, "vocab_size")

    cost = {k: sublayer_flops(k, t.inner, a, args.seq_len, moe_frac) for k, t in all_taps.items()}
    total_flops = sum(cost.values())
    lm_head = 2.0 * d * vocab
    log(f"loaded {args.model} via {loader}: {len(taps)}/{len(all_taps)} taps, d={d}, "
        f"vocab={vocab}, moe_active_frac={moe_frac:.4f}")
    log(f"tapped sublayer FLOPs/token {total_flops / 1e9:.3f} G (+ lm head {lm_head / 1e9:.3f} G)")

    # ---- phase 1: fit
    ranks = [int(r) for r in args.ranks.split(",") if r]
    fitted = {}
    todo = [k for k in taps if not (args.resume and (out / "predictors" / f"{k}.npz").exists())]
    for k in taps:
        if k not in todo:
            fitted[k] = load_predictors(out / "predictors" / f"{k}.npz")
    if todo:
        fit_ids = load_tokens(tok, "validation", args.fit_tokens, args.fit_text)
        fit_batches = make_batches(fit_ids, args.seq_len, args.batch_size)
        # Stats cost 16 * (d+1)^2 bytes per tap; fit in groups that stay < ~8 GB.
        per_tap = 16 * (d + 1) ** 2
        group = max(1, int(8e9 // per_tap))
        for g in range(0, len(todo), group):
            names = todo[g:g + group]
            ctl.stats = {k: Stats(d, d) for k in names}
            ctl.record = True
            for j, x in enumerate(fit_batches):
                mx.eval(logprobs(model, x))
                if (j + 1) % 8 == 0 or j + 1 == len(fit_batches):
                    log(f"fit group {g // group + 1}/{math.ceil(len(todo) / group)} "
                        f"batch {j + 1}/{len(fit_batches)}")
            ctl.record = False
            for k in names:
                fitted[k] = fit_predictors(ctl.stats[k], ranks, args.ridge)
                save_predictors(out / "predictors" / f"{k}.npz", fitted[k])
            ctl.stats = {}
        log("predictors fitted")
    preds = {k: {p: LinearPredictor(A, B) for p, (A, B, _, _) in f.items()} for k, f in fitted.items()}

    # ---- phase 2: one-at-a-time sweep
    eval_ids = load_tokens(tok, "test", args.eval_tokens, args.eval_text)
    np.save(out / "eval_ids.npy", np.array(eval_ids))
    eval_batches = make_batches(eval_ids, args.seq_len, args.batch_size)
    base = BaseCache(model, eval_batches, vocab, args.base_cache_gb)
    ctl.subs = {}
    base_nll = np.concatenate([compare(base(i), base(i), x)[1] for i, x in enumerate(eval_batches)])

    meta = dict(vars(args), loader=loader, n_taps=len(taps), d=d, vocab=vocab,
                moe_active_frac=moe_frac, sublayer_flops_total=total_flops,
                lm_head_flops=lm_head, base_nll=float(base_nll.mean()),
                eval_tokens_scored=int(base_nll.size),
                module_flops=cost)
    sweep_path = out / "sweep.json"
    tok_path = out / "token_kl.npz"
    rows, token_kl = [], {}
    if args.resume and sweep_path.exists():
        rows = json.load(open(sweep_path)).get("sweep", [])
        if tok_path.exists():
            token_kl = dict(np.load(tok_path))
    done = {r["module"] for r in rows}

    for n_done, k in enumerate(taps, 1):
        if k in done:
            continue
        for p, pred in preds[k].items():
            kls, nlls, ags = [], [], []
            for i, x in enumerate(eval_batches):
                b = base(i)  # before substituting: the baseline must be unmodified
                ctl.subs = {k: pred}
                r = compare(b, logprobs(model, x), x)
                ctl.subs = {}
                kls.append(r[0]); nlls.append(r[1]); ags.append(r[2])
            kl = np.concatenate(kls)
            s = summarize(kl, np.concatenate(nlls), np.concatenate(ags), base_nll, args.safe_kl)
            n_params, r2 = fitted[k][p][2], fitted[k][p][3]
            s.update(module=k, layer=layer_of(k), kind=k.split(".", 1)[1], predictor=p,
                     module_flops=cost[k], pred_flops=2.0 * n_params, params=n_params, r2_fit=r2)
            s["flops_saved"] = cost[k] - s["pred_flops"]
            rows.append(s)
            token_kl[f"{k}|{p}"] = kl.astype(np.float16)
        json.dump({"meta": meta, "sweep": rows}, open(sweep_path, "w"), indent=1)
        np.savez_compressed(tok_path, **token_kl)
        best = min((r for r in rows if r["module"] == k), key=lambda r: r["kl_mean"])
        log(f"sweep {n_done}/{len(taps)} {k}: best {best['predictor']} kl={best['kl_mean']:.4f}")

    if args.skip_stack:
        log("done (stack skipped)")
        return

    # ---- phase 3: cumulative stacking
    choice = {}
    for k in taps:
        ok = [r for r in rows if r["module"] == k and r["kl_mean"] <= args.budget_kl and r["flops_saved"] > 0]
        if ok:
            choice[k] = max(ok, key=lambda r: r["flops_saved"])
    order = sorted(choice, key=lambda k: choice[k]["kl_mean"] / max(choice[k]["flops_saved"], 1.0))
    log(f"stacking {len(order)} sublayers that pass budget_kl={args.budget_kl}")
    stack_rows, saved, active = [], 0.0, {}
    for step, k in enumerate(order, 1):
        active[k] = preds[k][choice[k]["predictor"]]
        saved += choice[k]["flops_saved"]
        kls, nlls, ags = [], [], []
        for i, x in enumerate(eval_batches):
            ctl.subs = {}
            b = base(i)
            ctl.subs = dict(active)
            r = compare(b, logprobs(model, x), x)
            ctl.subs = {}
            kls.append(r[0]); nlls.append(r[1]); ags.append(r[2])
        s = summarize(np.concatenate(kls), np.concatenate(nlls), np.concatenate(ags), base_nll, args.safe_kl)
        s.update(step=step, added=k, predictor=choice[k]["predictor"], single_kl=choice[k]["kl_mean"],
                 frac_sublayer_flops_saved=saved / total_flops,
                 frac_total_flops_saved=saved / (total_flops + lm_head))
        stack_rows.append(s)
        json.dump({"meta": meta, "sweep": rows, "stack": stack_rows}, open(sweep_path, "w"), indent=1)
        log(f"stack {step}/{len(order)} +{k}:{s['predictor']} saved={s['frac_sublayer_flops_saved']:.3f} "
            f"kl={s['kl_mean']:.4f} dnll={s['dnll']:+.4f}")
    log("done")


if __name__ == "__main__":
    main()
