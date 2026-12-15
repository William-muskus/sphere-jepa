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

v1.1 additions
  - Shared-component diagnostics per sublayer input and output (after SADL,
    arXiv 2611.21596): fraction of energy that varies across tokens, effective
    rank, mean pairwise cosine, norm of the mean vector. Free: computed from
    the fit statistics.
  - Anchored delta predictors (after Counterfactual World Models, arXiv
    2611.24778): at odd positions, y_t = y_{t-1} (measured) + f(x_t - x_{t-1}).
    Compared against the from-scratch full linear predictor under the same
    odd-position substitution ("full@odd").
  - Bytes of weights a decode step loads per sublayer (MoE: active share).

Outputs (in --out): sweep.json (all metrics), diagnostics.json, token_kl.npz
(per-token KL for every sublayer x predictor), eval_ids.npy, predictors/*.npz
(so --resume skips the fit).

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
        self.stats = {}      # tap name -> Stats (x -> y)
        self.dstats = {}     # tap name -> Stats (x_t - x_{t-1} -> y_t - y_{t-1})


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
        if pred is not None and pred.mode == "all" and self._tuple_out is False:
            # Plain-array sublayer replaced everywhere: skip it entirely.
            return pred(x).astype(x.dtype)
        y = self.inner(x, *args, **kwargs)
        is_tuple = isinstance(y, tuple)
        if self._tuple_out is None:
            object.__setattr__(self, "_tuple_out", is_tuple)
        main = y[0] if is_tuple else y
        if pred is not None:
            # Sublayer returns extra outputs (aux loss, cache...): keep them,
            # replace the main output. Quality is measured the same way.
            new = pred(x) if pred.mode == "all" else pred.apply(x, main)
            new = new.astype(main.dtype)
            return (new,) + tuple(y[1:]) if is_tuple else new
        if ctl.record:
            if name in ctl.stats:
                ctl.stats[name].add(x, main)
            if name in ctl.dstats and x.ndim == 3 and x.shape[1] > 1:
                ctl.dstats[name].add(x[:, 1:] - x[:, :-1], main[:, 1:] - main[:, :-1])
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


def module_bytes(module, moe_active_frac):
    """Bytes of parameters a decode step loads for this sublayer (experts: active share)."""
    from mlx.utils import tree_flatten
    total = 0.0
    for name, arr in tree_flatten(module.parameters()):
        if not isinstance(arr, mx.array):
            continue
        b = float(arr.nbytes)
        if any(k in name for k in EXPERT_KEYS):
            b *= moe_active_frac
        total += b
    return total


# --------------------------------------------------------------- statistics

def _unit_sum(u):
    norm = mx.sqrt(mx.sum(u * u, axis=1, keepdims=True))
    return mx.sum(u / mx.maximum(norm, 1e-12), axis=0)


class Stats:
    """Running sums (float64, on CPU) for least squares of y on [x, 1].

    With diagnostics=True it also keeps what the shared-component and rank
    profiles of x and y need: Y'Y and the sums of unit-normalized rows.
    """

    def __init__(self, d_in, d_out, diagnostics=True):
        self.n = 0
        self.xtx = np.zeros((d_in + 1, d_in + 1))
        self.xty = np.zeros((d_in + 1, d_out))
        self.yy = 0.0
        self.ysum = np.zeros(d_out)
        self.diag = diagnostics
        if diagnostics:
            self.yty = np.zeros((d_out, d_out))
            self.ux = np.zeros(d_in)
            self.uy = np.zeros(d_out)

    @staticmethod
    def nbytes(d_in, d_out, diagnostics=True):
        n = 8 * ((d_in + 1) ** 2 + (d_in + 1) * d_out)
        return n + (8 * d_out ** 2 if diagnostics else 0)

    def add(self, x, y):
        # Per-batch products on the GPU in float32, accumulated in float64.
        x = x.reshape(-1, x.shape[-1]).astype(mx.float32)
        y = y.reshape(-1, y.shape[-1]).astype(mx.float32)
        xa = mx.concatenate([x, mx.ones((x.shape[0], 1))], axis=1)
        parts = [xa.T @ xa, xa.T @ y, mx.sum(y * y), mx.sum(y, axis=0)]
        if self.diag:
            parts += [y.T @ y, _unit_sum(x), _unit_sum(y)]
        mx.eval(*parts)
        self.n += x.shape[0]
        self.xtx += np.asarray(parts[0], dtype=np.float64)
        self.xty += np.asarray(parts[1], dtype=np.float64)
        self.yy += float(parts[2].item())
        self.ysum += np.asarray(parts[3], dtype=np.float64)
        if self.diag:
            self.yty += np.asarray(parts[4], dtype=np.float64)
            self.ux += np.asarray(parts[5], dtype=np.float64)
            self.uy += np.asarray(parts[6], dtype=np.float64)


def _profile(second, total, unit_sum, n):
    """Shared-component and rank profile of a set of n row vectors.

    second: sum of outer products; total: sum of rows; unit_sum: sum of
    unit-normalized rows. f = tr(cov) / mean squared norm, the fraction of
    energy that varies across tokens (SADL's f = tr(Sigma) / (d e)).
    """
    mu = total / n
    energy = float(np.trace(second)) / n
    cov = second / n - np.outer(mu, mu)
    ev = np.clip(np.linalg.eigvalsh(cov), 0.0, None)
    tot = float(ev.sum())
    if tot > 0:
        p = ev[ev > 0] / tot
        erank = float(np.exp(-np.sum(p * np.log(p))))
    else:
        erank = 0.0
    cos = float((unit_sum @ unit_sum - n) / (n * (n - 1))) if n > 1 else float("nan")
    return {"f": tot / energy if energy > 0 else 0.0, "erank": erank, "mean_cos": cos,
            "mean_norm": float(np.linalg.norm(mu)), "rms_norm": float(np.sqrt(max(energy, 0.0)))}


def diagnostics(st):
    """Profiles of a sublayer's input and output over all fit tokens."""
    return {"in": _profile(st.xtx[:-1, :-1], st.xtx[-1, :-1], st.ux, st.n),
            "out": _profile(st.yty, st.ysum, st.uy, st.n)}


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
    """prediction = x @ W + b (@ B).

    mode "all":   replace the sublayer output at every position (sublayer skipped).
    mode "odd":   replace it at odd positions; even positions keep the real output.
    mode "delta": at odd positions, y_t = y_{t-1} (real) + f(x_t - x_{t-1}),
                  i.e. predict only the change from the previous token's
                  measured output. f is fitted on consecutive-token differences.
    """

    def __init__(self, A, B, mode="all"):
        self.mode = mode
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

    def apply(self, x, y):
        """Output for modes that need the real sublayer output y (B, T, d)."""
        T = x.shape[1]
        yf = y.astype(mx.float32)
        if self.mode == "odd":
            m = (mx.arange(T) % 2 == 1)[None, :, None]
            return mx.where(m, self(x), yf)
        if self.mode == "delta":
            p = yf[:, :-1] + self(x[:, 1:] - x[:, :-1])
            m = (mx.arange(1, T) % 2 == 1)[None, :, None]
            return mx.concatenate([yf[:, :1], mx.where(m, p, yf[:, 1:])], axis=1)
        return self(x)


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
    return np.asarray(kl), np.asarray(nll), np.asarray(agree)  # each (batch, seq_len - 1)


def select(a, mode):
    """Positions scored for a predictor mode: all, or the odd positions it replaced."""
    return (a if mode == "all" else a[:, 1::2]).ravel()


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
    ap.add_argument("--stats-gb", type=float, default=12.0,
                    help="memory for fit statistics; more taps than fit are fitted in extra passes")
    ap.add_argument("--no-delta", action="store_true", help="skip the anchored delta predictors")
    ap.add_argument("--delta-rank", type=int, default=64)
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
    mbytes = {k: module_bytes(t.inner, moe_frac) for k, t in all_taps.items()}
    lm_head = 2.0 * d * vocab
    log(f"loaded {args.model} via {loader}: {len(taps)}/{len(all_taps)} taps, d={d}, "
        f"vocab={vocab}, moe_active_frac={moe_frac:.4f}")
    log(f"tapped sublayer FLOPs/token {total_flops / 1e9:.3f} G (+ lm head {lm_head / 1e9:.3f} G); "
        f"weights loaded per decode token {sum(mbytes.values()) / 1e9:.2f} GB")

    # ---- phase 1: fit
    ranks = [int(r) for r in args.ranks.split(",") if r]
    use_delta = not args.no_delta
    pdir = out / "predictors"
    diag_path = out / "diagnostics.json"
    diag = json.load(open(diag_path)) if (args.resume and diag_path.exists()) else {}

    def have(k):
        ok = (pdir / f"{k}.npz").exists() and k in diag
        return ok and (not use_delta or (pdir / f"{k}.delta.npz").exists())

    fitted, dfitted = {}, {}
    todo = [k for k in taps if not (args.resume and have(k))]
    for k in taps:
        if k not in todo:
            fitted[k] = load_predictors(pdir / f"{k}.npz")
            if use_delta:
                dfitted[k] = load_predictors(pdir / f"{k}.delta.npz")
    if todo:
        fit_ids = load_tokens(tok, "validation", args.fit_tokens, args.fit_text)
        fit_batches = make_batches(fit_ids, args.seq_len, args.batch_size)
        per_tap = Stats.nbytes(d, d, True) + (Stats.nbytes(d, d, False) if use_delta else 0)
        group = max(1, int(args.stats_gb * 1e9 // per_tap))
        n_groups = math.ceil(len(todo) / group)
        log(f"fit statistics {per_tap / 1e6:.0f} MB per tap; {n_groups} pass(es) over the fit text")
        for g in range(0, len(todo), group):
            names = todo[g:g + group]
            ctl.stats = {k: Stats(d, d) for k in names}
            ctl.dstats = {k: Stats(d, d, diagnostics=False) for k in names} if use_delta else {}
            ctl.record = True
            for j, x in enumerate(fit_batches):
                mx.eval(logprobs(model, x))
                if (j + 1) % 8 == 0 or j + 1 == len(fit_batches):
                    log(f"fit group {g // group + 1}/{n_groups} batch {j + 1}/{len(fit_batches)}")
            ctl.record = False
            for k in names:
                fitted[k] = fit_predictors(ctl.stats[k], ranks, args.ridge)
                save_predictors(pdir / f"{k}.npz", fitted[k])
                diag[k] = diagnostics(ctl.stats[k])
                if use_delta:
                    dfitted[k] = fit_predictors(ctl.dstats[k], [args.delta_rank], args.ridge)
                    save_predictors(pdir / f"{k}.delta.npz", dfitted[k])
            json.dump(diag, open(diag_path, "w"), indent=1)
            ctl.stats, ctl.dstats = {}, {}
        log("predictors fitted, diagnostics written")

    def predictor_set(k):
        """name -> (predictor, n_params, r2 of its fitted target)."""
        ps = {p: (LinearPredictor(A, B), n, r2) for p, (A, B, n, r2) in fitted[k].items()}
        if use_delta:
            A, B, n, r2 = fitted[k]["full"]
            ps["full@odd"] = (LinearPredictor(A, B, "odd"), n, r2)
            rename = {"zero": "delta_copy", f"rank{args.delta_rank}": f"delta_rank{args.delta_rank}",
                      "full": "delta_full"}
            for src, dst in rename.items():
                if src in dfitted[k]:
                    A, B, n, r2 = dfitted[k][src]
                    ps[f"{dst}@odd"] = (LinearPredictor(A, B, "delta"), n, r2)
        return ps

    # ---- phase 2: one-at-a-time sweep
    eval_ids = load_tokens(tok, "test", args.eval_tokens, args.eval_text)
    np.save(out / "eval_ids.npy", np.array(eval_ids))
    eval_batches = make_batches(eval_ids, args.seq_len, args.batch_size)
    base = BaseCache(model, eval_batches, vocab, args.base_cache_gb)
    ctl.subs = {}
    base_nll2d = [compare(base(i), base(i), x)[1] for i, x in enumerate(eval_batches)]
    base_nll = np.concatenate([a.ravel() for a in base_nll2d])

    meta = dict(vars(args), loader=loader, n_taps=len(taps), d=d, vocab=vocab,
                moe_active_frac=moe_frac, sublayer_flops_total=total_flops,
                lm_head_flops=lm_head, base_nll=float(base_nll.mean()),
                eval_tokens_scored=int(base_nll.size),
                module_flops=cost, module_bytes=mbytes, sublayer_bytes_total=sum(mbytes.values()))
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
        for p, (pred, n_params, r2) in predictor_set(k).items():
            kls, nlls, ags = [], [], []
            for i, x in enumerate(eval_batches):
                b = base(i)  # before substituting: the baseline must be unmodified
                ctl.subs = {k: pred}
                r = compare(b, logprobs(model, x), x)
                ctl.subs = {}
                kls.append(select(r[0], pred.mode))
                nlls.append(select(r[1], pred.mode))
                ags.append(select(r[2], pred.mode))
            kl = np.concatenate(kls)
            bn = np.concatenate([select(a, pred.mode) for a in base_nll2d])
            s = summarize(kl, np.concatenate(nlls), np.concatenate(ags), bn, args.safe_kl)
            s.update(module=k, layer=layer_of(k), kind=k.split(".", 1)[1], predictor=p,
                     mode=pred.mode, positions="all" if pred.mode == "all" else "odd",
                     module_flops=cost[k], pred_flops=2.0 * n_params, params=n_params,
                     module_bytes=mbytes[k], pred_bytes_fp16=2.0 * n_params,
                     r2_fit=r2, r2_of="change" if pred.mode == "delta" else "output")
            s["flops_saved"] = cost[k] - s["pred_flops"]
            rows.append(s)
            token_kl[f"{k}|{p}"] = kl.astype(np.float16)
        json.dump({"meta": meta, "sweep": rows}, open(sweep_path, "w"), indent=1)
        np.savez_compressed(tok_path, **token_kl)
        best = min((r for r in rows if r["module"] == k and r["mode"] == "all"), key=lambda r: r["kl_mean"])
        log(f"sweep {n_done}/{len(taps)} {k}: best {best['predictor']} kl={best['kl_mean']:.4f}")

    if args.skip_stack:
        log("done (stack skipped)")
        return

    # ---- phase 3: cumulative stacking (all-position predictors only)
    choice = {}
    for k in taps:
        ok = [r for r in rows if r["module"] == k and r.get("mode", "all") == "all"
              and r["kl_mean"] <= args.budget_kl and r["flops_saved"] > 0]
        if ok:
            choice[k] = max(ok, key=lambda r: r["flops_saved"])
    order = sorted(choice, key=lambda k: choice[k]["kl_mean"] / max(choice[k]["flops_saved"], 1.0))
    log(f"stacking {len(order)} sublayers that pass budget_kl={args.budget_kl}")
    stack_rows, saved, saved_b, active = [], 0.0, 0.0, {}
    for step, k in enumerate(order, 1):
        A, B, _, _ = fitted[k][choice[k]["predictor"]]
        active[k] = LinearPredictor(A, B)
        saved += choice[k]["flops_saved"]
        saved_b += choice[k]["module_bytes"] - choice[k]["pred_bytes_fp16"]
        kls, nlls, ags = [], [], []
        for i, x in enumerate(eval_batches):
            ctl.subs = {}
            b = base(i)
            ctl.subs = dict(active)
            r = compare(b, logprobs(model, x), x)
            ctl.subs = {}
            kls.append(r[0].ravel()); nlls.append(r[1].ravel()); ags.append(r[2].ravel())
        s = summarize(np.concatenate(kls), np.concatenate(nlls), np.concatenate(ags), base_nll, args.safe_kl)
        s.update(step=step, added=k, predictor=choice[k]["predictor"], single_kl=choice[k]["kl_mean"],
                 frac_sublayer_flops_saved=saved / total_flops,
                 frac_total_flops_saved=saved / (total_flops + lm_head),
                 frac_sublayer_bytes_saved=saved_b / sum(mbytes.values()))
        stack_rows.append(s)
        json.dump({"meta": meta, "sweep": rows, "stack": stack_rows}, open(sweep_path, "w"), indent=1)
        log(f"stack {step}/{len(order)} +{k}:{s['predictor']} saved={s['frac_sublayer_flops_saved']:.3f} "
            f"kl={s['kl_mean']:.4f} dnll={s['dnll']:+.4f}")
    log("done")

if __name__ == "__main__":
    main()
