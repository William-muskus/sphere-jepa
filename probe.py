"""Per-operation predictability probe for a pretrained LM, in MLX (v1.2).

Question: which sublayer outputs (attention / Gated DeltaNet / QSA / MLP /
routed MoE residual updates) can be replaced by a much cheaper learned
predictor without changing the model's next-token distribution?

Phases
  1. fit    Run the model on fit text. For every tapped sublayer, accumulate
            sufficient statistics of (sublayer input -> sublayer output) and
            fit closed-form predictors: zero (skip), mean, centered
            reduced-rank ridge linear at several ranks (with unconstrained
            d_out bias), and full linear. Also record pre-norm residual stream
            statistics and frozen per-channel RMS for Stage 3.
  2. sweep  On held-out text, substitute ONE sublayer at a time with each
            predictor. Measure per-token KL(full || substituted) of the
            next-token distribution, change in NLL, top-1 agreement. Evaluates
            all-position predictors plus odd-position Counterfactual Residual
            Reuse (y_{t-1} + mu(x_t) - mu(x_{t-1})) and anchored delta maps.
  3. stack  Per sublayer, pick the cheapest predictor whose single-substitution
            KL stays under a budget and saves compute/bytes. Run BOTH:
              - stack_all       (all qualifying sublayers; static full drop)
              - stack_stateless (stateless sublayers only; honest dynamic target)

v1.2 additions
  - Explicit stateful (kv_cache / recurrent) vs. stateless sublayer separation
    and honest per-token skippable byte/FLOP accounting (flagging
    state_preserved=True on odd-position substitutions of stateful layers).
  - Routed-only MoE probing (--moe-routed-only) separating sparse routed
    experts from always-active shared experts.
  - Centered reduced-rank regression with unconstrained d_out output bias
    (mean is strictly nested inside rank_r under massive shared components).
  - True Counterfactual Residual Reuse (Balestriero & LeCun, arXiv:2611.24778
    Eq. 6) alongside difference-fitted anchored delta predictors.
  - Pre-norm residual stream diagnostics (raw and frozen-base-RMS-normalized
    f, erank, Participation Ratio, SADL excitation F_exc) plus saved
    channel_rms.npz for Stage 3.
  - Built-in contrasting domain presets (--dataset wikitext|code), atomic JSON
    writes, per-module token_kl saving, and fixed --resume tracking.

Run `python check.py` and `python bench.py` first, then `python probe.py --help`.
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

DEFAULT_SUBLAYERS = (
    "self_attn", "linear_attn", "qsa", "gated_deltanet", "attn", "attention",
    "mlp", "feed_forward", "block_sparse_moe",
)
PRENORM_NAMES = ("input_layernorm", "attention_norm", "norm1", "ln_1", "operator_norm")
EXPERT_KEYS = ("switch_mlp", "experts")
SHARED_KEYS = ("shared_expert", "shared_experts", "shared_expert_gate")
KV_WRITE_KEYS = ("k_proj", "v_proj", "kv_proj", "kv_a_proj", "kv_b_proj", "indexer")
READOUT_KEYS = ("o_proj", "out_proj", "c_proj", "wo")
RECURRENT_SUBSTRINGS = ("linear_attn", "deltanet", "delta_net", "ssm", "mamba", "recurrent", "rwkv")
KV_ATTN_SUBSTRINGS = ("self_attn", "qsa", "full_attn", "attn", "attention")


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


def _write_json_atomic(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


# ------------------------------------------------------- sublayer taxonomy

def classify_sublayer(kind, module=None, stateful_override=None):
    """Classify a sublayer into 'stateless', 'kv_cache', or 'recurrent'."""
    k = kind.lower()
    cls = type(module).__name__.lower() if module is not None else ""
    if stateful_override is not None:
        if kind in stateful_override or k in stateful_override:
            if any(s in k or s in cls for s in RECURRENT_SUBSTRINGS):
                return "recurrent"
            return "kv_cache"
    if any(s in k or s in cls for s in RECURRENT_SUBSTRINGS):
        return "recurrent"
    if any(s in k or s in cls for s in KV_ATTN_SUBSTRINGS):
        return "kv_cache"
    return "stateless"


def has_shared_expert(module):
    """True when an MoE block has both routed experts and a shared expert."""
    has_routed = any(hasattr(module, k) and getattr(module, k) is not None for k in EXPERT_KEYS)
    has_shared = (getattr(module, "shared_expert", None) is not None
                  or getattr(module, "shared_experts", None) is not None)
    return has_routed and has_shared


def shared_expert_output(mlp, x):
    """Evaluate the always-active shared expert branch of a Qwen/DeepSeek MoE block."""
    sh = getattr(mlp, "shared_expert", None)
    if sh is None:
        sh = getattr(mlp, "shared_experts", None)
    if sh is None:
        return None
    y_sh = sh(x)
    scale_fn = getattr(mlp, "_shared_expert_scale", None)
    if callable(scale_fn):
        y_sh = scale_fn(x) * y_sh
    else:
        gate = getattr(mlp, "shared_expert_gate", None)
        if gate is not None:
            y_sh = mx.sigmoid(gate(x)) * y_sh
    return y_sh


# --------------------------------------------------------------------- taps

def _clear_cache():
    fn = getattr(mx, "clear_cache", None) or getattr(getattr(mx, "metal", None), "clear_cache", None)
    if fn is not None:
        fn()


def _async_eval(*args):
    fn = getattr(mx, "async_eval", mx.eval)
    fn(*args)


class Controller:
    """Shared, non-module state for all taps."""

    def __init__(self, flush_every=8):
        self.record = False
        self.defer_eval = False
        self.flush_every = int(flush_every)
        self._pending_count = 0
        self.subs = {}       # tap name -> predictor (callable on mx array)
        self.stats = {}      # tap name -> Stats (x -> y)
        self.dstats = {}     # tap name -> Stats (x_t - x_{t-1} -> y_t - y_{t-1})
        self.prenorm = {}    # layer key -> ResidualStats (pre-norm residual stream)

    def maybe_flush(self):
        self._pending_count += 1
        if self._pending_count >= self.flush_every:
            self.flush(commit_cpu=False)

    def flush(self, commit_cpu=True):
        """Evaluate queued GPU stat tensors in one Metal sync; optionally commit GPU accumulators to CPU float64."""
        fold_arrays = []
        for col in (self.stats, self.dstats, self.prenorm):
            for st in col.values():
                if st._pending:
                    fold_arrays.extend(st.fold_pending_gpu())
        if fold_arrays:
            mx.eval(*fold_arrays)
        if commit_cpu:
            for col in (self.stats, self.dstats, self.prenorm):
                for st in col.values():
                    st.commit_gpu_to_cpu()
        self._pending_count = 0


def _is_batch_indexed_array(obj, batch_size):
    if not isinstance(obj, mx.array) or obj.ndim < 2 or obj.shape[0] != batch_size:
        return False
    if obj.ndim >= 3:
        return True
    # 2D integer arrays (e.g. Qwen4 input_ids / position_ids) are always batch-indexed;
    # avoid repeating 2D square float/bool causal masks (T, T).
    if mx.issubdtype(obj.dtype, mx.integer):
        return True
    return obj.shape[1] != batch_size


def _repeat_batch_obj(obj, pack_n, orig_b):
    """Repeat batch-indexed MLX arrays along axis 0 by pack_n; leave broadcast/2D square masks untouched."""
    if isinstance(obj, mx.array):
        return mx.concatenate([obj] * pack_n, axis=0) if _is_batch_indexed_array(obj, orig_b) else obj
    if isinstance(obj, tuple):
        return tuple(_repeat_batch_obj(v, pack_n, orig_b) for v in obj)
    if isinstance(obj, list):
        return [_repeat_batch_obj(v, pack_n, orig_b) for v in obj]
    if isinstance(obj, dict):
        return {k: _repeat_batch_obj(v, pack_n, orig_b) for k, v in obj.items()}
    return obj


def _slice_batch_obj(obj, start, end, total_b):
    """Slice batch-indexed MLX arrays along axis 0 from [start:end]."""
    if isinstance(obj, mx.array):
        return obj[start:end] if _is_batch_indexed_array(obj, total_b) else obj
    if isinstance(obj, tuple):
        return tuple(_slice_batch_obj(v, start, end, total_b) for v in obj)
    if isinstance(obj, list):
        return [_slice_batch_obj(v, start, end, total_b) for v in obj]
    if isinstance(obj, dict):
        return {k: _slice_batch_obj(v, start, end, total_b) for k, v in obj.items()}
    return obj


class BatchedPredictor:
    """Applies P predictors (or None passthrough lanes) to a packed batch (P * B, T, d).

    When same_input=True (Phase 2 sweep of one sublayer), all P lanes receive
    the identical base input x[:B], so inner(x[:B]) and shared_expert(x[:B])
    run AT MOST ONCE across all P predictors!
    When same_input=False (Phase 3 batched stacking), each lane has its own
    hidden state and None lanes run the unmodified sublayer.
    """

    def __init__(self, preds, base_batch_size, same_input=True):
        self.preds = list(preds)
        self.base_b = int(base_batch_size)
        self.same_input = bool(same_input)
        self.mode = "batched"


class Tap(nn.Module):
    """Wraps one sublayer. Records (input, output) or replaces the output."""

    def __init__(self, inner, name, ctl, state_kind="stateless", routed_only=False):
        super().__init__()
        self.inner = inner
        object.__setattr__(self, "_tap_name", name)
        object.__setattr__(self, "_ctl", ctl)
        object.__setattr__(self, "_tuple_out", None)
        object.__setattr__(self, "_state_kind", state_kind)
        object.__setattr__(self, "_routed_only", bool(routed_only))

    @property
    def is_stateful(self):
        return self._state_kind != "stateless"

    def _apply_batched(self, bp, x, args, kwargs):
        preds = bp.preds
        P = len(preds)
        B = bp.base_b
        total_b = P * B
        routed_only = self._routed_only

        if bp.same_input:
            x_base = x[:B]
            need_inner = any((p is None) or (p.mode != "all") for p in preds) or (self._tuple_out is not False)
            is_tuple = False
            aux = ()
            main_base = None
            if need_inner:
                ba = _slice_batch_obj(args, 0, B, total_b)
                bk = _slice_batch_obj(kwargs, 0, B, total_b)
                y_base = self.inner(x_base, *ba, **bk)
                is_tuple = isinstance(y_base, tuple)
                if self._tuple_out is None:
                    object.__setattr__(self, "_tuple_out", is_tuple)
                main_base = y_base[0] if is_tuple else y_base
                aux = tuple(y_base[1:]) if is_tuple else ()
            y_sh = shared_expert_output(self.inner, x_base) if routed_only else None
            target_base = ((main_base - y_sh) if (main_base is not None and y_sh is not None) else main_base)
            out_dtype = main_base.dtype if main_base is not None else x.dtype
            outs = []
            for p in preds:
                if p is None:
                    outs.append(main_base)
                else:
                    new = p(x_base) if p.mode == "all" else p.apply(x_base, target_base)
                    if y_sh is not None:
                        new = new.astype(y_sh.dtype) + y_sh
                    outs.append(new.astype(out_dtype))
            packed_out = mx.concatenate(outs, axis=0)
            if is_tuple:
                rep_aux = tuple(_repeat_batch_obj(a, P, B) for a in aux)
                return (packed_out,) + rep_aux
            return packed_out

        # General multi-lane path (Phase 3 batched stacking): lanes may differ in input x_j.
        first = preds[0]
        if first is not None and first.mode == "all" and self._tuple_out is False and all(p is first for p in preds):
            out = first(x).astype(x.dtype)
            if routed_only:
                y_sh = shared_expert_output(self.inner, x)
                if y_sh is not None:
                    out = (out + y_sh).astype(x.dtype)
            return out

        outs = []
        aux_lists = None
        is_tuple = False
        for j, p in enumerate(preds):
            xj = x[j * B:(j + 1) * B]
            if p is not None and p.mode == "all" and self._tuple_out is False:
                new = p(xj).astype(xj.dtype)
                if routed_only:
                    y_sh = shared_expert_output(self.inner, xj)
                    if y_sh is not None:
                        new = (new + y_sh).astype(xj.dtype)
                outs.append(new)
            else:
                aj = _slice_batch_obj(args, j * B, (j + 1) * B, total_b)
                kj = _slice_batch_obj(kwargs, j * B, (j + 1) * B, total_b)
                yj = self.inner(xj, *aj, **kj)
                is_tuple = isinstance(yj, tuple)
                if self._tuple_out is None:
                    object.__setattr__(self, "_tuple_out", is_tuple)
                main_j = yj[0] if is_tuple else yj
                if is_tuple:
                    if aux_lists is None:
                        aux_lists = [[] for _ in range(len(yj) - 1)]
                    for idx_a, av in enumerate(yj[1:]):
                        aux_lists[idx_a].append(av)
                if p is None:
                    outs.append(main_j)
                else:
                    y_sh = shared_expert_output(self.inner, xj) if routed_only else None
                    tgt_j = (main_j - y_sh) if y_sh is not None else main_j
                    new = p(xj) if p.mode == "all" else p.apply(xj, tgt_j)
                    if y_sh is not None:
                        new = new.astype(y_sh.dtype) + y_sh
                    outs.append(new.astype(main_j.dtype))
        packed_out = mx.concatenate(outs, axis=0)
        if is_tuple and aux_lists is not None:
            merged_aux = tuple(
                mx.concatenate(al, axis=0) if all(isinstance(v, mx.array) for v in al) else al[0]
                for al in aux_lists
            )
            return (packed_out,) + merged_aux
        return packed_out

    def __call__(self, x, *args, **kwargs):
        ctl, name = self._ctl, self._tap_name
        pred = ctl.subs.get(name)
        routed_only = self._routed_only

        if isinstance(pred, BatchedPredictor):
            return self._apply_batched(pred, x, args, kwargs)

        # Fast path: plain-array sublayer replaced at all positions -> skip inner.
        if pred is not None and pred.mode == "all" and self._tuple_out is False:
            out = pred(x).astype(x.dtype)
            if routed_only:
                y_sh = shared_expert_output(self.inner, x)
                if y_sh is not None:
                    out = (out + y_sh).astype(x.dtype)
            return out

        y = self.inner(x, *args, **kwargs)
        is_tuple = isinstance(y, tuple)
        if self._tuple_out is None:
            object.__setattr__(self, "_tuple_out", is_tuple)

        if pred is None and not ctl.record:
            return y

        need_rec = ctl.record and (name in ctl.stats or name in ctl.dstats)
        if pred is None and not need_rec:
            return y

        main = y[0] if is_tuple else y
        y_sh = shared_expert_output(self.inner, x) if routed_only else None
        target = (main - y_sh) if y_sh is not None else main

        if pred is not None:
            new = pred(x) if pred.mode == "all" else pred.apply(x, target)
            if y_sh is not None:
                new = new.astype(y_sh.dtype) + y_sh
            new = new.astype(main.dtype)
            return (new,) + tuple(y[1:]) if is_tuple else new

        if need_rec:
            if name in ctl.stats:
                ctl.stats[name].add(x, target, defer=ctl.defer_eval)
            if name in ctl.dstats and x.ndim == 3 and x.shape[1] > 1:
                ctl.dstats[name].add(x[:, 1:] - x[:, :-1], target[:, 1:] - target[:, :-1], defer=ctl.defer_eval)
            if ctl.defer_eval:
                ctl.maybe_flush()
        return y


class PreNormTap(nn.Module):
    """Passive tap on a block's input layernorm to record pre-norm residuals."""

    def __init__(self, inner, name, ctl):
        super().__init__()
        self.inner = inner
        object.__setattr__(self, "_tap_name", name)
        object.__setattr__(self, "_ctl", ctl)

    def __call__(self, x, *args, **kwargs):
        ctl, name = self._ctl, self._tap_name
        if ctl.record and name in ctl.prenorm:
            ctl.prenorm[name].add(x, defer=ctl.defer_eval)
            if ctl.defer_eval:
                ctl.maybe_flush()
        return self.inner(x, *args, **kwargs)


def install_taps(model, ctl, sublayer_names=DEFAULT_SUBLAYERS,
                 moe_routed_only=False, stateful_override=None):
    taps = {}
    for i, block in enumerate(get_layers(model)):
        for nm in sublayer_names:
            if nm in block and isinstance(block[nm], nn.Module) and not isinstance(block[nm], Tap):
                inner = block[nm]
                state_kind = classify_sublayer(nm, inner, stateful_override)
                routed_only = bool(moe_routed_only and state_kind == "stateless" and has_shared_expert(inner))
                suffix = f"{nm}_routed" if routed_only else nm
                name = f"L{i:03d}.{suffix}"
                tap = Tap(inner, name, ctl, state_kind=state_kind, routed_only=routed_only)
                setattr(block, nm, tap)
                taps[name] = tap
    if not taps:
        raise RuntimeError("no sublayers found; pass --sublayers with this architecture's names "
                           "(run check.py to print the block structure)")
    return taps


def install_prenorm_taps(model, ctl, norm_names=PRENORM_NAMES):
    """Wrap each block's entry layernorm passively to capture pre-norm residuals."""
    ptaps = {}
    for i, block in enumerate(get_layers(model)):
        for nm in norm_names:
            if nm in block and isinstance(block[nm], nn.Module):
                if isinstance(block[nm], PreNormTap):
                    ptaps[block[nm]._tap_name] = block[nm]
                    break
                name = f"L{i:03d}.prenorm"
                tap = PreNormTap(block[nm], name, ctl)
                setattr(block, nm, tap)
                ptaps[name] = tap
                break
    return ptaps


def layer_of(tap_name):
    return int(tap_name[1:tap_name.index(".")])


# -------------------------------------------------------------------- costs

def _is_shared_name(name):
    low = name.lower()
    return any(k in low for k in SHARED_KEYS)


def _is_routed_expert_module(name, module, w=None):
    if _is_shared_name(name):
        return False
    cls = type(module).__name__.lower() if module is not None else ""
    if "switch" in cls:
        return True
    if w is not None and isinstance(w, mx.array) and w.ndim >= 3:
        return True
    low = name.lower()
    return any(k in low for k in EXPERT_KEYS)


def _is_routed_expert_param(name, arr):
    if _is_shared_name(name):
        return False
    if isinstance(arr, mx.array) and arr.ndim >= 3:
        return True
    low = name.lower()
    return any(k in low for k in EXPERT_KEYS)


def _unpacked_param_count(w, m):
    n = float(w.size)
    if isinstance(m, dict) and "scales" in m:
        bits = getattr(m, "bits", 4)
        pack_bits = w.dtype.size * 8
        n = n * pack_bits / bits
    return n


def weight_params(module, moe_active_frac, exclude_shared=False, name_filter=None):
    """Active weight parameters per token (matmul weights only, estimate)."""
    total = 0.0
    for name, m in module.named_modules():
        if exclude_shared and _is_shared_name(name):
            continue
        if name_filter is not None and not name_filter(name):
            continue
        w = m.get("weight") if isinstance(m, dict) else None
        if not isinstance(w, mx.array) or w.ndim < 2 or "embed" in name.lower():
            continue
        n = _unpacked_param_count(w, m)
        if _is_routed_expert_module(name, m, w):
            n *= moe_active_frac
        total += n
    return total


def module_bytes(module, moe_active_frac, exclude_shared=False, name_filter=None):
    """Bytes of parameters a decode step loads for this sublayer (experts: active share)."""
    from mlx.utils import tree_flatten
    total = 0.0
    for name, arr in tree_flatten(module.parameters()):
        if not isinstance(arr, mx.array):
            continue
        if exclude_shared and _is_shared_name(name):
            continue
        if name_filter is not None and not name_filter(name):
            continue
        b = float(arr.nbytes)
        if _is_routed_expert_param(name, arr):
            b *= moe_active_frac
        total += b
    return total


def sublayer_flops(tap_name, module, a, seq_len, moe_active_frac,
                   state_kind=None, exclude_shared=False):
    """FLOPs per token for one sublayer: weight matmuls (+ KV-attention scores)."""
    if state_kind is None:
        state_kind = classify_sublayer(tap_name.split(".", 1)[1], module)
    f = 2.0 * weight_params(module, moe_active_frac, exclude_shared=exclude_shared)
    if state_kind == "kv_cache":
        heads = cfg(a, "num_attention_heads", 0) or 0
        hd = cfg(a, "head_dim", None) or cfg(a, "hidden_size") // max(heads, 1)
        f += 2 * 2 * heads * hd * (seq_len / 2)
    return f


def skippable_per_token_costs(tap_name, module, a, seq_len, moe_active_frac,
                              state_kind, exclude_shared=False):
    """Honest per-token skippable (flops, bytes) without corrupting future tokens.

    - stateless: 100% of sublayer FLOPs and weight bytes are skippable per token.
    - kv_cache:  must retain k_proj/v_proj/indexer writes; only read/output path
                 (q_proj, o_proj, attention scores) is honestly skippable per token.
    - recurrent: state transition must run for all tokens; only explicit readout
                 projection (o_proj/out_proj) is skippable per token.
    """
    full_f = sublayer_flops(tap_name, module, a, seq_len, moe_active_frac,
                            state_kind=state_kind, exclude_shared=exclude_shared)
    full_b = module_bytes(module, moe_active_frac, exclude_shared=exclude_shared)
    if state_kind == "stateless":
        return full_f, full_b
    if state_kind == "kv_cache":
        not_kv = lambda nm: not any(k in nm.lower() for k in KV_WRITE_KEYS)
        sk_f = 2.0 * weight_params(module, moe_active_frac, name_filter=not_kv)
        heads = cfg(a, "num_attention_heads", 0) or 0
        hd = cfg(a, "head_dim", None) or cfg(a, "hidden_size") // max(heads, 1)
        sk_f += 2 * 2 * heads * hd * (seq_len / 2)
        sk_b = module_bytes(module, moe_active_frac, name_filter=not_kv)
        return sk_f, sk_b
    # recurrent (Gated DeltaNet / linear_attn): only readout projection is skippable.
    is_readout = lambda nm: any(k in nm.lower() for k in READOUT_KEYS)
    sk_f = 2.0 * weight_params(module, moe_active_frac, name_filter=is_readout)
    sk_b = module_bytes(module, moe_active_frac, name_filter=is_readout)
    return sk_f, sk_b


# --------------------------------------------------------------- statistics

@mx.compile
def _stats_basic_kernel(x, y):
    return x.T @ x, x.T @ y, mx.sum(x, axis=0), mx.sum(y, axis=0), mx.sum(y * y)


@mx.compile
def _stats_diag_kernel(x, y):
    nx = mx.sqrt(mx.sum(x * x, axis=1, keepdims=True))
    ny = mx.sqrt(mx.sum(y * y, axis=1, keepdims=True))
    ux = mx.sum(x / mx.maximum(nx, 1e-12), axis=0)
    uy = mx.sum(y / mx.maximum(ny, 1e-12), axis=0)
    return x.T @ x, x.T @ y, mx.sum(x, axis=0), mx.sum(y, axis=0), mx.sum(y * y), y.T @ y, ux, uy


@mx.compile
def _residual_kernel(xf):
    nx = mx.sqrt(mx.sum(xf * xf, axis=1, keepdims=True))
    ux = mx.sum(xf / mx.maximum(nx, 1e-12), axis=0)
    return xf.T @ xf, mx.sum(xf, axis=0), ux


@mx.compile
def _ns_polar_step(X, eye):
    return 0.5 * (X @ (3.0 * eye - X.T @ X))


def _polar_orthogonal(C_xy, gpu_min_dim=128):
    """Exact orthogonal Procrustes factor R = U @ V^T (GPU Newton-Schulz for large square matrices, SVD fallback)."""
    din, dout = C_xy.shape
    if din == dout and din > gpu_min_dim:
        A = mx.array(C_xy.astype(np.float32))
        # Estimate largest singular value via 6 power iterations for guaranteed NS convergence.
        v = mx.ones((dout, 1), dtype=mx.float32)
        for _ in range(6):
            u = A @ v
            un = mx.sqrt(mx.sum(u * u)) + 1e-12
            u = u / un
            v = A.T @ u
            vn = mx.sqrt(mx.sum(v * v)) + 1e-12
            v = v / vn
        sigma_max = mx.sqrt(mx.sum((A @ v) ** 2)) + 1e-12
        X = A / (1.02 * sigma_max)
        eye = mx.eye(din, dtype=mx.float32)
        for _ in range(22):
            X = _ns_polar_step(X, eye)
        err = mx.sqrt(mx.sum((X.T @ X - eye) ** 2)) / math.sqrt(din)
        mx.eval(X, err)
        err_val = float(err.item())
        if math.isfinite(err_val) and err_val < 1e-3:
            return np.asarray(X, dtype=np.float64)
    U, _, Vt = np.linalg.svd(C_xy, full_matrices=False)
    return U @ Vt


class Stats:
    """Running sums (float64, on CPU) for least squares of y on [x, 1].

    Uses fused @mx.compile GPU kernels without allocating an augmented [x, 1]
    copy, and supports GPU-side chunk accumulation (fold_pending_gpu) so host
    float64 copies happen only once every K batches instead of every batch.
    """

    def __init__(self, d_in=None, d_out=None, diagnostics=True):
        self.n = 0
        self.d_in = d_in
        self.d_out = d_out
        self.diag = diagnostics
        self.xtx = None
        self.xty = None
        self.yy = 0.0
        self.ysum = None
        self.yty = None
        self.ux = None
        self.uy = None
        self._pending = []
        self._gpu_acc = None
        self._gpu_rows = 0
        self._cached_eigs = None
        if d_in is not None and d_out is not None:
            self._alloc(d_in, d_out)

    def _alloc(self, d_in, d_out):
        self.d_in, self.d_out = int(d_in), int(d_out)
        self.xtx = np.zeros((d_in + 1, d_in + 1), dtype=np.float64)
        self.xty = np.zeros((d_in + 1, d_out), dtype=np.float64)
        self.ysum = np.zeros(d_out, dtype=np.float64)
        if self.diag:
            self.yty = np.zeros((d_out, d_out), dtype=np.float64)
            self.ux = np.zeros(d_in, dtype=np.float64)
            self.uy = np.zeros(d_out, dtype=np.float64)

    @staticmethod
    def nbytes(d_in, d_out, diagnostics=True):
        n = 8 * ((d_in + 1) ** 2 + (d_in + 1) * d_out)
        return n + (8 * d_out ** 2 if diagnostics else 0)

    def add(self, x, y, defer=False):
        x = x.reshape(-1, x.shape[-1]).astype(mx.float32)
        y = y.reshape(-1, y.shape[-1]).astype(mx.float32)
        if self.xtx is None:
            self._alloc(x.shape[-1], y.shape[-1])
        parts = _stats_diag_kernel(x, y) if self.diag else _stats_basic_kernel(x, y)
        self._pending.append((int(x.shape[0]), parts))
        if not defer:
            acc = self.fold_pending_gpu()
            if acc:
                mx.eval(*acc)
            self.commit_gpu_to_cpu()

    def fold_pending_gpu(self):
        """Fold pending GPU kernel outputs into per-stat GPU accumulators (zero CPU copy)."""
        for n_rows, parts in self._pending:
            self._gpu_rows += n_rows
            if self._gpu_acc is None:
                self._gpu_acc = list(parts)
            else:
                self._gpu_acc = [a + b for a, b in zip(self._gpu_acc, parts)]
        self._pending.clear()
        return self._gpu_acc or []

    def commit_gpu_to_cpu(self):
        """Transfer accumulated GPU sums into float64 CPU buffers once per chunk."""
        if self._pending:
            acc = self.fold_pending_gpu()
            if acc:
                mx.eval(*acc)
        if self._gpu_acc is None or self._gpu_rows == 0:
            return
        parts = self._gpu_acc
        n_rows = self._gpu_rows
        self.n += n_rows
        xx = np.asarray(parts[0], dtype=np.float64)
        xy = np.asarray(parts[1], dtype=np.float64)
        sx = np.asarray(parts[2], dtype=np.float64)
        sy = np.asarray(parts[3], dtype=np.float64)
        self.xtx[:-1, :-1] += xx
        self.xtx[-1, :-1] += sx
        self.xtx[:-1, -1] += sx
        self.xtx[-1, -1] += float(n_rows)
        self.xty[:-1, :] += xy
        self.xty[-1, :] += sy
        self.yy += float(parts[4].item())
        self.ysum += sy
        if self.diag:
            self.yty += np.asarray(parts[5], dtype=np.float64)
            self.ux += np.asarray(parts[6], dtype=np.float64)
            self.uy += np.asarray(parts[7], dtype=np.float64)
        self._gpu_acc = None
        self._gpu_rows = 0

    def commit_pending(self):
        self.commit_gpu_to_cpu()


class ResidualStats:
    """Running second-moment statistics for a single pre-norm residual stream."""

    def __init__(self, d=None):
        self.n = 0
        self.d = d
        self.raw_ndim = None
        self.stream_shape = None
        self.second = np.zeros((d, d), dtype=np.float64) if d is not None else None
        self.total = np.zeros(d, dtype=np.float64) if d is not None else None
        self.unit_sum = np.zeros(d, dtype=np.float64) if d is not None else None
        self._pending = []
        self._gpu_acc = None
        self._gpu_rows = 0

    @staticmethod
    def nbytes(d):
        return 8 * (d * d)

    def add(self, x, defer=False):
        if self.raw_ndim is None:
            self.raw_ndim = int(x.ndim)
            self.stream_shape = tuple(int(s) for s in x.shape[2:]) if x.ndim >= 3 else (int(x.shape[-1]),)
        xf = x.reshape(-1, x.shape[-1]).astype(mx.float32)
        if self.second is None:
            d = int(xf.shape[-1])
            self.d = d
            self.second = np.zeros((d, d), dtype=np.float64)
            self.total = np.zeros(d, dtype=np.float64)
            self.unit_sum = np.zeros(d, dtype=np.float64)
        parts = _residual_kernel(xf)
        self._pending.append((int(xf.shape[0]), parts))
        if not defer:
            acc = self.fold_pending_gpu()
            if acc:
                mx.eval(*acc)
            self.commit_gpu_to_cpu()

    def fold_pending_gpu(self):
        for n_rows, parts in self._pending:
            self._gpu_rows += n_rows
            if self._gpu_acc is None:
                self._gpu_acc = list(parts)
            else:
                self._gpu_acc = [a + b for a, b in zip(self._gpu_acc, parts)]
        self._pending.clear()
        return self._gpu_acc or []

    def commit_gpu_to_cpu(self):
        if self._pending:
            acc = self.fold_pending_gpu()
            if acc:
                mx.eval(*acc)
        if self._gpu_acc is None or self._gpu_rows == 0:
            return
        parts = self._gpu_acc
        self.n += self._gpu_rows
        self.second += np.asarray(parts[0], dtype=np.float64)
        self.total += np.asarray(parts[1], dtype=np.float64)
        self.unit_sum += np.asarray(parts[2], dtype=np.float64)
        self._gpu_acc = None
        self._gpu_rows = 0

    def commit_pending(self):
        self.commit_gpu_to_cpu()


def _spectral_metrics(second, total, n, gamma=10.0, eps=1e-12, precomp_ev=None):
    """Compute f, erank, Participation Ratio (PR), and SADL excitation F_exc."""
    d = second.shape[0]
    mu = total / n
    energy = float(np.trace(second)) / n
    if precomp_ev is not None:
        ev = np.clip(precomp_ev, 0.0, None)
    else:
        cov = second / n - np.outer(mu, mu)
        cov = 0.5 * (cov + cov.T)
        ev = np.clip(np.linalg.eigvalsh(cov), 0.0, None)
    tot = float(ev.sum())
    if tot > 0:
        p = ev[ev > 0] / tot
        erank = float(np.exp(-np.sum(p * np.log(p))))
        tr_sq = float(np.sum(ev * ev))
        pr = float((tot * tot) / tr_sq) if tr_sq > 0 else 0.0
    else:
        erank, pr = 0.0, 0.0
    # SADL Eq. (3) excitation score F_exc, normalized by uncentered energy e_U.
    e_u = max(energy / max(d, 1), eps)
    m_u = min(d, max(n - 1, 1))
    denom = m_u * math.log(1.0 + gamma * d / m_u)
    f_exc = float(np.sum(np.log1p(gamma * ev / e_u)) / denom) if denom > 0 else 0.0
    return {
        "f": float(tot / energy) if energy > 0 else 0.0,
        "erank": erank,
        "pr": pr,
        "f_exc": f_exc,
        "mean_norm": float(np.linalg.norm(mu)),
        "rms_norm": float(math.sqrt(max(energy, 0.0))),
    }


def _profile(second, total, unit_sum, n, include_rms_normed=False, precomp_ev=None):
    """Shared-component and rank profile (raw, plus optional base-RMS-normalized)."""
    out = _spectral_metrics(second, total, n, precomp_ev=precomp_ev)
    cos = float((unit_sum @ unit_sum - n) / (n * (n - 1))) if n > 1 else float("nan")
    out["mean_cos"] = cos
    ch_rms = np.sqrt(np.maximum(np.diag(second) / max(n, 1), 1e-12))
    med_rms = float(np.median(ch_rms))
    out["max_to_median_rms"] = float(np.max(ch_rms) / max(med_rms, 1e-12))
    if include_rms_normed:
        inv = 1.0 / ch_rms
        sec_n = second * np.outer(inv, inv)
        tot_n = total * inv
        normed = _spectral_metrics(sec_n, tot_n, n)
        out["rms_normed"] = {k: normed[k] for k in ("f", "erank", "pr", "f_exc")}
    return out, ch_rms


def diagnostics(st):
    """Profiles of a sublayer's input and output over all fit tokens (reuses fit_predictors eigs if cached)."""
    ev_in = ev_out = None
    if getattr(st, "_cached_eigs", None) is not None and st._cached_eigs[0] == st.n:
        _, ev_in, ev_out = st._cached_eigs
    p_in, _ = _profile(st.xtx[:-1, :-1], st.xtx[-1, :-1], st.ux, st.n, include_rms_normed=True, precomp_ev=ev_in)
    p_out, _ = _profile(st.yty, st.ysum, st.uy, st.n, include_rms_normed=True, precomp_ev=ev_out)
    return {"in": p_in, "out": p_out}


def residual_diagnostics(rs):
    """Pre-norm residual profile (raw + base-RMS-normalized) and frozen per-channel RMS."""
    prof, ch_rms = _profile(rs.second, rs.total, rs.unit_sum, rs.n, include_rms_normed=True)
    prof["raw_ndim"] = rs.raw_ndim
    prof["stream_shape"] = list(rs.stream_shape) if rs.stream_shape is not None else None
    return prof, ch_rms.astype(np.float32)


def fit_predictors(st, ranks, ridge, plato_ab=True):
    """Closed-form predictors from sufficient statistics.

    Returns {name: (W, b, B, n_params, r2_fit, meta_dict)};
    prediction = (x @ W) (@ B) + b.

    Centered reduced-rank regression (Izenman 1975): ridge in per-dimension
    RMS-standardized coordinates, top-r eigenvectors of the CENTERED fitted
    output covariance, and an unconstrained full d_out intercept b = mu_y - mu_x @ W_r.

    When plato_ab=True (and st.yty is available), also fits matched-cost A/B
    variants inspired by Plato's Key (Hazy Research, 2026):
      - `rank{r}_scaled`, `full_scaled`: exact same W_r rescaled by
        s = sqrt(tr(Sigma_Y) / tr(Sigma_Yhat)) to remove MSE variance shrinkage
        (isolates scale effect at identical subspace, params, FLOPs, bytes).
      - `proc{r}`, `procrustes`: orthogonal Procrustes rotation + Frobenius
        spread matching in top-r PCs or full space (isolates orthogonal
        spectrum-preserving geometry at identical params, FLOPs, bytes).
    """
    d1, dout = st.xty.shape
    din = d1 - 1
    n = st.n
    mu_x = st.xtx[-1, :-1] / n
    mu_y = st.ysum / n
    sst = st.yy - n * float(mu_y @ mu_y)

    # Ridge in per-dimension RMS-standardized coordinates; intercept unpenalized.
    D = np.sqrt(np.maximum(np.diag(st.xtx) / n, 1e-12))
    D[-1] = 1.0
    G = st.xtx / np.outer(D, D)
    reg = ridge * n * np.eye(d1)
    reg[-1, -1] = 0.0
    W_aug = np.linalg.solve(G + reg, st.xty / D[:, None]) / D[:, None]
    W_slope = W_aug[:-1]
    b_full = W_aug[-1]

    def r2(W_mat, b_vec):
        if sst <= 1e-12:
            return 0.0
        Wp = np.vstack([W_mat, b_vec[None, :]])
        sse = st.yy - 2.0 * np.sum(Wp * st.xty) + np.sum(Wp * (st.xtx @ Wp))
        return float(1.0 - sse / sst)

    C_xx = st.xtx[:-1, :-1] - n * np.outer(mu_x, mu_x)
    C_xx = 0.5 * (C_xx + C_xx.T)
    C_xy = st.xty[:-1, :] - n * np.outer(mu_x, mu_y)
    tr_y = max(sst, 0.0)  # sum of squared centered target norms = n * tr(Sigma_Y)
    tr_x = max(float(np.trace(C_xx)), 0.0)

    def _frob_scale(W_mat):
        tr_yh = float(np.sum(W_mat * (C_xx @ W_mat)))
        if tr_yh <= 1e-12 or tr_y <= 1e-12:
            return 1.0
        return float(math.sqrt(tr_y / tr_yh))

    out = {}
    z_w = np.zeros((din, dout), dtype=np.float64)
    z_b = np.zeros(dout, dtype=np.float64)
    out["zero"] = (z_w, z_b, None, 0, r2(z_w, z_b), {"family": "baseline", "base_pred": "zero", "scale_factor": 0.0})
    out["mean"] = (z_w, mu_y.copy(), None, dout, r2(z_w, mu_y), {"family": "baseline", "base_pred": "mean", "scale_factor": 0.0})

    # Centered fitted-output covariance for Izenman reduced-rank regression.
    M = W_slope.T @ C_xx @ W_slope
    M = 0.5 * (M + M.T)
    evals, evecs = np.linalg.eigh(M)
    order = np.argsort(evals)[::-1]

    # Optional PC bases for low-rank Procrustes A/B (Plato's Key Fig. 4b).
    can_plato = bool(plato_ab and st.yty is not None)
    Px_all = Py_all = C_yy = None
    if can_plato:
        C_yy = st.yty - n * np.outer(mu_y, mu_y)
        C_yy = 0.5 * (C_yy + C_yy.T)
        ex, vx = np.linalg.eigh(C_xx)
        ey, vy = np.linalg.eigh(C_yy)
        # Cache eigenvalues so diagnostics(st) skips 2 redundant d x d eigh calls!
        st._cached_eigs = (n, ex / n, ey / n)
        Px_all = vx[:, np.argsort(ex)[::-1]]
        Py_all = vy[:, np.argsort(ey)[::-1]]

    for r in ranks:
        if r >= min(din, dout):
            continue
        V = evecs[:, order[:r]]
        A = W_slope @ V            # (din, r)
        B = V.T                    # (r, dout)
        W_r = A @ B                # (din, dout)
        b_r = mu_y - mu_x @ W_r    # unconstrained d_out intercept
        n_params = din * r + r * dout + dout
        out[f"rank{r}"] = (A, b_r, B, n_params, r2(W_r, b_r),
                           {"family": "rrr_raw", "base_pred": f"rank{r}", "scale_factor": 1.0})
        if can_plato:
            # A/B 1: spread-matched RRR (exact same subspace/params, removes MSE norm shrinkage).
            s_r = _frob_scale(W_r)
            A_s = A * s_r
            W_rs = W_r * s_r
            b_rs = mu_y - mu_x @ W_rs
            out[f"rank{r}_scaled"] = (A_s, b_rs, B, n_params, r2(W_rs, b_rs),
                                      {"family": "rrr_scaled", "base_pred": f"rank{r}", "scale_factor": s_r})
            # A/B 2: PC-subspace orthogonal Procrustes (Plato's Key Fig. 4b).
            Px = Px_all[:, :r]
            Py = Py_all[:, :r]
            Mr = Px.T @ C_xy @ Py
            Ur, _, Vtr = np.linalg.svd(Mr, full_matrices=False)
            Rr = Ur @ Vtr
            tx_r = max(float(np.sum(Px * (C_xx @ Px))), 0.0)
            ty_r = max(float(np.sum(Py * (C_yy @ Py))), 0.0)
            s_p = float(math.sqrt(ty_r / tx_r)) if (tx_r > 1e-12 and ty_r > 1e-12) else 1.0
            A_p = (Px @ Rr) * s_p
            B_p = Py.T
            W_p = A_p @ B_p
            b_p = mu_y - mu_x @ W_p
            out[f"proc{r}"] = (A_p, b_p, B_p, n_params, r2(W_p, b_p),
                               {"family": "procrustes", "base_pred": f"rank{r}", "scale_factor": s_p})

    n_full = din * dout + dout
    out["full"] = (W_slope, b_full, None, n_full, r2(W_slope, b_full),
                   {"family": "rrr_raw", "base_pred": "full", "scale_factor": 1.0})
    if can_plato:
        s_f = _frob_scale(W_slope)
        W_fs = W_slope * s_f
        b_fs = mu_y - mu_x @ W_fs
        out["full_scaled"] = (W_fs, b_fs, None, n_full, r2(W_fs, b_fs),
                              {"family": "rrr_scaled", "base_pred": "full", "scale_factor": s_f})
        R_full = _polar_orthogonal(C_xy)
        s_pf = float(math.sqrt(tr_y / tr_x)) if (tr_x > 1e-12 and tr_y > 1e-12) else 1.0
        W_pf = R_full * s_pf
        b_pf = mu_y - mu_x @ W_pf
        out["procrustes"] = (W_pf, b_pf, None, n_full, r2(W_pf, b_pf),
                             {"family": "procrustes", "base_pred": "full", "scale_factor": s_pf})
    return out


class LinearPredictor:
    """prediction = (x @ W) (@ B) + b.

    mode "all":      replace sublayer output at every position.
    mode "odd":      replace at odd positions; even positions keep real output.
    mode "cf_reuse": Counterfactual World Models residual reuse (arXiv:2611.24778
                     Eq. 6): at odd positions, y_hat_t = mu(x_t) + (y_{t-1} - mu(x_{t-1})).
                     Uses the factual predictor mu with zero extra parameters.
    mode "delta":    anchored delta fitted on consecutive differences:
                     at odd positions, y_hat_t = y_{t-1} + f(x_t - x_{t-1}).
    """

    def __init__(self, W, b, B=None, mode="all"):
        self.mode = mode
        W = np.asarray(W, dtype=np.float32)
        b = np.asarray(b, dtype=np.float32)
        self.zero = (not np.any(W)) and (not np.any(b))
        self.const = (not np.any(W)) and bool(np.any(b))
        self.W = None if (self.zero or self.const) else mx.array(W)
        self.b = mx.array(b)
        self.B = None if (B is None or self.zero or self.const) else mx.array(np.asarray(B, dtype=np.float32))

    def __call__(self, x):
        out_dim = int(self.b.shape[0])
        if self.zero:
            return mx.zeros(x.shape[:-1] + (out_dim,), dtype=mx.float32)
        if self.const:
            return mx.broadcast_to(self.b, x.shape[:-1] + (out_dim,))
        h = x.astype(mx.float32) @ self.W
        if self.B is not None:
            h = h @ self.B
        return h + self.b

    def apply(self, x, y):
        """Output for odd-position modes that read the real sublayer output y (B, T, d)."""
        T = x.shape[1]
        yf = y.astype(mx.float32)
        if self.mode == "odd":
            m = (mx.arange(T) % 2 == 1)[None, :, None]
            return mx.where(m, self(x), yf)
        if self.mode == "cf_reuse":
            mu = self(x)
            p = mu[:, 1:] + (yf[:, :-1] - mu[:, :-1])
            m = (mx.arange(1, T) % 2 == 1)[None, :, None]
            return mx.concatenate([yf[:, :1], mx.where(m, p, yf[:, 1:])], axis=1)
        if self.mode == "delta":
            p = yf[:, :-1] + self(x[:, 1:] - x[:, :-1])
            m = (mx.arange(1, T) % 2 == 1)[None, :, None]
            return mx.concatenate([yf[:, :1], mx.where(m, p, yf[:, 1:])], axis=1)
        return self(x)


def save_predictors(path, fitted):
    arrays, info = {}, {}
    for p, entry in fitted.items():
        W, b, B, n, r2 = entry[:5]
        pmeta = entry[5] if len(entry) > 5 else {}
        arrays[f"{p}__W"] = np.asarray(W, dtype=np.float32)
        arrays[f"{p}__b"] = np.asarray(b, dtype=np.float32)
        if B is not None:
            arrays[f"{p}__B"] = np.asarray(B, dtype=np.float32)
        info[p] = {
            "params": int(n),
            "r2_fit": float(r2),
            "family": pmeta.get("family", "rrr_raw"),
            "base_pred": pmeta.get("base_pred", p),
            "scale_factor": float(pmeta.get("scale_factor", 1.0)),
            "fmt": "v1.2",
        }
    np.savez(path, **arrays, __info__=np.array(json.dumps(info)))


def load_predictors(path):
    z = np.load(path)
    info = json.loads(str(z["__info__"]))
    out = {}
    for p, v in info.items():
        if f"{p}__W" in z:
            W = z[f"{p}__W"]
            b = z[f"{p}__b"]
            B = z[f"{p}__B"] if f"{p}__B" in z else None
        else:
            # Backwards compatibility with v1.1 (A, B) checkpoints.
            A = z[f"{p}__A"]
            B = z[f"{p}__B"] if f"{p}__B" in z else None
            W = A[:-1]
            b = A[-1] @ B if B is not None else A[-1]
        pmeta = {
            "family": v.get("family", "rrr_raw"),
            "base_pred": v.get("base_pred", p),
            "scale_factor": float(v.get("scale_factor", 1.0)),
        }
        out[p] = (W, b, B, v["params"], v["r2_fit"], pmeta)
    return out


# --------------------------------------------------------------------- data

def load_tokens(tokenizer, split, n_tokens, text_file=None, dataset="wikitext"):
    if text_file:
        text = Path(text_file).read_text()
    elif dataset == "wikitext":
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
    elif dataset == "code":
        from datasets import load_dataset
        ds = load_dataset("google/code_x_glue_ct_code_to_text", "python", split=split)
        parts, total = [], 0
        for row in ds:
            t = row.get("code", "")
            if t.strip():
                parts.append(t + "\n\n")
                total += len(t) + 2
            if total > n_tokens * 8:
                break
        text = "".join(parts)
    else:
        raise ValueError(f"unknown dataset preset: {dataset}")
    ids = list(tokenizer.encode(text))
    if len(ids) < n_tokens:
        raise RuntimeError(f"only {len(ids)} tokens available from {dataset}/{split}, need {n_tokens}")
    return ids[:n_tokens]


def make_batches(ids, seq_len, batch_size):
    n_seq = len(ids) // seq_len
    seqs = np.array(ids[: n_seq * seq_len]).reshape(n_seq, seq_len)
    return [mx.array(seqs[i:i + batch_size]) for i in range(0, n_seq, batch_size)]


# ---------------------------------------------------------------- measuring

def raw_logits(model, x):
    """Run text_model(model)(x) and return raw logits (B, T, V) without log_softmax."""
    out = text_model(model)(x)
    if isinstance(out, tuple):
        out = out[0]
    if hasattr(out, "logits"):
        out = out.logits
    return out


def logprobs(model, x):
    return nn.log_softmax(raw_logits(model, x).astype(mx.float32), axis=-1)


def _find_norm_and_lm_head(model):
    tm = text_model(model)
    inner = getattr(tm, "model", None)
    norm = None
    for nm in ("norm", "hyper_connection_mixer", "final_layernorm", "ln_f"):
        cand = getattr(inner, nm, None) if inner is not None else None
        if cand is None:
            cand = getattr(tm, nm, None)
        if cand is not None:
            norm = cand
            break
    lm_head = getattr(tm, "lm_head", None)
    if lm_head is None:
        emb = getattr(inner, "embed_tokens", None) if inner is not None else getattr(tm, "embed_tokens", None)
        if emb is not None and hasattr(emb, "as_linear"):
            lm_head = emb.as_linear
    return norm, lm_head


@mx.compile
def _base_summary_compiled(logits, targets):
    """Compute exact base_p, base_neg_ent, base_argmax, base_nll from baseline logits once."""
    z = logits[:, :-1].astype(mx.float32)
    lp = nn.log_softmax(z, axis=-1)
    p = mx.exp(lp)
    neg_ent = mx.sum(p * lp, axis=-1)
    argmax = mx.argmax(z, axis=-1)
    nll = -mx.take_along_axis(lp, targets[..., None], axis=-1)[..., 0]
    return p, neg_ent, argmax, nll


@mx.compile
def _base_summary_bf16_compiled(logits, targets):
    """Compute bfloat16-stored base_p with consistent neg_ent = sum(p_bf16 * lp) so KL(z_base, z_base) == 0."""
    z = logits[:, :-1].astype(mx.float32)
    lp = nn.log_softmax(z, axis=-1)
    p_bf = mx.exp(lp).astype(mx.bfloat16)
    p_f32 = p_bf.astype(mx.float32)
    p_sum = mx.sum(p_f32, axis=-1)
    neg_ent = mx.sum(p_f32 * lp, axis=-1)
    argmax = mx.argmax(z, axis=-1)
    nll = -mx.take_along_axis(lp, targets[..., None], axis=-1)[..., 0]
    return p_bf, p_sum, neg_ent, argmax, nll


@mx.compile
def _compare_logits_compiled(logits, base_p, base_p_sum, base_neg_ent, base_argmax, targets):
    """Fused exact KL(base || sub), NLL, top-1 agree directly from raw logits (no log_softmax/exp!).

    Uses KL(P || Q) = sum(p * log p) + (sum p) * lse(z) - sum(p * z), avoiding
    both full-vocab log_softmax and exp materializations (~5x less Metal memory traffic).
    """
    z = logits[:, :-1].astype(mx.float32)
    lse = mx.logsumexp(z, axis=-1)
    dot = mx.sum(base_p.astype(mx.float32) * z, axis=-1)
    kl = base_neg_ent + base_p_sum * lse - dot
    z_tgt = mx.take_along_axis(z, targets[..., None], axis=-1)[..., 0]
    nll = lse - z_tgt
    agree = mx.argmax(z, axis=-1) == base_argmax
    return kl, nll, agree


def compare(base_lp, lp, x):
    """Per-token KL(base || sub), NLL of the true next token, top-1 agreement.

    The last position of each sequence has no target and is dropped.
    Kept for check.py and direct log-prob callers.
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


@mx.compile
def _lm_chunk_stats(logits_chunk, targets_chunk):
    """Fused logsumexp, target logit, and argmax on a token chunk (no log_softmax, no base_p!)."""
    z = logits_chunk.astype(mx.float32)
    lse = mx.logsumexp(z, axis=-1)
    z_tgt = mx.take_along_axis(z, targets_chunk[:, None], axis=-1)[:, 0]
    argmax = mx.argmax(z, axis=-1)
    return lse, z_tgt, argmax


def _score_hidden_packed_wbar(h_normed, lm_head, vocab, wbar_entry, pack_n, chunk_mb=256.0):
    """Exact KL, NLL, top-1 agree for P packed predictors directly from norm(h[:, :-1]).

    Uses the exact linear-adjoint identity sum(p * lm_head(h)) = sum(h * w_bar) + b_bar,
    eliminating base_p storage/reads (121x smaller BaseCache) while chunking lm_head
    along tokens so peak fp32 logit memory stays <= chunk_mb even for P=20 predictors.
    """
    w_bar, neg_ent_bbar, base_argmax, _, targets = wbar_entry
    B, Tm1 = int(targets.shape[0]), int(targets.shape[1])
    d = int(h_normed.shape[-1])
    h_p = h_normed.reshape(pack_n, B, Tm1, d)
    dot = mx.sum(h_p.astype(mx.float32) * w_bar[None, ...], axis=-1)  # (P, B, T-1)

    n_rows = pack_n * B * Tm1
    h_flat = h_p.reshape(n_rows, d)
    tgt_flat = mx.broadcast_to(targets[None, ...], (pack_n, B, Tm1)).reshape(n_rows)
    chunk_rows = max(64, int((chunk_mb * 1e6) // max(vocab * 4, 1)))

    if n_rows <= chunk_rows:
        lse, z_tgt, argm = _lm_chunk_stats(lm_head(h_flat), tgt_flat)
    else:
        lses, ztgts, argms = [], [], []
        for s in range(0, n_rows, chunk_rows):
            e = min(s + chunk_rows, n_rows)
            lc, zc, ac = _lm_chunk_stats(lm_head(h_flat[s:e]), tgt_flat[s:e])
            lses.append(lc)
            ztgts.append(zc)
            argms.append(ac)
        lse = mx.concatenate(lses, axis=0)
        z_tgt = mx.concatenate(ztgts, axis=0)
        argm = mx.concatenate(argms, axis=0)

    lse = lse.reshape(pack_n, B, Tm1)
    z_tgt = z_tgt.reshape(pack_n, B, Tm1)
    argm = argm.reshape(pack_n, B, Tm1)
    kl = neg_ent_bbar[None, ...] + lse - dot
    nll = lse - z_tgt
    agree = argm == base_argmax[None, ...]
    return kl, nll, agree


@mx.compile
def _lm_chunk_kl_basep(logits_chunk, p_chunk, targets_chunk):
    """Fused exact logsumexp, dot(base_p, z), target logit, and argmax on a token chunk (0.0 KL bias on bf16/fp16)."""
    z = logits_chunk.astype(mx.float32)
    lse = mx.logsumexp(z, axis=-1)
    dot = mx.sum(p_chunk.astype(mx.float32) * z, axis=-1)
    z_tgt = mx.take_along_axis(z, targets_chunk[:, None], axis=-1)[:, 0]
    argmax = mx.argmax(z, axis=-1)
    return lse, dot, z_tgt, argmax


def _score_hidden_packed_basep(h_normed, lm_head, vocab, base_entry, pack_n, chunk_mb=256.0):
    """Exact token-chunked KL, NLL, top-1 agree using base_p (0.000000 bias even on bf16/fp16/quantized lm_head)."""
    p_base, p_sum, neg_ent, base_argmax, _, targets = base_entry
    B, Tm1 = int(targets.shape[0]), int(targets.shape[1])
    d = int(h_normed.shape[-1])
    n_tok = B * Tm1
    h_p = h_normed.reshape(pack_n, n_tok, d)
    p_flat = p_base.reshape(n_tok, vocab)
    tgt_flat = targets.reshape(n_tok)
    chunk_rows = max(64, int((chunk_mb * 1e6) // max(vocab * 4, 1)))

    kls_l, nlls_l, ags_l = [], [], []
    for lane in range(pack_n):
        hl = h_p[lane]
        if n_tok <= chunk_rows:
            lse, dot, z_tgt, argm = _lm_chunk_kl_basep(lm_head(hl), p_flat, tgt_flat)
        else:
            lses, dots, ztgts, argms = [], [], [], []
            for s in range(0, n_tok, chunk_rows):
                e = min(s + chunk_rows, n_tok)
                lc, dc, zc, ac = _lm_chunk_kl_basep(lm_head(hl[s:e]), p_flat[s:e], tgt_flat[s:e])
                lses.append(lc)
                dots.append(dc)
                ztgts.append(zc)
                argms.append(ac)
            lse = mx.concatenate(lses, axis=0)
            dot = mx.concatenate(dots, axis=0)
            z_tgt = mx.concatenate(ztgts, axis=0)
            argm = mx.concatenate(argms, axis=0)
        lse = lse.reshape(B, Tm1)
        dot = dot.reshape(B, Tm1)
        z_tgt = z_tgt.reshape(B, Tm1)
        argm = argm.reshape(B, Tm1)
        kls_l.append(neg_ent + p_sum * lse - dot)
        nlls_l.append(lse - z_tgt)
        ags_l.append(argm == base_argmax)
    return mx.stack(kls_l, axis=0), mx.stack(nlls_l, axis=0), mx.stack(ags_l, axis=0)


class BaseCache:
    """Baseline distribution cache per eval batch for fused zero-log_softmax KL.

    Primary mode (`use_wbar=True`, auto-verified via 2-token VJP + bf16 rounding check):
      Stores w_bar = lm_head^T(base_p) of shape (B, T-1, d) in exact float32
      (~33 MB for 4096 tokens, 121x smaller than base_p!). Only enabled when
      lm_head outputs float32 (or self-KL < 1e-5 at realistic bf16 logit scale),
      avoiding bfloat16 output rounding bias (+0.009 KL on quantized bf16 heads).
    Exact base_p mode (bf16/fp16/quantized or non-linear lm_head):
      Stores base_p in float32 if within `limit_gb`, else bfloat16 (2x capacity
      with exact base_p_sum renormalization), paired with token-chunked fused KL
      (<= 256 MB peak logits, 0.000000 KL bias).
    """

    def __init__(self, model, batches, vocab, limit_gb):
        self.model, self.batches, self.vocab = model, batches, int(vocab)
        n_tok = sum(int(b.size) for b in batches)
        gb_f32 = n_tok * vocab * 4 / 1e9
        gb_bf16 = n_tok * vocab * 2 / 1e9
        if gb_f32 < limit_gb:
            self.keep_dtype = mx.float32
        elif gb_bf16 < limit_gb:
            self.keep_dtype = mx.bfloat16
        else:
            self.keep_dtype = None
        self.cache = {}
        self.wbar_cache = {}
        _, self.lm_head = _find_norm_and_lm_head(model)
        self.d = None
        self.use_wbar = False
        try:
            self.d = int(cfg(model_args(model), "hidden_size"))
        except Exception:  # noqa: BLE001
            self.d = None
        if self.lm_head is not None and self.d is not None:
            self._probe_wbar()

    def _probe_wbar(self):
        """Self-verify that lm_head is affine AND free of bf16/fp16 output rounding bias."""
        try:
            # Check realistic hidden scale in both fp32 and bf16: if lm_head outputs
            # low-precision logits (bf16/fp16), lse(z_bf16) - dot(h_f32, w_bar_f32)
            # incurs ~0.009 nat rounding bias because bf16 rounding doesn't cancel!
            h_bf = (mx.random.normal((1, 4, self.d)) * 3.0).astype(mx.bfloat16)
            z_raw = self.lm_head(h_bf)
            if z_raw.dtype != mx.float32:
                self.use_wbar = False
                return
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
            if math.isfinite(diff) and diff < 3e-3 and math.isfinite(kl_err) and kl_err < 3e-3:
                self.use_wbar = True
        except Exception:  # noqa: BLE001
            self.use_wbar = False

    def _compute_wbar(self, i):
        x = self.batches[i]
        targets = x[:, 1:]
        logits = raw_logits(self.model, x)
        p, neg_ent, argmax, nll = _base_summary_compiled(logits, targets)
        B, Tm1 = int(targets.shape[0]), int(targets.shape[1])
        zeros_u = mx.zeros((B, Tm1, self.d), dtype=mx.float32)
        z0, (w_bar,) = mx.vjp(lambda u: self.lm_head(u).astype(mx.float32), [zeros_u], [p])
        w_bar = w_bar.astype(mx.float32)
        b_bar = mx.sum(p * z0[0], axis=-1)
        neg_ent_bbar = neg_ent - b_bar
        mx.eval(w_bar, neg_ent_bbar, argmax, nll)
        return (w_bar, neg_ent_bbar, argmax, nll, targets)

    def get_wbar(self, i):
        if i in self.wbar_cache:
            return self.wbar_cache[i]
        entry = self._compute_wbar(i)
        self.wbar_cache[i] = entry
        return entry

    def nll_arrays(self):
        if self.use_wbar:
            return [np.asarray(self.get_wbar(i)[3]) for i in range(len(self.batches))]
        return [np.asarray(self(i)[4]) for i in range(len(self.batches))]

    def _compute(self, i):
        x = self.batches[i]
        targets = x[:, 1:]
        logits = raw_logits(self.model, x)
        if self.keep_dtype == mx.bfloat16:
            p, p_sum, neg_ent, argmax, nll = _base_summary_bf16_compiled(logits, targets)
        else:
            p, neg_ent, argmax, nll = _base_summary_compiled(logits, targets)
            p_sum = mx.ones(neg_ent.shape, dtype=mx.float32)
        mx.eval(p, p_sum, neg_ent, argmax, nll)
        return (p, p_sum, neg_ent, argmax, nll, targets)

    def __call__(self, i):
        if i in self.cache:
            return self.cache[i]
        entry = self._compute(i)
        if self.keep_dtype is not None:
            self.cache[i] = entry
        return entry


class _LayerCaptureProxy:
    """Temporary transparent proxy capturing (x, args, kwargs) entering a layer."""

    def __init__(self, inner):
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_captured", None)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_inner"), name)

    def __call__(self, x, *args, **kwargs):
        object.__setattr__(self, "_captured", (x, args, dict(kwargs)))
        return object.__getattribute__(self, "_inner")(x, *args, **kwargs)


def _collect_mx_arrays(obj, out):
    if isinstance(obj, mx.array):
        out.append(obj)
    elif isinstance(obj, (tuple, list)):
        for v in obj:
            _collect_mx_arrays(v, out)
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_mx_arrays(v, out)


class SuffixRunner:
    """Auto-parity-verified single-pass suffix & packed-batch executor for Phase 2/3.

    Captures all layer-entry hidden states `h_0..h_{L-1}` + detached masks/kwargs
    in ONE baseline pass (when total fits within `cache_gb`, e.g. 670 MB for Qwen4;
    otherwise falls back to per-layer capture), verifies exact single-lane and
    packed-batch (P=2) parity (< 1e-3 max logit diff) against the unmodified model,
    and executes layers[L:] with P predictors packed along the batch axis.
    """

    def __init__(self, model, eval_batches, cache_gb=2.0):
        self.model = model
        self.eval_batches = eval_batches
        self.layers = get_layers(model)
        self.norm, self.lm_head = _find_norm_and_lm_head(model)
        self.available = (self.norm is not None and self.lm_head is not None and len(self.layers) > 0)
        self._all_captured = False
        self._all_h = None          # list[layer][batch] -> h_L
        self._all_meta = None       # list[layer][batch] -> (args, kwargs)
        self._ref_logits0 = None    # baseline logits on batch 0 for parity checks
        self._cur_layer = None
        self._cached_inputs = None  # fallback single-layer cache
        self._cached_meta = None
        self._parity_ok = {}        # layer_idx -> bool
        self._pack_ok = {}          # layer_idx -> bool
        n_tok = sum(int(b.size) for b in eval_batches)
        try:
            d_est = int(cfg(model_args(model), "hidden_size"))
        except Exception:  # noqa: BLE001
            d_est = 4096
        self._can_cache_all = self.available and (len(self.layers) * n_tok * d_est * 2 / 1e9 <= cache_gb)

    def _capture_all(self):
        """Capture h_L and detached (args, kwargs) for ALL layers in one baseline pass."""
        if self._all_captured:
            return True
        n_layers = len(self.layers)
        originals = [self.layers[j] for j in range(n_layers)]
        proxies = [_LayerCaptureProxy(blk) for blk in originals]
        all_h = [[] for _ in range(n_layers)]
        all_meta = [[] for _ in range(n_layers)]
        ref0 = None
        try:
            for j, prx in enumerate(proxies):
                self.layers[j] = prx
            for b_idx, x in enumerate(self.eval_batches):
                out = raw_logits(self.model, x)
                if b_idx == 0:
                    ref0 = out
                if any(prx._captured is None for prx in proxies):
                    self._can_cache_all = False
                    return False
                to_eval = [out] if b_idx == 0 else []
                for j, prx in enumerate(proxies):
                    h_j, ca_j, ck_j = prx._captured
                    _collect_mx_arrays(h_j, to_eval)
                    _collect_mx_arrays(ca_j, to_eval)
                    _collect_mx_arrays(ck_j, to_eval)
                    all_h[j].append(h_j)
                    all_meta[j].append((ca_j, ck_j))
                    object.__setattr__(prx, "_captured", None)
                if to_eval:
                    mx.eval(*to_eval)
        except Exception:  # noqa: BLE001
            self._can_cache_all = False
            return False
        finally:
            for j, orig in enumerate(originals):
                self.layers[j] = orig

        self._all_h = all_h
        self._all_meta = all_meta
        self._ref_logits0 = ref0
        self._all_captured = True
        return True

    def _get_h_and_meta(self, batch_idx, start_layer):
        if self._all_captured:
            return self._all_h[start_layer][batch_idx], [self._all_meta[j][batch_idx] for j in range(start_layer, len(self.layers))]
        return self._cached_inputs[batch_idx], self._cached_meta[batch_idx]

    def prepare(self, start_layer):
        """Capture and parity-verify layer entry states (MUST be called with ctl.subs == {})."""
        if not self.available or start_layer < 0 or start_layer >= len(self.layers):
            return False
        if self._parity_ok.get(start_layer) is False:
            return False
        if self._parity_ok.get(start_layer) is True:
            if self._all_captured or (self._cur_layer == start_layer and self._cached_inputs is not None):
                return True

        if self._can_cache_all and self._capture_all():
            try:
                h, metas = self._get_h_and_meta(0, start_layer)
                for j, (ca, ck) in enumerate(metas):
                    h = self.layers[start_layer + j](h, *ca, **ck)
                test_logits = self.lm_head(self.norm(h))
                diff = float(mx.max(mx.abs(test_logits.astype(mx.float32) - self._ref_logits0.astype(mx.float32))).item())
                ok = math.isfinite(diff) and diff <= 1e-3
                self._parity_ok[start_layer] = ok
                return ok
            except Exception:  # noqa: BLE001
                self._parity_ok[start_layer] = False
                return False

        # Fallback: single-layer capture (evicts previous layer to keep RAM < 64 MB).
        self._cur_layer = None
        self._cached_inputs = None
        self._cached_meta = None
        n_layers = len(self.layers)
        originals = [self.layers[j] for j in range(start_layer, n_layers)]
        proxies = [_LayerCaptureProxy(blk) for blk in originals]
        h_list, meta_list = [], []
        ref_logits0 = None
        try:
            for j, prx in enumerate(proxies):
                self.layers[start_layer + j] = prx
            for b_idx, x in enumerate(self.eval_batches):
                out = raw_logits(self.model, x)
                if b_idx == 0:
                    ref_logits0 = out
                if any(prx._captured is None for prx in proxies):
                    self._parity_ok[start_layer] = False
                    return False
                h_l = proxies[0]._captured[0]
                meta_b = [(prx._captured[1], prx._captured[2]) for prx in proxies]
                to_eval = []
                _collect_mx_arrays(h_l, to_eval)
                _collect_mx_arrays(meta_b, to_eval)
                if b_idx == 0:
                    to_eval.append(out)
                if to_eval:
                    mx.eval(*to_eval)
                h_list.append(h_l)
                meta_list.append(meta_b)
                for prx in proxies:
                    object.__setattr__(prx, "_captured", None)
        except Exception:  # noqa: BLE001
            self._parity_ok[start_layer] = False
            return False
        finally:
            for j, orig in enumerate(originals):
                self.layers[start_layer + j] = orig

        try:
            h = h_list[0]
            for j, (ca, ck) in enumerate(meta_list[0]):
                h = self.layers[start_layer + j](h, *ca, **ck)
            test_logits = self.lm_head(self.norm(h))
            diff = float(mx.max(mx.abs(test_logits.astype(mx.float32) - ref_logits0.astype(mx.float32))).item())
            if not math.isfinite(diff) or diff > 1e-3:
                self._parity_ok[start_layer] = False
                return False
        except Exception:  # noqa: BLE001
            self._parity_ok[start_layer] = False
            return False

        self._parity_ok[start_layer] = True
        self._cur_layer = start_layer
        self._cached_inputs = h_list
        self._cached_meta = meta_list
        self._ref_logits0 = ref_logits0
        return True

    def prepare_pack(self, start_layer):
        """Verify batch-packed (P=2) suffix parity once for start_layer (MUST be called with ctl.subs == {})."""
        if not self.prepare(start_layer):
            return False
        if start_layer in self._pack_ok:
            return self._pack_ok[start_layer]
        try:
            h_norm = self.forward_hidden_packed(0, start_layer, pack_n=2, drop_last=False)
            logits2 = self.lm_head(h_norm).astype(mx.float32)
            ref2 = mx.concatenate([self._ref_logits0, self._ref_logits0], axis=0).astype(mx.float32)
            diff = float(mx.max(mx.abs(logits2 - ref2)).item())
            ok = math.isfinite(diff) and diff <= 1e-3
        except Exception:  # noqa: BLE001
            ok = False
        self._pack_ok[start_layer] = ok
        return ok

    def forward_hidden_packed(self, batch_idx, start_layer, pack_n=1, drop_last=True):
        """Run layers[start_layer:] on pack_n copies of batch_idx and return norm(h[:, :-1])."""
        h, metas = self._get_h_and_meta(batch_idx, start_layer)
        orig_b = int(h.shape[0])
        if pack_n > 1:
            h = mx.concatenate([h] * pack_n, axis=0)
        for j, (ca, ck) in enumerate(metas):
            if pack_n > 1:
                ca = _repeat_batch_obj(ca, pack_n, orig_b)
                ck = _repeat_batch_obj(ck, pack_n, orig_b)
            h = self.layers[start_layer + j](h, *ca, **ck)
        if drop_last:
            h = h[:, :-1]
        return self.norm(h)

    def forward_logits(self, batch_idx, start_layer):
        if self._parity_ok.get(start_layer) and (self._all_captured or self._cur_layer == start_layer):
            h_norm = self.forward_hidden_packed(batch_idx, start_layer, pack_n=1, drop_last=False)
            return self.lm_head(h_norm)
        return raw_logits(self.model, self.eval_batches[batch_idx])


def eval_substituted(model, ctl, subs, eval_batches, base, mode="all",
                     suffix_runner=None, start_layer=0):
    """Evaluate a substitution across all eval batches with w_bar/fused KL & double-buffered async_eval."""
    use_suffix = False
    if suffix_runner is not None:
        ctl.subs = {}
        use_suffix = suffix_runner.prepare(start_layer)
    use_wbar = bool(use_suffix and base.use_wbar)

    pending = []
    kls, nlls, ags = [], [], []

    def _drain_one():
        kl, nll, agree = pending.pop(0)
        mx.eval(kl, nll, agree)
        kls.append(select(np.asarray(kl), mode))
        nlls.append(select(np.asarray(nll), mode))
        ags.append(select(np.asarray(agree), mode))

    for i, x in enumerate(eval_batches):
        ctl.subs = {}
        if use_wbar:
            wb = base.get_wbar(i)
            ctl.subs = subs
            h_norm = suffix_runner.forward_hidden_packed(i, start_layer, pack_n=1, drop_last=True)
            kl, nll, agree = _score_hidden_packed_wbar(h_norm, suffix_runner.lm_head, base.vocab, wb, pack_n=1)
            kl, nll, agree = kl[0], nll[0], agree[0]
        elif use_suffix:
            be = base(i)
            ctl.subs = subs
            h_norm = suffix_runner.forward_hidden_packed(i, start_layer, pack_n=1, drop_last=True)
            kl, nll, agree = _score_hidden_packed_basep(h_norm, suffix_runner.lm_head, base.vocab, be, pack_n=1)
            kl, nll, agree = kl[0], nll[0], agree[0]
        else:
            p, p_sum, neg_ent, argmax, _, targets = base(i)
            ctl.subs = subs
            logits = raw_logits(model, x)
            kl, nll, agree = _compare_logits_compiled(logits, p, p_sum, neg_ent, argmax, targets)
        _async_eval(kl, nll, agree)
        ctl.subs = {}
        pending.append((kl, nll, agree))
        if len(pending) >= 2:
            _drain_one()

    while pending:
        _drain_one()
    return np.concatenate(kls), np.concatenate(nlls), np.concatenate(ags)


def eval_predictors_batched(model, ctl, tap_name, pred_items, eval_batches, base,
                            suffix_runner=None, start_layer=0, pack_size=8,
                            screen_tokens=0, screen_kl_limit=None):
    """Evaluate many predictors of ONE sublayer by packing P predictors along the batch axis.

    Smart grouping puts `mode == "all"` predictors together (skipping sublayer inner())
    and `mode != "all"` odd predictors together (running inner() ONCE for all 6 odd modes!).
    Streams 4-bit MoE weights and lm_head weights P times fewer times while keeping peak
    logit memory <= 256 MB via token-chunked scoring.

    Returns dict: pred_name -> (kl_1d, nll_1d, agree_1d, n_batches_used).
    """
    use_pack = False
    if suffix_runner is not None and pack_size > 1 and len(pred_items) > 1:
        ctl.subs = {}
        use_pack = suffix_runner.prepare_pack(start_layer)

    if not use_pack:
        results = {}
        for pname, pred in pred_items:
            kl, nll, ag = eval_substituted(
                model, ctl, {tap_name: pred}, eval_batches, base, mode=pred.mode,
                suffix_runner=suffix_runner, start_layer=start_layer,
            )
            results[pname] = (kl, nll, ag, len(eval_batches))
        return results

    # Group all-position predictors separately from odd-position predictors so `all`
    # chunks skip self.inner() completely and `odd` chunks call self.inner() ONCE.
    all_items = [(n, p) for n, p in pred_items if p.mode == "all"]
    odd_items = [(n, p) for n, p in pred_items if p.mode != "all"]
    chunks = []
    for grp in (all_items, odd_items):
        for s in range(0, len(grp), pack_size):
            chunks.append(grp[s:s + pack_size])

    use_wbar = bool(base.use_wbar)
    results = {}
    for chunk in chunks:
        P = len(chunk)
        preds_list = [p for _, p in chunk]
        per_p = [([], [], []) for _ in range(P)]
        active_indices = list(range(P))
        batches_used = [0] * P

        pending = []

        def _drain_packed():
            idxs_snap, kl_p, nll_p, ag_p = pending.pop(0)
            mx.eval(kl_p, nll_p, ag_p)
            kl_np = np.asarray(kl_p)
            nll_np = np.asarray(nll_p)
            ag_np = np.asarray(ag_p)
            for lane, orig_idx in enumerate(idxs_snap):
                mode = preds_list[orig_idx].mode
                per_p[orig_idx][0].append(select(kl_np[lane], mode))
                per_p[orig_idx][1].append(select(nll_np[lane], mode))
                per_p[orig_idx][2].append(select(ag_np[lane], mode))
                batches_used[orig_idx] += 1

        for b_idx, x in enumerate(eval_batches):
            if not active_indices:
                break
            cur_preds = [preds_list[idx] for idx in active_indices]
            cur_P = len(cur_preds)
            B = int(x.shape[0])
            bp = BatchedPredictor(cur_preds, B, same_input=True) if cur_P > 1 else cur_preds[0]
            ctl.subs = {}
            if use_wbar:
                wb = base.get_wbar(b_idx)
                ctl.subs = {tap_name: bp}
                h_norm = suffix_runner.forward_hidden_packed(b_idx, start_layer, pack_n=cur_P, drop_last=True)
                kl_p, nll_p, ag_p = _score_hidden_packed_wbar(
                    h_norm, suffix_runner.lm_head, base.vocab, wb, pack_n=cur_P,
                )
            else:
                be = base(b_idx)
                ctl.subs = {tap_name: bp}
                h_norm = suffix_runner.forward_hidden_packed(b_idx, start_layer, pack_n=cur_P, drop_last=True)
                kl_p, nll_p, ag_p = _score_hidden_packed_basep(
                    h_norm, suffix_runner.lm_head, base.vocab, be, pack_n=cur_P,
                )
            _async_eval(kl_p, nll_p, ag_p)
            ctl.subs = {}
            pending.append((list(active_indices), kl_p, nll_p, ag_p))

            # Optional progressive screening after first batch(es).
            if screen_tokens > 0 and screen_kl_limit is not None and b_idx == 0 and len(eval_batches) > 1:
                while pending:
                    _drain_packed()
                kept = []
                for idx in active_indices:
                    pname = chunk[idx][0]
                    kl0 = float(np.maximum(per_p[idx][0][0], 0.0).mean())
                    # Always keep anchor baselines (zero/mean/full) exact; prune clearly bad ranks.
                    if pname in ("zero", "mean", "full", "full_scaled", "procrustes") or kl0 <= screen_kl_limit:
                        kept.append(idx)
                active_indices = kept
            elif len(pending) >= 2:
                _drain_packed()

        while pending:
            _drain_packed()

        for j, (pname, _) in enumerate(chunk):
            results[pname] = (
                np.concatenate(per_p[j][0]),
                np.concatenate(per_p[j][1]),
                np.concatenate(per_p[j][2]),
                batches_used[j],
            )
    return results


# ------------------------------------------------------------------ stacking

def run_stack(model, ctl, eval_batches, base, base_nll, taps, fitted, rows,
              budget_kl, safe_kl, stack_metric, total_flops, total_bytes,
              lm_head, stateless_only=False, suffix_runner=None, log_fn=None,
              label="all", pack_size=8):
    """Cumulative greedy stacking of qualifying all-position predictors (batch-packed when supported)."""
    choice = {}
    for k, tap in taps.items():
        if stateless_only and tap.is_stateful:
            continue
        ok = []
        for r in rows:
            if r["module"] != k or r.get("mode", "all") != "all":
                continue
            if r["kl_mean"] > budget_kl or r["flops_saved"] <= 0:
                continue
            if stack_metric == "bytes" and r.get("bytes_saved", 0.0) <= 0:
                continue
            ok.append(r)
        if ok:
            key_fn = (lambda r: (r["bytes_saved"], -r["kl_mean"])) if stack_metric == "bytes" else (lambda r: (r["flops_saved"], -r["kl_mean"]))
            choice[k] = max(ok, key=key_fn)

    denom_key = "bytes_saved" if stack_metric == "bytes" else "flops_saved"
    order = sorted(choice, key=lambda k: choice[k]["kl_mean"] / max(choice[k][denom_key], 1.0))
    if log_fn:
        log_fn(f"stack[{label}] {len(order)} sublayers pass budget_kl={budget_kl} (metric={stack_metric})")
    if not order:
        return []

    stateless_flops = sum(r["module_flops"] for r in {r["module"]: r for r in rows
                                                      if not r.get("stateful", False)}.values())
    stateless_bytes = sum(r["module_bytes"] for r in {r["module"]: r for r in rows
                                                      if not r.get("stateful", False)}.values())

    # Pre-build predictors & cumulative step specs so independent stack steps can be packed!
    preds_by_k = {}
    for k in order:
        W, b, B = fitted[k][choice[k]["predictor"]][:3]
        preds_by_k[k] = LinearPredictor(W, b, B)

    step_specs = []
    saved_f, saved_b = 0.0, 0.0
    cum_keys = []
    for step, k in enumerate(order, 1):
        cum_keys = cum_keys + [k]
        saved_f += choice[k]["flops_saved"]
        saved_b += choice[k]["bytes_saved"]
        step_specs.append((step, k, list(cum_keys), saved_f, saved_b))

    stack_rows = []
    use_wbar = bool(base.use_wbar)
    eff_pack = max(1, int(pack_size))

    for cs in range(0, len(step_specs), eff_pack):
        chunk = step_specs[cs:cs + eff_pack]
        P = len(chunk)
        union_keys = chunk[-1][2]  # last step in cumulative chunk contains all keys of earlier steps
        min_l = min(layer_of(nm) for nm in union_keys)

        can_pack = False
        if suffix_runner is not None and P > 1:
            ctl.subs = {}
            can_pack = suffix_runner.prepare_pack(min_l)

        if can_pack:
            per_lane = [([], [], []) for _ in range(P)]
            pending = []

            def _drain_stack():
                kl_p, nll_p, ag_p = pending.pop(0)
                mx.eval(kl_p, nll_p, ag_p)
                kl_np, nll_np, ag_np = np.asarray(kl_p), np.asarray(nll_p), np.asarray(ag_p)
                for lane in range(P):
                    per_lane[lane][0].append(kl_np[lane].ravel())
                    per_lane[lane][1].append(nll_np[lane].ravel())
                    per_lane[lane][2].append(ag_np[lane].ravel())

            for b_idx, x in enumerate(eval_batches):
                B = int(x.shape[0])
                packed_subs = {}
                for uk in union_keys:
                    lane_preds = [preds_by_k[uk] if uk in sp[2] else None for sp in chunk]
                    packed_subs[uk] = BatchedPredictor(lane_preds, B, same_input=False)
                ctl.subs = {}
                if use_wbar:
                    wb = base.get_wbar(b_idx)
                    ctl.subs = packed_subs
                    h_norm = suffix_runner.forward_hidden_packed(b_idx, min_l, pack_n=P, drop_last=True)
                    kl_p, nll_p, ag_p = _score_hidden_packed_wbar(
                        h_norm, suffix_runner.lm_head, base.vocab, wb, pack_n=P,
                    )
                else:
                    be = base(b_idx)
                    ctl.subs = packed_subs
                    h_norm = suffix_runner.forward_hidden_packed(b_idx, min_l, pack_n=P, drop_last=True)
                    kl_p, nll_p, ag_p = _score_hidden_packed_basep(
                        h_norm, suffix_runner.lm_head, base.vocab, be, pack_n=P,
                    )
                _async_eval(kl_p, nll_p, ag_p)
                ctl.subs = {}
                pending.append((kl_p, nll_p, ag_p))
                if len(pending) >= 2:
                    _drain_stack()
            while pending:
                _drain_stack()

            chunk_results = [(np.concatenate(a), np.concatenate(b), np.concatenate(c)) for a, b, c in per_lane]
        else:
            chunk_results = []
            for _, _, ckeys, _, _ in chunk:
                active = {nm: preds_by_k[nm] for nm in ckeys}
                ml = min(layer_of(nm) for nm in active)
                chunk_results.append(eval_substituted(
                    model, ctl, active, eval_batches, base, mode="all",
                    suffix_runner=suffix_runner, start_layer=ml,
                ))

        for (step, k, _, sf, sb), (kl, nll, ag) in zip(chunk, chunk_results):
            s = summarize(kl, nll, ag, base_nll, safe_kl)
            s.update(
                step=step, added=k, stateful=taps[k].is_stateful, state_kind=taps[k]._state_kind,
                predictor=choice[k]["predictor"], single_kl=choice[k]["kl_mean"],
                frac_sublayer_flops_saved=sf / max(total_flops, 1.0),
                frac_total_flops_saved=sf / max(total_flops + lm_head, 1.0),
                frac_sublayer_bytes_saved=sb / max(total_bytes, 1.0),
                frac_stateless_flops_saved=(sf / stateless_flops) if (stateless_only and stateless_flops > 0) else None,
                frac_stateless_bytes_saved=(sb / stateless_bytes) if (stateless_only and stateless_bytes > 0) else None,
            )
            stack_rows.append(s)
            if log_fn:
                pct = s["frac_sublayer_bytes_saved"] if stack_metric == "bytes" else s["frac_sublayer_flops_saved"]
                log_fn(f"stack[{label}] {step}/{len(order)} +{k}:{s['predictor']} "
                       f"saved_{stack_metric}={pct:.3f} kl={s['kl_mean']:.4f} dnll={s['dnll']:+.4f}")
    return stack_rows


# --------------------------------------------------------------------- main

def parse_layers(spec):
    keep = set()
    for part in spec.split(","):
        a, _, b = part.partition("-")
        keep.update(range(int(a), int(b or a) + 1))
    return keep


def _make_fit_runner(model, ctl, sample_x):
    """Use LM-head-free backbone during fit if it triggers our taps (supports mlx-lm & mlx-vlm)."""
    tm = text_model(model)
    inner = getattr(tm, "model", None)
    probe_key = next(iter(ctl.stats), None) or next(iter(ctl.prenorm), None)
    if probe_key is not None:
        candidates = []
        if inner is not None and callable(inner) and hasattr(inner, "layers"):
            candidates.append(inner)
            candidates.append(lambda x, _in=inner: _in(inputs=x))
        candidates.append(lambda x, _tm=tm: _tm(x, skip_logits=True))

        saved_record, saved_defer = ctl.record, ctl.defer_eval
        for fn in candidates:
            ctl.record, ctl.defer_eval = True, False
            before = (ctl.stats[probe_key].n if probe_key in ctl.stats else ctl.prenorm[probe_key].n)
            try:
                out = fn(sample_x[:, :2])
                if isinstance(out, tuple) and out:
                    out = out[0]
                if hasattr(out, "logits") and out.logits is not None:
                    # skip_logits=True was ignored and full logits were returned.
                    continue
                if isinstance(out, mx.array):
                    mx.eval(out)
                after = (ctl.stats[probe_key].n if probe_key in ctl.stats else ctl.prenorm[probe_key].n)
                if after > before:
                    return fn, True
            except Exception:  # noqa: BLE001
                continue
            finally:
                ctl.record, ctl.defer_eval = saved_record, saved_defer
    return lambda x: raw_logits(model, x), False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF repo id or local path of an MLX checkpoint")
    ap.add_argument("--loader", default="auto", choices=["auto", "mlx_lm", "mlx_vlm"])
    ap.add_argument("--sublayers", default=",".join(DEFAULT_SUBLAYERS),
                    help="block attribute names to tap (see check.py output)")
    ap.add_argument("--stateful-kinds", default=None,
                    help="comma-separated extra sublayer kinds to force as stateful")
    ap.add_argument("--moe-routed-only", action="store_true",
                    help="for MoE blocks with a shared_expert, probe/replace only the routed experts")
    ap.add_argument("--out", default="results/run")
    ap.add_argument("--dataset", default="wikitext", choices=["wikitext", "code"],
                    help="built-in domain preset when --fit-text/--eval-text are not provided")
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
    ap.add_argument("--stack-metric", default="bytes", choices=["bytes", "flops"],
                    help="metric to rank and filter predictors during stacking (default: bytes)")
    ap.add_argument("--layers", default=None, help="subset of layers, e.g. 0-3,10 (default: all)")
    ap.add_argument("--fit-text", default=None, help="plain-text file instead of --dataset validation")
    ap.add_argument("--eval-text", default=None, help="plain-text file instead of --dataset test")
    ap.add_argument("--base-cache-gb", type=float, default=8.0,
                    help="keep baseline probs in memory (fp32, else bf16) up to this many GB")
    ap.add_argument("--stats-gb", type=float, default=12.0,
                    help="memory for fit statistics; more taps than fit are fitted in extra passes")
    ap.add_argument("--fit-flush-taps", type=int, default=8,
                    help="batch this many tap stat evaluations per Metal sync during fit")
    ap.add_argument("--fit-gpu-chunk", type=int, default=8,
                    help="accumulate Gram matrices on GPU for this many batches before committing to CPU fp64")
    ap.add_argument("--sweep-pack", type=int, default=8,
                    help="pack this many predictors / stack steps along the batch axis (1 disables packing)")
    ap.add_argument("--screen-tokens", type=int, default=0,
                    help="optional progressive screening: prune non-baseline predictors >5x budget_kl after batch 0 (0=off)")
    ap.add_argument("--no-suffix", action="store_true",
                    help="disable auto-parity-verified SuffixRunner (always run from layer 0)")
    ap.add_argument("--no-delta", action="store_true", help="skip difference-fitted anchored delta predictors")
    ap.add_argument("--no-cf", action="store_true", help="skip Counterfactual Residual Reuse predictors")
    ap.add_argument("--no-plato-ab", action="store_true",
                    help="skip spread-matched (*_scaled) and Procrustes (proc*, procrustes) A/B predictors")
    ap.add_argument("--delta-rank", type=int, default=64)
    ap.add_argument("--skip-stack", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="reuse saved predictors and finished sweep rows in --out")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "predictors").mkdir(parents=True, exist_ok=True)
    (out / "token_kl").mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def log(*a):
        print(f"[{(time.time() - t0) / 60:6.1f} min]", *a, flush=True)

    model, tok, loader = load_model(args.model, args.loader)
    a = model_args(model)
    ctl = Controller(flush_every=args.fit_flush_taps)
    stateful_override = set(args.stateful_kinds.split(",")) if args.stateful_kinds else None
    all_taps = install_taps(
        model, ctl, tuple(args.sublayers.split(",")),
        moe_routed_only=args.moe_routed_only,
        stateful_override=stateful_override,
    )
    all_ptaps = install_prenorm_taps(model, ctl)
    taps = all_taps
    ptaps = all_ptaps
    if args.layers:
        keep = parse_layers(args.layers)
        taps = {k: v for k, v in all_taps.items() if layer_of(k) in keep}
        ptaps = {k: v for k, v in all_ptaps.items() if layer_of(k) in keep}

    n_exp = (cfg(a, "num_experts") or cfg(a, "n_routed_experts")
             or cfg(a, "num_routed_experts") or cfg(a, "num_local_experts"))
    k_exp = cfg(a, "num_experts_per_tok") or cfg(a, "top_k")
    moe_frac = (k_exp / n_exp) if (n_exp and k_exp) else 1.0
    d = cfg(a, "hidden_size")
    vocab = cfg(a, "vocab_size")

    cost, mbytes, sk_cost, sk_bytes, state_kinds = {}, {}, {}, {}, {}
    for k, t in all_taps.items():
        state_kinds[k] = t._state_kind
        cost[k] = sublayer_flops(k, t.inner, a, args.seq_len, moe_frac,
                                 state_kind=t._state_kind, exclude_shared=t._routed_only)
        mbytes[k] = module_bytes(t.inner, moe_frac, exclude_shared=t._routed_only)
        sf, sb = skippable_per_token_costs(k, t.inner, a, args.seq_len, moe_frac,
                                           state_kind=t._state_kind, exclude_shared=t._routed_only)
        sk_cost[k], sk_bytes[k] = sf, sb

    total_flops = sum(cost.values())
    total_bytes = sum(mbytes.values())
    stateless_flops = sum(cost[k] for k, t in all_taps.items() if not t.is_stateful)
    stateless_bytes = sum(mbytes[k] for k, t in all_taps.items() if not t.is_stateful)
    lm_head = 2.0 * d * vocab
    n_stateful = sum(1 for t in taps.values() if t.is_stateful)
    n_stateless = len(taps) - n_stateful
    log(f"loaded {args.model} via {loader}: {len(taps)}/{len(all_taps)} taps "
        f"({n_stateless} stateless, {n_stateful} stateful), {len(ptaps)} pre-norm taps, "
        f"d={d}, vocab={vocab}, moe_active_frac={moe_frac:.4f}")
    log(f"tapped FLOPs/tok {total_flops / 1e9:.3f} G (stateless {stateless_flops / 1e9:.3f} G, "
        f"lm_head {lm_head / 1e9:.3f} G); decode weights {total_bytes / 1e9:.2f} GB "
        f"(stateless {stateless_bytes / 1e9:.2f} GB, per-tok skippable {sum(sk_bytes.values()) / 1e9:.2f} GB)")

    # ---- phase 1: fit + pre-norm residual diagnostics
    ranks = [int(r) for r in args.ranks.split(",") if r]
    use_delta = not args.no_delta
    use_cf = not args.no_cf
    use_plato = not args.no_plato_ab
    pdir = out / "predictors"
    diag_path = out / "diagnostics.json"
    rms_path = out / "channel_rms.npz"
    if args.resume and diag_path.exists():
        with open(diag_path) as f:
            diag = json.load(f)
    else:
        diag = {}
    channel_rms = dict(np.load(rms_path)) if (args.resume and rms_path.exists()) else {}

    def have_tap(k):
        ok = (pdir / f"{k}.npz").exists() and k in diag
        return ok and (not use_delta or (pdir / f"{k}.delta.npz").exists())

    fitted, dfitted = {}, {}
    todo = [k for k in taps if not (args.resume and have_tap(k))]
    todo_prenorm = [k for k in ptaps if not (args.resume and k in diag and k in channel_rms)]
    for k in taps:
        if k not in todo:
            fitted[k] = load_predictors(pdir / f"{k}.npz")
            if use_delta:
                dfitted[k] = load_predictors(pdir / f"{k}.delta.npz")

    if todo or todo_prenorm:
        fit_ids = load_tokens(tok, "validation", args.fit_tokens, args.fit_text, args.dataset)
        fit_batches = make_batches(fit_ids, args.seq_len, args.batch_size)
        per_tap = Stats.nbytes(d, d, True) + (Stats.nbytes(d, d, False) if use_delta else 0)
        group = max(1, int(args.stats_gb * 1e9 // max(per_tap, 1)))
        n_groups = max(1, math.ceil(len(todo) / group)) if todo else 1
        # Check once whether inner backbone skips LM head cleanly.
        ctl.stats = {todo[0]: Stats(diagnostics=False)} if todo else {}
        ctl.prenorm = {todo_prenorm[0]: ResidualStats()} if (not todo and todo_prenorm) else {}
        fit_fn, skipped_lm = _make_fit_runner(model, ctl, fit_batches[0])
        ctl.stats, ctl.prenorm = {}, {}
        gpu_chunk = max(1, int(args.fit_gpu_chunk))
        log(f"fit statistics {per_tap / 1e6:.0f} MB per tap; {n_groups} pass(es) over {len(fit_batches)} batches "
            f"(lm_head skipped={skipped_lm}, flush_every={args.fit_flush_taps}, gpu_chunk={gpu_chunk})")
        for g_idx in range(n_groups):
            names = todo[g_idx * group:(g_idx + 1) * group] if todo else []
            pnames = todo_prenorm if g_idx == 0 else []
            ctl.stats = {k: Stats(diagnostics=True) for k in names}
            ctl.dstats = {k: Stats(diagnostics=False) for k in names} if use_delta else {}
            ctl.prenorm = {k: ResidualStats() for k in pnames}
            ctl.record = True
            ctl.defer_eval = True
            for j, x in enumerate(fit_batches):
                out_h = fit_fn(x)
                commit_now = ((j + 1) % gpu_chunk == 0) or (j + 1 == len(fit_batches))
                ctl.flush(commit_cpu=commit_now)
                del out_h
                if (j + 1) % 8 == 0 or j + 1 == len(fit_batches):
                    log(f"fit group {g_idx + 1}/{n_groups} batch {j + 1}/{len(fit_batches)}")
            ctl.record = False
            ctl.defer_eval = False
            for k in names:
                fitted[k] = fit_predictors(ctl.stats[k], ranks, args.ridge, plato_ab=use_plato)
                save_predictors(pdir / f"{k}.npz", fitted[k])
                diag[k] = diagnostics(ctl.stats[k])
                if use_delta:
                    dfitted[k] = fit_predictors(ctl.dstats[k], [args.delta_rank], args.ridge, plato_ab=False)
                    save_predictors(pdir / f"{k}.delta.npz", dfitted[k])
            for k in pnames:
                if ctl.prenorm[k].n > 0:
                    prof, crms = residual_diagnostics(ctl.prenorm[k])
                    diag[k] = prof
                    channel_rms[k] = crms
            _write_json_atomic(diag_path, diag)
            if channel_rms:
                np.savez(rms_path, **channel_rms)
            ctl.stats, ctl.dstats, ctl.prenorm = {}, {}, {}
            _clear_cache()
        log("predictors fitted, diagnostics and pre-norm channel_rms written")

    def predictor_set(k):
        """name -> (predictor, n_params, r2, pmeta)."""
        ps = {}
        for p, (W, b, B, n, r2, pmeta) in fitted[k].items():
            if not use_plato and pmeta.get("family") in ("rrr_scaled", "procrustes"):
                continue
            ps[p] = (LinearPredictor(W, b, B), n, r2, pmeta)
        if use_cf or use_delta:
            W, b, B, n, r2, pmeta = fitted[k]["full"]
            ps["full@odd"] = (LinearPredictor(W, b, B, "odd"), n, r2, pmeta)
        if use_cf:
            for src, dst in ((f"rank{args.delta_rank}", f"cf_rank{args.delta_rank}"), ("full", "cf_full")):
                if src in fitted[k]:
                    W, b, B, n, r2, pmeta = fitted[k][src]
                    ps[f"{dst}@odd"] = (LinearPredictor(W, b, B, "cf_reuse"), n, r2, pmeta)
        if use_delta:
            rename = {"zero": "delta_copy", f"rank{args.delta_rank}": f"delta_rank{args.delta_rank}",
                      "full": "delta_full"}
            for src, dst in rename.items():
                if src in dfitted[k]:
                    W, b, B, n, r2, pmeta = dfitted[k][src]
                    ps[f"{dst}@odd"] = (LinearPredictor(W, b, B, "delta"), n, r2, pmeta)
        return ps

    # ---- phase 2: one-at-a-time sweep (w_bar BaseCache + single-pass SuffixRunner + P-way packed sweep)
    eval_ids = load_tokens(tok, "test", args.eval_tokens, args.eval_text, args.dataset)
    np.save(out / "eval_ids.npy", np.array(eval_ids))
    eval_batches = make_batches(eval_ids, args.seq_len, args.batch_size)
    base = BaseCache(model, eval_batches, vocab, args.base_cache_gb)
    ctl.subs = {}
    # Baseline pass populates BaseCache (w_bar 33 MB if affine) AND Tap._tuple_out for every tap.
    base_nll2d = base.nll_arrays()
    base_nll = np.concatenate([arr.ravel() for arr in base_nll2d])
    suffix_runner = None if args.no_suffix else SuffixRunner(model, eval_batches)
    cache_mode = "w_bar_f32 (121x compact)" if base.use_wbar else str(base.keep_dtype)
    log(f"BaseCache={cache_mode}, suffix_runner={'single-pass+pack' if suffix_runner else 'disabled'}, "
        f"sweep_pack={args.sweep_pack}, screen_tokens={args.screen_tokens}")

    meta = dict(
        vars(args), loader=loader, n_taps=len(taps), n_all_taps=len(all_taps),
        n_stateless=n_stateless, n_stateful=n_stateful,
        d=d, vocab=vocab, moe_active_frac=moe_frac,
        sublayer_flops_total=total_flops, stateless_flops_total=stateless_flops,
        lm_head_flops=lm_head, base_nll=float(base_nll.mean()),
        eval_tokens_scored=int(base_nll.size),
        module_flops=cost, module_bytes=mbytes,
        module_skippable_flops=sk_cost, module_skippable_bytes=sk_bytes,
        module_state_kind=state_kinds,
        sublayer_bytes_total=total_bytes, stateless_bytes_total=stateless_bytes,
    )
    sweep_path = out / "sweep.json"
    tok_path = out / "token_kl.npz"
    rows = []
    if args.resume and sweep_path.exists():
        with open(sweep_path) as f:
            rows = json.load(f).get("sweep", [])
    done_pairs = {(r["module"], r["predictor"]) for r in rows}

    # Order taps by layer so SuffixRunner captures once and sweeps cleanly L=0..N-1.
    ordered_taps = sorted(taps, key=lambda k: (layer_of(k), k))
    screen_kl_limit = (5.0 * args.budget_kl) if args.screen_tokens > 0 else None
    for n_done, k in enumerate(ordered_taps, 1):
        pset = predictor_set(k)
        missing = [(p, spec) for p, spec in pset.items() if (k, p) not in done_pairs]
        if not missing:
            continue
        mod_tok_path = out / "token_kl" / f"{k}.npz"
        mod_tok = dict(np.load(mod_tok_path)) if mod_tok_path.exists() else {}
        tap = taps[k]
        l_idx = layer_of(k)
        pred_items = [(p, spec[0]) for p, spec in missing]
        batch_res = eval_predictors_batched(
            model, ctl, k, pred_items, eval_batches, base,
            suffix_runner=suffix_runner, start_layer=l_idx,
            pack_size=args.sweep_pack,
            screen_tokens=args.screen_tokens, screen_kl_limit=screen_kl_limit,
        )
        for p, (pred, n_params, r2, pmeta) in missing:
            kl, nll, ag, n_b = batch_res[p]
            bn = np.concatenate([select(arr, pred.mode) for arr in base_nll2d[:n_b]])
            s = summarize(kl, nll, ag, bn, args.safe_kl)
            pred_flops = 2.0 * n_params
            pred_bytes = 2.0 * n_params
            s.update(
                module=k, layer=l_idx, kind=k.split(".", 1)[1],
                stateful=tap.is_stateful, state_kind=tap._state_kind,
                routed_only=tap._routed_only,
                state_preserved=bool(tap.is_stateful and pred.mode != "all"),
                predictor=p, mode=pred.mode,
                family=pmeta.get("family", "rrr_raw"),
                base_pred=pmeta.get("base_pred", p),
                scale_factor=float(pmeta.get("scale_factor", 1.0)),
                positions="all" if pred.mode == "all" else "odd",
                screened=bool(n_b < len(eval_batches)),
                module_flops=cost[k], pred_flops=pred_flops, params=n_params,
                module_bytes=mbytes[k], pred_bytes_fp16=pred_bytes,
                skippable_flops_per_tok=sk_cost[k], skippable_bytes_per_tok=sk_bytes[k],
                flops_saved=cost[k] - pred_flops,
                bytes_saved=mbytes[k] - pred_bytes,
                r2_fit=r2, r2_of="change" if pred.mode == "delta" else "output",
            )
            rows.append(s)
            done_pairs.add((k, p))
            if n_b == len(eval_batches):
                mod_tok[f"{k}|{p}"] = np.clip(np.maximum(kl, 0.0), 0.0, 65500.0).astype(np.float16)
        _write_json_atomic(sweep_path, {"meta": meta, "sweep": rows})
        np.savez(mod_tok_path, **mod_tok)
        best = min((r for r in rows if r["module"] == k and r["mode"] == "all"), key=lambda r: r["kl_mean"])
        tag = "stateful" if tap.is_stateful else "stateless"
        sfx = ""
        if suffix_runner is not None and suffix_runner._parity_ok.get(l_idx):
            sfx = f" [suffix+pack{args.sweep_pack}]" if suffix_runner._pack_ok.get(l_idx) else " [suffix]"
        log(f"sweep {n_done}/{len(ordered_taps)} {k} [{tag}]{sfx}: best {best['predictor']} kl={best['kl_mean']:.4f}")

    # Merge per-module token_kl shards once at the end of Phase 2.
    merged_tok = {}
    if args.resume and tok_path.exists():
        merged_tok.update(dict(np.load(tok_path)))
    for shard in sorted((out / "token_kl").glob("*.npz")):
        merged_tok.update(dict(np.load(shard)))
    if merged_tok:
        np.savez_compressed(tok_path, **merged_tok)

    if args.skip_stack:
        log("done (stack skipped)")
        return

    # ---- phase 3: dual cumulative stacking (batch-packed)
    stack_all = run_stack(
        model, ctl, eval_batches, base, base_nll, taps, fitted, rows,
        args.budget_kl, args.safe_kl, args.stack_metric,
        total_flops, total_bytes, lm_head,
        stateless_only=False, suffix_runner=suffix_runner, log_fn=log,
        label="all", pack_size=args.sweep_pack,
    )
    stack_stateless = run_stack(
        model, ctl, eval_batches, base, base_nll, taps, fitted, rows,
        args.budget_kl, args.safe_kl, args.stack_metric,
        total_flops, total_bytes, lm_head,
        stateless_only=True, suffix_runner=suffix_runner, log_fn=log,
        label="stateless", pack_size=args.sweep_pack,
    )
    _write_json_atomic(sweep_path, {
        "meta": meta,
        "sweep": rows,
        "stack": stack_all,
        "stack_stateless": stack_stateless,
    })
    _clear_cache()
    log("done")


if __name__ == "__main__":
    main()
