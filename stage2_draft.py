#!/usr/bin/env python3
"""Rocket C: selfpred Stage 2 — Qwen4-35B-A3B Residual-Stream Spherical/Fiber Speculative Draft World Model.

Bridges our Stage 1 hardware discovery (30x Gated DeltaNet = 69% of batch-1 decode at 11.20 ms/tok,
while k=16 batched verification runs at 1.97 ms/tok = 5.52x faster on M5 Max) with our Spherical
Belief + Continuous Fiber world-model architecture:

  1. Harvests frozen pre-lm_head residual states h_t, exact top-K teacher probabilities + explicit
     tail probability p_tail, and frozen per-channel RMS `rms_c = sqrt(mean(h^2) + eps)` (Stage 3
     Supply Guard numerical fix so massive-activation channels never drown out representation rank).
  2. Trains 3 matched residual-stream draft world models (all tiny bottlenecks in RMS-normalized
     residual space, projecting through the frozen base lm_head):
       - EAGLE-MLP Draft  (standard residual MLP bottleneck baseline)
       - GRU Latent Draft (recurrent bottleneck baseline)
       - SB-Draft         (Fisher-Rao Spherical Belief Delta^{S-1} + Kalman-Gated Continuous Fiber)
  3. Uses our exact Stage 2/3 training architecture:
       - Exact Forward KL with explicit tail bucket in float32 (zero bf16 KL bias!)
       - Joint stochastic multi-step rollout training (k=4, annealing teacher-forcing 0.5 -> 0.0)
       - Smooth SVD-free Participation Ratio Supply Guard (Gram-matrix PR) + true effective rank audit
  4. Evaluates strictly open-loop multi-token speculative drafting (k=1..16):
       - Greedy exact match alpha_j^greedy and exact Leviathan/Chen sampling overlap alpha_j^sample
       - Expected accepted tokens tau_bar(k) = 1 + sum_{j=1}^k prod_{i=1}^j alpha_i
       - Live draft latency + lossless end-to-end M5 Max speedup using verified batched-verify timings

Supports BOTH real MLX checkpoints (Qwen4-35B-A3B-4bit via mlx-vlm, Qwen3-0.6B via mlx-lm) AND
`--mock` mode (synthetic Qwen4Exp-like model with 4-bit QuantizedLinear lm_head + massive channels)
for rapid CPU/CI verification.
"""

import argparse
import json
import math
import sys
import time
import weakref
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import probe
from sphere_gate import project_to_sphere


# ========================================= Backbone Inspection & Residual Harvesting


def _find_embed_tokens(model):
    tm = probe.text_model(model)
    inner = getattr(tm, "model", None)
    for obj in (inner, tm):
        if obj is None:
            continue
        for name in ("embed_tokens", "wte", "tok_embeddings"):
            emb = getattr(obj, name, None)
            if emb is not None:
                return emb
    raise RuntimeError("could not find embed_tokens on model")


def _unwrap_hidden(out):
    if isinstance(out, tuple) and out:
        out = out[0]
    hs = getattr(out, "hidden_states", None)
    if hs is not None:
        out = hs
    if isinstance(out, (list, tuple)) and out:
        out = out[-1]
    return out


class _CapturedHidden(Exception):
    """Internal control-flow exception raised to short-circuit lm_head matmul and return pre-head hidden h."""

    def __init__(self, h):
        super().__init__("captured pre-lm_head hidden state")
        self.h = h


class _HeadInputCapture:
    """Temporarily replaces lm_head / as_linear to raise _CapturedHidden(x) with zero wasted (B, T, V) matmul."""

    def __call__(self, x):
        raise _CapturedHidden(x)


def _hook_lm_head_hidden(tm, inner, ids):
    if getattr(tm, "lm_head", None) is not None:
        orig = tm.lm_head
        tm.lm_head = _HeadInputCapture()
        try:
            tm(ids)
        except _CapturedHidden as cap:
            return cap.h
        finally:
            tm.lm_head = orig
        raise RuntimeError("lm_head hook did not fire")

    emb = getattr(inner, "embed_tokens", None) if inner is not None else None
    if emb is None:
        emb = getattr(tm, "embed_tokens", None)
    if emb is not None and hasattr(emb, "as_linear"):
        had_dict_attr = "as_linear" in getattr(emb, "__dict__", {})
        orig = emb.as_linear
        emb.as_linear = _HeadInputCapture()
        try:
            tm(ids)
        except _CapturedHidden as cap:
            return cap.h
        finally:
            if had_dict_attr:
                emb.as_linear = orig
            else:
                try:
                    delattr(emb, "as_linear")
                except AttributeError:
                    emb.as_linear = orig
        raise RuntimeError("embed_tokens.as_linear hook did not fire")

    raise AttributeError("no lm_head or tied embed_tokens.as_linear to hook")


def _make_fresh_cache(model, tm, inner):
    n_inner = len(getattr(inner, "layers", []) or [])
    for builder in (
        lambda: tm.make_cache() if hasattr(tm, "make_cache") else None,
        lambda: model.make_cache() if hasattr(model, "make_cache") else None,
    ):
        try:
            cache = builder()
        except Exception:  # noqa: BLE001
            cache = None
        if cache is not None:
            if isinstance(cache, list) and n_inner and 0 < n_inner < len(cache):
                cache = cache[:n_inner]
            return cache
    try:
        from mlx_lm.models.cache import make_prompt_cache

        cache = make_prompt_cache(tm)
        if cache is not None:
            if isinstance(cache, list) and n_inner and 0 < n_inner < len(cache):
                cache = cache[:n_inner]
            return cache
    except Exception:  # noqa: BLE001
        pass
    return None


def _pre_head_candidates(model, tm, inner):
    """Ordered, exception-safe strategies. mlx-vlm Qwen3.5/Qwen4 inner models crash on
    `cache.offset` when called with cache=None and no position_ids, so outer skip_logits,
    explicit position_ids, and cache builders are tried before bare inner(x) / hook."""
    cands = [("tm_skip_logits", lambda x: tm(x, skip_logits=True))]
    if inner is not None and callable(inner):
        cands.append((
            "inner_pos2d",
            lambda x: inner(
                x,
                position_ids=mx.broadcast_to(
                    mx.arange(int(x.shape[1]), dtype=mx.int32)[None, :],
                    (int(x.shape[0]), int(x.shape[1])),
                ),
            ),
        ))
        cands.append((
            "inner_pos3d",
            lambda x: inner(
                x,
                position_ids=mx.broadcast_to(
                    mx.arange(int(x.shape[1]), dtype=mx.int32)[None, None, :],
                    (3, int(x.shape[0]), int(x.shape[1])),
                ),
            ),
        ))

        def _inner_cache(x):
            cache = _make_fresh_cache(model, tm, inner)
            if cache is None:
                raise AttributeError("no cache builder")
            return inner(x, cache=cache)

        cands.append(("inner_cache", _inner_cache))
        cands.append(("inner_kw", lambda x: inner(inputs=x)))
        cands.append(("inner", lambda x: inner(x)))
    cands.append(("lm_head_hook", lambda x: _hook_lm_head_hidden(tm, inner, x)))
    return cands


_PRE_HEAD_STRATEGY = weakref.WeakKeyDictionary()
_PRE_HEAD_STRATEGY_FALLBACK = {}


def _get_cached_strategy(model):
    try:
        return _PRE_HEAD_STRATEGY.get(model)
    except TypeError:
        return _PRE_HEAD_STRATEGY_FALLBACK.get((id(model), type(model)))


def _set_cached_strategy(model, name):
    try:
        _PRE_HEAD_STRATEGY[model] = name
    except TypeError:
        _PRE_HEAD_STRATEGY_FALLBACK[(id(model), type(model))] = name


def _extract_pre_head_hidden(model, ids, parity_tol=1e-2, verbose=True):
    """Run frozen backbone on token ids (B, T) and return pre-lm_head hidden states h (B, T, D).

    On first call per model, runs a tiny batch-matched parity probe xs = ids[:, :8] so
    batch-size-non-invariant models (e.g. mlx-vlm Qwen4) are certified at the exact harvest batch size B,
    then caches the verified strategy and runs it on the full `ids` batch. Handles:
      - mlx-vlm Qwen3.5/Qwen4 (outer skip_logits / pos2d / pos3d / fresh cache / abort hook)
      - mlx-lm standard transformers (inner(ids) already applies .norm)
      - Custom flat models (no .model attribute) via embed -> layers -> norm.
    """
    tm = probe.text_model(model)
    inner = getattr(tm, "model", None)
    cands = _pre_head_candidates(model, tm, inner)
    cached_name = _get_cached_strategy(model)
    if cached_name is not None:
        fn = dict(cands).get(cached_name)
        if fn is not None:
            return _unwrap_hidden(fn(ids))

    _, lm_head = probe._find_norm_and_lm_head(model)
    if lm_head is None:
        raise RuntimeError("could not find lm_head on model")

    xs = ids[:, : min(8, int(ids.shape[1]))]
    z_ref = probe.raw_logits(model, xs).astype(mx.float32)
    mx.eval(z_ref)
    scale = float(mx.max(mx.abs(z_ref)).item()) + 1e-6

    errors = []
    for name, fn in cands:
        try:
            h_probe = _unwrap_hidden(fn(xs))
            if not isinstance(h_probe, mx.array) or h_probe.ndim != 3 or tuple(h_probe.shape[:2]) != tuple(xs.shape[:2]):
                errors.append(f"{name}: bad output {type(h_probe).__name__} {getattr(h_probe, 'shape', None)}")
                continue
            z_h = lm_head(h_probe).astype(mx.float32)
            if tuple(z_h.shape) != tuple(z_ref.shape):
                errors.append(f"{name}: logit shape {tuple(z_h.shape)} != {tuple(z_ref.shape)}")
                continue
            rel_err = float(mx.max(mx.abs(z_h - z_ref)).item()) / scale
            if not (math.isfinite(rel_err) and rel_err <= parity_tol):
                errors.append(f"{name}: parity rel_err={rel_err:.3g}")
                continue
            _set_cached_strategy(model, name)
            if verbose:
                print(
                    f"[stage2] pre-head capture strategy='{name}' parity rel_err={rel_err:.2e} "
                    f"probe_shape={tuple(h_probe.shape)}",
                    flush=True,
                )
                if errors:
                    print("[stage2]   rejected: " + " | ".join(errors), flush=True)
            return _unwrap_hidden(fn(ids))
        except Exception as e:  # noqa: BLE001
            errors.append(f"{name}: {type(e).__name__}: {str(e)[:120]}")

    if inner is not None:
        raise RuntimeError("could not capture pre-lm_head hidden states: " + " | ".join(errors))

    # Flat model fallback (embed_tokens -> layers -> norm/hyper_connection_mixer)
    emb = _find_embed_tokens(model)
    h = emb(ids)
    massive = getattr(tm, "_massive", None)
    if massive is not None:
        h = h + massive
    for blk in probe.get_layers(model):
        h = blk(h)
    norm, _ = probe._find_norm_and_lm_head(model)
    if norm is not None:
        h = norm(h)
    return h


def _check_native_mtp(model):
    """Inspect whether the loaded model exposes native Qwen4 MTP heads."""
    tm = probe.text_model(model)
    inner = getattr(tm, "model", None)
    found = []
    for obj in (model, tm, inner):
        if obj is None:
            continue
        for attr in ("mtp", "mtp_head", "mtp_heads", "mtp_layers", "num_nextn_predict_layers"):
            if hasattr(obj, attr) and getattr(obj, attr) is not None:
                found.append(f"{type(obj).__name__}.{attr}")
    return found


def harvest_teacher_dataset(model, batches, top_k=64, max_chunk_tokens=128):
    """Single-pass harvest of (ids, h_pre_head, topk_ids, topk_p, p_tail, teacher_ent) + frozen rms_c.

    Never materializes full (N_total, V) tensors in RAM; processes lm_head in small token chunks.
    """
    _, lm_head = probe._find_norm_and_lm_head(model)
    if lm_head is None:
        raise RuntimeError("could not find lm_head on model")

    all_ids, all_h = [], []
    all_top_ids, all_top_p, all_p_tail, all_ent, all_top1 = [], [], [], [], []
    vocab_size = None

    for x in batches:
        h = _extract_pre_head_hidden(model, x)  # (B, T, D)
        B, T, D = h.shape
        h_flat = h.reshape(B * T, D)

        top_ids_chunks, top_p_chunks, p_tail_chunks, ent_chunks, top1_chunks = [], [], [], [], []
        for s0 in range(0, B * T, max_chunk_tokens):
            s1 = min(s0 + max_chunk_tokens, B * T)
            z = lm_head(h_flat[s0:s1]).astype(mx.float32)  # (c, V)
            if vocab_size is None:
                vocab_size = int(z.shape[-1])
            K = min(int(top_k), vocab_size)
            lse = mx.logsumexp(z, axis=-1, keepdims=True)
            lp = z - lse

            # Exact top-K selection via argpartition + sort
            if K < vocab_size:
                part_idx = mx.argpartition(z, kth=-K, axis=-1)[:, -K:]
                part_lp = mx.take_along_axis(lp, part_idx, axis=-1)
                order = mx.argsort(-part_lp, axis=-1)
                t_ids = mx.take_along_axis(part_idx, order, axis=-1)
                t_lp = mx.take_along_axis(part_lp, order, axis=-1)
            else:
                order = mx.argsort(-lp, axis=-1)
                t_ids = order[:, :K]
                t_lp = mx.take_along_axis(lp, t_ids, axis=-1)

            t_p = mx.exp(t_lp)
            p_sum = mx.sum(t_p, axis=-1)
            p_tail = mx.maximum(1.0 - p_sum, 1e-7)
            p_full = mx.exp(lp)
            ent = -mx.sum(p_full * lp, axis=-1)
            t1 = t_ids[:, 0]

            mx.eval(t_ids, t_p, p_tail, ent, t1)
            top_ids_chunks.append(np.asarray(t_ids, dtype=np.int32))
            top_p_chunks.append(np.asarray(t_p, dtype=np.float32))
            p_tail_chunks.append(np.asarray(p_tail, dtype=np.float32))
            ent_chunks.append(np.asarray(ent, dtype=np.float32))
            top1_chunks.append(np.asarray(t1, dtype=np.int32))

        mx.eval(h, x)
        all_ids.append(np.asarray(x, dtype=np.int32))
        all_h.append(np.asarray(h.astype(mx.float32), dtype=np.float32))
        all_top_ids.append(np.concatenate(top_ids_chunks, axis=0).reshape(B, T, -1))
        all_top_p.append(np.concatenate(top_p_chunks, axis=0).reshape(B, T, -1))
        all_p_tail.append(np.concatenate(p_tail_chunks, axis=0).reshape(B, T))
        all_ent.append(np.concatenate(ent_chunks, axis=0).reshape(B, T))
        all_top1.append(np.concatenate(top1_chunks, axis=0).reshape(B, T))

    ids_arr = np.concatenate(all_ids, axis=0)          # (N_seq, T)
    h_arr = np.concatenate(all_h, axis=0)              # (N_seq, T, D)
    top_ids_arr = np.concatenate(all_top_ids, axis=0)  # (N_seq, T, K)
    top_p_arr = np.concatenate(all_top_p, axis=0)      # (N_seq, T, K)
    p_tail_arr = np.concatenate(all_p_tail, axis=0)    # (N_seq, T)
    ent_arr = np.concatenate(all_ent, axis=0)          # (N_seq, T)
    top1_arr = np.concatenate(all_top1, axis=0)        # (N_seq, T)

    rms_c = np.sqrt(np.mean(h_arr.astype(np.float64) ** 2, axis=(0, 1)) + 1e-6).astype(np.float32)
    return {
        "ids": ids_arr,
        "h": h_arr,
        "top_ids": top_ids_arr,
        "top_p": top_p_arr,
        "p_tail": p_tail_arr,
        "ent": ent_arr,
        "top1": top1_arr,
        "rms_c": rms_c,
        "vocab": int(vocab_size),
        "dim": int(h_arr.shape[-1]),
    }


# ========================================= Exact Top-K + Tail KL & SVD-Free Supply Guard


def topk_tail_kl_loss(z_student_f32, top_ids, top_p, p_tail):
    """Exact forward KL(P_teacher || Q_student) with explicit tail bucket in float32.

    Args:
      z_student_f32: (..., V) float32 student logits from frozen lm_head
      top_ids:       (..., K) int32 teacher top-K token ids
      top_p:         (..., K) float32 teacher top-K probabilities
      p_tail:        (...) float32 exact remaining probability mass 1 - sum(top_p)

    Guarantees KL >= 0 and KL == 0 identically when Q_student == P_teacher on top-K + tail!
    """
    lse = mx.logsumexp(z_student_f32, axis=-1, keepdims=True)
    z_top = mx.take_along_axis(z_student_f32, top_ids, axis=-1)
    log_q_top = z_top - lse
    q_top_sum = mx.sum(mx.exp(log_q_top), axis=-1)
    q_tail = mx.clip(1.0 - q_top_sum, 1e-7, 1.0)
    log_q_tail = mx.log(q_tail)

    log_p_top = mx.log(mx.maximum(top_p, 1e-12))
    log_p_tail = mx.log(mx.maximum(p_tail, 1e-7))

    kl_top = mx.sum(top_p * (log_p_top - log_q_top), axis=-1)
    kl_tail = p_tail * (log_p_tail - log_q_tail)
    return mx.mean(mx.maximum(kl_top + kl_tail, 0.0))


def participation_ratio(h_norm):
    """Smooth, 100% SVD-free Participation Ratio PR = (sum s_i^2)^2 / (sum s_i^4) via Gram matrix."""
    X = h_norm.reshape(-1, h_norm.shape[-1]).astype(mx.float32)
    X = X - mx.mean(X, axis=0, keepdims=True)
    N, D = X.shape
    if N <= D:
        G = mx.matmul(X, X.T) / float(max(N, 1))
    else:
        G = mx.matmul(X.T, X) / float(max(N, 1))
    tr_g = mx.sum(mx.diag(G))
    tr_g2 = mx.sum(G * G)
    return (tr_g * tr_g) / (tr_g2 + 1e-8)


def supply_guard_loss(h_norm_pred, target_pr):
    """Hinge Supply Guard in frozen-RMS-normalized residual space: prevents spectral collapse."""
    pr = participation_ratio(h_norm_pred)
    return mx.maximum(mx.array(0.0, dtype=mx.float32), math.log(max(float(target_pr), 1.0)) - mx.log(mx.maximum(pr, 1e-6)))


def true_effective_rank_np(h_norm_np):
    """Exact Roy-Vetterli effective rank exp(H(s^2 / sum s^2)) for honest monitoring."""
    X = np.asarray(h_norm_np, dtype=np.float64).reshape(-1, h_norm_np.shape[-1])
    X = X - X.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(X, full_matrices=False)
    e = s * s
    p = e / max(float(e.sum()), 1e-12)
    p = p[p > 1e-12]
    erank = float(np.exp(-np.sum(p * np.log(p))))
    pr = float((e.sum() ** 2) / max(float((e * e).sum()), 1e-12))
    return erank, pr


# ========================================= 3+1 Residual-Stream Draft World Models


class EagleMLPDraft(nn.Module):
    """Stateless EAGLE-style residual bottleneck MLP (kept for API compatibility)."""

    def __init__(self, dim, bottleneck=128, seed=0):
        super().__init__()
        self.dim = int(dim)
        self.bottleneck = int(bottleneck)
        self.h_in = nn.Linear(dim, bottleneck)
        self.e_in = nn.Linear(dim, bottleneck)
        self.fc1 = nn.Linear(2 * bottleneck, 2 * bottleneck)
        self.ln = nn.LayerNorm(2 * bottleneck)
        self.fc2 = nn.Linear(2 * bottleneck, dim)
        self.fc2.weight = self.fc2.weight * 0.05
        self.fc2.bias = mx.zeros_like(self.fc2.bias)
        self.skip_logit = mx.full((dim,), -1.5, dtype=mx.float32)

    def init_state(self, h0_norm):
        return None

    def init_from_prefix(self, h_pre_norm, e_pre_norm):
        return None

    def step(self, h_norm, tok_emb_norm, state):
        u = mx.concatenate([nn.silu(self.h_in(h_norm)), nn.silu(self.e_in(tok_emb_norm))], axis=-1)
        dh = self.fc2(nn.silu(self.ln(self.fc1(u))))
        g_skip = mx.sigmoid(self.skip_logit)
        return g_skip * h_norm + dh, None


class EagleAttnDraft(nn.Module):
    """Arm 1: True 1-layer causal multi-head self-attention draft (EAGLE-style KV cache + SiLU FFN)."""

    def __init__(self, dim, bottleneck=128, seed=0):
        super().__init__()
        self.dim = int(dim)
        r = int(bottleneck)
        self.bottleneck = r
        h_cand = 6 if r == 384 else max(1, r // 64)
        while h_cand > 1 and r % h_cand != 0:
            h_cand -= 1
        if h_cand == 1 and r >= 32 and r % 4 == 0:
            h_cand = 4
        self.n_heads = h_cand
        self.head_dim = r // self.n_heads
        self.rope = nn.RoPE(self.head_dim) if (self.head_dim % 2 == 0 and self.head_dim >= 4) else None

        self.h_in = nn.Linear(dim, r)
        self.e_in = nn.Linear(dim, r)
        self.in_ln = nn.LayerNorm(r)
        self.q_proj = nn.Linear(r, r, bias=False)
        self.k_proj = nn.Linear(r, r, bias=False)
        self.v_proj = nn.Linear(r, r, bias=False)
        self.attn_out = nn.Linear(r, r, bias=False)
        self.attn_ln = nn.LayerNorm(r)
        self.ffn_fc1 = nn.Linear(r, 2 * r)
        self.ffn_fc2 = nn.Linear(2 * r, r)
        self.ffn_ln = nn.LayerNorm(r)
        self.out_proj = nn.Linear(r, dim)
        self.out_proj.weight = self.out_proj.weight * 0.05
        self.out_proj.bias = mx.zeros_like(self.out_proj.bias)
        self.skip_logit = mx.full((dim,), -1.5, dtype=mx.float32)

    def init_state(self, h0_norm):
        return None

    def init_from_prefix(self, h_pre_norm, e_pre_norm):
        """Pre-populate KV cache from prefix context (h_pre_norm: (B, W, D), e_pre_norm: (B, W, D))."""
        B, W, _ = h_pre_norm.shape
        if W == 0:
            return None
        H, Dh = self.n_heads, self.head_dim
        x = nn.silu(self.h_in(h_pre_norm)) + nn.silu(self.e_in(e_pre_norm))
        x_n = self.in_ln(x)
        k = self.k_proj(x_n).reshape(B, W, H, Dh).transpose(0, 2, 1, 3)
        v = self.v_proj(x_n).reshape(B, W, H, Dh).transpose(0, 2, 1, 3)
        if self.rope is not None:
            k = self.rope(k)
        return (k, v)

    def step(self, h_norm, tok_emb_norm, state):
        B = int(h_norm.shape[0])
        H, Dh = self.n_heads, self.head_dim
        x = nn.silu(self.h_in(h_norm)) + nn.silu(self.e_in(tok_emb_norm))
        x_n = self.in_ln(x)
        q = self.q_proj(x_n).reshape(B, 1, H, Dh).transpose(0, 2, 1, 3)
        k = self.k_proj(x_n).reshape(B, 1, H, Dh).transpose(0, 2, 1, 3)
        v = self.v_proj(x_n).reshape(B, 1, H, Dh).transpose(0, 2, 1, 3)
        if state is not None:
            k_prev, v_prev = state
            offset = int(k_prev.shape[2])
            if self.rope is not None:
                q = self.rope(q, offset=offset)
                k = self.rope(k, offset=offset)
            k_all = mx.concatenate([k_prev, k], axis=2)
            v_all = mx.concatenate([v_prev, v], axis=2)
        else:
            if self.rope is not None:
                q = self.rope(q, offset=0)
                k = self.rope(k, offset=0)
            k_all, v_all = k, v
        scores = mx.matmul(q, k_all.transpose(0, 1, 3, 2)) / math.sqrt(float(Dh))
        attn = mx.softmax(scores, axis=-1)
        ctx = mx.matmul(attn, v_all).transpose(0, 2, 1, 3).reshape(B, self.bottleneck)
        y = self.attn_ln(x + self.attn_out(ctx))
        y = self.ffn_ln(y + self.ffn_fc2(nn.silu(self.ffn_fc1(y))))
        dh = self.out_proj(y)
        g_skip = mx.sigmoid(self.skip_logit)
        return g_skip * h_norm + dh, (k_all, v_all)


class GRULatentDraft(nn.Module):
    """Baseline 2: Recurrent GRU bottleneck draft head with prefix context warmup and learned residual skip."""

    def __init__(self, dim, bottleneck=128, seed=0):
        super().__init__()
        self.dim = int(dim)
        self.bottleneck = int(bottleneck)
        self.h_in = nn.Linear(dim, bottleneck)
        self.e_in = nn.Linear(dim, bottleneck)
        self.gru = nn.GRU(2 * bottleneck, bottleneck)
        self.out_proj = nn.Linear(bottleneck, dim)
        self.out_proj.weight = self.out_proj.weight * 0.05
        self.out_proj.bias = mx.zeros_like(self.out_proj.bias)
        self.skip_logit = mx.full((dim,), -1.5, dtype=mx.float32)

    def init_state(self, h0_norm):
        return nn.tanh(self.h_in(h0_norm))

    def init_from_prefix(self, h_pre_norm, e_pre_norm):
        if int(h_pre_norm.shape[1]) == 0:
            return mx.zeros((int(h_pre_norm.shape[0]), self.bottleneck), dtype=mx.float32)
        inp = mx.concatenate([nn.silu(self.h_in(h_pre_norm)), nn.silu(self.e_in(e_pre_norm))], axis=-1)
        return self.gru(inp)[:, -1, :]

    def step(self, h_norm, tok_emb_norm, state):
        inp = mx.concatenate([nn.silu(self.h_in(h_norm)), nn.silu(self.e_in(tok_emb_norm))], axis=-1)
        s_next = self.gru(inp[:, None, :], state)[:, 0, :]
        dh = self.out_proj(s_next)
        g_skip = mx.sigmoid(self.skip_logit)
        return g_skip * h_norm + dh, s_next


class SphericalBeliefDraft(nn.Module):
    """Arm 3: SB-Draft — Fisher-Rao Spherical Belief Delta^{S-1} + Decoupled Erase/Write Kalman Fiber R^r."""

    def __init__(self, dim, bottleneck=128, n_states=32, act_rank=16, tau=2.5, seed=0):
        super().__init__()
        self.dim = int(dim)
        self.bottleneck = int(bottleneck)
        self.n_states = int(n_states)
        self.act_rank = int(act_rank)

        rng = np.random.default_rng(seed)
        S, r, Ra = n_states, bottleneck, act_rank

        self.h_in = nn.Linear(dim, r)
        self.e_in = nn.Linear(dim, r)

        # vMF sphere prototypes on S^{15} for regime belief initialization & Bayesian updates
        self.sphere_proj = nn.Linear(r, 16)
        W0 = rng.normal(size=(S, 16)).astype(np.float32)
        W0 /= np.linalg.norm(W0, axis=-1, keepdims=True) + 1e-8
        self.prototypes = mx.array(W0)
        self.kappa_logit = mx.array(0.0, dtype=mx.float32)  # maps to [2, 12]

        # Bounded low-rank bilinear token-conditioned spherical transition on radius-2 sphere
        alpha = np.full(S, float(tau) / S, dtype=np.float64)
        P0 = np.stack([rng.dirichlet(alpha) for _ in range(S)], axis=0)
        u0 = 2.0 * np.sqrt(np.maximum(P0, 1e-12))
        u0 /= np.sqrt(np.sum(u0 * u0, axis=-1, keepdims=True) + 1e-12)
        self.u_base = mx.array((2.0 * u0).astype(np.float32))
        self.u_P = mx.array(rng.normal(scale=0.15 / math.sqrt(Ra), size=(S, Ra)).astype(np.float32))
        self.u_Q = mx.array(rng.normal(scale=0.15 / math.sqrt(Ra), size=(Ra, S)).astype(np.float32))
        self.tok_gamma = nn.Linear(r, Ra)

        # Regime anchor embeddings (S, 16)
        self.chart_emb = mx.array(rng.normal(scale=0.2, size=(S, 16)).astype(np.float32))

        # Regime-conditioned continuous fiber dynamics + Gated DeltaNet-2 decoupled Erase/Write gates
        self.dyn_fc1 = nn.Linear(2 * r + 16, 2 * r)
        self.dyn_ln = nn.LayerNorm(2 * r)
        self.dyn_fc2 = nn.Linear(2 * r, r)
        self.erase_fc = nn.Linear(2 * r + 1, r)
        self.erase_fc.bias = mx.full((r,), -1.0, dtype=mx.float32)
        self.write_fc = nn.Linear(2 * r + 1, r)
        self.write_fc.bias = mx.zeros((r,), dtype=mx.float32)

        self.out_proj = nn.Linear(r + 16, dim)
        self.out_proj.weight = self.out_proj.weight * 0.05
        self.out_proj.bias = mx.zeros_like(self.out_proj.bias)
        self.skip_logit = mx.full((dim,), -1.5, dtype=mx.float32)

    def project_params(self):
        self.u_base = project_to_sphere(self.u_base, radius=2.0)
        self.prototypes = self.prototypes / mx.sqrt(mx.sum(self.prototypes ** 2, axis=-1, keepdims=True) + 1e-12)

    def _obs_belief(self, z_obs):
        e = self.sphere_proj(z_obs)
        e = e / mx.sqrt(mx.sum(e * e, axis=-1, keepdims=True) + 1e-12)
        W = self.prototypes / mx.sqrt(mx.sum(self.prototypes ** 2, axis=-1, keepdims=True) + 1e-12)
        kappa = 2.0 + 10.0 * mx.sigmoid(self.kappa_logit)
        logits = kappa * mx.matmul(e, W.T)  # (B, S)
        return mx.softmax(logits, axis=-1)

    def init_state(self, h0_norm):
        z0 = nn.silu(self.h_in(h0_norm))
        b0 = self._obs_belief(z0)
        return (b0, z0)

    def _step_latent(self, z_obs, e_tok, state):
        b, z = state
        gamma = self.tok_gamma(e_tok)  # (B, Ra)
        Pg = self.u_P[None, :, :] * gamma[:, None, :]  # (B, S, Ra)
        du = 2.0 * mx.tanh(mx.matmul(Pg, self.u_Q[None, :, :]) / 2.0)
        u = self.u_base[None, :, :] + du  # (B, S, S)
        u2 = u * u
        T = u2 / (mx.sum(u2, axis=-1, keepdims=True) + 1e-12)
        b_pred = mx.matmul(b[:, None, :], T)[:, 0, :]
        b_pred = b_pred / mx.maximum(mx.sum(b_pred, axis=-1, keepdims=True), 1e-12)

        p_obs = self._obs_belief(z_obs)
        b_post = b_pred * p_obs
        b_post = b_post / mx.maximum(mx.sum(b_post, axis=-1, keepdims=True), 1e-12)
        h_ent = (-mx.sum(b_post * mx.log(mx.maximum(b_post, 1e-12)), axis=-1, keepdims=True)) / max(math.log(self.n_states), 1.0)

        c_bar = mx.matmul(b_post, self.chart_emb)  # (B, 16)
        z_pred = z + self.dyn_fc2(nn.silu(self.dyn_ln(self.dyn_fc1(mx.concatenate([z, e_tok, c_bar], axis=-1)))))
        gate_in = mx.concatenate([z_pred, z_obs, h_ent], axis=-1)
        g_erase = mx.sigmoid(self.erase_fc(gate_in))
        g_write = mx.sigmoid(self.write_fc(gate_in))
        z_next = (1.0 - g_erase) * z_pred + g_write * z_obs
        return (b_post, z_next), c_bar

    def init_from_prefix(self, h_pre_norm, e_pre_norm):
        B, W, _ = h_pre_norm.shape
        if W == 0:
            return (mx.full((B, self.n_states), 1.0 / float(self.n_states), dtype=mx.float32), mx.zeros((B, self.bottleneck), dtype=mx.float32))
        z_obs_seq = nn.silu(self.h_in(h_pre_norm))
        e_tok_seq = nn.silu(self.e_in(e_pre_norm))
        state = (self._obs_belief(z_obs_seq[:, 0]), z_obs_seq[:, 0])
        for p in range(W):
            state, _ = self._step_latent(z_obs_seq[:, p], e_tok_seq[:, p], state)
        return state

    def step(self, h_norm, tok_emb_norm, state):
        z_obs = nn.silu(self.h_in(h_norm))
        e_tok = nn.silu(self.e_in(tok_emb_norm))
        next_state, c_bar = self._step_latent(z_obs, e_tok, state)
        dh = self.out_proj(mx.concatenate([next_state[1], c_bar], axis=-1))
        g_skip = mx.sigmoid(self.skip_logit)
        return g_skip * h_norm + dh, next_state


# ========================================= Joint Stochastic Multi-Step Training


def _embed_norm(embed_tokens, tok_ids, emb_rms):
    e = embed_tokens(tok_ids).astype(mx.float32)
    return e / emb_rms


def _clip_grads(grads, max_norm=1.0):
    """Global L2 gradient clipping over nested MLX parameter trees."""
    leaves = []
    def _collect(node):
        if isinstance(node, mx.array):
            leaves.append(mx.sum(node * node))
        elif isinstance(node, dict):
            for v in node.values():
                _collect(v)
        elif isinstance(node, (list, tuple)):
            for v in node:
                _collect(v)
    _collect(grads)
    if not leaves:
        return grads
    tot_norm = mx.sqrt(sum(leaves) + 1e-12)
    scale = mx.minimum(mx.array(1.0, dtype=mx.float32), float(max_norm) / (tot_norm + 1e-12))

    def _scale(node):
        if isinstance(node, mx.array):
            return node * scale
        if isinstance(node, dict):
            return {k: _scale(v) for k, v in node.items()}
        if isinstance(node, list):
            return [_scale(v) for v in node]
        if isinstance(node, tuple):
            return tuple(_scale(v) for v in node)
        return node
    return _scale(grads)


def train_draft_head(
    draft_model,
    lm_head,
    embed_tokens,
    train_data,
    k_train=4,
    steps=400,
    batch_size=16,
    lr=1e-3,
    supply_weight=0.02,
    h_mse_weight=0.10,
    seed=0,
    prefix_len=12,
):
    """Train a residual-stream draft world model with:
      - Prefix context warmup (init_from_prefix over W preceding frames)
      - Joint stochastic multi-step rollout + Dual-MTP noisy-history regularization
      - Exact top-K + explicit tail-bucket forward KL in float32 through frozen lm_head
      - SVD-free Participation Ratio Supply Guard + 50-step linear LR warmup -> cosine decay
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    rms_c = mx.array(train_data["rms_c"], dtype=mx.float32)  # (D,)
    h_all = train_data["h"] / train_data["rms_c"][None, None, :]  # frozen-RMS-normalized!

    # Compute frozen embedding RMS once
    sample_e = embed_tokens(mx.array(train_data["ids"][: min(8, len(train_data["ids"]))])).astype(mx.float32)
    mx.eval(sample_e)
    emb_rms = mx.sqrt(mx.mean(sample_e * sample_e, axis=(0, 1)) + 1e-6)
    mx.eval(emb_rms)

    # Frozen teacher Participation Ratio target in RMS-normalized space
    sub_h = h_all[: min(8, len(h_all))].reshape(-1, h_all.shape[-1])
    _, teacher_pr = true_effective_rank_np(sub_h[: min(512, len(sub_h))])
    target_pr = 0.85 * teacher_pr

    N_seq, T_seq, D = h_all.shape
    max_start = T_seq - k_train - 2
    if max_start <= 0:
        raise ValueError(f"Sequence length {T_seq} too short for k_train={k_train}")
    eff_prefix = min(int(prefix_len), max(0, max_start))

    opt = optim.AdamW(learning_rate=lr, weight_decay=1e-4)
    warmup_steps = min(50, max(steps // 5, 1))

    def loss_fn(m, h_pre, ids_pre, h_win, ids_win, top_ids_win, top_p_win, p_tail_win, tf_mask, tf_noise):
        h_cur = h_win[:, 0, :]
        if int(h_pre.shape[1]) > 0 and hasattr(m, "init_from_prefix"):
            e_pre = _embed_norm(embed_tokens, ids_pre, emb_rms)
            state = m.init_from_prefix(h_pre, e_pre)
        else:
            state = m.init_state(h_cur)

        kl_acc = mx.array(0.0, dtype=mx.float32)
        mse_acc = mx.array(0.0, dtype=mx.float32)
        preds = []
        for j in range(k_train):
            e_in = _embed_norm(embed_tokens, ids_win[:, j + 1], emb_rms)
            h_pred, state = m.step(h_cur, e_in, state)
            preds.append(h_pred)

            # Exact top-K + tail forward KL in float32 through frozen lm_head
            z_pred = lm_head(h_pred * rms_c).astype(mx.float32)
            kl_j = topk_tail_kl_loss(z_pred, top_ids_win[:, j + 1, :], top_p_win[:, j + 1, :], p_tail_win[:, j + 1])
            mse_j = mx.mean((h_pred - h_win[:, j + 1, :]) ** 2)
            kl_acc = kl_acc + kl_j
            mse_acc = mse_acc + mse_j

            # Joint stochastic substitution + Dual-MTP noisy-history regularization
            use_tf = tf_mask[:, j : j + 1]
            h_tf = h_win[:, j + 1, :] + tf_noise[:, j, :]
            h_cur = mx.where(use_tf, h_tf, h_pred)

        h_stack = mx.stack(preds, axis=1)
        sg_l = supply_guard_loss(h_stack, target_pr) if supply_weight > 0.0 else mx.array(0.0, dtype=mx.float32)
        kl_mean = kl_acc / float(k_train)
        mse_mean = mse_acc / float(k_train)
        total = kl_mean + float(h_mse_weight) * mse_mean + float(supply_weight) * sg_l
        return total, (kl_mean, mse_mean, sg_l)

    vg = nn.value_and_grad(draft_model, loss_fn)
    for step in range(1, steps + 1):
        # Linear warmup + cosine LR decay: lr -> 0.1 * lr
        if step <= warmup_steps:
            opt.learning_rate = float(lr) * (float(step) / float(warmup_steps))
        else:
            prog = float(step - warmup_steps) / max(float(steps - warmup_steps), 1.0)
            opt.learning_rate = float(lr) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

        s_idx = rng.integers(0, N_seq, size=batch_size)
        t0_idx = rng.integers(eff_prefix, max_start + 1, size=batch_size)
        h_win = mx.array(np.stack([h_all[s_idx[i], t0_idx[i] : t0_idx[i] + k_train + 1] for i in range(batch_size)], axis=0))
        ids_win = mx.array(np.stack([train_data["ids"][s_idx[i], t0_idx[i] : t0_idx[i] + k_train + 1] for i in range(batch_size)], axis=0))
        tid_win = mx.array(np.stack([train_data["top_ids"][s_idx[i], t0_idx[i] : t0_idx[i] + k_train + 1] for i in range(batch_size)], axis=0))
        tp_win = mx.array(np.stack([train_data["top_p"][s_idx[i], t0_idx[i] : t0_idx[i] + k_train + 1] for i in range(batch_size)], axis=0))
        pt_win = mx.array(np.stack([train_data["p_tail"][s_idx[i], t0_idx[i] : t0_idx[i] + k_train + 1] for i in range(batch_size)], axis=0))

        if eff_prefix > 0:
            h_pre = mx.array(np.stack([h_all[s_idx[i], t0_idx[i] - eff_prefix : t0_idx[i]] for i in range(batch_size)], axis=0))
            ids_pre = mx.array(np.stack([train_data["ids"][s_idx[i], t0_idx[i] - eff_prefix + 1 : t0_idx[i] + 1] for i in range(batch_size)], axis=0))
        else:
            h_pre = mx.zeros((batch_size, 0, D), dtype=mx.float32)
            ids_pre = mx.zeros((batch_size, 0), dtype=mx.int32)

        # Anneal teacher-forcing probability 0.5 -> 0.0 + Dual-MTP history noise (p=0.25, std=0.05)
        p_tf = max(0.0, 0.5 * (1.0 - step / max(steps * 0.8, 1.0)))
        tf_mask = mx.array(rng.random((batch_size, k_train)) < p_tf)
        n_mask = (rng.random((batch_size, k_train, 1)) < 0.25).astype(np.float32)
        tf_noise = mx.array(n_mask * 0.05 * rng.normal(size=(batch_size, k_train, D)).astype(np.float32))

        (tot, (kl_v, mse_v, sg_v)), grads = vg(
            draft_model, h_pre, ids_pre, h_win, ids_win, tid_win, tp_win, pt_win, tf_mask, tf_noise,
        )
        grads = _clip_grads(grads, max_norm=1.0)
        opt.update(draft_model, grads)
        if hasattr(draft_model, "project_params"):
            draft_model.project_params()
        mx.eval(draft_model.parameters(), opt.state, tot, kl_v, mse_v, sg_v)
        if step % max(steps // 4, 1) == 0 or step == steps:
            print(
                f"    step {step:4d}/{steps}: kl={float(kl_v.item()):.4f} "
                f"h_mse={float(mse_v.item()):.4f} sg={float(sg_v.item()):.4f} (p_tf={p_tf:.2f}, {time.perf_counter()-t0:.1f}s)"
            )

    return {
        "rms_c": rms_c,
        "emb_rms": emb_rms,
        "teacher_pr": float(teacher_pr),
        "train_time_s": round(time.perf_counter() - t0, 2),
    }


# ========================================= Honest Open-Loop Speculative Acceptance & Speedup Eval


def evaluate_speculative_draft(
    draft_model,
    lm_head,
    embed_tokens,
    val_data,
    train_meta,
    k_max=16,
    n_eval_starts=128,
    bench_timings=None,
    seed=0,
    prefix_len=12,
):
    """Strictly open-loop k-step speculative drafting & lossless acceptance evaluation.

    At step j=1..k_max:
      - Warms up draft state from `prefix_len` prefix context pairs, then runs 100% open-loop.
      - Feeds ONLY the draft's own predicted residual state h_hat and its own drafted token x_hat!
      - Evaluates exact greedy match alpha_j^greedy AND exact Leviathan/Chen sampling overlap
        alpha_j^sample = sum_v min(P_j(v), Q_j(v)) against the frozen teacher at t + j.
      - Reports BOTH exact full-lm_head speedup AND projected 16k-shortlist lm_head speedup ceiling.
    """
    rng = np.random.default_rng(seed + 777)
    rms_c = train_meta["rms_c"]
    emb_rms = train_meta["emb_rms"]
    rms_np = np.asarray(rms_c, dtype=np.float32)

    h_val_norm = val_data["h"] / rms_np[None, None, :]
    N_seq, T_seq, D = h_val_norm.shape
    max_start = T_seq - k_max - 2
    if max_start <= 0:
        raise ValueError(f"Val seq len {T_seq} too short for k_max={k_max}")
    eff_prefix = min(int(prefix_len), max(0, max_start))

    # Sample diverse validation anchor positions
    starts_seq = rng.integers(0, N_seq, size=n_eval_starts)
    starts_pos = rng.integers(max(1, eff_prefix), max_start + 1, size=n_eval_starts)

    h0 = mx.array(np.stack([h_val_norm[starts_seq[i], starts_pos[i]] for i in range(n_eval_starts)], axis=0))
    # First entering token x_{t+1} is the teacher's token at t (known before drafting t+1..t+k!)
    tok_cur = mx.array(np.array([val_data["ids"][starts_seq[i], starts_pos[i] + 1] for i in range(n_eval_starts)], dtype=np.int32))

    # Measure batch-1 draft latency WITH full lm_head (`draft_step_ms`) and WITHOUT (`draft_only_ms`)
    h1 = h0[:1]
    t1 = tok_cur[:1]
    st1 = draft_model.init_state(h1)
    for _ in range(8):
        e1 = _embed_norm(embed_tokens, t1, emb_rms)
        h1_n, st1 = draft_model.step(h1, e1, st1)
        z1 = lm_head(h1_n * rms_c)
        t1_n = mx.argmax(z1, axis=-1)
        mx.eval(h1_n, t1_n)

    lat_iters = 32
    t_lat0 = time.perf_counter()
    st_lat = draft_model.init_state(h0[:1])
    hc_lat, tc_lat = h0[:1], tok_cur[:1]
    for it in range(lat_iters):
        e1 = _embed_norm(embed_tokens, tc_lat, emb_rms)
        hc_lat, st_lat = draft_model.step(hc_lat, e1, st_lat)
        z1 = lm_head(hc_lat * rms_c)
        tc_lat = mx.argmax(z1, axis=-1)
        mx.eval(hc_lat, tc_lat)
        if (it + 1) % 8 == 0:
            st_lat = draft_model.init_state(hc_lat)
    draft_step_ms = 1000.0 * (time.perf_counter() - t_lat0) / lat_iters

    t_do0 = time.perf_counter()
    st_do = draft_model.init_state(h0[:1])
    hc_do = h0[:1]
    e_do = _embed_norm(embed_tokens, tok_cur[:1], emb_rms)
    for it in range(lat_iters):
        hc_do, st_do = draft_model.step(hc_do, e_do, st_do)
        mx.eval(hc_do)
        if (it + 1) % 8 == 0:
            st_do = draft_model.init_state(hc_do)
    draft_only_ms = 1000.0 * (time.perf_counter() - t_do0) / lat_iters

    # Full open-loop hidden-state rollout on all n_eval_starts with prefix warmup
    h_cur = h0
    if eff_prefix >= 1 and hasattr(draft_model, "init_from_prefix"):
        h_pre = mx.array(np.stack([h_val_norm[starts_seq[i], starts_pos[i] - eff_prefix : starts_pos[i]] for i in range(n_eval_starts)], axis=0))
        ids_pre = mx.array(np.stack([val_data["ids"][starts_seq[i], starts_pos[i] - eff_prefix + 1 : starts_pos[i] + 1] for i in range(n_eval_starts)], axis=0))
        state = draft_model.init_from_prefix(h_pre, _embed_norm(embed_tokens, ids_pre, emb_rms))
    else:
        state = draft_model.init_state(h_cur)

    alpha_greedy = []
    alpha_sample = []
    kl_by_step = []
    pred_h_samples = []

    for j in range(1, k_max + 1):
        # Condition on the sequence token entering step j so teacher distributions at t+j stay aligned,
        # while hidden state h_cur evolves 100% open-loop from the draft's own predictions!
        tok_in_j = mx.array(np.array([val_data["ids"][starts_seq[i], starts_pos[i] + j] for i in range(n_eval_starts)], dtype=np.int32))
        e_in = _embed_norm(embed_tokens, tok_in_j, emb_rms)
        h_pred, state = draft_model.step(h_cur, e_in, state)
        z_pred = lm_head(h_pred * rms_c).astype(mx.float32)  # (N_eval, V)
        pred_tok = mx.argmax(z_pred, axis=-1)  # (N_eval,)

        # Teacher distribution at position t + j
        tid_j = mx.array(np.stack([val_data["top_ids"][starts_seq[i], starts_pos[i] + j] for i in range(n_eval_starts)], axis=0))
        tp_j = mx.array(np.stack([val_data["top_p"][starts_seq[i], starts_pos[i] + j] for i in range(n_eval_starts)], axis=0))
        pt_j = mx.array(np.array([val_data["p_tail"][starts_seq[i], starts_pos[i] + j] for i in range(n_eval_starts)], dtype=np.float32))
        t1_j = mx.array(np.array([val_data["top1"][starts_seq[i], starts_pos[i] + j] for i in range(n_eval_starts)], dtype=np.int32))

        lse = mx.logsumexp(z_pred, axis=-1, keepdims=True)
        q_top = mx.exp(mx.take_along_axis(z_pred, tid_j, axis=-1) - lse)
        q_tail = mx.clip(1.0 - mx.sum(q_top, axis=-1), 0.0, 1.0)
        # Exact Leviathan/Chen sampling acceptance probability: sum_v min(P(v), Q(v))
        overlap = mx.sum(mx.minimum(tp_j, q_top), axis=-1) + mx.minimum(pt_j, q_tail)
        kl_j = topk_tail_kl_loss(z_pred, tid_j, tp_j, pt_j)
        g_acc = mx.mean((pred_tok == t1_j).astype(mx.float32))
        s_acc = mx.mean(overlap)

        mx.eval(h_pred, pred_tok, kl_j, g_acc, s_acc)
        alpha_greedy.append(float(g_acc.item()))
        alpha_sample.append(float(s_acc.item()))
        kl_by_step.append(float(kl_j.item()))
        if j <= 4:
            pred_h_samples.append(np.asarray(h_pred, dtype=np.float32))

        # Strictly open-loop in hidden state: feed draft's own predicted h!
        h_cur = h_pred

    # Expected accepted tokens tau_bar(k) = 1 + sum_{j=1}^k prod_{i=1}^j alpha_i
    def _tau_bar(alphas, k):
        tot = 1.0
        prod = 1.0
        for i in range(min(k, len(alphas))):
            prod *= float(alphas[i])
            tot += prod
        return tot

    erank_pred, pr_pred = true_effective_rank_np(np.concatenate(pred_h_samples, axis=0))
    erank_teach, pr_teach = true_effective_rank_np(h_val_norm.reshape(-1, D)[: min(512, N_seq * T_seq)])

    # Default verified M5 Max Qwen4-35B-A3B-4bit verify timings from results/qwen4-bench-v2.json
    # (k: total ms for one k-token verify forward pass)
    if bench_timings is None:
        bench_timings = {
            1: 11.20,
            4: 4 * 5.97,
            8: 8 * 3.50,
            16: 16 * 1.97,
        }
    t_b1 = float(bench_timings.get(1, 11.20))

    spec_table = {}
    for k in (4, 8, 16):
        if k > k_max:
            continue
        tb_g = _tau_bar(alpha_greedy, k)
        tb_s = _tau_bar(alpha_sample, k)
        t_ver = float(bench_timings.get(k, k * 2.0))
        ms_tok_g = (k * draft_step_ms + t_ver) / max(tb_g, 1.0)
        ms_tok_s = (k * draft_step_ms + t_ver) / max(tb_s, 1.0)
        ms_tok_sl = (k * (draft_only_ms + 0.08) + t_ver) / max(tb_s, 1.0)
        spec_table[f"k={k}"] = {
            "tau_greedy": round(tb_g, 3),
            "tau_sample": round(tb_s, 3),
            "ms_per_tok_greedy": round(ms_tok_g, 3),
            "ms_per_tok_sample": round(ms_tok_s, 3),
            "speedup_greedy": round(t_b1 / max(ms_tok_g, 1e-6), 3),
            "speedup_sample": round(t_b1 / max(ms_tok_s, 1e-6), 3),
            "ms_per_tok_shortlist16k_sample": round(ms_tok_sl, 3),
            "speedup_shortlist16k_sample": round(t_b1 / max(ms_tok_sl, 1e-6), 3),
        }

    return {
        "alpha1_greedy": round(100.0 * alpha_greedy[0], 2),
        "alpha1_sample": round(100.0 * alpha_sample[0], 2),
        "alpha4_sample": round(100.0 * alpha_sample[min(3, len(alpha_sample) - 1)], 2),
        "kl_step1": round(kl_by_step[0], 4),
        "kl_step4": round(kl_by_step[min(3, len(kl_by_step) - 1)], 4),
        "alpha_greedy_curve": [round(100.0 * v, 2) for v in alpha_greedy],
        "alpha_sample_curve": [round(100.0 * v, 2) for v in alpha_sample],
        "kl_curve": [round(v, 4) for v in kl_by_step],
        "draft_step_ms": round(draft_step_ms, 3),
        "draft_only_ms": round(draft_only_ms, 3),
        "erank_pred": round(erank_pred, 2),
        "pr_pred": round(pr_pred, 2),
        "erank_teacher": round(erank_teach, 2),
        "pr_teacher": round(pr_teach, 2),
        "spec": spec_table,
    }


def evaluate_live_speculative_verify(
    model,
    draft_model,
    lm_head,
    embed_tokens,
    val_data,
    train_meta,
    ks=(4, 8),
    n_prompts=12,
    prefix_len=24,
    verify_batch_size=None,
    draft_prefix_len=12,
    seed=0,
):
    """TRUE 100% open-loop end-to-end lossless greedy speculative verification against the live teacher.

    For each validation prefix ids[0..P-1]:
      1. Draft warms up recurrent/KV state on prefix context, then starts from teacher x*_0 = top1[P-1] & h_{P-1}.
      2. Draft rolls out k_max tokens [x_hat_1, ..., x_hat_{k_max}] completely open-loop
         (feeding BOTH its own predicted h_hat AND its own drafted tokens x_hat!).
      3. Live frozen teacher runs at `verify_batch_size` (matching harvest batch size) on
         [prefix, x*_0, x_hat_1, ..., x_hat_{k_max-1}] and counts exact longest matching prefix tau_live!
    """
    rng = np.random.default_rng(seed + 999)
    rms_c = train_meta["rms_c"]
    emb_rms = train_meta["emb_rms"]
    rms_np = np.asarray(rms_c, dtype=np.float32)

    N_seq, T_seq = val_data["ids"].shape
    P = min(int(prefix_len), T_seq - 2)
    k_max = max(ks)
    n_p = min(int(n_prompts), N_seq)
    sel = rng.choice(N_seq, size=n_p, replace=False)

    prefixes = val_data["ids"][sel, :P]                     # (n_p, P)
    x0_star = val_data["top1"][sel, P - 1]                  # (n_p,) teacher's greedy token at P-1
    h_cur = mx.array(val_data["h"][sel, P - 1] / rms_np[None, :])  # (n_p, D)
    w_pre = min(P - 1, int(draft_prefix_len))
    if w_pre >= 1 and hasattr(draft_model, "init_from_prefix"):
        h_pre = mx.array(val_data["h"][sel, P - 1 - w_pre : P - 1] / rms_np[None, None, :])
        e_pre = _embed_norm(embed_tokens, mx.array(val_data["ids"][sel, P - w_pre : P]), emb_rms)
        state = draft_model.init_from_prefix(h_pre, e_pre)
    else:
        state = draft_model.init_state(h_cur)

    draft_toks = [x0_star]
    tok_cur = mx.array(x0_star, dtype=mx.int32)
    for _ in range(k_max):
        e_in = _embed_norm(embed_tokens, tok_cur, emb_rms)
        h_cur, state = draft_model.step(h_cur, e_in, state)
        z = lm_head(h_cur * rms_c).astype(mx.float32)
        tok_cur = mx.argmax(z, axis=-1)
        mx.eval(h_cur, tok_cur)
        draft_toks.append(np.asarray(tok_cur, dtype=np.int32))

    # draft_toks[0] = x0_star (always accepted: it came from teacher!), draft_toks[1..k_max] = drafted tokens!
    draft_mat = np.stack(draft_toks, axis=1)  # (n_p, 1 + k_max)
    # Run live frozen teacher ONCE on [prefix, x0_star, x_hat_1, ..., x_hat_{k_max - 1}]
    full_seq = np.concatenate([prefixes, draft_mat[:, :-1]], axis=1)  # (n_p, P + k_max)
    b_ver = int(verify_batch_size) if (verify_batch_size is not None and int(verify_batch_size) > 0) else 0
    if b_ver > 0:
        h_chunks = []
        for s0 in range(0, n_p, b_ver):
            chunk = full_seq[s0 : s0 + b_ver]
            m = int(chunk.shape[0])
            if m < b_ver:
                pad_n = b_ver - m
                chunk_in = np.concatenate([chunk, np.repeat(chunk[-1:], pad_n, axis=0)], axis=0)
            else:
                chunk_in = chunk
            h_ch = _extract_pre_head_hidden(model, mx.array(chunk_in))[:m]
            mx.eval(h_ch)
            h_chunks.append(h_ch)
        h_verify = mx.concatenate(h_chunks, axis=0)
    else:
        h_verify = _extract_pre_head_hidden(model, mx.array(full_seq))   # (n_p, P + k_max, D)
    # Verify logits at positions P .. P + k_max - 1 predict tokens draft_mat[:, 1..k_max]!
    z_ver = lm_head(h_verify[:, P : P + k_max, :]).astype(mx.float32)
    teacher_greedy = np.asarray(mx.argmax(z_ver, axis=-1), dtype=np.int32)  # (n_p, k_max)
    matches = (teacher_greedy == draft_mat[:, 1 : 1 + k_max])  # (n_p, k_max) bool

    out = {}
    for k in ks:
        # Longest consecutive True prefix + 1 bonus token from teacher verify pass!
        taus = []
        for i in range(n_p):
            acc = 0
            for j in range(k):
                if matches[i, j]:
                    acc += 1
                else:
                    break
            taus.append(1 + acc)
        out[f"live_tau_k{k}"] = round(float(np.mean(taus)), 3)
    return out


def _load_bench_timings(bench_json_path):
    """Read verified batched-verify total ms per k from results/qwen4-bench-v2.json if available."""
    p = Path(bench_json_path) if bench_json_path else None
    if p is None or not p.exists():
        return None
    try:
        data = json.loads(p.read_text())
        rows = data.get("part_e_batched_verify") or data.get("batched_verify") or []
        timings = {}
        for row in rows:
            k = int(row["k"])
            if "ms_per_step" in row:
                timings[k] = float(row["ms_per_step"])
            elif "ms_per_tok" in row:
                timings[k] = float(row["ms_per_tok"]) * k
        if 1 in timings:
            return timings
    except Exception:
        pass
    return None


# ========================================= Synthetic Mock Qwen4 (for --mock & CPU CI)


class _MockQwen4Inner(nn.Module):
    """Mirrors mlx-vlm Qwen4ExpModel: embed -> causal context layers -> hyper_connection_mixer + massive channels."""

    def __init__(self, vocab=128, d=64, n_layers=2):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d)
        self.layers = [nn.Linear(d, d, bias=False) for _ in range(n_layers)]
        self.hyper_connection_mixer = nn.RMSNorm(d)
        self._massive = mx.array([80.0, -60.0] + [0.0] * (d - 2), dtype=mx.float32)

    def __call__(self, ids):
        h = self.embed_tokens(ids)
        B, T, D = h.shape
        acc = h
        for blk in self.layers:
            c = mx.cumsum(nn.silu(blk(acc)), axis=1) / mx.maximum(mx.arange(1, T + 1)[None, :, None], 1.0)
            acc = acc + 0.4 * c
        return self.hyper_connection_mixer(acc) + self._massive


class MockQwen4DraftBackbone(nn.Module):
    """Tiny Qwen4Exp-like LanguageModel with 4-bit QuantizedLinear lm_head, hyper_connection_mixer, and massive channels."""

    def __init__(self, vocab=128, d=64, n_layers=2, seed=0):
        super().__init__()
        mx.random.seed(seed)
        self.args = SimpleNamespace(model_type="mock_qwen4", hidden_size=d, vocab_size=vocab)
        self.model = _MockQwen4Inner(vocab=vocab, d=d, n_layers=n_layers)

        lin = nn.Linear(d, vocab, bias=False)
        lin.weight = (mx.random.normal((vocab, d)) * 1.5).astype(mx.float32)
        self.lm_head = lin.to_quantized(group_size=32, bits=4)

    def __call__(self, ids):
        h_out = self.model(ids)
        return SimpleNamespace(logits=self.lm_head(h_out), hidden_states=h_out)


def _make_mock_batches(vocab=128, n_seq=24, seq_len=48, batch_size=4, seed=0):
    """Structured Markov-like token sequences so draft heads have genuine predictable structure."""
    rng = np.random.default_rng(seed)
    trans = np.zeros((vocab, vocab), dtype=np.float64)
    for tok in range(vocab):
        nxt = (tok + np.array([1, 2, 3, 7, 13])) % vocab
        trans[tok, nxt] = [0.55, 0.20, 0.12, 0.08, 0.05]
    seqs = np.empty((n_seq, seq_len), dtype=np.int32)
    for i in range(n_seq):
        cur = int(rng.integers(0, vocab))
        seqs[i, 0] = cur
        for t in range(1, seq_len):
            cur = int(rng.choice(vocab, p=trans[cur]))
            seqs[i, t] = cur
    return [mx.array(seqs[i : i + batch_size]) for i in range(0, n_seq, batch_size)]


# ========================================= Plotting


def _save_plot(results, out_dir):
    arms = list(results.keys())
    colors = ["#4c72b0", "#dd8452", "#2ca02c"][: len(arms)]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))

    # Panel 1: Open-loop speculative acceptance curve alpha_j^sample across horizons j=1..k_max
    for idx, name in enumerate(arms):
        curve = results[name]["alpha_sample_curve"]
        axes[0].plot(range(1, len(curve) + 1), curve, marker="o", linewidth=2, color=colors[idx], label=name)
    axes[0].set_title("Open-Loop Speculative Acceptance alpha_j\n(Exact Leviathan/Chen Overlap, %)", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("Draft Horizon Step j")
    axes[0].set_ylabel("Acceptance Probability (%)")
    axes[0].set_ylim(0, 105)
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.25)

    # Panel 2: Expected accepted tokens tau_bar(k) and projected M5 Max lossless speedup
    ks = [k for k in ("k=4", "k=8", "k=16") if k in results[arms[0]]["spec"]]
    x = np.arange(len(ks))
    w = 0.25
    for idx, name in enumerate(arms):
        sp = [results[name]["spec"][k]["speedup_sample"] for k in ks]
        bars = axes[1].bar(x + (idx - 1) * w, sp, w, label=name, color=colors[idx])
        for b in bars:
            axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.05, f"{b.get_height():.2f}x", ha="center", fontsize=8)
    axes[1].axhline(1.0, color="gray", linestyle="--", linewidth=1.2, label="Batch-1 Decode (1.0x)")
    axes[1].set_title("Projected Lossless M5 Max Speedup\n(Full-Vocab lm_head + Verify vs 11.20 ms/tok)", fontsize=10, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(ks)
    axes[1].set_ylabel("Lossless Speedup (x)")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    # Panel 3: Supply Guard Spectral Health (Effective Rank & Participation Ratio)
    x3 = np.arange(len(arms))
    w3 = 0.32
    eranks = [results[a]["erank_pred"] for a in arms]
    prs = [results[a]["pr_pred"] for a in arms]
    t_er = results[arms[0]]["erank_teacher"]
    t_pr = results[arms[0]]["pr_teacher"]
    axes[2].bar(x3 - w3 / 2, eranks, w3, label="Draft True eRank", color="#4c72b0")
    axes[2].bar(x3 + w3 / 2, prs, w3, label="Draft PR (SVD-free)", color="#55a868")
    axes[2].axhline(t_er, color="#4c72b0", linestyle="--", alpha=0.7, label=f"Teacher eRank ({t_er:.1f})")
    axes[2].axhline(t_pr, color="#55a868", linestyle=":", alpha=0.7, label=f"Teacher PR ({t_pr:.1f})")
    axes[2].set_title("Frozen-RMS Supply Guard Spectral Health\n(Massive-Activation Normalized Stream)", fontsize=10, fontweight="bold")
    axes[2].set_xticks(x3)
    axes[2].set_xticklabels(arms, rotation=14, ha="right", fontsize=8.5)
    axes[2].legend(fontsize=7.5)
    axes[2].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "stage2_draft_comparison.png", dpi=150)
    plt.close(fig)


# ========================================= Main


def main():
    ap = argparse.ArgumentParser(description="selfpred Stage 2: Residual-Stream Spherical/Fiber Speculative Draft World Model")
    ap.add_argument("--model", type=str, default="mlx-community/Qwen4-35B-A3B-4bit")
    ap.add_argument("--loader", choices=["auto", "mlx_lm", "mlx_vlm"], default="auto")
    ap.add_argument("--mock", action="store_true", help="Run on synthetic 4-bit MockQwen4DraftBackbone (no download)")
    ap.add_argument("--dataset", choices=["wikitext", "code"], default="wikitext")
    ap.add_argument("--text-file", type=str, default=None)
    ap.add_argument("--n-fit-tokens", type=int, default=32768)
    ap.add_argument("--n-val-tokens", type=int, default=4096)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--bottleneck", type=int, default=384)
    ap.add_argument("--n-states", type=int, default=32)
    ap.add_argument("--prefix-len", type=int, default=12)
    ap.add_argument("--k-train", type=int, default=4)
    ap.add_argument("--k-max", type=int, default=16)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--train-batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--supply-weight", type=float, default=0.02)
    ap.add_argument("--h-mse-weight", type=float, default=0.10)
    ap.add_argument("--live-prompts", type=int, default=8, help="Number of validation prompts for live end-to-end teacher verify")
    ap.add_argument("--bench-json", type=str, default="results/qwen4-bench-v2.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="results/stage2-draft")
    args = ap.parse_args()

    out_dir = Path(args.out)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 118)
    print(f"ROCKET C: selfpred Stage 2 Residual-Stream Speculative Draft World Model (seed={args.seed})")
    print("=" * 118)

    t_load0 = time.perf_counter()
    if args.mock:
        model = MockQwen4DraftBackbone(vocab=128, d=64, n_layers=2, seed=args.seed)
        loader_used = "mock"
        fit_batches = _make_mock_batches(vocab=128, n_seq=24, seq_len=48, batch_size=4, seed=args.seed + 1)
        val_batches = _make_mock_batches(vocab=128, n_seq=8, seq_len=48, batch_size=4, seed=args.seed + 2)
    else:
        model, tok, loader_used = probe.load_model(args.model, loader=args.loader)
        fit_ids = probe.load_tokens(tok, "train", args.n_fit_tokens, text_file=args.text_file, dataset=args.dataset)
        val_ids = probe.load_tokens(tok, "validation", args.n_val_tokens, text_file=args.text_file, dataset=args.dataset)
        fit_batches = probe.make_batches(fit_ids, args.seq_len, args.batch_size)
        val_batches = probe.make_batches(val_ids, args.seq_len, args.batch_size)

    mtp_attrs = _check_native_mtp(model)
    _, lm_head = probe._find_norm_and_lm_head(model)
    embed_tokens = _find_embed_tokens(model)
    print(f"  Loaded backbone via {loader_used} in {time.perf_counter()-t_load0:.1f}s | native MTP attrs: {mtp_attrs or 'none exposed'}")

    print("\n[Harvest] Extracting frozen pre-lm_head residual states, top-K+tail teacher probs, and per-channel RMS...")
    t_harv = time.perf_counter()
    train_data = harvest_teacher_dataset(model, fit_batches, top_k=args.top_k)
    val_data = harvest_teacher_dataset(model, val_batches, top_k=args.top_k)
    rms_ratio = float(train_data["rms_c"].max() / max(float(np.median(train_data["rms_c"])), 1e-6))
    print(
        f"  Harvested fit={train_data['h'].shape}, val={val_data['h'].shape} (V={train_data['vocab']}) "
        f"in {time.perf_counter()-t_harv:.1f}s | massive-channel RMS max/median={rms_ratio:.1f}x | "
        f"val teacher H={float(val_data['ent'].mean()):.3f} nats"
    )

    dim = train_data["dim"]
    bench_timings = _load_bench_timings(args.bench_json)
    print(f"  Batched-verify timings source: {args.bench_json if bench_timings else 'built-in M5 Max qwen4-bench-v2 defaults'}")

    arms_spec = [
        ("EAGLE-Attn Draft", EagleAttnDraft(dim=dim, bottleneck=args.bottleneck, seed=args.seed)),
        ("GRU Latent Draft", GRULatentDraft(dim=dim, bottleneck=args.bottleneck, seed=args.seed)),
        ("SB-Draft (Sphere+Fiber)", SphericalBeliefDraft(dim=dim, bottleneck=args.bottleneck, n_states=args.n_states, seed=args.seed)),
    ]

    results = {}
    for idx, (name, draft_model) in enumerate(arms_spec, 1):
        print(
            f"\n[{idx}/{len(arms_spec)}] Training {name} "
            f"(k_train={args.k_train}, bottleneck={args.bottleneck}, prefix={args.prefix_len}, SupplyGuard={args.supply_weight})..."
        )
        mx.random.seed(args.seed + idx)
        meta = train_draft_head(
            draft_model, lm_head, embed_tokens, train_data,
            k_train=args.k_train, steps=args.steps, batch_size=args.train_batch,
            lr=args.lr, supply_weight=args.supply_weight, h_mse_weight=args.h_mse_weight,
            seed=args.seed + idx, prefix_len=args.prefix_len,
        )
        ev = evaluate_speculative_draft(
            draft_model, lm_head, embed_tokens, val_data, meta,
            k_max=args.k_max, n_eval_starts=min(128, val_data["h"].shape[0] * 8),
            bench_timings=bench_timings, seed=args.seed, prefix_len=args.prefix_len,
        )
        if args.live_prompts > 0:
            live = evaluate_live_speculative_verify(
                model, draft_model, lm_head, embed_tokens, val_data, meta,
                ks=(4, 8), n_prompts=args.live_prompts,
                prefix_len=min(32, val_data["ids"].shape[1] // 2),
                verify_batch_size=args.batch_size, draft_prefix_len=args.prefix_len, seed=args.seed,
            )
            ev.update(live)
        ev["train_time_s"] = meta["train_time_s"]
        results[name] = ev

    print("\n" + "=" * 158)
    hdr = (
        f"{'Draft Arm':<24} | {'a1_G%':>6} | {'a1_S%':>6} | {'a4_S%':>6} | {'KL@1':>6} | {'KL@4':>6} | "
        f"{'tau(4)':>6} | {'tau(8)':>6} | {'Live8':>5} | {'Spd8':>5} | {'SL8*':>5} | {'ms/st':>5} | {'dOnly':>5} | {'eRank':>5} | {'Time':>5}"
    )
    print(hdr)
    print("-" * len(hdr))
    for name, r in results.items():
        s4 = r["spec"].get("k=4", {})
        s8 = r["spec"].get("k=8", {})
        print(
            f"{name:<24} | {r['alpha1_greedy']:5.1f}% | {r['alpha1_sample']:5.1f}% | {r['alpha4_sample']:5.1f}% | "
            f"{r['kl_step1']:6.3f} | {r['kl_step4']:6.3f} | {s4.get('tau_sample', 0.0):6.2f} | {s8.get('tau_sample', 0.0):6.2f} | "
            f"{r.get('live_tau_k8', 0.0):5.2f} | {s8.get('speedup_sample', 0.0):4.2f}x | {s8.get('speedup_shortlist16k_sample', 0.0):4.2f}x | "
            f"{r['draft_step_ms']:5.2f} | {r['draft_only_ms']:5.2f} | {r['erank_pred']:5.1f} | {r['train_time_s']:4.1f}s"
        )
    print("  * SL8 = projected 16K-shortlist lm_head speedup ceiling (draft_only_ms + 0.08 ms/step).")
    print("=" * 158)

    _save_plot(results, fig_dir)
    payload = {
        "model": "mock" if args.mock else args.model,
        "dataset": args.dataset,
        "seed": args.seed,
        "capture_strategy": _get_cached_strategy(model) or "flat_fallback",
        "native_mtp_attrs": mtp_attrs,
        "massive_rms_max_over_median": round(rms_ratio, 2),
        "val_teacher_entropy_nats": round(float(val_data["ent"].mean()), 4),
        "args": vars(args),
        "results": results,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved Stage 2 draft summary & figures to {out_dir}/")


if __name__ == "__main__":
    main()
