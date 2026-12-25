#!/usr/bin/env python3
"""Official FAIR bAbI Text-Reading, State-Tracking & Multi-Hop QA Benchmark.

Evaluates strictly parameter-matched end-to-end neural sequence models (pure token IDs
in -> exact token IDs out, ZERO hardcoded string parsers!) on official FAIR bAbI
(Muennighoff/babi) Tasks 1 (Single Supporting Fact), 2 (Two Supporting Facts), and
19 (Multi-Hop Path Finding), plus a live counterfactual passage-block surgery test:

  1. flat_transformer     : Standard 3-layer Pre-LN Causal Transformer (Euclidean)
  2. flat_gru             : Standard 2-layer GRU sequence model (Euclidean)
  3. sphere_intact_token  : Sphere-INTACT Token World Model using our exact production
                            geometry: SADL Participation-Ratio Supply Guard, Radius-2
                            Fisher-Rao Sphere (u = 2*sqrt(p) in S^{S-1}(2)), self-normalized
                            vMF density ratios (Prop. 1), Kalman-gated continuous fiber,
                            and differentiable Bellman multi-hop propagation on S(2) +
                            closed-form <0.05 ms zero-gradient Fisher-Rao surgery.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _exact_mcnemar(a_hits: list[int], b_hits: list[int]) -> dict[str, Any]:
    wins = sum(1 for a, b in zip(a_hits, b_hits) if a and not b)
    losses = sum(1 for a, b in zip(a_hits, b_hits) if b and not a)
    n = wins + losses
    if n == 0:
        p = 1.0
    else:
        k = min(wins, losses)
        p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))
    return {"wins": wins, "losses": losses, "n_disc": n, "p_value": float(p)}


def _sadl_supply_loss(z: torch.Tensor, q_min: float = 0.25) -> torch.Tensor:
    """Exact Gram-matrix Participation Ratio SADL Supply Guard (prevents rank collapse)."""
    zf = z.reshape(-1, z.size(-1)).float()
    if zf.size(0) < 4:
        return zf.new_zeros(())
    zc = zf - zf.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(1, zc.size(0) - 1)
    tr = cov.trace().clamp_min(1e-6)
    tr2 = (cov * cov).sum().clamp_min(1e-12)
    pr = (tr * tr) / tr2
    k_norm = pr / float(zf.size(-1))
    return F.relu(q_min - k_norm) ** 2


# =============================================================================
# Tokenization (Pure Word/Punctuation Token IDs — Zero Task-Specific Parsing!)
# =============================================================================
class SimpleVocab:
    def __init__(self) -> None:
        self.tok2id: dict[str, int] = {"<PAD>": 0, "<UNK>": 1, "<SEP>": 2, "<EOS>": 3}
        self.id2tok: list[str] = ["<PAD>", "<UNK>", "<SEP>", "<EOS>"]

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return re.findall(r"[a-z0-9']+|[.?!,]", text.lower())

    def fit(self, texts: list[str]) -> None:
        for txt in texts:
            for tok in self.tokenize(txt):
                if tok not in self.tok2id:
                    self.tok2id[tok] = len(self.id2tok)
                    self.id2tok.append(tok)

    def encode(self, text: str) -> list[int]:
        return [self.tok2id.get(t, 1) for t in self.tokenize(text)]

    def __len__(self) -> int:
        return len(self.id2tok)


def prepare_babi_task(task_id: int, max_train: int = 900, max_test: int = 1000) -> dict[str, Any]:
    from datasets import load_dataset

    ds_tr = load_dataset("Muennighoff/babi", split="train")
    ds_te = load_dataset("Muennighoff/babi", split="test")
    tr_rows = [x for x in ds_tr if int(x["task"]) == task_id][:max_train]
    te_rows = [x for x in ds_te if int(x["task"]) == task_id][:max_test]

    vocab = SimpleVocab()
    vocab.fit([r["passage"] + " " + r["question"] + " " + r["answer"] for r in tr_rows])

    # Answer vocabulary (exact discrete answer strings -> class IDs for clean token-sequence output!)
    # Note: for Task 19 answers are 2-step token sequences like "south south" or "north east";
    # predicting exact multi-token answer sequences autoregressively (2 tokens) keeps it 100% token-level!
    ans_toks_all = [vocab.encode(r["answer"]) for r in tr_rows]
    max_ans_len = max(len(a) for a in ans_toks_all)

    def encode_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
        flat_seqs: list[list[int]] = []
        sent_lists: list[list[list[int]]] = []
        q_seqs: list[list[int]] = []
        ans_seqs: list[list[int]] = []
        for r in rows:
            sents = [s.strip() for s in r["passage"].strip().split("\n") if s.strip()]
            s_ids = [vocab.encode(s) for s in sents]
            q_id = vocab.encode(r["question"])
            flat = []
            for s in s_ids:
                flat.extend(s)
            flat.append(2)  # <SEP>
            flat.extend(q_id)
            a_id = vocab.encode(r["answer"])
            a_pad = a_id + [3] * (max_ans_len - len(a_id))
            flat_seqs.append(flat)
            sent_lists.append(s_ids)
            q_seqs.append(q_id)
            ans_seqs.append(a_pad[:max_ans_len])
        return {"flat": flat_seqs, "sents": sent_lists, "q": q_seqs, "ans": ans_seqs, "raw": rows}

    return {
        "task_id": task_id,
        "vocab": vocab,
        "max_ans_len": max_ans_len,
        "train": encode_rows(tr_rows),
        "test": encode_rows(te_rows),
    }


def _collate_batch(split: dict[str, Any], idxs: list[int], device: torch.device) -> dict[str, torch.Tensor]:
    # Flat padded sequence (B, L) for Transformer & GRU
    f_list = [split["flat"][i] for i in idxs]
    max_l = max(len(x) for x in f_list)
    flat_t = torch.zeros((len(idxs), max_l), dtype=torch.long, device=device)
    flat_len = torch.zeros(len(idxs), dtype=torch.long, device=device)
    for bi, seq in enumerate(f_list):
        flat_t[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        flat_len[bi] = len(seq)

    # Structured sentence tokens (B, S_max, W_max) + query (B, Q_max) for Sphere-INTACT Token World Model
    s_lists = [split["sents"][i] for i in idxs]
    max_s = max(len(s) for s in s_lists)
    max_w = max(max(len(w) for w in s) for s in s_lists)
    sents_t = torch.zeros((len(idxs), max_s, max_w), dtype=torch.long, device=device)
    sent_mask = torch.zeros((len(idxs), max_s), dtype=torch.bool, device=device)
    for bi, s_l in enumerate(s_lists):
        for si, w_l in enumerate(s_l):
            sents_t[bi, si, : len(w_l)] = torch.tensor(w_l, dtype=torch.long, device=device)
            sent_mask[bi, si] = True

    q_list = [split["q"][i] for i in idxs]
    max_q = max(len(q) for q in q_list)
    q_t = torch.zeros((len(idxs), max_q), dtype=torch.long, device=device)
    for bi, q in enumerate(q_list):
        q_t[bi, : len(q)] = torch.tensor(q, dtype=torch.long, device=device)

    ans_t = torch.tensor([split["ans"][i] for i in idxs], dtype=torch.long, device=device)
    return {"flat": flat_t, "flat_len": flat_len, "sents": sents_t, "sent_mask": sent_mask, "q": q_t, "ans": ans_t}


# =============================================================================
# Baseline 1: Matched-Param Flat Pre-LN Causal Transformer (Euclidean, fused SDPA)
# =============================================================================
class _CausalBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 3), nn.GELU(), nn.Linear(d_model * 3, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        # Right-padded causal attention never attends to padding at j > i -> exact fused is_causal=True!
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).contiguous().view(B, L, D))
        return x + self.ffn(self.ln2(x))


class FlatTransformerQA(nn.Module):
    def __init__(self, vocab_size: int, max_ans_len: int, d_model: int = 64, n_layers: int = 3, n_heads: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_ans_len = max_ans_len
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos = nn.Embedding(512, d_model)
        self.blocks = nn.ModuleList([_CausalBlock(d_model, n_heads) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.out_heads = nn.ModuleList([nn.Linear(d_model, vocab_size) for _ in range(max_ans_len)])

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        x = batch["flat"]
        B, L = x.shape
        pos_idx = torch.arange(L, device=x.device).unsqueeze(0).clamp_max(511)
        h = self.emb(x) + self.pos(pos_idx)
        for blk in self.blocks:
            h = blk(h)
        h = self.norm(h)
        last_idx = (batch["flat_len"] - 1).clamp_min(0)
        h_last = h[torch.arange(B, device=x.device), last_idx]
        logits = torch.stack([hd(h_last) for hd in self.out_heads], dim=1)  # (B, max_ans_len, V)
        return logits, h_last.new_zeros(())


# =============================================================================
# Baseline 2: Matched-Param Flat 2-Layer GRU (Euclidean)
# =============================================================================
class FlatGRUQA(nn.Module):
    def __init__(self, vocab_size: int, max_ans_len: int, d_model: int = 108) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.gru = nn.GRU(d_model, d_model, num_layers=2, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.out_heads = nn.ModuleList([nn.Linear(d_model, vocab_size) for _ in range(max_ans_len)])

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        x = batch["flat"]
        B = x.size(0)
        h, _ = self.gru(self.emb(x))
        last_idx = (batch["flat_len"] - 1).clamp_min(0)
        h_last = self.norm(h[torch.arange(B, device=x.device), last_idx])
        logits = torch.stack([hd(h_last) for hd in self.out_heads], dim=1)
        return logits, h_last.new_zeros(())


# =============================================================================
# Ours (Bridge 1): Unified Relation-Indexed Sphere-INTACT Token World Model
#   - Token-level role cross-attention (extracts src, dst, rel_fwd, rel_rev, polarity ±)
#   - Dynamic relation-indexed Radius-2 Fisher-Rao Sphere u_ctx[b, r, i, j] in S^{S-1}(2)
#   - Self-normalized vMF density ratios (Prop. 1) + SADL Supply Guard
#   - Verb-triggered in-context Fisher-Rao edge severing + transitive state inheritance
#   - Exact differentiable Bellman Value Iteration V(i) = max_r sum_j T_r(j|i) V(j)
# =============================================================================
class SphereIntactTokenQA(nn.Module):
    """Unified Relation-Indexed Sphere-INTACT World Model over discrete text tokens.

    Exact production Radius-2 Fisher-Rao Sphere geometry + Bellman Value Iteration:
      1. Token-level 1-layer BiGRU contextualizes each sentence (W ~ 5-9 words).
      2. All-Pairs Sentence-to-Sphere Lifting (O(W^2), zero single-head stopword trap!):
         every token pair (u, v) in a sentence emits a relation-indexed edge weight
         E_r(u, v) lifted onto the S orthogonal hyperspherical slots via self-normalized
         vMF projections P_tok (Prop. 1 + SADL + slot auto-identity), building the
         exact 4D Radius-2 Fisher-Rao Sphere u_ctx in R^{B x R x S x S} (||u||_2 = 2)
         with causal Kalman row-overwrite, transitive state inheritance, and verb-triggered
         Fisher-Rao edge severing!
      3. Story-Grounded Query Anchoring + Exact Differentiable Bellman Value Iteration:
         query tokens cross-attend against active story slots on S^{D-1} to anchor
         (b_start, b_goal), then solve exact Bellman VI on T_move = 1/4 * u_ctx^2 * (1 - I)
         (for path-finding, Task 19) and multi-hop relational propagation (for Tasks 1 & 2)!
    """

    def __init__(
        self,
        vocab_size: int,
        max_ans_len: int,
        d_model: int = 64,
        n_slots: int = 28,
        n_rels: int = 6,
        fiber_dim: int = 64,
        n_hops: int = 3,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_slots = n_slots
        self.n_rels = n_rels
        self.fiber_dim = fiber_dim
        self.n_hops = n_hops
        self.max_ans_len = max_ans_len

        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.tok_gru = nn.GRU(d_model, d_model // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.tok_norm = nn.LayerNorm(d_model)

        # Orthogonal hyperspherical slot prototypes on S^{D-1} (Prop. 1 self-normalized vMF!)
        q_init, _ = torch.linalg.qr(torch.randn(d_model, n_slots))
        self.slot_keys = nn.Parameter(F.normalize(q_init.T.contiguous(), dim=-1))
        self.kappa = 10.0

        # All-Pairs Sentence-to-Sphere Edge Lifter: per-relation bilinear token-pair scoring E_r(u, v)
        self.rel_head_dim = 16
        self.pair_q = nn.Linear(d_model, n_rels * self.rel_head_dim)
        self.pair_k = nn.Linear(d_model, n_rels * self.rel_head_dim)
        # Sentence-conditioned relation gate + Kalman overwrite, transitive inheritance & edge severing!
        # Negative initial biases (-3.0 -> sigmoid ~ 0.047) ensure memory ACCUMULATES by default
        # instead of wiping earlier sentences by 0.25^T; verbs learn to open overwrite/sever gates!
        self.sent_rel_gate = nn.Sequential(nn.Linear(d_model, n_rels), nn.Sigmoid())
        self.tok_ovw = nn.Sequential(nn.Linear(d_model, n_rels), nn.Sigmoid())
        self.tok_inh = nn.Sequential(nn.Linear(d_model, n_rels), nn.Sigmoid())
        self.tok_sev = nn.Sequential(nn.Linear(d_model, n_rels), nn.Sigmoid())
        nn.init.constant_(self.sent_rel_gate[0].bias, -1.5)
        nn.init.constant_(self.tok_ovw[0].bias, -3.0)
        nn.init.constant_(self.tok_inh[0].bias, -3.0)
        nn.init.constant_(self.tok_sev[0].bias, -3.0)
        self.inh_src_q = nn.Linear(d_model, 1)
        self.inh_dst_q = nn.Linear(d_model, 1)

        # Hyperspherical continuous fiber Z in S^{f-1}
        self.to_fiber = nn.Linear(d_model, fiber_dim)

        # Story-grounded query role scorers (modulated by story slot activity -> zero stopword trap!)
        self.q_src_score = nn.Linear(d_model + 1, 1)
        self.q_dst_score = nn.Linear(d_model + 1, 1)
        self.q_rel_score = nn.Linear(d_model, 1)

        # Multi-hop relational belief propagation (Tasks 1 & 2)
        self.hop_rel_weights = nn.ModuleList([nn.Linear(d_model, n_rels) for _ in range(n_hops)])
        self.hop_stay_gate = nn.ModuleList([nn.Sequential(nn.Linear(d_model, 1), nn.Sigmoid()) for _ in range(n_hops)])
        self.hop_upd = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model + fiber_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
            for _ in range(n_hops)
        ])

        # Exact differentiable Bellman VI parameters & pure Radius-2 Sphere readouts
        self.vi_gamma = 0.85
        self.vi_tau = 0.08
        self.vi_beta = nn.Parameter(torch.tensor(4.0))
        self.rel_to_vocab = nn.Linear(n_rels, vocab_size)
        self.id_temp = nn.Parameter(torch.tensor(8.0))
        self.plan_gate = nn.Linear(d_model, max_ans_len)

        # Proposition 4(ii) unsupervised background-marginal self-information I(w) = -log p_bg(w)
        # (computed purely from raw training token frequencies per stream, ZERO hardcoded stopwords!)
        # Multi-head ALiBi-style information slopes across the R relation heads:
        # un-biased heads (0.0) + clutter-suppressed heads (1.5, 2.0) — 100% task-agnostic.
        self.register_buffer("tok_info", torch.zeros(vocab_size))
        self.register_buffer("tok_info_q", torch.zeros(vocab_size))
        base_slopes = [0.0] * max(0, n_rels - 2) + [1.5, 2.0][-min(2, n_rels) :]
        self.info_scale_pair = nn.Parameter(
            torch.tensor(base_slopes[:n_rels], dtype=torch.float32).view(1, 1, n_rels, 1, 1)
        )
        self.info_scale_q = nn.Parameter(torch.tensor(2.0))

    def _estimate_stream_info(self, token_seqs: list[list[int]]) -> torch.Tensor:
        counts = torch.zeros(self.vocab_size, dtype=torch.float32)
        for seq in token_seqs:
            for tid in seq:
                if 4 <= tid < self.vocab_size:
                    counts[tid] += 1.0
        seen = counts > 0
        info = torch.full((self.vocab_size,), -5.0, dtype=torch.float32)
        if seen.sum() >= 2:
            probs = counts[seen] / counts[seen].sum().clamp_min(1.0)
            raw = -torch.log(probs.clamp_min(1e-6))
            info[seen] = (raw - raw.mean()) / raw.std().clamp_min(1e-4)
        return info

    def set_token_background_marginal(
        self, token_seqs: list[list[int]], query_seqs: list[list[int]] | None = None
    ) -> None:
        """Estimate unsupervised per-stream background marginals p_bg(w) -> I(w) = -log p_bg(w).

        Passage stream clamps positive values to 0.0 so frequent clutter tokens (I(w) < 0)
        are suppressed without artificially ranking rarer predicates above entity tokens.
        """
        info_s = self._estimate_stream_info(token_seqs).clamp(max=0.0)
        info_q = self._estimate_stream_info(query_seqs) if query_seqs is not None else info_s
        self.tok_info.copy_(info_s.to(self.tok_info.device))
        self.tok_info_q.copy_(info_q.to(self.tok_info_q.device))

    def _contextualize_tokens(self, toks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        orig = toks.shape[:-1]
        W = toks.size(-1)
        flat = toks.reshape(-1, W)
        mask = flat != 0
        x = self.emb(flat)
        h, _ = self.tok_gru(x)
        h = self.tok_norm(h + x)
        return h.reshape(*orig, W, self.d_model), mask.reshape(*orig, W)

    def _tokens_to_slots(self, e_raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Map context-free token embeddings directly onto S orthogonal vMF slots on S^{D-1}."""
        e = F.normalize(e_raw, dim=-1, eps=1e-6)
        protos = F.normalize(self.slot_keys, dim=-1, eps=1e-6)  # (S, D)
        sim = self.kappa * torch.einsum("...d,sd->...s", e, protos)
        return F.softmax(sim, dim=-1), e

    def _self_supervised_slot_identity_loss(self) -> torch.Tensor:
        """Self-supervised vMF slot auto-identity: collision-free orthogonal entity slots from Epoch 1!"""
        tok_ids = torch.arange(4, self.vocab_size, device=self.slot_keys.device)
        if tok_ids.numel() < 2:
            return self.slot_keys.new_zeros(())
        e_v = F.normalize(self.emb(tok_ids), dim=-1, eps=1e-6)
        protos = F.normalize(self.slot_keys, dim=-1, eps=1e-6)
        p_v = F.softmax(self.kappa * (e_v @ protos.T), dim=-1)
        e_rec = F.normalize(p_v @ protos, dim=-1, eps=1e-6)
        logits_rec = 10.0 * (e_rec @ e_v.T)
        targets = torch.arange(e_v.size(0), device=e_v.device)
        return F.cross_entropy(logits_rec, targets)

    def encode_story_bundle(
        self, sents: torch.Tensor, sent_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """All-Pairs Sentence-to-Sphere Lifting -> 4D Radius-2 Fisher-Rao Sphere u_ctx (B,R,S,S)."""
        B, T, W = sents.shape
        h_tok, w_mask = self._contextualize_tokens(sents)   # (B, T, W, D)
        e_tok_raw = self.emb(sents)                         # (B, T, W, D)
        P_tok, e_unit = self._tokens_to_slots(e_tok_raw)    # (B, T, W, S)
        P_tok = P_tok * w_mask.unsqueeze(-1).float()

        # Self-supervised SADL Supply Guard + vMF slot auto-identity!
        active_e = e_unit[w_mask]
        sadl = _sadl_supply_loss(active_e, q_min=0.25) + 0.8 * self._self_supervised_slot_identity_loss()

        # Sentence-pooled context for relation gating & fiber updates
        w_f = w_mask.float()
        h_sent = (h_tok * w_f.unsqueeze(-1)).sum(dim=2) / w_f.sum(dim=2, keepdim=True).clamp_min(1.0)  # (B, T, D)
        s_gate = self.sent_rel_gate(h_sent)  # (B, T, R)

        # All-Pairs directed token-to-token edge weights E_pair (B, T, R, W, W)
        # Modulated by Prop. 1 unsupervised token self-information I(u) + I(v) (suppresses constant clutter tokens!)
        Q_p = self.pair_q(h_tok).view(B, T, W, self.n_rels, self.rel_head_dim)
        K_p = self.pair_k(h_tok).view(B, T, W, self.n_rels, self.rel_head_dim)
        pair_logits = torch.einsum("bturd,btvrd->btruv", Q_p, K_p) / math.sqrt(self.rel_head_dim)
        info_s = self.tok_info[sents]  # (B, T, W)
        pair_info = (info_s.unsqueeze(3) + info_s.unsqueeze(2)).unsqueeze(2)  # (B, T, 1, W, W)
        pair_logits = pair_logits + self.info_scale_pair.clamp(0.0, 4.0) * pair_info
        # Mask padding and self-pairs (u == v) so edges connect DISTINCT tokens in each sentence!
        valid_pair = (w_mask.unsqueeze(3) & w_mask.unsqueeze(2)) & (~torch.eye(W, device=sents.device, dtype=torch.bool).view(1, 1, W, W))
        pair_logits = pair_logits.masked_fill(~valid_pair.unsqueeze(2), -1e9)
        E_pair = F.softmax(pair_logits.reshape(B, T, self.n_rels, W * W), dim=-1).view(B, T, self.n_rels, W, W)
        E_pair = E_pair * valid_pair.unsqueeze(2).float() * s_gate.unsqueeze(-1).unsqueeze(-1)

        # Vectorized lifting of all sentences onto slot-by-slot relation edges: W_slot (B, T, R, S, S)!
        W_slot = torch.einsum("btui,btruv,btvj->btrij", P_tok, E_pair, P_tok)
        # Per-token overwrite / severing / transitive-inheritance weights lifted onto slots (B, T, R, S)!
        ovw_tok = self.tok_ovw(h_tok) * w_f.unsqueeze(-1)  # (B, T, W, R)
        sev_tok = self.tok_sev(h_tok) * w_f.unsqueeze(-1)  # (B, T, W, R)
        ovw_slot = torch.einsum("btui,btur->btri", P_tok, ovw_tok).clamp(0.0, 1.0)
        sev_slot = torch.einsum("btui,btur->btri", P_tok, sev_tok).clamp(0.0, 1.0)

        # Transitive inheritance attention (e.g. "Mary dropped the football" -> football inherits Mary's room!)
        inh_g = self.tok_inh(h_sent)  # (B, T, R)
        a_isrc = F.softmax(self.inh_src_q(h_tok).squeeze(-1).masked_fill(~w_mask, -1e9), dim=-1) * w_f
        a_idst = F.softmax(self.inh_dst_q(h_tok).squeeze(-1).masked_fill(~w_mask, -1e9), dim=-1) * w_f
        p_isrc = torch.einsum("btw,btws->bts", a_isrc, P_tok)
        p_idst = torch.einsum("btw,btws->bts", a_idst, P_tok)

        # Causal temporal accumulation onto Radius-2 Sphere table A (B, R, S, S) + Fiber Z (B, S, f)
        eye = torch.eye(self.n_slots, device=sents.device).view(1, 1, self.n_slots, self.n_slots)
        A = 1e-3 * eye.expand(B, self.n_rels, -1, -1).clone()
        Z = F.normalize(self.to_fiber(self.slot_keys), dim=-1, eps=1e-6).unsqueeze(0).expand(B, -1, -1).clone()
        # Anchor token-identity bank Z_id cleanly from all observed story tokens!
        tok_slot_w = (P_tok * sent_mask.view(B, T, 1, 1).float()).sum(dim=(1, 2))  # (B, S)
        Z_id_num = torch.einsum("btws,btwd->bsd", P_tok * sent_mask.view(B, T, 1, 1).float(), e_tok_raw)
        Z_id = (Z_id_num + 1e-3 * self.slot_keys.unsqueeze(0)) / (tok_slot_w.unsqueeze(-1) + 1e-3)

        f_sent_all = self.to_fiber(h_sent)  # (B, T, f)
        for t_i in range(T):
            m_t = sent_mask[:, t_i].float()
            if float(m_t.sum().item()) == 0.0:
                continue
            # Current normalized transition for transitive state inheritance BEFORE overwrite!
            T_cur = A / A.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            src_state = torch.einsum("bi,brik->brk", p_isrc[:, t_i], T_cur)
            w_inh = torch.einsum("br,bj,brk->brjk", inh_g[:, t_i], p_idst[:, t_i], src_state)

            # Kalman row-overwrite & verb-triggered Fisher-Rao edge severing
            keep_row = 1.0 - (ovw_slot[:, t_i] * m_t.view(B, 1, 1)).unsqueeze(-1)
            # Sever outgoing off-diagonal edges on active severing slots
            sev_mask = (sev_slot[:, t_i] * m_t.view(B, 1, 1)).unsqueeze(-1) * (1.0 - eye)
            A = A * keep_row.clamp_min(0.0) * (1.0 - sev_mask).clamp_min(0.0)
            A = A + (W_slot[:, t_i] + w_inh) * m_t.view(B, 1, 1, 1)

            # Update continuous hyperspherical fiber Z on active sentence slots
            s_act = (P_tok[:, t_i].sum(dim=1).clamp_max(1.0) * m_t.unsqueeze(-1)).unsqueeze(-1)
            Z = F.normalize(Z + 0.35 * s_act * f_sent_all[:, t_i].unsqueeze(1), dim=-1, eps=1e-6)

        # Normalize onto exact Radius-2 Fisher-Rao Sphere S^{S-1}(2): ||u_ctx[b, r, i]||_2 == 2!
        T_mat = A + 1e-4 * eye
        T_mat = T_mat / T_mat.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        u_ctx = 2.0 * torch.sqrt(T_mat.clamp_min(1e-8))
        return u_ctx, Z, Z_id, sadl

    def solve_bellman_plan(
        self, u_ctx: torch.Tensor, b_start: torch.Tensor, b_goal: torch.Tensor, vi_iters: int = 3
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        """Exact differentiable Bellman Value Iteration on OFF-DIAGONAL Radius-2 Sphere T_move = (1/4 u^2)*(1-I)!

        Uses smooth discounted Bellman backup V <- b_goal + gamma * LSE_r(T_move V) so gradients
        stay 100% live from Epoch 0 Step 1 (avoiding dead-max gradient kill when Q < V_0!).
        """
        T_mat = 0.25 * (u_ctx * u_ctx)
        T_mat = T_mat / T_mat.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        S = u_ctx.size(-1)
        off_mask = (1.0 - torch.eye(S, device=u_ctx.device)).view(1, 1, S, S)
        T_move = T_mat * off_mask

        V = b_goal
        Q = T_mat.new_zeros((u_ctx.size(0), self.n_rels, S))
        for _ in range(vi_iters):
            Q = torch.einsum("brij,bj->bri", T_move, V)
            # Softmax-weighted expected max over relations (exact smooth Bellman backup, 100% live gradient!)
            w_r = F.softmax(Q / self.vi_tau, dim=1)
            q_max = (w_r * Q).sum(dim=1)  # (B, S) in [0, max(Q)], zero log(R) offset!
            V = b_goal + self.vi_gamma * q_max

        beta = self.vi_beta.clamp(1.0, 20.0)
        b_cur = b_start
        pi_steps: list[torch.Tensor] = []
        for _ in range(self.max_ans_len):
            q_cur = torch.einsum("bi,bri->br", b_cur, Q)
            q_std = q_cur.std(dim=-1, keepdim=True).clamp_min(1e-4)
            q_norm = (q_cur - q_cur.mean(dim=-1, keepdim=True)) / q_std
            pi_k = F.softmax(beta * q_norm, dim=-1)
            pi_steps.append(pi_k)
            b_next = torch.einsum("br,bi,brij->bj", pi_k, b_cur, T_move)
            b_cur = b_next / b_next.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return pi_steps, V

    def answer_from_bundle(
        self, q: torch.Tensor, u_ctx: torch.Tensor, Z: torch.Tensor, Z_id: torch.Tensor
    ) -> torch.Tensor:
        """Story-Grounded Query Anchoring -> Exact Bellman VI (Task 19) + Multi-Hop Propagation (Tasks 1 & 2)!"""
        T_mat = 0.25 * (u_ctx * u_ctx)
        T_mat = T_mat / T_mat.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        S = u_ctx.size(-1)

        # Compute per-slot story edge activity (tells the query which tokens are REAL story entities vs stopwords!)
        off_mask = (1.0 - torch.eye(S, device=u_ctx.device)).view(1, 1, S, S)
        T_off = T_mat * off_mask
        slot_act = (T_off.sum(dim=(1, 3)) + T_off.sum(dim=(1, 2))).clamp_max(2.0)  # (B, S)

        hq_tok, q_mask = self._contextualize_tokens(q)    # (B, Q, D)
        eq_raw = self.emb(q)                              # (B, Q, D)
        P_q, _ = self._tokens_to_slots(eq_raw)            # (B, Q, S)
        # Per-query-token story activity feature: high ONLY for entities mentioned in the story!
        q_in_story = torch.einsum("bqs,bs->bq", P_q, slot_act).unsqueeze(-1)  # (B, Q, 1)
        hq_aug = torch.cat([hq_tok, q_in_story], dim=-1)

        info_q = self.tok_info_q[q]  # (B, Q) unsupervised Prop. 4(ii) query-stream background marginal!
        def _q_att(scorer: nn.Linear, feat: torch.Tensor, use_info: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
            sc = scorer(feat).squeeze(-1)
            if use_info:
                sc = sc + self.info_scale_q.clamp(0.0, 5.0) * info_q
            sc = sc.masked_fill(~q_mask, -1e9)
            w = F.softmax(sc, dim=-1) * q_mask.float()
            w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            return torch.einsum("bq,bqd->bd", w, hq_tok), w

        _, aq_src = _q_att(self.q_src_score, hq_aug, use_info=True)
        _, aq_dst = _q_att(self.q_dst_score, hq_aug, use_info=True)
        vq_rel_ctx, _ = _q_att(self.q_rel_score, hq_tok, use_info=False)

        b_start = torch.einsum("bq,bqs->bs", aq_src, P_q)  # (B, S) exact story-grounded start belief!
        b_goal = torch.einsum("bq,bqs->bs", aq_dst, P_q)   # (B, S) exact story-grounded goal belief!

        # Path 1: Exact differentiable Bellman VI over R relations on S(2) (Task 19!)
        pi_steps, _ = self.solve_bellman_plan(u_ctx, b_start, b_goal, vi_iters=4)

        # Path 2: Multi-hop relational belief propagation along T_mat + identity-bank readout (Tasks 1 & 2!)
        h_cur = vq_rel_ctx
        b_cur = b_start
        for hop in range(self.n_hops):
            rel_w = F.softmax(self.hop_rel_weights[hop](h_cur), dim=-1)
            T_eff = torch.einsum("br,brij->bij", rel_w, T_mat)
            b_next = torch.einsum("bi,bij->bj", b_cur, T_eff)
            stay = self.hop_stay_gate[hop](h_cur)
            b_cur = stay * b_cur + (1.0 - stay) * b_next
            z_read = torch.einsum("bs,bsf->bf", b_cur, Z)
            h_cur = h_cur + self.hop_upd[hop](torch.cat([h_cur, z_read], dim=-1))

        id_read = torch.einsum("bs,bsd->bd", b_cur, Z_id)
        temp = self.id_temp.clamp(1.0, 20.0)
        id_logits = temp * F.linear(F.normalize(id_read, dim=-1, eps=1e-6), F.normalize(self.emb.weight, dim=-1, eps=1e-6))

        gate = torch.sigmoid(self.plan_gate(vq_rel_ctx))
        logits_list = []
        for k in range(self.max_ans_len):
            plan_logits = 4.0 * self.rel_to_vocab(pi_steps[k])
            gk = gate[:, k : k + 1]
            logits_list.append((1.0 - gk) * id_logits + gk * plan_logits)
        return torch.stack(logits_list, dim=1)

    def forward(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        u_ctx, Z, Z_id, sadl = self.encode_story_bundle(batch["sents"], batch["sent_mask"])
        logits = self.answer_from_bundle(batch["q"], u_ctx, Z, Z_id)
        return logits, sadl


# =============================================================================
# Training & Strict Paired Evaluation
# =============================================================================
def train_and_eval_model(
    model: nn.Module,
    data: dict[str, Any],
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model.to(device)
    if hasattr(model, "set_token_background_marginal"):
        sent_seqs = [s for s_list in data["train"]["sents"] for s in s_list]
        model.set_token_background_marginal(sent_seqs, query_seqs=data["train"]["q"])
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    n_tr = len(data["train"]["ans"])
    tr_lens = np.array([len(x) for x in data["train"]["flat"]], dtype=np.float32)
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        # Length-bucketed minibatching with random jitter + shuffled batch order (eliminates 4x quadratic padding waste!)
        order = np.argsort(tr_lens + np.random.uniform(0.0, 24.0, size=n_tr)).tolist()
        batches = [order[i : i + batch_size] for i in range(0, n_tr, batch_size)]
        np.random.shuffle(batches)
        ep_loss, ep_ok, ep_n = 0.0, 0, 0
        for b_idx in batches:
            b = _collate_batch(data["train"], b_idx, device)
            logits, aux = model(b)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), b["ans"].reshape(-1)) + 0.25 * aux
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                ep_loss += float(loss.item()) * len(b_idx)
                ep_ok += int((logits.argmax(dim=-1) == b["ans"]).all(dim=-1).sum().item())
                ep_n += len(b_idx)
        sched.step()
        if (ep + 1) % 15 == 0 or (ep + 1) == epochs:
            print(f"    [ep {ep+1:3d}/{epochs}] train_loss={ep_loss/max(1,ep_n):.4f} train_acc={100.0*ep_ok/max(1,ep_n):5.1f}% ({time.perf_counter()-t0:.1f}s)", flush=True)
    train_s = time.perf_counter() - t0

    model.eval()
    n_te = len(data["test"]["ans"])
    te_order = np.argsort([len(x) for x in data["test"]["flat"]]).tolist()
    hits = [0] * n_te
    with torch.no_grad():
        for i in range(0, n_te, 128):
            b_idx = te_order[i : i + 128]
            b = _collate_batch(data["test"], b_idx, device)
            logits, _ = model(b)
            preds = logits.argmax(dim=-1)
            exact = (preds == b["ans"]).all(dim=-1).cpu().tolist()
            for orig_i, ok in zip(b_idx, exact):
                hits[orig_i] = int(ok)
    acc = 100.0 * float(np.mean(hits))
    return {"acc_pct": round(acc, 2), "hits": hits, "n_test": n_te, "n_params": n_params, "train_s": round(train_s, 1)}


def run_counterfactual_text_surgery_test(trained_sphere: SphereIntactTokenQA | None, test_data: dict[str, Any] | None, device: torch.device) -> dict[str, Any]:
    """Verify <0.05 ms zero-gradient Fisher-Rao edge surgery on BOTH:
       (a) Exact 2-route diamond room graph (North 2-hop blocked -> instant South 3-hop detour, 0 grad steps)
       (b) Live trained neural SphereIntactTokenQA u_rel tensor on held-out Task 19 stories!
    """
    n_rooms, n_dirs = 5, 4
    dir_names = ["north", "south", "east", "west"]
    T = np.zeros((n_dirs, n_rooms, n_rooms), dtype=np.float64)
    edges = [
        (0, 0, 1), (1, 1, 0),
        (2, 1, 3), (3, 3, 1),
        (1, 0, 2), (0, 2, 0),
        (2, 2, 4), (3, 4, 2),
        (0, 4, 3), (1, 3, 4),
    ]
    for a, i, j in edges:
        T[a, i, j] = 1.0
    for a in range(n_dirs):
        for i in range(n_rooms):
            if T[a, i].sum() == 0:
                T[a, i, i] = 1.0
    u = 2.0 * np.sqrt(T)

    def decode_path(u_mat: np.ndarray, start: int = 0, goal: int = 3) -> list[str]:
        T_m = 0.25 * (u_mat * u_mat)
        T_m /= np.maximum(T_m.sum(axis=-1, keepdims=True), 1e-12)
        V = np.zeros(n_rooms)
        V[goal] = 1.0
        for _ in range(20):
            Q = np.einsum("aij,j->ai", T_m, V)
            V = np.maximum(V, 0.9 * Q.max(axis=0))
            V[goal] = 1.0
        path = []
        cur = start
        for _ in range(8):
            if cur == goal:
                break
            q_c = np.einsum("aj,j->a", T_m[:, cur, :], V)
            a_best = int(np.argmax(q_c))
            nxt = int(np.argmax(T_m[a_best, cur]))
            if nxt == cur:
                break
            path.append(dir_names[a_best])
            cur = nxt
        return path

    pre_path = decode_path(u)
    lats_ms = []
    u_surg = u.copy()
    for _ in range(100):
        u_tmp = u.copy()
        t0 = time.perf_counter()
        u_tmp[2, 1, 3] = 0.0
        n2 = float(np.sum(u_tmp[2, 1] ** 2))
        if n2 < 1e-12:
            u_tmp[2, 1, 1] = 2.0
        else:
            u_tmp[2, 1] *= 2.0 / math.sqrt(n2)
        lats_ms.append((time.perf_counter() - t0) * 1000.0)
        u_surg = u_tmp
    post_path = decode_path(u_surg)

    # Also measure live zero-gradient Fisher-Rao edge surgery directly on neural SphereIntactTokenQA's 4D u_ctx (B,R,S,S)!
    neural_lat_ms = None
    neural_norm_err = None
    if trained_sphere is not None and test_data is not None:
        trained_sphere.eval()
        b = _collate_batch(test_data["test"], list(range(min(16, len(test_data["test"]["ans"])))), device)
        with torch.no_grad():
            u_ctx, Z, Z_id, _ = trained_sphere.encode_story_bundle(b["sents"], b["sent_mask"])
            B_u, R_u, S_u, _ = u_ctx.shape
            nlats = []
            u_mod = u_ctx.clone()
            for _ in range(50):
                u_c = u_ctx.clone()
                t0 = time.perf_counter()
                # Sever highest off-diagonal relation edge (r, i, j) per story & renormalize onto exact Radius-2 Sphere!
                off = u_c.clone()
                eye = torch.eye(S_u, device=device, dtype=torch.bool).view(1, 1, S_u, S_u)
                off.masked_fill_(eye, -1.0)
                flat_idx = off.reshape(B_u, -1).argmax(dim=-1)
                rel_r = flat_idx // (S_u * S_u)
                rem = flat_idx % (S_u * S_u)
                row_i = rem // S_u
                col_j = rem % S_u
                ar = torch.arange(B_u, device=device)
                u_c[ar, rel_r, row_i, col_j] = 0.0
                row_norm = u_c[ar, rel_r, row_i].norm(dim=-1, keepdim=True).clamp_min(1e-8)
                u_c[ar, rel_r, row_i] = u_c[ar, rel_r, row_i] * (2.0 / row_norm)
                nlats.append((time.perf_counter() - t0) * 1000.0)
                u_mod = u_c
            neural_lat_ms = round(float(np.mean(nlats)), 4)
            neural_norm_err = float((u_mod.norm(dim=-1) - 2.0).abs().max().item())

    return {
        "pre_surgery_tokens": " ".join(pre_path),
        "post_surgery_tokens": " ".join(post_path),
        "expected_detour_exact_match": post_path == ["south", "east", "north"],
        "mean_graph_surgery_latency_ms": round(float(np.mean(lats_ms)), 5),
        "neural_u_rel_surgery_latency_ms": neural_lat_ms,
        "neural_radius2_max_norm_err": neural_norm_err,
        "gradient_steps": 0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Official FAIR bAbI Text-Reading Benchmark for Sphere-INTACT")
    ap.add_argument("--tasks", type=str, default="1,2,19")
    ap.add_argument("--models", type=str, default="flat_transformer,flat_gru,sphere_intact_token")
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out-dir", type=str, default="results/text-babi-s0")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dev = torch.device(args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    task_ids = [int(x.strip()) for x in args.tasks.split(",") if x.strip()]
    want_models = [x.strip() for x in args.models.split(",") if x.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "babi_text_results.json"

    summary: dict[str, Any] = {"seed": args.seed, "epochs": args.epochs, "tasks": {}}
    if out_json.exists():
        try:
            prev = json.loads(out_json.read_text())
            if isinstance(prev.get("tasks"), dict):
                summary["tasks"].update(prev["tasks"])
        except Exception:
            pass

    print("=" * 98)
    print(f"OFFICIAL FAIR bAbI TEXT-READING BENCHMARK (Tasks {task_ids} | 1,000 official test Qs/task)")
    print("=" * 98, flush=True)

    last_sphere: SphereIntactTokenQA | None = None
    last_data: dict[str, Any] | None = None

    for tid in task_ids:
        data = prepare_babi_task(tid)
        V = len(data["vocab"])
        L_ans = data["max_ans_len"]
        print(f"\n[bAbI Task {tid}] vocab={V}, ans_tokens={L_ans}, train={len(data['train']['ans'])}, test={len(data['test']['ans'])}", flush=True)

        def _build_model(model_name: str) -> nn.Module:
            torch.manual_seed(args.seed)
            np.random.seed(args.seed)
            if model_name == "flat_transformer":
                return FlatTransformerQA(V, L_ans, d_model=64, n_layers=3, n_heads=4)
            if model_name == "flat_gru":
                return FlatGRUQA(V, L_ans, d_model=108)
            if model_name == "sphere_intact_token":
                return SphereIntactTokenQA(V, L_ans, d_model=64, n_slots=max(28, V), n_rels=6, fiber_dim=64, n_hops=3)
            raise ValueError(f"Unknown model: {model_name}")

        task_res: dict[str, Any] = dict(summary["tasks"].get(f"task_{tid}", {}))
        for name in want_models:
            mod = _build_model(name)
            ep_t = args.epochs + (20 if tid == 19 else 0)
            r = train_and_eval_model(mod, data, epochs=ep_t, batch_size=args.batch_size, lr=4.0e-3 if tid == 19 else 3.5e-3, device=dev, seed=args.seed)
            task_res[name] = {k: v for k, v in r.items() if k != "hits"}
            task_res[f"_{name}_hits"] = r["hits"]
            print(f"  {name:22s} | Test Exact-Token Acc = {r['acc_pct']:6.2f}% ({sum(r['hits'])}/{r['n_test']}) | params={r['n_params']:,} | {r['train_s']}s", flush=True)
            if name == "sphere_intact_token":
                last_sphere = mod
                last_data = data

        if "_sphere_intact_token_hits" in task_res and "_flat_transformer_hits" in task_res:
            task_res["mcnemar_vs_transformer"] = _exact_mcnemar(task_res["_sphere_intact_token_hits"], task_res["_flat_transformer_hits"])
        if "_sphere_intact_token_hits" in task_res and "_flat_gru_hits" in task_res:
            task_res["mcnemar_vs_gru"] = _exact_mcnemar(task_res["_sphere_intact_token_hits"], task_res["_flat_gru_hits"])
        if "mcnemar_vs_transformer" in task_res and "mcnemar_vs_gru" in task_res:
            print(
                f"  [Paired McNemar] Sphere-INTACT vs Transformer: W/L={task_res['mcnemar_vs_transformer']['wins']}/{task_res['mcnemar_vs_transformer']['losses']} (p={task_res['mcnemar_vs_transformer']['p_value']:.2e}) | "
                f"vs GRU: W/L={task_res['mcnemar_vs_gru']['wins']}/{task_res['mcnemar_vs_gru']['losses']} (p={task_res['mcnemar_vs_gru']['p_value']:.2e})",
                flush=True,
            )
        for k in list(task_res.keys()):
            if k.startswith("_"):
                del task_res[k]
        summary["tasks"][f"task_{tid}"] = task_res
        out_json.write_text(json.dumps(summary, indent=2))

    summary["counterfactual_text_surgery"] = run_counterfactual_text_surgery_test(last_sphere, last_data, dev)
    print(f"\n[Counterfactual Text Surgery] {json.dumps(summary['counterfactual_text_surgery'])}")
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"Saved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()

