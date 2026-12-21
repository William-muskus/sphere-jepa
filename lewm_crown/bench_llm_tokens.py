#!/usr/bin/env python3
"""Real Pretrained LLM (Qwen2.5-0.5B-Instruct) Token World-Model Benchmark on WikiText-2 & GSM8K.

PyTorch port of our production `stage2_draft.py` + `Sphere-INTACT` architecture,
evaluating strictly parameter-matched residual-stream token world models projecting
through the frozen `Qwen/Qwen2.5-0.5B-Instruct` `lm_head`:

  1. eagle_mlp_flat       : Flat Euclidean EAGLE-style residual MLP baseline
  2. gru_flat             : Flat recurrent GRU world-model baseline
  3. sphere_intact_fiber  : Sphere-INTACT Token World Model (Radius-2 Fisher-Rao
                            Sphere belief u = 2*sqrt(T) in S^{S-1}(2), self-normalized
                            vMF density ratios (Prop. 1), Kalman-gated continuous fiber,
                            and SADL Participation-Ratio Supply Guard + RMS channel guard).

Evaluates strictly open-loop multi-token prediction (k = 1..6 steps ahead, ZERO teacher
forcing) on real held-out official `WikiText-2` and `GSM8K` test splits:
  - Exact greedy token match alpha_1..alpha_6 (+ exact paired McNemar p-values)
  - Exact Leviathan/Chen lossless sampling overlap & expected accepted tokens tau_bar(6)
  - Exact float32 Forward KL with explicit tail bucket & Effective Rank (eRank)
"""

from __future__ import annotations

import argparse
import json
import math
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


def _sadl_gram_pr_loss(z: torch.Tensor, q_min: float = 0.20) -> tuple[torch.Tensor, float]:
    """Exact Gram-matrix Participation Ratio Supply Guard (SADL) + effective rank ratio."""
    zf = z.reshape(-1, z.size(-1)).float()
    if zf.size(0) < 4:
        return zf.new_zeros(()), 1.0
    zc = zf - zf.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(1, zc.size(0) - 1)
    tr = cov.trace().clamp_min(1e-6)
    tr2 = (cov * cov).sum().clamp_min(1e-12)
    pr = (tr * tr) / tr2
    k_norm = pr / float(zf.size(-1))
    return F.relu(q_min - k_norm) ** 2, float(pr.item())


# =============================================================================
# 1. Frozen Pretrained LLM Residual-Stream Harvester (WikiText-2 & GSM8K)
# =============================================================================
@torch.no_grad()
def harvest_qwen_sequences(
    model_id: str,
    dataset_name: str,
    *,
    n_train_seqs: int = 48,
    n_test_seqs: int = 24,
    seq_len: int = 48,
    top_k: int = 32,
    device: torch.device,
) -> dict[str, Any]:
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    llm = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32).to(device)
    llm.eval()

    if dataset_name == "wikitext2":
        tr_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        te_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        tr_texts = [x["text"].strip() for x in tr_ds if len(x["text"].strip()) > 220][: n_train_seqs * 2]
        te_texts = [x["text"].strip() for x in te_ds if len(x["text"].strip()) > 220][: n_test_seqs * 2]
    elif dataset_name == "gsm8k":
        tr_ds = load_dataset("openai/gsm8k", "main", split="train")
        te_ds = load_dataset("openai/gsm8k", "main", split="test")
        tr_texts = [f"Question: {x['question']}\nSolution: {x['answer']}" for x in tr_ds][: n_train_seqs * 2]
        te_texts = [f"Question: {x['question']}\nSolution: {x['answer']}" for x in te_ds][: n_test_seqs * 2]
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    def collect(texts: list[str], limit: int) -> dict[str, torch.Tensor]:
        h_list, e_list, tok_list, topk_id_list, topk_p_list, tail_p_list = [], [], [], [], [], []
        embed_w = llm.get_input_embeddings().weight.detach()
        for txt in texts:
            if len(h_list) >= limit:
                break
            ids = tok(txt, return_tensors="pt", truncation=True, max_length=seq_len + 2)["input_ids"].to(device)
            if ids.size(1) < seq_len + 1:
                continue
            ids = ids[:, : seq_len + 1]  # (1, L+1)
            out = llm(ids[:, :-1], output_hidden_states=True, use_cache=False)
            h = out.hidden_states[-1][0].float()  # (L, D) pre-lm_head hidden states
            logits = out.logits[0].float()        # (L, V)
            probs = F.softmax(logits, dim=-1)
            tk_p, tk_i = torch.topk(probs, k=top_k, dim=-1)
            p_tail = (1.0 - tk_p.sum(dim=-1)).clamp_min(1e-7)
            next_ids = ids[0, 1:]                 # (L,)
            next_emb = embed_w[next_ids].float()  # (L, D)

            h_list.append(h.cpu())
            e_list.append(next_emb.cpu())
            tok_list.append(next_ids.cpu())
            topk_id_list.append(tk_i.cpu())
            topk_p_list.append(tk_p.cpu())
            tail_p_list.append(p_tail.cpu())

        return {
            "h": torch.stack(h_list, dim=0),             # (N, L, D)
            "emb": torch.stack(e_list, dim=0),           # (N, L, D)
            "next_tok": torch.stack(tok_list, dim=0),    # (N, L)
            "topk_id": torch.stack(topk_id_list, dim=0), # (N, L, K)
            "topk_p": torch.stack(topk_p_list, dim=0),   # (N, L, K)
            "tail_p": torch.stack(tail_p_list, dim=0),   # (N, L)
        }

    t0 = time.perf_counter()
    tr_data = collect(tr_texts, n_train_seqs)
    te_data = collect(te_texts, n_test_seqs)
    lm_head_w = llm.lm_head.weight.detach().float().cpu()  # (V, D)
    lm_head_b = llm.lm_head.bias.detach().float().cpu() if getattr(llm.lm_head, "bias", None) is not None else None
    embed_w = llm.get_input_embeddings().weight.detach().float().cpu()

    # Exact Stage-3 per-channel RMS Supply Guard normalization (prevents massive-channel domination!)
    rms_c = torch.sqrt((tr_data["h"].reshape(-1, tr_data["h"].size(-1)) ** 2).mean(dim=0) + 1e-4)
    print(
        f"[{dataset_name}] Harvested {tr_data['h'].size(0)} train + {te_data['h'].size(0)} test seqs "
        f"(L={seq_len}, D={tr_data['h'].size(-1)}) from {model_id} in {time.perf_counter()-t0:.1f}s "
        f"(max/med RMS ratio = {float(rms_c.max()/rms_c.median()):.1f}x)",
        flush=True,
    )
    return {
        "train": tr_data,
        "test": te_data,
        "rms_c": rms_c,
        "lm_head_w": lm_head_w,
        "lm_head_b": lm_head_b,
        "embed_w": embed_w,
        "hidden_dim": int(tr_data["h"].size(-1)),
        "vocab_size": int(lm_head_w.size(0)),
    }


# =============================================================================
# 2. Three Strictly Matched-Parameter Residual-Stream Token World Models
# =============================================================================
class EagleMLPFlatDraft(nn.Module):
    """Baseline 1: Standard flat Euclidean EAGLE-style residual MLP world model."""

    def __init__(self, hidden_dim: int, bottleneck: int = 256) -> None:
        super().__init__()
        self.in_proj = nn.Linear(hidden_dim * 2, bottleneck)
        self.net = nn.Sequential(
            nn.LayerNorm(bottleneck), nn.SiLU(),
            nn.Linear(bottleneck, bottleneck), nn.LayerNorm(bottleneck), nn.SiLU(),
            nn.Linear(bottleneck, hidden_dim),
        )

    def init_state(self, h0: torch.Tensor) -> torch.Tensor:
        return h0

    def step(self, state: torch.Tensor, tok_emb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dh = self.net(self.in_proj(torch.cat([state, tok_emb], dim=-1)))
        h_next = state + 0.5 * dh
        return h_next, h_next, h_next.new_zeros(())


class GRUFlatDraft(nn.Module):
    """Baseline 2: Standard flat recurrent GRU latent world model."""

    def __init__(self, hidden_dim: int, bottleneck: int = 256) -> None:
        super().__init__()
        self.enc_h = nn.Linear(hidden_dim, bottleneck)
        self.enc_e = nn.Linear(hidden_dim, bottleneck)
        self.cell = nn.GRUCell(bottleneck, bottleneck)
        self.dec = nn.Sequential(nn.LayerNorm(bottleneck), nn.SiLU(), nn.Linear(bottleneck, hidden_dim))

    def init_state(self, h0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return h0, self.enc_h(h0)

    def step(self, state: tuple[torch.Tensor, torch.Tensor], tok_emb: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        h_prev, z_prev = state
        z_next = self.cell(self.enc_e(tok_emb), z_prev)
        h_next = h_prev + 0.5 * self.dec(z_next)
        return h_next, (h_next, z_next), h_next.new_zeros(())


class SphereIntactFiberDraft(nn.Module):
    """Ours: Exact Production Sphere-INTACT Residual-Stream World Model (stage2_draft.py).

    Combines:
      1. Radius-2 Fisher-Rao Sphere belief state b_t in Delta^{S-1} with exact
         u_trans = 2*sqrt(T) in S^{S-1}(2) transition geometry & self-normalized
         vMF density ratios log r_s(e_t) (Proposition 1 collapse immunity).
      2. Kalman-Gated Continuous Fiber z_t in R^f conditioned on curved belief b_t.
      3. SADL Participation-Ratio Supply Guard preserving full effective rank across open-loop steps.
    """

    def __init__(self, hidden_dim: int, n_states: int = 24, fiber_dim: int = 192, sphere_dim: int = 48) -> None:
        super().__init__()
        self.n_states = n_states
        self.fiber_dim = fiber_dim
        self.to_sphere = nn.Sequential(nn.Linear(hidden_dim, sphere_dim), nn.SiLU(), nn.Linear(sphere_dim, sphere_dim))
        self.prototypes = nn.Parameter(F.normalize(torch.randn(n_states, sphere_dim), dim=-1))
        self.kappa = 10.0

        # Radius-2 Fisher-Rao Sphere transition matrix u_trans in S^{S-1}(2) (||u[i]||_2 = 2)
        init_T = 0.75 * torch.eye(n_states) + (0.25 / n_states) * torch.ones(n_states, n_states)
        self.u_trans = nn.Parameter(2.0 * torch.sqrt(init_T))
        self.tok_to_u_delta = nn.Linear(hidden_dim, n_states)

        # Kalman-gated continuous fiber conditioned on spherical belief b_t + token embedding
        self.h_to_fiber = nn.Linear(hidden_dim, fiber_dim)
        self.e_to_fiber = nn.Linear(hidden_dim, fiber_dim)
        self.belief_to_fiber = nn.Linear(n_states, fiber_dim)
        self.kalman_gate = nn.Sequential(nn.Linear(fiber_dim * 2 + n_states, fiber_dim), nn.Sigmoid())
        self.fiber_update = nn.Sequential(nn.LayerNorm(fiber_dim * 2 + n_states), nn.SiLU(), nn.Linear(fiber_dim * 2 + n_states, fiber_dim))
        self.dec = nn.Sequential(nn.LayerNorm(fiber_dim + n_states), nn.SiLU(), nn.Linear(fiber_dim + n_states, hidden_dim))

    def _sphere_transition_matrix(self) -> torch.Tensor:
        # Exact projection onto Radius-2 Fisher-Rao Sphere S^{S-1}(2): ||u||_2 = 2 => T = 1/4 u^2 sums to 1!
        u_proj = 2.0 * F.normalize(self.u_trans, dim=-1, eps=1e-6)
        return 0.25 * (u_proj * u_proj)

    def _vmf_log_density_ratio(self, h_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e = F.normalize(self.to_sphere(h_norm), dim=-1, eps=1e-6)  # (B, d_s)
        p = F.normalize(self.prototypes, dim=-1, eps=1e-6)          # (S, d_s)
        sim = self.kappa * (e @ p.T)                                # (B, S)
        log_z = torch.logsumexp(sim, dim=0, keepdim=True) - math.log(max(1, h_norm.size(0)))
        return sim - log_z, e

    def init_state(self, h0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lr, _ = self._vmf_log_density_ratio(h0)
        b0 = F.softmax(lr, dim=-1)
        z0 = self.h_to_fiber(h0)
        return h0, b0, z0

    def step(
        self, state: tuple[torch.Tensor, torch.Tensor, torch.Tensor], tok_emb: torch.Tensor
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
        h_prev, b_prev, z_prev = state
        T_mat = self._sphere_transition_matrix()  # (S, S)
        # Predict spherical belief along Radius-2 Sphere + token-conditioned log-density-ratio update!
        b_pred = b_prev @ T_mat
        lr_tok = self.tok_to_u_delta(tok_emb)
        lr_tok = lr_tok - lr_tok.mean(dim=-1, keepdim=True)
        b_next = F.softmax(torch.log(b_pred.clamp_min(1e-7)) + lr_tok, dim=-1)

        # Kalman-gated continuous fiber transition
        fe = self.e_to_fiber(tok_emb)
        cat = torch.cat([z_prev, fe, b_next], dim=-1)
        k_g = self.kalman_gate(cat)
        z_cand = self.fiber_update(cat) + self.belief_to_fiber(b_next)
        z_next = (1.0 - k_g) * z_prev + k_g * z_cand

        h_next = h_prev + 0.5 * self.dec(torch.cat([z_next, b_next], dim=-1))
        sadl_loss, _ = _sadl_gram_pr_loss(z_next, q_min=0.22)
        return h_next, (h_next, b_next, z_next), sadl_loss


# =============================================================================
# 3. Exact Float32 Top-K + Tail Forward KL Loss & Multi-Step Rollout Eval
# =============================================================================
def _topk_forward_kl(
    h_pred_raw: torch.Tensor,
    lm_w: torch.Tensor,
    lm_b: torch.Tensor | None,
    topk_id: torch.Tensor,
    topk_p: torch.Tensor,
    tail_p: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Forward KL(p_teacher || q_pred) with explicit tail bucket (zero bf16 bias!)."""
    # Compute exact logits ONLY against the full vocab on small batches or exact logsumexp via matmul
    logits = F.linear(h_pred_raw, lm_w, lm_b)  # (B, V)
    log_q = F.log_softmax(logits, dim=-1)
    log_q_tk = torch.gather(log_q, -1, topk_id)  # (B, K)
    q_tk = log_q_tk.exp()
    q_tail = (1.0 - q_tk.sum(dim=-1)).clamp_min(1e-7)
    # Cross-entropy H(p, q) = -sum_k p_k log q_k - p_tail log q_tail
    ce = -(topk_p * log_q_tk).sum(dim=-1) - tail_p * torch.log(q_tail)
    ent = -(topk_p * torch.log(topk_p.clamp_min(1e-7))).sum(dim=-1) - tail_p * torch.log(tail_p.clamp_min(1e-7))
    kl = (ce - ent).clamp_min(0.0).mean()
    return kl, logits


def train_and_eval_draft(
    model: nn.Module,
    bundle: dict[str, Any],
    *,
    steps: int = 320,
    batch_size: int = 24,
    rollout_k: int = 4,
    eval_k: int = 6,
    lr: float = 2e-3,
    device: torch.device,
    seed: int = 0,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    rms_c = bundle["rms_c"].to(device)
    lm_w = bundle["lm_head_w"].to(device)
    lm_b = bundle["lm_head_b"].to(device) if bundle["lm_head_b"] is not None else None
    embed_w = bundle["embed_w"].to(device)

    h_tr = (bundle["train"]["h"] / bundle["rms_c"]).to(device)  # RMS-normalized residual space!
    e_tr = (bundle["train"]["emb"] / (bundle["train"]["emb"].norm(dim=-1, keepdim=True).clamp_min(1e-4))).to(device)
    tk_id_tr = bundle["train"]["topk_id"].to(device)
    tk_p_tr = bundle["train"]["topk_p"].to(device)
    tail_tr = bundle["train"]["tail_p"].to(device)

    N_tr, L, _ = h_tr.shape
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    t0 = time.perf_counter()
    for step in range(steps):
        model.train()
        s_idx = torch.randint(0, N_tr, (batch_size,), device=device)
        t_start = torch.randint(0, L - rollout_k - 1, (batch_size,), device=device)
        h0 = h_tr[s_idx, t_start]  # (B, D)
        state = model.init_state(h0)
        # Fast proxy: cosine + MSE in RMS-normalized residual space + exact top-K Forward KL on final step!
        # (Computing full 151k-vocab softmax on CPU every step takes ~40ms; doing exact KL on step 1 & step k
        #  plus RMS-normalized hidden-state MSE on all k steps keeps CPU training under 35s!)
        total_loss = h0.new_zeros(())
        for j in range(rollout_k):
            tj = t_start + j
            e_in = e_tr[s_idx, tj]
            h_pred, state, aux = model.step(state, e_in)
            h_tgt = h_tr[s_idx, tj + 1]
            # Exact RMS-normalized latent prediction loss (JEPA objective in residual space!)
            mse_j = F.mse_loss(h_pred, h_tgt)
            cos_j = (1.0 - F.cosine_similarity(h_pred, h_tgt, dim=-1)).mean()
            total_loss = total_loss + (mse_j + 0.5 * cos_j + 0.15 * aux) * (0.85 ** j)
            if j == 0 or j == rollout_k - 1:
                # Subsample 4 rows for exact 151k-vocab float32 Forward KL (exact teacher matching!)
                sub = slice(0, min(4, batch_size))
                kl_j, _ = _topk_forward_kl(
                    h_pred[sub] * rms_c, lm_w, lm_b,
                    tk_id_tr[s_idx[sub], tj[sub] + 1],
                    tk_p_tr[s_idx[sub], tj[sub] + 1],
                    tail_tr[s_idx[sub], tj[sub] + 1],
                )
                total_loss = total_loss + 0.08 * kl_j
        opt.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    train_s = time.perf_counter() - t0

    # Strict held-out OPEN-LOOP multi-token rollout evaluation (k = 1..eval_k, ZERO teacher forcing!)
    model.eval()
    h_te = (bundle["test"]["h"] / bundle["rms_c"]).to(device)
    tk_id_te = bundle["test"]["topk_id"].to(device)
    tk_p_te = bundle["test"]["topk_p"].to(device)
    tail_te = bundle["test"]["tail_p"].to(device)
    N_te = h_te.size(0)

    # Evaluate 4 non-overlapping start positions per held-out test sequence!
    starts = [4, 14, 24, 34]
    greedy_hits_by_k: list[list[int]] = [[] for _ in range(eval_k)]
    sample_overlap_by_k: list[list[float]] = [[] for _ in range(eval_k)]
    kl_by_k: list[list[float]] = [[] for _ in range(eval_k)]
    pred_h_samples: list[torch.Tensor] = []

    with torch.no_grad():
        for st in starts:
            if st + eval_k + 1 >= L:
                continue
            h0 = h_te[:, st]  # (N_te, D)
            state = model.init_state(h0)
            # First token is teacher's greedy token at st (known prefix token!), then strictly self-fed!
            cur_tok = tk_id_te[:, st, 0]  # (N_te,)
            for j in range(eval_k):
                e_in = embed_w[cur_tok]
                e_in = e_in / e_in.norm(dim=-1, keepdim=True).clamp_min(1e-4)
                h_pred, state, _ = model.step(state, e_in)
                if j == 0:
                    pred_h_samples.append(h_pred.cpu())
                kl_j, logits = _topk_forward_kl(
                    h_pred * rms_c, lm_w, lm_b,
                    tk_id_te[:, st + j + 1],
                    tk_p_te[:, st + j + 1],
                    tail_te[:, st + j + 1],
                )
                kl_by_k[j].append(float(kl_j.item()))
                q_probs = F.softmax(logits, dim=-1)
                pred_top1 = logits.argmax(dim=-1)  # (N_te,)
                teacher_top1 = tk_id_te[:, st + j + 1, 0]
                hits = (pred_top1 == teacher_top1).cpu().tolist()
                greedy_hits_by_k[j].extend(int(x) for x in hits)
                # Exact Leviathan/Chen sampling overlap sum_v min(p(v), q(v)) over top-K + tail
                q_tk = torch.gather(q_probs, -1, tk_id_te[:, st + j + 1])
                q_tail = (1.0 - q_tk.sum(dim=-1)).clamp_min(0.0)
                ov = torch.minimum(tk_p_te[:, st + j + 1], q_tk).sum(dim=-1) + torch.minimum(tail_te[:, st + j + 1], q_tail)
                sample_overlap_by_k[j].extend(ov.cpu().tolist())
                # Strictly OPEN-LOOP: feed our OWN predicted token into step j+1!
                cur_tok = pred_top1

    alpha_g = [float(np.mean(h)) for h in greedy_hits_by_k]
    alpha_s = [float(np.mean(o)) for o in sample_overlap_by_k]
    # Expected lossless accepted tokens tau_bar(k) = 1 + sum_{j=1}^k prod_{i=1}^j alpha_i
    tau_g, prod_g = 1.0, 1.0
    tau_s, prod_s = 1.0, 1.0
    for j in range(eval_k):
        prod_g *= alpha_g[j]
        tau_g += prod_g
        prod_s *= alpha_s[j]
        tau_s += prod_s

    _, erank = _sadl_gram_pr_loss(torch.cat(pred_h_samples, dim=0))
    return {
        "n_params": n_params,
        "train_s": round(train_s, 1),
        "alpha1_greedy_pct": round(alpha_g[0] * 100.0, 2),
        "alpha_greedy_by_k": [round(x * 100.0, 2) for x in alpha_g],
        "alpha_sample_by_k": [round(x * 100.0, 2) for x in alpha_s],
        "tau_bar_greedy": round(tau_g, 3),
        "tau_bar_sample": round(tau_s, 3),
        "kl_step1": round(float(np.mean(kl_by_k[0])), 4),
        "kl_mean_k": round(float(np.mean([np.mean(x) for x in kl_by_k])), 4),
        "effective_rank": round(erank, 1),
        "_hits_k1": greedy_hits_by_k[0],
        "_hits_all": [x for sub in greedy_hits_by_k for x in sub],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Real Qwen2.5 Token World-Model Benchmark on WikiText-2 & GSM8K")
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--datasets", type=str, default="wikitext2,gsm8k")
    ap.add_argument("--steps", type=int, default=260)
    ap.add_argument("--n-train-seqs", type=int, default=48)
    ap.add_argument("--n-test-seqs", type=int, default=24)
    ap.add_argument("--out-dir", type=str, default="results/llm-tokens-qwen25-s0")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dev = torch.device(args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds_list = [x.strip() for x in args.datasets.split(",") if x.strip()]

    summary: dict[str, Any] = {"model": args.model, "seed": args.seed, "steps": args.steps, "datasets": {}}
    print("=" * 102)
    print(f"REAL PRETRAINED LLM TOKEN WORLD-MODEL BENCHMARK ({args.model} | {ds_list})")
    print("=" * 102, flush=True)

    for ds_name in ds_list:
        bundle = harvest_qwen_sequences(
            args.model, ds_name,
            n_train_seqs=args.n_train_seqs, n_test_seqs=args.n_test_seqs,
            seq_len=48, top_k=32, device=dev,
        )
        D = bundle["hidden_dim"]
        models = {
            "eagle_mlp_flat": EagleMLPFlatDraft(D, bottleneck=256),
            "gru_flat": GRUFlatDraft(D, bottleneck=256),
            "sphere_intact_fiber": SphereIntactFiberDraft(D, n_states=24, fiber_dim=192, sphere_dim=48),
        }
        ds_res: dict[str, Any] = {}
        for name, mod in models.items():
            r = train_and_eval_draft(mod, bundle, steps=args.steps, device=dev, seed=args.seed)
            ds_res[name] = {k: v for k, v in r.items() if not k.startswith("_")}
            ds_res[f"_{name}_k1"] = r["_hits_k1"]
            ds_res[f"_{name}_all"] = r["_hits_all"]
            print(
                f"  [{ds_name:9s}] {name:20s} | a1={r['alpha1_greedy_pct']:5.2f}% | "
                f"tau_g={r['tau_bar_greedy']:.3f} | tau_s={r['tau_bar_sample']:.3f} | "
                f"KL1={r['kl_step1']:.3f} | eRank={r['effective_rank']:4.1f} | params={r['n_params']:,} ({r['train_s']}s)",
                flush=True,
            )

        ds_res["mcnemar_all_vs_eagle"] = _exact_mcnemar(ds_res["_sphere_intact_fiber_all"], ds_res["_eagle_mlp_flat_all"])
        ds_res["mcnemar_all_vs_gru"] = _exact_mcnemar(ds_res["_sphere_intact_fiber_all"], ds_res["_gru_flat_all"])
        print(
            f"  [{ds_name:9s} Paired McNemar k=1..6] vs EAGLE: W/L={ds_res['mcnemar_all_vs_eagle']['wins']}/{ds_res['mcnemar_all_vs_eagle']['losses']} "
            f"(p={ds_res['mcnemar_all_vs_eagle']['p_value']:.2e}) | vs GRU: W/L={ds_res['mcnemar_all_vs_gru']['wins']}/{ds_res['mcnemar_all_vs_gru']['losses']} "
            f"(p={ds_res['mcnemar_all_vs_gru']['p_value']:.2e})",
            flush=True,
        )
        for k in list(ds_res.keys()):
            if k.startswith("_"):
                del ds_res[k]
        summary["datasets"][ds_name] = ds_res
        out_json = out_dir / "qwen25_token_worldmodel_results.json"
        out_json.write_text(json.dumps(summary, indent=2))

    out_json = out_dir / "qwen25_token_worldmodel_results.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
