#!/usr/bin/env python3
"""Sphere-INTACT Phase 2 Live Harness for `vanwayplus/open_solved_jepa` Benchmarks.

Strictly apples-to-apples, single-factor controlled ablation runner that hooks directly
into a local clone of `vanwayplus/open_solved_jepa` (and its `third_party/SADL` submodule)
to benchmark Sphere-INTACT against open_solved_jepa V0 on all three real 3D MuJoCo suites:

  1. `--suite bidir3d`:
     Real 3D MuJoCo RGB Emergent Zero-Shot Antonym Reversal (ZERO W_lex templates, 0 GB download).
     Freezes ONE identical Stage-1 Pure-VA JEPA manifold and evaluates:
       - `v0_centered_linear`    (upstream bias-free centered linear)
       - `v0_centered_bilinear`  (upstream CenteredTangentAlignHead, 75.0% V0 baseline)
       - `sphere_gauge_linear`   (SphereGaugeTangentHead: exact Cayley SO(D) gauge, no bilinear)
       - `sphere_gauge_bilinear` (SphereGaugeTangentHead: zero-init bilinear + Cayley SO(D) gauge)
       - `pos_only_control`      (positive-only sanity control)
     with exact paired McNemar statistics across all 5 held-out test pairs.

  2. `--suite libero10` / `--suite libero40` (or `--suites libero_10,libero_spatial,...`):
     Official 20-shot 3D LIBERO MuJoCo Closed-Loop Evaluation (`OffScreenRenderEnv`).
     Same 20 training demos/task, same training budget, same held-out initial states (`demo_20+`):
       - `v0_platonic_intact`       (exact upstream V0: M=1, memoryless CenteredTangentAlignHead)
       - `v0_plus_s2_zero_retrain`  (same V0 weights + System 2 SphereSubgoalPhaseMemory + ARPredictor)
       - `sphere_m4_direct`         (+ M=4 Causal Multimodal Actor + 1-pass ARPredictor Direct-M4)
       - `sphere_full_s2_m4_gauge`  (+ SphereGaugeTangentHead SO(D) + Phase Memory + M=4 Direct-M4)

  3. `--suite bimanual`:
     3-Camera 14-DoF Bimanual Red-Block Handoff & Mid-Air Yank (0 GB download).
     Exact same 28 collected demos & 750 training steps, paired on identical held-out seeds:
       - `v0_bimanual_intact`       (exact upstream TriCamBimanualINTACT: M=1, memoryless)
       - `v0_bimanual_plus_s2`      (same V0 weights + System 2 6-stage Phase Memory + ARPredictor)
       - `sphere_bimanual_m4_s2`    (+ M=4 Multimodal Actor + Phase-Conditioned Tangent + S2 Memory)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .platonic_refiner import OrthogonalProcrustesRefiner
from .sphere_open_solved import (
    SphereGaugeTangentHead,
    SphereMultimodalDirectActor,
    SphereSubgoalPhaseMemory,
)


# =====================================================================
# Shared Statistical, GPU Fast-Path, Platonic Self-Gate & Path Utilities
# =====================================================================

def _configure_fast_cuda(device: torch.device) -> None:
    """Enable TF32 + cuDNN autotuner on Ampere/Hopper/Blackwell GPUs (zero accuracy loss)."""
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")


def _make_adamw(params: Any, lr: float, weight_decay: float, device: torch.device) -> torch.optim.AdamW:
    """Use single-kernel fused AdamW on CUDA when available (~10% free step speedup)."""
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=True)
        except Exception:
            pass
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def _extract_text_features_tensor(out: Any) -> torch.Tensor:
    """Unwrap SigLIP/CLIP `get_text_features` output across transformers v4 (Tensor) and v5 (ModelOutput)."""
    if torch.is_tensor(out):
        return out
    for attr in ("text_embeds", "pooler_output", "last_hidden_state"):
        val = getattr(out, attr, None)
        if torch.is_tensor(val):
            return val[:, 0] if val.ndim == 3 else val
    if isinstance(out, (tuple, list)) and len(out) > 0:
        if len(out) > 1 and torch.is_tensor(out[1]) and out[1].ndim == 2:
            return out[1]
        if torch.is_tensor(out[0]):
            return out[0][:, 0] if out[0].ndim == 3 else out[0]
    raise TypeError(f"Unsupported get_text_features output type: {type(out)}")


def _patch_siglip_get_text_features(model: Any) -> None:
    """Wrap `model.get_text_features` in-place so upstream callers always receive a Tensor (transformers v4 & v5)."""
    orig = getattr(model, "get_text_features", None)
    if orig is None or getattr(orig, "_sphere_unwrapped", False):
        return

    def _wrapped(*args: Any, **kwargs: Any) -> torch.Tensor:
        return _extract_text_features_tensor(orig(*args, **kwargs))

    _wrapped._sphere_unwrapped = True  # type: ignore[attr-defined]
    model.get_text_features = _wrapped


def _patch_robosuite_mujoco_compat() -> None:
    """Guard robosuite 1.4.1 against MuJoCo >= 3.12 pybind11 enum comparison & warn on >= 3.10 qM break."""
    try:
        import mujoco
        from robosuite.utils.binding_utils import MjModel  # type: ignore
    except Exception:
        return

    ver_parts = tuple(int(p) for p in str(getattr(mujoco, "__version__", "0.0.0")).split(".")[:2] if p.isdigit())
    if ver_parts >= (3, 10):
        print(
            f"[compat WARNING] mujoco=={mujoco.__version__} detected with robosuite 1.4.1 "
            "(MuJoCo >= 3.10 removes MjData.qM and >= 3.12 breaks mjtJoint enum eq; recommended: mujoco==3.3.7).",
            flush=True,
        )

    if getattr(MjModel.get_joint_qpos_addr, "_sphere_patched", False):
        return

    def _safe_qpos_addr(self: Any, name: str):
        joint_id = self.joint_name2id(name)
        joint_type = int(self.jnt_type[joint_id])
        joint_addr = self.jnt_qposadr[joint_id]
        if joint_type == int(mujoco.mjtJoint.mjJNT_FREE):
            ndim = 7
        elif joint_type == int(mujoco.mjtJoint.mjJNT_BALL):
            ndim = 4
        else:
            assert joint_type in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
            ndim = 1
        return joint_addr if ndim == 1 else (joint_addr, joint_addr + ndim)

    def _safe_qvel_addr(self: Any, name: str):
        joint_id = self.joint_name2id(name)
        joint_type = int(self.jnt_type[joint_id])
        joint_addr = self.jnt_dofadr[joint_id]
        if joint_type == int(mujoco.mjtJoint.mjJNT_FREE):
            ndim = 6
        elif joint_type == int(mujoco.mjtJoint.mjJNT_BALL):
            ndim = 3
        else:
            assert joint_type in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
            ndim = 1
        return joint_addr if ndim == 1 else (joint_addr, joint_addr + ndim)

    _safe_qpos_addr._sphere_patched = True  # type: ignore[attr-defined]
    _safe_qvel_addr._sphere_patched = True  # type: ignore[attr-defined]
    MjModel.get_joint_qpos_addr = _safe_qpos_addr
    MjModel.get_joint_qvel_addr = _safe_qvel_addr


@torch.no_grad()
def fit_self_gated_platonic_refiner(
    z_pred_by_ep: list[torch.Tensor],
    z_true_by_ep: list[torch.Tensor],
    *,
    rank_k: int = 16,
    min_mse_ratio: float = 0.85,
) -> tuple[OrthogonalProcrustesRefiner | None, dict[str, Any]]:
    """Fit episode-disjoint closed-form rank-k Platonic RolloutSelfRefiner (0.05s, v9.6.2 0.85 gate).

    Splits training episodes 80/20 (zero episode overlap), fits a 1-SVD orthogonal Procrustes
    refiner on the 80% split, and activates ONLY if held-out 20% validation MSE drops by
    >= (1 - min_mse_ratio) (15% by default) — guaranteed zero harm on already-exact predictors.
    """
    n_eps = min(len(z_pred_by_ep), len(z_true_by_ep))
    if n_eps < 5:
        return None, {"active": False, "reason": "too_few_episodes", "n_episodes": n_eps}

    n_tr = max(2, int(round(0.8 * n_eps)))
    xp_tr = torch.cat([z.detach().float().cpu() for z in z_pred_by_ep[:n_tr]], dim=0)
    yt_tr = torch.cat([z.detach().float().cpu() for z in z_true_by_ep[:n_tr]], dim=0)
    xp_va = torch.cat([z.detach().float().cpu() for z in z_pred_by_ep[n_tr:]], dim=0)
    yt_va = torch.cat([z.detach().float().cpu() for z in z_true_by_ep[n_tr:]], dim=0)
    if xp_tr.size(0) < 16 or xp_va.size(0) < 4:
        return None, {"active": False, "reason": "too_few_samples"}

    D = int(xp_tr.size(-1))
    eff_k = min(int(rank_k), D, max(2, xp_tr.size(0) // 4))
    ref = OrthogonalProcrustesRefiner(latent_dim=D, allow_scale=True, rank_k=eff_k)
    ref.fit(xp_tr, yt_tr)

    raw_mse = float(F.mse_loss(xp_va, yt_va).item())
    ref_pred_va = ref(xp_va)
    ref_mse = float(F.mse_loss(ref_pred_va, yt_va).item())
    ratio = ref_mse / max(raw_mse, 1e-8)
    raw_cos = float(F.cosine_similarity(xp_va, yt_va, dim=-1).mean().item())
    ref_cos = float(F.cosine_similarity(ref_pred_va, yt_va, dim=-1).mean().item())
    active = bool(ratio <= float(min_mse_ratio))
    info = {
        "active": active,
        "mse_ratio": round(ratio, 4),
        "raw_val_mse": round(raw_mse, 5),
        "ref_val_mse": round(ref_mse, 5),
        "raw_val_cos": round(raw_cos, 4),
        "ref_val_cos": round(ref_cos, 4),
        "rank_k": eff_k,
        "min_mse_ratio": float(min_mse_ratio),
    }
    return (ref if active else None), info


def paired_mcnemar(hits_a: list[float] | np.ndarray, hits_b: list[float] | np.ndarray) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test comparing Arm A against Baseline B."""
    a = np.asarray(hits_a, dtype=np.float64) > 0.5
    b = np.asarray(hits_b, dtype=np.float64) > 0.5
    assert a.shape == b.shape, f"Shape mismatch: {a.shape} vs {b.shape}"
    wins = int(np.sum(a & (~b)))
    losses = int(np.sum((~a) & b))
    n_disc = wins + losses
    if n_disc == 0:
        p_val = 1.0
    else:
        k = min(wins, losses)
        tail = sum(math.comb(n_disc, i) for i in range(k + 1)) * (0.5 ** n_disc)
        p_val = float(min(1.0, 2.0 * tail))
    return {
        "n": int(len(a)),
        "rate_a": round(float(a.mean()), 4),
        "rate_b": round(float(b.mean()), 4),
        "delta_pts": round(float((a.mean() - b.mean()) * 100.0), 2),
        "wins": wins,
        "losses": losses,
        "mcnemar_p": float(f"{p_val:.4e}"),
    }


def attach_open_solved_repo(osj_repo: str | Path) -> Path:
    """Add `open_solved_jepa/src` and `third_party/SADL/src/model` to `sys.path`."""
    root = Path(osj_repo).resolve()
    src_dir = root / "src"
    sadl_dir = root / "third_party" / "SADL" / "src" / "model"
    if not src_dir.is_dir():
        raise FileNotFoundError(
            f"open_solved_jepa/src not found at {src_dir}. "
            f"Clone https://github.com/vanwayplus/open_solved_jepa and pass --osj-repo."
        )
    for p in (str(sadl_dir), str(src_dir)):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    return root


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int = 50, min_lr_scale: float = 0.05) -> float:
    """Cosine decay with linear warmup (identical to open_solved_jepa/src/train.py, zero hydra dep)."""
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    prog = min(max(prog, 0.0), 1.0)
    return base_lr * (min_lr_scale + (1.0 - min_lr_scale) * 0.5 * (1.0 + math.cos(math.pi * prog)))


def _seed_everything(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =====================================================================
# Suite 1: Real 3D MuJoCo RGB Emergent Zero-Shot Antonym Reversal
# =====================================================================

def run_bidir3d_suite(
    osj_repo: Path,
    out_json: Path,
    *,
    seed: int = 2026,
    va_steps: int = 1400,
    align_steps: int = 1200,
    eval_episodes: int = 16,
    device_str: str = "cuda",
) -> dict[str, Any]:
    """Run controlled zero-W_lex 3D MuJoCo emergent reversal on ONE frozen Pure-VA JEPA."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    attach_open_solved_repo(osj_repo)

    from transformers import AutoModel, AutoProcessor
    import bidirectional_emergent_reversal as ber  # type: ignore
    from cka_losses import OfficialSADLRegularizer, effective_rank, linear_cka  # type: ignore
    from models import CenteredTangentAlignHead  # type: ignore

    t0 = time.time()
    ber.seed_everything(seed)
    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    _configure_fast_cuda(device)

    # 1. Load frozen SigLIP (zero hand-written templates)
    local_siglip = osj_repo / "models" / "siglip-base-patch16-224"
    siglip_id = str(local_siglip) if local_siglip.exists() else "google/siglip-base-patch16-224"
    print(f"[bidir3d] Loading frozen SigLIP ({siglip_id}) on {device}...", flush=True)
    proc = AutoProcessor.from_pretrained(siglip_id)
    siglip = AutoModel.from_pretrained(siglip_id).to(device).eval()
    _patch_siglip_get_text_features(siglip)
    text_cache: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def encode_texts(texts: list[str]) -> torch.Tensor:
        missing = sorted(set(t for t in texts if t not in text_cache))
        if missing:
            inp = proc(text=missing, padding="max_length", truncation=True, return_tensors="pt").to(device)
            feats = F.normalize(_extract_text_features_tensor(siglip.get_text_features(**inp)).float(), dim=-1)
            for t, f in zip(missing, feats):
                text_cache[t] = f
        return torch.stack([text_cache[t] for t in texts], dim=0)

    # 2. Collect unlabeled Pure-VA 3D MuJoCo RGB play transitions & freeze Stage 1 JEPA
    env = ber.Tabletop3DEnv(img_size=128)
    print("[bidir3d] Collecting Pure-VA 3D MuJoCo RGB play trajectories (ZERO text)...", flush=True)
    va_data = ber.collect_pure_va_play_data(env, n_episodes_per_obj=45, ep_len=10, seed=seed)
    n_va = len(va_data["act"])

    jepa = ber.PureVAJEPA3D(embed_dim=128, action_dim=4).to(device)
    sadl_reg = OfficialSADLRegularizer(sigreg_weight=0.04, sadl_weight=0.04).to(device)
    opt_va = _make_adamw(jepa.parameters(), lr=1e-3, weight_decay=1e-3, device=device)

    # Pre-stage ~265 MB uint8 play transitions straight on GPU (zero PCIe copy inside 1,400-step loop!)
    data_dev = device if device.type == "cuda" else torch.device("cpu")
    img0_va = torch.from_numpy(va_data["img0"]).to(data_dev)
    pr0_va = torch.from_numpy(va_data["pr0"]).to(data_dev)
    img1_va = torch.from_numpy(va_data["img1"]).to(data_dev)
    pr1_va = torch.from_numpy(va_data["pr1"]).to(data_dev)
    act_va = torch.from_numpy(va_data["act"]).to(data_dev)
    prev_va = torch.from_numpy(va_data["prev_act"]).to(data_dev)

    use_amp = device.type == "cuda"
    jepa.train()
    for step in range(va_steps):
        idx = torch.randint(0, n_va, (128,), device=data_dev)
        i0 = img0_va[idx]
        p0 = pr0_va[idx]
        i1 = img1_va[idx]
        p1 = pr1_va[idx]
        ac = act_va[idx]
        pa = prev_va[idx]

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            h0, z0 = jepa.encode(i0, p0)
            h1, z1 = jepa.encode(i1, p1)
            h_seq = torch.stack([h0, h1], dim=1)
            z_seq = torch.stack([z0, z1], dim=1)

            a_emb = jepa.action_encoder(ac[:, None, :])[:, 0]
            z1_pred = jepa.fwd_pred(torch.cat([z0, a_emb], dim=-1))
            loss_fwd = F.mse_loss(z1_pred.float(), z1.float())
            loss_reg = sadl_reg(h_seq, z_seq)["loss"]

            dz = (z1 - z0).float()
            pa_emb = jepa.action_encoder(pa[:, None, :])[:, 0]
            mean_a, log_std = jepa.intent_actor(z0.float(), dz, pa_emb.float())
            loss_inv = (
                0.2 * (0.5 * ((ac.float() - mean_a).square() * torch.exp(-2.0 * log_std) + 2.0 * log_std).mean())
                + 2.5 * F.smooth_l1_loss(mean_a, ac.float(), beta=0.02)
            )
            mean_rev, _ = jepa.intent_actor(z1.detach().float(), -dz.detach(), a_emb.detach().float())
            loss_rev = 0.8 * F.smooth_l1_loss(mean_rev, -ac.float(), beta=0.02)
            loss = loss_fwd + loss_reg + loss_inv + loss_rev

        opt_va.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(jepa.parameters(), 1.0)
        opt_va.step()
        if (step + 1) % 350 == 0 or step == va_steps - 1:
            mae = (mean_a.detach() - ac.float()).abs().mean().item()
            print(f"[bidir3d Stage1] step {step+1:4d}/{va_steps} | loss={loss.item():.4f} inv_mae={mae:.4f}", flush=True)

    jepa.eval()
    for p in jepa.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        s_idx = torch.arange(min(512, n_va))
        h_chk, z0_chk = jepa.encode(img0_va[s_idx].to(device), pr0_va[s_idx].to(device))
        _, z1_chk = jepa.encode(img1_va[s_idx].to(device), pr1_va[s_idx].to(device))
        pred_chk = jepa.predict_action(z0_chk, z1_chk - z0_chk, prev_va[s_idx].to(device))
        va_inv_mae = float((pred_chk - act_va[s_idx].to(device)).abs().mean().item())
        va_h_rank = float(effective_rank(h_chk))
        va_z_rank = float(effective_rank(z0_chk))
    print(f"[bidir3d] Stage1 FROZEN: inv_mae={va_inv_mae:.4f} h_rank={va_h_rank:.1f} z_rank={va_z_rank:.1f}", flush=True)

    # 3. Collect real 3D task demos (identical for all Stage-2 heads)
    bidir_demos = ber.collect_task_demos(env, ber.TRAIN_BIDIR, demos_per_task=16, ep_len=8, seed=seed + 1)
    pos_demos = ber.collect_task_demos(env, ber.TRAIN_POS_ONLY, demos_per_task=16, ep_len=8, seed=seed + 2)

    @torch.no_grad()
    def encode_demo_transitions(demos: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n = len(demos["texts"])
        z0_list, z1_list = [], []
        for i in range(0, n, 256):
            _, z0 = jepa.encode(
                torch.from_numpy(demos["img0"][i : i + 256]).to(device),
                torch.from_numpy(demos["pr0"][i : i + 256]).to(device),
            )
            _, z1 = jepa.encode(
                torch.from_numpy(demos["img1"][i : i + 256]).to(device),
                torch.from_numpy(demos["pr1"][i : i + 256]).to(device),
            )
            z0_list.append(z0.float())
            z1_list.append(z1.float())
        z0_all = torch.cat(z0_list, dim=0)
        dz_all = torch.cat(z1_list, dim=0) - z0_all
        txt_all = encode_texts(demos["texts"])
        e_mean = encode_texts(sorted(set(demos["texts"]))).mean(dim=0)
        return z0_all, dz_all, txt_all, e_mean

    z0_bi, dz_bi, txt_bi, emean_bi = encode_demo_transitions(bidir_demos)
    z0_po, dz_po, txt_po, emean_po = encode_demo_transitions(pos_demos)

    # Pre-sample EXACT shared initial 3D states so all arms are strictly paired per episode!
    eval_rng = np.random.default_rng(seed + 999)
    shared_inits: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    for spec in ber.TEST_PAIRS:
        oi = ber.OBJ_IDX[spec["obj"]]
        bz = env.OBJ_BASE_Z[oi]
        inits = []
        for _ in range(eval_episodes):
            init_obj = np.array(
                [eval_rng.uniform(-0.08, 0.08), eval_rng.uniform(-0.06, 0.06), bz + eval_rng.uniform(0.01, 0.04)],
                dtype=np.float32,
            )
            init_eef = init_obj + np.array([0.0, 0.0, 0.055], dtype=np.float32)
            inits.append((init_eef, init_obj))
        shared_inits[spec["key"]] = inits

    def train_and_eval_arm(
        name: str,
        arch: str,
        z0_tr: torch.Tensor,
        dz_tr: torch.Tensor,
        txt_tr: torch.Tensor,
        e_mean: torch.Tensor,
    ) -> dict[str, Any]:
        ber.seed_everything(seed + 100)
        if arch == "v0_centered_linear":
            head: nn.Module = nn.Linear(768, 128, bias=False).to(device)
            def pred_m(z_in: torch.Tensor, e_in: torch.Tensor) -> torch.Tensor:
                return head(F.normalize(e_in.float(), dim=-1) - e_mean[None])
        elif arch == "v0_centered_bilinear":
            head = CenteredTangentAlignHead(siglip_dim=768, latent_dim=128, fiber_rank=16, text_mean=e_mean).to(device)
            def pred_m(z_in: torch.Tensor, e_in: torch.Tensor) -> torch.Tensor:
                mh, _ = head(z_in, e_in, detach_state=True)
                return mh
        elif arch == "sphere_gauge_linear":
            head = SphereGaugeTangentHead(
                siglip_dim=768, latent_dim=128, fiber_rank=8, n_charts=8, gauge_rank=4,
                text_mean=e_mean, use_gauge=True, use_phase_cond=False, use_bilinear=False,
                normalize_input=True,
            ).to(device)
            head.init_charts_from_latents(z0_tr)
            def pred_m(z_in: torch.Tensor, e_in: torch.Tensor) -> torch.Tensor:
                mh, _ = head(z_in, e_in, detach_state=True)
                return mh
        elif arch == "sphere_gauge_bilinear":
            head = SphereGaugeTangentHead(
                siglip_dim=768, latent_dim=128, fiber_rank=16, n_charts=8, gauge_rank=4,
                text_mean=e_mean, use_gauge=True, use_phase_cond=False, use_bilinear=True,
                normalize_input=True,
            ).to(device)
            head.init_charts_from_latents(z0_tr)
            def pred_m(z_in: torch.Tensor, e_in: torch.Tensor) -> torch.Tensor:
                mh, _ = head(z_in, e_in, detach_state=True)
                return mh
        else:
            raise ValueError(arch)

        opt = _make_adamw(head.parameters(), lr=1e-3, weight_decay=1e-2, device=device)
        n_tr = len(z0_tr)
        head.train()
        for _ in range(align_steps):
            idx = torch.randint(0, n_tr, (256,), device=device)
            m_hat = pred_m(z0_tr[idx], txt_tr[idx])
            tgt = dz_tr[idx]
            loss_cos = (1.0 - F.cosine_similarity(m_hat, tgt, dim=-1)).mean()
            loss_cka = 1.0 - linear_cka(m_hat, tgt)
            loss_l1 = F.smooth_l1_loss(m_hat, tgt, beta=0.05)
            loss_curv = 0.15 * head.gauge_curvature_loss() if isinstance(head, SphereGaugeTangentHead) else 0.0
            loss = loss_cos + 0.6 * loss_cka + 2.0 * loss_l1 + loss_curv
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        head.eval()

        per_pair: dict[str, Any] = {}
        aligned_both_rates = []
        all_aligned_both_hits: list[float] = []
        all_5_both_hits: list[float] = []

        for spec in ber.TEST_PAIRS:
            oi = ber.OBJ_IDX[spec["obj"]]
            ep, en = encode_texts([spec["pos_prompt"], spec["neg_prompt"]])
            vp_gt = np.array(spec["v_pos"], dtype=np.float32)
            vn_gt = np.array(spec["v_neg"], dtype=np.float32)

            rev_hits, both_hits, disp_coss, pos_coss, neg_coss = [], [], [], [], []
            for init_eef, init_obj in shared_inits[spec["key"]]:
                disps = []
                for e_u in (ep, en):
                    rgb, pr = env.set_state(oi, init_eef, init_obj, 0.5)
                    p_start = env.eef_xyz.copy()
                    prev_a = np.zeros(4, dtype=np.float32)
                    for _ in range(14):
                        img_t = torch.from_numpy(np.transpose(rgb, (2, 0, 1))[None]).to(device)
                        pr_t = torch.from_numpy(pr[None]).to(device)
                        pa_t = torch.from_numpy(prev_a[None]).to(device)
                        with torch.no_grad():
                            _, z_t = jepa.encode(img_t, pr_t)
                            m_h = pred_m(z_t, e_u[None])
                            a = jepa.predict_action(z_t, m_h, pa_t)[0].cpu().numpy()
                        rgb, pr = env.step(a)
                        prev_a = a
                    disps.append(env.eef_xyz - p_start)

                dp, dn = disps[0], disps[1]
                dc = float(np.dot(dp, dn) / (np.linalg.norm(dp) * np.linalg.norm(dn) + 1e-8))
                cp = float(np.dot(dp, vp_gt) / (np.linalg.norm(dp) * np.linalg.norm(vp_gt) + 1e-8))
                cn = float(np.dot(dn, vn_gt) / (np.linalg.norm(dn) * np.linalg.norm(vn_gt) + 1e-8))
                rev_hits.append(float(dc < 0.0))
                both_hits.append(float(cp > 0.35 and cn > 0.35))
                disp_coss.append(dc)
                pos_coss.append(cp)
                neg_coss.append(cn)

            per_pair[spec["key"]] = {
                "label": spec["label"],
                "n_episodes": eval_episodes,
                "closed_loop_rev_rate": round(float(np.mean(rev_hits)), 4),
                "closed_loop_both_right_3d": round(float(np.mean(both_hits)), 4),
                "mean_3d_disp_cos": round(float(np.mean(disp_coss)), 4),
                "mean_pos_gt_cos": round(float(np.mean(pos_coss)), 4),
                "mean_neg_gt_cos": round(float(np.mean(neg_coss)), 4),
                "both_hits": [int(x) for x in both_hits],
            }
            all_5_both_hits.extend(both_hits)
            if spec["key"] != "orthogonal_boundary_raise_lower":
                aligned_both_rates.append(float(np.mean(both_hits)))
                all_aligned_both_hits.extend(both_hits)

        macro_4 = round(float(np.mean(aligned_both_rates)), 4)
        macro_5 = round(float(np.mean(all_5_both_hits)), 4)
        print(
            f"\n[bidir3d] {name:24s} | 4-pair macro={macro_4*100:5.1f}% | 5-pair macro={macro_5*100:5.1f}%",
            flush=True,
        )
        for k, r in per_pair.items():
            print(
                f"    {r['label']:46s} | BOTH_RIGHT={r['closed_loop_both_right_3d']*100:5.1f}% "
                f"| rev={r['closed_loop_rev_rate']*100:5.1f}% | cos={r['mean_3d_disp_cos']:+.3f}",
                flush=True,
            )
        return {
            "arch": arch,
            "macro_4_aligned_both_right_3d": macro_4,
            "macro_5_all_both_right_3d": macro_5,
            "aligned_both_hits": [int(x) for x in all_aligned_both_hits],
            "all_5_both_hits": [int(x) for x in all_5_both_hits],
            "pairs": per_pair,
        }

    models_out: dict[str, Any] = {
        "v0_centered_linear": train_and_eval_arm("v0_centered_linear", "v0_centered_linear", z0_bi, dz_bi, txt_bi, emean_bi),
        "v0_centered_bilinear": train_and_eval_arm("v0_centered_bilinear", "v0_centered_bilinear", z0_bi, dz_bi, txt_bi, emean_bi),
        "sphere_gauge_linear": train_and_eval_arm("sphere_gauge_linear", "sphere_gauge_linear", z0_bi, dz_bi, txt_bi, emean_bi),
        "sphere_gauge_bilinear": train_and_eval_arm("sphere_gauge_bilinear", "sphere_gauge_bilinear", z0_bi, dz_bi, txt_bi, emean_bi),
        "pos_only_control": train_and_eval_arm("pos_only_control", "v0_centered_linear", z0_po, dz_po, txt_po, emean_po),
    }
    env.close()

    # Exact paired McNemar stats vs V0 centered_bilinear (and vs centered_linear)
    paired_stats: dict[str, Any] = {}
    for arm in ("sphere_gauge_linear", "sphere_gauge_bilinear"):
        paired_stats[f"{arm}_vs_v0_bilinear_4pair"] = paired_mcnemar(
            models_out[arm]["aligned_both_hits"], models_out["v0_centered_bilinear"]["aligned_both_hits"]
        )
        paired_stats[f"{arm}_vs_v0_bilinear_5pair"] = paired_mcnemar(
            models_out[arm]["all_5_both_hits"], models_out["v0_centered_bilinear"]["all_5_both_hits"]
        )
        paired_stats[f"{arm}_vs_v0_linear_4pair"] = paired_mcnemar(
            models_out[arm]["aligned_both_hits"], models_out["v0_centered_linear"]["aligned_both_hits"]
        )

    payload = {
        "suite": "bidir3d",
        "benchmark": "open_solved_jepa 3D MuJoCo RGB Emergent Reversal (ZERO W_lex Templates)",
        "protocol": {
            "seed": seed,
            "va_steps": va_steps,
            "align_steps": align_steps,
            "eval_episodes_per_pair": eval_episodes,
            "w_lex_templates_used": False,
            "va_inv_mae": round(va_inv_mae, 4),
            "va_h_rank": round(va_h_rank, 2),
            "va_z_rank": round(va_z_rank, 2),
        },
        "paired_mcnemar": paired_stats,
        "models": models_out,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\n[bidir3d] Saved -> {out_json} ({payload['elapsed_sec']}s)", flush=True)
    print("[bidir3d] Paired McNemar:", json.dumps(paired_stats, indent=2), flush=True)
    return payload


# =====================================================================
# Suite 2: Official 20-Shot LIBERO-10 / LIBERO-40 Controlled Ablations
# =====================================================================

class SphereLiberoJEPA(nn.Module):
    """Controlled Sphere-INTACT wrapper around upstream `UnifiedPlatonicJEPA`.

    Shares the EXACT same `DualViewSpatialEncoder` (ResNet-18 + SpatialSoftmax),
    official `SADL` `MLP` projector, `ARPredictor`, and `Embedder` as `open_solved_jepa` V0,
    with clean single-factor ablations:
      - `arm == "v0_platonic_intact"`: exact upstream V0 (`M=1`, `CenteredTangentAlignHead`).
      - `arm == "sphere_m4_direct"`:   upgrades ONLY actor -> `SphereMultimodalDirectActor(M=4)` + Direct-M4.
      - `arm == "sphere_full_s2_m4_gauge"`: `SphereGaugeTangentHead(SO(D), phase_cond)` + `M=4` + S2 Phase Memory.
    """

    def __init__(
        self,
        base_model: nn.Module,
        *,
        arm: str,
        text_mean: torch.Tensor,
        n_modes: int = 4,
        n_charts: int = 16,
        gauge_rank: int = 4,
    ) -> None:
        super().__init__()
        self.arm = arm
        self.base = base_model
        self.embed_dim = int(base_model.embed_dim)
        self.chunk_steps = int(base_model.chunk_steps)
        self.single_act_dim = int(base_model.single_act_dim)
        self.action_dim = int(base_model.action_dim)
        self.history_size = int(base_model.history_size)

        self.use_m4 = arm in ("sphere_m4_direct", "sphere_full_s2_m4_gauge")
        self.use_gauge = arm == "sphere_full_s2_m4_gauge"

        if self.use_m4:
            self.m4_actor = SphereMultimodalDirectActor(
                embed_dim=self.embed_dim,
                action_emb_dim=self.embed_dim,
                action_dim=self.action_dim,
                n_modes=n_modes,
                hidden_dim=1024,
                depth=3,
            )
        else:
            self.m4_actor = None

        if self.use_gauge:
            self.gauge_head = SphereGaugeTangentHead(
                siglip_dim=768,
                latent_dim=self.embed_dim,
                fiber_rank=16,
                n_charts=n_charts,
                gauge_rank=gauge_rank,
                text_mean=text_mean,
                use_gauge=True,
                use_phase_cond=True,
                use_bilinear=True,
                normalize_input=True,
            )
        else:
            self.gauge_head = None

    def encode_sequence(self, av: torch.Tensor, wr: torch.Tensor, pr: torch.Tensor):
        return self.base.encode_sequence(av, wr, pr)

    def encode_single(self, av: torch.Tensor, wr: torch.Tensor, pr: torch.Tensor):
        return self.base.encode_single(av, wr, pr)

    def forward_predict(self, z_seq: torch.Tensor, act_seq: torch.Tensor):
        return self.base.forward_predict(z_seq, act_seq)

    def compute_tangent(
        self,
        z_t: torch.Tensor,
        e_siglip: torch.Tensor,
        *,
        belief: torch.Tensor | None = None,
        phase: torch.Tensor | None = None,
        detach_state: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.gauge_head is not None:
            return self.gauge_head(z_t, e_siglip, belief=belief, phase=phase, detach_state=detach_state)
        return self.base.tangent_head(z_t, e_siglip, detach_state=detach_state)

    def actor_loss(
        self,
        z_t: torch.Tensor,
        intent: torch.Tensor,
        prev_action: torch.Tensor,
        target_action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.m4_actor is not None:
            prev_emb = self.base.action_encoder(prev_action[:, None, :].float())[:, 0]
            out = self.m4_actor.action_loss(z_t.float(), intent.float(), prev_emb.float(), target_action.float())
            return out["loss"], out["mae"]
        return self.base.action_nll(z_t, intent, prev_action, target_action)

    @torch.inference_mode()
    def predict_next_from_history(
        self,
        z_hist: list[torch.Tensor],
        act_hist: list[torch.Tensor],
        cand_actions: torch.Tensor,
        rollout_refiner: OrthogonalProcrustesRefiner | None = None,
    ) -> torch.Tensor:
        """Causal 1-step batched ARPredictor rollout for `K` candidate chunks `(K, A)`."""
        K = cand_actions.size(0)
        H = min(len(z_hist), self.history_size)
        z_ctx = torch.cat(z_hist[-H:], dim=0).unsqueeze(0).expand(K, H, self.embed_dim)  # (K, H, D)
        if H > 1 and len(act_hist) >= H - 1:
            past_a = torch.cat(act_hist[-(H - 1):], dim=0).unsqueeze(0).expand(K, H - 1, self.action_dim)
            a_seq = torch.cat([past_a, cand_actions.unsqueeze(1)], dim=1)  # (K, H, A)
        else:
            a_seq = cand_actions.unsqueeze(1)  # (K, 1, A)
            z_ctx = z_ctx[:, -1:, :]
        use_amp = cand_actions.device.type == "cuda"
        with torch.autocast(device_type=cand_actions.device.type, dtype=torch.bfloat16, enabled=use_amp):
            act_emb = self.base.action_encoder(a_seq.float())
            raw = self.base.predictor(z_ctx.float(), act_emb.float())
            proj = self.base.pred_proj(raw[:, -1])
        proj = proj.float()
        if rollout_refiner is not None:
            proj = rollout_refiner(proj)
        return proj  # (K, D)

    @torch.inference_mode()
    def act_closed_loop(
        self,
        av: torch.Tensor | None,
        wr: torch.Tensor | None,
        pr: torch.Tensor | None,
        prev_action: torch.Tensor,
        e_siglip: torch.Tensor,
        *,
        z_hist: list[torch.Tensor],
        act_hist: list[torch.Tensor],
        phase_mem: SphereSubgoalPhaseMemory | None = None,
        rollout_refiner: OrthogonalProcrustesRefiner | None = None,
        use_predictor_verify: bool = False,
        use_guarded_a: bool = False,
        s2_blend: float = 0.45,
        precomputed_z: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Closed-loop chunk prediction returning `(act_chunk (1, K, 7), z_t (1, D), info)`."""
        if precomputed_z is not None:
            z_t = precomputed_z.float()
        else:
            assert av is not None and wr is not None and pr is not None
            use_amp = av.device.type == "cuda"
            with torch.autocast(device_type=av.device.type, dtype=torch.bfloat16, enabled=use_amp):
                _, z_t = self.encode_single(av, wr, pr)
            z_t = z_t.float()
        z_hist_cur = z_hist + [z_t]

        belief_in = None
        phase_in = None
        s2_out: dict[str, Any] | None = None
        if phase_mem is not None:
            s2_out = phase_mem.step(z_t, m_lang=None, s2_blend=s2_blend)
            belief_in = s2_out["belief"]
            phase_in = torch.tensor([[s2_out["progress"]]], device=z_t.device, dtype=torch.float32)

        m_lang, _ = self.compute_tangent(z_t, e_siglip, belief=belief_in, phase=phase_in, detach_state=True)
        prev_emb = self.base.action_encoder(prev_action[:, None, :].float())[:, 0]

        # Build intent proposals with anti-stall / OOD-safe S2 gating:
        # NEVER override an already-aligned local grasp tangent with a 30-step straight-line chord,
        # and NEVER score a 1-chunk predictor against a 30-step-away z_subgoal (causes lunging/hallucination!).
        proposals = [m_lang]
        if s2_out is not None:
            eff_blend = float(s2_out["eff_s2_blend"])
            ood_trust = float(s2_out["ood_trust"])
            if eff_blend > 0.05 and ood_trust >= 0.50:
                m_s2_raw = s2_out["m_s2"]
                ml_norm = m_lang.norm(dim=-1, keepdim=True).clamp_min(1e-4)
                s2_norm = m_s2_raw.norm(dim=-1, keepdim=True).clamp_min(1e-4)
                m_s2_scaled = m_s2_raw * (ml_norm / s2_norm).clamp(0.5, 1.5)
                align_cos = float(F.cosine_similarity(m_lang, m_s2_scaled, dim=-1, eps=1e-6).item())
                # Only nudge when memoryless m_lang is stalled/reversing against the current stage (Markov aliasing!)
                if align_cos < 0.15:
                    w_nudge = min(0.30, eff_blend)
                    m_fused = (1.0 - w_nudge) * m_lang + w_nudge * m_s2_scaled
                    proposals = [m_fused, m_lang] if not self.use_gauge else [m_lang, m_fused]

        if self.m4_actor is not None:
            m_stack = torch.stack(proposals, dim=1)  # (1, P, D)
            if use_predictor_verify or use_guarded_a:
                def _pred_fn(_z_flat: torch.Tensor, a_flat: torch.Tensor) -> torch.Tensor:
                    return self.predict_next_from_history(
                        z_hist_cur, act_hist, a_flat, rollout_refiner=rollout_refiner
                    )

                if use_guarded_a:
                    act_flat, _ = self.m4_actor.refine_guarded_m4(
                        z_t, m_stack, prev_emb, _pred_fn, z_target=None,
                        n_samples=64, n_iters=2, topk=8, init_std=0.06, action_reg=0.25,
                    )
                else:
                    act_flat, _ = self.m4_actor.select_direct_m4(
                        z_t, m_stack, prev_emb, _pred_fn, z_target=None, prior_weight=0.05,
                    )
            else:
                logits, means, _ = self.m4_actor(z_t, proposals[0], prev_emb)
                top_m = logits.argmax(dim=-1)
                act_flat = means[0, top_m[0]].unsqueeze(0).clamp(-1.0, 1.0)
        else:
            # M=1 actor: either direct (V0) or 1-step tangent-verified over anti-stall S2 proposal
            if use_predictor_verify and len(proposals) > 1:
                cands = torch.cat(
                    [
                        self.base.intent_actor.action_mean(z_t, m_p.float(), prev_emb.float()).clamp(-1.0, 1.0)
                        for m_p in proposals
                    ],
                    dim=0,
                )  # (P, A)
                z_next = self.predict_next_from_history(
                    z_hist_cur, act_hist, cands, rollout_refiner=rollout_refiner
                )  # (P, D)
                dz_pred = z_next - z_t
                m_ref = proposals[0].expand_as(dz_pred)
                costs = (dz_pred - m_ref).square().mean(dim=-1) + 0.25 * (
                    1.0 - F.cosine_similarity(dz_pred, m_ref, dim=-1, eps=1e-6)
                )
                act_flat = cands[int(costs.argmin().item()) : int(costs.argmin().item()) + 1]
            else:
                act_flat = self.base.intent_actor.action_mean(z_t, proposals[0].float(), prev_emb.float()).clamp(-1.0, 1.0)

        act_chunk = act_flat.view(-1, self.chunk_steps, self.single_act_dim)
        info = {
            "stage": int(s2_out["stage"]) if s2_out is not None else -1,
            "ood_trust": float(s2_out["ood_trust"]) if s2_out is not None else 1.0,
        }
        return act_chunk, z_t, info


def _load_libero_subset_corpus(
    target_suites: list[str],
    siglip: Any,
    *,
    train_demos_per_task: int = 20,
    val_demos_per_task: int = 4,
    extra_data_root: str = "./data",
) -> dict[str, Any]:
    """Load any subset of the 4 LIBERO suites (exact parity with `open_solved_jepa/src/dataset.py`)."""
    import h5py
    from dataset import (  # type: ignore
        EpisodeRecord,
        SEEN_FAST_PREFIXES,
        SEEN_SLOW_PREFIXES,
        discover_libero_hdf5s,
        extract_proprio_from_hdf5_obs,
    )

    by_suite = discover_libero_hdf5s(extra_data_root=extra_data_root)
    raw_train: list[Any] = []
    raw_val: list[Any] = []
    all_instructions: list[str] = []
    task_catalog: list[dict[str, Any]] = []
    all_proprio_rows: list[np.ndarray] = []
    global_tid = 0

    for suite in target_suites:
        files = by_suite[suite]
        if len(files) == 0:
            raise RuntimeError(f"No HDF5 files found for {suite} under {extra_data_root} / ./data/libero")
        for local_tid, fpath in enumerate(files):
            with h5py.File(fpath, "r") as hf:
                pinfo = json.loads(hf["data"].attrs["problem_info"])
                instruction = str(pinfo["language_instruction"]).strip()
                demo_keys = sorted(list(hf["data"].keys()), key=lambda k: int(k.split("_")[-1]))
                selected = demo_keys[: train_demos_per_task + val_demos_per_task]
                for di, dk in enumerate(selected):
                    grp = hf["data"][dk]
                    av = np.transpose(grp["obs/agentview_rgb"][:], (0, 3, 1, 2)).copy()
                    wr = np.transpose(grp["obs/eye_in_hand_rgb"][:], (0, 3, 1, 2)).copy()
                    pr = extract_proprio_from_hdf5_obs(grp["obs"])
                    ac = grp["actions"][:].astype(np.float32)
                    rec = EpisodeRecord(
                        suite=suite,
                        task_id=local_tid,
                        global_task_id=global_tid,
                        hdf5_path=fpath,
                        demo_key=dk,
                        instruction=instruction,
                        agentview=av,
                        wrist=wr,
                        proprio=pr,
                        actions=ac,
                    )
                    if di < train_demos_per_task:
                        raw_train.append(rec)
                        all_proprio_rows.append(pr)
                    else:
                        raw_val.append(rec)
            all_instructions.append(instruction)
            task_catalog.append(
                {
                    "global_task_id": global_tid,
                    "suite": suite,
                    "local_task_id": local_tid,
                    "hdf5_path": fpath,
                    "instruction": instruction,
                }
            )
            global_tid += 1

    cat_pr = np.concatenate(all_proprio_rows, axis=0)
    proprio_mean = cat_pr.mean(axis=0).astype(np.float32)
    proprio_std = np.clip(cat_pr.std(axis=0), 1e-4, None).astype(np.float32)
    for rec in raw_train + raw_val:
        rec.proprio = ((rec.proprio - proprio_mean) / proprio_std).astype(np.float32)

    texts_to_encode = []
    for ins in all_instructions:
        texts_to_encode.append(ins)
        for p in SEEN_SLOW_PREFIXES + SEEN_FAST_PREFIXES:
            texts_to_encode.append(p + ins)
    embs = siglip.encode_texts(texts_to_encode)
    text_emb_map = {t: e for t, e in zip(texts_to_encode, embs)}
    base_embs = torch.stack([text_emb_map[ins] for ins in all_instructions], dim=0)
    text_mean = base_embs.mean(dim=0).float()

    return {
        "train_episodes": raw_train,
        "val_episodes": raw_val,
        "task_catalog": task_catalog,
        "text_emb_map": text_emb_map,
        "proprio_mean": proprio_mean,
        "proprio_std": proprio_std,
        "text_mean": text_mean,
    }


class _PhaseLiberoDataset(torch.utils.data.Dataset):
    """Exact `LiberoMultiStrideDataset` wrapper that also yields unsupervised normalized demo progress `phase`."""

    def __init__(self, base_ds: Any, n_stages: int = 4) -> None:
        self.base_ds = base_ds
        self.n_stages = int(n_stages)

    def __len__(self) -> int:
        return len(self.base_ds)

    def __getitem__(self, index: int) -> dict[str, Any]:
        # Re-use exact LiberoMultiStrideDataset logic while recording normalized frame_idxs / (L-1)
        ds = self.base_ds
        if ds.is_val:
            ep = ds.episodes[index % len(ds.episodes)]
            rng = np.random.RandomState(index * 9973 + 17)
            stride = ds.chunk_steps
            text_key = ep.instruction
        else:
            from dataset import SEEN_FAST_PREFIXES, SEEN_SLOW_PREFIXES  # type: ignore
            ep = ds.episodes[np.random.randint(0, len(ds.episodes))]
            rng = np.random
            u = rng.rand()
            if (not ds.enable_tempo_aug) or u < 0.70:
                stride = 5
                text_key = ep.instruction
            elif u < 0.85:
                stride = 2
                text_key = SEEN_SLOW_PREFIXES[rng.randint(0, len(SEEN_SLOW_PREFIXES))] + ep.instruction
            else:
                stride = 8
                text_key = SEEN_FAST_PREFIXES[rng.randint(0, len(SEEN_FAST_PREFIXES))] + ep.instruction

        L = len(ep.actions)
        T = ds.window_frames
        max_start = max(1, L - (T - 1) * stride - 1)
        t0 = int(rng.randint(0, max_start))
        frame_idxs = [min(t0 + k * stride, L - 1) for k in range(T)]
        goal_offset = ds.goal_horizon_chunks * stride
        goal_idx = min(frame_idxs[0] + goal_offset + int(rng.randint(0, 15)), L - 1)

        act_chunks, prev_chunks, rev_chunks = [], [], []
        for fi in frame_idxs:
            chunk = ds._resample_action_chunk(ep.actions, fi, stride, ds.chunk_steps)
            act_chunks.append(chunk.reshape(-1))
            if fi - stride >= 0:
                p_chunk = ds._resample_action_chunk(ep.actions, fi - stride, stride, ds.chunk_steps)
            else:
                p_chunk = np.zeros((ds.chunk_steps, 7), dtype=np.float32)
                avail = min(fi, ds.chunk_steps)
                if avail > 0:
                    scale = float(stride) / float(ds.chunk_steps)
                    p_chunk[-avail:] = ep.actions[fi - avail : fi]
                    p_chunk[-avail:, :6] = np.clip(p_chunk[-avail:, :6] * scale, -1.0, 1.0)
            prev_chunks.append(p_chunk.reshape(-1))
            r_chunk = chunk[::-1].copy()
            r_chunk[:, :6] = -r_chunk[:, :6]
            r_chunk[:, 6] = -r_chunk[:, 6]
            rev_chunks.append(r_chunk.reshape(-1))

        # Unsupervised monotonic progress p in [0, 1] + smooth stage belief (ZERO extra labels!)
        # Add small phase jitter (+/-0.08) & 15% phase-drop during training for robustness under
        # unseen speed adverbs ("gently"/"rapidly") and imperfect test-time cursor timing!
        phases = np.array([float(fi) / float(max(1, L - 1)) for fi in frame_idxs], dtype=np.float32)
        if not ds.is_val:
            if float(rng.rand()) < 0.15:
                phases = np.zeros_like(phases)
                belief = np.full((len(frame_idxs), self.n_stages), 1.0 / float(self.n_stages), dtype=np.float32)
            else:
                jitter = float(rng.uniform(-0.08, 0.08))
                phases = np.clip(phases + jitter, 0.0, 1.0).astype(np.float32)
                logits = -4.0 * ((phases[:, None] * (self.n_stages - 1)) - np.arange(self.n_stages, dtype=np.float32)[None, :]) ** 2
                logits = logits - logits.max(axis=-1, keepdims=True)
                belief = np.exp(logits)
                belief = (belief / belief.sum(axis=-1, keepdims=True)).astype(np.float32)
        else:
            logits = -4.0 * ((phases[:, None] * (self.n_stages - 1)) - np.arange(self.n_stages, dtype=np.float32)[None, :]) ** 2
            logits = logits - logits.max(axis=-1, keepdims=True)
            belief = np.exp(logits)
            belief = (belief / belief.sum(axis=-1, keepdims=True)).astype(np.float32)

        return {
            "agentview": torch.from_numpy(ep.agentview[frame_idxs]),
            "wrist": torch.from_numpy(ep.wrist[frame_idxs]),
            "proprio": torch.from_numpy(ep.proprio[frame_idxs]),
            "goal_agentview": torch.from_numpy(ep.agentview[goal_idx]),
            "goal_wrist": torch.from_numpy(ep.wrist[goal_idx]),
            "goal_proprio": torch.from_numpy(ep.proprio[goal_idx]),
            "action": torch.from_numpy(np.stack(act_chunks, axis=0)),
            "prev_action": torch.from_numpy(np.stack(prev_chunks, axis=0)),
            "rev_action": torch.from_numpy(np.stack(rev_chunks, axis=0)),
            "text_emb": ds.text_emb_map[text_key],
            "base_text_emb": ds.text_emb_map[ep.instruction],
            "phase": torch.from_numpy(phases),
            "belief": torch.from_numpy(belief),
        }


@torch.no_grad()
def fit_libero_phase_memory(
    model: SphereLiberoJEPA,
    train_episodes: list[Any],
    device: torch.device,
    *,
    n_stages: int = 4,
) -> tuple[SphereSubgoalPhaseMemory, OrthogonalProcrustesRefiner | None, dict[str, Any]]:
    """Fit System 2 SphereSubgoalPhaseMemory + self-gated Platonic RolloutSelfRefiner (<2s)."""
    model.eval()
    by_task: dict[str, list[torch.Tensor]] = {}
    z_pred_by_ep: list[torch.Tensor] = []
    z_true_by_ep: list[torch.Tensor] = []

    for ep in train_episodes:
        key = f"{ep.suite}::{ep.instruction}"
        L = len(ep.actions)
        idxs = np.arange(0, L, 5)
        if idxs[-1] != L - 1:
            idxs = np.append(idxs, L - 1)
        av = torch.from_numpy(ep.agentview[idxs]).to(device)
        wr = torch.from_numpy(ep.wrist[idxs]).to(device)
        pr = torch.from_numpy(ep.proprio[idxs]).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            _, z_seq = model.encode_single(av, wr, pr)
        zf = z_seq.float()
        by_task.setdefault(key, []).append(zf.cpu())

        # Collect episode-disjoint 1-step ARPredictor predictions for self-gated Platonic refiner
        if len(idxs) >= 4:
            act_chunks = []
            for fi in idxs:
                c_idx = np.clip(np.arange(fi, fi + 5), 0, L - 1)
                act_chunks.append(ep.actions[c_idx].reshape(-1))
            act_t = torch.from_numpy(np.stack(act_chunks, axis=0)).unsqueeze(0).to(device)  # (1, T, 35)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                zp = model.forward_predict(zf.unsqueeze(0), act_t)[0].float()  # (T-1, D)
            z_pred_by_ep.append(zp.cpu())
            z_true_by_ep.append(zf[1:].cpu())

    mem = SphereSubgoalPhaseMemory(
        n_stages=n_stages,
        advance_tol_scale=1.15,
        progress_advance_thresh=0.80,
        min_dwell_steps=3,
        max_stage_steps=20,
        stage_horizon_div=5.0,
        top_m_demos=3,
    )
    for task_key, trajs in by_task.items():
        mem.fit_task(task_key, trajs)

    refiner, ref_info = fit_self_gated_platonic_refiner(
        z_pred_by_ep, z_true_by_ep, rank_k=16, min_mse_ratio=0.85
    )
    if refiner is not None:
        refiner = refiner.to(device)
    print(f"[libero] Platonic RolloutSelfRefiner: {ref_info}", flush=True)
    return mem, refiner, ref_info


def _clean_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Strip any `._orig_mod.` prefixes added by `torch.compile` so checkpoints are portable."""
    return {k.replace("._orig_mod.", "."): v.detach().cpu() for k, v in model.state_dict().items()}


# =====================================================================
# Parallel Multi-Env MuJoCo Worker Pools (Unlocks 48-Core CPU + G4 Batched GPU!)
# =====================================================================

def _make_fast_bimanual_env(bm: Any, with_distractors: bool = False) -> Any:
    """Create RedBlockHandoffEnv with `hard_reset=False` (identical physics, ~50x faster resets, zero EGL leak)."""
    ctrl = bm.load_controller_config(default_controller="OSC_POSE")
    kwargs = dict(
        with_distractors=with_distractors,
        robots=["Panda", "Panda"],
        env_configuration="single-arm-opposed",
        controller_configs=ctrl,
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_names=["agentview", "robot0_eye_in_hand", "robot1_eye_in_hand"],
        camera_heights=128,
        camera_widths=128,
        control_freq=20,
        ignore_done=True,
        hard_reset=False,
    )
    try:
        return bm.RedBlockHandoffEnv(**kwargs)
    except TypeError:
        kwargs.pop("hard_reset", None)
        return bm.RedBlockHandoffEnv(**kwargs)


def _bimanual_worker_main(conn: Any, osj_repo_str: str) -> None:
    """Isolated CPU/EGL worker owning one fast `hard_reset=False` RedBlockHandoffEnv."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ.setdefault("MUJOCO_GL", "egl")
    attach_open_solved_repo(Path(osj_repo_str))
    _patch_robosuite_mujoco_compat()
    import bimanual_handoff as bm  # type: ignore

    env = _make_fast_bimanual_env(bm, with_distractors=False)
    bid = env.sim.model.body_name2id(env.red_block.root_body)
    step = 0
    midair_perturb = False
    suspended_q = None
    exec_buf: list[np.ndarray] = []
    obs = None

    try:
        while True:
            msg = conn.recv()
            cmd = msg[0]
            if cmd == "close":
                conn.send(True)
                break
            elif cmd == "collect_demo":
                _, ep_seed, perturb = msg
                ep = bm.collect_expert_episode(env, seed=int(ep_seed), perturb=bool(perturb))
                conn.send(ep)
            elif cmd == "reset_ep":
                _, ep_seed, mp_flag = msg
                np.random.seed(int(ep_seed))
                obs = env.reset()
                bid = env.sim.model.body_name2id(env.red_block.root_body)
                step = 0
                midair_perturb = bool(mp_flag)
                suspended_q = None
                exec_buf = []
                av = np.transpose(obs["agentview_image"], (2, 0, 1)).copy()
                w0 = np.transpose(obs["robot0_eye_in_hand_image"], (2, 0, 1)).copy()
                w1 = np.transpose(obs["robot1_eye_in_hand_image"], (2, 0, 1)).copy()
                pr = bm.extract_bimanual_proprio(obs).astype(np.float32)
                prev_a = np.zeros((4 * 14,), dtype=np.float32)
                conn.send((av, w0, w1, pr, prev_a))
            elif cmd == "step_chunk":
                _, plan_4x14 = msg
                done = False
                succeeded = False
                for k in range(4):
                    if step >= 185:
                        done = True
                        break
                    if midair_perturb and step == 12:
                        q = env.sim.data.get_joint_qpos(env.red_block.joints[0]).copy()
                        q[:3] += np.array([0.045, 0.040, 0.095])
                        q[3:] = np.array([1.0, 0.0, 0.0, 0.0])
                        suspended_q = q.copy()
                    if suspended_q is not None:
                        bpos_now = env.sim.data.body_xpos[bid]
                        if (
                            np.linalg.norm(env._eef0_xpos - bpos_now) < 0.065
                            and step > 24
                            and exec_buf
                            and exec_buf[-1][6] > 0.2
                        ):
                            suspended_q = None
                        else:
                            env.sim.data.set_joint_qpos(env.red_block.joints[0], suspended_q)
                            env.sim.data.set_joint_qvel(env.red_block.joints[0], np.zeros(6))
                            env.sim.forward()

                    act = plan_4x14[k]
                    exec_buf.append(act.astype(np.float32))
                    obs, _, _, _ = env.step(act.astype(np.float64))
                    step += 1
                    if env._check_success() and exec_buf[-1][13] < 0.0:
                        succeeded = True
                        done = True
                        break
                    if step >= 185:
                        done = True
                        break

                if done:
                    conn.send((None, None, None, None, None, True, succeeded))
                else:
                    av = np.transpose(obs["agentview_image"], (2, 0, 1)).copy()
                    w0 = np.transpose(obs["robot0_eye_in_hand_image"], (2, 0, 1)).copy()
                    w1 = np.transpose(obs["robot1_eye_in_hand_image"], (2, 0, 1)).copy()
                    pr = bm.extract_bimanual_proprio(obs).astype(np.float32)
                    rec = np.stack(exec_buf[-4:], axis=0)
                    pc = np.zeros((4, 14), dtype=np.float32)
                    pc[-len(rec) :] = rec
                    conn.send((av, w0, w1, pr, pc.reshape(-1), False, False))
    finally:
        try:
            env.close()
        except Exception:
            pass
        conn.close()


class _BimanualWorkerPool:
    """Spawned pool of `n_workers` parallel RedBlockHandoffEnv processes for batched GPU inference."""

    def __init__(self, osj_repo: Path, n_workers: int) -> None:
        self.n_workers = max(1, int(n_workers))
        ctx = mp.get_context("spawn")
        self.conns: list[Any] = []
        self.procs: list[Any] = []
        for _ in range(self.n_workers):
            parent_c, child_c = ctx.Pipe()
            p = ctx.Process(target=_bimanual_worker_main, args=(child_c, str(osj_repo)), daemon=True)
            p.start()
            child_c.close()
            self.conns.append(parent_c)
            self.procs.append(p)

    def close(self) -> None:
        for c in self.conns:
            try:
                c.send(("close",))
                c.recv()
            except Exception:
                pass
            try:
                c.close()
            except Exception:
                pass
        for p in self.procs:
            try:
                p.join(timeout=5.0)
                if p.is_alive():
                    p.terminate()
            except Exception:
                pass


def _libero_worker_main(conn: Any, osj_repo_str: str) -> None:
    """Isolated CPU/EGL worker owning one LIBERO OffScreenRenderEnv per task."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ.setdefault("MUJOCO_GL", "egl")
    attach_open_solved_repo(Path(osj_repo_str))
    _patch_robosuite_mujoco_compat()
    from libero.libero import benchmark  # type: ignore
    from dataset import extract_proprio_from_env_obs  # type: ignore
    from eval_mujoco import make_task_env, reset_env_done  # type: ignore

    env = None
    step = 0
    max_steps = 240
    exec_buf: list[np.ndarray] = []
    obs = None
    bdict = benchmark.get_benchmark_dict()

    try:
        while True:
            msg = conn.recv()
            cmd = msg[0]
            if cmd == "close":
                conn.send(True)
                break
            elif cmd == "init_task":
                _, suite_name, tid, resolution = msg
                if env is not None:
                    try:
                        env.close()
                    except Exception:
                        pass
                b = bdict[suite_name]()
                task = b.get_task(int(tid))
                env = make_task_env(task, resolution=int(resolution))
                conn.send(True)
            elif cmd == "reset_init":
                _, init_state, m_steps = msg
                max_steps = int(m_steps)
                env.reset()
                reset_env_done(env)
                obs = env.set_init_state(init_state)
                reset_env_done(env)
                for _ in range(3):
                    obs, _, _, _ = env.step(np.zeros(7, dtype=np.float64))
                step = 0
                exec_buf = []
                av = np.transpose(obs["agentview_image"], (2, 0, 1)).copy()
                wr = np.transpose(obs["robot0_eye_in_hand_image"], (2, 0, 1)).copy()
                pr = extract_proprio_from_env_obs(obs).astype(np.float32)
                prev_chunk = np.zeros((35,), dtype=np.float32)
                conn.send((av, wr, pr, prev_chunk))
            elif cmd == "step_chunk":
                _, plan_5x7 = msg
                done = False
                succeeded = False
                for k in range(5):
                    if step >= max_steps:
                        done = True
                        break
                    action = plan_5x7[k].astype(np.float64)
                    exec_buf.append(action.astype(np.float32))
                    reset_env_done(env)
                    obs, _, _, _ = env.step(action)
                    step += 1
                    if env.check_success():
                        succeeded = True
                        done = True
                        break
                    if step >= max_steps:
                        done = True
                        break
                if done:
                    conn.send((None, None, None, None, True, succeeded))
                else:
                    av = np.transpose(obs["agentview_image"], (2, 0, 1)).copy()
                    wr = np.transpose(obs["robot0_eye_in_hand_image"], (2, 0, 1)).copy()
                    pr = extract_proprio_from_env_obs(obs).astype(np.float32)
                    rec = np.stack(exec_buf[-5:], axis=0)
                    pc = np.zeros((5, 7), dtype=np.float32)
                    pc[-len(rec) :] = rec
                    conn.send((av, wr, pr, pc.reshape(35), False, False))
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        conn.close()


class _LiberoTaskWorkerPool:
    """Spawned pool of `n_workers` parallel LIBERO OffScreenRenderEnv workers (e.g. all 10 LIBERO-10 tasks at once!)."""

    def __init__(self, osj_repo: Path, n_workers: int) -> None:
        self.n_workers = max(1, int(n_workers))
        ctx = mp.get_context("spawn")
        self.conns: list[Any] = []
        self.procs: list[Any] = []
        for _ in range(self.n_workers):
            parent_c, child_c = ctx.Pipe()
            p = ctx.Process(target=_libero_worker_main, args=(child_c, str(osj_repo)), daemon=True)
            p.start()
            child_c.close()
            self.conns.append(parent_c)
            self.procs.append(p)

    def close(self) -> None:
        for c in self.conns:
            try:
                c.send(("close",))
                c.recv()
            except Exception:
                pass
            try:
                c.close()
            except Exception:
                pass
        for p in self.procs:
            try:
                p.join(timeout=5.0)
                if p.is_alive():
                    p.terminate()
            except Exception:
                pass


def run_libero_suite(
    osj_repo: Path,
    out_dir: Path,
    out_json: Path,
    *,
    target_suites: list[str],
    arms: list[str],
    steps: int = 2000,
    batch_size: int = 128,
    lr: float = 6e-4,
    train_demos: int = 20,
    val_demos: int = 4,
    episodes_per_task: int = 5,
    n_stages: int = 4,
    s2_blend: float = 0.45,
    seed: int = 3072,
    data_root: str = "./data",
    device_str: str = "cuda",
    use_compile: bool = False,
    eval_workers: int = 8,
) -> dict[str, Any]:
    """Train & evaluate controlled LIBERO arms strictly apples-to-apples on OffScreenRenderEnv."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    attach_open_solved_repo(osj_repo)
    _patch_robosuite_mujoco_compat()

    import h5py
    from libero.libero import benchmark  # type: ignore
    from cka_losses import OfficialSADLRegularizer, tangent_hybrid_loss  # type: ignore
    from dataset import LiberoMultiStrideDataset, SigLIPEmbedder, discover_libero_hdf5s, extract_proprio_from_env_obs  # type: ignore
    from eval_mujoco import make_task_env, match_hdf5_for_task, reset_env_done  # type: ignore
    from models import UnifiedPlatonicJEPA  # type: ignore
    cosine_lr, seed_everything = _cosine_lr, _seed_everything

    t0 = time.time()
    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    _configure_fast_cuda(device)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[libero] Loading frozen SigLIP & suites {target_suites} ({train_demos} demos/task)...", flush=True)
    siglip = SigLIPEmbedder(device=str(device))
    _patch_siglip_get_text_features(getattr(siglip, "model", None))

    resolved_data_root = data_root
    for cand in (
        Path(data_root) / "libero",
        Path(data_root),
        osj_repo / "data" / "libero",
        osj_repo / "data",
        Path("./data/libero"),
    ):
        if any(list((cand / s).glob("*.hdf5")) for s in target_suites):
            resolved_data_root = str(cand)
            break
    print(f"[libero] Resolved HDF5 root -> {resolved_data_root}", flush=True)

    corpus = _load_libero_subset_corpus(
        target_suites=target_suites,
        siglip=siglip,
        train_demos_per_task=train_demos,
        val_demos_per_task=val_demos,
        extra_data_root=resolved_data_root,
    )
    by_suite_files = discover_libero_hdf5s(extra_data_root=resolved_data_root)
    print(
        f"[libero] Loaded {len(corpus['train_episodes'])} train + {len(corpus['val_episodes'])} val demos "
        f"across {len(corpus['task_catalog'])} tasks in {time.time() - t0:.1f}s",
        flush=True,
    )

    # Map eval arms -> unique trained checkpoints (zero redundant training!)
    def _base_ckpt_arm(eval_arm: str) -> str:
        if eval_arm == "v0_plus_s2_zero_retrain":
            return "v0_platonic_intact"
        if eval_arm in ("sphere_full_direct_m4", "sphere_full_guarded_a", "sphere_full_s2_m4_gauge"):
            return "sphere_full_s2_m4_gauge"
        return eval_arm

    train_arms_needed = []
    for a in arms:
        base_arm = _base_ckpt_arm(a)
        if base_arm not in train_arms_needed:
            train_arms_needed.append(base_arm)

    trained_models: dict[str, SphereLiberoJEPA] = {}
    phase_memories: dict[str, SphereSubgoalPhaseMemory] = {}
    rollout_refiners: dict[str, OrthogonalProcrustesRefiner | None] = {}
    platonic_meta: dict[str, Any] = {}
    train_meta: dict[str, Any] = {}

    for arm in train_arms_needed:
        ckpt_path = out_dir / f"{arm}.pt"
        seed_everything(seed)
        base_u = UnifiedPlatonicJEPA(
            proprio_dim=12, embed_dim=256, chunk_steps=5, single_act_dim=7,
            history_size=3, siglip_dim=768, fiber_rank=16,
            text_mean=corpus["text_mean"], pretrained_backbone=True,
        )
        model = SphereLiberoJEPA(
            base_u, arm=arm, text_mean=corpus["text_mean"], n_modes=4, n_charts=16, gauge_rank=4
        ).to(device)

        if ckpt_path.exists():
            print(f"[libero] Reusing trained checkpoint -> {ckpt_path}", flush=True)
            sd = torch.load(ckpt_path, map_location=device, weights_only=False)
            clean_sd = {k.replace("._orig_mod.", "."): v for k, v in sd["model_state"].items()}
            model.load_state_dict(clean_sd)
            train_meta[arm] = sd.get("train_meta", {"reused": True})
        else:
            t_tr = time.time()
            base_ds = LiberoMultiStrideDataset(
                episodes=corpus["train_episodes"],
                text_emb_map=corpus["text_emb_map"],
                window_frames=6, chunk_steps=5, goal_horizon_chunks=5,
                enable_tempo_aug=True, samples_per_epoch=steps * batch_size, is_val=False,
            )
            train_ds = _PhaseLiberoDataset(base_ds, n_stages=n_stages)
            nw = min(8, os.cpu_count() or 4)
            loader = DataLoader(
                train_ds,
                batch_size=batch_size,
                shuffle=False,
                num_workers=nw,
                pin_memory=(device.type == "cuda"),
                persistent_workers=(nw > 0),
                prefetch_factor=(4 if nw > 0 else None),
                drop_last=True,
            )
            if use_compile and device.type == "cuda" and hasattr(torch, "compile"):
                try:
                    model.base.encoder = torch.compile(model.base.encoder)
                    model.base.predictor = torch.compile(model.base.predictor)
                    print(f"[libero {arm}] Enabled torch.compile on encoder & predictor (CUDA).", flush=True)
                except Exception as exc:
                    print(f"[libero {arm}] torch.compile skipped ({exc}); using eager CUDA.", flush=True)

            sadl_reg = OfficialSADLRegularizer(sigreg_weight=0.08, sadl_weight=0.08).to(device)
            opt = _make_adamw(model.parameters(), lr=lr, weight_decay=1e-3, device=device)

            model.train()
            it = iter(loader)
            use_amp = device.type == "cuda"
            last_mae = 0.0
            for step in range(steps):
                try:
                    batch = next(it)
                except StopIteration:
                    it = iter(loader)
                    batch = next(it)

                cur_lr = cosine_lr(step, steps, lr, warmup_steps=max(40, int(0.03 * steps)))
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr

                av = batch["agentview"].to(device, non_blocking=True)
                wr = batch["wrist"].to(device, non_blocking=True)
                pr = batch["proprio"].to(device, non_blocking=True)
                gav = batch["goal_agentview"].to(device, non_blocking=True)
                gwr = batch["goal_wrist"].to(device, non_blocking=True)
                gpr = batch["goal_proprio"].to(device, non_blocking=True)
                act = batch["action"].to(device, non_blocking=True)
                prev_act = batch["prev_action"].to(device, non_blocking=True)
                rev_act = batch["rev_action"].to(device, non_blocking=True)
                txt = batch["text_emb"].to(device, non_blocking=True)
                ph = batch["phase"].to(device, non_blocking=True)
                bl = batch["belief"].to(device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    h_seq, z_seq = model.encode_sequence(av, wr, pr)
                    _, z_goal = model.encode_single(gav, gwr, gpr)
                    z_pred = model.forward_predict(z_seq, act)

                    loss_fwd = (z_pred.float() - z_seq[:, 1:].float()).square().mean()
                    loss_reg = sadl_reg(h_seq, z_seq)["loss"]

                    B, T, D = z_seq.shape
                    tm1 = T - 1
                    z_curr = z_seq[:, :-1].reshape(B * tm1, D)
                    z_next = z_seq[:, 1:].reshape(B * tm1, D)
                    a_curr = act[:, :-1].reshape(B * tm1, -1)
                    a_prev = prev_act[:, :-1].reshape(B * tm1, -1)
                    a_rev = rev_act[:, :-1].reshape(B * tm1, -1)

                    m_local = z_next - z_curr
                    m_goal = (z_goal.detach()[:, None, :].expand(B, tm1, D).reshape(B * tm1, D) - z_curr) / 5.0
                    m_rev = z_curr.detach() - z_next.detach()

                    nll_local, _ = model.actor_loss(z_curr, m_local, a_prev, a_curr)
                    nll_goal, _ = model.actor_loss(z_curr, m_goal, a_prev, a_curr)
                    nll_rev, _ = model.actor_loss(z_next.detach(), m_rev, a_curr, a_rev)

                    txt_rep = txt[:, None, :].expand(B, tm1, -1).reshape(B * tm1, -1)
                    ph_rep = ph[:, :-1].reshape(B * tm1, 1)
                    bl_rep = bl[:, :-1].reshape(B * tm1, -1)
                    m_hat, aux = model.compute_tangent(
                        z_curr, txt_rep,
                        belief=bl_rep if model.use_gauge else None,
                        phase=ph_rep if model.use_gauge else None,
                        detach_state=True,
                    )
                    t_dict = tangent_hybrid_loss(
                        pred_m=m_hat, target_dz=m_local.detach(),
                        sem_fiber=aux if not model.use_gauge else None,
                        w_cos=1.0, w_l1=2.0, w_norm=1.0, w_cka=0.6, w_pair=0.5,
                    )
                    nll_tan, mae_tan = model.actor_loss(z_curr.detach(), m_hat, a_prev, a_curr)
                    loss_curv = (
                        0.05 * model.gauge_head.gauge_curvature_loss()
                        if (model.use_gauge and model.gauge_head is not None)
                        else 0.0
                    )
                    loss = (
                        loss_fwd + loss_reg + 1.0 * nll_local + 0.6 * nll_goal
                        + 0.4 * nll_rev + 1.0 * t_dict["loss"] + 1.0 * nll_tan + loss_curv
                    )

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                last_mae = float(mae_tan.item())
                if step == 0 or (step + 1) % 200 == 0 or step == steps - 1:
                    elapsed = max(1e-3, time.time() - t_tr)
                    print(
                        f"[libero {arm}] step {step+1:4d}/{steps} ({(step+1)/elapsed:.1f} st/s) | loss={loss.item():.4f} "
                        f"fwd={loss_fwd.item():.4f} mae={last_mae:.4f} cos={float(t_dict['cos'].item()):.3f} "
                        f"({elapsed:.1f}s)",
                        flush=True,
                    )

            train_meta[arm] = {"steps": steps, "train_time_s": round(time.time() - t_tr, 1), "final_mae": round(last_mae, 4)}
            torch.save(
                {
                    "arm": arm,
                    "model_state": _clean_state_dict(model),
                    "proprio_mean": corpus["proprio_mean"],
                    "proprio_std": corpus["proprio_std"],
                    "text_mean": corpus["text_mean"],
                    "train_meta": train_meta[arm],
                },
                ckpt_path,
            )
            print(f"[libero] Saved checkpoint -> {ckpt_path}", flush=True)

        # Unwrap torch.compile before closed-loop eval so H=1..3 / B=1..64 never trigger recompiles
        if hasattr(model.base.encoder, "_orig_mod"):
            model.base.encoder = model.base.encoder._orig_mod
        if hasattr(model.base.predictor, "_orig_mod"):
            model.base.predictor = model.base.predictor._orig_mod
        model.eval()
        trained_models[arm] = model
        pmem_a, ref_a, ref_info_a = fit_libero_phase_memory(model, corpus["train_episodes"], device=device, n_stages=n_stages)
        phase_memories[arm] = pmem_a
        rollout_refiners[arm] = ref_a
        platonic_meta[arm] = ref_info_a

    # Closed-loop live 3D LIBERO MuJoCo evaluation (paired across all arms on identical held-out init_states!)
    p_mean = corpus["proprio_mean"]
    p_std = corpus["proprio_std"]
    results: dict[str, Any] = {a: {"suites": {}, "per_task": [], "all_hits": []} for a in arms}

    use_amp_eval = device.type == "cuda"
    for suite in target_suites:
        b = benchmark.get_benchmark_dict()[suite]()
        n_tasks = b.get_num_tasks()
        max_steps = 320 if suite == "libero_10" else 230
        suite_hits: dict[str, list[float]] = {a: [] for a in arms}
        suite_lat: dict[str, list[float]] = {a: [] for a in arms}

        task_specs: list[dict[str, Any]] = []
        for tid in range(n_tasks):
            task = b.get_task(tid)
            hdf_path = match_hdf5_for_task(task, by_suite_files[suite])
            e_task = siglip.encode_texts([task.language.strip()]).to(device)
            task_key = f"{suite}::{task.language.strip()}"
            init_states = []
            with h5py.File(hdf_path, "r") as hf:
                demo_keys = sorted(list(hf["data"].keys()), key=lambda k: int(k.split("_")[-1]))
                for dk in demo_keys[train_demos : train_demos + episodes_per_task]:
                    init_states.append(hf["data"][dk]["states"][0])
            task_specs.append(
                {"tid": tid, "task": task, "language": task.language, "e_task": e_task, "task_key": task_key, "init_states": init_states}
            )

        n_w = min(max(1, int(eval_workers)), n_tasks)
        per_task_hits: dict[str, dict[int, list[float]]] = {a: {tid: [] for tid in range(n_tasks)} for a in arms}

        if n_w > 1:
            print(f"[{suite}] Evaluating {n_tasks} tasks in parallel ({n_w} MuJoCo EGL workers + batched {device} GPU)...", flush=True)
            pool = _LiberoTaskWorkerPool(osj_repo, n_workers=n_w)
            try:
                for chunk_start in range(0, n_tasks, n_w):
                    chunk = task_specs[chunk_start : chunk_start + n_w]
                    m_cur = len(chunk)
                    for wi, spec in enumerate(chunk):
                        pool.conns[wi].send(("init_task", suite, spec["tid"], 128))
                    for wi in range(m_cur):
                        pool.conns[wi].recv()

                    for arm in arms:
                        t_arm = time.time()
                        base_arm = _base_ckpt_arm(arm)
                        model = trained_models[base_arm]
                        use_s2 = arm in ("v0_plus_s2_zero_retrain", "sphere_full_direct_m4", "sphere_full_guarded_a", "sphere_full_s2_m4_gauge")
                        use_pred = arm != "v0_platonic_intact"
                        use_ga = arm == "sphere_full_guarded_a"
                        base_pmem = phase_memories[base_arm] if use_s2 else None
                        refiner = rollout_refiners[base_arm] if use_pred else None

                        arm_lat_ms: list[float] = []
                        n_ep_max = max(len(s["init_states"]) for s in chunk)
                        for ep_i in range(n_ep_max):
                            active = [wi for wi in range(m_cur) if ep_i < len(chunk[wi]["init_states"])]
                            obs_map: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
                            pmem_map: dict[int, SphereSubgoalPhaseMemory | None] = {}
                            z_hist_map: dict[int, list[torch.Tensor]] = {}
                            act_hist_map: dict[int, list[torch.Tensor]] = {}
                            for wi in active:
                                pool.conns[wi].send(("reset_init", chunk[wi]["init_states"][ep_i], max_steps))
                            for wi in active:
                                obs_map[wi] = pool.conns[wi].recv()
                                if base_pmem is not None:
                                    pm = copy.copy(base_pmem)
                                    pm.reset(chunk[wi]["task_key"])
                                    pmem_map[wi] = pm
                                else:
                                    pmem_map[wi] = None
                                z_hist_map[wi] = []
                                act_hist_map[wi] = []

                            while active:
                                av_b = torch.from_numpy(np.stack([obs_map[wi][0] for wi in active], axis=0)).to(device, non_blocking=True)
                                wr_b = torch.from_numpy(np.stack([obs_map[wi][1] for wi in active], axis=0)).to(device, non_blocking=True)
                                pr_b = torch.from_numpy(
                                    np.stack([(obs_map[wi][2] - p_mean) / p_std for wi in active], axis=0)
                                ).to(device, non_blocking=True)
                                t_p = time.perf_counter()
                                with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp_eval):
                                    _, z_batch = model.encode_single(av_b, wr_b, pr_b)
                                z_batch = z_batch.float()

                                for bi, wi in enumerate(active):
                                    prev_chunk_t = torch.from_numpy(obs_map[wi][3][None]).to(device, non_blocking=True)
                                    act_chunk, z_t, _ = model.act_closed_loop(
                                        None, None, None,
                                        prev_chunk_t,
                                        chunk[wi]["e_task"],
                                        z_hist=z_hist_map[wi],
                                        act_hist=act_hist_map[wi],
                                        phase_mem=pmem_map[wi],
                                        rollout_refiner=refiner,
                                        use_predictor_verify=use_pred,
                                        use_guarded_a=use_ga,
                                        s2_blend=s2_blend,
                                        precomputed_z=z_batch[bi : bi + 1],
                                    )
                                    plan_np = act_chunk[0].cpu().numpy()
                                    z_hist_map[wi].append(z_t)
                                    act_hist_map[wi].append(act_chunk.reshape(1, -1))
                                    if len(z_hist_map[wi]) > model.history_size:
                                        z_hist_map[wi] = z_hist_map[wi][-model.history_size :]
                                        act_hist_map[wi] = act_hist_map[wi][-model.history_size :]
                                    pool.conns[wi].send(("step_chunk", plan_np))

                                arm_lat_ms.append(((time.perf_counter() - t_p) * 1000.0) / max(1, len(active)))
                                next_active = []
                                for wi in active:
                                    av_n, wr_n, pr_n, prev_n, done, succeeded = pool.conns[wi].recv()
                                    if done:
                                        per_task_hits[arm][chunk[wi]["tid"]].append(float(succeeded))
                                    else:
                                        obs_map[wi] = (av_n, wr_n, pr_n, prev_n)
                                        next_active.append(wi)
                                active = next_active

                        if arm_lat_ms:
                            suite_lat[arm].append(float(np.mean(arm_lat_ms)))
                        chunk_sr = float(np.mean([h for s in chunk for h in per_task_hits[arm][s["tid"]]]))
                        print(
                            f"[{suite}] arm={arm:24s} | tasks {chunk[0]['tid']}-{chunk[-1]['tid']} done "
                            f"in {time.time() - t_arm:.1f}s | SR={chunk_sr*100:5.1f}%",
                            flush=True,
                        )
            finally:
                pool.close()
        else:
            for spec in task_specs:
                tid = spec["tid"]
                task = spec["task"]
                env = make_task_env(task, resolution=128)
                e_task = spec["e_task"]
                task_key = spec["task_key"]
                init_states = spec["init_states"]
                for arm in arms:
                    base_arm = _base_ckpt_arm(arm)
                    model = trained_models[base_arm]
                    use_s2 = arm in ("v0_plus_s2_zero_retrain", "sphere_full_direct_m4", "sphere_full_guarded_a", "sphere_full_s2_m4_gauge")
                    use_pred = arm != "v0_platonic_intact"
                    use_ga = arm == "sphere_full_guarded_a"
                    pmem = phase_memories[base_arm] if use_s2 else None
                    refiner = rollout_refiners[base_arm] if use_pred else None
                    for init_state in init_states:
                        env.reset()
                        reset_env_done(env)
                        obs = env.set_init_state(init_state)
                        reset_env_done(env)
                        for _ in range(3):
                            obs, _, _, _ = env.step(np.zeros(7, dtype=np.float64))
                        if pmem is not None:
                            pmem.reset(task_key)
                        z_hist: list[torch.Tensor] = []
                        act_hist: list[torch.Tensor] = []
                        executed_buf: list[np.ndarray] = []
                        prev_chunk = np.zeros((1, 35), dtype=np.float32)
                        cur_plan = np.zeros((5, 7), dtype=np.float32)
                        lat_ms: list[float] = []
                        succeeded = False
                        for step in range(max_steps):
                            if step % 5 == 0:
                                av = np.transpose(obs["agentview_image"], (2, 0, 1))[None]
                                wr = np.transpose(obs["robot0_eye_in_hand_image"], (2, 0, 1))[None]
                                pr_norm = ((extract_proprio_from_env_obs(obs) - p_mean) / p_std)[None]
                                if executed_buf:
                                    recent = np.stack(executed_buf[-5:], axis=0)
                                    pc = np.zeros((5, 7), dtype=np.float32)
                                    pc[-len(recent) :] = recent
                                    prev_chunk = pc.reshape(1, 35)
                                t_p = time.perf_counter()
                                act_chunk, z_t, _ = model.act_closed_loop(
                                    torch.from_numpy(av).to(device),
                                    torch.from_numpy(wr).to(device),
                                    torch.from_numpy(pr_norm).to(device),
                                    torch.from_numpy(prev_chunk).to(device),
                                    e_task,
                                    z_hist=z_hist,
                                    act_hist=act_hist,
                                    phase_mem=pmem,
                                    rollout_refiner=refiner,
                                    use_predictor_verify=use_pred,
                                    use_guarded_a=use_ga,
                                    s2_blend=s2_blend,
                                )
                                lat_ms.append((time.perf_counter() - t_p) * 1000.0)
                                cur_plan = act_chunk[0].cpu().numpy()
                                z_hist.append(z_t)
                                act_hist.append(act_chunk.reshape(1, -1))
                                if len(z_hist) > model.history_size:
                                    z_hist = z_hist[-model.history_size :]
                                    act_hist = act_hist[-model.history_size :]
                            action = cur_plan[step % 5].astype(np.float64)
                            executed_buf.append(action.astype(np.float32))
                            reset_env_done(env)
                            obs, _, _, _ = env.step(action)
                            if env.check_success():
                                succeeded = True
                                break
                        per_task_hits[arm][tid].append(float(succeeded))
                        if lat_ms:
                            suite_lat[arm].append(float(np.mean(lat_ms)))
                env.close()

        for spec in task_specs:
            tid = spec["tid"]
            for arm in arms:
                task_hits = per_task_hits[arm][tid]
                suite_hits[arm].extend(task_hits)
                results[arm]["all_hits"].extend([int(x) for x in task_hits])
                results[arm]["per_task"].append(
                    {"suite": suite, "task_id": tid, "language": spec["language"], "sr": round(float(np.mean(task_hits)), 4), "hits": [int(x) for x in task_hits]}
                )
            print(
                f"[{suite} task {tid}/{n_tasks-1}] "
                + " | ".join(f"{a}: {results[a]['per_task'][-1]['sr']*100:4.0f}%" for a in arms)
                + f" ({spec['language']})",
                flush=True,
            )

        for arm in arms:
            results[arm]["suites"][suite] = {
                "sr": round(float(np.mean(suite_hits[arm])), 4),
                "n_episodes": len(suite_hits[arm]),
                "mean_plan_latency_ms": round(float(np.mean(suite_lat[arm])) if suite_lat[arm] else 0.0, 3),
            }
        print(
            f"=== SUITE SUMMARY {suite} === "
            + " | ".join(f"{a}: {results[a]['suites'][suite]['sr']*100:.1f}%" for a in arms),
            flush=True,
        )

    for arm in arms:
        results[arm]["overall_macro_sr"] = round(
            float(np.mean([results[arm]["suites"][s]["sr"] for s in target_suites])), 4
        )

    paired_stats: dict[str, Any] = {}
    if "v0_platonic_intact" in results:
        base_hits = results["v0_platonic_intact"]["all_hits"]
        for arm in arms:
            if arm != "v0_platonic_intact":
                paired_stats[f"{arm}_vs_v0"] = paired_mcnemar(results[arm]["all_hits"], base_hits)

    payload = {
        "suite": "libero",
        "target_suites": target_suites,
        "protocol": {
            "train_demos_per_task": train_demos,
            "episodes_per_task": episodes_per_task,
            "steps": steps,
            "batch_size": batch_size,
            "lr": lr,
            "n_stages": n_stages,
            "s2_blend": s2_blend,
            "seed": seed,
        },
        "train_meta": train_meta,
        "platonic_refiner": platonic_meta,
        "paired_mcnemar": paired_stats,
        "arms": results,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\n[libero] Saved -> {out_json} ({payload['elapsed_sec']}s)", flush=True)
    print("[libero] Paired McNemar:", json.dumps(paired_stats, indent=2), flush=True)
    return payload


# =====================================================================
# Suite 3: 3-Camera 14-DoF Bimanual Handoff & Mid-Air Yank
# =====================================================================

def run_bimanual_suite(
    osj_repo: Path,
    out_json: Path,
    *,
    out_dir: Path | None = None,
    train_steps: int = 750,
    n_demos: int = 28,
    eval_episodes: int = 20,
    n_stages: int = 6,
    s2_blend: float = 0.50,
    seed: int = 0,
    device_str: str = "cuda",
    eval_workers: int = 8,
) -> dict[str, Any]:
    """Run controlled 3-camera 14-DoF Bimanual Handoff ablations on identical collected demos."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    attach_open_solved_repo(osj_repo)
    _patch_robosuite_mujoco_compat()

    import bimanual_handoff as bm  # type: ignore
    from cka_losses import OfficialSADLRegularizer  # type: ignore

    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    _configure_fast_cuda(device)

    cache_dir = Path(out_dir) if out_dir is not None else out_json.parent
    cache_dir.mkdir(parents=True, exist_ok=True)
    n_w = max(1, int(eval_workers))
    pool: _BimanualWorkerPool | None = None
    env: Any = None

    demos_cache = cache_dir / f"bimanual_demos_n{n_demos}_s{seed}.pt"
    if demos_cache.exists():
        demos = torch.load(demos_cache, map_location="cpu", weights_only=False)
        print(f"[bimanual] Reused {len(demos)} cached demos from {demos_cache}", flush=True)
    else:
        t_col = time.time()
        print(f"[bimanual] Collecting {n_demos} bimanual demos (50% mid-air yank, workers={n_w}, hard_reset=False)...", flush=True)
        demos = []
        if n_w > 1:
            pool = _BimanualWorkerPool(osj_repo, n_workers=n_w)
            next_seed = 0
            max_seed = n_demos * 3
            while len(demos) < n_demos and next_seed < max_seed:
                batch_k = min(n_w, max_seed - next_seed)
                jobs = [(next_seed + i, ((len(demos) + i) % 2 == 1)) for i in range(batch_k)]
                next_seed += batch_k
                for wi, (sd, pt) in enumerate(jobs):
                    pool.conns[wi].send(("collect_demo", sd, pt))
                for wi in range(batch_k):
                    ep = pool.conns[wi].recv()
                    if ep is not None and len(demos) < n_demos:
                        demos.append(ep)
                print(f"[bimanual] Demo collection: {len(demos)}/{n_demos} ({time.time() - t_col:.1f}s)", flush=True)
        else:
            env = _make_fast_bimanual_env(bm, with_distractors=False)
            s = 0
            while len(demos) < n_demos and s < n_demos * 3:
                ep = bm.collect_expert_episode(env, seed=s, perturb=(len(demos) % 2 == 1))
                if ep is not None:
                    demos.append(ep)
                s += 1
        torch.save(demos, demos_cache)
        print(f"[bimanual] Collected & cached {len(demos)} demos in {time.time() - t_col:.1f}s.", flush=True)

    all_pr = np.concatenate([d["pr"] for d in demos], axis=0)
    pr_mean = all_pr.mean(axis=0).astype(np.float32)
    pr_std = np.clip(all_pr.std(axis=0), 1e-4, None).astype(np.float32)
    for d in demos:
        d["pr"] = ((d["pr"] - pr_mean) / pr_std).astype(np.float32)

    # Pre-stage all 28 demos (~550 MB uint8) on GPU + precompute valid T=5 windows for zero-copy GPU batching!
    B, T, K = 64, 5, 4
    data_dev = device if device.type == "cuda" else torch.device("cpu")
    av_parts, w0_parts, w1_parts, pr_parts, ac_parts, pv_parts, ph_parts = [], [], [], [], [], [], []
    win_rows: list[list[int]] = []
    offset = 0
    for d in demos:
        L = len(d["act"])
        av_parts.append(d["av"])
        w0_parts.append(d["w0"])
        w1_parts.append(d["w1"])
        pr_parts.append(d["pr"])
        ac_ep = np.empty((L, K * 14), dtype=np.float32)
        pv_ep = np.zeros((L, K * 14), dtype=np.float32)
        for fi in range(L):
            c_idx = np.clip(np.arange(fi, fi + K), 0, L - 1)
            ac_ep[fi] = d["act"][c_idx].reshape(-1)
            pc = np.zeros((K, 14), dtype=np.float32)
            if fi >= K:
                pc[:] = d["act"][fi - K : fi]
            elif fi > 0:
                pc[-fi:] = d["act"][:fi]
            pv_ep[fi] = pc.reshape(-1)
        ac_parts.append(ac_ep)
        pv_parts.append(pv_ep)
        ph_parts.append(np.linspace(0.0, 1.0, L, dtype=np.float32))
        max_s0 = max(1, L - (T - 1) * K - 1)
        for s0 in range(max_s0):
            win_rows.append([offset + min(s0 + i * K, L - 1) for i in range(T)])
        offset += L

    av_gpu = torch.from_numpy(np.concatenate(av_parts, axis=0)).to(data_dev)
    w0_gpu = torch.from_numpy(np.concatenate(w0_parts, axis=0)).to(data_dev)
    w1_gpu = torch.from_numpy(np.concatenate(w1_parts, axis=0)).to(data_dev)
    pr_gpu = torch.from_numpy(np.concatenate(pr_parts, axis=0)).to(data_dev)
    ac_gpu = torch.from_numpy(np.concatenate(ac_parts, axis=0)).to(data_dev)
    pv_gpu = torch.from_numpy(np.concatenate(pv_parts, axis=0)).to(data_dev)
    ph_gpu = torch.from_numpy(np.concatenate(ph_parts, axis=0)).to(data_dev)
    win_gpu = torch.tensor(win_rows, dtype=torch.long, device=data_dev)  # (N_win, T)
    n_win = int(win_gpu.size(0))
    stage_grid = torch.arange(n_stages, device=data_dev, dtype=torch.float32).view(1, 1, n_stages)
    print(f"[bimanual] Pre-staged {offset} frames ({n_win} windows) on {data_dev} (zero-copy GPU batching).", flush=True)

    def _train_bimanual_arm(use_m4: bool) -> tuple[nn.Module, SphereMultimodalDirectActor | None, nn.Module | None]:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = bm.TriCamBimanualINTACT().to(device)
        m4_actor = (
            SphereMultimodalDirectActor(embed_dim=256, action_emb_dim=256, action_dim=56, n_modes=4, hidden_dim=1024, depth=3).to(device)
            if use_m4
            else None
        )
        phase_tan = (
            nn.Sequential(
                nn.Linear(256 + n_stages + 1, 512),
                nn.LayerNorm(512),
                nn.GELU(),
                nn.Linear(512, 256),
            ).to(device)
            if use_m4
            else None
        )
        params = list(model.parameters())
        if m4_actor is not None:
            params += list(m4_actor.parameters())
        if phase_tan is not None:
            params += list(phase_tan.parameters())

        sadl = OfficialSADLRegularizer(sigreg_weight=0.06, sadl_weight=0.06).to(device)
        opt = _make_adamw(params, lr=6e-4, weight_decay=1e-3, device=device)
        use_amp = device.type == "cuda"
        model.train()
        t_tr = time.time()

        for step in range(train_steps):
            lr = 6e-4 * 0.5 * (1.0 + np.cos(np.pi * step / float(train_steps)))
            for pg in opt.param_groups:
                pg["lr"] = lr

            w_idx = win_gpu[torch.randint(0, n_win, (B,), device=data_dev)]  # (B, T)
            av_t = av_gpu[w_idx]
            w0_t = w0_gpu[w_idx]
            w1_t = w1_gpu[w_idx]
            pr_t = pr_gpu[w_idx]
            ac_t = ac_gpu[w_idx]
            pv_t = pv_gpu[w_idx]

            # Vectorized GPU phase jitter (+/-0.08) + 15% phase-drop
            ph_t = ph_gpu[w_idx]  # (B, T)
            jitter = (torch.rand((B, 1), device=data_dev) * 0.16 - 0.08)
            ph_t = (ph_t + jitter).clamp(0.0, 1.0)
            drop_mask = torch.rand((B, 1), device=data_dev) < 0.15
            ph_t = torch.where(drop_mask, torch.zeros_like(ph_t), ph_t)
            lg = -4.0 * ((ph_t.unsqueeze(-1) * float(n_stages - 1)) - stage_grid).square()
            bl_t = F.softmax(lg, dim=-1)
            unif = torch.full_like(bl_t, 1.0 / float(n_stages))
            bl_t = torch.where(drop_mask.unsqueeze(-1), unif, bl_t)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                h_seq, z_seq = model.encode_obs(av_t, w0_t, w1_t, pr_t)
                act_emb = model.action_encoder(ac_t)
                prefix = 3
                starts = list(range(T - prefix))
                ctx = torch.cat([z_seq[:, i : i + prefix] for i in starts], 0)
                ae = torch.cat([act_emb[:, i : i + prefix] for i in starts], 0)
                raw = model.predictor(ctx, ae)
                proj = model.pred_proj(raw.reshape(-1, 256)).reshape_as(raw)
                wins = proj.split(B, 0)
                z_pred = torch.cat([wins[0]] + [w[:, -1:] for w in wins[1:]], 1)

                loss_fwd = (z_pred.float() - z_seq[:, 1:].float()).square().mean()
                loss_reg = sadl(h_seq, z_seq)["loss"]

                zc = z_seq[:, :-1].reshape(-1, 256)
                zn = z_seq[:, 1:].reshape(-1, 256)
                ac = ac_t[:, :-1].reshape(-1, K * 14)
                pv = pv_t[:, :-1].reshape(-1, K * 14)
                m_loc = zn - zc
                pe = model.action_encoder(pv[:, None, :])[:, 0]

                if phase_tan is not None:
                    cond = torch.cat([zc.detach().float(), bl_t[:, :-1].reshape(-1, n_stages), ph_t[:, :-1].reshape(-1, 1)], dim=-1)
                    m_hat = phase_tan(cond)
                else:
                    m_hat = model.task_tangent(zc.detach().float())

                if m4_actor is not None:
                    o1 = m4_actor.action_loss(zc.float(), m_loc.float(), pe.float(), ac.float())
                    o2 = m4_actor.action_loss(zc.detach().float(), m_hat.float(), pe.float(), ac.float())
                    loss_act = o1["loss"] + o2["loss"]
                    mae_val = float(o2["mae"].item())
                else:
                    mu1, ls1 = model.intent_actor(zc.float(), m_loc.float(), pe.float())
                    mu2, _ = model.intent_actor(zc.detach().float(), m_hat.float(), pe.float())
                    loss_act_loc = 2.5 * F.smooth_l1_loss(mu1.float(), ac.float(), beta=0.02) + 0.2 * (
                        0.5 * ((ac.float() - mu1.float()).square() * (-2 * ls1.float()).exp() + 2 * ls1.float()).mean()
                    )
                    loss_act = loss_act_loc + 2.5 * F.smooth_l1_loss(mu2.float(), ac.float(), beta=0.02)
                    mae_val = float((mu2.float() - ac.float()).abs().mean().item())

                loss_tan = F.smooth_l1_loss(m_hat.float(), m_loc.detach().float(), beta=0.05) + (
                    1.0 - F.cosine_similarity(m_hat.float(), m_loc.detach().float(), dim=-1).mean()
                )
                loss = loss_fwd + loss_reg + loss_act + loss_tan

            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if (step + 1) % 150 == 0 or step == train_steps - 1:
                tag = "sphere_m4_s2" if use_m4 else "v0_bimanual"
                el = max(1e-3, time.time() - t_tr)
                print(
                    f"[bimanual {tag}] step {step+1}/{train_steps} ({(step+1)/el:.1f} st/s) | loss={loss.item():.4f} mae={mae_val:.4f}",
                    flush=True,
                )

        model.eval()
        if m4_actor is not None:
            m4_actor.eval()
        if phase_tan is not None:
            phase_tan.eval()
        return model, m4_actor, phase_tan

    @torch.no_grad()
    def _fit_bm_phase_mem(
        model: nn.Module,
    ) -> tuple[SphereSubgoalPhaseMemory, OrthogonalProcrustesRefiner | None, dict[str, Any]]:
        trajs = []
        zp_eps, zt_eps = [], []
        use_amp = device.type == "cuda"
        for d in demos:
            L = len(d["act"])
            idxs = np.arange(0, L, 4)
            av = torch.from_numpy(d["av"][idxs]).to(device)
            w0 = torch.from_numpy(d["w0"][idxs]).to(device)
            w1 = torch.from_numpy(d["w1"][idxs]).to(device)
            pr = torch.from_numpy(d["pr"][idxs]).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                _, zs = model.encode_obs(av, w0, w1, pr)
            zf = zs.float()
            trajs.append(zf.cpu())

            if len(idxs) >= 4:
                ac_seq = [d["act"][np.clip(np.arange(fi, fi + 4), 0, L - 1)].reshape(-1) for fi in idxs]
                ac_t = torch.from_numpy(np.stack(ac_seq)).unsqueeze(0).to(device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    ae = model.action_encoder(ac_t.float())
                    prefix = 3
                    starts = list(range(len(idxs) - prefix))
                    ctx = torch.cat([zf.unsqueeze(0)[:, i : i + prefix] for i in starts], dim=0)
                    ae_w = torch.cat([ae[:, i : i + prefix] for i in starts], dim=0)
                    raw = model.predictor(ctx, ae_w)
                    proj = model.pred_proj(raw.reshape(-1, 256)).reshape_as(raw)
                wins = proj.split(1, dim=0)
                z_pred = torch.cat([wins[0]] + [w[:, -1:] for w in wins[1:]], dim=1)[0]
                zp_eps.append(z_pred.float().cpu())
                zt_eps.append(zf[1:].cpu())

        pm = SphereSubgoalPhaseMemory(
            n_stages=n_stages, advance_tol_scale=1.15, progress_advance_thresh=0.80,
            min_dwell_steps=2, max_stage_steps=14, stage_horizon_div=4.0, top_m_demos=3,
        )
        pm.fit_task("bimanual", trajs)
        ref, ref_info = fit_self_gated_platonic_refiner(zp_eps, zt_eps, rank_k=16, min_mse_ratio=0.85)
        if ref is not None:
            ref = ref.to(device)
        print(f"[bimanual] Platonic RolloutSelfRefiner: {ref_info}", flush=True)
        return pm, ref, ref_info

    @torch.inference_mode()
    def _eval_bm_arm(
        model: nn.Module,
        m4_actor: SphereMultimodalDirectActor | None,
        phase_tan: nn.Module | None,
        pmem: SphereSubgoalPhaseMemory | None,
        refiner: OrthogonalProcrustesRefiner | None,
        *,
        use_guarded_a: bool,
        midair_perturb: bool,
        ep_seed: int,
    ) -> bool:
        np.random.seed(ep_seed)
        obs = env.reset()
        bid = env.sim.model.body_name2id(env.red_block.root_body)
        exec_buf: list[np.ndarray] = []
        prev_a = np.zeros((1, 4 * 14), dtype=np.float32)
        z_hist: list[torch.Tensor] = []
        act_hist: list[torch.Tensor] = []
        suspended_q = None
        if pmem is not None:
            pmem.reset("bimanual")
        plan = np.zeros((4, 14), dtype=np.float32)
        use_amp = device.type == "cuda"

        def _pred_next(cand_a: torch.Tensor) -> torch.Tensor:
            K_c = cand_a.size(0)
            H = min(len(z_hist), 3)
            z_ctx = torch.cat(z_hist[-H:], dim=0).unsqueeze(0).expand(K_c, H, 256)
            if H > 1 and len(act_hist) >= H - 1:
                pa = torch.cat(act_hist[-(H - 1):], dim=0).unsqueeze(0).expand(K_c, H - 1, 56)
                a_seq = torch.cat([pa, cand_a.unsqueeze(1)], dim=1)
            else:
                a_seq = cand_a.unsqueeze(1)
                z_ctx = z_ctx[:, -1:, :]
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                ae = model.action_encoder(a_seq.float())
                raw = model.predictor(z_ctx.float(), ae.float())
                out_z = model.pred_proj(raw[:, -1])
            out_z = out_z.float()
            if refiner is not None:
                out_z = refiner(out_z)
            return out_z

        for step in range(185):
            if midair_perturb and step == 12:
                q = env.sim.data.get_joint_qpos(env.red_block.joints[0]).copy()
                q[:3] += np.array([0.045, 0.040, 0.095])
                q[3:] = np.array([1.0, 0.0, 0.0, 0.0])
                suspended_q = q.copy()
            if suspended_q is not None:
                bpos_now = env.sim.data.body_xpos[bid]
                if np.linalg.norm(env._eef0_xpos - bpos_now) < 0.065 and step > 24 and exec_buf and exec_buf[-1][6] > 0.2:
                    suspended_q = None
                else:
                    env.sim.data.set_joint_qpos(env.red_block.joints[0], suspended_q)
                    env.sim.data.set_joint_qvel(env.red_block.joints[0], np.zeros(6))
                    env.sim.forward()

            if step % 4 == 0:
                av = torch.from_numpy(np.transpose(obs["agentview_image"], (2, 0, 1))[None]).to(device)
                w0 = torch.from_numpy(np.transpose(obs["robot0_eye_in_hand_image"], (2, 0, 1))[None]).to(device)
                w1 = torch.from_numpy(np.transpose(obs["robot1_eye_in_hand_image"], (2, 0, 1))[None]).to(device)
                pr = torch.from_numpy(((bm.extract_bimanual_proprio(obs) - pr_mean) / pr_std)[None]).to(device)
                if exec_buf:
                    rec = np.stack(exec_buf[-4:], axis=0)
                    pc = np.zeros((4, 14), dtype=np.float32)
                    pc[-len(rec) :] = rec
                    prev_a = pc.reshape(1, -1)

                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    _, z_t = model.encode_obs(av, w0, w1, pr)
                z_t = z_t.float()
                z_hist.append(z_t)
                if len(z_hist) > 3:
                    z_hist = z_hist[-3:]

                s2_out = pmem.step(z_t, s2_blend=s2_blend) if pmem is not None else None
                if phase_tan is not None and s2_out is not None:
                    p_t = torch.tensor([[s2_out["progress"]]], device=device, dtype=torch.float32)
                    m_base = phase_tan(torch.cat([z_t, s2_out["belief"], p_t], dim=-1))
                else:
                    m_base = model.task_tangent(z_t)

                pe = model.action_encoder(torch.from_numpy(prev_a).to(device)[:, None, :].float())[:, 0]
                proposals = [m_base]
                if s2_out is not None:
                    eff_blend = float(s2_out["eff_s2_blend"])
                    ood_trust = float(s2_out["ood_trust"])
                    if eff_blend > 0.05 and ood_trust >= 0.50:
                        m_s2 = s2_out["m_s2"]
                        scale = (m_base.norm(dim=-1, keepdim=True).clamp_min(1e-4) / m_s2.norm(dim=-1, keepdim=True).clamp_min(1e-4)).clamp(0.5, 1.5)
                        m_s2_s = m_s2 * scale
                        align_cos = float(F.cosine_similarity(m_base, m_s2_s, dim=-1, eps=1e-6).item())
                        if align_cos < 0.15:
                            w_nudge = min(0.30, eff_blend)
                            m_fused = (1.0 - w_nudge) * m_base + w_nudge * m_s2_s
                            proposals = [m_base, m_fused] if phase_tan is not None else [m_fused, m_base]

                if m4_actor is not None:
                    m_stk = torch.stack(proposals, dim=1)
                    if use_guarded_a:
                        act_flat, _ = m4_actor.refine_guarded_m4(
                            z_t, m_stk, pe, lambda _z, a: _pred_next(a), z_target=None,
                            n_samples=64, n_iters=2, topk=8, init_std=0.06, action_reg=0.25,
                        )
                    else:
                        act_flat, _ = m4_actor.select_direct_m4(
                            z_t, m_stk, pe, lambda _z, a: _pred_next(a), z_target=None, prior_weight=0.05,
                        )
                elif len(proposals) > 1:
                    cands = torch.cat(
                        [model.intent_actor.action_mean(z_t, m_p, pe).clamp(-1.0, 1.0) for m_p in proposals], dim=0
                    )
                    z_next = _pred_next(cands)
                    dz_pred = z_next - z_t
                    m_ref = proposals[0].expand_as(dz_pred)
                    costs = (dz_pred - m_ref).square().mean(dim=-1) + 0.25 * (
                        1.0 - F.cosine_similarity(dz_pred, m_ref, dim=-1, eps=1e-6)
                    )
                    best_i = int(costs.argmin().item())
                    act_flat = cands[best_i : best_i + 1]
                else:
                    act_flat = model.intent_actor.action_mean(z_t, m_base, pe).clamp(-1.0, 1.0)

                act_hist.append(act_flat)
                if len(act_hist) > 3:
                    act_hist = act_hist[-3:]
                plan = act_flat.view(4, 14).cpu().numpy()

            act = plan[step % 4]
            exec_buf.append(act.astype(np.float32))
            obs, _, _, _ = env.step(act.astype(np.float64))
            if env._check_success() and exec_buf[-1][13] < 0.0:
                return True
        return False

    @torch.inference_mode()
    def _eval_bm_arm_parallel(
        pool_ref: _BimanualWorkerPool,
        arm_name: str,
        model: nn.Module,
        m4_actor: SphereMultimodalDirectActor | None,
        phase_tan: nn.Module | None,
        base_pmem: SphereSubgoalPhaseMemory | None,
        refiner: OrthogonalProcrustesRefiner | None,
        *,
        use_guarded_a: bool,
        midair_perturb: bool,
        seeds: list[int],
    ) -> list[int]:
        """Run `len(seeds)` episodes in parallel across `pool_ref` workers with batched GPU `encode_obs`."""
        use_amp = device.type == "cuda"
        tag = "yank" if midair_perturb else "clean"
        hits_by_idx: dict[int, int] = {}
        n_total = len(seeds)
        n_par = pool_ref.n_workers
        t_start = time.time()

        def _pred_next_for_slot(z_h: list[torch.Tensor], a_h: list[torch.Tensor], cand_a: torch.Tensor) -> torch.Tensor:
            K_c = cand_a.size(0)
            H = min(len(z_h), 3)
            z_ctx = torch.cat(z_h[-H:], dim=0).unsqueeze(0).expand(K_c, H, 256)
            if H > 1 and len(a_h) >= H - 1:
                pa = torch.cat(a_h[-(H - 1):], dim=0).unsqueeze(0).expand(K_c, H - 1, 56)
                a_seq = torch.cat([pa, cand_a.unsqueeze(1)], dim=1)
            else:
                a_seq = cand_a.unsqueeze(1)
                z_ctx = z_ctx[:, -1:, :]
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                ae = model.action_encoder(a_seq.float())
                raw = model.predictor(z_ctx.float(), ae.float())
                out_z = model.pred_proj(raw[:, -1])
            out_z = out_z.float()
            if refiner is not None:
                out_z = refiner(out_z)
            return out_z

        for batch_start in range(0, n_total, n_par):
            batch_idxs = list(range(batch_start, min(n_total, batch_start + n_par)))
            active = list(range(len(batch_idxs)))
            obs_map: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
            pmem_map: dict[int, SphereSubgoalPhaseMemory | None] = {}
            z_hist_map: dict[int, list[torch.Tensor]] = {}
            act_hist_map: dict[int, list[torch.Tensor]] = {}

            for wi in active:
                pool_ref.conns[wi].send(("reset_ep", seeds[batch_idxs[wi]], midair_perturb))
            for wi in active:
                obs_map[wi] = pool_ref.conns[wi].recv()
                if base_pmem is not None:
                    pm = copy.copy(base_pmem)
                    pm.reset("bimanual")
                    pmem_map[wi] = pm
                else:
                    pmem_map[wi] = None
                z_hist_map[wi] = []
                act_hist_map[wi] = []

            while active:
                av_b = torch.from_numpy(np.stack([obs_map[wi][0] for wi in active], axis=0)).to(device, non_blocking=True)
                w0_b = torch.from_numpy(np.stack([obs_map[wi][1] for wi in active], axis=0)).to(device, non_blocking=True)
                w1_b = torch.from_numpy(np.stack([obs_map[wi][2] for wi in active], axis=0)).to(device, non_blocking=True)
                pr_b = torch.from_numpy(
                    np.stack([(obs_map[wi][3] - pr_mean) / pr_std for wi in active], axis=0)
                ).to(device, non_blocking=True)
                pa_b = torch.from_numpy(np.stack([obs_map[wi][4] for wi in active], axis=0)).to(device, non_blocking=True)

                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                    _, z_batch = model.encode_obs(av_b, w0_b, w1_b, pr_b)
                    pe_batch = model.action_encoder(pa_b[:, None, :].float())[:, 0]
                z_batch = z_batch.float()
                pe_batch = pe_batch.float()

                for bi, wi in enumerate(active):
                    z_t = z_batch[bi : bi + 1]
                    pe = pe_batch[bi : bi + 1]
                    z_hist_map[wi].append(z_t)
                    if len(z_hist_map[wi]) > 3:
                        z_hist_map[wi] = z_hist_map[wi][-3:]

                    pm = pmem_map[wi]
                    s2_out = pm.step(z_t, s2_blend=s2_blend) if pm is not None else None
                    if phase_tan is not None and s2_out is not None:
                        p_t = torch.tensor([[s2_out["progress"]]], device=device, dtype=torch.float32)
                        m_base = phase_tan(torch.cat([z_t, s2_out["belief"], p_t], dim=-1))
                    else:
                        m_base = model.task_tangent(z_t)

                    proposals = [m_base]
                    if s2_out is not None:
                        eff_blend = float(s2_out["eff_s2_blend"])
                        ood_trust = float(s2_out["ood_trust"])
                        if eff_blend > 0.05 and ood_trust >= 0.50:
                            m_s2 = s2_out["m_s2"]
                            scale = (
                                m_base.norm(dim=-1, keepdim=True).clamp_min(1e-4)
                                / m_s2.norm(dim=-1, keepdim=True).clamp_min(1e-4)
                            ).clamp(0.5, 1.5)
                            m_s2_s = m_s2 * scale
                            align_cos = float(F.cosine_similarity(m_base, m_s2_s, dim=-1, eps=1e-6).item())
                            if align_cos < 0.15:
                                w_nudge = min(0.30, eff_blend)
                                m_fused = (1.0 - w_nudge) * m_base + w_nudge * m_s2_s
                                proposals = [m_base, m_fused] if phase_tan is not None else [m_fused, m_base]

                    z_h_ref = z_hist_map[wi]
                    a_h_ref = act_hist_map[wi]
                    if m4_actor is not None:
                        m_stk = torch.stack(proposals, dim=1)
                        if use_guarded_a:
                            act_flat, _ = m4_actor.refine_guarded_m4(
                                z_t, m_stk, pe, lambda _z, a: _pred_next_for_slot(z_h_ref, a_h_ref, a),
                                z_target=None, n_samples=64, n_iters=2, topk=8, init_std=0.06, action_reg=0.25,
                            )
                        else:
                            act_flat, _ = m4_actor.select_direct_m4(
                                z_t, m_stk, pe, lambda _z, a: _pred_next_for_slot(z_h_ref, a_h_ref, a),
                                z_target=None, prior_weight=0.05,
                            )
                    elif len(proposals) > 1:
                        cands = torch.cat(
                            [model.intent_actor.action_mean(z_t, m_p, pe).clamp(-1.0, 1.0) for m_p in proposals], dim=0
                        )
                        z_next = _pred_next_for_slot(z_h_ref, a_h_ref, cands)
                        dz_pred = z_next - z_t
                        m_ref = proposals[0].expand_as(dz_pred)
                        costs = (dz_pred - m_ref).square().mean(dim=-1) + 0.25 * (
                            1.0 - F.cosine_similarity(dz_pred, m_ref, dim=-1, eps=1e-6)
                        )
                        best_i = int(costs.argmin().item())
                        act_flat = cands[best_i : best_i + 1]
                    else:
                        act_flat = model.intent_actor.action_mean(z_t, m_base, pe).clamp(-1.0, 1.0)

                    act_hist_map[wi].append(act_flat)
                    if len(act_hist_map[wi]) > 3:
                        act_hist_map[wi] = act_hist_map[wi][-3:]
                    pool_ref.conns[wi].send(("step_chunk", act_flat.view(4, 14).cpu().numpy()))

                next_active = []
                for wi in active:
                    av_n, w0_n, w1_n, pr_n, pa_n, done, succeeded = pool_ref.conns[wi].recv()
                    if done:
                        hits_by_idx[batch_idxs[wi]] = int(succeeded)
                    else:
                        obs_map[wi] = (av_n, w0_n, w1_n, pr_n, pa_n)
                        next_active.append(wi)
                active = next_active

            done_so_far = len(hits_by_idx)
            hits_so_far = sum(hits_by_idx.values())
            print(
                f"  [bimanual] {arm_name:24s} ({tag:5s}): {done_so_far:2d}/{n_total} eps "
                f"| hits={hits_so_far}/{done_so_far} ({hits_so_far/max(1,done_so_far)*100:5.1f}%) "
                f"| {time.time() - t_start:.1f}s",
                flush=True,
            )

        return [hits_by_idx[i] for i in range(n_total)]

    def _load_or_train_bm(use_m4: bool):
        tag = "sphere_m4_s2" if use_m4 else "v0_bimanual"
        ckpt_path = cache_dir / f"bm_{tag}_steps{train_steps}_s{seed}.pt"
        if ckpt_path.exists():
            print(f"[bimanual] Reusing trained checkpoint -> {ckpt_path}", flush=True)
            sd = torch.load(ckpt_path, map_location=device, weights_only=False)
            model = bm.TriCamBimanualINTACT().to(device)
            model.load_state_dict(sd["model"])
            model.eval()
            m4_actor = None
            phase_tan = None
            if use_m4:
                m4_actor = SphereMultimodalDirectActor(
                    embed_dim=256, action_emb_dim=256, action_dim=K * 14, n_modes=4, hidden_dim=1024, depth=3
                ).to(device)
                m4_actor.load_state_dict(sd["m4_actor"])
                m4_actor.eval()
                phase_tan = nn.Sequential(
                    nn.Linear(256 + n_stages + 1, 512),
                    nn.LayerNorm(512),
                    nn.GELU(),
                    nn.Linear(512, 256),
                ).to(device)
                phase_tan.load_state_dict(sd["phase_tan"])
                phase_tan.eval()
            return model, m4_actor, phase_tan
        model, m4_actor, phase_tan = _train_bimanual_arm(use_m4=use_m4)
        torch.save(
            {
                "model": _clean_state_dict(model),
                "m4_actor": _clean_state_dict(m4_actor) if m4_actor is not None else None,
                "phase_tan": _clean_state_dict(phase_tan) if phase_tan is not None else None,
            },
            ckpt_path,
        )
        print(f"[bimanual] Saved checkpoint -> {ckpt_path}", flush=True)
        return model, m4_actor, phase_tan

    try:
        v0_model, _, _ = _load_or_train_bm(use_m4=False)
        v0_pmem, v0_ref, v0_ref_info = _fit_bm_phase_mem(v0_model)
        sp_model, sp_m4, sp_ptan = _load_or_train_bm(use_m4=True)
        sp_pmem, sp_ref, sp_ref_info = _fit_bm_phase_mem(sp_model)

        arm_specs = [
            ("v0_bimanual_intact", v0_model, None, None, None, None, False),
            ("v0_bimanual_plus_s2", v0_model, None, None, v0_pmem, v0_ref, False),
            ("sphere_bimanual_m4_s2", sp_model, sp_m4, sp_ptan, sp_pmem, sp_ref, False),
            ("sphere_bimanual_full", sp_model, sp_m4, sp_ptan, sp_pmem, sp_ref, True),
        ]
        eval_seeds = list(range(200, 200 + eval_episodes))
        if n_w > 1 and pool is None:
            pool = _BimanualWorkerPool(osj_repo, n_workers=n_w)
        elif n_w <= 1 and env is None:
            env = _make_fast_bimanual_env(bm, with_distractors=False)

        arms_out: dict[str, Any] = {}
        for name, mdl, m4a, ptn, pmm, rfn, uga in arm_specs:
            if pool is not None:
                clean_hits = _eval_bm_arm_parallel(
                    pool, name, mdl, m4a, ptn, pmm, rfn, use_guarded_a=uga, midair_perturb=False, seeds=eval_seeds
                )
                yank_hits = _eval_bm_arm_parallel(
                    pool, name, mdl, m4a, ptn, pmm, rfn, use_guarded_a=uga, midair_perturb=True, seeds=eval_seeds
                )
            else:
                clean_hits = [int(_eval_bm_arm(mdl, m4a, ptn, pmm, rfn, use_guarded_a=uga, midair_perturb=False, ep_seed=sd)) for sd in eval_seeds]
                yank_hits = [int(_eval_bm_arm(mdl, m4a, ptn, pmm, rfn, use_guarded_a=uga, midair_perturb=True, ep_seed=sd)) for sd in eval_seeds]
            arms_out[name] = {
                "clean_sr": round(float(np.mean(clean_hits)), 4),
                "midair_yank_sr": round(float(np.mean(yank_hits)), 4),
                "pooled_sr": round(float(np.mean(clean_hits + yank_hits)), 4),
                "clean_hits": clean_hits,
                "yank_hits": yank_hits,
            }
            print(
                f"[bimanual] {name:24s} | clean={arms_out[name]['clean_sr']*100:5.1f}% "
                f"| midair_yank={arms_out[name]['midair_yank_sr']*100:5.1f}% "
                f"| pooled={arms_out[name]['pooled_sr']*100:5.1f}%",
                flush=True,
            )
    finally:
        if pool is not None:
            pool.close()
        if env is not None:
            env.close()

    v0_pool = arms_out["v0_bimanual_intact"]["clean_hits"] + arms_out["v0_bimanual_intact"]["yank_hits"]
    paired_stats = {
        f"{name}_vs_v0_pooled": paired_mcnemar(
            arms_out[name]["clean_hits"] + arms_out[name]["yank_hits"], v0_pool
        )
        for name in ("v0_bimanual_plus_s2", "sphere_bimanual_m4_s2", "sphere_bimanual_full")
    }
    payload = {
        "suite": "bimanual",
        "protocol": {"n_demos": len(demos), "train_steps": train_steps, "eval_episodes": eval_episodes, "n_stages": n_stages},
        "platonic_refiner": {"v0": v0_ref_info, "sphere": sp_ref_info},
        "paired_mcnemar": paired_stats,
        "arms": arms_out,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\n[bimanual] Saved -> {out_json} ({payload['elapsed_sec']}s)", flush=True)
    return payload


# =====================================================================
# CLI Entrypoint
# =====================================================================

def main() -> None:
    p = argparse.ArgumentParser(description="Sphere-INTACT Phase 2 live harness for open_solved_jepa benchmarks")
    p.add_argument("--suite", choices=["bidir3d", "libero10", "libero40", "bimanual"], required=True)
    p.add_argument("--osj-repo", type=str, required=True, help="Path to cloned vanwayplus/open_solved_jepa repo")
    p.add_argument("--out-dir", type=str, default="./phase2_runs")
    p.add_argument("--out-json", type=str, default="")
    p.add_argument("--data-root", type=str, default="./data")
    p.add_argument(
        "--arms",
        type=str,
        default="v0_platonic_intact,v0_plus_s2_zero_retrain,sphere_m4_direct,sphere_full_direct_m4,sphere_full_guarded_a",
    )
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--va-steps", type=int, default=1400)
    p.add_argument("--align-steps", type=int, default=1200)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--train-demos", type=int, default=20)
    p.add_argument("--eval-episodes", type=int, default=16)
    p.add_argument("--eval-workers", type=int, default=8, help="Parallel MuJoCo EGL env workers for batched GPU eval")
    p.add_argument("--n-stages", type=int, default=4)
    p.add_argument("--s2-blend", type=float, default=0.45)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile on LIBERO encoder & predictor")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_json = Path(args.out_json) if args.out_json else (out_dir / f"phase2_{args.suite}.json")
    osj_repo = Path(args.osj_repo)

    if args.suite == "bidir3d":
        run_bidir3d_suite(
            osj_repo=osj_repo,
            out_json=out_json,
            seed=args.seed,
            va_steps=args.va_steps,
            align_steps=args.align_steps,
            eval_episodes=args.eval_episodes,
            device_str=args.device,
        )
    elif args.suite in ("libero10", "libero40"):
        target_suites = (
            ["libero_10"]
            if args.suite == "libero10"
            else ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
        )
        arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]
        ep_per_task = args.eval_episodes if args.eval_episodes <= 10 else 5
        run_libero_suite(
            osj_repo=osj_repo,
            out_dir=out_dir,
            out_json=out_json,
            target_suites=target_suites,
            arms=arm_list,
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
            train_demos=args.train_demos,
            episodes_per_task=ep_per_task,
            n_stages=args.n_stages,
            s2_blend=args.s2_blend,
            seed=3072 if args.seed == 2026 else args.seed,
            data_root=args.data_root,
            device_str=args.device,
            use_compile=args.compile,
            eval_workers=args.eval_workers,
        )
    elif args.suite == "bimanual":
        run_bimanual_suite(
            osj_repo=osj_repo,
            out_json=out_json,
            out_dir=out_dir,
            train_steps=args.steps if args.steps != 2000 else 750,
            eval_episodes=args.eval_episodes,
            n_stages=args.n_stages if args.n_stages != 4 else 6,
            s2_blend=args.s2_blend,
            seed=0 if args.seed == 2026 else args.seed,
            device_str=args.device,
            eval_workers=args.eval_workers,
        )


if __name__ == "__main__":
    main()
