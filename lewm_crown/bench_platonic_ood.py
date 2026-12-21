#!/usr/bin/env python3
"""Controlled 5-Arm Benchmark for Platonic Self-Refinement & Sphere Gauge Rotations on SWM.

Evaluates on real 224x224 stable-worldmodel checkpoints (or any encoder+predictor):
  1. ``rollout-drift``: repairs open-loop h-step imagined rollout drift (z_hat_h -> z_true_h)
     on strictly disjoint held-out episodes (overlap_eps == 0).
  2. ``visual-ood``: repairs few-shot test-time visual OOD shifts (brightness/contrast/hue/blur/
     spatial jitter) with N_anchors paired frames (e.g. 16-32) on strictly disjoint episodes.

Controlled Single-Factor Arms:
  - ``identity`` (raw drifted / OOD latent)
  - ``mean_shift`` (1D additive steering baseline)
  - ``shuffled_procrustes`` (negative control: mean shift preserved, pairings scrambled)
  - ``procrustes_global`` (closed-form 1-SVD rigid SO(d) rotation, optional --rank-k)
  - ``sphere_gauge`` (state-dependent Lie-algebra sphere rotation R(b_t) in SO(d))
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .platonic_refiner import (
    MeanShiftRefiner,
    OrthogonalProcrustesRefiner,
    RolloutSelfRefiner,
    SphereGaugeRefiner,
    evaluate_refiner_metrics,
    run_refiner_ablation_suite,
)


def apply_visual_ood_shift(
    imgs: torch.Tensor,
    shift_type: str = "color_contrast",
    severity: float = 1.0,
) -> torch.Tensor:
    """Apply deterministic, reproducible visual OOD perturbations to ``(N, C, H, W)`` frames.

    Works on either ImageNet-normalized tensors or ``[0, 1]`` tensors without torchvision RNG drift.
    """
    x = imgs.float()
    s = float(severity)
    if shift_type == "color_contrast":
        # Channel-wise lighting tint + contrast compression (mimics room lighting / camera white-balance shift)
        tint = torch.tensor([1.0 + 0.25 * s, 1.0 - 0.15 * s, 1.0 + 0.10 * s], device=x.device).view(1, 3, 1, 1)
        bias = torch.tensor([0.20 * s, -0.15 * s, 0.25 * s], device=x.device).view(1, 3, 1, 1)
        mu = x.mean(dim=(-2, -1), keepdim=True)
        return (x - mu) * (1.0 - 0.30 * min(s, 2.0)) * tint + mu + bias
    if shift_type == "spatial_roll":
        # Mild camera-mount shift (4-8 pixels on 224x224, or proportional on smaller images)
        H, W = int(x.shape[-2]), int(x.shape[-1])
        dy = max(1, int(round(0.03 * s * H)))
        dx = max(1, int(round(0.03 * s * W)))
        return torch.roll(x, shifts=(dy, -dx), dims=(-2, -1))
    if shift_type == "blur_dim":
        # Low-pass optical defocus + dim exposure
        k = max(3, int(2 * round(2 * s) + 1))
        pad = k // 2
        blurred = F.avg_pool2d(F.pad(x, (pad, pad, pad, pad), mode="reflect"), kernel_size=k, stride=1)
        return 0.75 * blurred - 0.15 * s
    if shift_type == "two_regime_lighting":
        # Spatially/episode-varying shift: first half gets warm bright tint, second half cool dim tint
        # (tests whether state-dependent SphereGauge R(b_t) beats any single global Procrustes R!)
        n = x.size(0)
        half = n // 2
        warm = apply_visual_ood_shift(x[:half], "color_contrast", severity=s)
        cool_tint = torch.tensor([1.0 - 0.25 * s, 1.0 + 0.10 * s, 1.0 + 0.30 * s], device=x.device).view(1, 3, 1, 1)
        cool_bias = torch.tensor([-0.25 * s, 0.10 * s, 0.30 * s], device=x.device).view(1, 3, 1, 1)
        cool = x[half:] * cool_tint + cool_bias
        return torch.cat([warm, cool], dim=0)
    raise ValueError(f"Unknown shift_type: {shift_type}")


def evaluate_rollout_drift_ablations(
    z_imag_tr: torch.Tensor,
    z_true_tr: torch.Tensor,
    z_imag_te: torch.Tensor,
    z_true_te: torch.Tensor,
    *,
    beliefs_tr: torch.Tensor | None = None,
    beliefs_te: torch.Tensor | None = None,
    arms: tuple[str, ...] = (
        "identity",
        "mean_shift",
        "shuffled_procrustes",
        "procrustes_global",
        "sphere_gauge",
    ),
    n_states: int = 16,
    lie_rank: int = 8,
    rank_k: int | None = None,
    gauge_steps: int = 120,
    seed: int = 0,
) -> dict[str, Any]:
    """Benchmark all 5 refiners across every horizon ``h = 1..H`` on strictly disjoint train/test rollouts."""
    H = int(z_imag_tr.shape[1])
    D = int(z_imag_tr.shape[2])
    summary: dict[str, Any] = {"horizon": H, "latent_dim": D, "arms": {}}
    for arm in arms:
        ref = RolloutSelfRefiner(
            D,
            horizon=H,
            mode=arm,
            n_states=n_states,
            lie_rank=lie_rank,
            rank_k=rank_k,
            seed=seed,
        ).to(z_imag_tr.device)
        ref.fit_rollouts(z_imag_tr, z_true_tr, beliefs=beliefs_tr, gauge_steps=gauge_steps, seed=seed)
        with torch.no_grad():
            z_ref = ref(z_imag_te, beliefs=beliefs_te)
            per_h = [evaluate_refiner_metrics(z_ref[:, h], z_true_te[:, h]) for h in range(H)]
            agg = evaluate_refiner_metrics(z_ref, z_true_te)
            agg["pooled_r1"] = float(agg["r1"])
            agg["r1"] = float(sum(m["r1"] for m in per_h) / max(len(per_h), 1))
        summary["arms"][arm] = {"overall": agg, "per_horizon": per_h}
    return summary


def evaluate_visual_ood_ablations(
    z_ood_tr: torch.Tensor,
    z_clean_tr: torch.Tensor,
    z_ood_te: torch.Tensor,
    z_clean_te: torch.Tensor,
    *,
    beliefs_tr: torch.Tensor | None = None,
    beliefs_te: torch.Tensor | None = None,
    n_states: int = 16,
    lie_rank: int = 8,
    rank_k: int | None = None,
    gauge_steps: int = 150,
    seed: int = 0,
) -> dict[str, dict[str, float]]:
    """Run controlled 5-arm visual OOD shift benchmark with few-shot paired anchors."""
    return run_refiner_ablation_suite(
        z_ood_tr,
        z_clean_tr,
        z_ood_te,
        z_clean_te,
        beliefs_tr=beliefs_tr,
        beliefs_te=beliefs_te,
        n_states=n_states,
        lie_rank=lie_rank,
        rank_k=rank_k,
        gauge_steps=gauge_steps,
        seed=seed,
    )


def _auto_device(req: str) -> torch.device:
    if req != "auto":
        return torch.device(req)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _extract_clip_episode_ids(dataset: Any) -> Any:
    """Return per-clip episode IDs aligned 1:1 with ``dataset[i]`` across all SWM HDF5 datasets."""
    import numpy as np

    clip_indices = getattr(dataset, "clip_indices", None)
    if clip_indices is not None and len(clip_indices) == len(dataset):
        return np.asarray([int(c[0]) for c in clip_indices], dtype=np.int64)
    for col in ("episode_idx", "ep_idx"):
        try:
            vals = np.asarray(dataset.get_col_data(col), dtype=np.int64)
            if len(vals) >= len(dataset):
                return vals[: len(dataset)]
        except Exception:
            continue
    raise KeyError("Could not determine clip episode IDs (neither clip_indices, episode_idx, nor ep_idx found)")


def _resolve_eff_rank_k(requested: int | None, n_samples: int, latent_dim: int) -> int | None:
    """Prevent null-space SVD overfitting when ``n_samples < latent_dim`` (``--rank-k 0`` forces full rank)."""
    if requested is not None:
        return None if int(requested) <= 0 else min(int(requested), int(latent_dim))
    if int(n_samples) < int(latent_dim):
        return min(16, max(4, int(n_samples) // 4), int(latent_dim) - 1)
    return None


def run_swm_platonic_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    """Run real 224x224 SWM checkpoint benchmark for rollout-drift and/or visual-ood."""
    import numpy as np
    import stable_pretraining as spt
    import stable_worldmodel as swm
    from sklearn import preprocessing
    from torchvision.transforms import v2 as transforms

    from .swm_sphere_intact import (
        build_swm_sphere_intact,
        extract_state_dict,
        infer_checkpoint_build_kwargs,
        remap_and_load_stage1_state_dict,
    )

    dev = _auto_device(args.device)
    transform_img = transforms.Compose([
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(**spt.data.dataset_stats.ImageNet),
        transforms.Resize(size=(args.img_size, args.img_size)),
    ])
    dataset = swm.data.load_dataset(
        args.dataset,
        num_steps=args.horizon + 1,
        frameskip=args.action_block,
        keys_to_load=["pixels", "action"],
        keys_to_cache=["action"],
    )
    clip_ep_ids = _extract_clip_episode_ids(dataset)
    unique_eps = np.unique(clip_ep_ids)

    sc = preprocessing.StandardScaler()
    cd = np.asarray(dataset.get_col_data("action"), dtype=np.float32)
    if cd.ndim == 1:
        cd = cd[:, None]
    cd = cd[~np.isnan(cd).any(axis=1)]
    sc.fit(cd)

    rng = np.random.default_rng(args.seed)
    perm_eps = rng.permutation(unique_eps)
    n_tr_eps = min(args.train_episodes, max(1, len(perm_eps) // 2))
    n_te_eps = min(args.test_episodes, max(1, len(perm_eps) - n_tr_eps))
    tr_eps = set(int(e) for e in perm_eps[:n_tr_eps])
    te_eps = set(int(e) for e in perm_eps[n_tr_eps : n_tr_eps + n_te_eps])
    assert len(tr_eps & te_eps) == 0, "Strict 0% train/test episode overlap violated!"

    raw_act_dim = int(cd.shape[-1])
    act_dim = int(args.action_block * raw_act_dim)
    build_kw: dict[str, Any] = {}
    ckpt_raw: Any = None
    n_modes_res = 4
    if args.checkpoint:
        try:
            ckpt_raw = torch.load(args.checkpoint, map_location=dev, weights_only=False)
        except TypeError:
            ckpt_raw = torch.load(args.checkpoint, map_location=dev)
        inferred = infer_checkpoint_build_kwargs(extract_state_dict(ckpt_raw), infer_n_modes=True)
        if "n_modes" in inferred:
            n_modes_res = int(inferred.pop("n_modes"))
        build_kw.update(inferred)

    model = build_swm_sphere_intact(
        act_dim=act_dim,
        img_size=args.img_size,
        n_modes=n_modes_res,
        init_from_checkpoint=args.init_from_lewm or "",
        seed=args.seed,
        **build_kw,
    ).to(dev)
    load_info: dict[str, Any] | None = None
    if ckpt_raw is not None:
        load_info = remap_and_load_stage1_state_dict(model, ckpt_raw, strict_stage1=True, seed=args.seed)
        print(f"[platonic-ood] Loaded {args.checkpoint}: n_modes={n_modes_res}, build_kw={build_kw}, load_info={load_info}")
    model.eval()

    # Harvest strictly disjoint train & test clips via clip-aligned episode IDs
    def _collect_windows(target_eps: set[int], max_n: int, seed_off: int):
        cand_idx = np.nonzero(np.isin(clip_ep_ids, list(target_eps)))[0]
        r_local = np.random.default_rng(args.seed + seed_off)
        order = r_local.permutation(cand_idx)
        pix_list, act_list, used_eps = [], [], set()
        for idx in order:
            if len(pix_list) >= max_n:
                break
            try:
                item = dataset[int(idx)]
            except Exception:
                continue
            p = item["pixels"]
            if not torch.is_tensor(p):
                p = torch.as_tensor(p)
            if p.ndim != 4 or p.size(0) < args.horizon + 1:
                continue
            p_t = torch.stack([transform_img(p[t]) for t in range(args.horizon + 1)], dim=0)
            a_raw = np.nan_to_num(np.asarray(item["action"], dtype=np.float32), nan=0.0)
            a_flat = a_raw.reshape(-1, raw_act_dim)
            a_norm = sc.transform(a_flat).reshape(p_t.size(0), -1)[:, :act_dim]
            pix_list.append(p_t)
            act_list.append(torch.from_numpy(a_norm.astype(np.float32)))
            used_eps.add(int(clip_ep_ids[int(idx)]))
        return torch.stack(pix_list, dim=0), torch.stack(act_list, dim=0), used_eps

    pix_tr, act_tr, used_tr_eps = _collect_windows(tr_eps, args.num_windows, seed_off=11)
    pix_te, act_te, used_te_eps = _collect_windows(te_eps, args.num_windows, seed_off=22)
    actual_overlap = len(used_tr_eps & used_te_eps)
    assert actual_overlap == 0, f"Collected clips overlap on {actual_overlap} episodes!"

    out: dict[str, Any] = {
        "dataset": args.dataset,
        "shift_type": args.shift_type,
        "severity": float(args.severity),
        "overlap_eps": int(actual_overlap),
        "n_train_windows": int(pix_tr.size(0)),
        "n_test_windows": int(pix_te.size(0)),
        "load_info": load_info,
    }

    with torch.no_grad():
        def _encode_all(px: torch.Tensor) -> torch.Tensor:
            B, T, C, H_im, W_im = px.shape
            flat = px.reshape(B * T, 1, C, H_im, W_im)
            zs = []
            for i in range(0, flat.size(0), 64):
                _, z_b = model.encode_with_preproj(flat[i : i + 64].to(dev))
                zs.append(z_b.squeeze(1).cpu())
            return torch.cat(zs, dim=0).reshape(B, T, -1)

        z_tr = _encode_all(pix_tr)
        z_te = _encode_all(pix_te)

        # 1. Visual OOD shift benchmark (frame 0 of each window -> few-shot anchors!)
        n_anc = min(int(args.n_anchors), int(pix_tr.size(0)))
        px_ood_tr = apply_visual_ood_shift(pix_tr[:n_anc, 0], args.shift_type, args.severity)
        px_ood_te = apply_visual_ood_shift(pix_te[:, 0], args.shift_type, args.severity)
        z_ood_tr = _encode_all(px_ood_tr.unsqueeze(1)).squeeze(1)
        z_ood_te = _encode_all(px_ood_te.unsqueeze(1)).squeeze(1)

    D = int(z_tr.shape[-1])
    ood_rank_k = _resolve_eff_rank_k(args.rank_k, n_anc, D)
    roll_rank_k = _resolve_eff_rank_k(args.rank_k, int(z_tr.size(0)), D)
    out["visual_ood_rank_k"] = ood_rank_k
    out["rollout_rank_k"] = roll_rank_k

    out["visual_ood"] = evaluate_visual_ood_ablations(
        z_ood_tr,
        z_tr[:n_anc, 0],
        z_ood_te,
        z_te[:, 0],
        n_states=args.n_states,
        lie_rank=args.lie_rank,
        rank_k=ood_rank_k,
        gauge_steps=args.gauge_steps,
        seed=args.seed,
    )

    # 2. Multi-step open-loop rollout drift benchmark (h = 1..H, max predictor context = 3)
    H = min(int(args.horizon), int(z_tr.size(1)) - 1)
    with torch.no_grad():
        def _rollout_open_loop(z_seq: torch.Tensor, a_seq: torch.Tensor) -> torch.Tensor:
            z_hist = z_seq[:, :1].to(dev)
            a_emb_all = model.encode_action(a_seq[:, :H].to(dev))
            preds = []
            for h in range(H):
                ctx = min(3, z_hist.size(1))
                z_in = z_hist[:, -ctx:]
                a_in = a_emb_all[:, h + 1 - ctx : h + 1]
                z_next = model.predict(z_in, a_in)[:, -1:]
                preds.append(z_next.squeeze(1).cpu())
                z_hist = torch.cat([z_hist, z_next], dim=1)
            return torch.stack(preds, dim=1)

        z_imag_tr = _rollout_open_loop(z_tr, act_tr)
        z_imag_te = _rollout_open_loop(z_te, act_te)

    out["rollout_drift"] = evaluate_rollout_drift_ablations(
        z_imag_tr,
        z_tr[:, 1 : H + 1],
        z_imag_te,
        z_te[:, 1 : H + 1],
        n_states=args.n_states,
        lie_rank=args.lie_rank,
        rank_k=roll_rank_k,
        gauge_steps=args.gauge_steps,
        seed=args.seed,
    )

    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w") as f:
            json.dump(out, f, indent=2)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Platonic Self-Refinement & Sphere Gauge 5-arm SWM benchmark")
    p.add_argument("--dataset", type=str, required=True)
    p.add_argument("--init-from-lewm", type=str, default=None)
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--action-block", type=int, default=5)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--train-episodes", type=int, default=40)
    p.add_argument("--test-episodes", type=int, default=40)
    p.add_argument("--num-windows", type=int, default=128)
    p.add_argument("--n-anchors", type=int, default=32)
    p.add_argument("--shift-type", type=str, default="two_regime_lighting")
    p.add_argument("--severity", type=float, default=1.0)
    p.add_argument("--n-states", type=int, default=8)
    p.add_argument("--lie-rank", type=int, default=8)
    p.add_argument("--rank-k", type=int, default=None, help="Subspace Procrustes rank (None=auto when N<D, 0=full rank)")
    p.add_argument("--gauge-steps", type=int, default=120)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-json", type=str, default=None)
    args = p.parse_args()
    res = run_swm_platonic_benchmark(args)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
