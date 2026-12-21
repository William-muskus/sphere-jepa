#!/usr/bin/env python3
"""Record crisp H.264 MP4 rollout videos & 5-frame filmstrips from trained Sphere-INTACT checkpoints.

Zero retraining: loads saved checkpoints from Google Drive and renders real closed-loop
simulations across:
  - Phase 1 (`--mode swm`): OGBench Cube (3D MuJoCo), Reacher (3D MuJoCo), Push-T, Two-Room
    Side-by-side [LIVE ROLLOUT | TARGET GOAL] with live step & SOLVED/TIMEOUT overlay.
  - Phase 2 (`--mode libero`): LIBERO-10 3D MuJoCo Franka arm
    Side-by-side [AGENTVIEW | WRIST EYE-IN-HAND] (right-side-up) with language prompt & status.
  - Phase 2 (`--mode bimanual`): Dual-Arm Franka Pick-and-Place (Clean + Mid-Air Yank!)
    3-camera [AGENTVIEW | LEFT WRIST | RIGHT WRIST] with live MID-AIR YANK alert at step 12.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int = 14):
    for cand in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
    ):
        if os.path.exists(cand):
            try:
                return ImageFont.truetype(cand, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _to_uint8_hwc(arr: Any) -> np.ndarray:
    """Convert CHW/HWC/float/uint8 image array or tensor to contiguous uint8 (H, W, 3)."""
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    a = np.asarray(arr)
    while a.ndim > 3:
        a = a[-1]
    if a.ndim == 2:
        a = np.stack([a, a, a], axis=-1)
    if a.shape[0] in (1, 3, 4) and a.shape[-1] not in (1, 3, 4):
        a = np.transpose(a, (1, 2, 0))
    if a.shape[-1] == 1:
        a = np.repeat(a, 3, axis=-1)
    elif a.shape[-1] == 4:
        a = a[..., :3]
    if np.issubdtype(a.dtype, np.floating):
        mx = float(np.nanmax(a)) if a.size else 1.0
        mn = float(np.nanmin(a)) if a.size else 0.0
        if mn < -0.1 or mx <= 1.5:
            # Handle ImageNet-normalized or [0, 1] floats gracefully
            if mn < -0.1:
                mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
                std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
                a = np.clip(a * std + mean, 0.0, 1.0)
            a = np.clip(a * 255.0, 0.0, 255.0)
        a = a.astype(np.uint8)
    else:
        a = np.clip(a, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(a)


def _resize_rgb(img: np.ndarray, size: int = 256) -> np.ndarray:
    if img.shape[0] == size and img.shape[1] == size:
        return img
    pil = Image.fromarray(img).resize((size, size), Image.BILINEAR)
    return np.asarray(pil, dtype=np.uint8)


def _compose_panel_frame(
    panels: list[tuple[str, np.ndarray]],
    title: str,
    subtitle: str = "",
    badge: tuple[str, tuple[int, int, int]] | None = None,
    panel_size: int = 256,
) -> np.ndarray:
    """Compose N square RGB panels side-by-side with a crisp dark HUD header & labels."""
    header_h = 44 if subtitle else 30
    label_h = 20
    pad = 6
    n = len(panels)
    W = n * panel_size + (n + 1) * pad
    H = header_h + label_h + panel_size + pad * 2
    # Ensure even dimensions for yuv420p H.264
    W += W % 2
    H += H % 2

    canvas = Image.new("RGB", (W, H), (13, 19, 32))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(13)
    f_sub = _load_font(11)
    f_lbl = _load_font(11)

    draw.rectangle([0, 0, W, header_h], fill=(19, 28, 46))
    draw.line([0, header_h, W, header_h], fill=(56, 189, 248), width=1)
    draw.text((10, 6), title[:74], fill=(241, 245, 249), font=f_title)
    if subtitle:
        draw.text((10, 24), subtitle[:86], fill=(148, 163, 184), font=f_sub)

    if badge is not None:
        b_text, b_color = badge
        bw = max(86, len(b_text) * 8 + 16)
        bx0 = W - bw - 8
        draw.rounded_rectangle([bx0, 6, W - 8, header_h - 6], radius=6, fill=b_color)
        draw.text((bx0 + 8, 9 if not subtitle else 14), b_text, fill=(255, 255, 255), font=f_lbl)

    y_img = header_h + label_h
    for idx, (lbl, rgb) in enumerate(panels):
        x0 = pad + idx * (panel_size + pad)
        draw.text((x0 + 4, header_h + 4), lbl, fill=(125, 211, 252), font=f_lbl)
        im_p = Image.fromarray(_resize_rgb(rgb, panel_size))
        canvas.paste(im_p, (x0, y_img))
        draw.rectangle([x0, y_img, x0 + panel_size - 1, y_img + panel_size - 1], outline=(51, 65, 85), width=1)

    return np.asarray(canvas, dtype=np.uint8)


def save_mp4_and_filmstrip(
    frames: list[np.ndarray],
    out_mp4: Path,
    fps: int = 12,
    save_filmstrip: bool = True,
) -> Path:
    """Write browser-compatible H.264 MP4 (with imageio fallback) + optional 5-frame PNG strip."""
    if not frames:
        raise ValueError(f"No frames captured for {out_mp4}")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    H, W = frames[0].shape[:2]

    ffmpeg_bin = shutil.which("ffmpeg")
    wrote = False
    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(int(fps)),
            "-i", "-",
            "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p",
            "-preset", "fast", "-crf", "22", "-movflags", "+faststart",
            str(out_mp4),
        ]
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            assert proc.stdin is not None
            for fr in frames:
                proc.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
            proc.stdin.close()
            if proc.wait() == 0 and out_mp4.exists() and out_mp4.stat().st_size > 0:
                wrote = True
        except Exception as exc:
            print(f"[video] ffmpeg fallback triggered ({exc})", flush=True)

    if not wrote:
        try:
            import imageio.v2 as imageio
            imageio.mimsave(str(out_mp4), frames, fps=fps)
            wrote = True
        except Exception:
            out_gif = out_mp4.with_suffix(".gif")
            pil_frames = [Image.fromarray(f) for f in frames]
            pil_frames[0].save(
                out_gif, save_all=True, append_images=pil_frames[1:],
                duration=max(20, int(1000 / max(1, fps))), loop=0,
            )
            out_mp4 = out_gif
            wrote = True

    if save_filmstrip and len(frames) >= 2:
        n_pick = min(5, len(frames))
        idxs = np.linspace(0, len(frames) - 1, n_pick).round().astype(int)
        strip_imgs = [Image.fromarray(frames[i]) for i in idxs]
        sw = sum(im.width for im in strip_imgs) + 4 * (n_pick - 1)
        sh = max(im.height for im in strip_imgs)
        strip = Image.new("RGB", (sw, sh), (10, 14, 24))
        cx = 0
        for im in strip_imgs:
            strip.paste(im, (cx, 0))
            cx += im.width + 4
        strip.save(out_mp4.with_name(out_mp4.stem + "_filmstrip.png"))

    print(f"[video] Saved {out_mp4} ({len(frames)} frames @ {fps} FPS, {out_mp4.stat().st_size / 1024:.1f} KB)", flush=True)
    return out_mp4


# =============================================================================
# Phase 1: stable-worldmodel (Cube 3D, Reacher 3D, Push-T, Two-Room)
# =============================================================================
class _RecordingPolicyWrapper:
    """Thin wrapper around swm.policy.WorldModelPolicy that records raw uint8 pixels & goals."""

    def __init__(self, inner_policy: Any, n_envs: int):
        self._inner = inner_policy
        self.frames_by_env: list[list[np.ndarray]] = [[] for _ in range(n_envs)]
        self.goals_by_env: list[np.ndarray | None] = [None for _ in range(n_envs)]

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def _capture_batch(self, info_dict: dict[str, Any]) -> None:
        if not isinstance(info_dict, dict):
            return
        pix = info_dict.get("pixels")
        goal = info_dict.get("goal")
        if pix is not None:
            arr = pix.detach().cpu().numpy() if hasattr(pix, "detach") else np.asarray(pix)
            if arr.ndim == 3:
                arr = arr[None]
            for i in range(min(len(self.frames_by_env), arr.shape[0])):
                self.frames_by_env[i].append(_to_uint8_hwc(arr[i]))
        if goal is not None:
            garr = goal.detach().cpu().numpy() if hasattr(goal, "detach") else np.asarray(goal)
            if garr.ndim == 3:
                garr = garr[None]
            for i in range(min(len(self.goals_by_env), garr.shape[0])):
                if self.goals_by_env[i] is None:
                    self.goals_by_env[i] = _to_uint8_hwc(garr[i])

    def get_action(self, info_dict: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        self._capture_batch(info_dict)
        return self._inner.get_action(info_dict, *args, **kwargs)


def record_swm_videos(args: argparse.Namespace) -> list[dict[str, Any]]:
    import torch
    import stable_pretraining as spt
    import stable_worldmodel as swm
    from sklearn import preprocessing
    from torchvision.transforms import v2 as transforms

    from .bench_lewm_crown import _get_harvested_ep_ids, _harvest_or_load_swm_latents
    from .swm_sphere_intact import (
        SphereGuardedASolver,
        _select_device,
        _swm_world_kwargs_and_callables,
        _torch_load_compat,
        build_swm_sphere_intact,
        extract_state_dict,
        infer_checkpoint_build_kwargs,
        remap_and_load_stage1_state_dict,
    )

    dev = _select_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env_l = args.env_name.lower()
    keys_to_cache = ["action"]
    if "pusht" in env_l:
        keys_to_cache.append("state")

    dataset = swm.data.load_dataset(args.dataset, keys_to_cache=keys_to_cache)
    names = set(dataset.column_names) | set(getattr(dataset, "_schema_names", ()))
    process: dict[str, Any] = {}
    for col in keys_to_cache:
        if col not in names:
            continue
        sc = preprocessing.StandardScaler()
        cd = np.asarray(dataset.get_col_data(col), dtype=np.float32)
        if cd.ndim == 1:
            cd = cd[:, None]
        cd = cd[~np.isnan(cd).any(axis=1)]
        sc.fit(cd)
        process[col] = sc
        if col != "action":
            process[f"goal_{col}"] = sc

    transform_img = transforms.Compose([
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(**spt.data.dataset_stats.ImageNet),
        transforms.Resize(size=(args.img_size, args.img_size)),
    ])

    act_raw_col = np.asarray(dataset.get_col_data("action"))
    raw_act_dim = 1 if act_raw_col.ndim == 1 else int(act_raw_col.shape[-1])
    act_dim = int(args.action_block * raw_act_dim)
    ckpt_raw = _torch_load_compat(args.checkpoint, map_location=dev)
    ckpt_sd = extract_state_dict(ckpt_raw)
    build_kw = infer_checkpoint_build_kwargs(ckpt_sd, infer_n_modes=True)
    n_modes = int(build_kw.pop("n_modes", 4))

    model = build_swm_sphere_intact(
        act_dim=act_dim,
        img_size=args.img_size,
        n_modes=n_modes,
        seed=args.seed,
        use_prev_action=True,
        **build_kw,
    ).to(dev)
    load_info = remap_and_load_stage1_state_dict(model, ckpt_raw, strict_stage1=True, seed=args.seed)
    print(f"[video swm:{args.dataset}] Loaded checkpoint {args.checkpoint} (n_modes={n_modes}, info={load_info})", flush=True)
    model.eval()

    cache_dir = Path(args.cache_dir) if args.cache_dir else (out_dir / f"cache_{args.dataset}")
    # Auto-resolve tagged eval cache folders (e.g. ep10/cache -> ep10_v963/cache) so zero re-harvesting!
    if not (cache_dir / "cached_emb.pt").exists() and cache_dir.name == "cache":
        parent = cache_dir.parent
        for cand_tag in ("_v963", "_v96"):
            alt = parent.parent / f"{parent.name}{cand_tag}" / "cache"
            if (alt / "cached_emb.pt").exists():
                print(f"[video swm:{args.dataset}] Auto-resolved eval cache -> {alt}", flush=True)
                cache_dir = alt
                break
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "cached_emb.pt"
    s2_path = cache_dir / "system2_heads.pt"

    z_tr, a_tr_raw = _harvest_or_load_swm_latents(
        model,
        dataset,
        transform_img,
        cache_path,
        max_episodes=500,
        ep_len=18,
        frameskip=args.action_block,
        device=dev,
        harvest_strategy="stratified",
        seed=args.seed,
    )
    a_np = a_tr_raw.reshape(-1, args.action_block, raw_act_dim).numpy()
    a_tr_norm = torch.from_numpy(
        process["action"].transform(a_np.reshape(-1, raw_act_dim)).reshape(a_tr_raw.shape).astype(np.float32)
    )
    if s2_path.exists():
        s2_sd = _torch_load_compat(s2_path, map_location=dev)
        model.sphere_planner.load_state_dict(s2_sd["sphere_planner"], strict=False)
        model.fiber_qm.load_state_dict(s2_sd["fiber_qm"], strict=False)
        print(f"[video swm:{args.dataset}] Loaded System 2 heads -> {s2_path}", flush=True)
    else:
        model.fit_system2(z_tr, a_tr_norm, sphere_steps=500, fiber_steps=600, seed=args.seed)
    model.fit_rollout_refiner(z_tr, a_tr_norm, horizon=5, history_len=3, rank_k=16, seed=args.seed)

    # Pick strictly held-out episodes matching swm_sphere_intact.py
    if args.protocol == "standard":
        goal_offset, eval_budget = 25, 50
    elif args.protocol == "long-horizon":
        goal_offset, eval_budget = (50, 100) if ("pusht" in env_l or "cube" in env_l) else (75, 150)
    else:
        goal_offset, eval_budget = (75, 150) if "tworoom" in env_l else (50, 100)

    ep_col = "episode_idx" if "episode_idx" in names else "ep_idx"
    ep_idx_col = np.asarray(dataset.get_col_data(ep_col))
    step_col = np.asarray(dataset.get_col_data("step_idx"))
    ep_ids, ep_counts = np.unique(ep_idx_col, return_counts=True)
    ep_lens = {e: int(c) for e, c in zip(ep_ids, ep_counts)}
    valid_mask = np.array([step_col[i] <= ep_lens[ep_idx_col[i]] - goal_offset - 1 for i in range(len(step_col))])

    harvested = _get_harvested_ep_ids(
        cache_path, dataset, n_episodes=int(z_tr.shape[0]), ep_len=int(z_tr.shape[1]), frameskip=args.action_block
    )
    if len(harvested) > 0:
        disjoint = valid_mask & (~np.isin(ep_idx_col, harvested))
        if int(disjoint.sum()) >= max(args.num_videos, 1):
            valid_mask = disjoint
    valid_idx = np.nonzero(valid_mask)[0]
    rng = np.random.default_rng(args.seed)
    n_vid = min(int(args.num_videos), len(valid_idx))
    n_pool = min(max(n_vid, 8) if getattr(args, "prefer_success", True) else n_vid, len(valid_idx))
    chosen = np.sort(valid_idx[rng.choice(len(valid_idx), size=n_pool, replace=False)])
    eval_eps = ep_idx_col[chosen].tolist()
    eval_starts = step_col[chosen].tolist()

    world_kwargs, callables = _swm_world_kwargs_and_callables(args.env_name, n_pool, eval_budget, args.img_size)
    world = swm.World(args.env_name, **world_kwargs)
    plan_cfg = swm.PlanConfig(horizon=5, receding_horizon=5, action_block=args.action_block, history_len=3)

    z_raw = np.zeros((1, raw_act_dim), dtype=np.float32)
    z_norm = np.asarray(process["action"].transform(z_raw), dtype=np.float32).reshape(-1)
    zero_action_t = torch.from_numpy(np.tile(z_norm, args.action_block).astype(np.float32)).to(dev)

    a_col_all = np.asarray(dataset.get_col_data("action"), dtype=np.float32)
    if a_col_all.ndim == 1:
        a_col_all = a_col_all[:, None]
    pre_blocks = np.zeros((len(chosen), args.action_block, raw_act_dim), dtype=np.float32)
    for bi, row_i in enumerate(chosen):
        ri = int(row_i)
        ep_i = int(ep_idx_col[ri])
        st_i = int(step_col[ri])
        if st_i > 0:
            for off in range(1, min(args.action_block, st_i) + 1):
                src_i = ri - off
                if src_i >= 0 and int(ep_idx_col[src_i]) == ep_i and int(step_col[src_i]) == st_i - off:
                    pre_blocks[bi, args.action_block - off] = np.nan_to_num(a_col_all[src_i], nan=0.0)
    pre_norm = process["action"].transform(pre_blocks.reshape(-1, raw_act_dim)).reshape(len(chosen), act_dim)
    init_prev_actions_t = torch.from_numpy(pre_norm.astype(np.float32)).to(dev)

    if hasattr(model.objective, "reset_episode"):
        model.objective.reset_episode()
    solver = SphereGuardedASolver(
        model=model,
        objective=model.objective,
        mode="sphere_guarded_a",
        num_samples=128,
        n_steps=3,
        topk=16,
        init_std=0.25,
        update_alpha=1.0,
        batch_size=n_pool,
        use_waypoint=True,
        waypoint_steps=3,
        wp_v_far=0.72,
        wp_v_basin=0.90,
        wp_trust_min=0.45,
        contact_trust_thresh=0.45,
        contact_std_scale=0.48,
        action_prior_reg=0.15,
        use_rollout_refiner=True,
        zero_action=zero_action_t,
        init_prev_actions=init_prev_actions_t,
        device=dev,
        seed=args.seed,
    )
    inner_policy = swm.policy.WorldModelPolicy(
        solver=solver, config=plan_cfg, process=process, transform={"pixels": transform_img, "goal": transform_img}
    )
    rec_policy = _RecordingPolicyWrapper(inner_policy, n_envs=n_pool)
    world.set_policy(rec_policy)

    # Hook world.envs.reset & world.envs.step so we capture EVERY single physics step
    # (instead of only policy.get_action calls, which fire every receding_horizon*action_block=25 steps
    # and miss the entire final block where the agent actually reaches the goal!).
    step_frames_by_env: list[list[np.ndarray]] = [[] for _ in range(n_pool)]
    step_goals_by_env: list[np.ndarray | None] = [None for _ in range(n_pool)]
    solved_frozen = [False] * n_pool

    def _extract_img_batch(obj: Any, key: str) -> Any:
        if isinstance(obj, dict) and key in obj and obj[key] is not None:
            return obj[key]
        return None

    def _capture_step_frame(obs_obj: Any, info_obj: Any, term_obj: Any = None, is_reset: bool = False) -> None:
        pix = _extract_img_batch(info_obj, "pixels")
        if pix is None:
            pix = _extract_img_batch(obs_obj, "pixels")
        goal = _extract_img_batch(info_obj, "goal")
        if goal is None:
            goal = _extract_img_batch(obs_obj, "goal")

        if is_reset:
            for i in range(n_pool):
                step_frames_by_env[i].clear()
                step_goals_by_env[i] = None
                solved_frozen[i] = False
            # Do not append raw reset() pixels here: stable-worldmodel applies
            # dataset set_state() right after reset(), so reset() pixels reflect
            # an uninitialized pre-teleport state.
            return

        if goal is not None:
            garr = goal.detach().cpu().numpy() if hasattr(goal, "detach") else np.asarray(goal)
            if garr.ndim == 3:
                garr = garr[None]
            for i in range(min(n_pool, garr.shape[0])):
                if step_goals_by_env[i] is None:
                    step_goals_by_env[i] = _to_uint8_hwc(garr[i])

        if pix is not None:
            arr = pix.detach().cpu().numpy() if hasattr(pix, "detach") else np.asarray(pix)
            if arr.ndim == 3:
                arr = arr[None]
            for i in range(min(n_pool, arr.shape[0])):
                if not solved_frozen[i]:
                    step_frames_by_env[i].append(_to_uint8_hwc(arr[i]))

        # Freeze capture for env i right AFTER capturing its exact winning frame
        succ_arr = _extract_img_batch(info_obj, "success")
        for i in range(n_pool):
            if solved_frozen[i]:
                continue
            hit = False
            if succ_arr is not None:
                try:
                    hit = bool(np.asarray(succ_arr).reshape(-1)[i])
                except Exception:
                    pass
            if (not hit) and term_obj is not None:
                try:
                    hit = bool(np.asarray(term_obj).reshape(-1)[i])
                except Exception:
                    pass
            if hit:
                solved_frozen[i] = True

    envs_obj = getattr(world, "envs", None)
    orig_reset = getattr(envs_obj, "reset", None) if envs_obj is not None else None
    orig_step = getattr(envs_obj, "step", None) if envs_obj is not None else None
    if envs_obj is not None and callable(orig_reset) and callable(orig_step):
        def _wrapped_reset(*r_args: Any, **r_kwargs: Any) -> Any:
            res = orig_reset(*r_args, **r_kwargs)
            if isinstance(res, tuple) and len(res) >= 2:
                _capture_step_frame(res[0], res[1], is_reset=True)
            return res

        def _wrapped_step(*s_args: Any, **s_kwargs: Any) -> Any:
            res = orig_step(*s_args, **s_kwargs)
            if isinstance(res, tuple) and len(res) >= 5:
                _capture_step_frame(res[0], res[4], term_obj=res[2], is_reset=False)
            return res

        envs_obj.reset = _wrapped_reset
        envs_obj.step = _wrapped_step

    t0 = time.perf_counter()
    try:
        metrics = world.evaluate(
            dataset=dataset,
            start_steps=eval_starts,
            goal_offset=goal_offset,
            eval_budget=eval_budget,
            episodes_idx=eval_eps,
            callables=callables,
            video=None,
        )
    finally:
        if envs_obj is not None and orig_reset is not None:
            envs_obj.reset = orig_reset
        if envs_obj is not None and orig_step is not None:
            envs_obj.step = orig_step

    succ_list = [bool(x) for x in metrics.get("episode_successes", [False] * n_pool)]
    step_counts = [len(f) for f in step_frames_by_env]
    print(
        f"[video swm:{args.dataset}] Finished {n_pool} episodes in {time.perf_counter() - t0:.1f}s | "
        f"successes={succ_list} | captured_frames={step_counts}",
        flush=True,
    )

    # Prefer SOLVED episodes first so showcase clips demonstrate real successful runs
    order = list(range(n_pool))
    if getattr(args, "prefer_success", True):
        solved_idxs = [i for i in order if i < len(succ_list) and succ_list[i]]
        unsolved_idxs = [i for i in order if i not in solved_idxs]
        selected_idxs = (solved_idxs + unsolved_idxs)[:n_vid]
    else:
        selected_idxs = order[:n_vid]

    pretty_names = {
        "cube": "OGBench Cube (3D MuJoCo)",
        "reacher": "DMControl Reacher (3D MuJoCo)",
        "pusht": "Push-T Contact Manipulation",
        "tworoom": "Two-Room Cross-Wall Navigation",
    }
    task_title = pretty_names.get(args.dataset, args.dataset)
    saved_meta: list[dict[str, Any]] = []
    for out_slot, i in enumerate(selected_idxs):
        # Use full per-step capture whenever available; fall back to policy wrapper otherwise
        raw_frames = step_frames_by_env[i] if len(step_frames_by_env[i]) > len(rec_policy.frames_by_env[i]) else rec_policy.frames_by_env[i]
        # Always prefer rec_policy.goals_by_env[i] (the exact dataset goal image fed to the
        # policy by swm.World.evaluate) over env info["goal"]: in swm/PushT-v1, _set_goal_state
        # updates self.goal_state without re-rendering self._goal, leaving env info["goal"] stale.
        goal_img = rec_policy.goals_by_env[i] if rec_policy.goals_by_env[i] is not None else step_goals_by_env[i]
        if not raw_frames:
            continue
        if goal_img is None:
            goal_img = raw_frames[-1]
        ok = bool(succ_list[i]) if i < len(succ_list) else False
        composed: list[np.ndarray] = []
        n_fr = len(raw_frames)
        # Smooth playback FPS matching official SWM benchmark videos
        out_fps = 16 if n_fr >= 20 else 10
        for fi, fr in enumerate(raw_frames):
            is_last = fi >= n_fr - 2
            badge = (("SOLVED!" if ok else "TIMEOUT"), (22, 163, 74) if ok else (217, 119, 6)) if is_last else None
            composed.append(
                _compose_panel_frame(
                    panels=[("LIVE ROLLOUT", fr), ("TARGET GOAL", goal_img)],
                    title=f"Sphere-JEPA FULL · {task_title}",
                    subtitle=f"Episode #{eval_eps[i]} · Step {fi}/{max(1, n_fr - 1)} · {args.protocol} protocol",
                    badge=badge,
                    panel_size=256,
                )
            )
        # Hold final SOLVED/TIMEOUT frame for ~1.0s so outcome is crisp
        for _ in range(out_fps):
            composed.append(composed[-1])
        mp4_path = out_dir / f"swm_{args.dataset}_ep{out_slot + 1}_{'solved' if ok else 'timeout'}.mp4"
        save_mp4_and_filmstrip(composed, mp4_path, fps=out_fps)
        saved_meta.append({"task": args.dataset, "title": task_title, "solved": ok, "frames": n_fr, "fps": out_fps, "mp4": str(mp4_path)})
    return saved_meta


# =============================================================================
# Phase 2A: LIBERO-10 (3D MuJoCo Franka Arm, Dual-Camera Agentview + Wrist)
# =============================================================================
def record_libero_videos(args: argparse.Namespace) -> list[dict[str, Any]]:
    import h5py
    import torch
    from libero.libero import benchmark

    osj_repo = Path(args.osj_repo).resolve()
    from .bench_open_solved_phase2 import (
        SphereLiberoJEPA,
        _load_libero_subset_corpus,
        _patch_robosuite_mujoco_compat,
        _patch_siglip_get_text_features,
        attach_open_solved_repo,
        fit_libero_phase_memory,
    )

    os.environ.setdefault("MUJOCO_GL", "egl")
    attach_open_solved_repo(osj_repo)
    _patch_robosuite_mujoco_compat()

    from dataset import SigLIPEmbedder, discover_libero_hdf5s, extract_proprio_from_env_obs  # type: ignore
    from eval_mujoco import make_task_env, match_hdf5_for_task, reset_env_done  # type: ignore
    from models import UnifiedPlatonicJEPA  # type: ignore

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(args.checkpoint)
    assert ckpt_path.exists(), f"LIBERO checkpoint not found: {ckpt_path}"

    siglip = SigLIPEmbedder(device=str(dev))
    _patch_siglip_get_text_features(getattr(siglip, "model", None))

    resolved_data_root = str(args.data_root)
    for cand in (Path(args.data_root) / "libero", Path(args.data_root), osj_repo / "data" / "libero", osj_repo / "data"):
        if list((cand / "libero_10").glob("*.hdf5")):
            resolved_data_root = str(cand)
            break

    train_demos = int(args.train_demos)
    corpus = _load_libero_subset_corpus(
        target_suites=["libero_10"],
        siglip=siglip,
        train_demos_per_task=train_demos,
        val_demos_per_task=2,
        extra_data_root=resolved_data_root,
    )
    by_suite_files = discover_libero_hdf5s(extra_data_root=resolved_data_root)

    base_u = UnifiedPlatonicJEPA(
        proprio_dim=12, embed_dim=256, chunk_steps=5, single_act_dim=7,
        history_size=3, siglip_dim=768, fiber_rank=16,
        text_mean=corpus["text_mean"], pretrained_backbone=True,
    )
    model = SphereLiberoJEPA(
        base_u, arm="sphere_full_s2_m4_gauge", text_mean=corpus["text_mean"], n_modes=4, n_charts=16, gauge_rank=4
    ).to(dev)
    sd = torch.load(ckpt_path, map_location=dev, weights_only=False)
    clean_sd = {k.replace("._orig_mod.", "."): v for k, v in sd["model_state"].items()}
    model.load_state_dict(clean_sd)
    model.eval()
    print(f"[video libero] Loaded checkpoint {ckpt_path}", flush=True)

    pmem, refiner, _ = fit_libero_phase_memory(model, corpus["train_episodes"], device=dev, n_stages=4)
    p_mean, p_std = corpus["proprio_mean"], corpus["proprio_std"]

    b = benchmark.get_benchmark_dict()["libero_10"]()
    if args.task_ids:
        tids = [int(x.strip()) for x in args.task_ids.split(",") if x.strip()]
    else:
        tids = list(range(min(int(args.num_videos), b.get_num_tasks())))

    saved_meta: list[dict[str, Any]] = []
    prefer_success = bool(getattr(args, "prefer_success", True))
    max_attempts = max(1, int(getattr(args, "max_attempts", 6))) if prefer_success else 1
    for tid in tids:
        task = b.get_task(tid)
        hdf_path = match_hdf5_for_task(task, by_suite_files["libero_10"])
        e_task = siglip.encode_texts([task.language.strip()]).to(dev)
        task_key = f"libero_10::{task.language.strip()}"
        with h5py.File(hdf_path, "r") as hf:
            demo_keys = sorted(list(hf["data"].keys()), key=lambda k: int(k.split("_")[-1]))
            held_out_keys = demo_keys[min(train_demos, len(demo_keys) - 1):]
            if not held_out_keys:
                held_out_keys = [demo_keys[-1]]
            init_states = [hf["data"][dk]["states"][0] for dk in held_out_keys[:max_attempts]]

        env = make_task_env(task, resolution=128)
        best_frames: list[np.ndarray] = []
        best_succeeded = False
        try:
            for att_i, init_state in enumerate(init_states):
                env.reset()
                reset_env_done(env)
                obs = env.set_init_state(init_state)
                reset_env_done(env)
                for _ in range(3):
                    obs, _, _, _ = env.step(np.zeros(7, dtype=np.float64))

                pmem.reset(task_key)
                z_hist: list[torch.Tensor] = []
                act_hist: list[torch.Tensor] = []
                executed_buf: list[np.ndarray] = []
                prev_chunk = np.zeros((1, 35), dtype=np.float32)
                cur_plan = np.zeros((5, 7), dtype=np.float32)
                succeeded = False
                frames: list[np.ndarray] = []

                for step in range(320):
                    if step % 5 == 0:
                        av = np.transpose(obs["agentview_image"], (2, 0, 1))[None]
                        wr = np.transpose(obs["robot0_eye_in_hand_image"], (2, 0, 1))[None]
                        pr_norm = ((extract_proprio_from_env_obs(obs) - p_mean) / p_std)[None]
                        if executed_buf:
                            recent = np.stack(executed_buf[-5:], axis=0)
                            pc = np.zeros((5, 7), dtype=np.float32)
                            pc[-len(recent):] = recent
                            prev_chunk = pc.reshape(1, 35)
                        with torch.no_grad():
                            act_chunk, z_t, _ = model.act_closed_loop(
                                torch.from_numpy(av).to(dev),
                                torch.from_numpy(wr).to(dev),
                                torch.from_numpy(pr_norm).to(dev),
                                torch.from_numpy(prev_chunk).to(dev),
                                e_task,
                                z_hist=z_hist,
                                act_hist=act_hist,
                                phase_mem=pmem,
                                rollout_refiner=refiner,
                                use_predictor_verify=True,
                                use_guarded_a=True,
                                s2_blend=0.35,
                            )
                        cur_plan = act_chunk[0].cpu().numpy()
                        z_hist.append(z_t)
                        act_hist.append(act_chunk.reshape(1, -1))
                        if len(z_hist) > model.history_size:
                            z_hist = z_hist[-model.history_size:]
                            act_hist = act_hist[-model.history_size:]

                    if step % 2 == 0:
                        av_vis = np.ascontiguousarray(obs["agentview_image"][::-1])
                        wr_vis = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1])
                        frames.append(
                            _compose_panel_frame(
                                panels=[("AGENTVIEW (3D MuJoCo)", av_vis), ("WRIST EYE-IN-HAND", wr_vis)],
                                title=f"Sphere-INTACT FULL (v9.6.3) · LIBERO-10 Task {tid}",
                                subtitle=f'"{task.language.strip()}" · Step {step}/320',
                                badge=None,
                                panel_size=256,
                            )
                        )

                    action = cur_plan[step % 5].astype(np.float64)
                    executed_buf.append(action.astype(np.float32))
                    reset_env_done(env)
                    obs, _, _, _ = env.step(action)
                    if env.check_success():
                        succeeded = True
                        av_vis = np.ascontiguousarray(obs["agentview_image"][::-1])
                        wr_vis = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1])
                        win_fr = _compose_panel_frame(
                            panels=[("AGENTVIEW (3D MuJoCo)", av_vis), ("WRIST EYE-IN-HAND", wr_vis)],
                            title=f"Sphere-INTACT FULL (v9.6.3) · LIBERO-10 Task {tid}",
                            subtitle=f'"{task.language.strip()}" · SOLVED at Step {step + 1}!',
                            badge=("SOLVED!", (22, 163, 74)),
                            panel_size=256,
                        )
                        for _ in range(18):
                            frames.append(win_fr)
                        break

                if not succeeded and frames:
                    av_vis = np.ascontiguousarray(obs["agentview_image"][::-1])
                    wr_vis = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1])
                    end_fr = _compose_panel_frame(
                        panels=[("AGENTVIEW (3D MuJoCo)", av_vis), ("WRIST EYE-IN-HAND", wr_vis)],
                        title=f"Sphere-INTACT FULL (v9.6.3) · LIBERO-10 Task {tid}",
                        subtitle=f'"{task.language.strip()}" · Step 320/320',
                        badge=("TIMEOUT", (217, 119, 6)),
                        panel_size=256,
                    )
                    for _ in range(12):
                        frames.append(end_fr)

                if succeeded or not best_frames:
                    best_frames = frames
                    best_succeeded = succeeded
                if succeeded:
                    print(f"[video libero] Task {tid} SOLVED on held-out attempt {att_i + 1}/{len(init_states)}!", flush=True)
                    break
        finally:
            env.close()

        mp4_path = out_dir / f"libero10_task{tid}_{'solved' if best_succeeded else 'timeout'}.mp4"
        save_mp4_and_filmstrip(best_frames, mp4_path, fps=20)
        saved_meta.append({"task": f"libero10_t{tid}", "title": task.language.strip(), "solved": best_succeeded, "mp4": str(mp4_path)})
    return saved_meta


# =============================================================================
# Phase 2B: Dual-Arm Franka Bimanual (Clean + Mid-Air Yank 3-Camera 3D MuJoCo)
# =============================================================================
def record_bimanual_videos(args: argparse.Namespace) -> list[dict[str, Any]]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    osj_repo = Path(args.osj_repo).resolve()
    from .bench_open_solved_phase2 import (
        _load_osj_module,
        _make_fast_bimanual_env,
        _patch_robosuite_mujoco_compat,
        attach_open_solved_repo,
    )
    from .sphere_open_solved import SphereMultimodalDirectActor, SphereSubgoalPhaseMemory

    os.environ.setdefault("MUJOCO_GL", "egl")
    attach_open_solved_repo(osj_repo)
    _patch_robosuite_mujoco_compat()

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(args.checkpoint)
    demos_path = Path(args.demos_cache)
    assert ckpt_path.exists(), f"Bimanual checkpoint not found: {ckpt_path}"
    assert demos_path.exists(), f"Bimanual demos cache not found: {demos_path}"

    bm = _load_osj_module(osj_repo / "experiments" / "bimanual_dual_arm_intact.py", "osj_bimanual_rec")
    demos = torch.load(demos_path, map_location="cpu", weights_only=False)
    all_pr = np.concatenate([d["pr"] if "pr" in d else d["proprio"] for d in demos], axis=0)
    pr_mean = all_pr.mean(axis=0).astype(np.float32)
    pr_std = np.maximum(all_pr.std(axis=0), 1e-4).astype(np.float32)

    K, n_stages = 4, 8
    sd = torch.load(ckpt_path, map_location=dev, weights_only=False)
    model = bm.TriCamBimanualINTACT().to(dev)
    model.load_state_dict(sd["model"])
    model.eval()
    m4_actor = SphereMultimodalDirectActor(
        embed_dim=256, action_emb_dim=256, action_dim=K * 14, n_modes=4, hidden_dim=1024, depth=3
    ).to(dev)
    m4_actor.load_state_dict(sd["m4_actor"])
    m4_actor.eval()
    phase_tan = nn.Sequential(
        nn.Linear(256 + n_stages + 1, 512), nn.LayerNorm(512), nn.GELU(), nn.Linear(512, 256)
    ).to(dev)
    phase_tan.load_state_dict(sd["phase_tan"])
    phase_tan.eval()

    # Fit SphereSubgoalPhaseMemory on cached demos (~1s)
    pmem = SphereSubgoalPhaseMemory(n_stages=n_stages, advance_tol_scale=1.15, progress_advance_thresh=0.80, min_dwell_steps=3, max_stage_steps=20, stage_horizon_div=5.0, top_m_demos=3)
    task_z_trajs: list[torch.Tensor] = []
    with torch.no_grad():
        for ep in demos:
            av_np = ep["av"] if "av" in ep else ep["agentview"]
            w0_np = ep["w0"] if "w0" in ep else ep["wrist0"]
            w1_np = ep["w1"] if "w1" in ep else ep["wrist1"]
            pr_np = ep["pr"] if "pr" in ep else ep["proprio"]
            av = torch.from_numpy(av_np).to(dev)
            w0 = torch.from_numpy(w0_np).to(dev)
            w1 = torch.from_numpy(w1_np).to(dev)
            pr = torch.from_numpy(((pr_np - pr_mean) / pr_std).astype(np.float32)).to(dev)
            _, z_ep = model.encode_obs(av, w0, w1, pr)
            task_z_trajs.append(z_ep.float().cpu())
    pmem.fit_task("bimanual", task_z_trajs)

    env = _make_fast_bimanual_env(bm, with_distractors=False)
    saved_meta: list[dict[str, Any]] = []
    prefer_success = bool(getattr(args, "prefer_success", True))
    bm_max_attempts = max(1, int(getattr(args, "max_attempts", 20))) if prefer_success else 1
    try:
        for cond_name, midair in [("clean", False), ("midair_yank", True)]:
            best_frames: list[np.ndarray] = []
            best_succeeded = False
            for att_i in range(bm_max_attempts):
                np.random.seed(700 + att_i * 2 + (1 if midair else 0))
                obs = env.reset()
                bid = env.sim.model.body_name2id(env.red_block.root_body)
                z_hist: list[torch.Tensor] = []
                act_hist: list[torch.Tensor] = []
                exec_buf: list[np.ndarray] = []
                prev_a = np.zeros((1, 56), dtype=np.float32)
                plan = np.zeros((4, 14), dtype=np.float32)
                pmem.reset("bimanual")
                suspended_q = None
                succeeded = False
                frames: list[np.ndarray] = []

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
                    ae = model.action_encoder(a_seq.float())
                    raw = model.predictor(z_ctx.float(), ae.float())
                    return model.pred_proj(raw[:, -1]).float()

                for step in range(185):
                    yank_flash = False
                    if midair and step == 12:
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
                            if 12 <= step <= 26:
                                yank_flash = True

                    if step % 4 == 0:
                        av = torch.from_numpy(np.transpose(obs["agentview_image"], (2, 0, 1))[None]).to(dev)
                        w0 = torch.from_numpy(np.transpose(obs["robot0_eye_in_hand_image"], (2, 0, 1))[None]).to(dev)
                        w1 = torch.from_numpy(np.transpose(obs["robot1_eye_in_hand_image"], (2, 0, 1))[None]).to(dev)
                        pr = torch.from_numpy(((bm.extract_bimanual_proprio(obs) - pr_mean) / pr_std)[None]).to(dev)
                        if exec_buf:
                            rec = np.stack(exec_buf[-4:], axis=0)
                            pc = np.zeros((4, 14), dtype=np.float32)
                            pc[-len(rec):] = rec
                            prev_a = pc.reshape(1, -1)
                        with torch.no_grad():
                            _, z_t = model.encode_obs(av, w0, w1, pr)
                            z_t = z_t.float()
                            z_hist.append(z_t)
                            if len(z_hist) > 3:
                                z_hist = z_hist[-3:]
                            s2_out = pmem.step(z_t, s2_blend=0.35)
                            p_t = torch.tensor([[s2_out["progress"]]], device=dev, dtype=torch.float32)
                            m_base = phase_tan(torch.cat([z_t, s2_out["belief"], p_t], dim=-1))
                            pe = model.action_encoder(torch.from_numpy(prev_a).to(dev)[:, None, :].float())[:, 0]
                            proposals = [m_base]
                            if float(s2_out["eff_s2_blend"]) > 0.05 and float(s2_out["ood_trust"]) >= 0.50:
                                m_s2 = s2_out["m_s2"]
                                scale = (m_base.norm(dim=-1, keepdim=True).clamp_min(1e-4) / m_s2.norm(dim=-1, keepdim=True).clamp_min(1e-4)).clamp(0.5, 1.5)
                                m_s2_s = m_s2 * scale
                                if float(F.cosine_similarity(m_base, m_s2_s, dim=-1, eps=1e-6).item()) < 0.15:
                                    w_n = min(0.30, float(s2_out["eff_s2_blend"]))
                                    proposals = [m_base, (1.0 - w_n) * m_base + w_n * m_s2_s]
                            act_flat, _ = m4_actor.refine_guarded_m4(
                                z_t, torch.stack(proposals, dim=1), pe, lambda _z, a: _pred_next(a),
                                z_target=None, n_samples=64, n_iters=2, topk=8, init_std=0.06, action_reg=0.25,
                            )
                            act_hist.append(act_flat.detach())
                            if len(act_hist) > 3:
                                act_hist = act_hist[-3:]
                            plan = act_flat.reshape(4, 14).cpu().numpy()

                    if step % 2 == 0:
                        av_v = np.ascontiguousarray(obs["agentview_image"][::-1])
                        w0_v = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1])
                        w1_v = np.ascontiguousarray(obs["robot1_eye_in_hand_image"][::-1])
                        badge = ("MID-AIR YANK!", (220, 38, 38)) if yank_flash else None
                        frames.append(
                            _compose_panel_frame(
                                panels=[("AGENTVIEW", av_v), ("ARM 0 WRIST", w0_v), ("ARM 1 WRIST", w1_v)],
                                title=f"Sphere-INTACT FULL (v9.6.3) · Bimanual Dual-Arm ({cond_name})",
                                subtitle=f"3-Camera 3D MuJoCo Franka Handover · Step {step}/185",
                                badge=badge,
                                panel_size=216,
                            )
                        )

                    act = plan[step % 4].astype(np.float64)
                    exec_buf.append(act.astype(np.float32))
                    obs, _, _, _ = env.step(act)
                    if env._check_success():
                        succeeded = True
                        av_v = np.ascontiguousarray(obs["agentview_image"][::-1])
                        w0_v = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1])
                        w1_v = np.ascontiguousarray(obs["robot1_eye_in_hand_image"][::-1])
                        win_fr = _compose_panel_frame(
                            panels=[("AGENTVIEW", av_v), ("ARM 0 WRIST", w0_v), ("ARM 1 WRIST", w1_v)],
                            title=f"Sphere-INTACT FULL (v9.6.3) · Bimanual Dual-Arm ({cond_name})",
                            subtitle=f"SOLVED at Step {step + 1}!",
                            badge=("SOLVED!", (22, 163, 74)),
                            panel_size=216,
                        )
                        for _ in range(16):
                            frames.append(win_fr)
                        break

                if succeeded or not best_frames:
                    best_frames = frames
                    best_succeeded = succeeded
                if succeeded:
                    print(f"[video bimanual:{cond_name}] SOLVED on attempt {att_i + 1}/{bm_max_attempts}!", flush=True)
                    break

            mp4_path = out_dir / f"bimanual_{cond_name}_{'solved' if best_succeeded else 'timeout'}.mp4"
            save_mp4_and_filmstrip(best_frames, mp4_path, fps=20)
            saved_meta.append({"task": f"bimanual_{cond_name}", "title": f"Bimanual ({cond_name})", "solved": best_succeeded, "mp4": str(mp4_path)})
    finally:
        env.close()
    return saved_meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Record 3D/2D rollout MP4 videos for trained Sphere-INTACT checkpoints")
    ap.add_argument("--mode", required=True, choices=["swm", "libero", "bimanual"])
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-videos", type=int, default=2)
    ap.add_argument("--prefer-success", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--max-attempts", type=int, default=10)
    # Phase 1 (SWM) args
    ap.add_argument("--dataset", type=str, default="cube")
    ap.add_argument("--env-name", type=str, default="swm/OGBCube-v0")
    ap.add_argument("--cache-dir", type=str, default="")
    ap.add_argument("--protocol", type=str, default="standard")
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--action-block", type=int, default=5)
    # Phase 2 args
    ap.add_argument("--osj-repo", type=str, default="/content/open_solved_jepa")
    ap.add_argument("--data-root", type=str, default="/content/open_solved_jepa/data")
    ap.add_argument("--train-demos", type=int, default=40)
    ap.add_argument("--task-ids", type=str, default="")
    ap.add_argument("--demos-cache", type=str, default="")
    args = ap.parse_args()

    if args.mode == "swm":
        meta = record_swm_videos(args)
    elif args.mode == "libero":
        meta = record_libero_videos(args)
    else:
        meta = record_bimanual_videos(args)

    manifest = Path(args.out_dir) / f"videos_{args.mode}_{args.dataset if args.mode == 'swm' else 'p2'}.json"
    manifest.write_text(json.dumps(meta, indent=2))
    print(f"[video] Wrote manifest -> {manifest} ({len(meta)} videos)", flush=True)


if __name__ == "__main__":
    main()
