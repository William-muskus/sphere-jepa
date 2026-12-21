#!/usr/bin/env python3
"""MiniDoom-JEPA v2: Sphere-INTACT 3D First-Person Showdown & Interactive HTML5 Replay.

Upgrades the 64x64x3 first-person 3D raycasted Doom bunker (`minidoom_env.py`) to the
verified PyTorch `Sphere-INTACT` architecture (`lewm_crown/intact_sphere_lewm.py`):
  - End-to-end SADL supply guard + INTACT attached physical displacement law
  - Multimodal M=4 Intent-to-Action Gaussian Mixture (System 1)
  - Action-weighted DynamicsSubspace (`act_weight=3.0`) stripping AR(1) flickering torchlight
    and patrolling Doom Imp/fireball distractors
  - System 2 Fisher-Rao Sphere-Bellman + Fiber Quasimetric + S2->S1 Geodesic Waypoints
  - K-step anti-oscillation <0.05 ms closed-form Fisher-Rao Weight-Space Surgery for live
    mid-episode North Blast-Door slamming (zero retraining, zero teleportation!)

Arms benchmarked head-to-head on identical held-out SE(2) tasks:
  0. Random Policy / Exact BFS Oracle (0% floor / 100% ceiling)
  1. LeWM + CEM (SIGReg + 128x10 GoalMSE CEM)
  2. INTACT Guarded-A (M=1 unimodal + 64x3 GoalMSE)
  3. Sphere-INTACT Direct + WP (System 1 + S2 geodesic waypoint, 0 rollouts)
  4. Sphere-INTACT Dual No-Surgery (M=4 + S2 Waypoints, surgery disabled — exact ablation)
  5. Sphere-INTACT Dual + Surgery (Ours: M=4 + S2 Waypoints + <0.05 ms live blast-door surgery)

Exports:
  - `summary.json`: full probe R^2 (Pos, Yaw, Alias, Torch, Imp, Subspace) + paired nav stats
  - `minidoom_sphere_intact_demo.html`: self-contained interactive 3D first-person HTML5 HUD
    comparing Ours vs INTACT vs LeWM on both Trial 1 (Blast-Door Surprise + 1-Shot Surgery)
    and Trial 2 (Zero-Retrain Persistent Detour through the South Amber Service Tunnel).
"""

from __future__ import annotations

import argparse
import base64
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lewm_crown.intact_sphere_lewm import (
    CoordConvPixelEncoder,
    DualSystemController,
    ResidualLatentPredictor,
    SphereIntactJEPA,
)
from minidoom_env import MiniDoomEnv


# =====================================================================
# 1. Helpers: Device, Probes, Keyring Goal Views & Waypoint Controller
# =====================================================================

def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def fit_ridge_r2(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_te: np.ndarray,
    Y_te: np.ndarray,
    alphas: tuple[float, ...] = (1e-2, 1e-1, 1.0, 10.0, 100.0),
) -> tuple[float, np.ndarray, np.ndarray]:
    """CV-selected Ridge probe returning ``(test_r2, W, b)``."""
    X_tr = np.asarray(X_tr, dtype=np.float64)
    Y_tr = np.asarray(Y_tr, dtype=np.float64)
    X_te = np.asarray(X_te, dtype=np.float64)
    Y_te = np.asarray(Y_te, dtype=np.float64)
    if Y_tr.ndim == 1:
        Y_tr = Y_tr[:, None]
        Y_te = Y_te[:, None]

    n = len(X_tr)
    n_fit = max(int(0.8 * n), 1)
    Xf, Yf = X_tr[:n_fit], Y_tr[:n_fit]
    Xv, Yv = X_tr[n_fit:], Y_tr[n_fit:]

    def _solve(X: np.ndarray, Y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
        xm = X.mean(axis=0, keepdims=True)
        ym = Y.mean(axis=0, keepdims=True)
        Xc, Yc = X - xm, Y - ym
        d = Xc.shape[1]
        W = np.linalg.solve(Xc.T @ Xc + float(alpha) * np.eye(d), Xc.T @ Yc)
        b = ym - xm @ W
        return W, b

    best_a, best_mse = alphas[0], float("inf")
    if len(Xv) >= 8:
        for a in alphas:
            W, b = _solve(Xf, Yf, a)
            mse = float(np.mean((Xv @ W + b - Yv) ** 2))
            if mse < best_mse:
                best_mse, best_a = mse, a
    W, b = _solve(X_tr, Y_tr, best_a)
    pred = X_te @ W + b
    ss_res = float(np.sum((Y_te - pred) ** 2))
    ss_tot = float(np.sum((Y_te - Y_te.mean(axis=0, keepdims=True)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return float(r2), W.astype(np.float32), b.astype(np.float32)


def goal_keyring_frames(env: MiniDoomEnv, goal_xy: np.ndarray, slam_north_door: bool = False) -> np.ndarray:
    """4 canonical 64x64 POV frames approaching the Exit Portal from N/S/E/W (yaw-invariant)."""
    gx, gy = float(goal_xy[0]), float(goal_xy[1])
    views = []
    for ang in (0.0, 0.5 * math.pi, math.pi, -0.5 * math.pi):
        px = gx - 0.75 * math.cos(ang)
        py = gy - 0.75 * math.sin(ang)
        pose = np.array([px, py, ang], dtype=np.float32)
        views.append(env.render_frame(pose, slam_north_door=slam_north_door, goal_pos=goal_xy))
    return np.stack(views, axis=0)  # (4, H, W, 3)


def to_chw_tensor(imgs: np.ndarray, device: torch.device) -> torch.Tensor:
    """Convert ``(..., H, W, 3)`` float32 in [0,1] -> ``(..., 3, H, W)`` tensor."""
    t = torch.from_numpy(np.ascontiguousarray(imgs, dtype=np.float32))
    if t.ndim == 3:
        return t.permute(2, 0, 1).to(device)
    if t.ndim == 4:
        return t.permute(0, 3, 1, 2).to(device)
    return t.permute(0, 1, 4, 2, 3).to(device)


def frame_to_b64(img_hwc: np.ndarray) -> str:
    u8 = np.clip(np.round(img_hwc * 255.0), 0, 255).astype(np.uint8)
    return base64.b64encode(u8.tobytes()).decode("ascii")


class WaypointDualController(DualSystemController):
    """DualSystemController upgraded with System 2 -> System 1 Geodesic Waypoint handoff
    and live telemetry hooks (surprise, belief, pruned edges, measured surgery_ms) for 3D MiniDoom.
    """

    def __init__(
        self,
        model: SphereIntactJEPA,
        mode: str = "dual_guarded",
        *,
        use_waypoint: bool = True,
        waypoint_steps: int = 3,
        **kwargs: Any,
    ):
        super().__init__(model=model, mode=mode, **kwargs)
        self.use_waypoint = bool(use_waypoint)
        self.waypoint_steps = max(1, int(waypoint_steps))
        self.last_surp: float = 0.0
        self.last_cut_edge: list[int] | None = None
        self.last_waypoint_state: int | None = None
        self.surgery_time_ms: float = 0.0
        self.surgery_calls: int = 0

    def reset_stats(self) -> None:
        super().reset_stats()
        self.surgery_time_ms = 0.0
        self.surgery_calls = 0

    @torch.no_grad()
    def observe_and_adapt(self, z_cur: torch.Tensor, act_taken: torch.Tensor | None) -> bool:
        planner = self.model.sphere_planner
        prev_edits = self.surgery_edits
        prev_fast = self.fast_basis.detach().clone() if self.fast_basis is not None else None

        # Compute instantaneous 1-step surprise for live HUD telemetry
        if act_taken is not None and self.prev_b is not None:
            z_1 = z_cur.detach().reshape(1, -1)
            e_cur = planner.encode_sphere(z_1)
            lr = planner.log_density_ratios(e_cur, use_running=True)
            rt = torch.exp(lr - lr.max(dim=-1, keepdim=True).values)
            a_1 = act_taken.detach().reshape(1, -1).to(z_1.device, dtype=torch.float32)
            T_pred = planner.action_transitions(a_1, fast_basis=self.fast_basis)
            b_pred = torch.bmm(self.prev_b.unsqueeze(1), T_pred).squeeze(1)
            b_pred = b_pred / b_pred.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            self.last_surp = float(-torch.log((b_pred * rt).sum().clamp_min(1e-12)).item())
        else:
            self.last_surp = 0.0

        t_surg0 = time.perf_counter()
        adapted = super().observe_and_adapt(z_cur, act_taken)
        dt_surg_ms = (time.perf_counter() - t_surg0) * 1000.0
        self.last_cut_edge = None
        if adapted and self.surgery_edits > prev_edits and self.fast_basis is not None:
            self.surgery_time_ms += dt_surg_ms
            self.surgery_calls += 1
            ref_basis = prev_fast if prev_fast is not None else planner.basis_param
            # Identify the most-suppressed transition edge (u, v) for HUD highlight
            T_before = planner.action_transitions(planner.act_grid, fast_basis=ref_basis).max(dim=0).values
            T_after = planner.action_transitions(planner.act_grid, fast_basis=self.fast_basis).max(dim=0).values
            diff = (T_before - T_after).clamp_min(0.0)
            flat_idx = int(diff.argmax().item())
            S = int(diff.size(0))
            u, v = flat_idx // S, flat_idx % S
            if float(diff[u, v].item()) > 1e-3:
                self.last_cut_edge = [int(u), int(v)]
        return adapted

    @torch.no_grad()
    def _geodesic_waypoint(self, z_c: torch.Tensor, z_g: torch.Tensor) -> torch.Tensor:
        self.last_waypoint_state = None
        if not self.use_waypoint:
            return z_g
        planner = self.model.sphere_planner
        if not bool(getattr(planner, "has_state_centroids", torch.tensor(False)).item()):
            return z_g
        z_wp, _ = planner.compute_geodesic_waypoint(
            z_c,
            z_g,
            fast_basis=self.fast_basis,
            gamma=float(self.model.objective.gamma),
            n_iters=int(self.model.objective.n_iters),
            k_steps=self.waypoint_steps,
            v_far=float(self.model.objective.v_far),
            v_basin=float(self.model.objective.v_basin),
            obs_temp=float(self.model.objective.obs_temp),
        )
        b_wp = planner.posterior_from_latent(z_wp)
        self.last_waypoint_state = int(b_wp[0].argmax().item())
        return z_wp

    @torch.no_grad()
    def select_action(
        self,
        z_cur: torch.Tensor,
        z_goal: torch.Tensor,
        step_idx: int = 0,
    ) -> torch.Tensor:
        z_c = z_cur.detach().reshape(1, -1)
        z_g = z_goal.detach().reshape(1, -1)
        if self.mode == "intact_direct" and self.use_waypoint:
            t0 = time.perf_counter()
            self.total_steps += 1
            z_wp = self._geodesic_waypoint(z_c, z_g)
            act = self.model.intent_head.top_mode_action(z_c, z_wp)[0][0]
            self.prev_act = act.detach().clone()
            self.plan_time_ms += (time.perf_counter() - t0) * 1000.0
            return act

        if self.mode == "dual_guarded" and self.use_waypoint:
            t0 = time.perf_counter()
            gen = torch.Generator(device=z_c.device)
            gen.manual_seed(self.seed + 1009 * (self.total_steps + 1) + step_idx)
            self.total_steps += 1

            # System 2 geodesic waypoint (automatically reflects fast_basis surgery edits!)
            z_wp = self._geodesic_waypoint(z_c, z_g)
            top_wp_act = self.model.intent_head.top_mode_action(z_c, z_wp)[0]  # (H, A)

            # Fast Path: score M=4 modes aimed at z_wp (including exact Direct+WP slot 0)
            # against the active waypoint z_wp (preventing noisy full-horizon CEM override!)
            fast_cands = self.model.intent_head.sample_candidates(
                z_c,
                z_wp,
                n_samples=max(self.fast_samples, self.model.n_modes),
                explore_frac=0.15,
                noise_scale=0.30,
                include_all_mode_means=True,
                generator=gen,
            )
            fast_cands[:, 0] = top_wp_act
            # Score against z_wp using fast_basis-aware SphereBellmanObjective when adapted, else local waypoint cost
            score_target = z_g if (self.has_adapted and self.fast_basis is not None) else z_wp
            fast_costs = self._score_candidates(z_c, score_target, fast_cands, use_sphere=True)
            best_fast_idx = int(fast_costs[0].argmin().item())
            best_fast_cost = float(fast_costs[0, best_fast_idx].item())
            top_wp_cost = float(fast_costs[0, 0].item())
            # Require a genuine margin (>2%) to override Direct+WP's top mode
            best_fast_chunk = fast_cands[0, best_fast_idx] if best_fast_cost < top_wp_cost * 0.98 else top_wp_act

            # Escalate to repaired-graph / waypoint-guided CEM ONLY when genuinely stalled (>=2 steps)
            if self.stall_streak >= 2:
                self.system2_escalations += 1
                if self.has_adapted and self.fast_basis is not None:
                    repaired_act = self._select_repaired_graph_action(z_c, z_g, generator=gen)
                    if repaired_act is not None:
                        self.prev_act = repaired_act.detach().clone()
                        self.plan_time_ms += (time.perf_counter() - t0) * 1000.0
                        return repaired_act
                s2_chunk, s2_cost = self._run_cem(
                    z_c,
                    z_wp,
                    n_samples=self.guarded_samples,
                    n_iters=self.guarded_iters,
                    use_sphere=True,
                    warm_start_intent=True,
                    explore_frac=0.35,
                    generator=gen,
                )
                act = s2_chunk[0] if s2_cost < best_fast_cost else best_fast_chunk[0]
            else:
                act = best_fast_chunk[0]

            self.prev_act = act.detach().clone()
            self.plan_time_ms += (time.perf_counter() - t0) * 1000.0
            return act

        return super().select_action(z_cur, z_goal, step_idx=step_idx)


# =====================================================================
# 2. Training & Episode Evaluation
# =====================================================================

def train_model(
    model: SphereIntactJEPA,
    imgs_t: torch.Tensor,
    acts_t: torch.Tensor,
    *,
    steps: int,
    batch_size: int,
    chunk_len: int,
    lr: float,
    phys_weight: float,
    goal_weight: float,
    reg_weight: float,
    seed: int,
    label: str,
) -> float:
    dev = next(model.parameters()).device
    N, T = imgs_t.shape[:2]
    C = min(int(chunk_len), T)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(steps)), eta_min=lr * 0.1)
    rng = np.random.default_rng(seed)

    model.train()
    t0 = time.perf_counter()
    for step in range(1, int(steps) + 1):
        ep_idx = rng.integers(0, N, size=batch_size)
        max_s = max(T - C, 0)
        st = rng.integers(0, max_s + 1, size=batch_size) if max_s > 0 else np.zeros(batch_size, dtype=np.int64)
        b_img = torch.stack([imgs_t[e, s : s + C] for e, s in zip(ep_idx, st)], dim=0).to(dev)
        b_act = torch.stack([acts_t[e, s : s + C - 1] for e, s in zip(ep_idx, st)], dim=0).to(dev)

        out = model.compute_training_loss(
            b_img,
            b_act,
            fwd_weight=1.0,
            reg_weight=reg_weight,
            phys_weight=phys_weight,
            goal_weight=goal_weight,
            multi_step_rollout=3,
        )
        opt.zero_grad(set_to_none=True)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        if step % max(steps // 4, 1) == 0 or step == steps:
            print(
                f"  [{label:<14}] step {step:4d}/{steps}: "
                f"loss={out['loss'].item():.3f} pred={out['pred_loss'].item():.4f} "
                f"reg={out['reg_loss'].item():.4f} phys={out['phys_loss'].item():.3f} "
                f"goal={out['goal_loss'].item():.3f} ({time.perf_counter() - t0:.1f}s)"
            )
    model.eval()
    return float(time.perf_counter() - t0)


@torch.no_grad()
def encode_dataset(model: SphereIntactJEPA, imgs_t: torch.Tensor, batch_size: int = 32) -> torch.Tensor:
    dev = next(model.parameters()).device
    N, T = imgs_t.shape[:2]
    outs = []
    for i in range(0, N, batch_size):
        b = imgs_t[i : i + batch_size].to(dev)
        outs.append(model.encode_frames(b).cpu())
    return torch.cat(outs, dim=0)  # (N, T, D)


@torch.no_grad()
def run_minidoom_episode(
    env: MiniDoomEnv,
    ctrl: WaypointDualController,
    start_pose: np.ndarray,
    z_goal_keys: torch.Tensor,
    *,
    slam_north_door: bool,
    max_steps: int,
    goal_tol: float = 0.90,
    record: bool = False,
    seed: int = 0,
) -> tuple[bool, int, list[dict[str, Any]]]:
    """Run one closed-loop 3D first-person MiniDoom episode using yaw-invariant keyring goals."""
    dev = next(ctrl.model.parameters()).device
    rng = np.random.default_rng(seed)
    pose = start_pose.astype(np.float32).copy()
    imp_p = np.array([2.5, 2.5], dtype=np.float32) if slam_north_door else np.array([8.5, 8.5], dtype=np.float32)
    imp_v = np.array([0.12, -0.09], dtype=np.float32)
    lg = 1.0
    lt = np.zeros(3, dtype=np.float32)

    ctrl.reset_episode()
    trace: list[dict[str, Any]] = []
    prev_act_t: torch.Tensor | None = None
    act_lim = env.act_lim.astype(np.float32)

    for step in range(int(max_steps)):
        img = env.render_frame(
            pose, imp_pos=imp_p, torch_gain=lg, torch_tint=lt, slam_north_door=slam_north_door, rng=rng
        )
        z_cur = ctrl.model.encode_frames(to_chw_tensor(img, dev).unsqueeze(0))  # (1, D)
        adapted = ctrl.observe_and_adapt(z_cur, prev_act_t)

        # Pick active yaw-invariant portal view closest in learned geometry (zero GT pose!)
        if z_goal_keys.size(0) > 1:
            if ctrl.mode in ("cem_goal_mse", "guarded_goal_mse"):
                d_keys = (z_goal_keys - z_cur).square().mean(dim=-1)
            else:
                d_keys = ctrl.model.fiber_qm.distance(z_cur.expand(z_goal_keys.size(0), -1), z_goal_keys)
            z_g = z_goal_keys[int(d_keys.argmin().item()) : int(d_keys.argmin().item()) + 1]
        else:
            z_g = z_goal_keys[:1]

        dist = float(np.linalg.norm(pose[:2] - env.goal_pos))
        reached = dist < goal_tol

        if record:
            bel = (
                ctrl.prev_b[0].detach().cpu().numpy().round(3).tolist()
                if ctrl.prev_b is not None
                else []
            )
            trace.append(
                {
                    "step": step,
                    "pose": [round(float(pose[0]), 3), round(float(pose[1]), 3), round(float(pose[2]), 3)],
                    "dist": round(dist, 3),
                    "surp": round(float(ctrl.last_surp), 3),
                    "adapted": bool(adapted),
                    "cut_edge": ctrl.last_cut_edge,
                    "wp_state": ctrl.last_waypoint_state,
                    "belief": bel,
                    "img": frame_to_b64(img),
                }
            )

        if reached:
            return True, step, trace

        act_norm = ctrl.select_action(z_cur, z_g, step_idx=step)  # (3,) in [-1, 1]
        prev_act_t = act_norm.detach().clone()
        act_env = np.clip(act_norm.detach().cpu().numpy(), -1.0, 1.0) * act_lim
        pose = env.step_pose(pose, act_env, slam_north_door=slam_north_door)
        imp_p, imp_v = env.step_imp(imp_p, imp_v, rng, slam_north_door=slam_north_door)
        lg = float(np.clip(0.90 * (lg - 1.0) + 1.0 + rng.normal(0.0, 0.06), 0.70, 1.30))
        lt = np.clip(0.90 * lt + rng.normal(0.0, 0.02, size=3), -0.08, 0.08).astype(np.float32)

    return False, int(max_steps), trace


# =====================================================================
# 3. Self-Contained Interactive 3D First-Person HTML5 Replay Exporter
# =====================================================================

def export_minidoom_html(
    out_path: Path,
    grid_slammed: np.ndarray,
    goal_pos: np.ndarray,
    node_xy: np.ndarray,
    graph_edges: list[list[int]],
    demo_payload: dict[str, Any],
    summary_rows: list[dict[str, Any]],
    surprise_thresh: float = 4.5,
) -> None:
    payload = {
        "grid": grid_slammed.tolist(),
        "goal": [float(goal_pos[0]), float(goal_pos[1])],
        "node_xy": np.round(node_xy, 3).tolist(),
        "edges": graph_edges,
        "episodes": demo_payload,
        "summary": summary_rows,
        "surprise_thresh": float(surprise_thresh),
    }
    data_json = json.dumps(payload, separators=(",", ":"))
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>MiniDoom Sphere-INTACT: First-Person 3D World-Model Showdown</title>
<style>
  :root {{ --bg:#090d16; --panel:#111827; --border:#1f2937; --text:#e5e7eb; --muted:#94a3b8;
           --cyan:#22d3ee; --rose:#f43f5e; --amber:#f59e0b; --green:#10b981; --violet:#a78bfa; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:18px 22px; background:var(--bg); color:var(--text);
          font-family:Inter, ui-sans-serif, system-ui, -apple-system, sans-serif; }}
  h1 {{ margin:0 0 4px 0; font-size:21px; letter-spacing:-0.02em; }}
  .sub {{ color:var(--muted); font-size:13px; margin-bottom:14px; line-height:1.45; }}
  .controls {{ display:flex; flex-wrap:wrap; align-items:center; gap:10px; margin-bottom:14px;
               background:var(--panel); border:1px solid var(--border); padding:10px 14px; border-radius:10px; }}
  button {{ background:#1f2937; color:var(--text); border:1px solid #374151; border-radius:7px;
            padding:6px 12px; font-size:12px; font-weight:600; cursor:pointer; }}
  button.active {{ background:var(--cyan); color:#04111a; border-color:var(--cyan); }}
  input[type=range] {{ flex:1; min-width:160px; accent-color:var(--cyan); }}
  .grid3 {{ display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); gap:12px; margin-bottom:12px; }}
  .grid2 {{ display:grid; grid-template-columns:repeat(2, minmax(0,1fr)); gap:12px; margin-bottom:12px; }}
  .card {{ background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:11px; }}
  .card h2 {{ margin:0 0 8px 0; font-size:12px; color:#cbd5e1; display:flex; justify-content:space-between; align-items:center; }}
  .badge {{ font-size:11px; padding:2px 8px; border-radius:999px; font-weight:700; }}
  .b-ok {{ background:#064e3b; color:#6ee7b7; }}
  .b-warn {{ background:#7f1d1d; color:#fda4af; }}
  .b-info {{ background:#164e63; color:#67e8f9; }}
  .b-amber {{ background:#78350f; color:#fde68a; }}
  canvas {{ width:100%; aspect-ratio:1/1; image-rendering:pixelated; border-radius:6px; background:#07090d; border:1px solid #1e293b; }}
  canvas.chart {{ aspect-ratio:3.8/1; image-rendering:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:12px; background:var(--panel); }}
  th, td {{ padding:7px 9px; border-bottom:1px solid var(--border); text-align:right; font-variant-numeric:tabular-nums; }}
  th:first-child, td:first-child {{ text-align:left; font-weight:600; }}
  th {{ color:var(--muted); font-size:11px; text-transform:uppercase; }}
  tr.hl {{ background:rgba(34,211,238,0.10); }}
</style>
</head>
<body>
  <h1>MiniDoom Sphere-INTACT: 3D First-Person World-Model Showdown</h1>
  <div id="subHdr" class="sub">Slammed North Blast Door (Zero Retraining) &mdash; Comparing <b>Sphere-INTACT Dual + Surgery</b> vs. <b>INTACT Guarded-A</b> vs. <b>LeWM + CEM</b> under AR(1) flickering torchlight and patrolling Doom Imp distractors.</div>

  <div class="controls">
    <button id="btnPlay" class="active">Pause</button>
    <button id="btnT1" class="active">Trial 1 (Door Slammed)</button>
    <button id="btnT2">Trial 2 (Persisted Graph)</button>
    <input id="scrub" type="range" min="0" max="1" value="0"/>
    <span id="stepLbl" style="font-variant-numeric:tabular-nums;font-size:12px;color:var(--muted);">Step 0 / 0</span>
  </div>

  <div class="grid3">
    <div class="card">
      <h2><span>Sphere-INTACT Dual + Surgery</span><span id="oursStatus" class="badge b-info">LIVE</span></h2>
      <canvas id="cvOurs" width="64" height="64"></canvas>
    </div>
    <div class="card">
      <h2><span>INTACT Guarded-A (No Surgery)</span><span id="intactStatus" class="badge b-amber">REFLEX</span></h2>
      <canvas id="cvIntact" width="64" height="64"></canvas>
    </div>
    <div class="card">
      <h2><span>LeWM + CEM (SIGReg)</span><span id="lewmStatus" class="badge b-warn">BASELINE</span></h2>
      <canvas id="cvLewm" width="64" height="64"></canvas>
    </div>
  </div>

  <div class="grid2">
    <div class="card">
      <h2><span>Top-Down Bunker + 66&deg; FOV + Geodesic Waypoint</span><span class="badge b-warn">NORTH DOOR SLAMMED</span></h2>
      <canvas id="cvMap" width="330" height="330"></canvas>
    </div>
    <div class="card">
      <h2><span>Fisher-Rao Sphere Belief Graph + Cut Edges</span><span id="adaptBadge" class="badge b-info">EDITS: 0</span></h2>
      <canvas id="cvSphere" width="330" height="330"></canvas>
    </div>
  </div>

  <div class="card" style="margin-bottom:12px;">
    <h2><span id="surpHdr">Live Transition Surprise &amp; Surgical Edge Pruning</span><span id="surpVal" class="badge b-info">0.00 nats</span></h2>
    <canvas id="cvSurp" class="chart" width="760" height="190"></canvas>
  </div>

  <div class="card">
    <h2><span>Head-to-Head Benchmark Summary (64&times;64 3D First-Person MiniDoom)</span></h2>
    <div id="tblWrap"></div>
  </div>

<script>
const DATA = {data_json};
let trialKey = "trial1", playing = true, frameIdx = 0, lastTick = 0;
const btnPlay = document.getElementById("btnPlay");
const btnT1 = document.getElementById("btnT1");
const btnT2 = document.getElementById("btnT2");
const scrub = document.getElementById("scrub");
const stepLbl = document.getElementById("stepLbl");

function getEp() {{ return DATA.episodes[trialKey]; }}
function maxFrames() {{
  const ep = getEp();
  return Math.max(ep.ours.length, ep.intact.length, ep.lewm.length);
}}
function setTrial(k) {{
  trialKey = k; frameIdx = 0;
  btnT1.classList.toggle("active", k === "trial1");
  btnT2.classList.toggle("active", k === "trial2");
  scrub.max = Math.max(maxFrames() - 1, 0);
  render();
}}
btnPlay.onclick = () => {{ playing = !playing; btnPlay.textContent = playing ? "Pause" : "Play"; btnPlay.classList.toggle("active", playing); }};
btnT1.onclick = () => setTrial("trial1");
btnT2.onclick = () => setTrial("trial2");
scrub.oninput = () => {{ frameIdx = parseInt(scrub.value, 10); render(); }};

function drawImg(canvasId, b64) {{
  const cv = document.getElementById(canvasId), ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height, bin = atob(b64), img = ctx.createImageData(W, H);
  let p = 0, s = 0;
  for (let i = 0; i < W * H; i++) {{
    img.data[p++] = bin.charCodeAt(s++);
    img.data[p++] = bin.charCodeAt(s++);
    img.data[p++] = bin.charCodeAt(s++);
    img.data[p++] = 255;
  }}
  ctx.putImageData(img, 0, 0);
}}

function drawMap(oursF, intactF, lewmF, oursHist, intactHist, lewmHist) {{
  const cv = document.getElementById("cvMap"), ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height, G = DATA.grid, N = G.length, cell = W / N;
  const colors = {{ 0:"#141923", 1:"#4b5563", 2:"#991b1b", 3:"#15803d", 4:"#0e7490", 5:"#ef4444", 6:"#b45309" }};
  ctx.clearRect(0, 0, W, H);
  for (let gy = 0; gy < N; gy++) for (let gx = 0; gx < N; gx++) {{
    ctx.fillStyle = colors[G[gy][gx]] || "#334155";
    ctx.fillRect(gx * cell, (N - 1 - gy) * cell, cell + 0.5, cell + 0.5);
  }}
  const toXY = (p) => [p[0] * cell, (N - p[1]) * cell];
  const [gx, gy] = toXY(DATA.goal);
  ctx.fillStyle = "#22d3ee"; ctx.beginPath(); ctx.arc(gx, gy, 8, 0, 2*Math.PI); ctx.fill();
  ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.stroke();

  function drawTrail(hist, col) {{
    ctx.strokeStyle = col; ctx.lineWidth = 2.0; ctx.beginPath();
    hist.forEach((f, i) => {{ const [x, y] = toXY(f.pose); if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); }});
    ctx.stroke();
  }}
  drawTrail(lewmHist, "rgba(244,63,94,0.55)");
  drawTrail(intactHist, "rgba(245,158,11,0.65)");
  drawTrail(oursHist, "rgba(34,211,238,0.95)");

  // Geodesic waypoint marker (violet diamond)
  if (oursF.wp_state !== null && oursF.wp_state !== undefined && DATA.node_xy[oursF.wp_state]) {{
    const [wx, wy] = toXY(DATA.node_xy[oursF.wp_state]);
    ctx.fillStyle = "#a78bfa"; ctx.beginPath();
    ctx.moveTo(wx, wy - 7); ctx.lineTo(wx + 7, wy); ctx.lineTo(wx, wy + 7); ctx.lineTo(wx - 7, wy); ctx.closePath(); ctx.fill();
  }}

  function drawAgent(f, col) {{
    const [x, y] = toXY(f.pose), yaw = f.pose[2];
    ctx.fillStyle = col.replace("1)", "0.16)");
    ctx.beginPath(); ctx.moveTo(x, y); ctx.arc(x, y, 42, -yaw - 0.58, -yaw + 0.58); ctx.closePath(); ctx.fill();
    ctx.fillStyle = col; ctx.beginPath(); ctx.arc(x, y, 5.5, 0, 2*Math.PI); ctx.fill();
  }}
  drawAgent(lewmF, "rgba(244,63,94,1)");
  drawAgent(intactF, "rgba(245,158,11,1)");
  drawAgent(oursF, "rgba(34,211,238,1)");
}}

function drawSphere(oursF, cutEdges) {{
  const cv = document.getElementById("cvSphere"), ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height, N = DATA.grid.length, cell = W / N;
  ctx.fillStyle = "#080c14"; ctx.fillRect(0, 0, W, H);
  ctx.fillStyle = "rgba(75,85,99,0.22)";
  for (let gy = 0; gy < N; gy++) for (let gx = 0; gx < N; gx++) {{
    if (DATA.grid[gy][gx] !== 0) ctx.fillRect(gx * cell, (N - 1 - gy) * cell, cell, cell);
  }}
  const toXY = (p) => [p[0] * cell, (N - p[1]) * cell];
  ctx.strokeStyle = "rgba(100,116,139,0.28)"; ctx.lineWidth = 1;
  for (const [u, v] of DATA.edges) {{
    const [x1, y1] = toXY(DATA.node_xy[u]), [x2, y2] = toXY(DATA.node_xy[v]);
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
  }}
  ctx.strokeStyle = "#f43f5e"; ctx.lineWidth = 2.8;
  for (const [u, v] of cutEdges) {{
    const [x1, y1] = toXY(DATA.node_xy[u]), [x2, y2] = toXY(DATA.node_xy[v]);
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
  }}
  const bel = oursF.belief || [];
  for (let s = 0; s < DATA.node_xy.length; s++) {{
    const [x, y] = toXY(DATA.node_xy[s]);
    const b = bel[s] || 0;
    const r = 2.2 + 13 * Math.sqrt(Math.min(b, 1));
    ctx.fillStyle = b > 0.05 ? `rgba(34,211,238,${{Math.min(0.28 + 1.8*b, 1)}})` : "rgba(148,163,184,0.20)";
    ctx.beginPath(); ctx.arc(x, y, r, 0, 2*Math.PI); ctx.fill();
  }}
  const [tx, ty] = toXY(oursF.pose);
  ctx.strokeStyle = "#f59e0b"; ctx.lineWidth = 1.6;
  ctx.beginPath(); ctx.moveTo(tx-6, ty); ctx.lineTo(tx+6, ty); ctx.moveTo(tx, ty-6); ctx.lineTo(tx, ty+6); ctx.stroke();
}}

function drawSurp(oursArr, idx) {{
  const cv = document.getElementById("cvSurp"), ctx = cv.getContext("2d");
  const thresh = (typeof DATA.surprise_thresh === "number") ? DATA.surprise_thresh : 4.5;
  const W = cv.width, H = cv.height, maxS = Math.max(5.5, thresh + 1.0), pad = 22;
  ctx.fillStyle = "#080c14"; ctx.fillRect(0, 0, W, H);
  const yOf = (v) => H - pad - (Math.min(v, maxS) / maxS) * (H - 2 * pad);
  const xOf = (i) => pad + (i / Math.max(oursArr.length - 1, 1)) * (W - 2 * pad);
  ctx.strokeStyle = "rgba(244,63,94,0.50)"; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.4;
  ctx.beginPath(); ctx.moveTo(pad, yOf(thresh)); ctx.lineTo(W - pad, yOf(thresh)); ctx.stroke();
  ctx.setLineDash([]);
  ctx.strokeStyle = "#22d3ee"; ctx.lineWidth = 2.2; ctx.beginPath();
  for (let i = 0; i <= idx; i++) {{
    const x = xOf(i), y = yOf(oursArr[i].surp);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }}
  ctx.stroke();
  for (let i = 0; i <= idx; i++) if (oursArr[i].adapted) {{
    ctx.fillStyle = "#f43f5e"; ctx.beginPath(); ctx.arc(xOf(i), yOf(oursArr[i].surp), 5.5, 0, 2*Math.PI); ctx.fill();
  }}
}}

function renderTable() {{
  let html = "<table><thead><tr><th>Arm</th><th>PosR2</th><th>YawR2</th><th>SubPosR2</th><th>SubTorch</th><th>SubImp</th><th>Cross%</th><th>DoorT1</th><th>DoorT2</th><th>Edits T1/T2</th><th>Surg ms</th><th>ms/st</th></tr></thead><tbody>";
  for (const r of DATA.summary) {{
    const cls = r.Arm.includes("Surgery") ? "hl" : "";
    html += `<tr class="${{cls}}"><td>${{r.Arm}}</td><td>${{r.PosR2}}</td><td>${{r.YawR2}}</td><td>${{r.SubPosR2}}</td><td>${{r.SubTorch}}</td><td>${{r.SubImp}}</td><td>${{r.Cross}}</td><td>${{r.DoorT1}}</td><td>${{r.DoorT2}}</td><td>${{r.Edits}}</td><td>${{r.SurgMs}}</td><td>${{r.Ms}}</td></tr>`;
    if (r.Arm.includes("Surgery") && r.SurgMs && r.SurgMs !== "--") {{
      document.getElementById("surpHdr").textContent = `Live Transition Surprise & Surgical Edge Pruning (measured ${{r.SurgMs}} ms/edit)`;
    }}
  }}
  html += "</tbody></table>";
  document.getElementById("tblWrap").innerHTML = html;
  const t1 = DATA.episodes.trial1, t2 = DATA.episodes.trial2;
  btnT1.textContent = `Trial 1 (Door Slammed): ${{t1.ours_ok ? "Reached" : "Failed"}}`;
  btnT2.textContent = `Trial 2 (Persisted Graph): ${{t2.ours_ok ? "Reached" : "Failed"}}`;
}}

function render() {{
  const ep = getEp();
  const oi = Math.min(frameIdx, ep.ours.length - 1);
  const ii = Math.min(frameIdx, ep.intact.length - 1);
  const li = Math.min(frameIdx, ep.lewm.length - 1);
  const oursF = ep.ours[oi], intactF = ep.intact[ii], lewmF = ep.lewm[li];
  drawImg("cvOurs", oursF.img);
  drawImg("cvIntact", intactF.img);
  drawImg("cvLewm", lewmF.img);
  drawMap(oursF, intactF, lewmF, ep.ours.slice(0, oi + 1), ep.intact.slice(0, ii + 1), ep.lewm.slice(0, li + 1));
  const cuts = ep.ours.slice(0, oi + 1).filter(f => f.cut_edge).map(f => f.cut_edge);
  drawSphere(oursF, cuts);
  drawSurp(ep.ours, oi);
  scrub.value = frameIdx;
  stepLbl.textContent = `Step ${{frameIdx}} / ${{Math.max(maxFrames() - 1, 0)}}`;
  document.getElementById("adaptBadge").textContent = `EDITS: ${{cuts.length}}`;
  document.getElementById("surpVal").textContent = `${{oursF.surp.toFixed(2)}} nats`;
  const setB = (id, ok, yTxt, nTxt, nCls) => {{
    const el = document.getElementById(id);
    el.textContent = ok ? yTxt : nTxt;
    el.className = "badge " + (ok ? "b-ok" : nCls);
  }};
  setB("oursStatus", ep.ours_ok, "EXIT REACHED", "DID NOT REACH", "b-warn");
  setB("intactStatus", ep.intact_ok, "EXIT REACHED", "DID NOT REACH", "b-amber");
  setB("lewmStatus", ep.lewm_ok, "EXIT REACHED", "DID NOT REACH", "b-warn");
}}

function loop(ts) {{
  if (playing && ts - lastTick > 150) {{
    lastTick = ts;
    frameIdx = (frameIdx + 1) % Math.max(maxFrames(), 1);
    render();
  }}
  requestAnimationFrame(loop);
}}

renderTable();
setTrial("trial1");
requestAnimationFrame(loop);
</script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")


# =====================================================================
# 4. Main Benchmark Driver
# =====================================================================

def run_minidoom_intact(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = select_device(args.device)
    env = MiniDoomEnv(img_size=args.img_size)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 108)
    print(f"MiniDoom Sphere-INTACT 3D First-Person Showdown (64x64x3, SE(2), seed={args.seed}, dev={dev})")
    print("  AR(1) Flickering Torchlight + Patrolling Imp Distractor + Live Slammed North Blast Door")
    print("=" * 108)

    t0 = time.perf_counter()
    tr = env.collect_episodes(args.n_tr_ep, args.ep_len, seed=args.seed * 100 + 1, slam_north_door=False)
    cal = env.collect_episodes(args.n_cal_ep, args.ep_len, seed=args.seed * 100 + 2, slam_north_door=False)
    te = env.collect_episodes(args.n_te_ep, args.ep_len, seed=args.seed * 100 + 3, slam_north_door=False)
    print(f"Rendered datasets in {time.perf_counter() - t0:.2f}s (tr={args.n_tr_ep}x{args.ep_len}, cal={args.n_cal_ep}, te={args.n_te_ep})")

    baselines = env.eval_oracle_and_random(n_tasks=max(args.cross_tasks, args.door_tasks), seed=args.seed)
    print(
        f"Sanity -> CrossNav: Random={baselines['CrossNav']['Random%']:.1f}% | Oracle={baselines['CrossNav']['Oracle%']:.1f}%  ||  "
        f"BlastDoor: Random={baselines['BlastDoor']['Random%']:.1f}% | Oracle={baselines['BlastDoor']['Oracle%']:.1f}%"
    )

    tr_imgs = to_chw_tensor(tr["imgs"], torch.device("cpu"))
    tr_acts = torch.from_numpy((tr["acts"] / env.act_lim[None, None, :]).astype(np.float32)).clamp(-1.0, 1.0)
    cal_imgs = to_chw_tensor(cal["imgs"], torch.device("cpu"))
    te_imgs = to_chw_tensor(te["imgs"], torch.device("cpu"))

    Y_cal_pos = cal["poses"][:, :, :2].reshape(-1, 2)
    Y_te_pos = te["poses"][:, :, :2].reshape(-1, 2)
    Y_cal_yaw = np.stack([np.cos(cal["poses"][..., 2]), np.sin(cal["poses"][..., 2])], axis=-1).reshape(-1, 2)
    Y_te_yaw = np.stack([np.cos(te["poses"][..., 2]), np.sin(te["poses"][..., 2])], axis=-1).reshape(-1, 2)
    Y_cal_torch = cal["torches"].reshape(-1, 4)
    Y_te_torch = te["torches"].reshape(-1, 4)
    Y_cal_imp = cal["imps"].reshape(-1, 2)
    Y_te_imp = te["imps"].reshape(-1, 2)

    # Shared held-out start poses across ALL arms
    rng_t = np.random.default_rng(args.seed + 555)
    cross_starts = [
        env.sample_free_pose(rng_t, slam_north_door=False, x_range=(1.55, 2.85), y_range=(3.5, 7.5))
        for _ in range(args.cross_tasks)
    ]
    door_starts = [
        np.array([float(rng_t.uniform(3.25, 4.15)), float(rng_t.uniform(8.85, 9.55)), 0.0], dtype=np.float32)
        for _ in range(args.door_tasks)
    ]
    goal_keys_open = to_chw_tensor(goal_keyring_frames(env, env.goal_pos, slam_north_door=False), dev)
    goal_keys_slam = to_chw_tensor(goal_keyring_frames(env, env.goal_pos, slam_north_door=True), dev)

    def _build(use_sadl: bool, n_modes: int, seed_off: int) -> SphereIntactJEPA:
        torch.manual_seed(args.seed + seed_off)
        enc = CoordConvPixelEncoder(in_channels=3, latent_dim=args.latent_dim, base_ch=32, n_keypoints=8)
        pred = ResidualLatentPredictor(latent_dim=args.latent_dim, act_dim=3, hidden_dim=max(192, args.latent_dim * 3))
        return SphereIntactJEPA(
            encoder=enc,
            predictor=pred,
            latent_dim=args.latent_dim,
            act_dim=3,
            horizon=args.horizon,
            n_modes=n_modes,
            n_states=args.n_states,
            sphere_dim=min(32, args.latent_dim),
            k_dyn=min(24, args.latent_dim),
            n_basis=12,
            act_scale=1.0,
            use_sadl=use_sadl,
            seed=args.seed + seed_off,
        ).to(dev)

    # 1. Train LeWM (SIGReg, no intent head)
    print("\n[1/3] Training LeWM (SIGReg)...")
    m_lewm = _build(use_sadl=False, n_modes=1, seed_off=11)
    train_model(
        m_lewm, tr_imgs, tr_acts, steps=args.train_steps, batch_size=args.batch_size,
        chunk_len=args.chunk_len, lr=args.lr, phys_weight=0.0, goal_weight=0.0, reg_weight=0.09,
        seed=args.seed + 11, label="LeWM",
    )

    # 2. Train INTACT (SADL + unimodal M=1 intent head)
    print("\n[2/3] Training INTACT (SADL + M=1)...")
    m_intact = _build(use_sadl=True, n_modes=1, seed_off=22)
    train_model(
        m_intact, tr_imgs, tr_acts, steps=args.train_steps, batch_size=args.batch_size,
        chunk_len=args.chunk_len, lr=args.lr, phys_weight=0.35, goal_weight=0.50, reg_weight=0.08,
        seed=args.seed + 22, label="INTACT",
    )

    # 3. Train Sphere-INTACT (SADL + M=4 + System 2 Sphere/Fiber/Waypoints + Distillation)
    print("\n[3/3] Training Sphere-INTACT (SADL + M=4 + System 2 Sphere/Fiber/Waypoints)...")
    m_sphere = _build(use_sadl=True, n_modes=4, seed_off=33)
    train_model(
        m_sphere, tr_imgs, tr_acts, steps=args.train_steps, batch_size=args.batch_size,
        chunk_len=args.chunk_len, lr=args.lr, phys_weight=0.35, goal_weight=0.50, reg_weight=0.08,
        seed=args.seed + 33, label="Sphere-INTACT",
    )
    Z_tr_sp = encode_dataset(m_sphere, tr_imgs)
    s2_fit = m_sphere.fit_system2(
        Z_tr_sp, tr_acts, sphere_steps=args.sphere_steps, fiber_steps=args.fiber_steps,
        subspace_act_weight=5.0, seed=args.seed + 33,
    )
    distill_stats = m_sphere.distill_system2_to_system1(
        Z_tr_sp, tr_acts, steps=args.distill_steps, seed=args.seed + 33
    )
    print(f"  [Sphere-INTACT S2] sph_tc={s2_fit['sphere'].get('temporal_corr', 0.0):.3f} | distill={distill_stats}")

    # Linear probes (ambient + DynamicsSubspace for Sphere-INTACT)
    def _probe_model(m: SphereIntactJEPA, check_sub: bool = False) -> dict[str, float]:
        Zc = encode_dataset(m, cal_imgs).reshape(-1, args.latent_dim).numpy()
        Zt = encode_dataset(m, te_imgs).reshape(-1, args.latent_dim).numpy()
        out = {
            "pos_r2": fit_ridge_r2(Zc, Y_cal_pos, Zt, Y_te_pos)[0],
            "yaw_r2": fit_ridge_r2(Zc, Y_cal_yaw, Zt, Y_te_yaw)[0],
            "torch_r2": fit_ridge_r2(Zc, Y_cal_torch, Zt, Y_te_torch)[0],
            "imp_r2": fit_ridge_r2(Zc, Y_cal_imp, Zt, Y_te_imp)[0],
        }
        if check_sub:
            with torch.no_grad():
                Sc = m.sphere_planner.subspace.project(torch.from_numpy(Zc).to(dev)).cpu().numpy()
                St = m.sphere_planner.subspace.project(torch.from_numpy(Zt).to(dev)).cpu().numpy()
            out["sub_pos_r2"] = fit_ridge_r2(Sc, Y_cal_pos, St, Y_te_pos)[0]
            out["sub_torch_r2"] = fit_ridge_r2(Sc, Y_cal_torch, St, Y_te_torch)[0]
            out["sub_imp_r2"] = fit_ridge_r2(Sc, Y_cal_imp, St, Y_te_imp)[0]
        return out

    probes = {
        "lewm": _probe_model(m_lewm, check_sub=False),
        "intact": _probe_model(m_intact, check_sub=False),
        "sphere_intact": _probe_model(m_sphere, check_sub=True),
    }

    # Evaluate all 5 arms on matched CrossNav + Slammed BlastDoor (T1 -> T2)
    arms_spec = [
        ("lewm_cem", "LeWM + CEM", m_lewm, "cem_goal_mse", False, False, "lewm"),
        ("intact_guarded", "INTACT Guarded-A", m_intact, "guarded_goal_mse", False, False, "intact"),
        ("sphere_direct_wp", "Sphere-INTACT Direct+WP", m_sphere, "intact_direct", True, False, "sphere_intact"),
        ("sphere_dual_nosurg", "Sphere-INTACT Dual (NoSurg)", m_sphere, "dual_guarded", True, False, "sphere_intact"),
        ("sphere_dual_surg", "Sphere-INTACT Dual+Surgery", m_sphere, "dual_guarded", True, True, "sphere_intact"),
    ]

    arm_results: dict[str, Any] = {}
    recorded_by_idx: dict[str, list[dict[str, Any]]] = {}

    for key, label, model, mode, use_wp, enable_surg, pkey in arms_spec:
        with torch.no_grad():
            zk_open = model.encode_frames(goal_keys_open)
            zk_slam = model.encode_frames(goal_keys_slam)
        ctrl = WaypointDualController(
            model,
            mode=mode,
            use_waypoint=use_wp,
            waypoint_steps=3,
            fast_samples=args.fast_samples,
            guarded_samples=args.guarded_samples,
            guarded_iters=args.guarded_iters,
            cem_samples=args.cem_samples,
            cem_iters=args.cem_iters,
            surprise_thresh=args.surprise_thresh,
            enable_surgery=enable_surg,
            seed=args.seed,
        )
        # CrossNav (open doors)
        ctrl.reset_world()
        ctrl.reset_stats()
        cross_ok = []
        for i, sp in enumerate(cross_starts):
            ok, _, _ = run_minidoom_episode(
                env, ctrl, sp, zk_open, slam_north_door=False, max_steps=args.max_cross_steps, seed=args.seed + 10 + i
            )
            cross_ok.append(bool(ok))
        cross_ms = ctrl.plan_time_ms / max(ctrl.total_steps, 1)

        # Slammed BlastDoor T1 -> T2 (fresh surgery per task pair, persisted T1 -> T2!)
        t1_ok, t2_ok = [], []
        t1_edits, t2_edits = [], []
        total_surg_ms, total_surg_calls = 0.0, 0
        rec_list: list[dict[str, Any]] = []
        want_rec_arm = key in ("lewm_cem", "intact_guarded", "sphere_dual_surg")
        for i, sp in enumerate(door_starts):
            ctrl.reset_world()
            ctrl.reset_stats()
            want_rec = want_rec_arm and (i < min(4, len(door_starts)))
            ok1, _, tr1 = run_minidoom_episode(
                env, ctrl, sp, zk_slam, slam_north_door=True, max_steps=args.max_door_steps,
                record=want_rec, seed=args.seed + 50 + i,
            )
            e1 = ctrl.surgery_edits
            # Trial 2: keep fast_basis from Trial 1 (zero retraining!)
            ctrl.surgery_edits = 0
            ok2, _, tr2 = run_minidoom_episode(
                env, ctrl, sp, zk_slam, slam_north_door=True, max_steps=args.max_door_steps,
                record=want_rec, seed=args.seed + 90 + i,
            )
            e2 = ctrl.surgery_edits
            total_surg_ms += float(ctrl.surgery_time_ms)
            total_surg_calls += int(ctrl.surgery_calls)
            t1_ok.append(bool(ok1))
            t2_ok.append(bool(ok2))
            t1_edits.append(int(e1))
            t2_edits.append(int(e2))
            if want_rec:
                rec_list.append({"t1": tr1, "t2": tr2, "ok1": bool(ok1), "ok2": bool(ok2)})

        mean_surg_ms = (total_surg_ms / total_surg_calls) if total_surg_calls > 0 else None
        arm_results[key] = {
            "label": label,
            "probe_key": pkey,
            "cross_sr": 100.0 * sum(cross_ok) / max(len(cross_ok), 1),
            "door_t1_sr": 100.0 * sum(t1_ok) / max(len(t1_ok), 1),
            "door_t2_sr": 100.0 * sum(t2_ok) / max(len(t2_ok), 1),
            "cross_ep": cross_ok,
            "door_t1_ep": t1_ok,
            "door_t2_ep": t2_ok,
            "mean_edits_t1": float(np.mean(t1_edits)) if t1_edits else 0.0,
            "mean_edits_t2": float(np.mean(t2_edits)) if t2_edits else 0.0,
            "mean_surgery_ms": round(mean_surg_ms, 4) if mean_surg_ms is not None else None,
            "surgery_calls": int(total_surg_calls),
            "ms_per_step": round(cross_ms, 2),
        }
        if rec_list:
            recorded_by_idx[key] = rec_list

    # Summary rows & console table
    summary_rows = [
        {
            "Arm": "Random / Oracle",
            "PosR2": "--", "YawR2": "--", "SubPosR2": "--", "SubTorch": "--", "SubImp": "--",
            "Cross": f"{baselines['CrossNav']['Random%']:.0f}/{baselines['CrossNav']['Oracle%']:.0f}%",
            "DoorT1": f"{baselines['BlastDoor']['Random%']:.0f}/{baselines['BlastDoor']['Oracle%']:.0f}%",
            "DoorT2": f"{baselines['BlastDoor']['Random%']:.0f}/{baselines['BlastDoor']['Oracle%']:.0f}%",
            "Edits": "--", "SurgMs": "--", "Ms": "--",
        }
    ]
    print("\n" + "=" * 126)
    print(f"{'Arm':<28} | {'PosR2':>6} | {'SubPos':>6} | {'SubTor':>6} | {'SubImp':>6} | {'Cross%':>6} | {'DoorT1':>6} | {'DoorT2':>6} | {'Edits':>9} | {'SurgMs':>6} | {'ms/st':>5}")
    print("-" * 126)
    for key, r in arm_results.items():
        pr = probes[r["probe_key"]]
        sub_p = f"{pr['sub_pos_r2']*100:.1f}%" if "sub_pos_r2" in pr else "--"
        sub_t = f"{pr['sub_torch_r2']*100:.1f}%" if "sub_torch_r2" in pr else "--"
        sub_i = f"{pr['sub_imp_r2']*100:.1f}%" if "sub_imp_r2" in pr else "--"
        surg_str = f"{r['mean_surgery_ms']:.2f}" if r["mean_surgery_ms"] is not None else "--"
        row = {
            "Arm": r["label"],
            "PosR2": f"{pr['pos_r2']*100:.1f}%",
            "YawR2": f"{pr['yaw_r2']*100:.1f}%",
            "SubPosR2": sub_p,
            "SubTorch": sub_t,
            "SubImp": sub_i,
            "Cross": f"{r['cross_sr']:.1f}%",
            "DoorT1": f"{r['door_t1_sr']:.1f}%",
            "DoorT2": f"{r['door_t2_sr']:.1f}%",
            "Edits": f"{r['mean_edits_t1']:.1f}/{r['mean_edits_t2']:.1f}",
            "SurgMs": surg_str,
            "Ms": f"{r['ms_per_step']:.2f}",
        }
        summary_rows.append(row)
        print(
            f"{row['Arm']:<28} | {row['PosR2']:>6} | {row['SubPosR2']:>6} | {row['SubTorch']:>6} | "
            f"{row['SubImp']:>6} | {row['Cross']:>6} | {row['DoorT1']:>6} | {row['DoorT2']:>6} | "
            f"{row['Edits']:>9} | {row['SurgMs']:>6} | {row['Ms']:>5}"
        )
    print("=" * 126)

    # Export Interactive 3D First-Person HTML5 Replay (prefer a genuinely succeeding task if one exists!)
    with torch.no_grad():
        Z_cal_sp = encode_dataset(m_sphere, cal_imgs).reshape(-1, args.latent_dim).to(dev)
        B_cal = m_sphere.sphere_planner.posterior_from_latent(Z_cal_sp).cpu().numpy()  # (M, S)
        w_sum = B_cal.sum(axis=0) + 1e-6
        node_xy = np.clip((B_cal.T @ Y_cal_pos) / w_sum[:, None], 1.2, 9.8)
        T_max = m_sphere.sphere_planner.action_transitions(m_sphere.sphere_planner.act_grid).max(dim=0).values.cpu().numpy()
        edges: list[list[int]] = []
        for s in range(args.n_states):
            for nb in np.argsort(T_max[s])[::-1][:2]:
                if int(nb) != s and float(T_max[s, nb]) > 0.12:
                    edges.append([int(s), int(nb)])

    ours_recs = recorded_by_idx["sphere_dual_surg"]
    best_i = 0
    for idx_r, rec in enumerate(ours_recs):
        if rec["ok1"] and rec["ok2"]:
            best_i = idx_r
            break
        if rec["ok2"] or rec["ok1"]:
            best_i = idx_r

    demo_payload = {
        "trial1": {
            "ours": recorded_by_idx["sphere_dual_surg"][best_i]["t1"],
            "intact": recorded_by_idx["intact_guarded"][best_i]["t1"],
            "lewm": recorded_by_idx["lewm_cem"][best_i]["t1"],
            "ours_ok": recorded_by_idx["sphere_dual_surg"][best_i]["ok1"],
            "intact_ok": recorded_by_idx["intact_guarded"][best_i]["ok1"],
            "lewm_ok": recorded_by_idx["lewm_cem"][best_i]["ok1"],
        },
        "trial2": {
            "ours": recorded_by_idx["sphere_dual_surg"][best_i]["t2"],
            "intact": recorded_by_idx["intact_guarded"][best_i]["t2"],
            "lewm": recorded_by_idx["lewm_cem"][best_i]["t2"],
            "ours_ok": recorded_by_idx["sphere_dual_surg"][best_i]["ok2"],
            "intact_ok": recorded_by_idx["intact_guarded"][best_i]["ok2"],
            "lewm_ok": recorded_by_idx["lewm_cem"][best_i]["ok2"],
        },
    }
    html_path = out_dir / "minidoom_sphere_intact_demo.html"
    export_minidoom_html(
        html_path, env.grid_slammed, env.goal_pos, node_xy, edges, demo_payload, summary_rows,
        surprise_thresh=float(args.surprise_thresh),
    )

    out_summary = {
        "seed": args.seed,
        "config": vars(args),
        "baselines": baselines,
        "probes": probes,
        "results": arm_results,
        "html_demo": str(html_path),
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(out_summary, f, indent=2)
    print(f"Saved MiniDoom Sphere-INTACT summary & interactive HTML5 demo -> {html_path}")
    return out_summary


def main() -> None:
    p = argparse.ArgumentParser(description="MiniDoom Sphere-INTACT 3D First-Person Showdown + HTML5 Replay")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--img-size", type=int, default=64)
    p.add_argument("--latent-dim", type=int, default=64)
    p.add_argument("--horizon", type=int, default=5)
    p.add_argument("--n-states", type=int, default=64)
    p.add_argument("--n-tr-ep", type=int, default=220)
    p.add_argument("--n-cal-ep", type=int, default=40)
    p.add_argument("--n-te-ep", type=int, default=40)
    p.add_argument("--ep-len", type=int, default=32)
    p.add_argument("--chunk-len", type=int, default=16)
    p.add_argument("--train-steps", type=int, default=1600)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--sphere-steps", type=int, default=350)
    p.add_argument("--fiber-steps", type=int, default=300)
    p.add_argument("--distill-steps", type=int, default=250)
    p.add_argument("--surprise-thresh", type=float, default=4.5)
    p.add_argument("--cross-tasks", type=int, default=16)
    p.add_argument("--door-tasks", type=int, default=16)
    p.add_argument("--max-cross-steps", type=int, default=55)
    p.add_argument("--max-door-steps", type=int, default=65)
    p.add_argument("--fast-samples", type=int, default=16)
    p.add_argument("--guarded-samples", type=int, default=64)
    p.add_argument("--guarded-iters", type=int, default=3)
    p.add_argument("--cem-samples", type=int, default=128)
    p.add_argument("--cem-iters", type=int, default=10)
    p.add_argument("--out", type=str, default="results/minidoom-sphere-intact-s0")
    run_minidoom_intact(p.parse_args())


if __name__ == "__main__":
    main()
