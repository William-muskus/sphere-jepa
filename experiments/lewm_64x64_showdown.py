"""64x64x3 RGB Head-to-Head Showdown: Unified FiberSBJEPA vs LeWorldModel (SIGReg) & TC-LeWM.

Tests our Unified Fiber-Bundle Spherical Belief-JEPA (Delta^{S-1} x R^F) directly on
Yann LeCun's LeWorldModel (arXiv:2603.19312) two flagship domains at 64x64x3 RGB pixels:

  1. Two-Room 64x64 (two_room):
     Structured 2-room continuous navigation ([0, 4]^2, central dividing wall at x=2
     with doorway y in [1.55, 2.45]) rendered as a local 64x64 egocentric RGB viewport
     with visually aliased left/right room interiors, lighting tint jitter, and 2 moving
     colored distractor orbs. Tests perceptual aliasing, room-identity memory, nuisance
     invariance, open-loop doorway imagination, and cross-room CEM goal-reaching.

  2. Push-T 64x64 (pusht):
     100% CLEAN (zero-distractor by default, optional --pusht-distractors) 64x64 rigid-body
     2D Push-T contact manipulation! A circular pusher pushes & rotates a rigid 2D T-block
     (5 continuous DOF: pusher x,y + T-block x,y,theta) with 4-substep point-to-OBB contact
     translation + torque physics. Tests hybrid free-space/contact dynamics, T-block pose &
     rotation imagination over 10 steps, and zero-shot receding-horizon CEM Push-T planning.

All 5 arms share the EXACT SAME 4-stage 64x64 PixelConvEncoder architecture:
  1. Pixel-Recon GRU    (Conv2d + GRU + ConvTranspose2d pixel MSE)
  2. LeWM (SIGReg)      (Maes/LeCun/Balestriero Mar 2026: Causal AdaLN Transformer + SIGReg)
  3. TC-LeWM (TC-SIGReg)(Liu et al. Aug 2026: Causal AdaLN Transformer + Temporally Centered SIGReg)
  4. Fiber (no-sphere)  (Ablation: Kalman-gated fiber + g=0 rollout + InfoNCE, NO sphere/H_obs)
  5. Fiber SB-JEPA      (Ours: Delta^{63} x R^{32} Fisher-Rao sphere + H_obs Kalman fiber + g=0 rollout)
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lewm_baseline import LeWorldModel
from visual_sphere_jepa import FiberSBJEPA, VisualContPixelReconGRU


# ============================================================ Env 1: Two-Room 64x64


class TwoRoom64Env:
    """64x64x3 RGB Egocentric Two-Room Arena with aliased interiors, doorway & distractors.

    World: [0, 4] x [0, 4], solid vertical wall at x = 2.0 with doorway y in [1.55, 2.45].
    Egocentric camera covers [x - R, x + R] x [y - R, y + R] with R = 1.05.
    Inside each room's aliased core (x in [0.95, 1.05] is tight, so with R=0.82:
    left core x in [0.85, 1.15], right core x in [2.85, 3.15], y in [0.85, 3.15]),
    NO outer wall, corner pillar, or central wall is visible — left and right rooms
    produce visually IDENTICAL floor patches!
    """

    def __init__(self, img_size=64, seed=0):
        self.img_size = int(img_size)
        self.size = 4.0
        self.margin = 0.22
        self.wall_x = 2.0
        self.wall_half_t = 0.10
        self.door_lo = 1.55
        self.door_hi = 2.45
        self.view_r = 0.65  # local view half-width -> ~22% strictly aliased interiors in both rooms!
        self.act_lim = 0.32
        self.seed = int(seed)

        # Precompute normalized pixel grid in [-view_r, +view_r]
        g = np.linspace(-self.view_r, self.view_r, self.img_size, dtype=np.float32)
        self._gx, self._gy = np.meshgrid(g, g)  # (H, W)

        # Four visually distinct outer corner beacons (only visible near outer walls/corners)
        self._corners = [
            (0.30, 0.30, np.array([0.92, 0.22, 0.22], dtype=np.float32)),  # SW red
            (3.70, 0.30, np.array([0.20, 0.82, 0.32], dtype=np.float32)),  # SE green
            (0.30, 3.70, np.array([0.22, 0.42, 0.94], dtype=np.float32)),  # NW blue
            (3.70, 3.70, np.array([0.94, 0.78, 0.16], dtype=np.float32)),  # NE yellow
        ]

    def is_aliased_interior(self, pos):
        """True when NO wall, doorway, or corner beacon enters the 64x64 egocentric view."""
        x, y = pos[..., 0], pos[..., 1]
        r = self.view_r + 0.02
        # Far from outer walls and central wall
        far_outer = (x > r) & (x < self.size - r) & (y > r) & (y < self.size - r)
        far_mid = np.abs(x - self.wall_x) > (r + self.wall_half_t)
        return far_outer & far_mid

    def step_pos(self, pos, act):
        """Move agent by continuous action with solid outer & central wall collisions."""
        x0, y0 = float(pos[0]), float(pos[1])
        ax = float(np.clip(act[0], -self.act_lim, self.act_lim))
        ay = float(np.clip(act[1], -self.act_lim, self.act_lim))
        # 2 substeps for clean doorway wall sliding
        x, y = x0, y0
        for _ in range(2):
            nx = float(np.clip(x + 0.5 * ax, self.margin, self.size - self.margin))
            ny = float(np.clip(y + 0.5 * ay, self.margin, self.size - self.margin))
            # Check central dividing wall collision (except through doorway y in [door_lo, door_hi])
            in_door_y = (self.door_lo + 0.10) <= ny <= (self.door_hi - 0.10)
            wall_lo = self.wall_x - self.wall_half_t - 0.12
            wall_hi = self.wall_x + self.wall_half_t + 0.12
            if not in_door_y:
                crossed = (x <= wall_lo and nx > wall_lo) or (x >= wall_hi and nx < wall_hi) or (wall_lo < nx < wall_hi)
                if crossed:
                    nx = wall_lo if x < self.wall_x else wall_hi
            x, y = nx, ny
        return np.array([x, y], dtype=np.float32)

    def render_frame(self, pos, distractor, light_gain, light_tint, rng=None, noise_std=0.018):
        """Render crisp 64x64x3 uint8 egocentric RGB frame."""
        wx = float(pos[0]) + self._gx
        wy = float(pos[1]) + self._gy
        H, W = self.img_size, self.img_size

        # Identical smooth floor in BOTH rooms (aliased interior!)
        # Subtle periodic grid lines (period 0.40) -> locally identical in left & right rooms
        tile_x = np.abs(np.sin(math.pi * wx / 0.40))
        tile_y = np.abs(np.sin(math.pi * wy / 0.40))
        grid_mask = ((tile_x < 0.08) | (tile_y < 0.08)).astype(np.float32)
        base_col = np.array([0.46, 0.47, 0.50], dtype=np.float32)
        img = np.broadcast_to(base_col, (H, W, 3)).copy()
        img -= 0.05 * grid_mask[:, :, None]

        # Outer walls (distinct colors on N/S/W/E walls)
        out_w = wx < 0.0
        out_e = wx > self.size
        out_s = wy < 0.0
        out_n = wy > self.size
        img[out_w] = np.array([0.22, 0.25, 0.36], dtype=np.float32)
        img[out_e] = np.array([0.36, 0.24, 0.22], dtype=np.float32)
        img[out_s] = np.array([0.24, 0.34, 0.24], dtype=np.float32)
        img[out_n] = np.array([0.34, 0.30, 0.20], dtype=np.float32)

        # Central dividing wall at x=2.0 with doorway opening y in [door_lo, door_hi]
        in_wall_x = np.abs(wx - self.wall_x) <= self.wall_half_t
        in_wall_y = (wy < self.door_lo) | (wy > self.door_hi)
        wall_mask = in_wall_x & in_wall_y & (wx >= 0.0) & (wx <= self.size) & (wy >= 0.0) & (wy <= self.size)
        img[wall_mask] = np.array([0.16, 0.18, 0.22], dtype=np.float32)

        # Doorway jamb posts (distinct cyan-amber posts so doorway crossing is crisp)
        for jy, jcol in [(self.door_lo, [0.15, 0.80, 0.85]), (self.door_hi, [0.90, 0.50, 0.15])]:
            d2 = (wx - self.wall_x) ** 2 + (wy - jy) ** 2
            m = d2 < 0.13 ** 2
            img[m] = np.array(jcol, dtype=np.float32)

        # Four outer corner pillars
        for cx, cy, col in self._corners:
            d2 = (wx - cx) ** 2 + (wy - cy) ** 2
            m = d2 < 0.22 ** 2
            img[m] = col

        # Two unpredictable moving colored distractor orbs in image coordinates
        for k, dcol in enumerate(([0.95, 0.25, 0.85], [0.25, 0.92, 0.72])):
            dx_px = distractor[2 * k] * (self.view_r * 0.72)
            dy_px = distractor[2 * k + 1] * (self.view_r * 0.72)
            d2 = (self._gx - dx_px) ** 2 + (self._gy - dy_px) ** 2
            m = d2 < 0.11 ** 2
            img[m] = np.array(dcol, dtype=np.float32)

        # Continuous lighting gain + RGB tint + sensor noise
        img = img * float(light_gain) + light_tint[None, None, :]
        if rng is not None and noise_std > 0.0:
            img = img + rng.normal(0.0, noise_std, size=img.shape).astype(np.float32)
        return np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)

    def collect_episodes(self, n_episodes, ep_len, seed):
        """Collect continuous trajectories crossing between Left & Right rooms."""
        rng = np.random.default_rng(seed)
        imgs = np.empty((n_episodes, ep_len, self.img_size, self.img_size, 3), dtype=np.uint8)
        acts = np.empty((n_episodes, ep_len - 1, 2), dtype=np.float32)
        pos_arr = np.empty((n_episodes, ep_len, 2), dtype=np.float32)
        nuis_arr = np.empty((n_episodes, ep_len, 8), dtype=np.float32)

        for ep in range(n_episodes):
            # Alternate starting room and pick waypoints that cross the doorway frequently
            start_left = (ep % 2 == 0)
            x0 = rng.uniform(0.35, 1.70) if start_left else rng.uniform(2.30, 3.65)
            y0 = rng.uniform(0.35, 3.65)
            pos = np.array([x0, y0], dtype=np.float32)
            vel = rng.uniform(-0.22, 0.22, size=2).astype(np.float32)
            dist = rng.uniform(-1.0, 1.0, size=4).astype(np.float32)
            dvel = rng.uniform(-0.25, 0.25, size=4).astype(np.float32)
            lg = float(rng.uniform(0.84, 1.16))
            lt = rng.uniform(-0.07, 0.07, size=3).astype(np.float32)
            # Periodic doorway attraction target to guarantee rich inter-room crossings
            target = np.array([self.wall_x, rng.uniform(1.75, 2.25)], dtype=np.float32)

            for t in range(ep_len):
                pos_arr[ep, t] = pos
                nuis_arr[ep, t] = np.concatenate([dist, [lg], lt])
                imgs[ep, t] = self.render_frame(pos, dist, lg, lt, rng=rng)
                if t == ep_len - 1:
                    break
                if t % 12 == 0:
                    if rng.random() < 0.45:
                        target = np.array([self.wall_x, rng.uniform(1.75, 2.25)], dtype=np.float32)
                    else:
                        tx = rng.uniform(0.4, 1.65) if pos[0] > self.wall_x else rng.uniform(2.35, 3.6)
                        target = np.array([tx, rng.uniform(0.4, 3.6)], dtype=np.float32)
                to_t = target - pos
                to_t = to_t / (np.linalg.norm(to_t) + 1e-6)
                vel = 0.55 * vel + 0.14 * to_t + rng.normal(0.0, 0.12, size=2).astype(np.float32)
                act = np.clip(vel, -self.act_lim, self.act_lim).astype(np.float32)
                acts[ep, t] = act
                pos = self.step_pos(pos, act)
                # Independent random distractor drift + lighting jitter
                dvel = 0.7 * dvel + rng.normal(0.0, 0.22, size=4).astype(np.float32)
                dist = np.clip(dist + dvel, -1.0, 1.0).astype(np.float32)
                lg = float(np.clip(0.92 * lg + 0.08 * 1.0 + rng.normal(0.0, 0.05), 0.78, 1.22))
                lt = np.clip(0.90 * lt + rng.normal(0.0, 0.025, size=3), -0.09, 0.09).astype(np.float32)

        return {"imgs": imgs, "acts": acts, "pos": pos_arr, "nuis": nuis_arr}


# ============================================================ Env 2: Push-T 64x64


class PushT64Env:
    """64x64x3 RGB Rigid-Body 2D Push-T Contact Manipulation (LeWorldModel flagship!).

    State (5 continuous DOF, 6-D sin/cos representation):
      - Agent pusher position p = (px, py) in [0.08, 0.92]^2, radius r_a = 0.052
      - Rigid T-block center b = (bx, by) in [0.20, 0.80]^2, angle theta in [-pi, pi)
    T-block geometry (in local frame centered at b):
      - Crossbar: x in [-0.125, +0.125], y in [+0.025, +0.095]  (width 0.25, thick 0.07)
      - Stem:     x in [-0.038, +0.038], y in [-0.115, +0.025]  (width 0.076, len 0.14)
    Contact physics (4 substeps per control step):
      - Exact closest point c on the 2-box T-shape in rotated local coordinates
      - Quasi-static friction-damped rigid-body impulse: translation + torque about COM!
    Clean RGB by default (exact LeWM home turf); optional distractors via flag.
    """

    def __init__(self, img_size=64, distractors=False, seed=0):
        self.img_size = int(img_size)
        self.distractors = bool(distractors)
        self.seed = int(seed)
        self.r_agent = 0.052
        self.act_lim = 0.085

        # Local T-shape boxes: (x_min, x_max, y_min, y_max)
        self.bar_box = (-0.125, 0.125, 0.025, 0.095)
        self.stem_box = (-0.038, 0.038, -0.115, 0.025)

        g = np.linspace(0.0, 1.0, self.img_size, dtype=np.float32)
        self._gx, self._gy = np.meshgrid(g, g)  # (H, W)

    @staticmethod
    def _closest_pt_box(lx, ly, box):
        x0, x1, y0, y1 = box
        cx = min(max(lx, x0), x1)
        cy = min(max(ly, y0), y1)
        dx, dy = lx - cx, ly - cy
        d2 = dx * dx + dy * dy
        if d2 > 1e-12:
            d = math.sqrt(d2)
            return cx, cy, d, dx / d, dy / d
        # Inside box: push out through nearest face
        dists = [(lx - x0, -1.0, 0.0, x0, ly), (x1 - lx, 1.0, 0.0, x1, ly),
                 (ly - y0, 0.0, -1.0, lx, y0), (y1 - ly, 0.0, 1.0, lx, y1)]
        pen, nx, ny, px, py = min(dists, key=lambda t: t[0])
        return px, py, -pen, nx, ny

    def step_state(self, state, act):
        """state: [px, py, bx, by, theta], act: [ax, ay] -> next_state (5,)."""
        px, py, bx, by, th = [float(v) for v in state]
        ax = float(np.clip(act[0], -self.act_lim, self.act_lim))
        ay = float(np.clip(act[1], -self.act_lim, self.act_lim))

        substeps = 4
        dax, day = ax / substeps, ay / substeps
        for _ in range(substeps):
            px = min(max(px + dax, 0.07), 0.93)
            py = min(max(py + day, 0.07), 0.93)

            ct, st = math.cos(th), math.sin(th)
            # World -> T-local
            rx, ry = px - bx, py - by
            lx = ct * rx + st * ry
            ly = -st * rx + ct * ry

            c1 = self._closest_pt_box(lx, ly, self.bar_box)
            c2 = self._closest_pt_box(lx, ly, self.stem_box)
            cx_l, cy_l, dist, nx_l, ny_l = c1 if c1[2] < c2[2] else c2

            if dist < self.r_agent:
                pen = self.r_agent - dist
                # Local outward normal (from T toward pusher) -> world normal
                nx_w = ct * nx_l - st * ny_l
                ny_w = st * nx_l + ct * ny_l
                # Push direction on T-block is -n_w
                fx, fy = -nx_w, -ny_w
                # Torque in local frame: r_local x f_local = cx_l * (-ny_l) - cy_l * (-nx_l)
                tau = cx_l * (-ny_l) - cy_l * (-nx_l)
                # Damped quasi-static translation + rotation
                bx = min(max(bx + 0.88 * pen * fx, 0.18), 0.82)
                by = min(max(by + 0.88 * pen * fy, 0.18), 0.82)
                th = th + 6.5 * pen * tau
                # Wrap angle to [-pi, pi)
                th = ((th + math.pi) % (2.0 * math.pi)) - math.pi
                # Slight pusher restitution against rigid block
                px = min(max(px + 0.15 * pen * nx_w, 0.07), 0.93)
                py = min(max(py + 0.15 * pen * ny_w, 0.07), 0.93)

        return np.array([px, py, bx, by, th], dtype=np.float32)

    @staticmethod
    def state_to_vec6(state):
        """Convert (..., 5) [px, py, bx, by, theta] -> (..., 6) [px, py, bx, by, cos(th), sin(th)]."""
        return np.concatenate(
            [state[..., :4], np.cos(state[..., 4:5]), np.sin(state[..., 4:5])],
            axis=-1,
        ).astype(np.float32)

    def render_frame(self, state, distractor=None, light_gain=1.0, light_tint=None, rng=None):
        """Render crisp anti-aliased 64x64x3 uint8 RGB Push-T frame."""
        px, py, bx, by, th = [float(v) for v in state]
        H, W = self.img_size, self.img_size

        # Clean off-white workspace + dark border frame (classic Push-T look)
        img = np.full((H, W, 3), 0.93, dtype=np.float32)
        border = (self._gx < 0.035) | (self._gx > 0.965) | (self._gy < 0.035) | (self._gy > 0.965)
        img[border] = np.array([0.76, 0.78, 0.82], dtype=np.float32)

        # Optional background distractors (off by default for 100% clean Push-T!)
        if self.distractors and distractor is not None:
            for k, dcol in enumerate(([0.92, 0.45, 0.80], [0.45, 0.85, 0.55])):
                dx = 0.5 + 0.36 * distractor[2 * k]
                dy = 0.5 + 0.36 * distractor[2 * k + 1]
                m = (np.abs(self._gx - dx) < 0.045) & (np.abs(self._gy - dy) < 0.045)
                img[m] = np.array(dcol, dtype=np.float32)

        # Rotate pixel coordinates into T-block local frame
        ct, st = math.cos(th), math.sin(th)
        rx = self._gx - bx
        ry = self._gy - by
        lx = ct * rx + st * ry
        ly = -st * rx + ct * ry

        # Signed distance to T-bar and T-stem for smooth anti-aliasing (1 pixel = 1/64 ~ 0.0156)
        px_w = 1.0 / self.img_size
        bx0, bx1, by0, by1 = self.bar_box
        sx0, sx1, sy0, sy1 = self.stem_box

        d_bar = np.maximum(np.maximum(bx0 - lx, lx - bx1), np.maximum(by0 - ly, ly - by1))
        d_stem = np.maximum(np.maximum(sx0 - lx, lx - sx1), np.maximum(sy0 - ly, ly - sy1))
        d_t = np.minimum(d_bar, d_stem)
        alpha_t = np.clip(0.5 - d_t / (1.2 * px_w), 0.0, 1.0)

        # Color T-block: rich slate-teal body + coral accent on crossbar top for crisp heading cues
        t_col = np.broadcast_to(np.array([0.24, 0.50, 0.58], dtype=np.float32), (H, W, 3)).copy()
        bar_cap = (d_bar <= d_stem) & (ly > 0.055)
        t_col[bar_cap] = np.array([0.86, 0.42, 0.28], dtype=np.float32)
        img = img * (1.0 - alpha_t[:, :, None]) + t_col * alpha_t[:, :, None]

        # Circular agent pusher (vibrant royal blue with bright center dot)
        d_ag = np.sqrt((self._gx - px) ** 2 + (self._gy - py) ** 2) - self.r_agent
        alpha_a = np.clip(0.5 - d_ag / (1.2 * px_w), 0.0, 1.0)
        ag_col = np.array([0.16, 0.36, 0.90], dtype=np.float32)
        img = img * (1.0 - alpha_a[:, :, None]) + ag_col[None, None, :] * alpha_a[:, :, None]

        if self.distractors:
            img = img * float(light_gain) + (light_tint[None, None, :] if light_tint is not None else 0.0)
            if rng is not None:
                img = img + rng.normal(0.0, 0.015, size=img.shape).astype(np.float32)

        return np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)

    def collect_episodes(self, n_episodes, ep_len, seed):
        """Collect rich Push-T contact trajectories (approaching, pushing & rotating T-block)."""
        rng = np.random.default_rng(seed)
        imgs = np.empty((n_episodes, ep_len, self.img_size, self.img_size, 3), dtype=np.uint8)
        acts = np.empty((n_episodes, ep_len - 1, 2), dtype=np.float32)
        states = np.empty((n_episodes, ep_len, 5), dtype=np.float32)
        nuis = np.empty((n_episodes, ep_len, 8), dtype=np.float32)

        contact_steps = 0
        total_steps = 0
        for ep in range(n_episodes):
            bx = rng.uniform(0.32, 0.68)
            by = rng.uniform(0.32, 0.68)
            th = rng.uniform(-math.pi, math.pi)
            # Start pusher near an approach side of the T-block
            ang = rng.uniform(-math.pi, math.pi)
            rad = rng.uniform(0.16, 0.28)
            px = float(np.clip(bx + rad * math.cos(ang), 0.10, 0.90))
            py = float(np.clip(by + rad * math.sin(ang), 0.10, 0.90))
            st = np.array([px, py, bx, by, th], dtype=np.float32)

            dist = rng.uniform(-1.0, 1.0, size=4).astype(np.float32)
            dvel = rng.uniform(-0.20, 0.20, size=4).astype(np.float32)
            lg = float(rng.uniform(0.88, 1.12)) if self.distractors else 1.0
            lt = rng.uniform(-0.05, 0.05, size=3).astype(np.float32) if self.distractors else np.zeros(3, dtype=np.float32)

            # Scripted multi-phase push + reposition policy (ensures rich contact + free motion)
            push_mode = True
            push_offset = rng.uniform(-0.08, 0.08, size=2).astype(np.float32)
            free_vel = rng.uniform(-0.06, 0.06, size=2).astype(np.float32)

            for t in range(ep_len):
                states[ep, t] = st
                nuis[ep, t] = np.concatenate([dist, [lg], lt])
                imgs[ep, t] = self.render_frame(st, distractor=dist, light_gain=lg, light_tint=lt, rng=rng)
                if t == ep_len - 1:
                    break

                if t % 10 == 0:
                    push_mode = rng.random() < 0.72
                    # Pick an off-center point on the T-block to induce rich rotations & translations
                    push_offset = rng.uniform(-0.09, 0.09, size=2).astype(np.float32)
                    free_vel = rng.uniform(-0.07, 0.07, size=2).astype(np.float32)

                if push_mode:
                    # Aim through an off-center contact point on the T-block
                    aim = st[2:4] + push_offset
                    dvec = aim - st[0:2]
                    nrm = float(np.linalg.norm(dvec)) + 1e-6
                    step_dir = dvec / nrm
                    act = step_dir * rng.uniform(0.045, 0.080) + rng.normal(0.0, 0.015, size=2)
                else:
                    free_vel = 0.65 * free_vel + rng.normal(0.0, 0.03, size=2)
                    act = free_vel

                act = np.clip(act, -self.act_lim, self.act_lim).astype(np.float32)
                acts[ep, t] = act
                nxt = self.step_state(st, act)
                if np.linalg.norm(nxt[2:4] - st[2:4]) > 1e-4 or abs(nxt[4] - st[4]) > 1e-4:
                    contact_steps += 1
                total_steps += 1
                st = nxt

                dvel = 0.7 * dvel + rng.normal(0.0, 0.18, size=4).astype(np.float32)
                dist = np.clip(dist + dvel, -1.0, 1.0).astype(np.float32)
                if self.distractors:
                    lg = float(np.clip(0.92 * lg + 0.08 + rng.normal(0.0, 0.04), 0.82, 1.18))
                    lt = np.clip(0.90 * lt + rng.normal(0.0, 0.02, size=3), -0.07, 0.07).astype(np.float32)

        return {
            "imgs": imgs,
            "acts": acts,
            "states": states,
            "vec6": self.state_to_vec6(states),
            "nuis": nuis,
            "contact_rate": contact_steps / max(total_steps, 1),
        }


# ============================================================ Utilities & Probes


def _sample_chunks(data, batch_size, chunk_len, rng):
    """Sample (B, L, H, W, 3) float32 in [0, 1] and (B, L-1, act_dim) from uint8 episodes."""
    imgs = data["imgs"]
    acts = data["acts"]
    n_ep, ep_len = imgs.shape[0], imgs.shape[1]
    ep_idx = rng.integers(0, n_ep, size=batch_size)
    max_s = ep_len - chunk_len
    starts = rng.integers(0, max_s + 1, size=batch_size)
    bi = np.stack([imgs[e, s : s + chunk_len] for e, s in zip(ep_idx, starts)], axis=0)
    ba = np.stack([acts[e, s : s + chunk_len - 1] for e, s in zip(ep_idx, starts)], axis=0)
    return mx.array(bi.astype(np.float32) / 255.0), mx.array(ba)


def _fit_ridge(X_tr, Y_tr, lam=1e-2):
    X = np.asarray(X_tr, dtype=np.float64)
    Y = np.asarray(Y_tr, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[:, None]
    Xb = np.concatenate([X, np.ones((X.shape[0], 1), dtype=np.float64)], axis=1)
    reg = lam * np.eye(Xb.shape[1], dtype=np.float64)
    reg[-1, -1] = 0.0
    W = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ Y)
    return W[:-1], W[-1]


def _predict_ridge(X, wb):
    W, b = wb
    return np.asarray(X, dtype=np.float64) @ W + b


def _r2_score(y_true, y_pred):
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    ss_res = np.sum((yt - yp) ** 2)
    ss_tot = np.sum((yt - yt.mean(axis=0, keepdims=True)) ** 2) + 1e-12
    return float(1.0 - ss_res / ss_tot)


def _fit_ridge_cv(X_cal, Y_cal, lams=(1e-2, 1e-1, 1.0, 10.0, 100.0)):
    """Select ridge lambda on a 75/25 split of calibration frames, then refit on all cal frames."""
    X = np.asarray(X_cal, dtype=np.float64)
    Y = np.asarray(Y_cal, dtype=np.float64)
    n = X.shape[0]
    split = max(int(0.75 * n), 2)
    if n - split < 4:
        return _fit_ridge(X, Y, lam=1.0)
    best_lam, best_r2 = 1.0, -1e18
    for lam in lams:
        wb = _fit_ridge(X[:split], Y[:split], lam=lam)
        r2 = _r2_score(Y[split:], _predict_ridge(X[split:], wb))
        if r2 > best_r2:
            best_r2, best_lam = r2, lam
    return _fit_ridge(X, Y, lam=best_lam)


def _fit_linear_clf(X_tr, y_tr, n_classes=2, lam=1.0):
    Y = np.eye(n_classes, dtype=np.float64)[np.asarray(y_tr, dtype=np.int64)]
    return _fit_ridge_cv(X_tr, Y)


def _acc_clf(X, y_true, wb):
    pred = np.argmax(_predict_ridge(X, wb), axis=-1)
    return float(np.mean(pred == np.asarray(y_true, dtype=np.int64)))


def _encode_all_episodes(encode_fn, imgs_u8, batch_ep=16):
    """Run encode_fn over (E, T, H, W, 3) uint8 in chunks -> numpy (E, T, D)."""
    outs = []
    for i in range(0, imgs_u8.shape[0], batch_ep):
        x = mx.array(imgs_u8[i : i + batch_ep].astype(np.float32) / 255.0)
        z = encode_fn(x)
        mx.eval(z)
        outs.append(np.asarray(z))
    return np.concatenate(outs, axis=0)


# ============================================================ CEM Goal-Reaching Planners


def _cem_plan_step(rollout_score_fn, act_lim, horizon=5, n_samples=64, n_elites=12, n_iters=3, rng=None):
    """Receding-horizon Cross-Entropy Method (CEM) — exact LeWorldModel planning protocol!

    Returns the best action sequence (horizon, 2) so the caller can execute an
    action chunk of length replan_every before replanning (exact LeWM MPC style).
    """
    mu = np.zeros((horizon, 2), dtype=np.float32)
    sd = np.full((horizon, 2), act_lim * 0.65, dtype=np.float32)
    best_seq = mu.copy()
    best_sc = -1e18
    for _ in range(n_iters):
        cand = mu[None, :, :] + sd[None, :, :] * rng.normal(size=(n_samples, horizon, 2)).astype(np.float32)
        cand = np.clip(cand, -act_lim, act_lim)
        scores = np.asarray(rollout_score_fn(mx.array(cand)), dtype=np.float64)
        top_idx = np.argsort(scores)[-n_elites:]
        if scores[top_idx[-1]] > best_sc:
            best_sc = float(scores[top_idx[-1]])
            best_seq = cand[top_idx[-1]].copy()
        elites = cand[top_idx]
        mu = elites.mean(axis=0).astype(np.float32)
        sd = np.maximum(elites.std(axis=0).astype(np.float32), act_lim * 0.12)
    return best_seq


def _eval_two_room_cem(env, arm_type, model, te_data, n_tasks=20, max_steps=24, horizon=5, replan_every=2, seed=0):
    """Zero-shot receding-horizon CEM navigation to a raw noisy 64x64 goal photo."""
    rng = np.random.default_rng(seed + 777)
    imgs_te, acts_te, pos_te = te_data["imgs"], te_data["acts"], te_data["pos"]
    n_ep, ep_len = imgs_te.shape[0], imgs_te.shape[1]

    ref_e = None
    if arm_type == "fiber" and model.use_sphere:
        ref_sub = mx.array(imgs_te[: min(12, n_ep), ::2].astype(np.float32) / 255.0)
        ref_e = model.encode(ref_sub)
        mx.eval(ref_e)

    succ = 0
    final_dists = []
    for task in range(n_tasks):
        ep = task % n_ep
        t0 = 6
        tg = min(t0 + 14, ep_len - 1)
        pos = pos_te[ep, t0].copy()
        goal_pos = pos_te[ep, tg].copy()
        goal_img = mx.array(imgs_te[ep, tg : tg + 1].astype(np.float32) / 255.0)

        hist_imgs = list(imgs_te[ep, : t0 + 1])
        hist_acts = list(acts_te[ep, :t0])

        if arm_type in ("lewm", "recon"):
            z_goal = model.encode(goal_img)[0]
            mx.eval(z_goal)
        else:
            e_goal = model.encode(goal_img)
            mx.eval(e_goal)
            r_goal = None
            if model.use_sphere:
                lr_g = model.log_density_ratios(e_goal[None, :, :], ref_e=ref_e)[0, 0]
                r_goal = mx.exp(lr_g - mx.max(lr_g))
                mx.eval(r_goal)

        if arm_type == "fiber":
            h_i = mx.array(np.stack(hist_imgs, axis=0)[None].astype(np.float32) / 255.0)
            h_a = mx.array(np.stack(hist_acts, axis=0)[None].astype(np.float32))
            _, _, _, b_seq, z_seq = model.forward_filter(h_i, h_a, ref_e=ref_e, return_states=True)
            b_cur, z_cur = b_seq[:, -1, :], z_seq[:, -1, :]
            mx.eval(b_cur, z_cur)

        reached = False
        step = 0
        while step < max_steps:
            if float(np.linalg.norm(pos - goal_pos)) < 0.45:
                reached = True
                break

            if arm_type == "lewm":
                ctx = min(len(hist_imgs), 6)
                hi_mx = mx.array(np.stack(hist_imgs[-ctx:], axis=0)[None].astype(np.float32) / 255.0)
                ha_mx = mx.array(np.stack(hist_acts[-(ctx - 1):], axis=0)[None].astype(np.float32))
                zh_mx = model.encode(hi_mx)
                mx.eval(zh_mx)

                def score_fn(cand_a):
                    M = cand_a.shape[0]
                    zh_b = mx.broadcast_to(zh_mx, (M,) + zh_mx.shape[1:])
                    ha_b = mx.broadcast_to(ha_mx, (M,) + ha_mx.shape[1:])
                    zr = model.imagine_from_latents(zh_b, ha_b, cand_a, ctx_len=ctx)
                    d2 = mx.mean((zr - z_goal[None, None, :]) ** 2, axis=-1)
                    sc = -(0.25 * mx.mean(d2, axis=-1) + 0.75 * d2[:, -1])
                    mx.eval(sc)
                    return sc

            elif arm_type == "recon":
                ctx = min(len(hist_imgs), 8)
                hi_mx = mx.array(np.stack(hist_imgs[-ctx:], axis=0)[None].astype(np.float32) / 255.0)
                ha_mx = mx.array(np.stack(hist_acts[-(ctx - 1):], axis=0)[None].astype(np.float32))
                e_h = model.encode(hi_mx)
                h_all = model.gru(mx.concatenate([e_h[:, :-1, :], model.act_proj(ha_mx)], axis=-1))
                h0_mx, e0_mx = h_all[:, -1, :], e_h[:, -1, :]
                mx.eval(h0_mx, e0_mx)

                def score_fn(cand_a):
                    M = cand_a.shape[0]
                    h0_b = mx.broadcast_to(h0_mx, (M, h0_mx.shape[-1]))
                    e0_b = mx.broadcast_to(e0_mx, (M, e0_mx.shape[-1]))
                    er = model.imagine_from_state(h0_b, e0_b, cand_a)
                    cos = mx.sum(er * z_goal[None, None, :], axis=-1)
                    sc = 0.25 * mx.mean(cos, axis=-1) + 0.75 * cos[:, -1]
                    mx.eval(sc)
                    return sc

            else:
                def score_fn(cand_a):
                    M = cand_a.shape[0]
                    b0 = mx.broadcast_to(b_cur, (M, b_cur.shape[-1]))
                    z0 = mx.broadcast_to(z_cur, (M, z_cur.shape[-1]))
                    br, _, er = model.imagine_k_steps(b0, z0, cand_a)
                    s_fib = model._fixed_kappa * mx.sum(er * e_goal[None, :, :], axis=-1)
                    if model.use_sphere:
                        s_sph = mx.log(mx.maximum(mx.sum(br * r_goal[None, None, :], axis=-1), 1e-12))
                        tot = 0.5 * s_sph + 0.5 * s_fib
                    else:
                        tot = s_fib
                    sc = 0.25 * mx.mean(tot, axis=-1) + 0.75 * tot[:, -1]
                    mx.eval(sc)
                    return sc

            act_seq = _cem_plan_step(score_fn, env.act_lim, horizon=horizon, n_samples=64, n_elites=12, n_iters=3, rng=rng)
            for k_exec in range(min(replan_every, max_steps - step)):
                act = act_seq[k_exec]
                pos = env.step_pos(pos, act)
                dist_v = rng.uniform(-1.0, 1.0, size=4).astype(np.float32)
                lg = float(rng.uniform(0.86, 1.14))
                lt = rng.uniform(-0.06, 0.06, size=3).astype(np.float32)
                nxt_img = env.render_frame(pos, dist_v, lg, lt, rng=rng)
                hist_imgs.append(nxt_img)
                hist_acts.append(act)
                step += 1

                if arm_type == "fiber":
                    a_mx = mx.array(act[None, None, :])
                    img_mx = mx.array(nxt_img[None, None].astype(np.float32) / 255.0)
                    e_nxt, y_nxt = model.encode_both(img_mx)
                    z_pred = model._fiber_predict(z_cur, b_cur, a_mx[:, 0, :])
                    if model.use_sphere:
                        T_step = model.action_transitions(a_mx)[:, 0, :, :]
                        b_pred = mx.matmul(b_cur[:, None, :], T_step)[:, 0, :]
                        b_pred = b_pred / mx.maximum(mx.sum(b_pred, axis=-1, keepdims=True), 1e-12)
                        lr = model.log_density_ratios(e_nxt, ref_e=ref_e)[:, 0, :]
                        rt = mx.exp(lr - mx.max(lr, axis=-1, keepdims=True))
                        un = b_pred * rt
                        b_cur = un / mx.maximum(mx.sum(un, axis=-1, keepdims=True), 1e-12)
                        p_obs = rt / mx.maximum(mx.sum(rt, axis=-1, keepdims=True), 1e-12)
                        inv_ls = 1.0 / max(math.log(float(model.n_states)), 1.0)
                        h_obs = (-mx.sum(p_obs * mx.log(mx.maximum(p_obs, 1e-12)), axis=-1, keepdims=True)) * inv_ls
                        bp = nn.silu(model.b_proj(b_cur))
                    else:
                        h_obs = mx.zeros((1, 1), dtype=mx.float32)
                        bp = mx.zeros((1, 16), dtype=mx.float32)
                    g = mx.sigmoid(model.gate_fc2(nn.silu(model.gate_fc1(
                        mx.concatenate([z_pred, y_nxt[:, 0, :], bp, h_obs], axis=-1)
                    ))))
                    z_cur = (1.0 - g) * z_pred + g * y_nxt[:, 0, :]
                    mx.eval(b_cur, z_cur)

                if float(np.linalg.norm(pos - goal_pos)) < 0.45:
                    reached = True
                    break
            if reached:
                break

        d_fin = float(np.linalg.norm(pos - goal_pos))
        if d_fin < 0.45:
            reached = True
        succ += int(reached)
        final_dists.append(d_fin)

    return 100.0 * succ / max(n_tasks, 1), float(np.mean(final_dists))


def _eval_pusht_cem(env, arm_type, model, te_data, n_tasks=20, max_steps=20, horizon=5, replan_every=2, seed=0):
    """Zero-shot receding-horizon CEM Push-T goal reaching from a raw 64x64 goal photo."""
    rng = np.random.default_rng(seed + 888)
    imgs_te, acts_te, st_te = te_data["imgs"], te_data["acts"], te_data["states"]
    n_ep, ep_len = imgs_te.shape[0], imgs_te.shape[1]

    valid_tasks = []
    for ep in range(n_ep):
        for t0 in (4, 8, 12):
            tg = min(t0 + 10, ep_len - 1)
            d_blk = float(np.linalg.norm(st_te[ep, tg, 2:4] - st_te[ep, t0, 2:4]))
            d_rot = abs(math.atan2(math.sin(st_te[ep, tg, 4] - st_te[ep, t0, 4]),
                                   math.cos(st_te[ep, tg, 4] - st_te[ep, t0, 4])))
            if d_blk > 0.04 or d_rot > 0.18:
                valid_tasks.append((ep, t0, tg))
    if not valid_tasks:
        valid_tasks = [(ep % n_ep, 4, min(14, ep_len - 1)) for ep in range(n_tasks)]

    ref_e = None
    if arm_type == "fiber" and model.use_sphere:
        ref_sub = mx.array(imgs_te[: min(12, n_ep), ::2].astype(np.float32) / 255.0)
        ref_e = model.encode(ref_sub)
        mx.eval(ref_e)

    succ = 0
    final_blk_errs = []
    for k in range(n_tasks):
        ep, t0, tg = valid_tasks[k % len(valid_tasks)]
        st = st_te[ep, t0].copy()
        goal_st = st_te[ep, tg].copy()
        goal_img = mx.array(imgs_te[ep, tg : tg + 1].astype(np.float32) / 255.0)

        hist_imgs = list(imgs_te[ep, : t0 + 1])
        hist_acts = list(acts_te[ep, :t0])

        if arm_type in ("lewm", "recon"):
            z_goal = model.encode(goal_img)[0]
            mx.eval(z_goal)
        else:
            e_goal = model.encode(goal_img)
            mx.eval(e_goal)
            r_goal = None
            if model.use_sphere:
                lr_g = model.log_density_ratios(e_goal[None, :, :], ref_e=ref_e)[0, 0]
                r_goal = mx.exp(lr_g - mx.max(lr_g))
                mx.eval(r_goal)

        if arm_type == "fiber":
            h_i = mx.array(np.stack(hist_imgs, axis=0)[None].astype(np.float32) / 255.0)
            h_a = mx.array(np.stack(hist_acts, axis=0)[None].astype(np.float32))
            _, _, _, b_seq, z_seq = model.forward_filter(h_i, h_a, ref_e=ref_e, return_states=True)
            b_cur, z_cur = b_seq[:, -1, :], z_seq[:, -1, :]
            mx.eval(b_cur, z_cur)

        def blk_err(s_cur):
            dp = float(np.linalg.norm(s_cur[2:4] - goal_st[2:4]))
            da = abs(math.atan2(math.sin(s_cur[4] - goal_st[4]), math.cos(s_cur[4] - goal_st[4])))
            return dp, da

        reached = False
        step = 0
        while step < max_steps:
            dp, da = blk_err(st)
            if dp < 0.065 and da < 0.35:
                reached = True
                break

            if arm_type == "lewm":
                ctx = min(len(hist_imgs), 6)
                hi_mx = mx.array(np.stack(hist_imgs[-ctx:], axis=0)[None].astype(np.float32) / 255.0)
                ha_mx = mx.array(np.stack(hist_acts[-(ctx - 1):], axis=0)[None].astype(np.float32))
                zh_mx = model.encode(hi_mx)
                mx.eval(zh_mx)

                def score_fn(cand_a):
                    M = cand_a.shape[0]
                    zh_b = mx.broadcast_to(zh_mx, (M,) + zh_mx.shape[1:])
                    ha_b = mx.broadcast_to(ha_mx, (M,) + ha_mx.shape[1:])
                    zr = model.imagine_from_latents(zh_b, ha_b, cand_a, ctx_len=ctx)
                    d2 = mx.mean((zr - z_goal[None, None, :]) ** 2, axis=-1)
                    sc = -(0.25 * mx.mean(d2, axis=-1) + 0.75 * d2[:, -1])
                    mx.eval(sc)
                    return sc

            elif arm_type == "recon":
                ctx = min(len(hist_imgs), 8)
                hi_mx = mx.array(np.stack(hist_imgs[-ctx:], axis=0)[None].astype(np.float32) / 255.0)
                ha_mx = mx.array(np.stack(hist_acts[-(ctx - 1):], axis=0)[None].astype(np.float32))
                e_h = model.encode(hi_mx)
                h_all = model.gru(mx.concatenate([e_h[:, :-1, :], model.act_proj(ha_mx)], axis=-1))
                h0_mx, e0_mx = h_all[:, -1, :], e_h[:, -1, :]
                mx.eval(h0_mx, e0_mx)

                def score_fn(cand_a):
                    M = cand_a.shape[0]
                    h0_b = mx.broadcast_to(h0_mx, (M, h0_mx.shape[-1]))
                    e0_b = mx.broadcast_to(e0_mx, (M, e0_mx.shape[-1]))
                    er = model.imagine_from_state(h0_b, e0_b, cand_a)
                    cos = mx.sum(er * z_goal[None, None, :], axis=-1)
                    sc = 0.25 * mx.mean(cos, axis=-1) + 0.75 * cos[:, -1]
                    mx.eval(sc)
                    return sc

            else:
                def score_fn(cand_a):
                    M = cand_a.shape[0]
                    b0 = mx.broadcast_to(b_cur, (M, b_cur.shape[-1]))
                    z0 = mx.broadcast_to(z_cur, (M, z_cur.shape[-1]))
                    br, _, er = model.imagine_k_steps(b0, z0, cand_a)
                    s_fib = model._fixed_kappa * mx.sum(er * e_goal[None, :, :], axis=-1)
                    if model.use_sphere:
                        s_sph = mx.log(mx.maximum(mx.sum(br * r_goal[None, None, :], axis=-1), 1e-12))
                        tot = 0.35 * s_sph + 0.65 * s_fib
                    else:
                        tot = s_fib
                    sc = 0.25 * mx.mean(tot, axis=-1) + 0.75 * tot[:, -1]
                    mx.eval(sc)
                    return sc

            act_seq = _cem_plan_step(score_fn, env.act_lim, horizon=horizon, n_samples=64, n_elites=12, n_iters=3, rng=rng)
            for k_exec in range(min(replan_every, max_steps - step)):
                act = act_seq[k_exec]
                st = env.step_state(st, act)
                nxt_img = env.render_frame(st, rng=rng)
                hist_imgs.append(nxt_img)
                hist_acts.append(act)
                step += 1

                if arm_type == "fiber":
                    a_mx = mx.array(act[None, None, :])
                    img_mx = mx.array(nxt_img[None, None].astype(np.float32) / 255.0)
                    e_nxt, y_nxt = model.encode_both(img_mx)
                    z_pred = model._fiber_predict(z_cur, b_cur, a_mx[:, 0, :])
                    if model.use_sphere:
                        T_step = model.action_transitions(a_mx)[:, 0, :, :]
                        b_pred = mx.matmul(b_cur[:, None, :], T_step)[:, 0, :]
                        b_pred = b_pred / mx.maximum(mx.sum(b_pred, axis=-1, keepdims=True), 1e-12)
                        lr = model.log_density_ratios(e_nxt, ref_e=ref_e)[:, 0, :]
                        rt = mx.exp(lr - mx.max(lr, axis=-1, keepdims=True))
                        un = b_pred * rt
                        b_cur = un / mx.maximum(mx.sum(un, axis=-1, keepdims=True), 1e-12)
                        p_obs = rt / mx.maximum(mx.sum(rt, axis=-1, keepdims=True), 1e-12)
                        inv_ls = 1.0 / max(math.log(float(model.n_states)), 1.0)
                        h_obs = (-mx.sum(p_obs * mx.log(mx.maximum(p_obs, 1e-12)), axis=-1, keepdims=True)) * inv_ls
                        bp = nn.silu(model.b_proj(b_cur))
                    else:
                        h_obs = mx.zeros((1, 1), dtype=mx.float32)
                        bp = mx.zeros((1, 16), dtype=mx.float32)
                    g = mx.sigmoid(model.gate_fc2(nn.silu(model.gate_fc1(
                        mx.concatenate([z_pred, y_nxt[:, 0, :], bp, h_obs], axis=-1)
                    ))))
                    z_cur = (1.0 - g) * z_pred + g * y_nxt[:, 0, :]
                    mx.eval(b_cur, z_cur)

                dp, da = blk_err(st)
                if dp < 0.065 and da < 0.35:
                    reached = True
                    break
            if reached:
                break

        dp, da = blk_err(st)
        if dp < 0.065 and da < 0.35:
            reached = True
        succ += int(reached)
        final_blk_errs.append(dp)

    return 100.0 * succ / max(n_tasks, 1), float(np.mean(final_blk_errs))


# ============================================================ Arm Trainers & Evaluators


def _extract_filter_and_imagination(arm_type, model, data, ctx_len=6, im_k=10):
    """Extract per-frame filtered state features, imagination base features, encoder latents, and k=1..10 rolls."""
    imgs_u8, acts = data["imgs"], data["acts"]
    n_ep, ep_len = imgs_u8.shape[0], imgs_u8.shape[1]

    # 1. Filtered latent sequence across all episodes
    filt_list, im_base_list, enc_list = [], [], []
    ref_e = None
    if arm_type == "fiber" and model.use_sphere:
        ref_sub = mx.array(imgs_u8[: min(16, n_ep), ::2].astype(np.float32) / 255.0)
        ref_e = model.encode(ref_sub)
        mx.eval(ref_e)

    b_all, z_all = [], []
    for i in range(0, n_ep, 16):
        im_b = mx.array(imgs_u8[i : i + 16].astype(np.float32) / 255.0)
        ac_b = mx.array(acts[i : i + 16])
        if arm_type == "lewm":
            _, _, _, z_c, _, h_seq = model.forward_sequence(im_b, ac_b, return_hidden=True)
            # Give LeWM its FULL causal Transformer history hidden state for filtering probes
            # (128-D = [z_c, h_causal]), while imagination probes use z_c -> z_rolls (exact LeWM).
            h_pad = mx.concatenate([mx.zeros((h_seq.shape[0], 1, h_seq.shape[-1]), dtype=h_seq.dtype), h_seq], axis=1)
            f_full = mx.concatenate([z_c, h_pad], axis=-1)
            mx.eval(z_c, f_full)
            filt_list.append(np.asarray(f_full))
            im_base_list.append(np.asarray(z_c))
            enc_list.append(np.asarray(z_c))
        elif arm_type == "recon":
            _, e_c, h_seq, _ = model.forward_sequence(im_b, ac_b)
            h_full = mx.concatenate([mx.zeros((h_seq.shape[0], 1, h_seq.shape[-1]), dtype=h_seq.dtype), h_seq], axis=1)
            mx.eval(e_c, h_full)
            filt_list.append(np.asarray(h_full))
            im_base_list.append(np.asarray(h_full))
            enc_list.append(np.asarray(e_c))
        else:
            _, _, e_c, b_seq, z_seq = model.forward_filter(im_b, ac_b, ref_e=ref_e, return_states=True)
            feat = mx.concatenate([b_seq, z_seq], axis=-1) if model.use_sphere else z_seq
            mx.eval(e_c, b_seq, z_seq, feat)
            filt_list.append(np.asarray(feat))
            im_base_list.append(np.asarray(feat))
            enc_list.append(np.asarray(e_c))
            b_all.append(b_seq)
            z_all.append(z_seq)

    filt_feats = np.concatenate(filt_list, axis=0)      # (E, T, D_filt)
    im_base_feats = np.concatenate(im_base_list, axis=0) # (E, T, D_im)
    encs = np.concatenate(enc_list, axis=0)              # (E, T, D_enc)

    # 2. Open-loop k=1..im_k imagination from t0 = ctx_len..ep_len-im_k-1 (stride 4)
    im_starts = list(range(ctx_len, ep_len - im_k, 4))
    im_feats = []
    im_targets_idx = []
    for t0 in im_starts:
        im_h = mx.array(imgs_u8[:, t0 - ctx_len + 1 : t0 + 1].astype(np.float32) / 255.0)
        ac_h = mx.array(acts[:, t0 - ctx_len + 1 : t0])
        ac_f = mx.array(acts[:, t0 : t0 + im_k])
        if arm_type == "lewm":
            zr = model.imagine_k_steps(im_h, ac_h, ac_f, ctx_len=ctx_len)
            mx.eval(zr)
            im_feats.append(np.asarray(zr))  # (E, im_k, D)
        elif arm_type == "recon":
            _, hr = model.imagine_k_steps(im_h, ac_h, ac_f, return_hidden=True)
            mx.eval(hr)
            im_feats.append(np.asarray(hr))
        else:
            b_cat = mx.concatenate(b_all, axis=0)[:, t0, :]
            z_cat = mx.concatenate(z_all, axis=0)[:, t0, :]
            br, zr, _ = model.imagine_k_steps(b_cat, z_cat, ac_f)
            rf = mx.concatenate([br, zr], axis=-1) if model.use_sphere else zr
            mx.eval(rf)
            im_feats.append(np.asarray(rf))
        im_targets_idx.append(t0)

    im_feats_arr = np.stack(im_feats, axis=0)

    active_states = 0
    if arm_type == "fiber" and model.use_sphere:
        b_np = np.asarray(mx.concatenate(b_all, axis=0))
        usage = b_np.mean(axis=(0, 1))
        active_states = int(np.sum(usage > 0.002))

    return filt_feats, im_base_feats, encs, im_feats_arr, im_targets_idx, active_states


def _evaluate_arm(env_name, env, arm_type, model, cal_data, te_data, n_tasks, seed):
    """Evaluate all representation, imagination, and CEM planning metrics."""
    f_cal, ib_cal, e_cal, _, _, _ = _extract_filter_and_imagination(arm_type, model, cal_data)
    f_te, ib_te, e_te, im_f_te, im_t0s, active_states = _extract_filter_and_imagination(arm_type, model, te_data)

    F_cal = f_cal[:, 2:, :].reshape(-1, f_cal.shape[-1])
    F_te = f_te[:, 2:, :].reshape(-1, f_te.shape[-1])
    IB_cal = ib_cal[:, 2:, :].reshape(-1, ib_cal.shape[-1])
    E_cal = e_cal[:, 2:, :].reshape(-1, e_cal.shape[-1])
    E_te = e_te[:, 2:, :].reshape(-1, e_te.shape[-1])

    # Nuisance leakage R^2 (on encoder latents), plus isolated ambient lighting R^2
    nuis_cal = cal_data["nuis"][:, 2:, :].reshape(-1, 8)
    nuis_te = te_data["nuis"][:, 2:, :].reshape(-1, 8)
    if float(np.std(nuis_te)) > 1e-6:
        wb_n = _fit_ridge_cv(E_cal, nuis_cal)
        nuis_r2 = max(0.0, _r2_score(nuis_te, _predict_ridge(E_te, wb_n)))
        wb_l = _fit_ridge_cv(E_cal, nuis_cal[:, 4:])
        light_r2 = max(0.0, _r2_score(nuis_te[:, 4:], _predict_ridge(E_te, wb_l)))
    else:
        nuis_r2, light_r2 = 0.0, 0.0

    if env_name == "two_room":
        Y_cal = cal_data["pos"][:, 2:, :].reshape(-1, 2)
        Y_te = te_data["pos"][:, 2:, :].reshape(-1, 2)
        wb_pos = _fit_ridge_cv(F_cal, Y_cal)
        wb_im = _fit_ridge_cv(IB_cal, Y_cal)
        pred_pos = _predict_ridge(F_te, wb_pos)
        pos_r2 = 100.0 * _r2_score(Y_te, pred_pos)
        pos_err = float(np.mean(np.linalg.norm(pred_pos - Y_te, axis=-1)))

        int_mask = env.is_aliased_interior(Y_te)
        if np.sum(int_mask) > 20:
            int_r2 = 100.0 * _r2_score(Y_te[int_mask], pred_pos[int_mask])
            int_err = float(np.mean(np.linalg.norm(pred_pos[int_mask] - Y_te[int_mask], axis=-1)))
            room_cal = (Y_cal[:, 0] >= env.wall_x).astype(np.int64)
            room_te = (Y_te[int_mask, 0] >= env.wall_x).astype(np.int64)
            wb_rm = _fit_linear_clf(F_cal, room_cal, n_classes=2)
            room_acc = 100.0 * _acc_clf(F_te[int_mask], room_te, wb_rm)
        else:
            int_r2, int_err, room_acc = pos_r2, pos_err, 50.0

        im_r2 = {}
        for k in (1, 5, 10):
            X_k = im_f_te[:, :, k - 1, :].reshape(-1, im_f_te.shape[-1])
            Y_k = np.stack([te_data["pos"][:, t0 + k, :] for t0 in im_t0s], axis=0).reshape(-1, 2)
            im_r2[k] = 100.0 * _r2_score(Y_k, _predict_ridge(X_k, wb_im))

        plan_pct, plan_err = _eval_two_room_cem(env, arm_type, model, te_data, n_tasks=n_tasks, seed=seed)
        return {
            "PosR2": pos_r2,
            "PosErr": pos_err,
            "IntR2": int_r2,
            "IntErr": int_err,
            "RoomAcc": room_acc,
            "NuisR2": nuis_r2,
            "LightR2": light_r2,
            "Im@1": im_r2[1],
            "Im@5": im_r2[5],
            "Im@10": im_r2[10],
            "Plan%": plan_pct,
            "PlanErr": plan_err,
            "States": active_states,
        }

    else:  # pusht
        Y_cal = cal_data["vec6"][:, 2:, :].reshape(-1, 6)
        Y_te = te_data["vec6"][:, 2:, :].reshape(-1, 6)
        wb_v6 = _fit_ridge_cv(F_cal, Y_cal)
        wb_im = _fit_ridge_cv(IB_cal, Y_cal)
        pred_v6 = _predict_ridge(F_te, wb_v6)

        push_r2 = 100.0 * _r2_score(Y_te[:, 0:2], pred_v6[:, 0:2])
        blk_pos_r2 = 100.0 * _r2_score(Y_te[:, 2:4], pred_v6[:, 2:4])
        blk_err = float(np.mean(np.linalg.norm(pred_v6[:, 2:4] - Y_te[:, 2:4], axis=-1)))
        blk_rot_r2 = 100.0 * _r2_score(Y_te[:, 4:6], pred_v6[:, 4:6])

        im_all, im_blk = {}, {}
        for k in (1, 5, 10):
            X_k = im_f_te[:, :, k - 1, :].reshape(-1, im_f_te.shape[-1])
            Y_k = np.stack([te_data["vec6"][:, t0 + k, :] for t0 in im_t0s], axis=0).reshape(-1, 6)
            P_k = _predict_ridge(X_k, wb_im)
            im_all[k] = 100.0 * _r2_score(Y_k, P_k)
            im_blk[k] = 100.0 * _r2_score(Y_k[:, 2:6], P_k[:, 2:6])

        plan_pct, plan_err = _eval_pusht_cem(env, arm_type, model, te_data, n_tasks=n_tasks, seed=seed)
        return {
            "PushR2": push_r2,
            "BlkPosR2": blk_pos_r2,
            "BlkErr": blk_err,
            "BlkRotR2": blk_rot_r2,
            "NuisR2": nuis_r2,
            "Im@1": im_all[1],
            "Im@5": im_all[5],
            "Im@10": im_all[10],
            "BlkIm@10": im_blk[10],
            "Plan%": plan_pct,
            "PlanErr": plan_err,
            "States": active_states,
        }


def _eval_random_plan(env_name, env, te_data, n_tasks=20, seed=0):
    """Uniform random action chance baseline for CEM planning evaluation."""
    rng = np.random.default_rng(seed + 999)
    n_ep, ep_len = te_data["imgs"].shape[0], te_data["imgs"].shape[1]
    succ, errs = 0, []
    if env_name == "two_room":
        pos_te = te_data["pos"]
        for task in range(n_tasks):
            ep = task % n_ep
            t0, tg = 6, min(20, ep_len - 1)
            pos, goal_pos = pos_te[ep, t0].copy(), pos_te[ep, tg].copy()
            reached = False
            for _ in range(24):
                if float(np.linalg.norm(pos - goal_pos)) < 0.45:
                    reached = True
                    break
                pos = env.step_pos(pos, rng.uniform(-env.act_lim, env.act_lim, size=2))
            d_fin = float(np.linalg.norm(pos - goal_pos))
            succ += int(reached or d_fin < 0.45)
            errs.append(d_fin)
    else:
        st_te = te_data["states"]
        valid = []
        for ep in range(n_ep):
            for t0 in (4, 8, 12):
                tg = min(t0 + 10, ep_len - 1)
                d_blk = float(np.linalg.norm(st_te[ep, tg, 2:4] - st_te[ep, t0, 2:4]))
                d_rot = abs(math.atan2(math.sin(st_te[ep, tg, 4] - st_te[ep, t0, 4]),
                                       math.cos(st_te[ep, tg, 4] - st_te[ep, t0, 4])))
                if d_blk > 0.04 or d_rot > 0.18:
                    valid.append((ep, t0, tg))
        if not valid:
            valid = [(ep % n_ep, 4, min(14, ep_len - 1)) for ep in range(n_tasks)]
        for k in range(n_tasks):
            ep, t0, tg = valid[k % len(valid)]
            st, goal_st = st_te[ep, t0].copy(), st_te[ep, tg].copy()
            reached = False
            for _ in range(20):
                dp = float(np.linalg.norm(st[2:4] - goal_st[2:4]))
                da = abs(math.atan2(math.sin(st[4] - goal_st[4]), math.cos(st[4] - goal_st[4])))
                if dp < 0.065 and da < 0.35:
                    reached = True
                    break
                st = env.step_state(st, rng.uniform(-env.act_lim, env.act_lim, size=2))
            dp = float(np.linalg.norm(st[2:4] - goal_st[2:4]))
            da = abs(math.atan2(math.sin(st[4] - goal_st[4]), math.cos(st[4] - goal_st[4])))
            succ += int(reached or (dp < 0.065 and da < 0.35))
            errs.append(dp)
    return 100.0 * succ / max(n_tasks, 1), float(np.mean(errs))


def run_pixel_recon(env_name, env, tr, cal, te, steps=1500, batch_size=20, chunk_len=20, n_tasks=20, seed=0):
    mx.random.seed(seed)
    rng = np.random.default_rng(seed + 101)
    model = VisualContPixelReconGRU(img_size=env.img_size, in_channels=3, emb_dim=24, hidden_dim=96, act_dim=2)
    opt = optim.Adam(learning_rate=1.5e-3)

    def loss_fn(m, bi, ba):
        loss, _, _, _ = m.forward_sequence(bi, ba)
        return loss

    val_and_grad = nn.value_and_grad(model, loss_fn)
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        bi, ba = _sample_chunks(tr, batch_size, chunk_len, rng)
        loss, grads = val_and_grad(model, bi, ba)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state, loss)
        if step % max(steps // 4, 1) == 0 or step == steps:
            print(f"    step {step:4d}/{steps}: mse={float(loss.item()):.4f} ({time.perf_counter()-t0:.1f}s)")
    dt = time.perf_counter() - t0
    res = _evaluate_arm(env_name, env, "recon", model, cal, te, n_tasks=n_tasks, seed=seed)
    res["Time"] = dt
    return res


def run_lewm(
    env_name, env, tr, cal, te, tc_window=0, sigreg_lambda=0.09,
    steps=1500, batch_size=20, chunk_len=20, n_tasks=20, use_coord_conv=False, seed=0,
):
    mx.random.seed(seed)
    rng = np.random.default_rng(seed + (202 if tc_window == 0 else 303))
    ep_len = int(te["imgs"].shape[1])
    model = LeWorldModel(
        img_size=env.img_size,
        in_channels=3,
        latent_dim=64,
        act_dim=2,
        n_layers=2,
        n_heads=4,
        enc_hidden=128,
        sigreg_lambda=sigreg_lambda,
        num_slices=256,
        tc_window=tc_window,
        max_len=max(ep_len + 2, chunk_len + 4, 36),
        use_coord_conv=use_coord_conv,
    )
    model.train()
    # Plain Adam (no weight decay pushing z -> 0 saddle point!) + BatchNorm projector.
    opt = optim.Adam(learning_rate=1.5e-3)

    def loss_fn(m, bi, ba):
        tot, mse, reg, _, _ = m.forward_sequence(bi, ba)
        return tot, (mse, reg)

    val_and_grad = nn.value_and_grad(model, loss_fn)
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        bi, ba = _sample_chunks(tr, batch_size, chunk_len, rng)
        (tot, (mse, reg)), grads = val_and_grad(model, bi, ba)
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state, tot, mse, reg)
        if step % max(steps // 4, 1) == 0 or step == steps:
            print(
                f"    step {step:4d}/{steps}: tot={float(tot.item()):.4f} "
                f"mse={float(mse.item()):.4f} sigreg={float(reg.item()):.3f} ({time.perf_counter()-t0:.1f}s)"
            )
    dt = time.perf_counter() - t0
    # Switch BatchNorm to running-stats eval mode before probing & single-frame CEM goal encoding!
    model.eval()
    res = _evaluate_arm(env_name, env, "lewm", model, cal, te, n_tasks=n_tasks, seed=seed)
    res["Time"] = dt
    return res


def run_fiber(
    env_name, env, tr, cal, te, use_sphere=True, causal_enc=False, rollout_steps=6,
    steps=1500, batch_size=20, chunk_len=20, n_tasks=20, use_coord_conv=False, seed=0,
):
    mx.random.seed(seed)
    rng = np.random.default_rng(seed + (606 if causal_enc else (505 if use_sphere else 404)))
    model = FiberSBJEPA(
        img_size=env.img_size,
        in_channels=3,
        emb_dim=24,
        fiber_dim=32,
        act_dim=2,
        n_states=64,
        n_basis=12,
        kappa=8.0,
        tau=2.5,
        enc_hidden=128,
        fiber_decay=0.99,
        fiber_bound=3.0,
        fiber_step_scale=0.25,
        init_identity=True,
        use_sphere=use_sphere,
        causal_enc=causal_enc,
        use_coord_conv=use_coord_conv,
        seed=seed,
    )
    opt_enc = optim.Adam(learning_rate=1.8e-3)
    opt_trans = optim.Adam(learning_rate=3e-2)

    warm_roll = max(int(0.20 * steps), 1)
    warm_ent = max(int(0.40 * steps), 1)
    warm_idm = max(int(0.05 * steps), 30)
    ent_target = 0.015 if use_sphere else 0.0
    align_w = 0.25
    idm_w = 0.60 if causal_enc else 0.0
    ac_w = 1.0 if causal_enc else 0.0
    ac4_w = 0.75 if causal_enc else 0.0

    def loss_fn(m, bi, ba, r_steps, cur_ent_w, cur_idm_w, cur_a_p):
        pred_loss, ent_usage, _ = m.forward_filter(
            bi, ba, rollout_steps=r_steps, align_weight=align_w,
            idm_weight=cur_idm_w, ac_weight=ac_w, ac4_weight=ac4_w, passive_enc_scale=cur_a_p,
        )
        return pred_loss + cur_ent_w * ent_usage, (pred_loss, ent_usage, m._last_sphere_pmi, m._last_idm_loss)

    val_and_grad = nn.value_and_grad(model, loss_fn)
    t0 = time.perf_counter()
    ema_sph_pmi = 0.0
    ema_idm = 2.0
    model.train()
    for step in range(1, steps + 1):
        bi, ba = _sample_chunks(tr, batch_size, chunk_len, rng)
        cur_roll = 0 if step <= warm_roll else rollout_steps
        # ALWAYS gate entropic consolidation on TRUE sphere PMI >= 1.5 bits (prevents 1-state collapse on Push-T!).
        if (not use_sphere) or step <= warm_ent or ema_sph_pmi < 1.5:
            cur_ent_w = 0.0
        else:
            frac = min(1.0, float(step - warm_ent) / max(float(steps - warm_ent) * 0.5, 1.0))
            cur_ent_w = ent_target * frac

        cur_idm_w = (idm_w * min(1.0, float(step) / float(warm_idm))) if causal_enc else 0.0
        # Self-regulating passive_enc_scale driven jointly by (ema_idm, ema_sph_pmi):
        # Keeps passive signal high during warmup and until sphere PMI wakes up, while letting >8:1 causal CMI dominate after.
        if not causal_enc:
            cur_a_p = 1.0
        else:
            z_gate = max(-10.0, min(10.0, 4.0 * (ema_idm - 1.15)))
            a_from_idm = 0.28 + 0.52 / (1.0 + math.exp(-z_gate))
            if ema_sph_pmi < 0.50:
                cur_a_p = max(a_from_idm, 0.80)
            elif ema_sph_pmi < 1.25:
                blend = (1.25 - ema_sph_pmi) / 0.75
                cur_a_p = max(a_from_idm, 0.28 + 0.52 * blend)
            else:
                cur_a_p = a_from_idm
            if step <= int(0.25 * steps):
                cur_a_p = max(cur_a_p, 0.50)

        (_, (pred_loss, ent_u, sph_pmi, idm_val)), grads = val_and_grad(
            model, bi, ba, cur_roll, cur_ent_w, cur_idm_w, cur_a_p,
        )

        g_trans = {"basis_param": grads["basis_param"]}
        g_enc = {k: v for k, v in grads.items() if k != "basis_param"}
        p_trans = {"basis_param": model.basis_param}
        p_enc = {k: v for k, v in model.trainable_parameters().items() if k != "basis_param"}
        opt_enc.update(p_enc, g_enc)
        if use_sphere:
            opt_trans.update(p_trans, g_trans)
        model.update(p_enc)
        if use_sphere:
            model.update(p_trans)
            model.project_params()
        if causal_enc:
            mx.eval(model.parameters(), opt_enc.state, opt_trans.state, pred_loss, ent_u, sph_pmi, idm_val, model._enc_mean)
        else:
            mx.eval(model.parameters(), opt_enc.state, opt_trans.state, pred_loss, ent_u, sph_pmi, idm_val)
        sph_bits = float(sph_pmi.item())
        idm_f = float(idm_val.item())
        ema_sph_pmi = 0.9 * ema_sph_pmi + 0.1 * sph_bits if step > 1 else sph_bits
        ema_idm = 0.92 * ema_idm + 0.08 * idm_f if step > 1 else idm_f
        if step % max(steps // 4, 1) == 0 or step == steps:
            pmi_bits = -float(pred_loss.item()) / math.log(2.0)
            tag = (
                f"loss={float(pred_loss.item()):.3f} sph_pmi={sph_bits:.2f} idm={idm_f:.2f} a_p={cur_a_p:.2f}"
                if causal_enc
                else f"pmi={pmi_bits:.3f} bits"
            )
            print(
                f"    step {step:4d}/{steps}: {tag} H={float(ent_u.item()):.2f} "
                f"(roll={cur_roll}, ent_w={cur_ent_w:.3f}, {time.perf_counter()-t0:.1f}s)"
            )
    dt = time.perf_counter() - t0
    model.eval()
    res = _evaluate_arm(env_name, env, "fiber", model, cal, te, n_tasks=n_tasks, seed=seed)
    res["Time"] = dt
    return res


# ============================================================ Plotting & Driver


def _save_sample_frames(env_name, te_data, out_dir):
    fig, axes = plt.subplots(2, 6, figsize=(12, 4.2))
    imgs = te_data["imgs"]
    for row in range(2):
        ep = min(row, imgs.shape[0] - 1)
        ts = np.linspace(0, imgs.shape[1] - 1, 6, dtype=int)
        for col, t in enumerate(ts):
            ax = axes[row, col]
            ax.imshow(imgs[ep, t])
            ax.set_title(f"ep{ep} t={t}", fontsize=8)
            ax.axis("off")
    title = "Two-Room 64x64 Egocentric RGB (Aliased Interiors + Distractors)" if env_name == "two_room" else "Push-T 64x64 Clean Rigid-Body RGB Contact Sequence"
    fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / f"{env_name}_sample_frames.png", dpi=150)
    plt.close(fig)


def _save_showdown_plot(env_name, results, out_dir, rand_plan=None):
    arms = list(results.keys())
    colors = ["#8e6c8a", "#d65f5f", "#ee854a", "#6acc64", "#1f77b4", "#17becf"][: len(arms)]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
    x = np.arange(len(arms))

    if env_name == "two_room":
        w = 0.36
        axes[0].bar(x - w / 2, [max(0.0, results[a]["IntR2"]) for a in arms], w, label="Aliased IntR2 (%)", color=colors)
        axes[0].bar(x + w / 2, [results[a]["RoomAcc"] for a in arms], w, label="Aliased RoomAcc (%)", color=colors, alpha=0.55, hatch="//")
        axes[0].set_title("Aliased Interior Memory\n(zero walls visible)", fontsize=10, fontweight="bold")
        axes[0].set_ylim(0, 108)
        axes[0].legend(fontsize=8)

        w3 = 0.25
        for idx, (k, col_k) in enumerate([(1, "#4c72b0"), (5, "#dd8452"), (10, "#55a868")]):
            axes[1].bar(x + (idx - 1) * w3, [max(0.0, results[a][f"Im@{k}"]) for a in arms], w3, label=f"k={k}", color=col_k)
        axes[1].set_title("Open-Loop Imagination R2 (%)\n(across doorway & rooms)", fontsize=10, fontweight="bold")
        axes[1].set_ylim(0, 108)
        axes[1].legend(fontsize=8)

        bars = axes[2].bar(x, [results[a]["Plan%"] for a in arms], color=colors)
        for b in bars:
            axes[2].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.0f}%", ha="center", fontsize=8)
        if rand_plan is not None:
            axes[2].axhline(rand_plan, color="gray", linestyle="--", linewidth=1.2, label=f"Random ({rand_plan:.0f}%)")
            axes[2].legend(fontsize=8)
        axes[2].set_title("Zero-Shot CEM Goal Planning\n(from noisy 64x64 goal photo)", fontsize=10, fontweight="bold")
        axes[2].set_ylim(0, 108)
    else:
        w = 0.36
        axes[0].bar(x - w / 2, [max(0.0, results[a]["BlkPosR2"]) for a in arms], w, label="T-Block Pos R2", color=colors)
        axes[0].bar(x + w / 2, [max(0.0, results[a]["BlkRotR2"]) for a in arms], w, label="T-Block Rot R2", color=colors, alpha=0.55, hatch="//")
        axes[0].set_title("64x64 Push-T State Probing\n(T-Block Position & Rotation)", fontsize=10, fontweight="bold")
        axes[0].set_ylim(0, 108)
        axes[0].legend(fontsize=8)

        w3 = 0.25
        for idx, (lbl, key, col_k) in enumerate([("All k=1", "Im@1", "#4c72b0"), ("All k=10", "Im@10", "#55a868"), ("T-Blk k=10", "BlkIm@10", "#c44e52")]):
            axes[1].bar(x + (idx - 1) * w3, [max(0.0, results[a][key]) for a in arms], w3, label=lbl, color=col_k)
        axes[1].set_title("Open-Loop Contact Imagination\n(10-step push rollout R2 %)", fontsize=10, fontweight="bold")
        axes[1].set_ylim(0, 108)
        axes[1].legend(fontsize=8)

        bars = axes[2].bar(x, [results[a]["Plan%"] for a in arms], color=colors)
        for b in bars:
            axes[2].text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.0f}%", ha="center", fontsize=8)
        if rand_plan is not None:
            axes[2].axhline(rand_plan, color="gray", linestyle="--", linewidth=1.2, label=f"Random ({rand_plan:.0f}%)")
            axes[2].legend(fontsize=8)
        axes[2].set_title("Zero-Shot CEM Push-T Control\n(from 64x64 goal photo)", fontsize=10, fontweight="bold")
        axes[2].set_ylim(0, 108)

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(arms, rotation=22, ha="right", fontsize=8.5)
        ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / f"{env_name}_lewm_showdown.png", dpi=150)
    plt.close(fig)


def run_env_showdown(env_name, args):
    out_dir = Path(args.out) / env_name
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 116}")
    if env_name == "two_room":
        env = TwoRoom64Env(img_size=64, seed=args.seed)
        tr = env.collect_episodes(args.n_tr_ep, args.ep_len, seed=args.seed * 100 + 1)
        cal = env.collect_episodes(args.n_cal_ep, args.ep_len, seed=args.seed * 100 + 2)
        te = env.collect_episodes(args.n_te_ep, args.ep_len, seed=args.seed * 100 + 3)
        int_frac = 100.0 * float(np.mean(env.is_aliased_interior(te["pos"])))
        print(f"ENV: Two-Room 64x64x3 RGB (aliased interior={int_frac:.1f}% of frames, distractors+lighting, seed={args.seed})")
    else:
        env = PushT64Env(img_size=64, distractors=args.pusht_distractors, seed=args.seed)
        tr = env.collect_episodes(args.n_tr_ep, args.ep_len, seed=args.seed * 100 + 11)
        cal = env.collect_episodes(args.n_cal_ep, args.ep_len, seed=args.seed * 100 + 12)
        te = env.collect_episodes(args.n_te_ep, args.ep_len, seed=args.seed * 100 + 13)
        mode_str = "NOISY (+distractors)" if args.pusht_distractors else "100% CLEAN (LeWM home turf)"
        print(f"ENV: Push-T 64x64x3 RGB ({mode_str}, contact_rate={100*tr['contact_rate']:.1f}%, seed={args.seed})")
    rand_pct, rand_err = _eval_random_plan(env_name, env, te, n_tasks=args.eval_tasks, seed=args.seed)
    print(f"  Data: tr={args.n_tr_ep}x{args.ep_len}, cal={args.n_cal_ep}x{args.ep_len}, te={args.n_te_ep}x{args.ep_len} | steps={args.steps}, B={args.batch_size}, L={args.chunk_len} | CoordConv={'ON' if args.coord_conv else 'OFF'}")
    print(f"  Random Policy chance floor: Plan%={rand_pct:.1f}%, PlanErr={rand_err:.3f}")
    print("=" * 116)

    _save_sample_frames(env_name, te, fig_dir)
    results = {}

    if not args.fiber_only:
        if not args.skip_recon:
            print("\n[1/6] Training Pixel-Recon GRU (64x64 Conv2d + GRU + ConvTranspose2d)...")
            results["Pixel-Recon GRU"] = run_pixel_recon(
                env_name, env, tr, cal, te, steps=args.steps, batch_size=args.batch_size,
                chunk_len=args.chunk_len, n_tasks=args.eval_tasks, seed=args.seed,
            )

        print("\n[2/6] Training LeWM (SIGReg, Maes/LeCun/Balestriero 2026: BatchNorm + Causal AdaLN + SIGReg)...")
        results["LeWM (SIGReg)"] = run_lewm(
            env_name, env, tr, cal, te, tc_window=0, sigreg_lambda=args.sigreg_lambda,
            use_coord_conv=args.coord_conv,
            steps=args.steps, batch_size=args.batch_size, chunk_len=args.chunk_len,
            n_tasks=args.eval_tasks, seed=args.seed,
        )

        print("\n[3/6] Training TC-LeWM (Temporally Centered SIGReg, Liu et al. Aug 2026: BatchNorm + TC-SIGReg)...")
        results["TC-LeWM (TC-SIGReg)"] = run_lewm(
            env_name, env, tr, cal, te, tc_window=4, sigreg_lambda=args.sigreg_lambda,
            use_coord_conv=args.coord_conv,
            steps=args.steps, batch_size=args.batch_size, chunk_len=args.chunk_len,
            n_tasks=args.eval_tasks, seed=args.seed,
        )

    print("\n[4/6] Training Fiber (no-sphere ablation: sg_dyn align + g=0 rollout, NO sphere/H_obs)...")
    results["Fiber (no-sphere)"] = run_fiber(
        env_name, env, tr, cal, te, use_sphere=False, causal_enc=False, rollout_steps=args.rollout_steps,
        use_coord_conv=args.coord_conv,
        steps=args.steps, batch_size=args.batch_size, chunk_len=args.chunk_len,
        n_tasks=args.eval_tasks, seed=args.seed,
    )

    print("\n[5/6] Training Unified Fiber SB-JEPA (sg_dyn align + Delta^63 x R^32 + H_obs Kalman + g=0 rollout)...")
    results["Fiber SB-JEPA"] = run_fiber(
        env_name, env, tr, cal, te, use_sphere=True, causal_enc=False, rollout_steps=args.rollout_steps,
        use_coord_conv=args.coord_conv,
        steps=args.steps, batch_size=args.batch_size, chunk_len=args.chunk_len,
        n_tasks=args.eval_tasks, seed=args.seed,
    )

    print("\n[6/6] Training Causal Fiber SB-JEPA (Self-Regulating Causal-Decoupled + IDM(1+4) + AC-CMI)...")
    results["Causal Fiber SB-JEPA"] = run_fiber(
        env_name, env, tr, cal, te, use_sphere=True, causal_enc=True, rollout_steps=args.rollout_steps,
        use_coord_conv=args.coord_conv,
        steps=args.steps, batch_size=args.batch_size, chunk_len=args.chunk_len,
        n_tasks=args.eval_tasks, seed=args.seed,
    )

    print("\n" + "=" * 132)
    if env_name == "two_room":
        hdr = f"{'Arm':<20} | {'PosR2':>6} | {'IntR2':>6} | {'Room%':>6} | {'NuisR2':>6} | {'LgtR2':>5} | {'Im@1':>6} | {'Im@5':>6} | {'Im@10':>6} | {'Plan%':>6} | {'PErr':>5} | {'St':>3} | {'Time':>5}"
        print(hdr)
        print("-" * len(hdr))
        print(f"{'Random Policy':<20} | {'--':>6} | {'--':>6} | {'50.0%':>6} | {'--':>6} | {'--':>5} | {'--':>6} | {'--':>6} | {'--':>6} | {rand_pct:5.1f}% | {rand_err:5.2f} | {'--':>3} | {'--':>5}")
        for name, r in results.items():
            print(
                f"{name:<20} | {r['PosR2']:5.1f}% | {r['IntR2']:5.1f}% | {r['RoomAcc']:5.1f}% | "
                f"{r['NuisR2']:6.3f} | {r.get('LightR2', 0.0):5.3f} | {r['Im@1']:5.1f}% | {r['Im@5']:5.1f}% | {r['Im@10']:5.1f}% | "
                f"{r['Plan%']:5.1f}% | {r['PlanErr']:5.2f} | {r['States']:3d} | {r['Time']:4.1f}s"
            )
    else:
        hdr = f"{'Arm':<20} | {'PushR2':>6} | {'BlkPos':>6} | {'BlkRot':>6} | {'NuisR2':>6} | {'Im@1':>6} | {'Im@5':>6} | {'Im@10':>6} | {'BlkI10':>6} | {'Plan%':>6} | {'BErr':>5} | {'St':>3} | {'Time':>5}"
        print(hdr)
        print("-" * len(hdr))
        print(f"{'Random Policy':<20} | {'--':>6} | {'--':>6} | {'--':>6} | {'--':>6} | {'--':>6} | {'--':>6} | {'--':>6} | {'--':>6} | {rand_pct:5.1f}% | {rand_err:5.3f} | {'--':>3} | {'--':>5}")
        for name, r in results.items():
            print(
                f"{name:<20} | {r['PushR2']:5.1f}% | {r['BlkPosR2']:5.1f}% | {r['BlkRotR2']:5.1f}% | "
                f"{r['NuisR2']:6.3f} | {r['Im@1']:5.1f}% | {r['Im@5']:5.1f}% | {r['Im@10']:5.1f}% | "
                f"{r['BlkIm@10']:5.1f}% | {r['Plan%']:5.1f}% | {r['PlanErr']:5.3f} | {r['States']:3d} | {r['Time']:4.1f}s"
            )
    print("=" * 132)

    _save_showdown_plot(env_name, results, fig_dir, rand_plan=rand_pct)
    payload = {
        "env": env_name,
        "seed": args.seed,
        "random_policy": {"Plan%": rand_pct, "PlanErr": rand_err},
        "args": vars(args),
        "results": results,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved summary & figures to {out_dir}/")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", choices=["two_room", "pusht", "both"], default="both")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--chunk-len", type=int, default=20)
    ap.add_argument("--rollout-steps", type=int, default=6)
    ap.add_argument("--sigreg-lambda", type=float, default=0.09)
    ap.add_argument("--n-tr-ep", type=int, default=220)
    ap.add_argument("--n-cal-ep", type=int, default=48)
    ap.add_argument("--n-te-ep", type=int, default=48)
    ap.add_argument("--ep-len", type=int, default=32)
    ap.add_argument("--eval-tasks", type=int, default=20)
    ap.add_argument("--pusht-distractors", action="store_true")
    ap.add_argument("--coord-conv", action="store_true", help="Enable CoordConv + 8-keypoint spatial soft-argmax for LeWM and Fiber encoders")
    ap.add_argument("--skip-recon", action="store_true")
    ap.add_argument("--fiber-only", action="store_true")
    ap.add_argument("--out", type=str, default="results/lewm-64x64-v3-s0")
    args = ap.parse_args()

    envs = ["two_room", "pusht"] if args.env == "both" else [args.env]
    for e in envs:
        run_env_showdown(e, args)


if __name__ == "__main__":
    main()
