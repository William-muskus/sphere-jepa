"""Sphere-INTACT on Official CleanJepa Grid9 ("World Model's First Exam", L0-L5).

Evaluates our unified Sphere-INTACT architecture (ViT-Tiny + ARPredictor + SIGReg + SADL +
CausalMultimodalActor M=4 with FP32 mixture_nll + Cosine LR + Post-Hoc LP2 Causal Subspace +
Radius-2 Fisher-Rao Sphere Bellman Geodesics + Fiber Quasimetric + Self-Gated Platonic Refiner +
Crown v9.6.3 Contact Trust-Region) across all six Grid9 diagnostic worlds:

    L0 Empty       plain movement (global coordinate geometry)
    L1 Maze        two full-height walls / S-maze (non-Euclidean Bellman geodesics)
    L2 Distractor  L1 S-maze + per-cell RGB flicker [-45, 45] + drifting 2x2 red square (LP2!)
    L3 Push        sparse block-pushing contact (M=4 actor + Crown v9.6.3 trust-region)
    L4 Stochastic  50% clockwise slip (closed-loop receding-horizon MPC)
    L5 Wind        hidden episode-level wind (closed-loop receding-horizon MPC)

Protocol parity with ``HappyFox001/CleanJepa`` (``recipes/eval_plan.py``):
  - Uses ``cleanjepa.worlds.Grid9PlanningWorld`` directly when ``cleanjepa`` is installed,
    with a bit-exact pure-PyTorch fallback for standalone testing.
  - Exact ``WORLD_DEFAULTS["grid9"]``: ``num_eval=50``, ``walk=12``, ``min_dist=4`` (``L3=2``),
    ``horizon=8``, ``budget=25``, ``receding_horizon=1``, ``seed=0``, dynamics ``seed+1``.
  - Official Hugging Face datasets: ``CleanJepa/grid9-l0-empty/grid_l0.h5`` .. ``l5-wind/grid_l5.h5``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import deque
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .fiber_quasimetric import FiberQuasimetricHead
from .platonic_refiner import RolloutSelfRefiner
from .sphere_fiber_lewm import SIGRegTorch
from .sphere_planner import FisherRaoSpherePlanner, SphereBellmanObjective
from .swm_sphere_intact import (
    CausalMultimodalActor,
    DemandSupplySADLLoss,
    _select_device,
)

# =============================================================================
# 1. Published CleanJepa Grid9 Reference Scores (from HappyFox001/CleanJepa)
# =============================================================================

GRID9_LEVELS: tuple[str, ...] = ("l0", "l1", "l2", "l3", "l4", "l5")

GRID9_HF_FILES: dict[str, tuple[str, str]] = {
    "l0": ("CleanJepa/grid9-l0-empty", "grid_l0.h5"),
    "l1": ("CleanJepa/grid9-l1-maze", "grid_l1.h5"),
    "l2": ("CleanJepa/grid9-l2-distractor", "grid_l2.h5"),
    "l3": ("CleanJepa/grid9-l3-push", "grid_l3.h5"),
    "l4": ("CleanJepa/grid9-l4-stochastic", "grid_l4.h5"),
    "l5": ("CleanJepa/grid9-l5-wind", "grid_l5.h5"),
}

CLEANJEPA_PUBLISHED_REFS: dict[str, dict[str, float]] = {
    "DINO-WM (frozen DINOv2)": {"l0": 88.0, "l1": 70.0, "l2": 62.0, "l3": 20.0, "l4": 76.0, "l5": 80.0},
    "INTACT (CEM)":            {"l0": 34.0, "l1": 72.0, "l2": 24.0, "l3": 56.0, "l4": 78.0, "l5": 60.0},
    "LeWM":                    {"l0": 32.0, "l1": 64.0, "l2": 34.0, "l3": 24.0, "l4": 76.0, "l5": 66.0},
    "Token WM":                {"l0": 84.0, "l1": 52.0, "l2": 16.0, "l3":  6.0, "l4": 78.0, "l5": 50.0},
    "LpWM":                    {"l0": 22.0, "l1": 50.0, "l2": 26.0, "l3": 26.0, "l4": 86.0, "l5": 68.0},
    "VICReg WM":               {"l0": 42.0, "l1": 50.0, "l2": 24.0, "l3": 20.0, "l4": 64.0, "l5": 60.0},
    "INTACT (direct)":         {"l0": 30.0, "l1": 36.0, "l2":  2.0, "l3":  8.0, "l4": 86.0, "l5": 100.0},
    "SADL":                    {"l0": 38.0, "l1": 48.0, "l2": 24.0, "l3": 18.0, "l4": 52.0, "l5": 62.0},
    "Random":                  {"l0": 20.0, "l1": 16.0, "l2": 16.0, "l3":  8.0, "l4":  6.0, "l5": 34.0},
}


# =============================================================================
# 2. Exact Pure-PyTorch Grid9 Mirror (Used only when `cleanjepa` not installed)
# =============================================================================

_GRID = 9
_CELL = 8
_IMG_SIZE = _GRID * _CELL  # 72
_ACTIONS = torch.tensor([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]], dtype=torch.long)
_CLOCKWISE = torch.tensor([0, 4, 3, 1, 2], dtype=torch.long)
_BG, _GRID_LINE = 235, 210
_WALL_RGB = (45, 52, 64)
_AGENT_RGB = (38, 110, 235)
_BLOCK_RGB = (46, 175, 92)
_DISTRACTOR_RGB = (230, 75, 55)


def _grid9_walls(level: str) -> torch.Tensor:
    w = torch.zeros(_GRID, _GRID, dtype=torch.bool)
    if level in ("l1", "l2"):
        w[:, 3] = True
        w[1, 3] = False
        w[:, 5] = True
        w[7, 5] = False
    return w


def _grid9_circle() -> torch.Tensor:
    c = torch.arange(_CELL, dtype=torch.float32) - (_CELL - 1) / 2.0
    yy, xx = torch.meshgrid(c, c, indexing="ij")
    return (yy * yy + xx * xx) <= (3.2 * 3.2)


def _grid9_to_discrete(action: torch.Tensor, deadzone: float = 0.25) -> torch.Tensor:
    dr, dc = action[..., 0], action[..., 1]
    rows = torch.where(dr < 0, 1, 2)
    cols = torch.where(dc < 0, 3, 4)
    move = torch.where(dr.abs() >= dc.abs(), rows, cols)
    return torch.where(torch.maximum(dr.abs(), dc.abs()) < deadzone, 0, move).long()


class _FallbackGrid9World:
    """Bit-faithful pure-PyTorch mirror of ``cleanjepa.worlds.grid9.Grid9World``."""

    def __init__(
        self,
        level: str,
        batch_size: int,
        gen: torch.Generator,
        slip_prob: float = 0.5,
        wind_prob: float = 0.3,
    ):
        self.level = level
        self.batch_size = int(batch_size)
        self.gen = gen
        self.slip_prob = float(slip_prob)
        self.wind_prob = float(wind_prob)
        self.walls = _grid9_walls(level)
        self.free_cells = torch.nonzero(~self.walls, as_tuple=False)  # (N_free, 2)
        self.inner_cells = torch.nonzero(
            (~self.walls)
            & (torch.arange(_GRID)[:, None] > 0)
            & (torch.arange(_GRID)[:, None] < _GRID - 1)
            & (torch.arange(_GRID)[None, :] > 0)
            & (torch.arange(_GRID)[None, :] < _GRID - 1),
            as_tuple=False,
        )
        self.agent = torch.zeros((batch_size, 2), dtype=torch.long)
        self.block = torch.zeros((batch_size, 2), dtype=torch.long)
        self.wind = torch.ones((batch_size,), dtype=torch.long)
        self.slow = torch.zeros((batch_size, 2), dtype=torch.float32)
        self.vel = torch.zeros((batch_size, 2), dtype=torch.float32)
        self.flicker = torch.zeros((batch_size, _GRID, _GRID, 3), dtype=torch.long)

    def reset(self) -> "_FallbackGrid9World":
        B = self.batch_size
        idx = torch.randint(0, self.free_cells.size(0), (B,), generator=self.gen)
        self.agent = self.free_cells[idx].clone()
        if self.level == "l3":
            b_idx = torch.randint(0, self.inner_cells.size(0), (B,), generator=self.gen)
            self.block = self.inner_cells[b_idx].clone()
            same = (self.block == self.agent).all(dim=1)
            while same.any():
                nb = int(same.sum().item())
                r_idx = torch.randint(0, self.free_cells.size(0), (nb,), generator=self.gen)
                self.agent[same] = self.free_cells[r_idx]
                same = (self.block == self.agent).all(dim=1)
        if self.level == "l5":
            self.wind = torch.randint(1, 5, (B,), generator=self.gen)
        if self.level == "l2":
            self.slow = torch.rand((B, 2), generator=self.gen) * (_GRID - 2)
            ang = torch.rand((B,), generator=self.gen) * (2.0 * math.pi)
            self.vel = torch.stack([0.22 * ang.sin(), 0.22 * ang.cos()], dim=1)
            self.flicker = torch.randint(-45, 46, (B, _GRID, _GRID, 3), generator=self.gen)
        return self

    def clone(self) -> "_FallbackGrid9World":
        out = _FallbackGrid9World(self.level, self.batch_size, self.gen, self.slip_prob, self.wind_prob)
        for k in ("agent", "block", "wind", "slow", "vel", "flicker"):
            setattr(out, k, getattr(self, k).clone())
        return out

    def assign(self, mask: torch.Tensor, other: "_FallbackGrid9World") -> None:
        for k in ("agent", "block", "wind", "slow", "vel", "flicker"):
            getattr(self, k)[mask] = getattr(other, k)[mask]

    def target(self) -> torch.Tensor:
        return self.block if self.level == "l3" else self.agent

    def _free(self, cell: torch.Tensor) -> torch.Tensor:
        inside = ((cell >= 0) & (cell < _GRID)).all(dim=1)
        r, c = cell[:, 0].clamp(0, _GRID - 1), cell[:, 1].clamp(0, _GRID - 1)
        return inside & ~self.walls[r, c]

    def step(self, action: torch.Tensor, active: torch.Tensor | None = None) -> None:
        B = self.batch_size
        action = action.long().cpu()
        slip = torch.rand(B, generator=self.gen) < self.slip_prob
        gust = torch.rand(B, generator=self.gen) < self.wind_prob
        jitter = 0.12 * torch.randn(B, generator=self.gen)
        flicker = torch.randint(-45, 46, (B, _GRID, _GRID, 3), generator=self.gen)
        before = self.clone()

        if self.level == "l4":
            action = torch.where(slip & (action != 0), _CLOCKWISE[action], action)
        delta = _ACTIONS[action]
        nxt = self.agent + delta
        if self.level == "l3":
            hits = (nxt == self.block).all(dim=1)
            pushed = self.block + delta
            push = hits & self._free(pushed)
            self.block = torch.where(push[:, None], pushed, self.block)
            moves = torch.where(hits, push, self._free(nxt))
        else:
            moves = self._free(nxt)
        self.agent = torch.where(moves[:, None], nxt, self.agent)
        if self.level == "l5":
            blown = self.agent + _ACTIONS[self.wind]
            self.agent = torch.where((gust & self._free(blown))[:, None], blown, self.agent)
        if self.level == "l2":
            cos, sin = jitter.cos(), jitter.sin()
            vel = torch.stack(
                [cos * self.vel[:, 0] - sin * self.vel[:, 1], sin * self.vel[:, 0] + cos * self.vel[:, 1]], dim=1
            )
            slow = self.slow + vel
            out = (slow < 0) | (slow > _GRID - 2)
            self.vel = torch.where(out, -vel, vel)
            self.slow = slow.clamp(0, _GRID - 2)
            self.flicker = flicker
        if active is not None:
            self.assign(~active.cpu(), before)

    def render(self) -> torch.Tensor:
        B = self.batch_size
        img = torch.full((B, _IMG_SIZE, _IMG_SIZE, 3), _BG, dtype=torch.long)
        img[:, ::_CELL] = _GRID_LINE
        img[:, :, ::_CELL] = _GRID_LINE
        if self.level == "l2":
            img = (img + self.flicker.repeat_interleave(_CELL, 1).repeat_interleave(_CELL, 2)).clamp(0, 255)
        wall_px = self.walls.repeat_interleave(_CELL, 0).repeat_interleave(_CELL, 1)
        img[:, wall_px] = torch.tensor(_WALL_RGB)
        px = torch.arange(_IMG_SIZE)
        if self.level == "l2":
            top = (self.slow * _CELL).round().long().clamp(0, _IMG_SIZE - 2 * _CELL)
            rows = (px >= top[:, :1]) & (px < top[:, :1] + 2 * _CELL)
            cols = (px >= top[:, 1:]) & (px < top[:, 1:] + 2 * _CELL)
            img[rows[:, :, None] & cols[:, None, :]] = torch.tensor(_DISTRACTOR_RGB)
        if self.level == "l3":
            top = self.block * _CELL
            rows = (px > top[:, :1]) & (px < top[:, :1] + _CELL - 1)
            cols = (px > top[:, 1:]) & (px < top[:, 1:] + _CELL - 1)
            img[rows[:, :, None] & cols[:, None, :]] = torch.tensor(_BLOCK_RGB)
        dy = px - self.agent[:, :1] * _CELL
        dx = px - self.agent[:, 1:] * _CELL
        inside = ((dy >= 0) & (dy < _CELL))[:, :, None] & ((dx >= 0) & (dx < _CELL))[:, None, :]
        disc = _grid9_circle()[dy.clamp(0, _CELL - 1)[:, :, None], dx.clamp(0, _CELL - 1)[:, None, :]]
        img[inside & disc] = torch.tensor(_AGENT_RGB)
        return img.to(torch.uint8).permute(0, 3, 1, 2).contiguous()


class _FallbackGrid9PlanningWorld:
    """Bit-faithful fallback matching ``cleanjepa.worlds.Grid9PlanningWorld`` interface."""

    def __init__(self, level: str, num_tasks: int, walk: int = 12, min_dist: int | None = None, seed: int = 0):
        self.level = level
        self.num_tasks = int(num_tasks)
        min_dist = (2 if level == "l3" else 4) if min_dist is None else int(min_dist)
        gen = torch.Generator().manual_seed(int(seed))
        start = _FallbackGrid9World(level, num_tasks, gen)
        goal = start.clone()
        todo = torch.ones(num_tasks, dtype=torch.bool)
        for attempt in range(1000):
            drawn = _FallbackGrid9World(level, num_tasks, gen).reset()
            walked = drawn.clone()
            for _ in range(walk):
                walked.step(torch.randint(1, 5, (num_tasks,), generator=gen))
            far = (walked.target() - drawn.target()).abs().sum(dim=1) >= min_dist
            take = todo & (far | (attempt == 999))
            start.assign(take, drawn)
            goal.assign(take, walked)
            todo &= ~take
            if not todo.any():
                break
        self.start = start
        self.goal_cell = goal.target().clone()
        self._goal_frames = goal.render()
        self.dynamics_seed = int(seed) + 1
        self.world = self.start.clone()

    def goal_frames(self) -> torch.Tensor:
        return self._goal_frames

    def reset(self) -> None:
        self.world = self.start.clone()
        self.world.gen = torch.Generator().manual_seed(self.dynamics_seed)

    def render(self) -> torch.Tensor:
        return self.world.render()

    def step(self, action: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        moves = _grid9_to_discrete(action.float().clamp(-1.0, 1.0))
        self.world.step(moves, active=active)
        return _ACTIONS[moves].float()

    def success(self) -> torch.Tensor:
        return (self.world.target() == self.goal_cell).all(dim=1)

    def final_l1(self) -> torch.Tensor:
        return (self.world.target() - self.goal_cell).abs().sum(dim=1).float()


def make_grid9_world(level: str, num_tasks: int = 50, walk: int = 12, min_dist: int | None = None, seed: int = 0) -> tuple[Any, bool]:
    """Build official ``cleanjepa.worlds.Grid9PlanningWorld`` if installed, else exact pure-PyTorch fallback."""
    try:
        from cleanjepa.worlds import Grid9PlanningWorld  # type: ignore

        return Grid9PlanningWorld(level=level, num_tasks=num_tasks, walk=walk, min_dist=min_dist, seed=seed), True
    except Exception:
        return _FallbackGrid9PlanningWorld(level=level, num_tasks=num_tasks, walk=walk, min_dist=min_dist, seed=seed), False


def generate_synthetic_grid9_episodes(
    level: str, n_episodes: int = 120, ep_len: int = 60, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Fast in-memory Grid9 rollout generator (used for unit tests / offline smoke checks)."""
    gen = torch.Generator().manual_seed(int(seed))
    w = _FallbackGrid9World(level, n_episodes, gen).reset()
    frames = np.empty((n_episodes, ep_len, 3, _IMG_SIZE, _IMG_SIZE), dtype=np.uint8)
    actions = np.empty((n_episodes, ep_len, 2), dtype=np.float32)
    for t in range(ep_len):
        frames[:, t] = w.render().numpy()
        mv = torch.randint(0, 5, (n_episodes,), generator=gen)
        actions[:, t] = _ACTIONS[mv].float().numpy()
        w.step(mv)
    return frames, actions


# =============================================================================
# 3. Official CleanJepa HDF5 Dataset Loader (100% Causal prev_action)
# =============================================================================

def download_grid9_h5(level: str, cache_dir: Path) -> Path:
    """Download official ``CleanJepa/grid9-l*`` HDF5 from Hugging Face Hub."""
    repo_id, fname = GRID9_HF_FILES[level]
    cache_dir.mkdir(parents=True, exist_ok=True)
    local = cache_dir / fname
    if local.exists() and local.stat().st_size > 1_000_000:
        return local
    from huggingface_hub import hf_hub_download

    dl = Path(hf_hub_download(repo_id=repo_id, filename=fname, repo_type="dataset", local_dir=str(cache_dir)))
    return dl


def load_grid9_h5_arrays(h5_path: Path, max_episodes: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Load ``(pixels (N, T, 3, H, W) uint8, actions (N, T, 2) float32)`` from a CleanJepa LeWM-layout HDF5."""
    try:
        import hdf5plugin  # noqa: F401
    except Exception:
        pass
    import h5py

    with h5py.File(h5_path, "r") as hf:
        keys = list(hf.keys())
        if "pixels" not in hf or "action" not in hf:
            raise ValueError(f"Expected 'pixels' and 'action' in {h5_path}, got keys={keys}")
        px = hf["pixels"][:]
        ac = hf["action"][:]
        if px.ndim == 4:
            if px.shape[-1] == 3:
                px = np.transpose(px, (0, 3, 1, 2))
            if "episode_idx" in hf or "ep_idx" in hf:
                ep_col = hf["episode_idx" if "episode_idx" in hf else "ep_idx"][:]
                step_col = hf["step_idx"][:] if "step_idx" in hf else np.arange(len(ep_col))
                order = np.lexsort((step_col, ep_col))
                ep_sorted = ep_col[order]
                uniq_eps, first_idx, counts = np.unique(ep_sorted, return_index=True, return_counts=True)
                min_len = int(counts.min())
                n_ep = len(uniq_eps) if max_episodes <= 0 else min(len(uniq_eps), int(max_episodes))
                sel_rows = np.concatenate([order[first_idx[i] : first_idx[i] + min_len] for i in range(n_ep)])
                px = px[sel_rows].reshape(n_ep, min_len, *px.shape[1:])
                ac = ac[sel_rows].reshape(n_ep, min_len, -1)
            elif "ep_len" in hf:
                ep_lens = hf["ep_len"][:]
                L = int(ep_lens[0])
                n_ep = len(ep_lens) if max_episodes <= 0 else min(len(ep_lens), int(max_episodes))
                total = n_ep * L
                px = px[:total].reshape(n_ep, L, *px.shape[1:])
                ac = ac[:total].reshape(n_ep, L, -1)
            else:
                raise ValueError(f"Unsupported 4D HDF5 layout in {h5_path}: keys={keys}, px={px.shape}")
        elif px.ndim == 5:
            if max_episodes > 0:
                px, ac = px[:max_episodes], ac[:max_episodes]
            if px.shape[-1] == 3:
                px = np.transpose(px, (0, 1, 4, 2, 3))
        else:
            raise ValueError(f"Unsupported HDF5 ndim in {h5_path}: keys={keys}, px={px.shape}")
    return np.ascontiguousarray(px, dtype=np.uint8), np.ascontiguousarray(ac, dtype=np.float32)


class Grid9CausalClipDataset(Dataset):
    """Exact causal sliding-window dataset with ``prev_action`` at clip start (zero discarded frames)."""

    def __init__(
        self,
        pixels: np.ndarray,
        actions: np.ndarray,
        window_steps: int = 8,
        act_mean: np.ndarray | None = None,
        act_std: np.ndarray | None = None,
    ):
        assert pixels.ndim == 5 and actions.ndim == 3
        self.pixels = pixels  # (N, T, 3, H, W) uint8
        self.N, self.T = int(pixels.shape[0]), int(pixels.shape[1])
        self.window = int(window_steps)
        assert self.T >= self.window, f"Episode length {self.T} < window {self.window}"
        if act_mean is None or act_std is None:
            flat_a = actions.reshape(-1, actions.shape[-1]).astype(np.float64)
            self.act_mean = flat_a.mean(axis=0).astype(np.float32)
            self.act_std = np.maximum(flat_a.std(axis=0), 1e-4).astype(np.float32)
        else:
            self.act_mean = np.asarray(act_mean, dtype=np.float32)
            self.act_std = np.asarray(act_std, dtype=np.float32)
        self.actions_norm = ((actions - self.act_mean[None, None, :]) / self.act_std[None, None, :]).astype(np.float32)
        self.rest_norm = ((0.0 - self.act_mean) / self.act_std).astype(np.float32)
        self.n_starts = self.T - self.window + 1

    def __len__(self) -> int:
        return self.N * self.n_starts

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ep = idx // self.n_starts
        st = idx % self.n_starts
        px = torch.from_numpy(self.pixels[ep, st : st + self.window])  # (W, 3, H, W) uint8
        act = torch.from_numpy(self.actions_norm[ep, st : st + self.window - 1])  # (W-1, A)
        prev = torch.from_numpy(self.actions_norm[ep, st - 1] if st > 0 else self.rest_norm)  # (A,)
        return px, act, prev


# =============================================================================
# 4. Native 72x72 ViT-Tiny + Causal ARPredictor + Sphere-INTACT World Model
# =============================================================================

def _sincos_2d_pos_embed(grid_h: int, grid_w: int, dim: int) -> torch.Tensor:
    assert dim % 4 == 0
    half = dim // 2
    omega = torch.arange(half // 2, dtype=torch.float32) / float(half // 2)
    omega = 1.0 / (10000.0 ** omega)
    y = torch.arange(grid_h, dtype=torch.float32)
    x = torch.arange(grid_w, dtype=torch.float32)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    out_y = yy.reshape(-1, 1) * omega[None, :]
    out_x = xx.reshape(-1, 1) * omega[None, :]
    return torch.cat([out_y.sin(), out_y.cos(), out_x.sin(), out_x.cos()], dim=-1)  # (H*W, D)


class _ViTBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        hid = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hid), nn.GELU(), nn.Linear(hid, dim))

    def forward(self, x: torch.Tensor, is_causal: bool = False) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(B, T, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        x = x + self.proj(attn.transpose(1, 2).reshape(B, T, D))
        x = x + self.mlp(self.norm2(x))
        return x


class Grid9ViTEncoder(nn.Module):
    """Native 72x72 (patch_size=8 -> 9x9 exact cell grid) ViT-Tiny encoder with 2D sincos embeddings."""

    def __init__(self, img_size: int = 72, patch_size: int = 8, embed_dim: int = 192, depth: int = 6, heads: int = 3):
        super().__init__()
        assert img_size % patch_size == 0
        self.img_size = int(img_size)
        self.patch_size = int(patch_size)
        self.grid = img_size // patch_size
        self.embed_dim = int(embed_dim)
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        pos = torch.cat([torch.zeros(1, embed_dim), _sincos_2d_pos_embed(self.grid, self.grid, embed_dim)], dim=0)
        self.register_buffer("pos_embed", pos.unsqueeze(0), persistent=False)
        self.blocks = nn.ModuleList([_ViTBlock(embed_dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.proj = nn.Sequential(
            nn.Linear(embed_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.SiLU(),
            nn.Linear(1024, embed_dim),
        )

    def forward_with_preproj(self, x_u8_or_f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(..., 3, H, W)`` uint8 or float -> ``(z (..., D), h_preproj (..., D))``."""
        lead = x_u8_or_f.shape[:-3]
        x = x_u8_or_f.reshape(-1, *x_u8_or_f.shape[-3:])
        if x.dtype == torch.uint8:
            x = x.float().div_(255.0)
        if x.shape[-1] != self.img_size or x.shape[-2] != self.img_size:
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        x = (x - 0.5) * 2.0
        tok = self.patch_embed(x).flatten(2).transpose(1, 2)  # (N, P, D)
        cls = self.cls_token.expand(tok.size(0), -1, -1)
        h = torch.cat([cls, tok], dim=1) + self.pos_embed.to(dtype=tok.dtype)
        for blk in self.blocks:
            h = blk(h, is_causal=False)
        h = self.norm(h)
        # Combine CLS + mean patch pool so single-dot L0 Empty spatial info never collapses!
        pooled = 0.5 * h[:, 0] + 0.5 * h[:, 1:].mean(dim=1)
        z = self.proj(pooled)
        return z.reshape(*lead, self.embed_dim), pooled.reshape(*lead, self.embed_dim)

    def forward(self, x_u8_or_f: torch.Tensor) -> torch.Tensor:
        z, _ = self.forward_with_preproj(x_u8_or_f)
        return z


class AdaLNARPredictor(nn.Module):
    """Causal action-conditioned ARPredictor matching LeWM/INTACT (AdaLN-Zero action conditioning)."""

    def __init__(self, latent_dim: int = 192, act_dim: int = 2, depth: int = 6, heads: int = 6, history_size: int = 3):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.act_dim = int(act_dim)
        self.history_size = int(history_size)
        self.act_enc = nn.Sequential(
            nn.Linear(act_dim, latent_dim),
            nn.SiLU(),
            nn.Linear(latent_dim, latent_dim),
        )
        self.time_pos = nn.Parameter(torch.zeros(1, 16, latent_dim))
        nn.init.trunc_normal_(self.time_pos, std=0.02)
        self.blocks = nn.ModuleList([_ViTBlock(latent_dim, heads) for _ in range(depth)])
        self.ada_mods = nn.ModuleList([nn.Linear(latent_dim, latent_dim * 2) for _ in range(depth)])
        for m in self.ada_mods:
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        self.norm = nn.LayerNorm(latent_dim, eps=1e-6)
        self.head = nn.Sequential(
            nn.Linear(latent_dim, 1024),
            nn.SiLU(),
            nn.Linear(1024, latent_dim),
        )

    def encode_action(self, act: torch.Tensor) -> torch.Tensor:
        return self.act_enc(act)

    def forward(self, z_seq: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        """``z_seq: (B, T, D)``, ``act_seq: (B, T, A)`` -> predicted next ``(B, T, D)``."""
        B, T, D = z_seq.shape
        a_emb = self.act_enc(act_seq)
        h = z_seq + a_emb + self.time_pos[:, :T].to(dtype=z_seq.dtype)
        for blk, mod in zip(self.blocks, self.ada_mods):
            scale, shift = mod(a_emb).chunk(2, dim=-1)
            h = blk(h * (1.0 + scale) + shift, is_causal=True)
        return self.head(self.norm(h))


class SphereIntactGrid9(nn.Module):
    """Unified Sphere-INTACT World Model for CleanJepa Grid9 (L0-L5)."""

    def __init__(
        self,
        img_size: int = 72,
        patch_size: int = 8,
        latent_dim: int = 192,
        act_dim: int = 2,
        enc_depth: int = 6,
        enc_heads: int = 3,
        pred_depth: int = 6,
        pred_heads: int = 6,
        history_size: int = 3,
        n_modes: int = 4,
        actor_hidden: int = 512,
        actor_depth: int = 3,
        n_states: int = 96,
        sphere_dim: int = 32,
        k_dyn: int = 32,
        sigreg_proj: int = 256,
        seed: int = 0,
    ):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.act_dim = int(act_dim)
        self.history_size = int(history_size)
        self.n_modes = int(n_modes)
        self.img_size = int(img_size)

        self.encoder = Grid9ViTEncoder(img_size=img_size, patch_size=patch_size, embed_dim=latent_dim, depth=enc_depth, heads=enc_heads)
        self.predictor = AdaLNARPredictor(latent_dim=latent_dim, act_dim=act_dim, depth=pred_depth, heads=pred_heads, history_size=history_size)
        self.actor = CausalMultimodalActor(
            latent_dim=latent_dim,
            act_dim=act_dim,
            act_emb_dim=latent_dim,
            n_modes=n_modes,
            hidden_dim=actor_hidden,
            depth=actor_depth,
            use_prev_action=True,
            input_layernorm=False,
        )
        self.sigreg = SIGRegTorch(num_proj=sigreg_proj)
        self.sadl = DemandSupplySADLLoss(q_min=0.15)
        self.sphere = FisherRaoSpherePlanner(
            latent_dim=latent_dim,
            sphere_dim=sphere_dim,
            act_dim=act_dim,
            n_states=n_states,
            n_basis=16,
            kappa=10.0,
            n_act_grid=25,
            k_dyn=min(k_dyn, latent_dim),
            use_subspace_encoder=True,
            seed=seed,
        )
        self.fiber = FiberQuasimetricHead(
            latent_dim=latent_dim,
            hidden_dim=192,
            sym_dim=32,
            asym_dim=32,
            subspace_dim=min(k_dyn, latent_dim),
            seed=seed,
        )
        self.objective = SphereBellmanObjective(
            self.sphere,
            fiber_qm=self.fiber,
            gamma=0.95,
            n_iters=60,
            local_space="ambient",
        )
        self.rollout_refiner = RolloutSelfRefiner(
            latent_dim=latent_dim,
            horizon=8,
            mode="procrustes_global",
            rank_k=min(16, latent_dim),
            seed=seed,
        )

        self.register_buffer("act_mean", torch.zeros(act_dim))
        self.register_buffer("act_std", torch.ones(act_dim))
        self.register_buffer("geo_trust_buf", torch.tensor([0.0, 0.0, 0.0]))  # (sph, fib, geo)
        self.register_buffer("lp2_active", torch.tensor(False))
        self.register_buffer("lp2_exog_ratio", torch.tensor(0.0))
        self.register_buffer("refiner_active", torch.tensor(False))
        self.register_buffer("rollout_sharpness", torch.tensor(1.0))
        self.register_buffer("val_rollout_cos", torch.tensor(1.0))

    @staticmethod
    def compute_rollout_sharpness(raw_val_cos: float) -> float:
        """Unsupervised held-out rollout sharpness in [0, 1]: gates open-loop geodesic scoring on
        irreducibly stochastic worlds where 8-step deterministic rollouts smear off-manifold."""
        return float(max(0.0, min(1.0, (float(raw_val_cos) - 0.72) / 0.18)))

    def encode(self, px: torch.Tensor) -> torch.Tensor:
        return self.encoder(px)

    def encode_with_preproj(self, px: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encoder.forward_with_preproj(px)

    def rollout(self, z_hist: torch.Tensor, act_hist: torch.Tensor, cand_acts: torch.Tensor) -> torch.Tensor:
        """Autoregressive multi-step rollout: ``z_hist (B, H_ctx, D)``, ``act_hist (B, H_ctx-1, A)``,
        ``cand_acts (B, K, H, A)`` -> ``(B, K, H, D)`` imagined future latents."""
        B, K, H, A = cand_acts.shape
        ctx = self.history_size
        z_buf = z_hist.unsqueeze(1).expand(B, K, -1, -1).reshape(B * K, -1, self.latent_dim)
        if act_hist.size(1) > 0:
            a_buf = act_hist.unsqueeze(1).expand(B, K, -1, -1).reshape(B * K, -1, A)
        else:
            a_buf = cand_acts.new_zeros((B * K, 0, A))
        acts_flat = cand_acts.reshape(B * K, H, A)
        preds = []
        for t in range(H):
            a_step = acts_flat[:, t : t + 1]
            a_in = torch.cat([a_buf, a_step], dim=1)[:, -ctx:]
            z_in = z_buf[:, -ctx:]
            L = min(z_in.size(1), a_in.size(1))
            z_nxt = self.predictor(z_in[:, -L:], a_in[:, -L:])[:, -1:]
            preds.append(z_nxt)
            z_buf = torch.cat([z_buf, z_nxt], dim=1)[:, -ctx:]
            a_buf = torch.cat([a_buf, a_step], dim=1)[:, -(ctx - 1) :] if ctx > 1 else a_buf
        return torch.cat(preds, dim=1).reshape(B, K, H, self.latent_dim)

    @torch.inference_mode()
    def rollout_direct_modes(
        self,
        z_hist: torch.Tensor,
        act_hist: torch.Tensor,
        z_goal: torch.Tensor,
        z_actor_goal: torch.Tensor,
        prev_act: torch.Tensor,
        horizon: int = 8,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Roll out all ``M`` distinct modes of ``CausalMultimodalActor`` in one batched pass.

        Returns ``(mode_acts (B, M, H, A), mode_pred (B, M, H, D), mode_probs (B, M))``.
        """
        B, M = z_hist.size(0), self.n_modes
        ctx = self.history_size
        z_cur = z_hist[:, -1]  # (B, D)
        a_prev_emb = self.predictor.encode_action(prev_act)
        logits0, means0, _ = self.actor(z_cur, z_actor_goal - z_cur, a_prev_emb)  # (B, M, A)
        probs0 = F.softmax(logits0.float(), dim=-1)

        z_buf = z_hist.unsqueeze(1).expand(B, M, -1, -1).reshape(B * M, -1, self.latent_dim)
        a_buf = act_hist.unsqueeze(1).expand(B, M, -1, -1).reshape(B * M, -1, self.act_dim) if act_hist.size(1) > 0 else prev_act.new_zeros((B * M, 0, self.act_dim))
        g_flat = z_actor_goal.unsqueeze(1).expand(B, M, -1).reshape(B * M, self.latent_dim)

        acts_list, preds_list = [], []
        a_step = means0.reshape(B * M, self.act_dim)
        for t in range(horizon):
            if t > 0:
                z_now = z_buf[:, -1]
                lg, ms, _ = self.actor(z_now, g_flat - z_now, self.predictor.encode_action(a_step))
                top_m = lg.argmax(dim=-1)
                a_step = ms[torch.arange(B * M, device=z_now.device), top_m]
            acts_list.append(a_step.unsqueeze(1))
            a_in = torch.cat([a_buf, a_step.unsqueeze(1)], dim=1)[:, -ctx:]
            z_in = z_buf[:, -ctx:]
            L = min(z_in.size(1), a_in.size(1))
            z_nxt = self.predictor(z_in[:, -L:], a_in[:, -L:])[:, -1:]
            preds_list.append(z_nxt)
            z_buf = torch.cat([z_buf, z_nxt], dim=1)[:, -ctx:]
            a_buf = torch.cat([a_buf, a_step.unsqueeze(1)], dim=1)[:, -(ctx - 1) :] if ctx > 1 else a_buf

        return (
            torch.cat(acts_list, dim=1).reshape(B, M, horizon, self.act_dim),
            torch.cat(preds_list, dim=1).reshape(B, M, horizon, self.latent_dim),
            probs0,
        )

    def causal_distance(self, z_pred: torch.Tensor, z_goal: torch.Tensor, use_lp2: bool = True) -> torch.Tensor:
        """Squared distance in LP2 causal subspace (when exogenous noise detected) or raw latent space."""
        if use_lp2 and bool(self.lp2_active.item()) and bool(self.sphere.subspace.fitted.item()):
            sp = self.sphere.subspace.project(z_pred.float())
            sg = self.sphere.subspace.project(z_goal.float())
            return (sp - sg).square().mean(dim=-1)
        return (z_pred.float() - z_goal.float()).square().mean(dim=-1)

    def s2_cost(
        self,
        z_pred: torch.Tensor,
        z_goal: torch.Tensor,
        *,
        z_hist: torch.Tensor | None = None,
        cand_acts: torch.Tensor | None = None,
        time_eps: float = 0.005,
        unc_beta: float = 0.25,
    ) -> torch.Tensor:
        """Risk-averse Bellman first-hitting stopping-time objective via ``SphereBellmanObjective``.

        Computes ``min_{t in 1..H} (d_S2(z_t, z_goal) + (time_eps + unc_beta * (1 - val_cos)) * scale * t)``:
          - On sharp/deterministic worlds (``val_cos ~ 0.97-0.99``, L0/L1/L3), ``(1 - val_cos) ~ 0``
            keeps long multi-step detours (e.g., orbiting behind a block) 100% unconstrained while
            eliminating Zeno backwards oscillation.
          - On stochastic/noisy worlds (``val_cos ~ 0.43-0.68``, L2/L4/L5), ``(1 - val_cos)`` is
            the exact spherical rollout-error variance, preventing hard ``min_t`` from cherry-picking
            blurred late-horizon hallucinations over sharp early steps.
        """
        B = z_pred.shape[0]
        zp_f = z_pred.float()
        zg_f = z_goal.float()
        if z_hist is not None:
            z_seq = torch.cat(
                [z_hist.float().unsqueeze(1).expand(B, zp_f.size(1), -1, -1), zp_f],
                dim=2,
            )
        else:
            z_seq = zp_f
        info: dict[str, Any] = {
            "predicted_emb": z_seq,
            "goal_emb": zg_f.unsqueeze(1),
        }
        if cand_acts is not None:
            info["action_candidates"] = cand_acts.float()
        val_cos = max(0.0, min(1.0, float(self.val_rollout_cos.item())))
        eff_time_eps = float(time_eps) + float(unc_beta) * (1.0 - val_cos)
        return self.objective.first_hitting_cost(info, time_eps=eff_time_eps)


# =============================================================================
# 5. Stage-1 Training (Unified cos10 Recipe) & Stage-2 Post-Hoc System-2 Fit
# =============================================================================

def train_grid9_stage1(
    model: SphereIntactGrid9,
    pixels: np.ndarray,
    actions: np.ndarray,
    *,
    epochs: int = 10,
    batch_size: int = 128,
    lr: float = 5e-4,
    warmup_steps: int = 200,
    sigreg_weight: float = 0.02,
    sadl_weight: float = 1.0,
    phys_weight: float = 0.10,
    goal_weight: float = 0.05,
    window_steps: int = 8,
    use_amp: bool = True,
    num_workers: int = 2,
    device: torch.device | str = "cuda",
    seed: int = 0,
) -> dict[str, Any]:
    """Train unified Sphere-INTACT Stage 1 on Grid9 with Cosine LR + FP32 mixture_nll."""
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    dev = torch.device(device)
    model.to(dev)

    ds = Grid9CausalClipDataset(pixels, actions, window_steps=window_steps)
    model.act_mean.copy_(torch.from_numpy(ds.act_mean).to(dev))
    model.act_std.copy_(torch.from_numpy(ds.act_std).to(dev))

    eff_workers = int(num_workers) if dev.type == "cuda" else 0
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=eff_workers,
        pin_memory=(dev.type == "cuda"),
    )
    total_steps = max(1, epochs * len(loader))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    min_lr = lr * 0.05
    amp_on = bool(use_amp and dev.type == "cuda")

    def _lr_at(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return lr * float(step + 1) / float(warmup_steps)
        prog = min(1.0, max(0.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
        return min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))

    t0 = time.perf_counter()
    gstep = 0
    last_stats: dict[str, float] = {}
    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = ep_pred = ep_phys = ep_goal = ep_sadl = 0.0
        n_b = 0
        for px, act, prev_a in loader:
            cur_lr = _lr_at(gstep)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            px = px.to(dev, non_blocking=True)        # (B, W, 3, H, W)
            act = act.to(dev, non_blocking=True)      # (B, W-1, A)
            prev_a = prev_a.to(dev, non_blocking=True)  # (B, A)
            B, W = px.shape[:2]

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=amp_on):
                z, h_pre = model.encode_with_preproj(px)  # (B, W, D)
                ctx = model.history_size
                z_preds = []
                for t in range(W - 1):
                    lo = max(0, t - ctx + 1)
                    z_p = model.predictor(z[:, lo : t + 1], act[:, lo : t + 1])[:, -1]
                    z_preds.append(z_p)
                z_pred = torch.stack(z_preds, dim=1)  # (B, W-1, D)
                pred_loss = F.mse_loss(z_pred, z[:, 1:].detach())

                sig_loss = model.sigreg(z.reshape(-1, z.size(-1)).float())
                sadl_out = model.sadl(
                    h_pre.reshape(-1, h_pre.size(-1)),
                    z.reshape(-1, z.size(-1)),
                    demand_reg_val=sig_loss,
                )
                sadl_loss = sadl_out["sadl_loss"]

                a_prev_seq = torch.cat([prev_a.unsqueeze(1), act[:, :-1]], dim=1)  # (B, W-1, A)
                a_prev_emb = model.predictor.encode_action(a_prev_seq)
                z_cur = z[:, :-1].detach()
                m_phys = z[:, 1:] - z[:, :-1]  # attached local physical intent (gradients into encoder!)
                m_goal = z[:, -1:].detach().expand_as(z_cur) - z_cur
                phys_loss = model.actor.mixture_nll(z_cur, m_phys, a_prev_emb.detach(), act)
                goal_loss = model.actor.mixture_nll(z_cur, m_goal, a_prev_emb.detach(), act)

                loss = (
                    pred_loss
                    + sigreg_weight * sig_loss
                    + sadl_weight * sadl_loss
                    + phys_weight * phys_loss
                    + goal_weight * goal_loss
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            gstep += 1
            ep_loss += float(loss.detach().item())
            ep_pred += float(pred_loss.detach().item())
            ep_phys += float(phys_loss.detach().item())
            ep_goal += float(goal_loss.detach().item())
            ep_sadl += float(sadl_loss.detach().item())
            n_b += 1

        last_stats = {
            "epoch": ep,
            "loss": ep_loss / max(1, n_b),
            "pred": ep_pred / max(1, n_b),
            "phys": ep_phys / max(1, n_b),
            "goal": ep_goal / max(1, n_b),
            "sadl": ep_sadl / max(1, n_b),
            "lr": cur_lr,
        }
        print(
            f"[grid9 train ep {ep}/{epochs}] loss={last_stats['loss']:.4f} "
            f"pred={last_stats['pred']:.4f} phys={last_stats['phys']:.3f} "
            f"goal={last_stats['goal']:.3f} sadl={last_stats['sadl']:.4f} lr={cur_lr:.2e}",
            flush=True,
        )
    last_stats["train_time_s"] = round(time.perf_counter() - t0, 2)
    return last_stats


@torch.no_grad()
def fit_grid9_system2(
    model: SphereIntactGrid9,
    pixels: np.ndarray,
    actions: np.ndarray,
    *,
    n_harvest: int = 200,
    harvest_len: int = 24,
    sphere_steps: int = 400,
    fiber_steps: int = 450,
    device: torch.device | str = "cuda",
    seed: int = 0,
) -> dict[str, Any]:
    """Post-hoc fit LP2 Causal Subspace + Radius-2 Sphere + Fiber Quasimetric + Platonic Refiner."""
    dev = torch.device(device)
    model.eval().to(dev)
    N = min(int(n_harvest), int(pixels.shape[0]))
    L = min(int(harvest_len), int(pixels.shape[1]))
    rng = np.random.default_rng(int(seed))
    ep_idx = rng.choice(pixels.shape[0], size=N, replace=False)

    z_chunks = []
    for i in range(0, N, 32):
        px_b = torch.from_numpy(pixels[ep_idx[i : i + 32], :L]).to(dev)
        z_chunks.append(model.encode(px_b).float().cpu())
    z_tr = torch.cat(z_chunks, dim=0)  # (N, L, D)
    a_raw = actions[ep_idx, :L]
    a_norm = ((a_raw - model.act_mean.cpu().numpy()[None, None, :]) / model.act_std.cpu().numpy()[None, None, :]).astype(np.float32)
    a_tr = torch.from_numpy(a_norm)  # (N, L, A)

    # 1. Fit Radius-2 Fisher-Rao Sphere (includes closed-form LP2 DynamicsSubspaceProjector!) + Fiber
    model.sphere.to(dev)
    model.fiber.to(dev)
    with torch.enable_grad():
        sph_stats = model.sphere.fit_from_trajectories(
            z_tr.to(dev),
            a_tr[:, :-1].to(dev),
            steps=sphere_steps,
            seed=seed,
            verbose=False,
        )
        fib_stats = model.fiber.fit_from_trajectories(
            z_tr.to(dev),
            steps=fiber_steps,
            subspace=model.sphere.subspace,
            seed=seed,
            verbose=False,
        )
    model.objective.planner = model.sphere
    model.objective.fiber_qm = model.fiber
    model.objective.local_space = "ambient"
    model.objective.reset_episode()

    # Measure true orthogonal exogenous variance ratio outside the fitted causal subspace (diagnostic only;
    # SphereBellmanObjective(local_space="hybrid") handles trust-gated LP2 vs ambient mixing natively!).
    dz = (z_tr[:, 1:] - z_tr[:, :-1]).reshape(-1, z_tr.size(-1)).float().cpu()
    Q_orth, _ = torch.linalg.qr(model.sphere.subspace.P_dyn.detach().float().cpu())  # (D, k_dyn) orthonormal
    dz_proj = dz @ Q_orth
    raw_var = float(dz.var(dim=0).sum().item()) + 1e-8
    sub_var = float(dz_proj.var(dim=0).sum().item()) + 1e-8
    exog_ratio = max(0.0, 1.0 - min(1.0, sub_var / raw_var))
    model.lp2_exog_ratio.fill_(exog_ratio)
    model.lp2_active.fill_(exog_ratio > 0.50)

    sph_trust, fib_trust, geo_trust = model.objective.geo_trust()
    model.geo_trust_buf.copy_(torch.tensor([sph_trust, fib_trust, geo_trust], device=dev))

    # 2. Fit self-gated Orthogonal Procrustes Platonic Rollout Refiner on CPU float32
    # (immune to MPS linalg.svd/det quirks; strict 80/20 held-out gate < 0.85)
    H_ref = min(8, max(1, L - model.history_size))
    n_pl = min(N, 256)
    z_ctx = z_tr[:n_pl, : model.history_size].to(dev)
    a_ctx = a_tr[:n_pl, : model.history_size - 1].to(dev)
    a_fut = a_tr[:n_pl, model.history_size - 1 : model.history_size - 1 + H_ref].to(dev)
    z_tgt = z_tr[:n_pl, model.history_size : model.history_size + H_ref].float().cpu()
    z_pred = model.rollout(z_ctx, a_ctx, a_fut.unsqueeze(1)).squeeze(1).float().cpu()  # (n_pl, H_ref, D)

    n_val = max(4, int(round(0.20 * n_pl)))
    n_t = max(4, n_pl - n_val)
    model.rollout_refiner.to("cpu")
    model.rollout_refiner.fit_rollouts(z_pred[:n_t], z_tgt[:n_t], seed=seed)
    z_ref_va = model.rollout_refiner(z_pred[n_t:])
    raw_mse = float(F.mse_loss(z_pred[n_t:], z_tgt[n_t:]).item())
    ref_mse = float(F.mse_loss(z_ref_va, z_tgt[n_t:]).item())
    raw_cos = float(F.cosine_similarity(z_pred[n_t:], z_tgt[n_t:], dim=-1).mean().item())
    ref_cos = float(F.cosine_similarity(z_ref_va, z_tgt[n_t:], dim=-1).mean().item())
    mse_ratio = ref_mse / max(raw_mse, 1e-8)
    pl_active = bool((mse_ratio < 0.85) and (ref_cos >= raw_cos - 0.01))
    if pl_active:
        model.rollout_refiner.fit_rollouts(z_pred, z_tgt, seed=seed)
    model.rollout_refiner.to(dev)
    model.refiner_active.fill_(pl_active)
    sharp = model.compute_rollout_sharpness(raw_cos)
    model.rollout_sharpness.fill_(sharp)
    model.val_rollout_cos.fill_(max(0.0, min(1.0, float(raw_cos))))
    pl_stats = {
        "active": pl_active,
        "raw_val_mse": round(raw_mse, 5),
        "ref_val_mse": round(ref_mse, 5),
        "mse_ratio": round(mse_ratio, 4),
        "raw_val_cos": round(raw_cos, 4),
        "ref_val_cos": round(ref_cos, 4),
        "rollout_sharpness": round(sharp, 4),
    }

    return {
        "lp2_exog_ratio": round(exog_ratio, 4),
        "lp2_active": bool(model.lp2_active.item()),
        "rollout_sharpness": round(sharp, 4),
        "geo_trust": {"sph": round(sph_trust, 3), "fib": round(fib_trust, 3), "geo": round(geo_trust, 3)},
        "sphere": {k: round(float(v), 4) for k, v in sph_stats.items() if isinstance(v, (int, float))},
        "fiber": {k: round(float(v), 4) for k, v in fib_stats.items() if isinstance(v, (int, float))},
        "platonic": pl_stats,
    }


# =============================================================================
# 6. Closed-Loop Receding-Horizon Evaluation (Exact CleanJepa Grid9 Protocol)
# =============================================================================

@torch.inference_mode()
def _plan_step(
    model: SphereIntactGrid9,
    z_hist: torch.Tensor,
    act_hist: torch.Tensor,
    z_goal: torch.Tensor,
    prev_act: torch.Tensor,
    *,
    arm: str,
    horizon: int = 8,
    cem_samples: int = 128,
    cem_steps: int = 3,
    cem_topk: int = 16,
    cem_std: float = 0.6,
    u_done: float = 0.20,
    gen: torch.Generator | None = None,
    step_stats: dict[str, float] | None = None,
) -> torch.Tensor:
    """Plan ``(B, horizon, A)`` normalized actions for one of the Sphere-INTACT arms.

    In ``full`` mode, executes our continuous **Anytime First-Hitting Dual-System Planner**
    with zero task IDs and zero binary regime switches:
      1. Exact First-Hitting Objective (``SphereBellmanObjective.first_hitting_cost``):
         ``J_reach = min_{t in 1..H} (d_S2(z_t, z_g) + eps * t)``.
      2. Continuous Uncertainty-Modulated Prior from System-1 L2 residual ``u in [0, 1]``:
         ``mu_0 = (1 - u) * a_ref``, ``sigma_0 = 0.35 + 0.70 * u`` (pinning all M actor modes).
      3. True Anytime Convergence Stopping across rounds ``0..R_max`` (capped at CleanJepa's
         ``200x5 = 1,000`` rollout parity): trivial steps exit at Round 0 (4-8 rollouts),
         moderate steps exit at Rounds 1-2, and hard non-myopic detours naturally refine to R_max.
    """
    B = z_hist.size(0)
    dev = z_hist.device
    sph_t = float(model.geo_trust_buf[0].item())

    # Optional System-2 Bellman geodesic waypoint when sph_trust >= 0.45
    z_wp = z_goal
    want_wp = arm in ("direct_m4_wp_pl", "direct_m4_s2_wp_nopl", "full")
    use_wp = want_wp and sph_t >= 0.45 and bool(model.sphere.has_state_centroids.item())
    if use_wp:
        z_wp, _ = model.sphere.compute_geodesic_waypoint(
            z_hist[:, -1],
            z_goal,
            fast_basis=getattr(model.objective, "fast_basis", None),
            gamma=0.95,
            n_iters=60,
            k_steps=3,
            v_far=0.72,
            v_basin=0.90,
        )

    # Batched M=4 direct mode rollouts (+ dual-proposal waypoint branch if distinct)
    has_wp = use_wp and bool((z_wp - z_goal).abs().max().item() > 1e-5)
    if has_wp:
        m_acts_2, m_pred_2, m_probs_2 = model.rollout_direct_modes(
            torch.cat([z_hist, z_hist], dim=0),
            torch.cat([act_hist, act_hist], dim=0),
            torch.cat([z_goal, z_goal], dim=0),
            torch.cat([z_goal, z_wp], dim=0),
            torch.cat([prev_act, prev_act], dim=0),
            horizon=horizon,
        )
        m_acts = torch.cat([m_acts_2[:B], m_acts_2[B:]], dim=1)
        m_pred = torch.cat([m_pred_2[:B], m_pred_2[B:]], dim=1)
        m_probs = m_probs_2[:B]
    else:
        m_acts, m_pred, m_probs = model.rollout_direct_modes(
            z_hist, act_hist, z_goal, z_goal, prev_act, horizon=horizon
        )

    n_mode_ro = int(m_acts.size(1))
    want_pl = arm in ("direct_m4_wp_pl", "direct_m4_s2_nowp_pl", "full")
    use_pl = want_pl and bool(model.refiner_active.item())
    if use_pl:
        m_pred = model.rollout_refiner(m_pred)

    if arm == "direct":
        if step_stats is not None:
            step_stats["mean_rollouts"] = 0.0
            step_stats["mean_rounds"] = 0.0
        top_m = m_probs.argmax(dim=-1)
        return m_acts[torch.arange(B, device=dev), top_m]

    if arm == "direct_m4_ambient":
        if step_stats is not None:
            step_stats["mean_rollouts"] = float(n_mode_ro)
            step_stats["mean_rounds"] = 0.0
        step_mse = (m_pred.float() - z_goal[:, None, None, :].float()).square().mean(dim=-1)
        H_m = step_mse.size(-1)
        t_pen = 0.005 * torch.arange(1, H_m + 1, device=dev, dtype=torch.float32).view(1, 1, H_m)
        costs = (step_mse + t_pen).amin(dim=-1)
        best_m = costs.argmin(dim=-1)
        return m_acts[torch.arange(B, device=dev), best_m]

    if arm in ("direct_m4_wp_pl", "direct_m4_s2_nowp_nopl", "direct_m4_s2_wp_nopl", "direct_m4_s2_nowp_pl"):
        if step_stats is not None:
            step_stats["mean_rollouts"] = float(n_mode_ro)
            step_stats["mean_rounds"] = 0.0
        costs = model.s2_cost(m_pred, z_goal, z_hist=z_hist, cand_acts=m_acts)
        best_m = costs.argmin(dim=-1)
        return m_acts[torch.arange(B, device=dev), best_m]

    top_m = m_probs.argmax(dim=-1)
    top_act = m_acts[torch.arange(B, device=dev), top_m].clone()
    is_full = arm in ("full", "full_nowp_nopl")

    if not is_full:
        # Fixed flat Guarded-A MSE ablation baseline (128x3, terminal MSE, std=0.6)
        ref_act = top_act.clone()
        best_act = ref_act.clone()
        best_cost = (m_pred[torch.arange(B, device=dev), top_m, -1] - z_goal).square().mean(dim=-1)
        mu = ref_act.clone()
        sd = torch.full_like(mu, float(cem_std))
        K = max(3, int(cem_samples))
        topk = min(int(cem_topk), K)
        for _ in range(int(cem_steps)):
            if gen is not None and gen.device != dev:
                noise = torch.randn((B, K, horizon, model.act_dim), dtype=mu.dtype, generator=gen).to(dev)
            else:
                noise = torch.randn((B, K, horizon, model.act_dim), device=dev, dtype=mu.dtype, generator=gen)
            cands = mu.unsqueeze(1) + sd.unsqueeze(1) * noise
            cands[:, 0] = ref_act
            cands[:, 1] = best_act
            cands[:, 2] = top_act
            preds = model.rollout(z_hist, act_hist, cands)
            costs = (preds[:, :, -1, :].float() - z_goal[:, None, :].float()).square().mean(dim=-1)
            top_c, top_idx = torch.topk(costs, k=topk, dim=1, largest=False)
            improved = top_c[:, 0] < best_cost
            if improved.any():
                cand0 = cands[torch.arange(B, device=dev), top_idx[:, 0]]
                best_act = torch.where(improved[:, None, None], cand0, best_act)
                best_cost = torch.where(improved, top_c[:, 0], best_cost)
            elites = cands.gather(dim=1, index=top_idx[:, :, None, None].expand(B, topk, horizon, model.act_dim))
            mu = elites.mean(dim=1)
            sd = elites.std(dim=1, unbiased=False).clamp(min=0.05, max=2.0)
        if step_stats is not None:
            step_stats["mean_rollouts"] = float(K * int(cem_steps))
            step_stats["mean_rounds"] = float(cem_steps)
        return best_act

    # --- Continuous Anytime First-Hitting Dual-System Planner (FULL, zero binary switches) ---
    init_costs = model.s2_cost(m_pred, z_goal, z_hist=z_hist, cand_acts=m_acts)
    best_m = init_costs.argmin(dim=-1)
    ref_act = m_acts[torch.arange(B, device=dev), best_m].clone()
    best_act = ref_act.clone()
    best_cost = init_costs[torch.arange(B, device=dev), best_m].clone()

    # Unsupervised System-1 L2 residual fraction u in [0, 1]
    z_cur = z_hist[:, -1].float()
    d0 = (z_cur - z_goal.float()).square().mean(dim=-1).clamp_min(1e-6)
    d_min_m = (m_pred.float() - z_goal[:, None, None, :].float()).square().mean(dim=-1).amin(dim=(1, 2))
    best_u = torch.sqrt((d_min_m / d0).clamp_min(0.0)).clamp(0.0, 1.0)

    # Smooth continuous uncertainty-modulated prior: u->0 local around a_ref, u->1 global N(0, 1.05)
    mu = (1.0 - best_u)[:, None, None] * ref_act
    sd = (0.35 + 0.70 * best_u)[:, None, None].expand_as(ref_act).clone()

    # Anytime CEM depth: 0..R_max rounds capped strictly at CleanJepa's 200x5 = 1,000 rollout parity
    K_any = max(3, int(round(int(cem_samples) * 200.0 / 128.0)))
    R_max = max(1, int(round(int(cem_steps) * 5.0 / 3.0)))
    topk_any = min(max(2, K_any // 10), K_any)

    open_mask = best_u >= float(u_done)  # Round 0 early-exit when System 1 already hits goal basin!
    rounds_used = torch.zeros((B,), device=dev, dtype=torch.float32)
    stale_rounds = torch.zeros((B,), device=dev, dtype=torch.long)

    for r_idx in range(R_max):
        idx = torch.nonzero(open_mask, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            break
        n_open = int(idx.numel())
        mu_i = mu[idx]
        sd_i = sd[idx]
        if gen is not None and gen.device != dev:
            noise = torch.randn((n_open, K_any, horizon, model.act_dim), dtype=mu_i.dtype, generator=gen).to(dev)
        else:
            noise = torch.randn((n_open, K_any, horizon, model.act_dim), device=dev, dtype=mu_i.dtype, generator=gen)
        cands = mu_i.unsqueeze(1) + sd_i.unsqueeze(1) * noise
        cands[:, 0] = ref_act[idx]
        cands[:, 1] = best_act[idx]
        cands[:, 2] = top_act[idx]
        if r_idx == 0:
            n_pin = min(n_mode_ro, max(0, K_any - 3))
            if n_pin > 0:
                cands[:, 3 : 3 + n_pin] = m_acts[idx, :n_pin]

        preds = model.rollout(z_hist[idx], act_hist[idx], cands)
        if use_pl:
            preds = model.rollout_refiner(preds)
        costs = model.s2_cost(preds, z_goal[idx], z_hist=z_hist[idx], cand_acts=cands)

        top_c, top_idx = torch.topk(costs, k=topk_any, dim=1, largest=False)
        prev_c = best_cost[idx].clone()
        ar = torch.arange(n_open, device=dev)
        improved = top_c[:, 0] < prev_c
        if improved.any():
            cand0 = cands[ar, top_idx[:, 0]]
            best_act[idx] = torch.where(improved[:, None, None], cand0, best_act[idx])
            best_cost[idx] = torch.where(improved, top_c[:, 0], prev_c)
            pred0 = preds[ar, top_idx[:, 0]].float()
            d_min_0 = (pred0 - z_goal[idx, None, :].float()).square().mean(dim=-1).amin(dim=-1)
            u_0 = torch.sqrt((d_min_0 / d0[idx]).clamp_min(0.0)).clamp(0.0, 1.0)
            best_u[idx] = torch.where(improved, torch.minimum(best_u[idx], u_0), best_u[idx])

        elites = cands.gather(dim=1, index=top_idx[:, :, None, None].expand(n_open, topk_any, horizon, model.act_dim))
        mu[idx] = elites.mean(dim=1)
        sd[idx] = elites.std(dim=1, unbiased=False).clamp(min=0.05, max=2.0)

        rounds_used[idx] = rounds_used[idx] + 1.0
        rel_imp = (prev_c - best_cost[idx]) / prev_c.clamp_min(1e-6)
        stale_rounds[idx] = torch.where(rel_imp < 0.01, stale_rounds[idx] + 1, torch.zeros_like(stale_rounds[idx]))

        # Anytime per-episode stopping: reached goal basin OR strong progress converged OR 2 stale rounds
        done_i = (
            (best_u[idx] < float(u_done))
            | ((best_u[idx] < 0.35) & (rel_imp < 0.01))
            | (stale_rounds[idx] >= 2)
        )
        open_mask[idx] = ~done_i

    if step_stats is not None:
        mean_r = float(rounds_used.mean().item())
        step_stats["mean_rounds"] = mean_r
        step_stats["mean_rollouts"] = float(n_mode_ro) + mean_r * float(K_any)

    return best_act


@torch.inference_mode()
def evaluate_grid9_level(
    model: SphereIntactGrid9,
    level: str,
    *,
    arms: tuple[str, ...] = ("direct", "direct_m4_wp_pl", "guarded_a_mse", "full"),
    num_eval: int = 50,
    horizon: int = 8,
    budget: int = 25,
    cem_samples: int = 128,
    cem_steps: int = 3,
    seed: int = 0,
    device: torch.device | str = "cuda",
) -> dict[str, Any]:
    """Closed-loop evaluation matching ``CleanJepa``'s exact ``Grid9PlanningWorld`` protocol."""
    dev = torch.device(device)
    model.eval().to(dev)
    world, used_official = make_grid9_world(level=level, num_tasks=num_eval, walk=12, seed=seed)
    goal_px = world.goal_frames().to(dev)
    z_goal_all = model.encode(goal_px).float()  # (B, D)
    H_ctx = model.history_size
    rest_norm = ((0.0 - model.act_mean) / model.act_std).to(dev)

    # Random baseline on exact same tasks (seed + 2 matching CleanJepa)
    world.reset()
    rgen = torch.Generator().manual_seed(int(seed) + 2)
    active_r = torch.ones(num_eval, dtype=torch.bool)
    for _ in range(budget):
        if not active_r.any():
            break
        ra = _ACTIONS[torch.randint(0, 5, (num_eval,), generator=rgen)].float()
        world.step(ra, active=active_r)
        active_r &= ~world.success()
    rand_hits = world.success().tolist()

    arm_out: dict[str, Any] = {
        "random": {
            "success_rate": round(100.0 * sum(rand_hits) / max(1, len(rand_hits)), 2),
            "episode_successes": rand_hits,
        }
    }

    for arm in arms:
        world.reset()
        pgen = torch.Generator(device="cpu" if dev.type == "mps" else dev).manual_seed(int(seed))
        active = torch.ones(num_eval, dtype=torch.bool)
        # Initialize frame history by repeating start frame H_ctx times with rest_action (exact CleanJepa MPCPolicy!)
        z0 = model.encode(world.render().to(dev)).float()  # (B, D)
        z_hist = z0.unsqueeze(1).expand(num_eval, H_ctx, -1).clone()
        act_hist = rest_norm.view(1, 1, -1).expand(num_eval, max(0, H_ctx - 1), -1).clone()
        prev_act = rest_norm.view(1, -1).expand(num_eval, -1).clone()

        plan_ms_list: list[float] = []
        ro_weighted_sum = 0.0
        rnd_weighted_sum = 0.0
        total_agent_steps = 0
        t0 = time.perf_counter()
        for _ in range(budget):
            if not active.any():
                break
            act_idx = torch.nonzero(active, as_tuple=False).squeeze(-1).to(dev)
            n_act = int(act_idx.numel())
            st_stats: dict[str, float] = {}
            tp0 = time.perf_counter()
            plan_norm = _plan_step(
                model,
                z_hist[act_idx],
                act_hist[act_idx],
                z_goal_all[act_idx],
                prev_act[act_idx],
                arm=arm,
                horizon=horizon,
                cem_samples=cem_samples,
                cem_steps=cem_steps,
                gen=pgen,
                step_stats=st_stats,
            )  # (n_act, horizon, A)
            plan_ms_list.append((time.perf_counter() - tp0) * 1000.0)
            ro_weighted_sum += st_stats.get("mean_rollouts", 0.0) * n_act
            rnd_weighted_sum += st_stats.get("mean_rounds", 0.0) * n_act
            total_agent_steps += n_act

            a_exec_norm = plan_norm[:, 0]  # receding_horizon = 1
            a_exec_raw = a_exec_norm * model.act_std.unsqueeze(0) + model.act_mean.unsqueeze(0)
            full_raw = torch.zeros((num_eval, model.act_dim), dtype=torch.float32)
            full_raw[act_idx.cpu()] = a_exec_raw.cpu()
            realized_raw = world.step(full_raw, active=active)  # (B, 2) executed discrete move
            realized_norm = (realized_raw.to(dev) - model.act_mean.unsqueeze(0)) / model.act_std.unsqueeze(0)

            # Update causal frame + action history for active tasks
            z_new = model.encode(world.render().to(dev)).float()
            mask_d = active.to(dev)
            z_hist = torch.where(
                mask_d[:, None, None],
                torch.cat([z_hist[:, 1:], z_new.unsqueeze(1)], dim=1),
                z_hist,
            )
            if H_ctx > 1:
                act_hist = torch.where(
                    mask_d[:, None, None],
                    torch.cat([act_hist[:, 1:], realized_norm.unsqueeze(1)], dim=1),
                    act_hist,
                )
            prev_act = torch.where(mask_d[:, None], realized_norm, prev_act)
            active &= ~world.success()

        hits = world.success().tolist()
        mean_ro = ro_weighted_sum / float(max(1, total_agent_steps))
        mean_rnd = rnd_weighted_sum / float(max(1, total_agent_steps))
        arm_out[arm] = {
            "success_rate": round(100.0 * sum(hits) / max(1, len(hits)), 2),
            "episode_successes": hits,
            "mean_plan_ms": round(float(np.mean(plan_ms_list)), 2) if plan_ms_list else 0.0,
            "mean_rollouts": round(mean_ro, 1),
            "mean_rounds": round(mean_rnd, 2),
            "wall_time_s": round(time.perf_counter() - t0, 2),
        }
        extra = f" | ro={mean_ro:5.0f} | rnd={mean_rnd:4.2f}" if arm in ("full", "full_nowp_nopl") else ""
        print(
            f"  [grid9-{level} | {arm:<16s}] SR={arm_out[arm]['success_rate']:6.2f}% "
            f"| plan={arm_out[arm]['mean_plan_ms']:5.1f}ms{extra} | wall={arm_out[arm]['wall_time_s']:5.1f}s",
            flush=True,
        )

    return {
        "level": level,
        "used_official_cleanjepa_world": used_official,
        "num_eval": num_eval,
        "horizon": horizon,
        "budget": budget,
        "arms": arm_out,
    }


def format_grid9_leaderboard(results_by_level: dict[str, dict[str, Any]]) -> str:
    """Format a crisp 6-level Grid9 comparison table against all published CleanJepa baselines."""
    lines = [
        "=" * 102,
        "SPHERE-INTACT vs. OFFICIAL CLEANJEPA GRID9 LEADERBOARD (L0-L5, 50 tasks/level, seed=0)",
        "=" * 102,
        f"{'Method':<28s} | {'L0':>5s} | {'L1':>5s} | {'L2':>5s} | {'L3':>5s} | {'L4':>5s} | {'L5':>5s} | {'Macro':>6s}",
        "-" * 102,
    ]
    for name, scores in CLEANJEPA_PUBLISHED_REFS.items():
        macro = sum(scores[lv] for lv in GRID9_LEVELS) / 6.0
        lines.append(
            f"{name:<28s} | {scores['l0']:5.1f} | {scores['l1']:5.1f} | {scores['l2']:5.1f} | "
            f"{scores['l3']:5.1f} | {scores['l4']:5.1f} | {scores['l5']:5.1f} | {macro:6.2f}"
        )
    lines.append("-" * 102)
    for arm_key, label in [
        ("direct", "Sphere-INTACT Direct (0 ro)"),
        ("direct_m4_wp_pl", "Sphere-INTACT Fast (4-8 ro)"),
        ("guarded_a_mse", "Sphere-INTACT Guarded-A MSE"),
        ("full", "Sphere-INTACT FULL (Ours)"),
    ]:
        vals = []
        cells = []
        for lv in GRID9_LEVELS:
            v = results_by_level.get(lv, {}).get("arms", {}).get(arm_key, {}).get("success_rate")
            if v is not None:
                vals.append(float(v))
                cells.append(f"{float(v):5.1f}")
            else:
                cells.append("  ---")
        macro_s = f"{(sum(vals) / len(vals)):6.2f}" if vals else "   ---"
        lines.append(f"{label:<28s} | {' | '.join(cells)} | {macro_s}")
    lines.append("=" * 102)
    return "\n".join(lines)


GRID9_TITLES: dict[str, str] = {
    "l0": "L0 Empty",
    "l1": "L1 Maze",
    "l2": "L2 Distractor",
    "l3": "L3 Push",
    "l4": "L4 Stochastic",
    "l5": "L5 Wind",
}


def _write_rgb_mp4(frames: list[np.ndarray], out_mp4: Path, fps: int = 5) -> Path:
    """Encode list of (H, W, 3) uint8 RGB frames into H.264 MP4 (+faststart) via ffmpeg."""
    import shutil
    import subprocess

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    H, W = frames[0].shape[:2]
    # Ensure even dimensions for yuv420p H.264
    H_even, W_even = (H // 2) * 2, (W // 2) * 2
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is not None:
        cmd = [
            ffmpeg_bin, "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{W_even}x{H_even}", "-pix_fmt", "rgb24", "-r", str(fps), "-i", "-",
            "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
            "-movflags", "+faststart", str(out_mp4),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        for fr in frames:
            proc.stdin.write(np.ascontiguousarray(fr[:H_even, :W_even, :3], dtype=np.uint8).tobytes())
        proc.stdin.close()
        rc = proc.wait()
        if rc == 0 and out_mp4.exists() and out_mp4.stat().st_size > 0:
            return out_mp4
    # Fallback via imageio if ffmpeg is unavailable
    import imageio.v2 as imageio  # type: ignore

    imageio.mimsave(str(out_mp4), [fr[:H_even, :W_even, :3] for fr in frames], fps=fps)
    return out_mp4


def _compose_grid9_frame(
    live_u8: np.ndarray,
    goal_u8: np.ndarray,
    *,
    title: str,
    step: int,
    budget: int,
    solved: bool,
    badge: str,
    cell_px: int = 288,
) -> np.ndarray:
    """Render crisp nearest-neighbor Live | Goal side-by-side frame with dark HUD header."""
    from PIL import Image, ImageDraw

    hdr_h = 48
    pad = 16
    W = cell_px * 2 + pad * 3   # 624 (divisible by 16)
    H = hdr_h + cell_px + pad   # 352 (divisible by 16)
    canvas = Image.new("RGB", (W, H), (13, 15, 20))
    draw = ImageDraw.Draw(canvas)

    im_live = Image.fromarray(live_u8).resize((cell_px, cell_px), Image.Resampling.NEAREST)
    im_goal = Image.fromarray(goal_u8).resize((cell_px, cell_px), Image.Resampling.NEAREST)
    canvas.paste(im_live, (pad, hdr_h))
    canvas.paste(im_goal, (pad * 2 + cell_px, hdr_h))

    # Subtle borders (emerald glow when solved!)
    live_col = (34, 197, 94) if solved else (96, 165, 250)
    draw.rectangle([pad - 2, hdr_h - 2, pad + cell_px + 1, hdr_h + cell_px + 1], outline=live_col, width=2)
    draw.rectangle(
        [pad * 2 + cell_px - 2, hdr_h - 2, pad * 2 + cell_px * 2 + 1, hdr_h + cell_px + 1],
        outline=(148, 163, 184),
        width=2,
    )

    status = "SOLVED" if solved else f"step {step:02d}/{budget}"
    draw.text((pad, 10), f"{title}  |  {badge}", fill=(248, 250, 252))
    draw.text((pad, 26), f"LIVE ROLLOUT ({status})", fill=live_col)
    draw.text((pad * 2 + cell_px, 26), "TARGET GOAL", fill=(203, 213, 225))
    return np.asarray(canvas, dtype=np.uint8)


@torch.inference_mode()
def record_grid9_rollout_videos(
    model: SphereIntactGrid9,
    level: str,
    out_dir: Path,
    *,
    arm: str = "full",
    num_videos: int = 2,
    num_candidates: int = 50,
    horizon: int = 8,
    budget: int = 25,
    cem_samples: int = 128,
    cem_steps: int = 3,
    seed: int = 0,
    device: torch.device | str = "cuda",
    fps: int = 5,
) -> dict[str, Any]:
    """Record crisp side-by-side SOLVED rollout MP4s + filmstrip PNG for one Grid9 level."""
    from PIL import Image

    dev = torch.device(device)
    model.eval().to(dev)
    out_dir.mkdir(parents=True, exist_ok=True)
    world, _ = make_grid9_world(level=level, num_tasks=num_candidates, walk=12, seed=seed)
    world.reset()
    goal_px = world.goal_frames().to(dev)
    z_goal_all = model.encode(goal_px).float()
    H_ctx = model.history_size
    rest_norm = ((0.0 - model.act_mean) / model.act_std).to(dev)

    pgen = torch.Generator(device="cpu" if dev.type == "mps" else dev).manual_seed(int(seed))
    active = torch.ones(num_candidates, dtype=torch.bool)
    raw_frames: list[np.ndarray] = [world.render().permute(0, 2, 3, 1).cpu().numpy()]  # list of (B, 72, 72, 3)
    solved_at = np.full(num_candidates, -1, dtype=np.int32)

    z0 = model.encode(world.render().to(dev)).float()
    z_hist = z0.unsqueeze(1).expand(num_candidates, H_ctx, -1).clone()
    act_hist = rest_norm.view(1, 1, -1).expand(num_candidates, max(0, H_ctx - 1), -1).clone()
    prev_act = rest_norm.view(1, -1).expand(num_candidates, -1).clone()

    for step in range(1, budget + 1):
        if not active.any():
            break
        act_idx = torch.nonzero(active, as_tuple=False).squeeze(-1).to(dev)
        plan_norm = _plan_step(
            model, z_hist[act_idx], act_hist[act_idx], z_goal_all[act_idx], prev_act[act_idx],
            arm=arm, horizon=horizon, cem_samples=cem_samples, cem_steps=cem_steps, gen=pgen,
        )
        a_exec_raw = plan_norm[:, 0] * model.act_std.unsqueeze(0) + model.act_mean.unsqueeze(0)
        full_raw = torch.zeros((num_candidates, model.act_dim), dtype=torch.float32)
        full_raw[act_idx.cpu()] = a_exec_raw.cpu()
        realized_raw = world.step(full_raw, active=active)
        realized_norm = (realized_raw.to(dev) - model.act_mean.unsqueeze(0)) / model.act_std.unsqueeze(0)
        raw_frames.append(world.render().permute(0, 2, 3, 1).cpu().numpy())

        newly_solved = active & world.success()
        for idx in torch.nonzero(newly_solved, as_tuple=False).squeeze(-1).tolist():
            solved_at[idx] = step
        active &= ~world.success()

        z_new = model.encode(world.render().to(dev)).float()
        mask_d = active.to(dev)
        z_hist = torch.where(mask_d[:, None, None], torch.cat([z_hist[:, 1:], z_new.unsqueeze(1)], dim=1), z_hist)
        if H_ctx > 1:
            act_hist = torch.where(
                mask_d[:, None, None], torch.cat([act_hist[:, 1:], realized_norm.unsqueeze(1)], dim=1), act_hist
            )
        prev_act = torch.where(mask_d[:, None], realized_norm, prev_act)

    # Prefer non-trivial SOLVED episodes (>= 4 steps), falling back to any solved, then lowest L1
    solved_idxs = [i for i in range(num_candidates) if solved_at[i] >= 0]
    solved_idxs.sort(key=lambda i: (0 if solved_at[i] >= 4 else 1, -solved_at[i]))
    if len(solved_idxs) < num_videos:
        rem = [i for i in range(num_candidates) if i not in solved_idxs]
        solved_idxs.extend(rem)
    chosen = solved_idxs[: max(1, int(num_videos))]

    goal_np = world.goal_frames().permute(0, 2, 3, 1).cpu().numpy()
    lp2_tag = "LP2=ON" if bool(model.lp2_active.item()) else "LP2=AUTO"
    badge = f"Sphere-INTACT {arm.upper()} | {lp2_tag}"
    title = GRID9_TITLES.get(level, level.upper())

    mp4_paths: list[str] = []
    mosaic_tile_frames: list[np.ndarray] = []
    for k_i, ep_i in enumerate(chosen):
        ep_len = int(solved_at[ep_i]) + 1 if solved_at[ep_i] >= 0 else len(raw_frames)
        ep_len = min(ep_len, len(raw_frames))
        vid_frames = []
        for t in range(ep_len):
            is_done = bool(solved_at[ep_i] >= 0 and t >= solved_at[ep_i])
            fr = _compose_grid9_frame(
                raw_frames[t][ep_i], goal_np[ep_i],
                title=title, step=t, budget=budget, solved=is_done, badge=badge,
            )
            vid_frames.append(fr)
        # Hold final solved frame for 1.2s so viewers see the victory cleanly
        for _ in range(max(1, int(round(fps * 1.2)))):
            vid_frames.append(vid_frames[-1])
        mp4_p = out_dir / f"grid9_{level}_{arm}_ep{ep_i:02d}.mp4"
        _write_rgb_mp4(vid_frames, mp4_p, fps=fps)
        mp4_paths.append(str(mp4_p))

        if k_i == 0:
            # Save crisp 6-frame horizontal filmstrip PNG + retain tile sequence for 2x3 mosaic
            mosaic_tile_frames = vid_frames
            n_strip = min(6, ep_len)
            pick_t = np.linspace(0, ep_len - 1, n_strip).round().astype(int)
            tiles = [
                Image.fromarray(raw_frames[t][ep_i]).resize((144, 144), Image.Resampling.NEAREST) for t in pick_t
            ] + [Image.fromarray(goal_np[ep_i]).resize((144, 144), Image.Resampling.NEAREST)]
            strip = Image.new("RGB", (len(tiles) * 150 + 6, 156), (13, 15, 20))
            for ti, im in enumerate(tiles):
                strip.paste(im, (6 + ti * 150, 6))
            strip.save(out_dir / f"grid9_{level}_filmstrip.png")

    return {
        "level": level,
        "mp4_paths": mp4_paths,
        "chosen_episodes": chosen,
        "solved_at": [int(solved_at[i]) for i in chosen],
        "mosaic_frames": mosaic_tile_frames,
    }


def build_grid9_mosaic_video(frames_by_level: dict[str, list[np.ndarray]], out_mp4: Path, fps: int = 5) -> Path | None:
    """Stitch up to 6 Grid9 level rollout videos into one synchronized 2x3 mosaic MP4."""
    present = [lv for lv in GRID9_LEVELS if frames_by_level.get(lv)]
    if not present:
        return None
    from PIL import Image

    tile_w, tile_h = 464, 256
    max_t = max(len(frames_by_level[lv]) for lv in present)
    mosaic_frames: list[np.ndarray] = []
    for t in range(max_t):
        canvas = Image.new("RGB", (tile_w * 3, tile_h * 2), (10, 12, 16))
        for idx, lv in enumerate(GRID9_LEVELS):
            seq = frames_by_level.get(lv)
            if not seq:
                continue
            fr = seq[min(t, len(seq) - 1)]
            im = Image.fromarray(fr).resize((tile_w, tile_h), Image.Resampling.BILINEAR)
            canvas.paste(im, ((idx % 3) * tile_w, (idx // 3) * tile_h))
        mosaic_frames.append(np.asarray(canvas, dtype=np.uint8))
    return _write_rgb_mp4(mosaic_frames, out_mp4, fps=fps)


def main() -> None:
    ap = argparse.ArgumentParser(description="Sphere-INTACT on Official CleanJepa Grid9 (L0-L5).")
    ap.add_argument("--levels", type=str, default="l0,l1,l2,l3,l4,l5")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--num-eval", type=int, default=50)
    ap.add_argument("--horizon", type=int, default=8)
    ap.add_argument("--budget", type=int, default=25)
    ap.add_argument("--cem-samples", type=int, default=128)
    ap.add_argument("--cem-steps", type=int, default=3)
    ap.add_argument("--sphere-steps", type=int, default=400)
    ap.add_argument("--fiber-steps", type=int, default=450)
    ap.add_argument("--data-dir", type=str, default="data/grid9_cleanjepa")
    ap.add_argument("--out-dir", type=str, default="results/grid9-cleanjepa-s0")
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-only", action="store_true", help="Reuse saved Stage-1+S2 checkpoints (skip training & S2 refit)")
    ap.add_argument("--refit-s2", action="store_true", help="Force post-hoc System-2 refit (without retraining Stage 1)")
    ap.add_argument("--diag-s2", action="store_true", help="Run per-component System-2 x-ray arms (ambient vs s2 vs +wp vs +pl)")
    ap.add_argument("--record-videos", action="store_true", help="Record per-level SOLVED MP4s + 2x3 mosaic MP4")
    ap.add_argument("--videos-per-level", type=int, default=2)
    ap.add_argument("--synthetic-smoke", action="store_true", help="Use fast in-memory Grid9 generator instead of HF Hub")
    args = ap.parse_args()

    dev = _select_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)

    levels = [x.strip().lower() for x in args.levels.split(",") if x.strip()]
    all_res: dict[str, dict[str, Any]] = {}
    summary_path = out_dir / "grid9_sphere_intact_results.json"
    if summary_path.exists():
        all_res = json.loads(summary_path.read_text()).get("levels", {})
    mosaic_by_lv: dict[str, list[np.ndarray]] = {}

    eval_arms: tuple[str, ...] = (
        (
            "direct",
            "direct_m4_ambient",
            "direct_m4_s2_nowp_nopl",
            "direct_m4_s2_wp_nopl",
            "direct_m4_s2_nowp_pl",
            "direct_m4_wp_pl",
            "guarded_a_mse",
            "full_nowp_nopl",
            "full",
        )
        if args.diag_s2
        else ("direct", "direct_m4_wp_pl", "guarded_a_mse", "full")
    )

    for lv in levels:
        print(f"\n{'#' * 92}\n# GRID9 LEVEL {lv.upper()} | device={dev} | epochs={args.epochs}\n{'#' * 92}", flush=True)
        model = SphereIntactGrid9(seed=args.seed)
        ckpt_path = out_dir / f"sphere_intact_grid9_{lv}_ep{args.epochs}.pt"

        need_dataset = (not args.eval_only) or args.refit_s2 or (not ckpt_path.exists())
        pixels = actions = None
        if need_dataset:
            if args.synthetic_smoke:
                pixels, actions = generate_synthetic_grid9_episodes(lv, n_episodes=64, ep_len=32, seed=args.seed)
            else:
                h5 = download_grid9_h5(lv, data_dir)
                pixels, actions = load_grid9_h5_arrays(h5)
            print(f"[grid9-{lv}] Loaded dataset: pixels={pixels.shape} actions={actions.shape}", flush=True)

        if ckpt_path.exists():
            sd = torch.load(ckpt_path, map_location=dev, weights_only=False)
            model.load_state_dict(sd["model"], strict=False)
            train_stats = sd.get("train_stats", {})
            s2_stats = sd.get("system2_stats", {})
            print(f"[grid9-{lv}] Resumed trained checkpoint -> {ckpt_path}", flush=True)
        else:
            if args.eval_only:
                raise FileNotFoundError(f"--eval-only requested but missing checkpoint: {ckpt_path}")
            assert pixels is not None and actions is not None
            train_stats = train_grid9_stage1(
                model,
                pixels,
                actions,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                warmup_steps=args.warmup_steps,
                use_amp=(dev.type == "cuda"),
                device=dev,
                seed=args.seed,
            )
            s2_stats = {}
            torch.save({"model": model.state_dict(), "train_stats": train_stats, "level": lv}, ckpt_path)

        has_fitted_s2 = bool(model.sphere.subspace.fitted.item()) and bool(model.fiber.fitted.item())
        if args.refit_s2 or (not args.eval_only) or (not has_fitted_s2):
            if pixels is None or actions is None:
                if args.synthetic_smoke:
                    pixels, actions = generate_synthetic_grid9_episodes(lv, n_episodes=64, ep_len=32, seed=args.seed)
                else:
                    h5 = download_grid9_h5(lv, data_dir)
                    pixels, actions = load_grid9_h5_arrays(h5)
            s2_stats = fit_grid9_system2(
                model,
                pixels,
                actions,
                sphere_steps=args.sphere_steps,
                fiber_steps=args.fiber_steps,
                device=dev,
                seed=args.seed,
            )
            torch.save(
                {"model": model.state_dict(), "train_stats": train_stats, "system2_stats": s2_stats, "level": lv},
                ckpt_path,
            )
            print(f"[grid9-{lv}] System 2 fitted: {json.dumps(s2_stats)}", flush=True)
        else:
            model.to(dev)
            model.objective.planner = model.sphere
            model.objective.fiber_qm = model.fiber
            model.objective.local_space = "ambient"
            model.objective.reset_episode()
            sph_t, fib_t, geo_t = model.objective.geo_trust()
            model.geo_trust_buf.copy_(torch.tensor([sph_t, fib_t, geo_t], device=dev))
            raw_cos_saved = float(s2_stats.get("platonic", {}).get("raw_val_cos", 1.0))
            sharp = model.compute_rollout_sharpness(raw_cos_saved)
            model.rollout_sharpness.fill_(sharp)
            model.val_rollout_cos.fill_(max(0.0, min(1.0, raw_cos_saved)))
            print(
                f"[grid9-{lv}] Reusing fitted System 2 (local_space=ambient, geo_trust=({sph_t:.2f},{fib_t:.2f},{geo_t:.2f}), "
                f"sharp={sharp:.2f}, pl_active={bool(model.refiner_active.item())}): {json.dumps(s2_stats)}",
                flush=True,
            )

        ev = evaluate_grid9_level(
            model,
            lv,
            arms=eval_arms,
            num_eval=args.num_eval,
            horizon=args.horizon,
            budget=args.budget,
            cem_samples=args.cem_samples,
            cem_steps=args.cem_steps,
            seed=args.seed,
            device=dev,
        )
        ev["train_stats"] = train_stats
        ev["system2_stats"] = s2_stats
        all_res[lv] = ev
        summary_path.write_text(json.dumps({"levels": all_res}, indent=2))

        if args.record_videos:
            vid_info = record_grid9_rollout_videos(
                model,
                lv,
                out_dir / "videos",
                arm="full",
                num_videos=args.videos_per_level,
                num_candidates=args.num_eval,
                horizon=args.horizon,
                budget=args.budget,
                cem_samples=args.cem_samples,
                cem_steps=args.cem_steps,
                seed=args.seed,
                device=dev,
            )
            mosaic_by_lv[lv] = vid_info["mosaic_frames"]
            print(f"[grid9-{lv}] Recorded SOLVED videos -> {vid_info['mp4_paths']}", flush=True)

    if args.record_videos and mosaic_by_lv:
        mosaic_p = build_grid9_mosaic_video(mosaic_by_lv, out_dir / "videos" / "grid9_all6_mosaic.mp4")
        print(f"[grid9] Saved 2x3 All-6 Mosaic Video -> {mosaic_p}", flush=True)

    board = format_grid9_leaderboard(all_res)
    print("\n" + board, flush=True)
    (out_dir / "grid9_leaderboard.txt").write_text(board + "\n")


if __name__ == "__main__":
    main()
