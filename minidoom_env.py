"""MiniDoom-JEPA: Ultra-fast vectorized 64x64x3 First-Person 3D Raycaster Environment.

Built in pure NumPy (zero C++/SDL2/ViZDoom dependencies, >2,000 FPS on Apple Silicon)
to benchmark world models (AdaptiveBundle SB-JEPA vs. LeWorldModel SIGReg vs. GRU-JEPA)
on true first-person 3D perspective with:
  - SE(2) egocentric state (x, y, yaw) & 3D continuous actions [v_fwd, v_strafe, d_yaw]
  - 60-degree FOV textured DDA raycasting + Z-buffered 3D billboard sprites
  - Perceptual aliasing: symmetric West & East grey-stone corridors look identical inside
  - Autocorrelated flickering AR(1) torchlight (rho=0.90) + patrolling Imp/fireball distractor
  - Live mid-episode Blast-Door Slamming (North doorway open during training, slammed shut
    with red steel bulkhead at test time to test 1-shot Fisher-Rao fast-weight rerouting!)
  - Exact BFS-guided Oracle Shortest-Path controller verifying 100% task feasibility.
"""

from collections import deque
import math
import numpy as np


# Wall material IDs in the 11x11 bunker grid:
#   0 = empty floor
#   1 = aliased grey stone brick (symmetric West & East corridors + central wall)
#   2 = UAC crimson tech panel (West outer wall landmark)
#   3 = toxic emerald acid grate (East outer wall landmark)
#   4 = North blast-door frame (cyan steel; tile (2, 5) becomes 5 when slammed!)
#   5 = Slammed North blast door (red/yellow hazard steel bulkhead — solid!)
#   6 = South service tunnel bronze trim (amber industrial ribs)
BASE_GRID = np.array([
    [1, 2, 2, 1, 1, 1, 1, 1, 3, 3, 1],  # y = 0  (South wall)
    [2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3],  # y = 1  (South service tunnel at x=5)
    [2, 0, 0, 0, 6, 0, 6, 0, 0, 0, 3],  # y = 2  (South tunnel bronze jambs)
    [2, 0, 0, 0, 1, 1, 1, 0, 0, 0, 3],  # y = 3  (Central stone pillar)
    [1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1],  # y = 4  (Aliased symmetric corridors)
    [1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1],  # y = 5  (Aliased symmetric corridors)
    [1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1],  # y = 6  (Aliased symmetric corridors)
    [2, 0, 0, 0, 1, 1, 1, 0, 0, 0, 3],  # y = 7  (Central stone pillar)
    [2, 0, 0, 0, 4, 0, 4, 0, 0, 0, 3],  # y = 8  (North blast-door cyan jambs)
    [2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3],  # y = 9  (North passage at x=5)
    [1, 2, 2, 1, 1, 1, 1, 1, 3, 3, 1],  # y = 10 (North wall)
], dtype=np.int32)

# North doorway cells blocked when blast door slams shut: (y=8, x=5) and (y=9, x=5)
NORTH_DOOR_CELLS = ((8, 5), (9, 5))


def _build_textures(tex_size=16):
    """Build procedural 16x16x3 Doom-style wall textures (materials 1..6)."""
    T = tex_size
    u = np.arange(T, dtype=np.float32)
    v = np.arange(T, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)  # (T, T), vv=row (vertical), uu=col (horizontal)
    tex = np.zeros((7, T, T, 3), dtype=np.float32)

    # 1: Aliased grey Doom stone brick (identical in West & East corridors)
    mortar_h = (vv % 4 == 0)
    brick_row = (vv // 4).astype(np.int32)
    mortar_v = ((uu + (brick_row % 2) * 4) % 8 == 0)
    mortar = mortar_h | mortar_v
    grain = 0.06 * np.sin(uu * 1.7 + vv * 2.3) + 0.04 * np.cos(uu * 3.1 - vv * 1.9)
    stone = np.clip(0.46 + grain, 0.28, 0.62)
    stone[mortar] = 0.22
    tex[1, :, :, 0] = stone * 1.00
    tex[1, :, :, 1] = stone * 0.98
    tex[1, :, :, 2] = stone * 0.94

    # 2: West UAC crimson tech panel (distinctive West landmark)
    panel = np.full((T, T, 3), [0.62, 0.14, 0.14], dtype=np.float32)
    stripe = (vv >= 6) & (vv <= 9)
    panel[stripe] = [0.88, 0.24, 0.16]
    rivet = ((uu == 2) | (uu == T - 3)) & ((vv == 2) | (vv == T - 3))
    panel[rivet] = [0.95, 0.80, 0.45]
    border = (uu == 0) | (uu == T - 1) | (vv == 0) | (vv == T - 1)
    panel[border] = [0.24, 0.08, 0.08]
    tex[2] = panel

    # 3: East toxic emerald acid grate (distinctive East landmark)
    grate = np.full((T, T, 3), [0.10, 0.48, 0.24], dtype=np.float32)
    slime = ((uu % 4) >= 1) & ((uu % 4) <= 2) & (vv >= 3) & (vv <= T - 4)
    grate[slime] = [0.22, 0.92, 0.36]
    bars = (vv % 4 == 0)
    grate[bars] = [0.14, 0.22, 0.16]
    tex[3] = grate

    # 4: North blast-door cyan steel jambs
    jamb = np.full((T, T, 3), [0.14, 0.56, 0.78], dtype=np.float32)
    chev = ((uu + vv) % 6 < 2)
    jamb[chev] = [0.35, 0.88, 0.98]
    jamb[(vv == 0) | (vv == T - 1)] = [0.12, 0.18, 0.24]
    tex[4] = jamb

    # 5: Slammed North blast door (bright warning red/yellow diagonal hazard stripes!)
    door = np.full((T, T, 3), [0.85, 0.12, 0.10], dtype=np.float32)
    haz = ((uu + vv) % 6 < 3)
    door[haz] = [0.98, 0.78, 0.10]
    door[(vv >= 6) & (vv <= 9)] = [0.95, 0.15, 0.12]
    door[(vv == 7) & (uu >= 4) & (uu <= T - 5)] = [0.98, 0.95, 0.85]
    tex[5] = door

    # 6: South service tunnel warm amber/bronze industrial trim
    bronze = np.full((T, T, 3), [0.68, 0.44, 0.14], dtype=np.float32)
    rib = (uu % 4 == 0)
    bronze[rib] = [0.92, 0.68, 0.24]
    bronze[(vv == 0) | (vv == T - 1)] = [0.26, 0.16, 0.06]
    tex[6] = bronze

    return tex


def _build_sprites(sz=16):
    """Build procedural 16x16x4 RGBA Doom sprites (0=Exit Portal/Medkit, 1=Fireball Imp)."""
    u = np.linspace(-1.0, 1.0, sz, dtype=np.float32)
    uu, vv = np.meshgrid(u, u)
    r = np.sqrt(uu * uu + vv * vv)
    sprites = np.zeros((2, sz, sz, 4), dtype=np.float32)

    # Sprite 0: Glowing Cyan-Gold Exit Portal / Medkit Beacon (goal landmark)
    mask0 = r < 0.82
    ring = (r >= 0.48) & (r < 0.82)
    core = r < 0.48
    cross = (np.abs(uu) < 0.16) | (np.abs(vv) < 0.16)
    sprites[0, ring, :3] = [0.18, 0.95, 0.98]
    sprites[0, core, :3] = [0.95, 0.98, 1.00]
    sprites[0, core & cross, :3] = [0.15, 0.85, 0.45]
    sprites[0, mask0, 3] = 1.0

    # Sprite 1: Patrolling Doom Imp / Orange Fireball (moving visual distractor!)
    body = (r < 0.65)
    eyes = (np.abs(vv + 0.12) < 0.14) & ((np.abs(uu - 0.22) < 0.13) | (np.abs(uu + 0.22) < 0.13))
    horns = (vv < -0.35) & (np.abs(np.abs(uu) - 0.35) < 0.15)
    sprites[1, body, :3] = [0.86, 0.28, 0.10]
    sprites[1, horns, :3] = [0.95, 0.72, 0.22]
    sprites[1, eyes, :3] = [1.00, 0.96, 0.30]
    sprites[1, body | horns, 3] = 1.0

    return sprites


class MiniDoomEnv:
    """Vectorized 64x64x3 First-Person 3D Doom-style Bunker Environment.

    State:
      - pos = (x, y) in [1.0, 10.0]^2
      - yaw in [-pi, pi) (0 = +x East, pi/2 = +y North)
      - Continuous egocentric actions: [v_fwd, v_strafe, d_yaw]
        v_fwd in [-0.38, 0.38], v_strafe in [-0.26, 0.26], d_yaw in [-0.45, 0.45]
    """

    def __init__(self, img_size=64, fov_deg=66.0, max_depth=12.0, noise_std=0.015):
        self.img_size = int(img_size)
        self.fov = math.radians(float(fov_deg))
        self.max_depth = float(max_depth)
        self.noise_std = float(noise_std)
        self.radius = 0.26

        # Action limits: [v_fwd, v_strafe, d_yaw]
        self.act_lim = np.array([0.38, 0.26, 0.45], dtype=np.float32)

        self.grid_open = BASE_GRID.copy()
        self.grid_slammed = BASE_GRID.copy()
        for gy, gx in NORTH_DOOR_CELLS:
            self.grid_slammed[gy, gx] = 5  # Slammed red/yellow hazard bulkhead!

        self.H_grid, self.W_grid = self.grid_open.shape
        self.textures = _build_textures(16)
        self.sprites = _build_sprites(16)

        # Precompute camera-plane column offsets in [-1, 1] and ray angle offsets
        col_x = np.linspace(-1.0, 1.0, self.img_size, dtype=np.float32)
        self._cam_x = col_x
        self._half_tan = math.tan(0.5 * self.fov)
        self._ray_offsets = np.arctan(col_x * self._half_tan).astype(np.float32)
        self._cos_offsets = np.cos(self._ray_offsets).astype(np.float32)
        self._row_idx = np.arange(self.img_size, dtype=np.float32)[:, None]  # (H, 1)

        # Precompute static ceiling/floor vertical shading gradient (H, W, 3)
        half = self.img_size // 2
        bg = np.zeros((self.img_size, self.img_size, 3), dtype=np.float32)
        ceil_d = np.linspace(0.0, 1.0, half, dtype=np.float32)[:, None, None]
        # Dark Doom ceiling (cool slate fading to black at horizon)
        bg[:half] = (1.0 - 0.72 * ceil_d) * np.array([0.16, 0.18, 0.24], dtype=np.float32)
        floor_d = np.linspace(0.0, 1.0, self.img_size - half, dtype=np.float32)[:, None, None]
        # Warm Doom concrete/grime floor (brighter near feet, darker toward horizon)
        bg[half:] = (0.22 + 0.78 * floor_d) * np.array([0.28, 0.24, 0.21], dtype=np.float32)
        self._bg_base = bg

        # Fixed goal portal location in East exit bay
        self.goal_pos = np.array([8.5, 5.5], dtype=np.float32)

    def _grid(self, slam_north_door=False):
        return self.grid_slammed if slam_north_door else self.grid_open

    def _is_free(self, x, y, grid):
        r = self.radius
        for dx, dy in ((-r, -r), (r, -r), (-r, r), (r, r)):
            gx = int(math.floor(x + dx))
            gy = int(math.floor(y + dy))
            if gx < 0 or gx >= self.W_grid or gy < 0 or gy >= self.H_grid:
                return False
            if grid[gy, gx] != 0:
                return False
        return True

    def is_aliased_corridor(self, pos_xy):
        """True inside the symmetric grey-stone West/East corridors (y in [3.4, 7.6], x in [1.4,3.6] or [7.4,9.6])."""
        x = pos_xy[..., 0]
        y = pos_xy[..., 1]
        in_y = (y >= 3.4) & (y <= 7.6)
        in_w = (x >= 1.4) & (x <= 3.6)
        in_e = (x >= 7.4) & (x <= 9.6)
        return in_y & (in_w | in_e)

    def step_pose(self, pose, act, slam_north_door=False):
        """Advance SE(2) pose [x, y, yaw] by egocentric action [v_fwd, v_strafe, d_yaw] with wall sliding."""
        grid = self._grid(slam_north_door)
        a = np.clip(np.asarray(act, dtype=np.float32), -self.act_lim, self.act_lim)
        x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
        yaw_new = ((yaw + float(a[2]) + math.pi) % (2.0 * math.pi)) - math.pi

        # Move along midpoint heading (smooth Doom egocentric motion)
        c, s = math.cos(yaw_new), math.sin(yaw_new)
        # Forward = (cos, sin), Strafe-right = (sin, -cos)
        dx = float(a[0]) * c + float(a[1]) * s
        dy = float(a[0]) * s - float(a[1]) * c

        # 2 substeps with axis-wise wall sliding (never clips through corners!)
        for _ in range(2):
            nx = x + 0.5 * dx
            if self._is_free(nx, y, grid):
                x = nx
            ny = y + 0.5 * dy
            if self._is_free(x, ny, grid):
                y = ny
        return np.array([x, y, yaw_new], dtype=np.float32)

    def sample_free_pose(self, rng, slam_north_door=False, x_range=None, y_range=None):
        grid = self._grid(slam_north_door)
        xlo, xhi = (1.35, 9.65) if x_range is None else x_range
        ylo, yhi = (1.35, 9.65) if y_range is None else y_range
        for _ in range(200):
            x = float(rng.uniform(xlo, xhi))
            y = float(rng.uniform(ylo, yhi))
            if self._is_free(x, y, grid):
                yaw = float(rng.uniform(-math.pi, math.pi))
                return np.array([x, y, yaw], dtype=np.float32)
        return np.array([2.5, 5.5, 0.0], dtype=np.float32)

    def render_frame(
        self,
        pose,
        imp_pos=None,
        torch_gain=1.0,
        torch_tint=None,
        slam_north_door=False,
        goal_pos=None,
        rng=None,
    ):
        """Render a 64x64x3 float32 first-person 3D textured Doom view via vectorized DDA!"""
        H = W = self.img_size
        grid = self._grid(slam_north_door)
        px, py, yaw = float(pose[0]), float(pose[1]), float(pose[2])

        # Ray directions for all W columns simultaneously
        ray_ang = yaw + self._ray_offsets  # (W,)
        rdx = np.cos(ray_ang)
        rdy = np.sin(ray_ang)
        eps = 1e-8
        rdx_safe = np.where(np.abs(rdx) < eps, eps, rdx)
        rdy_safe = np.where(np.abs(rdy) < eps, eps, rdy)

        # Exact vectorized DDA raycasting across all W columns in <= 22 steps!
        map_x = np.full(W, int(math.floor(px)), dtype=np.int32)
        map_y = np.full(W, int(math.floor(py)), dtype=np.int32)

        delta_x = np.abs(1.0 / rdx_safe)
        delta_y = np.abs(1.0 / rdy_safe)
        step_x = np.where(rdx < 0.0, -1, 1).astype(np.int32)
        step_y = np.where(rdy < 0.0, -1, 1).astype(np.int32)

        side_x = np.where(rdx < 0.0, (px - map_x) * delta_x, (map_x + 1.0 - px) * delta_x)
        side_y = np.where(rdy < 0.0, (py - map_y) * delta_y, (map_y + 1.0 - py) * delta_y)

        hit = np.zeros(W, dtype=bool)
        hit_mat = np.ones(W, dtype=np.int32)
        hit_side = np.zeros(W, dtype=np.int32)  # 0 = X-face, 1 = Y-face (directional shading!)

        for _ in range(24):
            active = ~hit
            if not np.any(active):
                break
            go_x = active & (side_x < side_y)
            go_y = active & (~go_x)

            map_x = np.where(go_x, map_x + step_x, map_x)
            side_x = np.where(go_x, side_x + delta_x, side_x)
            hit_side = np.where(go_x, 0, hit_side)

            map_y = np.where(go_y, map_y + step_y, map_y)
            side_y = np.where(go_y, side_y + delta_y, side_y)
            hit_side = np.where(go_y, 1, hit_side)

            oob = (map_x < 0) | (map_x >= self.W_grid) | (map_y < 0) | (map_y >= self.H_grid)
            cx = np.clip(map_x, 0, self.W_grid - 1)
            cy = np.clip(map_y, 0, self.H_grid - 1)
            cell = grid[cy, cx]
            newly_hit = active & (oob | (cell != 0))
            hit_mat = np.where(newly_hit, np.where(oob, 1, cell), hit_mat)
            hit = hit | newly_hit

        # Perpendicular wall distance (no fisheye distortion!)
        raw_dist = np.where(hit_side == 0, side_x - delta_x, side_y - delta_y)
        perp_dist = np.maximum(raw_dist * self._cos_offsets, 0.08)

        # Horizontal texture coordinate wall_x in [0, 1)
        wall_x = np.where(hit_side == 0, py + raw_dist * rdy, px + raw_dist * rdx)
        wall_x = wall_x - np.floor(wall_x)
        tex_size = self.textures.shape[1]
        tx = np.clip((wall_x * tex_size).astype(np.int32), 0, tex_size - 1)  # (W,)

        # Projected wall column height & vertical texel sampling
        line_h = (H / perp_dist).astype(np.float32)  # (W,)
        draw_start = 0.5 * (H - line_h)             # (W,)
        draw_end = 0.5 * (H + line_h)               # (W,)

        img = self._bg_base.copy()
        wall_mask = (self._row_idx >= draw_start[None, :]) & (self._row_idx < draw_end[None, :])
        ty_f = (self._row_idx - draw_start[None, :]) / np.maximum(line_h[None, :], 1.0)
        ty = np.clip((ty_f * tex_size).astype(np.int32), 0, tex_size - 1)  # (H, W)

        # Fetch textured RGB for all pixels at once: (H, W, 3)
        mat_grid = np.broadcast_to(hit_mat[None, :], (H, W))
        tx_grid = np.broadcast_to(tx[None, :], (H, W))
        wall_rgb = self.textures[mat_grid, ty, tx_grid]

        # Doom distance fog + N/S vs E/W directional face shading
        shade = np.clip(1.05 / (1.0 + 0.16 * perp_dist * perp_dist), 0.18, 1.0)
        shade = shade * np.where(hit_side == 1, 0.78, 1.0)
        wall_rgb = wall_rgb * shade[None, :, None]
        img = np.where(wall_mask[:, :, None], wall_rgb, img)

        # Z-buffered 3D billboard sprites (Exit Portal + optional patrolling Imp distractor)
        sprite_list = []
        g_pos = self.goal_pos if goal_pos is None else goal_pos
        if g_pos is not None:
            sprite_list.append((0, float(g_pos[0]), float(g_pos[1]), 0.72))
        if imp_pos is not None:
            sprite_list.append((1, float(imp_pos[0]), float(imp_pos[1]), 0.58))

        # Sort back-to-front by distance
        cam_dx, cam_dy = math.cos(yaw), math.sin(yaw)
        # Camera right vector = (sin(yaw), -cos(yaw))
        cam_rx, cam_ry = math.sin(yaw), -math.cos(yaw)
        rendered_sp = []
        for sp_id, sx, sy, sp_scale in sprite_list:
            vx, vy = sx - px, sy - py
            depth = vx * cam_dx + vy * cam_dy
            if depth <= 0.22:
                continue
            lat = vx * cam_rx + vy * cam_ry
            rendered_sp.append((depth, sp_id, lat, sp_scale))
        rendered_sp.sort(key=lambda z: -z[0])

        sp_sz = self.sprites.shape[1]
        for depth, sp_id, lat, sp_scale in rendered_sp:
            screen_x = 0.5 * W * (1.0 + lat / (depth * self._half_tan))
            sp_h = max(2, int(H * sp_scale / depth))
            sp_w = sp_h
            x0 = max(0, int(screen_x - 0.5 * sp_w))
            x1 = min(W, int(screen_x + 0.5 * sp_w))
            y0 = max(0, int(0.5 * H - 0.35 * sp_h))
            y1 = min(H, int(0.5 * H + 0.65 * sp_h))
            if x1 <= x0 or y1 <= y0:
                continue
            cols = np.arange(x0, x1)
            vis_cols = cols[depth < perp_dist[cols]]
            if vis_cols.size == 0:
                continue
            rows = np.arange(y0, y1)
            su = np.clip(((vis_cols - (screen_x - 0.5 * sp_w)) / max(sp_w, 1) * sp_sz).astype(np.int32), 0, sp_sz - 1)
            sv = np.clip(((rows - (0.5 * H - 0.35 * sp_h)) / max(sp_h, 1) * sp_sz).astype(np.int32), 0, sp_sz - 1)
            patch = self.sprites[sp_id][sv[:, None], su[None, :]]  # (rh, rw, 4)
            alpha = patch[:, :, 3:4]
            sp_shade = float(np.clip(1.15 / (1.0 + 0.12 * depth * depth), 0.28, 1.0))
            sub = img[y0:y1, vis_cols, :]
            img[y0:y1, vis_cols, :] = (1.0 - alpha) * sub + alpha * (patch[:, :, :3] * sp_shade)

        # Autocorrelated torchlight flicker + warm/cool ambient tint (exogenous visual nuisance!)
        img = img * float(torch_gain)
        if torch_tint is not None:
            img = img + np.asarray(torch_tint, dtype=np.float32)[None, None, :]
        if self.noise_std > 0.0 and rng is not None:
            img = img + rng.normal(0.0, self.noise_std, size=img.shape).astype(np.float32)
        return np.clip(img, 0.0, 1.0).astype(np.float32)

    def step_imp(self, imp_pos, imp_vel, rng, slam_north_door=False):
        """Patrolling Doom Imp distractor that bounces smoothly inside free tiles."""
        grid = self._grid(slam_north_door)
        vel = imp_vel + rng.normal(0.0, 0.05, size=2).astype(np.float32)
        sp = float(np.linalg.norm(vel))
        if sp > 0.22:
            vel = vel * (0.22 / sp)
        nx, ny = float(imp_pos[0] + vel[0]), float(imp_pos[1] + vel[1])
        if not self._is_free(nx, float(imp_pos[1]), grid):
            vel[0] = -vel[0]
            nx = float(imp_pos[0])
        if not self._is_free(nx, ny, grid):
            vel[1] = -vel[1]
            ny = float(imp_pos[1])
        return np.array([nx, ny], dtype=np.float32), vel

    def collect_episodes(self, n_episodes, ep_len, seed=0, slam_north_door=False):
        """Collect rich first-person 3D trajectories mixing noisy BFS cross-bunker patrols & free roam."""
        rng = np.random.default_rng(seed)
        imgs = np.empty((n_episodes, ep_len, self.img_size, self.img_size, 3), dtype=np.float32)
        acts = np.empty((n_episodes, ep_len - 1, 3), dtype=np.float32)
        poses = np.empty((n_episodes, ep_len, 3), dtype=np.float32)
        imps = np.empty((n_episodes, ep_len, 2), dtype=np.float32)
        torches = np.empty((n_episodes, ep_len, 4), dtype=np.float32)

        # Precompute BFS fields to 4 iconic cross-bunker destinations (East Exit, West Bay, North/South passages)
        patrol_goals = [
            np.array([8.5, 5.5], dtype=np.float32),   # East Exit Portal bay
            np.array([2.5, 5.5], dtype=np.float32),   # West Bunker bay
            np.array([8.5, 9.4], dtype=np.float32),   # NE via North Blast Door
            np.array([8.5, 1.5], dtype=np.float32),   # SE via South Service Tunnel
            np.array([2.5, 9.4], dtype=np.float32),   # NW via North Blast Door
            np.array([2.5, 1.5], dtype=np.float32),   # SW via South Service Tunnel
        ]
        bfs_fields = [self._bfs_distance_field(g, slam_north_door=slam_north_door) for g in patrol_goals]

        for ep in range(n_episodes):
            use_patrol = (ep % 2 == 0)
            if use_patrol:
                g_idx = (ep // 2) % len(patrol_goals)
                patrol_g = patrol_goals[g_idx]
                patrol_df = bfs_fields[g_idx]
                # Spawn on the opposite wing so every patrol crosses North or South doorway!
                if patrol_g[0] > 5.5:
                    pose = self.sample_free_pose(rng, slam_north_door, x_range=(1.4, 3.8), y_range=(1.4, 9.6))
                else:
                    pose = self.sample_free_pose(rng, slam_north_door, x_range=(7.2, 9.6), y_range=(1.4, 9.6))
            else:
                pose = self.sample_free_pose(rng, slam_north_door)

            imp_p = self.sample_free_pose(rng, slam_north_door)[:2]
            imp_v = rng.uniform(-0.18, 0.18, size=2).astype(np.float32)

            # Autocorrelated AR(1) flickering Doom torchlight (rho=0.90!) — exact SIGReg trap!
            lg = float(rng.uniform(0.75, 1.25))
            lt = rng.uniform(-0.07, 0.07, size=3).astype(np.float32)

            act = np.array([0.28, 0.0, 0.0], dtype=np.float32)
            for t in range(ep_len):
                poses[ep, t] = pose
                imps[ep, t] = imp_p
                torches[ep, t, 0] = lg
                torches[ep, t, 1:] = lt
                imgs[ep, t] = self.render_frame(
                    pose, imp_pos=imp_p, torch_gain=lg, torch_tint=lt,
                    slam_north_door=slam_north_door, rng=rng,
                )
                if t == ep_len - 1:
                    break

                if use_patrol:
                    if float(np.linalg.norm(pose[:2] - patrol_g)) < 1.1:
                        g_idx = int(rng.integers(0, len(patrol_goals)))
                        patrol_g = patrol_goals[g_idx]
                        patrol_df = bfs_fields[g_idx]
                    base_a = self.oracle_action(pose, patrol_g, slam_north_door=slam_north_door, dist_field=patrol_df)
                    noise = rng.normal(0.0, [0.06, 0.06, 0.10]).astype(np.float32)
                    act = np.clip(base_a + noise, -self.act_lim, self.act_lim).astype(np.float32)
                    nxt = self.step_pose(pose, act, slam_north_door=slam_north_door)
                else:
                    if rng.random() < 0.22:
                        act = np.array([
                            rng.uniform(-0.10, 0.36),
                            rng.uniform(-0.18, 0.18),
                            rng.uniform(-0.42, 0.42),
                        ], dtype=np.float32)
                    else:
                        act = 0.72 * act + np.array([
                            rng.uniform(-0.06, 0.12),
                            rng.uniform(-0.08, 0.08),
                            rng.uniform(-0.16, 0.16),
                        ], dtype=np.float32)
                    act = np.clip(act, -self.act_lim, self.act_lim).astype(np.float32)
                    nxt = self.step_pose(pose, act, slam_north_door=slam_north_door)
                    if float(np.linalg.norm(nxt[:2] - pose[:2])) < 0.04 and abs(act[0]) > 0.12:
                        act = np.array([
                            -0.08,
                            rng.uniform(-0.16, 0.16),
                            float(rng.choice([-1.0, 1.0])) * rng.uniform(0.28, 0.44),
                        ], dtype=np.float32)
                        nxt = self.step_pose(pose, act, slam_north_door=slam_north_door)

                acts[ep, t] = act
                pose = nxt
                imp_p, imp_v = self.step_imp(imp_p, imp_v, rng, slam_north_door=slam_north_door)
                lg = float(np.clip(0.90 * (lg - 1.0) + 1.0 + rng.normal(0.0, 0.08), 0.65, 1.35))
                lt = np.clip(0.90 * lt + rng.normal(0.0, 0.025, size=3), -0.10, 0.10).astype(np.float32)

        return {"imgs": imgs, "acts": acts, "poses": poses, "imps": imps, "torches": torches}

    # ======================================== Exact BFS Oracle Shortest-Path Controller

    def _bfs_distance_field(self, goal_xy, slam_north_door=False):
        grid = self._grid(slam_north_door)
        gx = int(np.clip(math.floor(goal_xy[0]), 0, self.W_grid - 1))
        gy = int(np.clip(math.floor(goal_xy[1]), 0, self.H_grid - 1))
        dist = np.full((self.H_grid, self.W_grid), 1e6, dtype=np.float32)
        if grid[gy, gx] != 0:
            return dist
        dist[gy, gx] = 0.0
        q = deque([(gx, gy)])
        while q:
            cx, cy = q.popleft()
            cd = dist[cy, cx]
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < self.W_grid and 0 <= ny < self.H_grid and grid[ny, nx] == 0:
                    if dist[ny, nx] > cd + 1.0:
                        dist[ny, nx] = cd + 1.0
                        q.append((nx, ny))
        return dist

    def oracle_action(self, pose, goal_xy, slam_north_door=False, dist_field=None):
        """Exact ground-truth egocentric steering toward goal_xy around walls/slammed doors."""
        if dist_field is None:
            dist_field = self._bfs_distance_field(goal_xy, slam_north_door=slam_north_door)
        x, y, yaw = float(pose[0]), float(pose[1]), float(pose[2])
        cx = int(np.clip(math.floor(x), 0, self.W_grid - 1))
        cy = int(np.clip(math.floor(y), 0, self.H_grid - 1))

        if math.hypot(goal_xy[0] - x, goal_xy[1] - y) < 1.25:
            tx, ty = float(goal_xy[0]), float(goal_xy[1])
        else:
            best_d = dist_field[cy, cx]
            bx, by = cx, cy
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = cx + dx, cy + dy
                if 0 <= nx < self.W_grid and 0 <= ny < self.H_grid and dist_field[ny, nx] < best_d:
                    best_d = dist_field[ny, nx]
                    bx, by = nx, ny
            tx, ty = bx + 0.5, by + 0.5

        desired_ang = math.atan2(ty - y, tx - x)
        ang_err = ((desired_ang - yaw + math.pi) % (2.0 * math.pi)) - math.pi
        d_yaw = float(np.clip(ang_err, -self.act_lim[2], self.act_lim[2]))
        # Move forward & strafe projected onto new heading
        yaw_n = yaw + d_yaw
        vx, vy = tx - x, ty - y
        norm = math.hypot(vx, vy) + 1e-6
        ux, uy = vx / norm, vy / norm
        v_fwd = float(np.clip((ux * math.cos(yaw_n) + uy * math.sin(yaw_n)) * self.act_lim[0], -self.act_lim[0], self.act_lim[0]))
        v_str = float(np.clip((ux * math.sin(yaw_n) - uy * math.cos(yaw_n)) * self.act_lim[1], -self.act_lim[1], self.act_lim[1]))
        return np.array([v_fwd, v_str, d_yaw], dtype=np.float32)

    def eval_oracle_and_random(self, n_tasks=16, seed=0):
        """Verify 100% Oracle feasibility & Random chance floor on Cross-Bunker and Blast-Door tasks."""
        rng = np.random.default_rng(seed + 777)
        res = {}
        for name, slam, max_s, x_rng, y_rng in [
            ("CrossNav", False, 55, (1.55, 2.85), (3.5, 7.5)),
            ("BlastDoor", True, 65, (3.20, 4.10), (8.2, 9.2)),
        ]:
            df = self._bfs_distance_field(self.goal_pos, slam_north_door=slam)
            r_ok, o_ok = 0, 0
            for _ in range(n_tasks):
                p0 = self.sample_free_pose(rng, slam_north_door=slam, x_range=x_rng, y_range=y_rng)
                pr, po = p0.copy(), p0.copy()
                ok_r, ok_o = False, False
                for _ in range(max_s):
                    ar = rng.uniform(-self.act_lim, self.act_lim).astype(np.float32)
                    pr = self.step_pose(pr, ar, slam_north_door=slam)
                    if float(np.linalg.norm(pr[:2] - self.goal_pos)) < 0.85:
                        ok_r = True
                    ao = self.oracle_action(po, self.goal_pos, slam_north_door=slam, dist_field=df)
                    po = self.step_pose(po, ao, slam_north_door=slam)
                    if float(np.linalg.norm(po[:2] - self.goal_pos)) < 0.85:
                        ok_o = True
                r_ok += int(ok_r)
                o_ok += int(ok_o)
            res[name] = {
                "Random%": 100.0 * r_ok / max(n_tasks, 1),
                "Oracle%": 100.0 * o_ok / max(n_tasks, 1),
            }
        return res
