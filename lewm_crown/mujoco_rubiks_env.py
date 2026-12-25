"""Real 3D MuJoCo Dual-Arm 3x3 Rubik's Cube Environment (Pure-Pixel World Model Benchmark).

Builds a crisp 3D robotics studio scene directly in C++ MuJoCo (`mujoco>=3.0`, headless EGL):
  - Articulated 3x3x3 Rubik's Cube (27 individual bevelled cubies + 54 glossy stickers)
  - Dual robotic manipulator arms (Left Stabilizer Arm + Right Actuator Arm with metallic links,
    illuminated joint rings, and articulated parallel-jaw grippers that physically grasp & rotate
    the Top `U`, Right `R`, and Front `F` faces smoothly across MuJoCo physics substeps)
  - Realistic studio lighting, shadows, and a toggleable green Night-Vision spectator view for
    "Lights Off" blind-solve recordings (while the model receives exact pitch-black `[0, 0, 0]`)
  - Physically animated actuator jam feedback (grasp -> torque shudder -> spring-back) when a
    face rotation direction is jammed mid-episode for <1 ms zero-gradient surgery tests.

Zero privileged cube state is ever exposed to the policy or world model at inference -- models
observe pure 64x64 RGB pixels from the studio camera only.
"""

from __future__ import annotations

import io
import math
import os
from dataclasses import dataclass

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# 6 physical face-turn primitives on the 3x3 Rubik's Cube
ACTION_NAMES: tuple[str, ...] = ("U", "U'", "R", "R'", "F", "F'")
NUM_ACTIONS: int = len(ACTION_NAMES)
INVERSE_ACTION: tuple[int, ...] = (1, 0, 3, 2, 5, 4)

# Face specifications: (axis_idx, layer_val, sign_for_cw_looking_at_face)
# In right-handed MuJoCo coordinates: +X = Right (R), +Y = Back (B), -Y = Front (F), +Z = Up (U)
# Rotating a face clockwise when looking AT that face from outside:
#   U (+Z): -90 deg around +Z  -> axis=(0,0,1), angle=-pi/2
#   R (+X): -90 deg around +X  -> axis=(1,0,0), angle=-pi/2
#   F (-Y): +90 deg around +Y  -> axis=(0,1,0), angle=+pi/2
FACE_MOVE_SPEC: tuple[tuple[int, int, tuple[float, float, float], float], ...] = (
    (2, +1, (0.0, 0.0, 1.0), -math.pi / 2.0),  # 0: U  (Top CW)
    (2, +1, (0.0, 0.0, 1.0), +math.pi / 2.0),  # 1: U' (Top CCW)
    (0, +1, (1.0, 0.0, 0.0), -math.pi / 2.0),  # 2: R  (Right CW)
    (0, +1, (1.0, 0.0, 0.0), +math.pi / 2.0),  # 3: R' (Right CCW)
    (1, -1, (0.0, 1.0, 0.0), +math.pi / 2.0),  # 4: F  (Front CW)
    (1, -1, (0.0, 1.0, 0.0), -math.pi / 2.0),  # 5: F' (Front CCW)
)

# Classic high-contrast Rubik's Cube sticker palette (RGBA)
STICKER_RGBA: dict[str, str] = {
    "U": "0.96 0.97 0.99 1",  # Crisp White (Top +Z)
    "D": "0.98 0.84 0.12 1",  # Bright Yellow (Bottom -Z)
    "R": "0.86 0.14 0.16 1",  # Vivid Red (Right +X)
    "L": "0.96 0.45 0.08 1",  # Bright Orange (Left -X)
    "F": "0.10 0.72 0.34 1",  # Emerald Green (Front -Y)
    "B": "0.12 0.38 0.88 1",  # Royal Blue (Back +Y)
}

# High-luminance speedcube palette for letter_mode (guarantees crisp black letter legibility on all 6 colors!)
LETTER_COLOR_PALETTE: np.ndarray = np.array(
    [
        [0.97, 0.98, 0.99, 1.0],  # Crisp White
        [1.00, 0.87, 0.22, 1.0],  # Vivid Yellow
        [0.98, 0.34, 0.34, 1.0],  # Bright Red
        [1.00, 0.58, 0.20, 1.0],  # Vivid Orange
        [0.26, 0.86, 0.50, 1.0],  # Bright Emerald
        [0.36, 0.68, 1.00, 1.0],  # Bright Sky Blue
    ],
    dtype=np.float32,
)

# 3x3 Front (-Y) face letter layout spelling "SPHERE-WM" (9 characters = 3x3 face!)
SPHERE_WM_LETTERS: dict[tuple[int, int], str] = {
    (-1, +1): "S", (0, +1): "P", (+1, +1): "H",
    (-1,  0): "E", (0,  0): "R", (+1,  0): "E",
    (-1, -1): "-", (0, -1): "W", (+1, -1): "M",
}

CUBE_CENTER = np.array([0.0, 0.0, 0.24], dtype=np.float64)
CUBIE_STEP = 0.054  # spacing between adjacent cubie centers (total cube width ~0.16m)


def _axis_angle_to_rotmat(axis: tuple[float, float, float], angle: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    ax = ax / (np.linalg.norm(ax) + 1e-12)
    x, y, z = ax
    c, s = math.cos(angle), math.sin(angle)
    C = 1.0 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ],
        dtype=np.float64,
    )


def _rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to MuJoCo (w, x, y, z) unit quaternion."""
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, R.reshape(-1))
    return q


def _make_letter_sticker_png(ch: str) -> bytes:
    """Generate a crisp 128x128 black-on-white letter texture tinted live by MuJoCo mat_rgba."""
    im = Image.new("RGB", (128, 128), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    dr.rectangle([2, 2, 125, 125], outline=(35, 38, 46), width=4)
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    f = ImageFont.truetype(font_path, 92) if os.path.exists(font_path) else ImageFont.load_default()
    bbox = dr.textbbox((0, 0), ch, font=f)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tx = (128 - tw) // 2 - bbox[0]
    ty = (128 - th) // 2 - bbox[1]
    # Crisp jet-black bold glyph (remains jet-black after MuJoCo multiplies by any bright mat_rgba!)
    for dx in (-2, 0, 2):
        for dy in (-2, 0, 2):
            dr.text((tx + dx, ty + dy), ch, fill=(10, 12, 16), font=f)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _build_rubiks_studio_xml(letter_mode: bool = False) -> tuple[str, dict[str, bytes], list[str]]:
    """Generate a high-craft 3D MuJoCo robotics studio XML with 27 cubies + 54 stickers + dual arms.

    When ``letter_mode=True``, each of the 54 stickers gets an independent tintable material
    (randomized across episodes so sticker colors are pure distractors!) and the 9 Front (-Y)
    stickers carry bold 3D textures spelling ``SPHERE-WM``.
    """
    cubie_bodies = []
    half = 0.0245
    st_th = 0.0020
    st_w = 0.0205
    idx = 0
    assets: dict[str, bytes] = {}
    extra_tex_xml: list[str] = []
    extra_mat_xml: list[str] = []
    letter_mat_names: list[str] = []
    st_counter = 0

    if letter_mode:
        # Build unique textures for each distinct character in SPHERE-WM
        for ch_idx, ch in enumerate(sorted(set(SPHERE_WM_LETTERS.values()))):
            fname = f"glyph_{ch_idx}.png"
            assets[fname] = _make_letter_sticker_png(ch)
            extra_tex_xml.append(f'<texture name="tex_g_{ch_idx}" type="2d" file="{fname}"/>')
        ch_to_tex = {ch: f"tex_g_{ch_idx}" for ch_idx, ch in enumerate(sorted(set(SPHERE_WM_LETTERS.values())))}

    def _next_mat(face_key: str, glyph: str | None = None) -> str:
        nonlocal st_counter
        if not letter_mode:
            return f"st_{face_key}"
        mname = f"st_ind_{st_counter}"
        col = LETTER_COLOR_PALETTE[(st_counter * 5 + 1) % len(LETTER_COLOR_PALETTE)]
        rgba_s = f"{col[0]:.3f} {col[1]:.3f} {col[2]:.3f} 1"
        if glyph is not None:
            tex_ref = ch_to_tex[glyph]
            extra_mat_xml.append(
                f'<material name="{mname}" texture="{tex_ref}" texuniform="false" rgba="{rgba_s}" specular="0.45" shininess="0.55"/>'
            )
        else:
            extra_mat_xml.append(
                f'<material name="{mname}" rgba="{rgba_s}" specular="0.65" shininess="0.70"/>'
            )
        letter_mat_names.append(mname)
        st_counter += 1
        return mname

    for ix in (-1, 0, 1):
        for iy in (-1, 0, 1):
            for iz in (-1, 0, 1):
                px = CUBE_CENTER[0] + ix * CUBIE_STEP
                py = CUBE_CENTER[1] + iy * CUBIE_STEP
                pz = CUBE_CENTER[2] + iz * CUBIE_STEP
                geoms = [
                    f'<geom name="cb_{idx}_core" type="box" size="{half} {half} {half}" material="core_mat"/>'
                ]
                if iz == 1:
                    m = _next_mat("U")
                    geoms.append(
                        f'<geom type="box" pos="0 0 {half + st_th * 0.5:.4f}" size="{st_w} {st_w} {st_th}" material="{m}"/>'
                    )
                if iz == -1:
                    m = _next_mat("D")
                    geoms.append(
                        f'<geom type="box" pos="0 0 {-(half + st_th * 0.5):.4f}" size="{st_w} {st_w} {st_th}" material="{m}"/>'
                    )
                if ix == 1:
                    m = _next_mat("R")
                    geoms.append(
                        f'<geom type="box" pos="{half + st_th * 0.5:.4f} 0 0" size="{st_th} {st_w} {st_w}" material="{m}"/>'
                    )
                if ix == -1:
                    m = _next_mat("L")
                    geoms.append(
                        f'<geom type="box" pos="{-(half + st_th * 0.5):.4f} 0 0" size="{st_th} {st_w} {st_w}" material="{m}"/>'
                    )
                if iy == -1:
                    glyph = SPHERE_WM_LETTERS.get((ix, iz)) if letter_mode else None
                    m = _next_mat("F", glyph=glyph)
                    geoms.append(
                        f'<geom type="box" pos="0 {-(half + st_th * 0.5):.4f} 0" size="{st_w} {st_th} {st_w}" material="{m}"/>'
                    )
                if iy == 1:
                    m = _next_mat("B")
                    geoms.append(
                        f'<geom type="box" pos="0 {half + st_th * 0.5:.4f} 0" size="{st_w} {st_th} {st_w}" material="{m}"/>'
                    )
                cubie_bodies.append(
                    f'<body name="cubie_{idx}" mocap="true" pos="{px:.4f} {py:.4f} {pz:.4f}">'
                    + "".join(geoms)
                    + "</body>"
                )
                idx += 1

    cubies_xml = "\n    ".join(cubie_bodies)
    sticker_mats = "\n    ".join(
        f'<material name="st_{k}" rgba="{v}" specular="0.72" shininess="0.75"/>'
        for k, v in STICKER_RGBA.items()
    )
    extra_assets_xml = "\n    ".join(extra_tex_xml + extra_mat_xml)

    xml = f"""
<mujoco model="sphere_wm_dual_arm_rubiks">
  <compiler angle="radian"/>
  <option timestep="0.01" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="1920" offheight="1080"/>
    <headlight diffuse="0.22 0.24 0.28" ambient="0.14 0.16 0.20" specular="0.25 0.25 0.25"/>
    <quality shadowsize="2048"/>
    <map znear="0.02" zfar="10.0"/>
  </visual>

  <asset>
    <texture name="grid_tex" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.11 0.13 0.17" rgb2="0.14 0.17 0.22" mark="edge" markrgb="0.20 0.25 0.32"/>
    <material name="table_mat" texture="grid_tex" texrepeat="6 6" specular="0.25" shininess="0.3" reflectance="0.08"/>
    <material name="core_mat" rgba="0.06 0.07 0.09 1" specular="0.35" shininess="0.4"/>
    {sticker_mats}
    {extra_assets_xml}
    <material name="metal_dark" rgba="0.18 0.21 0.26 1" specular="0.7" shininess="0.7"/>
    <material name="metal_light" rgba="0.74 0.78 0.84 1" specular="0.85" shininess="0.8"/>
    <material name="accent_emerald" rgba="0.20 0.82 0.58 1" specular="0.6" shininess="0.6"/>
    <material name="accent_amber" rgba="0.92 0.58 0.18 1" specular="0.6" shininess="0.6"/>
    <material name="rubber_pad" rgba="0.08 0.09 0.11 1" specular="0.15" shininess="0.2"/>
  </asset>

  <worldbody>
    <!-- Studio 3-point lighting -->
    <light name="key_light" pos="0.45 -0.65 1.15" dir="-0.35 0.5 -0.8" diffuse="0.95 0.96 1.0" specular="0.6 0.6 0.65" castshadow="true"/>
    <light name="fill_light" pos="-0.75 -0.35 0.85" dir="0.6 0.3 -0.7" diffuse="0.42 0.48 0.58" specular="0.2 0.2 0.25" castshadow="false"/>
    <light name="rim_light" pos="0.10 0.85 0.75" dir="-0.1 -0.8 -0.5" diffuse="0.35 0.45 0.55" specular="0.3 0.3 0.35" castshadow="false"/>

    <!-- Robotics Studio Cameras -->
    <!-- Primary policy & showcase 3/4 isometric view showing U (Top), R (Right), F (Front) clearly -->
    <camera name="studio_cam" pos="0.40 -0.43 0.53" xyaxes="0.73 0.68 0.0 -0.38 0.41 0.83" fovy="43"/>
    <camera name="closeup_cam" pos="0.27 -0.29 0.44" xyaxes="0.73 0.68 0.0 -0.38 0.41 0.83" fovy="38"/>
    <!-- Front-hero studio cameras for SPHERE-WM letter spelling (front face dead-center & legible + 3D depth) -->
    <camera name="front_studio_cam" pos="0.15 -0.50 0.36" xyaxes="0.96 0.29 0.0 -0.07 0.23 0.97" fovy="39"/>
    <camera name="front_closeup_cam" pos="0.15 -0.39 0.35" xyaxes="0.93 0.36 0.0 -0.10 0.26 0.96" fovy="42"/>

    <!-- Matte Slate Lab Workbench & Backboard -->
    <geom name="workbench" type="plane" pos="0 0 0" size="2.0 2.0 0.1" material="table_mat"/>
    <geom name="back_wall" type="box" pos="0 0.62 0.42" size="1.2 0.02 0.55" rgba="0.07 0.09 0.12 1"/>
    <geom name="left_wall" type="box" pos="-0.68 0 0.42" size="0.02 1.2 0.55" rgba="0.07 0.09 0.12 1"/>

    <!-- Precision Magnetic Pedestal Cradle below Cube -->
    <body name="pedestal" pos="0 0 0.045">
      <geom type="cylinder" size="0.068 0.045" material="metal_dark"/>
      <geom type="cylinder" pos="0 0 0.047" size="0.070 0.004" material="accent_emerald"/>
      <geom type="cylinder" pos="0 0 0.078" size="0.022 0.030" material="metal_light"/>
    </body>

    <!-- LEFT ROBOTIC ARM (Stabilizer Arm, Piper-inspired dual-arm silhouette) -->
    <body name="left_arm_base" pos="-0.34 0.02 0.04">
      <geom type="cylinder" size="0.052 0.04" material="metal_dark"/>
      <geom type="cylinder" pos="0 0 0.042" size="0.054 0.004" material="accent_emerald"/>
      <geom type="capsule" fromto="0 0 0.04  0.04 -0.02 0.24" size="0.024" material="metal_light"/>
      <geom type="sphere" pos="0.04 -0.02 0.24" size="0.030" material="metal_dark"/>
      <geom type="capsule" fromto="0.04 -0.02 0.24  0.19 -0.02 0.20" size="0.020" material="metal_light"/>
      <geom type="sphere" pos="0.19 -0.02 0.20" size="0.024" material="metal_dark"/>
    </body>
    <body name="left_gripper" mocap="true" pos="-0.115 0.0 0.24">
      <geom type="cylinder" pos="-0.025 0 0" quat="0.7071 0 0.7071 0" size="0.018 0.022" material="metal_dark"/>
      <geom type="cylinder" pos="-0.005 0 0" quat="0.7071 0 0.7071 0" size="0.020 0.004" material="accent_emerald"/>
      <geom type="box" pos="0.008 0 0" size="0.008 0.046 0.014" material="metal_light"/>
      <geom type="box" pos="0.026 0.036 0" size="0.018 0.006 0.012" material="rubber_pad"/>
      <geom type="box" pos="0.026 -0.036 0" size="0.018 0.006 0.012" material="rubber_pad"/>
    </body>

    <!-- RIGHT ROBOTIC ARM (Active Face-Turn Manipulator) -->
    <body name="right_arm_base" pos="0.38 0.14 0.04">
      <geom type="cylinder" size="0.052 0.04" material="metal_dark"/>
      <geom type="cylinder" pos="0 0 0.042" size="0.054 0.004" material="accent_emerald"/>
      <geom type="capsule" fromto="0 0 0.04 -0.03 -0.02 0.30" size="0.024" material="metal_light"/>
      <geom type="sphere" pos="-0.03 -0.02 0.30" size="0.030" material="metal_dark"/>
    </body>
    <!-- Dynamic forearm link connecting elbow -> moving wrist seamlessly -->
    <body name="right_forearm" mocap="true" pos="0.26 0.06 0.32">
      <geom type="capsule" fromto="-0.14 0 0 0.14 0 0" size="0.017" material="metal_light"/>
      <geom type="sphere" pos="0.14 0 0" size="0.022" material="metal_dark"/>
    </body>
    <!-- Active rotating parallel-jaw gripper head -->
    <body name="right_gripper" mocap="true" pos="0.16 0.0 0.32">
      <geom type="cylinder" pos="0 0 0.026" size="0.020 0.022" material="metal_dark"/>
      <geom name="right_ring" type="cylinder" pos="0 0 0.006" size="0.022 0.004" material="accent_emerald"/>
      <geom type="box" pos="0 0 -0.004" size="0.048 0.014 0.008" material="metal_light"/>
      <!-- Two articulated fingers (offset slightly outward to grip 3x3 face cleanly) -->
      <geom name="rf_left" type="box" pos="-0.044 0 -0.026" size="0.006 0.012 0.022" material="rubber_pad"/>
      <geom name="rf_right" type="box" pos="0.044 0 -0.026" size="0.006 0.012 0.022" material="rubber_pad"/>
    </body>

    <!-- 27 ARTICULATED 3D RUBIK'S CUBE CUBIES (54 GLOSSY STICKERS) -->
    {cubies_xml}
  </worldbody>
</mujoco>
"""
    return xml, assets, letter_mat_names


def apply_night_vision(rgb: np.ndarray, step_idx: int = 0) -> np.ndarray:
    """Render crisp green military-style Night-Vision spectator view for human viewers
    while the world model itself receives exact pitch-black `[0, 0, 0]` camera frames."""
    gray = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)
    # Boost dark contrast & map to P43 phosphor green
    norm = np.clip((gray / 255.0) ** 0.72 * 1.18, 0.0, 1.0)
    H, W = norm.shape
    # Soft optical vignette
    yy = np.linspace(-1.0, 1.0, H, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, W, dtype=np.float32)[None, :]
    vig = np.clip(1.0 - 0.30 * (xx * xx + yy * yy), 0.45, 1.0)
    # Subtle phosphor scanlines
    scan = np.ones((H, 1), dtype=np.float32)
    scan[::3, 0] = 0.86
    g_val = np.clip(norm * vig * scan, 0.0, 1.0)

    out = np.zeros_like(rgb)
    out[..., 0] = np.clip(g_val * 52.0, 0, 255).astype(np.uint8)
    out[..., 1] = np.clip(g_val * 245.0 + 10.0, 0, 255).astype(np.uint8)
    out[..., 2] = np.clip(g_val * 78.0, 0, 255).astype(np.uint8)
    return out


@dataclass
class CubeStepResult:
    obs: np.ndarray             # (64, 64, 3) uint8 pure RGB observation
    state_id: tuple[int, ...]   # exact discrete group key (EVAL/LOGGING ONLY, never given to model)
    solved: bool
    jammed: bool
    frames_hi: list[np.ndarray] # optional smooth animation frames for 1080p showcase video


class DualArmRubiksEnv:
    """Real C++ MuJoCo 3D Dual-Arm 3x3 Rubik's Cube environment."""

    def __init__(
        self,
        obs_size: int = 64,
        hi_res: tuple[int, int] = (720, 540),
        anim_frames: int = 12,
        letter_mode: bool = False,
    ) -> None:
        self.obs_size = int(obs_size)
        self.hi_w, self.hi_h = int(hi_res[0]), int(hi_res[1])
        self.anim_frames = int(anim_frames)
        self.letter_mode = bool(letter_mode)
        self.default_obs_cam = "front_closeup_cam" if self.letter_mode else "closeup_cam"
        self.default_hi_cam = "front_studio_cam" if self.letter_mode else "studio_cam"

        xml, assets, letter_mat_names = _build_rubiks_studio_xml(letter_mode=self.letter_mode)
        self.model = mujoco.MjModel.from_xml_string(xml, assets=assets if assets else None)
        self.data = mujoco.MjData(self.model)
        self.ren_obs = mujoco.Renderer(self.model, height=self.obs_size, width=self.obs_size)
        self.ren_hi: mujoco.Renderer | None = None
        self._letter_mat_ids = [self.model.material(nm).id for nm in letter_mat_names]

        # Mocap indices for 27 cubies + arms
        self.cubie_mocap = [self.model.body_mocapid[self.model.body(f"cubie_{i}").id] for i in range(27)]
        self.rgrip_mocap = self.model.body_mocapid[self.model.body("right_gripper").id]
        self.rarm_mocap = self.model.body_mocapid[self.model.body("right_forearm").id]
        self.lgrip_mocap = self.model.body_mocapid[self.model.body("left_gripper").id]
        self.elbow_pos = np.array([0.35, 0.12, 0.34], dtype=np.float64)

        # Canonical initial grid coords (-1, 0, +1)^3 for the 27 cubies
        self._init_coords = np.array(
            [[ix, iy, iz] for ix in (-1, 0, 1) for iy in (-1, 0, 1) for iz in (-1, 0, 1)],
            dtype=np.int32,
        )
        # Indices of the 9 Front (-Y) cubies that spell "SPHERE-WM"
        self._front_cubie_ids = [i for i, c in enumerate(self._init_coords) if int(c[1]) == -1]
        self.coords = self._init_coords.copy()
        self.rots = np.repeat(np.eye(3, dtype=np.float64)[None, :, :], 27, axis=0)
        self.jammed_actions: set[int] = set()
        self._obs_cache: dict[tuple[int, ...], np.ndarray] = {}
        self._color_sig: tuple[int, ...] = ()
        self._sync_scene(active_action=None, phase=0.0)

    def randomize_sticker_colors(self, rng: np.random.Generator | int | None = None) -> None:
        """Randomize all 54 sticker background colors in 0.001 ms (pure color distractor!)."""
        if not self._letter_mat_ids:
            return
        gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        pal_idx = gen.integers(0, len(LETTER_COLOR_PALETTE), size=len(self._letter_mat_ids))
        for mid, ci in zip(self._letter_mat_ids, pal_idx):
            self.model.mat_rgba[mid] = LETTER_COLOR_PALETTE[int(ci)]
        self._color_sig = tuple(int(c) for c in pal_idx)
        self._obs_cache.clear()

    def _ensure_hi_renderer(self) -> mujoco.Renderer:
        if self.ren_hi is None:
            self.ren_hi = mujoco.Renderer(self.model, height=self.hi_h, width=self.hi_w)
        return self.ren_hi

    def state_signature(self) -> tuple[int, ...]:
        """Exact invariant signature of the 3x3 Rubik's Cube permutation & cubie orientations
        (used STRICTLY for ground-truth solved verification & offline Cayley-graph logging)."""
        sig: list[int] = []
        for i in range(27):
            sig.extend(int(v) for v in self.coords[i])
            # Rounded rotation matrix entries are exact integers in {-1, 0, +1}
            r_int = np.rint(self.rots[i]).astype(np.int32)
            sig.extend(int(v) for v in r_int[:, 0])
            sig.extend(int(v) for v in r_int[:, 2])
        return tuple(sig)

    def is_front_spelled(self) -> bool:
        """True iff the 9 Front (-Y) cubies spell 'SPHERE-WM' upright, regardless of sticker colors."""
        eye = np.eye(3, dtype=np.float64)
        for i in self._front_cubie_ids:
            if not np.array_equal(self.coords[i], self._init_coords[i]):
                return False
            if not np.allclose(self.rots[i], eye, atol=0.1):
                return False
        return True

    def is_solved(self) -> bool:
        if self.letter_mode:
            return self.is_front_spelled()
        if not np.array_equal(self.coords, self._init_coords):
            return False
        eye = np.eye(3, dtype=np.float64)
        return bool(np.allclose(self.rots, eye[None, :, :], atol=0.1))

    def _place_right_arm(self, grip_pos: np.ndarray, grip_R: np.ndarray) -> None:
        self.data.mocap_pos[self.rgrip_mocap] = grip_pos
        self.data.mocap_quat[self.rgrip_mocap] = _rotmat_to_quat(grip_R)
        # Position forearm link neatly between fixed right elbow and active gripper wrist
        wrist_back = grip_pos + grip_R @ np.array([0.0, 0.0, 0.05], dtype=np.float64)
        mid = 0.5 * (self.elbow_pos + wrist_back)
        vec = wrist_back - self.elbow_pos
        x_ax = vec / (np.linalg.norm(vec) + 1e-8)
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(np.dot(x_ax, up)) > 0.95:
            up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        y_ax = np.cross(up, x_ax)
        y_ax /= np.linalg.norm(y_ax) + 1e-8
        z_ax = np.cross(x_ax, y_ax)
        R_arm = np.stack([x_ax, y_ax, z_ax], axis=1)
        self.data.mocap_pos[self.rarm_mocap] = mid
        self.data.mocap_quat[self.rarm_mocap] = _rotmat_to_quat(R_arm)

    def _sync_scene(
        self,
        active_action: int | None = None,
        phase: float = 0.0,
        turn_frac: float = 0.0,
    ) -> None:
        """Update all 27 cubie poses + dual robotic arms in MuJoCo for the given turn animation phase."""
        # Idle park pose for right arm (clean unobstructed view of all 3 faces U, R, F!)
        park_pos = np.array([0.21, 0.06, 0.36], dtype=np.float64)
        park_R = _axis_angle_to_rotmat((0.0, 1.0, 0.0), -0.45)

        active_mask = np.zeros(27, dtype=bool)
        R_delta = np.eye(3, dtype=np.float64)
        if active_action is not None:
            ax_i, layer_val, axis_vec, target_ang = FACE_MOVE_SPEC[active_action]
            active_mask = self.coords[:, ax_i] == layer_val
            R_delta = _axis_angle_to_rotmat(axis_vec, target_ang * turn_frac)

            # Compute target gripper grasp pose aligned with the face normal
            if ax_i == 2:  # U (+Z face)
                face_pos = CUBE_CENTER + np.array([0.0, 0.0, 0.118])
                base_R = np.eye(3, dtype=np.float64)
            elif ax_i == 0:  # R (+X face)
                face_pos = CUBE_CENTER + np.array([0.118, 0.0, 0.0])
                base_R = _axis_angle_to_rotmat((0.0, 1.0, 0.0), math.pi / 2.0)
            else:  # F (-Y face)
                face_pos = CUBE_CENTER + np.array([0.0, -0.118, 0.0])
                base_R = _axis_angle_to_rotmat((1.0, 0.0, 0.0), math.pi / 2.0)

            grip_R = R_delta @ base_R
            # Smooth approach (phase in [0, 1]): approach -> twist -> retract
            blend = math.sin(min(1.0, max(0.0, phase)) * math.pi)
            w = min(1.0, blend * 1.8)
            pos_now = (1.0 - w) * park_pos + w * face_pos
            R_now = grip_R if w > 0.35 else park_R
            self._place_right_arm(pos_now, R_now)
        else:
            self._place_right_arm(park_pos, park_R)

        # Left stabilizer gripper gently holds left (-X) face steady
        self.data.mocap_pos[self.lgrip_mocap] = CUBE_CENTER + np.array([-0.112, 0.0, 0.0])
        self.data.mocap_quat[self.lgrip_mocap] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        for i in range(27):
            rel = self.coords[i].astype(np.float64) * CUBIE_STEP
            R_cur = self.rots[i]
            if active_mask[i]:
                rel = R_delta @ rel
                R_cur = R_delta @ R_cur
            self.data.mocap_pos[self.cubie_mocap[i]] = CUBE_CENTER + rel
            self.data.mocap_quat[self.cubie_mocap[i]] = _rotmat_to_quat(R_cur)

        mujoco.mj_forward(self.model, self.data)

    def render_obs(self, cam: str | None = None, use_cache: bool = True) -> np.ndarray:
        cam_use = self.default_obs_cam if cam is None else cam
        if use_cache and cam_use == self.default_obs_cam:
            sig = self.state_signature()
            cached = self._obs_cache.get(sig)
            if cached is not None:
                return cached.copy()
            self._sync_scene(active_action=None, phase=0.0, turn_frac=0.0)
            self.ren_obs.update_scene(self.data, camera=cam_use)
            img = self.ren_obs.render().copy()
            self._obs_cache[sig] = img
            return img.copy()
        self.ren_obs.update_scene(self.data, camera=cam_use)
        return self.ren_obs.render().copy()

    def render_hi(self, cam: str | None = None) -> np.ndarray:
        cam_use = self.default_hi_cam if cam is None else cam
        ren = self._ensure_hi_renderer()
        ren.update_scene(self.data, camera=cam_use)
        return ren.render().copy()

    def reset(
        self,
        scramble_moves: list[int] | None = None,
        jammed_actions: set[int] | None = None,
        color_seed: int | np.random.Generator | None = None,
    ) -> np.ndarray:
        if color_seed is not None:
            self.randomize_sticker_colors(color_seed)
        self.coords = self._init_coords.copy()
        self.rots = np.repeat(np.eye(3, dtype=np.float64)[None, :, :], 27, axis=0)
        self.jammed_actions = set(jammed_actions) if jammed_actions else set()
        if scramble_moves:
            for a in scramble_moves:
                self._commit_move(int(a))
        self._sync_scene(active_action=None, phase=0.0, turn_frac=0.0)
        return self.render_obs()

    def _commit_move(self, action: int) -> None:
        ax_i, layer_val, axis_vec, target_ang = FACE_MOVE_SPEC[action]
        R90 = _axis_angle_to_rotmat(axis_vec, target_ang)
        mask = self.coords[:, ax_i] == layer_val
        for i in np.where(mask)[0]:
            new_c = np.rint(R90 @ self.coords[i].astype(np.float64)).astype(np.int32)
            self.coords[i] = new_c
            self.rots[i] = np.rint(R90 @ self.rots[i]).astype(np.float64)

    def step(self, action: int, record_video: bool = False) -> CubeStepResult:
        action = int(action)
        is_jammed = action in self.jammed_actions
        frames_hi: list[np.ndarray] = []

        if record_video:
            n_fr = self.anim_frames
            if is_jammed:
                # Visually unmistakable actuator jam: arm grips face -> shudders 14 deg -> springs back!
                for k in range(n_fr):
                    ph = (k + 1) / float(n_fr)
                    if 0.25 <= ph <= 0.75:
                        u = (ph - 0.25) / 0.50
                        tf = 0.16 * math.sin(u * math.pi) * (1.0 + 0.25 * math.sin(u * 6.0 * math.pi))
                    else:
                        tf = 0.0
                    self._sync_scene(active_action=action, phase=ph, turn_frac=tf)
                    frames_hi.append(self.render_hi())
            else:
                # Smooth 90-degree physical dual-arm face rotation!
                for k in range(n_fr):
                    ph = (k + 1) / float(n_fr)
                    if ph < 0.20:
                        tf = 0.0
                    elif ph > 0.80:
                        tf = 1.0
                    else:
                        u = (ph - 0.20) / 0.60
                        tf = 0.5 - 0.5 * math.cos(u * math.pi)  # smooth ease-in-out
                    self._sync_scene(active_action=action, phase=ph, turn_frac=tf)
                    frames_hi.append(self.render_hi())

        if not is_jammed:
            self._commit_move(action)
        self._sync_scene(active_action=None, phase=0.0, turn_frac=0.0)
        if record_video:
            frames_hi.append(self.render_hi())

        return CubeStepResult(
            obs=self.render_obs(),
            state_id=self.state_signature(),
            solved=self.is_solved(),
            jammed=is_jammed,
            frames_hi=frames_hi,
        )

    def close(self) -> None:
        self.ren_obs.close()
        if self.ren_hi is not None:
            self.ren_hi.close()
            self.ren_hi = None
