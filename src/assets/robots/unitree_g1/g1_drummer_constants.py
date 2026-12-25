"""Unitree G1 Seated Drummer robot, drumstick, and parametric mocap drum-kit specs."""

from __future__ import annotations

from copy import deepcopy

import mujoco
from scipy.spatial.transform import Rotation

from mjlab.entity import EntityCfg
from mjlab.utils.spec_config import CollisionCfg
from src.assets.robots.unitree_g1.g1_constants import (
  G1_ACTION_SCALE,
  G1_ARTICULATION,
  G1_XML,
)

# Nominal seated drum kit pad/cymbal layout (meters & Euler XYZ degrees relative to env origin)
# Matches the verified reachability and zero-interference geometry from g1_drummer.
DRUM_PAD_CONFIGS: dict[str, dict] = {
  "hihat": {
    "radius": 0.125,
    "half_h": 0.012,
    "pos": (0.48, +0.32, 0.82),
    "euler_deg": (8.0, -10.0, 0.0),
    "rgba": (0.18, 0.18, 0.20, 1.0),
    "hand": "left",
  },
  "crash": {
    "radius": 0.145,
    "half_h": 0.011,
    "pos": (0.48, +0.59, 0.97),
    "euler_deg": (14.0, -12.0, 0.0),
    "rgba": (0.42, 0.33, 0.16, 1.0),
    "hand": "left",
  },
  "snare": {
    "radius": 0.130,
    "half_h": 0.032,
    "pos": (0.58, +0.09, 0.70),
    "euler_deg": (0.0, -8.0, 0.0),
    "rgba": (0.90, 0.90, 0.92, 1.0),
    "hand": "both",
  },
  "tom1": {
    "radius": 0.105,
    "half_h": 0.030,
    "pos": (0.66, -0.09, 0.83),
    "euler_deg": (0.0, -15.0, 0.0),
    "rgba": (0.18, 0.18, 0.20, 1.0),
    "hand": "right",
  },
  "tom2": {
    "radius": 0.125,
    "half_h": 0.032,
    "pos": (0.57, -0.27, 0.72),
    "euler_deg": (-8.0, -8.0, 0.0),
    "rgba": (0.18, 0.18, 0.20, 1.0),
    "hand": "right",
  },
  "ride": {
    "radius": 0.160,
    "half_h": 0.011,
    "pos": (0.62, -0.45, 0.89),
    "euler_deg": (-10.0, -12.0, 0.0),
    "rgba": (0.48, 0.38, 0.18, 1.0),
    "hand": "right",
  },
}

LEFT_PAD_NAMES: tuple[str, ...] = ("hihat", "crash", "snare")
RIGHT_PAD_NAMES: tuple[str, ...] = ("snare", "tom1", "tom2", "ride")
ALL_PAD_NAMES: tuple[str, ...] = ("hihat", "crash", "snare", "tom1", "tom2", "ride")

UPPER_BODY_ACTUATOR_EXPRS: tuple[str, ...] = (
  "waist_.*_joint",
  ".*_shoulder_.*_joint",
  ".*_elbow_joint",
  ".*_wrist_.*_joint",
)

G1_DRUMMER_ACTION_SCALE: dict[str, float] = {
  k: v
  for k, v in G1_ACTION_SCALE.items()
  if any(tag in k for tag in ("waist", "shoulder", "elbow", "wrist"))
}

DRUM_SEATED_KEYFRAME = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.56),
  joint_pos={
    # Legs seated stably over kick & hi-hat pedals
    "left_hip_pitch_joint": -1.30,
    "right_hip_pitch_joint": -1.30,
    "left_hip_roll_joint": 0.0,
    "right_hip_roll_joint": 0.0,
    "left_hip_yaw_joint": 0.0,
    "right_hip_yaw_joint": 0.0,
    "left_knee_joint": 1.55,
    "right_knee_joint": 1.55,
    "left_ankle_pitch_joint": -0.44,
    "right_ankle_pitch_joint": -0.44,
    "left_ankle_roll_joint": 0.0,
    "right_ankle_roll_joint": 0.0,
    # Upright torso slightly leaning forward
    "waist_yaw_joint": 0.0,
    "waist_roll_joint": 0.0,
    "waist_pitch_joint": 0.08,
    # Ready drumming hover posture
    "left_shoulder_pitch_joint": -0.22,
    "left_shoulder_roll_joint": 0.14,
    "left_shoulder_yaw_joint": 0.10,
    "left_elbow_joint": -0.12,
    "left_wrist_roll_joint": 0.0,
    "left_wrist_pitch_joint": -0.10,
    "left_wrist_yaw_joint": -0.05,
    "right_shoulder_pitch_joint": -0.24,
    "right_shoulder_roll_joint": -0.14,
    "right_shoulder_yaw_joint": -0.10,
    "right_elbow_joint": -0.10,
    "right_wrist_roll_joint": 0.0,
    "right_wrist_pitch_joint": -0.10,
    "right_wrist_yaw_joint": 0.08,
  },
  joint_vel={".*": 0.0},
)

# Stick geoms stay on contype=2/conaffinity=2 so they collide only with drum pads (contype=3),
# while stick shafts can still self-collide cleanly if desired via body contacts.
DRUMMER_COLLISION = CollisionCfg(
  geom_names_expr=(
    ".*_collision$",
    ".*_stick_shaft_col$",
    ".*_stick_tip_col$",
  ),
  contype={r".*_stick_.*_col$": 2, ".*_collision$": 1},
  conaffinity={r".*_stick_.*_col$": 2, ".*_collision$": 1},
  condim={r"^(left|right)_foot[1-5]_collision$": 3, ".*": 1},
  priority={r"^(left|right)_foot[1-5]_collision$": 1, ".*": 0},
  friction={
    r"^(left|right)_foot[1-5]_collision$": (0.6,),
    r".*_stick_tip_col$": (0.4, 0.005, 0.0001),
  },
)


def get_g1_drummer_spec() -> mujoco.MjSpec:
  """Load official G1 MjSpec, fix pelvis seated at z=0.56, and mount 5A drumsticks."""
  spec = mujoco.MjSpec.from_file(str(G1_XML))
  pelvis = spec.body("pelvis")
  pelvis.pos = [0.0, 0.0, 0.0]  # Placed at DRUM_SEATED_KEYFRAME.pos=(0,0,0.56) by EntityCfg
  for j in list(pelvis.joints):
    if j.type == mujoco.mjtJoint.mjJNT_FREE:
      spec.delete(j)

  for side in ("left", "right"):
    sign_y = -1.0 if side == "left" else 1.0
    palm_y = 0.003 if side == "left" else -0.003
    wrist_body = spec.body(f"{side}_wrist_yaw_link")

    # Visual 3D-printed split-clamp mount proxy
    holder_geom = wrist_body.add_geom()
    holder_geom.name = f"{side}_stick_holder_visual"
    holder_geom.type = mujoco.mjtGeom.mjGEOM_BOX
    holder_geom.size = [0.030, 0.024, 0.016]
    holder_geom.pos = [0.095, palm_y + 0.022 * sign_y, -0.010]
    holder_geom.contype = 0
    holder_geom.conaffinity = 0
    holder_geom.group = 2
    holder_geom.mass = 0.068  # 66 cm^3 PETG/PLA holder
    holder_geom.rgba = [0.15, 0.55, 0.90, 1.0]

    stick_body = wrist_body.add_body()
    stick_body.name = f"{side}_drumstick"
    stick_body.pos = [0.0415 + 0.056, palm_y + 0.038 * sign_y, -0.025]
    inward_yaw = -4.0 if side == "left" else 4.0
    rot = (
      Rotation.from_euler("z", inward_yaw, degrees=True)
      * Rotation.from_euler("y", 5.0, degrees=True)
      * Rotation.from_euler("y", 90.0, degrees=True)
    )
    q = rot.as_quat()
    stick_body.quat = [q[3], q[0], q[1], q[2]]
    stick_body.mass = 0.052
    stick_body.ipos = [0.0, 0.0, 0.14]
    stick_body.inertia = [0.0007, 0.0007, 0.00001]

    shaft_col = stick_body.add_geom()
    shaft_col.name = f"{side}_stick_shaft_col"
    shaft_col.type = mujoco.mjtGeom.mjGEOM_CAPSULE
    shaft_col.size = [0.006, 0.175, 0.0]
    shaft_col.pos = [0.0, 0.0, 0.145]
    shaft_col.contype = 2
    shaft_col.conaffinity = 2
    shaft_col.solref = [0.002, 1.0]
    shaft_col.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
    shaft_col.group = 2
    shaft_col.rgba = [0.86, 0.68, 0.42, 1.0]

    tip_col = stick_body.add_geom()
    tip_col.name = f"{side}_stick_tip_col"
    tip_col.type = mujoco.mjtGeom.mjGEOM_SPHERE
    tip_col.size = [0.0085, 0.0, 0.0]
    tip_col.pos = [0.0, 0.0, 0.361]
    tip_col.contype = 2
    tip_col.conaffinity = 2
    tip_col.solref = [0.002, 1.0]
    tip_col.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
    tip_col.rgba = [0.95, 0.25, 0.20, 1.0]

    tip_site = stick_body.add_site()
    tip_site.name = f"{side}_stick_tip"
    tip_site.pos = [0.0, 0.0, 0.361]
    tip_site.size = [0.008, 0.008, 0.008]
    tip_site.rgba = [1.0, 0.2, 0.2, 1.0]

  return spec


def make_drum_pad_spec(pad_name: str) -> mujoco.MjSpec:
  """Create a mocap-movable drum/cymbal pad entity for GPU domain randomization."""
  cfg = DRUM_PAD_CONFIGS[pad_name]
  r = float(cfg["radius"])
  hh = float(cfg["half_h"])
  rgba = tuple(cfg["rgba"])

  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body()
  body.name = f"{pad_name}_body"
  body.mocap = True

  rim = body.add_geom()
  rim.name = f"{pad_name}_rim"
  rim.type = mujoco.mjtGeom.mjGEOM_CYLINDER
  rim.size = [r + 0.012, max(0.006, hh - 0.003), 0.0]
  rim.pos = [0.0, 0.0, -0.006]
  rim.contype = 0
  rim.conaffinity = 0
  rim.rgba = [0.10, 0.10, 0.12, 1.0]

  # Solid collision thickness (>= 2.2 cm half-height) while keeping exact top playing face z = hh + 0.002
  col_hh = max(hh, 0.022)
  col_center_z = (hh + 0.002) - col_hh

  surf = body.add_geom()
  surf.name = "pad_surface"
  surf.type = mujoco.mjtGeom.mjGEOM_CYLINDER
  surf.size = [r, col_hh, 0.0]
  surf.pos = [0.0, 0.0, col_center_z]
  surf.contype = 3
  surf.conaffinity = 3
  surf.solref = [0.002, 1.0]
  surf.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
  # Hide extra downward collision thickness cleanly if cymbal is thin: group 3 collision, group 1 visual thin plate
  surf.group = 3
  surf.rgba = list(rgba)

  vis = body.add_geom()
  vis.name = f"{pad_name}_visual_plate"
  vis.type = mujoco.mjtGeom.mjGEOM_CYLINDER
  vis.size = [r, hh, 0.0]
  vis.pos = [0.0, 0.0, 0.002]
  vis.contype = 0
  vis.conaffinity = 0
  vis.group = 2
  vis.rgba = list(rgba)

  site = body.add_site()
  site.name = "pad_target"
  site.type = mujoco.mjtGeom.mjGEOM_CYLINDER
  site.pos = [0.0, 0.0, hh + 0.002]
  site.size = [r, 0.004, 0.0]
  site.rgba = [0.20, 0.85, 0.40, 0.35]

  return spec


def make_drum_throne_spec() -> mujoco.MjSpec:
  """Create visual seated drum throne + kick/hihat pedals on floor (non-blocking)."""
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body()
  body.name = "throne_and_pedals"

  cushion = body.add_geom()
  cushion.name = "throne_cushion"
  cushion.type = mujoco.mjtGeom.mjGEOM_CYLINDER
  cushion.size = [0.14, 0.035, 0.0]
  cushion.pos = [-0.03, 0.0, 0.43]
  cushion.contype = 0
  cushion.conaffinity = 0
  cushion.rgba = [0.15, 0.15, 0.17, 1.0]

  post = body.add_geom()
  post.name = "throne_post"
  post.type = mujoco.mjtGeom.mjGEOM_CYLINDER
  post.size = [0.025, 0.20, 0.0]
  post.pos = [-0.03, 0.0, 0.20]
  post.contype = 0
  post.conaffinity = 0
  post.rgba = [0.65, 0.67, 0.70, 1.0]

  for pname, py in (("kick_pedal", -0.12), ("hihat_pedal", +0.12)):
    pedal = body.add_geom()
    pedal.name = pname
    pedal.type = mujoco.mjtGeom.mjGEOM_BOX
    pedal.size = [0.13, 0.055, 0.014]
    pedal.pos = [0.30, py, 0.018]
    q = Rotation.from_euler("y", -10.0, degrees=True).as_quat()
    pedal.quat = [q[3], q[0], q[1], q[2]]
    pedal.contype = 1
    pedal.conaffinity = 1
    pedal.rgba = [0.35, 0.37, 0.40, 1.0]

  return spec


def get_g1_drummer_robot_cfg() -> EntityCfg:
  """Return fresh Unitree G1 Drummer robot configuration."""
  return EntityCfg(
    init_state=deepcopy(DRUM_SEATED_KEYFRAME),
    collisions=(deepcopy(DRUMMER_COLLISION),),
    spec_fn=get_g1_drummer_spec,
    articulation=deepcopy(G1_ARTICULATION),
  )
