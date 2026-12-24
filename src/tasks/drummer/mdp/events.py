"""Reset and domain randomization events for Unitree G1 Drummer."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from src.assets.robots.unitree_g1.g1_drummer_constants import (
  ALL_PAD_NAMES,
  DRUM_PAD_CONFIGS,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def reset_seated_drummer(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
  upper_pos_jitter: float = 0.05,
) -> None:
  """Reset robot joints to seated drumming pose and keep leg actuators targeting it."""
  robot: Entity = env.scene[asset_cfg.name]
  default_pos = robot.data.default_joint_pos[env_ids].clone()
  default_vel = torch.zeros_like(default_pos)

  # Small jitter only on upper-body joints (waist + arms), keeping legs steady on pedals.
  if upper_pos_jitter > 0.0:
    jnames = robot.joint_names
    upper_mask = torch.tensor(
      [any(k in n for k in ("waist", "shoulder", "elbow", "wrist")) for n in jnames],
      device=env.device,
      dtype=torch.bool,
    )
    noise = (
      torch.rand(len(env_ids), int(upper_mask.sum()), device=env.device) * 2.0 - 1.0
    ) * upper_pos_jitter
    default_pos[:, upper_mask] += noise

    soft_limits = robot.data.soft_joint_pos_limits[env_ids]
    default_pos = torch.clamp(default_pos, soft_limits[..., 0], soft_limits[..., 1])

  robot.write_joint_state_to_sim(default_pos, default_vel, env_ids=env_ids)
  # Ensure all actuators (including legs not driven by the upper-body policy) hold pose.
  robot.set_joint_position_target(default_pos, env_ids=env_ids)


def randomize_drum_kit(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  spread_range: tuple[float, float] = (0.88, 1.12),
  global_shift_xy: float = 0.04,
  global_shift_z: float = 0.03,
  pad_jitter_xy: float = 0.045,
  pad_jitter_z: float = 0.035,
  tilt_jitter_deg: float = 4.0,
) -> None:
  """Randomize positions & tilts of all 6 mocap drum/cymbal pads per environment."""
  n = len(env_ids)
  if n == 0:
    return

  device = env.device
  # Robot & throne are fixed-base at local world origin (0, 0, 0) in every env.
  spread = torch.empty(n, 1, device=device).uniform_(*spread_range)
  g_dx = torch.empty(n, 1, device=device).uniform_(-global_shift_xy, global_shift_xy)
  g_dy = torch.empty(n, 1, device=device).uniform_(-global_shift_xy, global_shift_xy)
  g_dz = torch.empty(n, 1, device=device).uniform_(-global_shift_z, global_shift_z)

  for pad_name in ALL_PAD_NAMES:
    cfg = DRUM_PAD_CONFIGS[pad_name]
    bx, by, bz = cfg["pos"]
    er, ep, ey = cfg["euler_deg"]

    jx = torch.empty(n, 1, device=device).uniform_(-pad_jitter_xy, pad_jitter_xy)
    jy = torch.empty(n, 1, device=device).uniform_(-pad_jitter_xy, pad_jitter_xy)
    jz = torch.empty(n, 1, device=device).uniform_(-pad_jitter_z, pad_jitter_z)

    px = bx * spread + g_dx + jx
    py = by * spread + g_dy + jy
    pz = bz + g_dz + jz

    # Small random pad orientation variation (pure GPU tensor Euler XYZ -> wxyz quat)
    dr = (torch.rand(n, device=device) * 2.0 - 1.0) * math.radians(tilt_jitter_deg) + math.radians(er)
    dp = (torch.rand(n, device=device) * 2.0 - 1.0) * math.radians(tilt_jitter_deg) + math.radians(ep)
    dy = torch.full((n,), math.radians(ey), device=device)
    cr, sr = torch.cos(0.5 * dr), torch.sin(0.5 * dr)
    cp, sp = torch.cos(0.5 * dp), torch.sin(0.5 * dp)
    cy, sy = torch.cos(0.5 * dy), torch.sin(0.5 * dy)
    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    quats = torch.stack([qw, qx, qy, qz], dim=-1)

    pose = torch.cat([px, py, pz, quats], dim=-1)
    env.scene[pad_name].write_mocap_pose_to_sim(pose, env_ids=env_ids)
