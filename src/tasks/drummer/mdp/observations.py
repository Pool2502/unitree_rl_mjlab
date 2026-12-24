"""Observations for Unitree G1 Drummer task."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from src.assets.robots.unitree_g1.g1_drummer_constants import ALL_PAD_NAMES

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def drum_command(env: ManagerBasedRlEnv, command_name: str = "drum") -> torch.Tensor:
  """Goal-conditioned rhythmic drum command: [l_xyz_rel(3), r_xyz_rel(3), active_l, active_r, sin, cos]."""
  cmd = env.command_manager.get_command(command_name)
  assert cmd is not None
  return cmd


def stick_tips_rel(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
  """Left & right drumstick tip positions relative to pelvis link (exact encoder FK equivalent)."""
  robot: Entity = env.scene[asset_cfg.name]
  pelvis_id = robot.find_bodies("pelvis")[0][0]
  l_id = robot.find_sites("left_stick_tip")[0][0]
  r_id = robot.find_sites("right_stick_tip")[0][0]
  pelvis_pos = robot.data.body_link_pos_w[:, pelvis_id]
  l_rel = robot.data.site_pos_w[:, l_id] - pelvis_pos
  r_rel = robot.data.site_pos_w[:, r_id] - pelvis_pos
  return torch.cat([l_rel, r_rel], dim=-1)


def stick_tip_velocities(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
  """Left & right drumstick tip world linear velocities (critic-only privileged obs)."""
  robot: Entity = env.scene[asset_cfg.name]
  l_id = robot.find_sites("left_stick_tip")[0][0]
  r_id = robot.find_sites("right_stick_tip")[0][0]
  return torch.cat(
    [robot.data.site_lin_vel_w[:, l_id], robot.data.site_lin_vel_w[:, r_id]], dim=-1
  )


def pad_contact_forces(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Log-compressed contact force magnitude per drum pad [B, 6] for critic."""
  forces = []
  for name in ALL_PAD_NAMES:
    sensor: ContactSensor = env.scene[f"{name}_hit"]
    assert sensor.data.force is not None
    # sensor.data.force shape: [B, num_slots=1, 3] or [B, num_matches, 3]
    f_mag = torch.norm(sensor.data.force, dim=-1).sum(dim=-1)
    forces.append(torch.log1p(f_mag))
  return torch.stack(forces, dim=-1)
