"""Reward and penalty terms for Unitree G1 Goal-Conditioned Drumming."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from src.assets.robots.unitree_g1.g1_drummer_constants import ALL_PAD_NAMES

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from src.tasks.drummer.mdp.drum_command import DrumCommand


def _get_drum_cmd(env: ManagerBasedRlEnv, command_name: str) -> DrumCommand:
  from src.tasks.drummer.mdp.drum_command import DrumCommand

  term = env.command_manager.get_term(command_name)
  assert term is not None
  return cast(DrumCommand, term)


def track_stick_trajectory(
  env: ManagerBasedRlEnv,
  command_name: str = "drum",
  sigma_fine: float = 0.045,
  sigma_coarse: float = 0.15,
) -> torch.Tensor:
  """Multi-scale (wide Cauchy + coarse/fine Gaussian) tracking of hover->strike->hover."""
  cmd = _get_drum_cmd(env, command_name)
  robot: Entity = env.scene["robot"]
  l_id = robot.find_sites("left_stick_tip")[0][0]
  r_id = robot.find_sites("right_stick_tip")[0][0]

  d_l = torch.norm(robot.data.site_pos_w[:, l_id] - cmd.desired_tip_l_w, dim=-1)
  d_r = torch.norm(robot.data.site_pos_w[:, r_id] - cmd.desired_tip_r_w, dim=-1)

  def _shape(d: torch.Tensor) -> torch.Tensor:
    wide = 1.0 / (1.0 + (d / 0.40) ** 2)
    coarse = torch.exp(-(d ** 2) / sigma_coarse**2)
    fine = torch.exp(-(d ** 2) / sigma_fine**2)
    return 0.50 * wide + 0.30 * coarse + 0.20 * fine

  return 0.5 * (_shape(d_l) + _shape(d_r))


def _gather_pad_forces(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Return [B, 6] net contact force (N) on each drum pad from sticks."""
  cols = []
  for name in ALL_PAD_NAMES:
    sensor: ContactSensor = env.scene[f"{name}_hit"]
    assert sensor.data.force is not None
    f_mag = torch.norm(sensor.data.force, dim=-1).sum(dim=-1)
    cols.append(f_mag)
  return torch.stack(cols, dim=-1)  # [B, 6]


def strike_impact_reward(
  env: ManagerBasedRlEnv,
  command_name: str = "drum",
  force_thresh: float = 1.0,
  force_opt: float = 16.0,
  max_tip_xy_err: float = 0.16,
) -> torch.Tensor:
  """Reward crisp tip-only impacts from ABOVE the pad (3-22 N target, not 150 N crushing)."""
  cmd = _get_drum_cmd(env, command_name)
  robot: Entity = env.scene["robot"]
  l_id = robot.find_sites("left_stick_tip")[0][0]
  r_id = robot.find_sites("right_stick_tip")[0][0]
  l_tip = robot.data.site_pos_w[:, l_id]
  r_tip = robot.data.site_pos_w[:, r_id]

  pad_forces = _gather_pad_forces(env)  # [B, 6]
  in_window = (cmd.beat_phase >= 0.50) & (cmd.beat_phase <= 0.76)

  f_l = torch.gather(pad_forces, 1, cmd.left_pad_idx.unsqueeze(1)).squeeze(1)
  f_r = torch.gather(pad_forces, 1, cmd.right_pad_idx.unsqueeze(1)).squeeze(1)

  xy_ok_l = torch.norm(l_tip[:, :2] - cmd.target_l_w[:, :2], dim=-1) < max_tip_xy_err
  xy_ok_r = torch.norm(r_tip[:, :2] - cmd.target_r_w[:, :2], dim=-1) < max_tip_xy_err
  # Require tip to hit on/above the top surface (no credit for piercing from underneath)
  z_ok_l = l_tip[:, 2] >= (cmd.target_l_w[:, 2] - 0.015)
  z_ok_r = r_tip[:, 2] >= (cmd.target_r_w[:, 2] - 0.015)

  hit_l = (cmd.active_l > 0.5) & in_window & xy_ok_l & z_ok_l & (f_l > force_thresh)
  hit_r = (cmd.active_r > 0.5) & in_window & xy_ok_r & z_ok_r & (f_r > force_thresh)

  # Saturate cleanly at healthy impact (~16 N) so slamming at 100+ N yields zero extra reward
  rew_l = torch.where(hit_l, (f_l.clamp(max=force_opt) / force_opt).sqrt(), torch.zeros_like(f_l))
  rew_r = torch.where(hit_r, (f_r.clamp(max=force_opt) / force_opt).sqrt(), torch.zeros_like(f_r))

  env.extras["log"]["Metrics/drummer/hit_rate"] = torch.mean((hit_l | hit_r).float())
  return rew_l + rew_r


def rebound_clearance_reward(
  env: ManagerBasedRlEnv,
  command_name: str = "drum",
  min_clearance_z: float = 0.075,
) -> torch.Tensor:
  """Reward lifting stick tips cleanly over the pad (XY-gated so arms cannot fly up away)."""
  cmd = _get_drum_cmd(env, command_name)
  robot: Entity = env.scene["robot"]
  l_id = robot.find_sites("left_stick_tip")[0][0]
  r_id = robot.find_sites("right_stick_tip")[0][0]
  l_tip = robot.data.site_pos_w[:, l_id]
  r_tip = robot.data.site_pos_w[:, r_id]

  outside_strike = (cmd.beat_phase < 0.42) | (cmd.beat_phase > 0.80)
  dz_l = (l_tip[:, 2] - cmd.target_l_w[:, 2]).clamp(0.0, 0.25)
  dz_r = (r_tip[:, 2] - cmd.target_r_w[:, 2]).clamp(0.0, 0.25)
  # Gate clearance by XY alignment over the target pad so skyward drifting earns 0!
  xy_gate_l = torch.exp(-torch.sum(torch.square(l_tip[:, :2] - cmd.target_l_w[:, :2]), dim=-1) / 0.14**2)
  xy_gate_r = torch.exp(-torch.sum(torch.square(r_tip[:, :2] - cmd.target_r_w[:, :2]), dim=-1) / 0.14**2)

  need_clear_l = outside_strike | (cmd.active_l < 0.5)
  need_clear_r = outside_strike | (cmd.active_r < 0.5)

  ok_l = (dz_l / min_clearance_z).clamp(0.0, 1.0) * xy_gate_l
  ok_r = (dz_r / min_clearance_z).clamp(0.0, 1.0) * xy_gate_r

  r_l = torch.where(need_clear_l, ok_l, torch.zeros_like(ok_l))
  r_r = torch.where(need_clear_r, ok_r, torch.zeros_like(ok_r))
  return 0.5 * (r_l + r_r)


def wrong_pad_hit_penalty(
  env: ManagerBasedRlEnv,
  command_name: str = "drum",
  force_thresh: float = 0.5,
) -> torch.Tensor:
  """Penalize hitting any unintended pad (or hitting the target pad outside beat window)."""
  cmd = _get_drum_cmd(env, command_name)
  pad_forces = _gather_pad_forces(env)  # [B, 6]

  in_window = (cmd.beat_phase >= 0.48) & (cmd.beat_phase <= 0.78)
  allowed = torch.zeros_like(pad_forces, dtype=torch.bool)
  rows = torch.arange(env.num_envs, device=env.device)

  active_l_mask = in_window & (cmd.active_l > 0.5)
  active_r_mask = in_window & (cmd.active_r > 0.5)
  allowed[rows[active_l_mask], cmd.left_pad_idx[active_l_mask]] = True
  allowed[rows[active_r_mask], cmd.right_pad_idx[active_r_mask]] = True

  unintended_hits = (~allowed) & (pad_forces > force_thresh)
  # Smooth penalty scaled by count + clamped excess force so grazing cymbals is discouraged
  excess = torch.where(unintended_hits, pad_forces.clamp(max=30.0) / 10.0, torch.zeros_like(pad_forces))
  total = excess.sum(dim=-1)
  env.extras["log"]["Metrics/drummer/wrong_pad_rate"] = torch.mean(unintended_hits.any(dim=-1).float())
  return total


def wrist_torque_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=".*_wrist_.*_joint"),
) -> torch.Tensor:
  """Penalize squared joint torques on 4010 wrist actuators (5 Nm limit)."""
  robot: Entity = env.scene[asset_cfg.name]
  torques = robot.data.qfrc_actuator[:, asset_cfg.joint_ids]
  return torch.sum(torch.square(torques), dim=-1)


def action_rate_upper_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Penalize jerky high-frequency changes in commanded actions."""
  return torch.sum(
    torch.square(env.action_manager.action - env.action_manager.prev_action), dim=-1
  )


def joint_acc_upper_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
  """Penalize squared joint accelerations on controlled upper-body joints."""
  robot: Entity = env.scene[asset_cfg.name]
  return torch.sum(torch.square(robot.data.joint_acc[:, asset_cfg.joint_ids]), dim=-1)


def self_collision_cost(
  env: ManagerBasedRlEnv,
  sensor_name: str,
  force_threshold: float = 5.0,
) -> torch.Tensor:
  """Penalize collisions between arms/sticks and torso, head, or legs."""
  sensor: ContactSensor = env.scene[sensor_name]
  data = sensor.data
  if data.force_history is not None:
    force_mag = torch.norm(data.force_history, dim=-1)
    hit = (force_mag > force_threshold).any(dim=1)
    return hit.sum(dim=-1).float()
  assert data.found is not None
  return data.found.sum(dim=-1).float()


def joint_vel_upper_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
  """Penalize excessive upper-body joint speeds for smooth, human-like strokes."""
  robot: Entity = env.scene[asset_cfg.name]
  return torch.sum(torch.square(robot.data.joint_vel[:, asset_cfg.joint_ids]), dim=-1)


def waist_stillness_l2(
  env: ManagerBasedRlEnv,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names="waist_.*_joint"),
) -> torch.Tensor:
  """Keep torso steady on the drum throne instead of twisting unnecessarily per beat."""
  robot: Entity = env.scene[asset_cfg.name]
  q_err = (
    robot.data.joint_pos[:, asset_cfg.joint_ids]
    - robot.data.default_joint_pos[:, asset_cfg.joint_ids]
  )
  q_vel = robot.data.joint_vel[:, asset_cfg.joint_ids]
  return torch.sum(torch.square(q_err), dim=-1) + 0.1 * torch.sum(torch.square(q_vel), dim=-1)


def idle_arm_stillness_l2(
  env: ManagerBasedRlEnv,
  command_name: str = "drum",
  left_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names="left_(shoulder|elbow|wrist)_.*_joint"),
  right_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names="right_(shoulder|elbow|wrist)_.*_joint"),
) -> torch.Tensor:
  """Penalize unnecessary movement on whichever arm is inactive (hovering) on the current beat."""
  cmd = _get_drum_cmd(env, command_name)
  robot: Entity = env.scene["robot"]
  v_l = torch.sum(torch.square(robot.data.joint_vel[:, left_cfg.joint_ids]), dim=-1)
  v_r = torch.sum(torch.square(robot.data.joint_vel[:, right_cfg.joint_ids]), dim=-1)
  idle_l = (cmd.active_l < 0.5).float()
  idle_r = (cmd.active_r < 0.5).float()
  return idle_l * v_l + idle_r * v_r


def shaft_collision_penalty(
  env: ManagerBasedRlEnv,
  sensor_prefix: str = "shaft_",
  force_threshold: float = 0.5,
) -> torch.Tensor:
  """Penalize stick shafts (not tips) colliding with or scraping any drum/cymbal pad."""
  penalties = []
  for name in ALL_PAD_NAMES:
    sensor: ContactSensor = env.scene[f"{sensor_prefix}{name}_hit"]
    assert sensor.data.force is not None
    f_mag = torch.norm(sensor.data.force, dim=-1).sum(dim=-1)
    penalties.append((f_mag > force_threshold).float() + (f_mag - force_threshold).clamp(0.0, 20.0) / 10.0)
  total = torch.stack(penalties, dim=-1).sum(dim=-1)
  env.extras["log"]["Metrics/drummer/shaft_hit_rate"] = torch.mean((total > 0.0).float())
  return total


def overforce_and_penetration_penalty(
  env: ManagerBasedRlEnv,
  command_name: str = "drum",
  max_force_n: float = 28.0,
) -> torch.Tensor:
  """Penalize crushing impacts (>28 N) and stick tips dipping below any pad surface."""
  cmd = _get_drum_cmd(env, command_name)
  pad_forces = _gather_pad_forces(env)  # [B, 6]
  overforce = ((pad_forces - max_force_n).clamp(min=0.0) / 25.0).sum(dim=-1)

  robot: Entity = env.scene["robot"]
  l_tip = robot.data.site_pos_w[:, robot.find_sites("left_stick_tip")[0][0]]
  r_tip = robot.data.site_pos_w[:, robot.find_sites("right_stick_tip")[0][0]]

  # Check tip penetrating below pad_surfaces_w[:, :, 2] inside a 0.16m cylinder around ANY pad
  pen_cost = torch.zeros(env.num_envs, device=env.device)
  for tip in (l_tip, r_tip):
    dxy = torch.norm(tip.unsqueeze(1)[..., :2] - cmd.pad_surfaces_w[..., :2], dim=-1)  # [B, 6]
    near_pad = dxy < 0.165
    pen_depth = (cmd.pad_surfaces_w[..., 2] - 0.010 - tip.unsqueeze(1)[..., 2]).clamp(min=0.0)
    pen_cost += (near_pad.float() * pen_depth * 6.0).sum(dim=-1)

  return overforce + pen_cost
