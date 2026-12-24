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
    wide = 1.0 / (1.0 + (d / 0.30) ** 2)
    coarse = torch.exp(-(d ** 2) / sigma_coarse**2)
    fine = torch.exp(-(d ** 2) / sigma_fine**2)
    return 0.40 * wide + 0.35 * coarse + 0.25 * fine - 0.35 * d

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
  force_cap: float = 25.0,
  max_tip_xy_err: float = 0.14,
) -> torch.Tensor:
  """Reward crisp pad impacts strictly during the scheduled strike window (phase 0.52..0.76)."""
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

  # Must hit with the stick tip near pad center (prevents elbow/shaft bashing)
  xy_ok_l = torch.norm(l_tip[:, :2] - cmd.target_l_w[:, :2], dim=-1) < max_tip_xy_err
  xy_ok_r = torch.norm(r_tip[:, :2] - cmd.target_r_w[:, :2], dim=-1) < max_tip_xy_err

  hit_l = (cmd.active_l > 0.5) & in_window & xy_ok_l & (f_l > force_thresh)
  hit_r = (cmd.active_r > 0.5) & in_window & xy_ok_r & (f_r > force_thresh)

  rew_l = torch.where(hit_l, (f_l.clamp(max=force_cap) / force_cap).sqrt(), torch.zeros_like(f_l))
  rew_r = torch.where(hit_r, (f_r.clamp(max=force_cap) / force_cap).sqrt(), torch.zeros_like(f_r))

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
