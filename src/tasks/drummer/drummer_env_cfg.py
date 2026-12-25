"""Base environment configuration for Unitree G1 Goal-Conditioned Drumming."""

from __future__ import annotations

import src.tasks.drummer.mdp as mdp
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.action_manager import ActionTermCfg
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig
from src.assets.robots.unitree_g1.g1_drummer_constants import (
  G1_DRUMMER_ACTION_SCALE,
  UPPER_BODY_ACTUATOR_EXPRS,
)
from src.tasks.drummer.mdp import DrumCommandCfg


def make_drummer_env_cfg() -> ManagerBasedRlEnvCfg:
  """Create base goal-conditioned rhythmic drumming environment config."""

  upper_joints_cfg = SceneEntityCfg("robot", joint_names=UPPER_BODY_ACTUATOR_EXPRS)

  actor_terms = {
    "drum_command": ObservationTermCfg(
      func=mdp.drum_command,
      params={"command_name": "drum"},
    ),
    "stick_tips_rel": ObservationTermCfg(
      func=mdp.stick_tips_rel,
      noise=Unoise(n_min=-0.005, n_max=0.005),
    ),
    "joint_pos": ObservationTermCfg(
      func=envs_mdp.joint_pos_rel,
      noise=Unoise(n_min=-0.01, n_max=0.01),
      params={"biased": True, "asset_cfg": upper_joints_cfg},
    ),
    "joint_vel": ObservationTermCfg(
      func=envs_mdp.joint_vel_rel,
      noise=Unoise(n_min=-0.5, n_max=0.5),
      params={"asset_cfg": upper_joints_cfg},
    ),
    "actions": ObservationTermCfg(func=mdp.last_action),
  }

  critic_terms = {
    "drum_command": ObservationTermCfg(
      func=mdp.drum_command,
      params={"command_name": "drum"},
    ),
    "stick_tips_rel": ObservationTermCfg(func=mdp.stick_tips_rel),
    "stick_tip_vel": ObservationTermCfg(func=mdp.stick_tip_velocities),
    "pad_forces": ObservationTermCfg(func=mdp.pad_contact_forces),
    "joint_pos": ObservationTermCfg(
      func=envs_mdp.joint_pos_rel,
      params={"asset_cfg": upper_joints_cfg},
    ),
    "joint_vel": ObservationTermCfg(
      func=envs_mdp.joint_vel_rel,
      params={"asset_cfg": upper_joints_cfg},
    ),
    "actions": ObservationTermCfg(func=mdp.last_action),
  }

  observations = {
    "actor": ObservationGroupCfg(
      terms=actor_terms,
      concatenate_terms=True,
      enable_corruption=True,
      history_length=1,
    ),
    "critic": ObservationGroupCfg(
      terms=critic_terms,
      concatenate_terms=True,
      enable_corruption=False,
      history_length=1,
    ),
  }

  actions: dict[str, ActionTermCfg] = {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot",
      actuator_names=UPPER_BODY_ACTUATOR_EXPRS,
      scale=G1_DRUMMER_ACTION_SCALE,
      use_default_offset=True,
    )
  }

  commands: dict[str, CommandTermCfg] = {
    "drum": DrumCommandCfg(
      resampling_time_range=(0.45, 0.85),
      hover_height=0.11,
      debug_vis=True,
    )
  }

  events = {
    "reset_robot": EventTermCfg(
      func=mdp.reset_seated_drummer,
      mode="reset",
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "upper_pos_jitter": 0.05,
      },
    ),
    "randomize_kit": EventTermCfg(
      func=mdp.randomize_drum_kit,
      mode="reset",
      params={
        "spread_range": (0.88, 1.12),
        "global_shift_xy": 0.04,
        "global_shift_z": 0.03,
        "pad_jitter_xy": 0.045,
        "pad_jitter_z": 0.035,
        "tilt_jitter_deg": 4.0,
      },
    ),
    "encoder_bias": EventTermCfg(
      mode="startup",
      func=dr.encoder_bias,
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "bias_range": (-0.01, 0.01),
      },
    ),
  }

  rewards = {
    "track_stick_trajectory": RewardTermCfg(
      func=mdp.track_stick_trajectory,
      weight=10.0,
      params={
        "command_name": "drum",
        "sigma_fine": 0.045,
        "sigma_coarse": 0.15,
      },
    ),
    "strike_impact": RewardTermCfg(
      func=mdp.strike_impact_reward,
      weight=12.0,
      params={
        "command_name": "drum",
        "force_thresh": 1.0,
        "force_opt": 16.0,
        "max_tip_xy_err": 0.16,
      },
    ),
    "rebound_clearance": RewardTermCfg(
      func=mdp.rebound_clearance_reward,
      weight=1.0,
      params={
        "command_name": "drum",
        "min_clearance_z": 0.085,
      },
    ),
    "wrong_pad_hit": RewardTermCfg(
      func=mdp.wrong_pad_hit_penalty,
      weight=-0.6,
      params={
        "command_name": "drum",
        "force_thresh": 0.8,
      },
    ),
    "shaft_collision": RewardTermCfg(
      func=mdp.shaft_collision_penalty,
      weight=-0.35,
      params={
        "sensor_prefix": "shaft_",
        "force_threshold": 0.8,
      },
    ),
    "overforce_penetration": RewardTermCfg(
      func=mdp.overforce_and_penetration_penalty,
      weight=-0.15,
      params={
        "command_name": "drum",
        "max_force_n": 28.0,
      },
    ),
    "waist_stillness": RewardTermCfg(
      func=mdp.waist_stillness_l2,
      weight=-0.8,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names="waist_.*_joint"),
      },
    ),
    "idle_arm_stillness": RewardTermCfg(
      func=mdp.idle_arm_stillness_l2,
      weight=-0.03,
      params={
        "command_name": "drum",
        "left_cfg": SceneEntityCfg("robot", joint_names="left_(shoulder|elbow|wrist)_.*_joint"),
        "right_cfg": SceneEntityCfg("robot", joint_names="right_(shoulder|elbow|wrist)_.*_joint"),
      },
    ),
    "wrist_torque_l2": RewardTermCfg(
      func=mdp.wrist_torque_l2,
      weight=-0.025,
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=".*_wrist_.*_joint"),
      },
    ),
    "action_rate_l2": RewardTermCfg(
      func=mdp.action_rate_upper_l2,
      weight=-0.06,
    ),
    "joint_vel_l2": RewardTermCfg(
      func=mdp.joint_vel_upper_l2,
      weight=-0.005,
      params={"asset_cfg": upper_joints_cfg},
    ),
    "joint_acc_l2": RewardTermCfg(
      func=mdp.joint_acc_upper_l2,
      weight=-1.5e-6,
      params={"asset_cfg": upper_joints_cfg},
    ),
    "joint_pos_limits": RewardTermCfg(
      func=mdp.joint_pos_limits,
      weight=-5.0,
      params={"asset_cfg": upper_joints_cfg},
    ),
  }

  terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
  }

  return ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      terrain=TerrainEntityCfg(terrain_type="plane"),
      num_envs=1,
      extent=2.0,
    ),
    observations=observations,
    actions=actions,
    commands=commands,
    events=events,
    rewards=rewards,
    terminations=terminations,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="torso_link",
      distance=1.8,
      elevation=-18.0,
      azimuth=135.0,
    ),
    sim=SimulationCfg(
      nconmax=None,
      njmax=450,
      mujoco=MujocoCfg(
        timestep=0.0025,
        iterations=12,
        ls_iterations=24,
        ccd_iterations=80,
      ),
    ),
    decimation=8,
    episode_length_s=15.0,
  )
