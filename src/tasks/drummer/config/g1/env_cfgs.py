"""Unitree G1 Drummer environment configuration."""

from __future__ import annotations

from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from src.assets.robots.unitree_g1.g1_drummer_constants import (
  ALL_PAD_NAMES,
  get_g1_drummer_robot_cfg,
  make_drum_pad_spec,
  make_drum_throne_spec,
)
from src.tasks.drummer import mdp
from src.tasks.drummer.drummer_env_cfg import make_drummer_env_cfg


def unitree_g1_drummer_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Build full Unitree G1 Drummer environment with movable mocap pads & contact sensors."""
  cfg = make_drummer_env_cfg()

  entities: dict[str, EntityCfg] = {
    "robot": get_g1_drummer_robot_cfg(),
    "throne": EntityCfg(spec_fn=make_drum_throne_spec),
  }
  for pad_name in ALL_PAD_NAMES:
    entities[pad_name] = EntityCfg(
      spec_fn=lambda n=pad_name: make_drum_pad_spec(n)
    )
  cfg.scene.entities = entities

  pad_sensors = tuple(
    ContactSensorCfg(
      name=f"{pad_name}_hit",
      primary=ContactMatch(
        mode="geom",
        pattern=r".*_stick_tip_col$",
        entity="robot",
      ),
      secondary=ContactMatch(
        mode="geom",
        pattern="pad_surface",
        entity=pad_name,
      ),
      fields=("found", "force"),
      reduce="netforce",
      num_slots=1,
    )
    for pad_name in ALL_PAD_NAMES
  )

  shaft_sensors = tuple(
    ContactSensorCfg(
      name=f"shaft_{pad_name}_hit",
      primary=ContactMatch(
        mode="geom",
        pattern=r".*_stick_shaft_col$",
        entity="robot",
      ),
      secondary=ContactMatch(
        mode="geom",
        pattern="pad_surface",
        entity=pad_name,
      ),
      fields=("found", "force"),
      reduce="netforce",
      num_slots=1,
    )
    for pad_name in ALL_PAD_NAMES
  )

  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern="waist_yaw_link", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=2,
  )
  cfg.scene.sensors = pad_sensors + shaft_sensors + (self_collision_cfg,)

  cfg.rewards["self_collisions"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-2.0,
    params={"sensor_name": "self_collision", "force_threshold": 5.0},
  )

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events["reset_robot"].params["upper_pos_jitter"] = 0.0
    # Slightly narrower play randomization or nominal kit spread visible on reset
    cfg.events["randomize_kit"].params["spread_range"] = (0.95, 1.05)

  return cfg
