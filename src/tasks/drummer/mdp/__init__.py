"""MDP terms for Unitree G1 Goal-Conditioned Drumming."""

from mjlab.envs.mdp import *  # noqa: F401, F403

from .drum_command import DrumCommand as DrumCommand
from .drum_command import DrumCommandCfg as DrumCommandCfg
from .events import (
  randomize_drum_kit as randomize_drum_kit,
)
from .events import (
  reset_seated_drummer as reset_seated_drummer,
)
from .observations import (
  drum_command as drum_command,
)
from .observations import (
  pad_contact_forces as pad_contact_forces,
)
from .observations import (
  stick_tip_velocities as stick_tip_velocities,
)
from .observations import (
  stick_tips_rel as stick_tips_rel,
)
from .rewards import (
  action_rate_upper_l2 as action_rate_upper_l2,
)
from .rewards import (
  idle_arm_stillness_l2 as idle_arm_stillness_l2,
)
from .rewards import (
  joint_acc_upper_l2 as joint_acc_upper_l2,
)
from .rewards import (
  joint_vel_upper_l2 as joint_vel_upper_l2,
)
from .rewards import (
  overforce_and_penetration_penalty as overforce_and_penetration_penalty,
)
from .rewards import (
  rebound_clearance_reward as rebound_clearance_reward,
)
from .rewards import (
  self_collision_cost as self_collision_cost,
)
from .rewards import (
  shaft_collision_penalty as shaft_collision_penalty,
)
from .rewards import (
  strike_impact_reward as strike_impact_reward,
)
from .rewards import (
  track_stick_trajectory as track_stick_trajectory,
)
from .rewards import (
  waist_stillness_l2 as waist_stillness_l2,
)
from .rewards import (
  wrist_torque_l2 as wrist_torque_l2,
)
from .rewards import (
  wrong_pad_hit_penalty as wrong_pad_hit_penalty,
)
