"""Goal-conditioned rhythmic drum-strike command generator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from src.assets.robots.unitree_g1.g1_drummer_constants import (
  ALL_PAD_NAMES,
  DRUM_PAD_CONFIGS,
  LEFT_PAD_NAMES,
  RIGHT_PAD_NAMES,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.viewer.debug_visualizer import DebugVisualizer

# Left pad pool indices inside ALL_PAD_NAMES = (hihat=0, crash=1, snare=2, tom1=3, tom2=4, ride=5)
_LEFT_IDX = torch.tensor([ALL_PAD_NAMES.index(n) for n in LEFT_PAD_NAMES], dtype=torch.long)
_RIGHT_IDX = torch.tensor([ALL_PAD_NAMES.index(n) for n in RIGHT_PAD_NAMES], dtype=torch.long)
_SNARE_IDX = ALL_PAD_NAMES.index("snare")


class DrumCommand(CommandTerm):
  """Generates per-beat left/right drum target positions, hand activations, and beat phase."""

  cfg: DrumCommandCfg

  def __init__(self, cfg: DrumCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    n = self.num_envs
    d = self.device

    self.left_pad_idx = torch.zeros(n, dtype=torch.long, device=d)
    self.right_pad_idx = torch.full((n,), ALL_PAD_NAMES.index("ride"), dtype=torch.long, device=d)
    self.active_l = torch.ones(n, device=d)
    self.active_r = torch.zeros(n, device=d)
    self.beat_duration = torch.full((n,), 0.65, device=d)
    self.beat_phase = torch.zeros(n, device=d)

    self.pad_surfaces_w = torch.zeros(n, len(ALL_PAD_NAMES), 3, device=d)
    self.target_l_w = torch.zeros(n, 3, device=d)
    self.target_r_w = torch.zeros(n, 3, device=d)
    self.desired_tip_l_w = torch.zeros(n, 3, device=d)
    self.desired_tip_r_w = torch.zeros(n, 3, device=d)
    self._command = torch.zeros(n, 10, device=d)

    # Normal surface height offset above each pad body origin
    self._half_heights = torch.tensor(
      [DRUM_PAD_CONFIGS[name]["half_h"] + 0.002 for name in ALL_PAD_NAMES],
      device=d,
      dtype=torch.float32,
    )

    self._pelvis_body_idx = env.scene["robot"].find_bodies("pelvis")[0][0]
    self._left_idx_pool = _LEFT_IDX.to(d)
    self._right_idx_pool = _RIGHT_IDX.to(d)

  @property
  def command(self) -> torch.Tensor:
    return self._command

  def _update_metrics(self) -> None:
    robot = self._env.scene["robot"]
    l_sid = robot.find_sites("left_stick_tip")[0][0]
    r_sid = robot.find_sites("right_stick_tip")[0][0]
    l_tip = robot.data.site_pos_w[:, l_sid]
    r_tip = robot.data.site_pos_w[:, r_sid]

    err_l = torch.norm(l_tip - self.desired_tip_l_w, dim=-1)
    err_r = torch.norm(r_tip - self.desired_tip_r_w, dim=-1)
    self.metrics["mean_tip_error_cm"] = 50.0 * (err_l + err_r)  # cm

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    m = len(env_ids)
    if m == 0:
      return
    d = self.device

    # Sample beat period (between ~68 BPM and 130 BPM)
    lo_t, hi_t = self.cfg.resampling_time_range
    dur = torch.empty(m, device=d).uniform_(lo_t, hi_t)
    self.beat_duration[env_ids] = dur
    self.time_left[env_ids] = dur

    # Sample target pads for left (hihat/crash/snare) & right (snare/tom1/tom2/ride)
    li = self._left_idx_pool[torch.randint(0, len(self._left_idx_pool), (m,), device=d)]
    ri = self._right_idx_pool[torch.randint(0, len(self._right_idx_pool), (m,), device=d)]

    # Prevent both hands from targeting snare on the exact same beat
    both_snare = (li == _SNARE_IDX) & (ri == _SNARE_IDX)
    if both_snare.any():
      ri[both_snare] = ALL_PAD_NAMES.index("ride")

    self.left_pad_idx[env_ids] = li
    self.right_pad_idx[env_ids] = ri

    # Sample hand activation mode: 40% left only, 40% right only, 20% both hands simultaneously
    u = torch.rand(m, device=d)
    act_l = (u < 0.40) | (u >= 0.80)
    act_r = u >= 0.40
    self.active_l[env_ids] = act_l.float()
    self.active_r[env_ids] = act_r.float()

  def _refresh_pad_surfaces_w(self) -> None:
    for i, name in enumerate(ALL_PAD_NAMES):
      ent = self._env.scene[name]
      # site_pos_w has shape [num_envs, 1, 3] for 'pad_target'
      self.pad_surfaces_w[:, i, :] = ent.data.site_pos_w[:, 0, :]

  def _compute_strike_profile(self, phase: torch.Tensor) -> torch.Tensor:
    """Returns scalar weight in [0, 1]: 0=hover(+hover_h), 1=on_pad at phase=0.62."""
    # Strike down cleanly from 0.40 -> 0.62 and rebound cleanly 0.62 -> 0.84
    down = ((phase - 0.40) / 0.22).clamp(0.0, 1.0)
    up = (1.0 - (phase - 0.62) / 0.22).clamp(0.0, 1.0)
    bell = torch.where(phase <= 0.62, down, up)
    #Smooth cosine-like curve
    return 0.5 - 0.5 * torch.cos(torch.pi * bell)

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    self._refresh_pad_surfaces_w()

    # phase goes smoothly from 0.0 -> 1.0 over each beat_duration
    phase = (1.0 - self.time_left / self.beat_duration.clamp(min=1e-3)).clamp(0.0, 1.0)
    self.beat_phase = phase

    idx_l = self.left_pad_idx[:, None, None].expand(-1, 1, 3)
    idx_r = self.right_pad_idx[:, None, None].expand(-1, 1, 3)
    self.target_l_w = torch.gather(self.pad_surfaces_w, 1, idx_l).squeeze(1)
    self.target_r_w = torch.gather(self.pad_surfaces_w, 1, idx_r).squeeze(1)

    hover_vec = torch.tensor([0.0, 0.0, self.cfg.hover_height], device=self.device)
    strike_w = self._compute_strike_profile(phase).unsqueeze(1)  # [B, 1]

    alpha_l = strike_w * self.active_l.unsqueeze(1)
    alpha_r = strike_w * self.active_r.unsqueeze(1)

    self.desired_tip_l_w = self.target_l_w + (1.0 - alpha_l) * hover_vec
    self.desired_tip_r_w = self.target_r_w + (1.0 - alpha_r) * hover_vec

    # Express target pad centers in robot pelvis frame (origin-invariant across parallel envs)
    pelvis_pos_w = self._env.scene["robot"].data.body_link_pos_w[:, self._pelvis_body_idx]
    target_l_rel = self.target_l_w - pelvis_pos_w
    target_r_rel = self.target_r_w - pelvis_pos_w

    angle = 2.0 * torch.pi * phase
    self._command[:, 0:3] = target_l_rel
    self._command[:, 3:6] = target_r_rel
    self._command[:, 6] = self.active_l
    self._command[:, 7] = self.active_r
    self._command[:, 8] = torch.sin(angle)
    self._command[:, 9] = torch.cos(angle)

  def _debug_vis_impl(self, visualizer: "DebugVisualizer") -> None:
    env_idx = visualizer.env_idx
    p_l = self.desired_tip_l_w[env_idx].detach().cpu().numpy()
    p_r = self.desired_tip_r_w[env_idx].detach().cpu().numpy()
    c_l = (0.1, 0.9, 0.2, 0.9) if self.active_l[env_idx] > 0.5 else (0.2, 0.6, 0.9, 0.5)
    c_r = (0.9, 0.2, 0.2, 0.9) if self.active_r[env_idx] > 0.5 else (0.2, 0.6, 0.9, 0.5)
    visualizer.add_sphere(p_l, 0.020, c_l, label="drum_target_l")
    visualizer.add_sphere(p_r, 0.020, c_r, label="drum_target_r")


@dataclass(kw_only=True)
class DrumCommandCfg(CommandTermCfg):
  resampling_time_range: tuple[float, float] = (0.45, 0.85)
  hover_height: float = 0.11

  def build(self, env: ManagerBasedRlEnv) -> DrumCommand:
    return DrumCommand(self, env)
