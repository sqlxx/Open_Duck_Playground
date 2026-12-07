"""7-D command: planar velocity plus four head joint targets."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

from open_duck_mjlab.constants import COMMAND_RESAMPLE_S, ZERO_COMMAND_PROB


@dataclass(kw_only=True)
class DuckCommandCfg(CommandTermCfg):
  entity_name: str = "robot"
  lin_vel_x: tuple[float, float] = (0.0, 0.0)
  lin_vel_y: tuple[float, float] = (0.0, 0.0)
  ang_vel_yaw: tuple[float, float] = (0.0, 0.0)
  neck_pitch: tuple[float, float] = (-0.34, 1.1)
  head_pitch: tuple[float, float] = (-0.78, 0.78)
  head_yaw: tuple[float, float] = (-1.5, 1.5)
  head_roll: tuple[float, float] = (-0.5, 0.5)
  head_scale: float = 1.0
  """Shrinks the head ranges about zero. The head curriculum raises it to 1."""
  zero_prob: float = ZERO_COMMAND_PROB
  fix_velocity: bool = False
  resampling_time_range: tuple[float, float] = (COMMAND_RESAMPLE_S, COMMAND_RESAMPLE_S)

  def build(self, env) -> DuckCommand:
    return DuckCommand(self, env)


class DuckCommand(CommandTerm):
  cfg: DuckCommandCfg

  def __init__(self, cfg: DuckCommandCfg, env):
    super().__init__(cfg, env)
    self._command = torch.zeros(self.num_envs, 7, device=self.device)

  @property
  def command(self) -> torch.Tensor:
    return self._command

  def _update_metrics(self) -> None:
    return

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    del env_ids

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    n = len(env_ids)
    device = self.device
    sampled = torch.zeros(n, 7, device=device)
    if not self.cfg.fix_velocity:
      sampled[:, 0] = _uniform(n, self.cfg.lin_vel_x, device)
      sampled[:, 1] = _uniform(n, self.cfg.lin_vel_y, device)
      sampled[:, 2] = _uniform(n, self.cfg.ang_vel_yaw, device)
    scale = self.cfg.head_scale
    sampled[:, 3] = _uniform(n, self.cfg.neck_pitch, device) * scale
    sampled[:, 4] = _uniform(n, self.cfg.head_pitch, device) * scale
    sampled[:, 5] = _uniform(n, self.cfg.head_yaw, device) * scale
    sampled[:, 6] = _uniform(n, self.cfg.head_roll, device) * scale
    zero = torch.rand(n, device=device) < self.cfg.zero_prob
    sampled = torch.where(zero[:, None], torch.zeros_like(sampled), sampled)
    self._command[env_ids] = sampled


def _uniform(n: int, bounds: tuple[float, float], device) -> torch.Tensor:
  return torch.empty(n, device=device).uniform_(bounds[0], bounds[1])
