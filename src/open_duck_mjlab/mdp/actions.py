"""Joint-position actions with control-step delay and an optional slew limit."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mjlab.envs.mdp.actions.actions import JointPositionAction, JointPositionActionCfg

from open_duck_mjlab.constants import (
    ACTION_DELAY_MAX_EXCLUSIVE,
    HEAD_ACTION_LIMIT,
    HEAD_SLICE,
    MAX_MOTOR_VELOCITY,
)
from open_duck_mjlab.mdp.reference import get_reference


@dataclass(kw_only=True)
class DuckJointPositionActionCfg(JointPositionActionCfg):
  delay_steps: int = ACTION_DELAY_MAX_EXCLUSIVE
  """Exclusive upper bound on the control-step lag. 3 means lags of 0, 1, or 2."""

  max_motor_velocity: float = 0.0
  """Absolute joint-target slew limit in rad/s. 0 disables it."""

  track_phase: bool = False
  reference_path: str = ""

  def build(self, env):
    return DuckJointPositionAction(self, env)


class DuckJointPositionAction(JointPositionAction):
  cfg: DuckJointPositionActionCfg

  def _find_targets(self, cfg):
    # Actuator-list order, not the kinematic-tree order.
    return self._entity.find_joints(tuple(cfg.actuator_names), preserve_order=True)

  def __init__(self, cfg: DuckJointPositionActionCfg, env):
    super().__init__(cfg, env)
    if isinstance(self._offset, torch.Tensor) and self._offset.dtype != torch.float32:
      self._offset = self._offset.float()
    self._history = torch.zeros(
      self.num_envs, 4, self.action_dim, device=self.device
    )
    if isinstance(self._offset, torch.Tensor):
      self._prev_target = self._offset.clone()
    else:
      self._prev_target = torch.full(
        (self.num_envs, self.action_dim), float(self._offset), device=self.device
      )
    self.head_overflow = torch.zeros(
      self.num_envs, HEAD_SLICE.stop - HEAD_SLICE.start, device=self.device
    )
    self.phase_index = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
    self.phase = torch.zeros(self.num_envs, 2, device=self.device)
    self._phase_steps = 1
    if cfg.track_phase:
      motion = get_reference(cfg.reference_path, self.device)
      self._phase_steps = max(motion.nb_steps_in_period, 1)

  @property
  def last_actions(self) -> torch.Tensor:
    """Raw policy actions from the three previous control steps, oldest last."""
    return self._history[:, 1:4]

  @property
  def motor_targets(self) -> torch.Tensor:
    return self._processed_actions

  def process_actions(self, actions: torch.Tensor) -> None:
    actions = actions.clone()
    # Past the clip every sample gives the same target, so PPO has no gradient
    # to pull the mean back without a penalty on the overflow.
    self.head_overflow = (actions[:, HEAD_SLICE].abs() - HEAD_ACTION_LIMIT).clamp(min=0.0)
    actions[:, HEAD_SLICE] = actions[:, HEAD_SLICE].clamp(
      -HEAD_ACTION_LIMIT, HEAD_ACTION_LIMIT
    )
    self._raw_actions[:] = actions
    self._history = torch.roll(self._history, shifts=1, dims=1)
    self._history[:, 0] = actions

    if self.cfg.delay_steps > 1:
      lag = torch.randint(0, self.cfg.delay_steps, (self.num_envs,), device=self.device)
      delayed = self._history[torch.arange(self.num_envs, device=self.device), lag]
    else:
      delayed = actions

    scale = self._scale
    offset = self._offset
    processed = delayed * scale + offset
    if self.cfg.max_motor_velocity > 0.0:
      delta = self.cfg.max_motor_velocity * self._env.step_dt
      processed = torch.maximum(processed, self._prev_target - delta)
      processed = torch.minimum(processed, self._prev_target + delta)
    self._processed_actions = processed
    self._prev_target = processed.detach().clone()

    if self.cfg.track_phase:
      self.phase_index = (self.phase_index + 1) % self._phase_steps
      angle = self.phase_index.to(torch.float32) / self._phase_steps * (2.0 * torch.pi)
      self.phase[:, 0] = torch.cos(angle)
      self.phase[:, 1] = torch.sin(angle)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    super().reset(env_ids)
    self._history[env_ids] = 0.0
    if isinstance(self._offset, torch.Tensor):
      self._prev_target[env_ids] = self._offset[env_ids]
    else:
      self._prev_target[env_ids] = self._offset
    self._processed_actions[env_ids] = self._prev_target[env_ids]
    self.head_overflow[env_ids] = 0.0
    self.phase_index[env_ids] = 0
    self.phase[env_ids] = 0.0
