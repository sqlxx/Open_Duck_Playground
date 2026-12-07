"""Training-step curricula for the joystick task."""

from __future__ import annotations

import torch


def head_command_scale(env, env_ids, stages: list[dict]) -> torch.Tensor:
  """Widens the sampled head command range as env.common_step_counter grows."""
  del env_ids
  cfg = env.command_manager.get_term("command").cfg
  for stage in stages:
    if env.common_step_counter >= stage["step"]:
      cfg.head_scale = stage["scale"]
  return torch.tensor(cfg.head_scale)
