"""Terminations used by the JAX environments."""

from __future__ import annotations

import torch

from open_duck_mjlab.robots.mini_v2 import robot


def fallen(env) -> torch.Tensor:
  """Upside down, or the floating base has dropped through the floor.

  The floor is a one-sided plane. Once the base origin is below it, contact
  no longer holds the duck up and the gait continues underneath.
  """
  if "robot/upvector" in env.scene.sensors:
    upvector = env.scene["robot/upvector"].data
  else:
    upvector = env.scene["upvector"].data
  upside_down = upvector[:, 2] < 0.0
  height = robot(env).data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  buried = height < 0.0
  return upside_down | buried
