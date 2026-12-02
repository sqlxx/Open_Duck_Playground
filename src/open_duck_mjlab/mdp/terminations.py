"""Terminations used by the JAX environments."""

from __future__ import annotations

import torch


def fallen(env) -> torch.Tensor:
  """Site up-axis points downward, matching ``upvector[-1] < 0``."""
  if "robot/upvector" in env.scene.sensors:
    upvector = env.scene["robot/upvector"].data
  else:
    upvector = env.scene["upvector"].data
  return upvector[:, 2] < 0.0
