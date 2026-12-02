"""Environment that keeps the JAX reward scaling: sum(weight * term) * dt, clipped."""

from __future__ import annotations

import torch

from mjlab.envs import ManagerBasedRlEnv


class OpenDuckEnv(ManagerBasedRlEnv):
  def __init__(self, cfg, device: str, render_mode: str | None = None, **kwargs):
    super().__init__(cfg, device, render_mode=render_mode, **kwargs)
    # CPU MuJoCo keyframes come in as float64, while the Warp state is float32.
    data = self.scene["robot"].data
    for name in ("default_joint_pos", "default_joint_vel", "default_root_state"):
      value = getattr(data, name, None)
      if isinstance(value, torch.Tensor) and value.dtype != torch.float32:
        setattr(data, name, value.to(dtype=torch.float32))

  def step(self, action):
    observation, reward, terminated, truncated, extras = super().step(action)
    reward.clamp_(0.0, 10000.0)
    return observation, reward, terminated, truncated, extras
