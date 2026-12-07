"""Reset noise, pushes, and the domain randomization used by the JAX runner."""

from __future__ import annotations

import torch

import mujoco
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

from open_duck_mjlab.constants import ROOT_BODY
from open_duck_mjlab.mdp.observations import actuator_joint_ids
from open_duck_mjlab.robots.mini_v2 import robot


def adopt_home_root(env, env_ids: torch.Tensor | None = None) -> None:
  """Use the home keyframe as the floating-base reset pose.

  ``joint_pos=None`` keeps the keyframe joint angles, but the root reset still
  comes from ``InitialStateCfg``, whose position is the origin. The feet then
  start below the plane. A MuJoCo plane only collides from above, so a push
  drops the duck through the floor and it keeps walking upside down.
  """
  del env_ids
  model = env.sim.mj_model
  key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "init_state")
  if key_id < 0:
    key_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")
  if key_id < 0:
    raise ValueError("The scene has no home keyframe")
  qpos = model.key(key_id).qpos
  root = robot(env).data.default_root_state
  pose = torch.as_tensor(qpos[:7], dtype=root.dtype, device=root.device)
  root[:, :7] = pose


def cast_float_defaults(env, env_ids: torch.Tensor | None = None) -> None:
  """CPU keyframe defaults are float64; Warp state tensors are float32."""
  del env_ids
  data = robot(env).data
  for name in ("default_joint_pos", "default_joint_vel", "default_root_state"):
    value = getattr(data, name, None)
    if isinstance(value, torch.Tensor) and value.dtype != torch.float32:
      setattr(data, name, value.to(dtype=torch.float32))


def scale_actuator_joints(
  env,
  env_ids: torch.Tensor | None,
  scale_range: tuple[float, float] = (0.5, 1.5),
) -> None:
  """Multiply actuated joint positions by U(scale_range), matching the JAX reset."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
  entity = robot(env)
  joint_ids = actuator_joint_ids(env)
  position = entity.data.joint_pos[env_ids][:, joint_ids].clone()
  velocity = entity.data.joint_vel[env_ids][:, joint_ids].clone()
  scale = torch.empty(len(env_ids), position.shape[-1], device=env.device).uniform_(*scale_range)
  position = position * scale
  entity.write_joint_state_to_sim(position, velocity, joint_ids=joint_ids, env_ids=env_ids)


def push_horizontal(
  env,
  env_ids: torch.Tensor | None,
  magnitude_range: tuple[float, float] = (0.1, 1.0),
) -> None:
  """Add a horizontal velocity kick in a random direction. Does not overwrite speed."""
  if env_ids is None or len(env_ids) == 0:
    return
  entity = robot(env)
  velocity = entity.data.root_link_vel_w[env_ids].clone()
  theta = torch.rand(len(env_ids), device=env.device) * (2.0 * torch.pi)
  magnitude = torch.empty(len(env_ids), device=env.device).uniform_(*magnitude_range)
  velocity[:, 0] = velocity[:, 0] + torch.cos(theta) * magnitude
  velocity[:, 1] = velocity[:, 1] + torch.sin(theta) * magnitude
  entity.write_root_link_velocity_to_sim(velocity, env_ids=env_ids)


def reset_root_yaw(
  env,
  env_ids: torch.Tensor | None,
  xy_range: float = 0.05,
  yaw_range: float = 3.14,
  vel_range: float = 0.05,
) -> None:
  """XY and yaw noise on the home pose, plus a uniform root velocity."""
  from mjlab.envs.mdp.events import reset_root_state_uniform

  reset_root_state_uniform(
    env,
    env_ids,
    pose_range={
      "x": (-xy_range, xy_range),
      "y": (-xy_range, xy_range),
      "z": (0.0, 0.0),
      "roll": (0.0, 0.0),
      "pitch": (0.0, 0.0),
      "yaw": (-yaw_range, yaw_range),
    },
    velocity_range={
      "x": (-vel_range, vel_range),
      "y": (-vel_range, vel_range),
      "z": (-vel_range, vel_range),
      "roll": (-vel_range, vel_range),
      "pitch": (-vel_range, vel_range),
      "yaw": (-vel_range, vel_range),
    },
    asset_cfg=SceneEntityCfg("robot"),
  )


@requires_model_fields("body_mass")
def add_torso_mass(
  env,
  env_ids: torch.Tensor | None,
  mass_range: tuple[float, float] = (-0.1, 0.1),
) -> None:
  """Add mass on top of the already-scaled torso mass.

  ``dr.body_mass`` always starts from the default field, so a second add event
  would discard the all-body scale. This reads the current value instead.
  """
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
  body_id = mujoco.mj_name2id(
    env.sim.mj_model, mujoco.mjtObj.mjOBJ_BODY, f"robot/{ROOT_BODY}"
  )
  if body_id < 0:
    raise ValueError(f"Body robot/{ROOT_BODY} was not found")
  delta = torch.empty(len(env_ids), device=env.device).uniform_(*mass_range)
  env.sim.model.body_mass[env_ids, body_id] += delta
