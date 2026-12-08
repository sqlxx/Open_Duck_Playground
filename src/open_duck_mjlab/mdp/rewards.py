"""Reward terms ported from the JAX joystick and standing tasks."""

from __future__ import annotations

import torch

from open_duck_mjlab.constants import HEAD_SLICE, LEFT_LEG_SLICE, RIGHT_LEG_SLICE
from open_duck_mjlab.mdp.observations import (
    actuator_joint_ids,
    clean_gyro,
    default_actuator_pos,
    foot_contact,
    local_linvel,
    reference_motion,
)
from open_duck_mjlab.mdp.actions import DuckJointPositionAction
from open_duck_mjlab.robots.mini_v2 import robot


def _command(env) -> torch.Tensor:
  return env.command_manager.get_command("command")


def _actuator_pos(env) -> torch.Tensor:
  return robot(env).data.joint_pos[:, actuator_joint_ids(env)]


def _actuator_vel(env) -> torch.Tensor:
  return robot(env).data.joint_vel[:, actuator_joint_ids(env)]


def _action(env) -> DuckJointPositionAction:
  return env.action_manager.get_term("joint_pos")


def tracking_lin_vel(env) -> torch.Tensor:
  command = _command(env)
  velocity = local_linvel(env)
  error_x = torch.square(command[:, 0] - velocity[:, 0])
  error_y = (velocity[:, 1] - command[:, 1]).abs() - 0.1
  error_y = torch.square(error_y.clamp(min=0.0))
  sigma = float(env.cfg.tracking_sigma)
  return _f32(torch.nan_to_num(torch.exp(-(error_x + error_y) / sigma)))


def tracking_ang_vel(env) -> torch.Tensor:
  command = _command(env)
  gyro = clean_gyro(env)
  error = torch.square(command[:, 2] - gyro[:, 2])
  sigma = float(env.cfg.tracking_sigma)
  return _f32(torch.nan_to_num(torch.exp(-error / sigma)))


def torques(env) -> torch.Tensor:
  force = robot(env).data.actuator_force
  return _f32(torch.nan_to_num(torch.sum(torch.square(force), dim=-1)))


def action_rate(env) -> torch.Tensor:
  action = _action(env)
  current = action.raw_action
  previous = action.last_actions[:, 0]
  return _f32(torch.nan_to_num(torch.sum(torch.square(current - previous), dim=-1)))


def head_action_overflow(env) -> torch.Tensor:
  """Squared head-action excess past the clip, measured before clipping."""
  overflow = _action(env).head_overflow
  return _f32(torch.nan_to_num(torch.sum(torch.square(overflow), dim=-1)))


def _f32(value: torch.Tensor) -> torch.Tensor:
  if value.dtype == torch.float32:
    return value
  return value.to(dtype=torch.float32)


def alive(env) -> torch.Tensor:
  return torch.ones(env.num_envs, device=env.device, dtype=torch.float32)


def stand_still(env) -> torch.Tensor:
  command = _command(env)
  position = _actuator_pos(env)
  velocity = _actuator_vel(env)
  default = default_actuator_pos(env)
  if env.cfg.ignore_head_in_stand:
    pose_cost = (position[:, LEFT_LEG_SLICE] - default[:, LEFT_LEG_SLICE]).abs().sum(-1)
    pose_cost = pose_cost + (position[:, RIGHT_LEG_SLICE] - default[:, RIGHT_LEG_SLICE]).abs().sum(-1)
    vel_cost = velocity[:, LEFT_LEG_SLICE].abs().sum(-1) + velocity[:, RIGHT_LEG_SLICE].abs().sum(-1)
  else:
    pose_cost = (position - default).abs().sum(-1)
    vel_cost = velocity.abs().sum(-1)
  active = torch.linalg.norm(command[:, :3], dim=-1) < 0.01
  return _f32(torch.nan_to_num(pose_cost + vel_cost) * active)


def orientation(env) -> torch.Tensor:
  upvector = env.scene["robot/upvector"].data if "robot/upvector" in env.scene.sensors else env.scene["upvector"].data
  return _f32(torch.nan_to_num(torch.sum(torch.square(upvector[:, :2]), dim=-1)))


def head_pos(env) -> torch.Tensor:
  command = _command(env)
  position = _actuator_pos(env)[:, HEAD_SLICE]
  error = torch.sum(torch.square(position - command[:, 3:]), dim=-1)
  moving = torch.linalg.norm(command[:, :3], dim=-1) > 0.01
  return _f32(torch.nan_to_num(error) * moving)


def _head_error(env) -> torch.Tensor:
  position = _actuator_pos(env)[:, HEAD_SLICE]
  default = default_actuator_pos(env)[:, HEAD_SLICE]
  return (position - default) - _command(env)[:, 3:]


def head_pose_tracking(env, std: float = 0.5) -> torch.Tensor:
  """Mean over the head joints, so one far-off joint does not zero the others."""
  error = _head_error(env)
  return _f32(torch.nan_to_num(torch.exp(-torch.square(error / std)).mean(dim=-1)))


def head_pose_bias(env, tau_s: float = 1.0) -> torch.Tensor:
  """L1 on a time-averaged head error.

  Walking shakes the head, and a tight instantaneous tolerance makes standing
  still score higher than stepping. Averaging over tau_s cancels the shake and
  leaves only the droop the policy can hold up against.
  """
  error = _head_error(env)
  ema = getattr(env, "_head_bias_ema", None)
  if ema is None or ema.shape != error.shape:
    ema = torch.zeros_like(error)
  ema = torch.where((env.episode_length_buf <= 1)[:, None], torch.zeros_like(ema), ema)
  alpha = min(1.0, float(env.step_dt) / max(tau_s, 1.0e-6))
  ema = (1.0 - alpha) * ema + alpha * torch.nan_to_num(error)
  env._head_bias_ema = ema
  return _f32(ema.abs().mean(dim=-1))


def imitation(env) -> torch.Tensor:
  if not env.cfg.use_imitation:
    return torch.zeros(env.num_envs, device=env.device)
  command = _command(env)
  reference = reference_motion(env)
  entity = robot(env)
  base_lin = entity.data.root_link_lin_vel_w
  base_ang = entity.data.root_link_ang_vel_w
  joint_pos = _actuator_pos(env)
  joint_vel = _actuator_vel(env)
  contact = foot_contact(env)

  cmd_norm = torch.linalg.norm(command[:, :3], dim=-1)
  ref_joint_pos = torch.cat((reference[:, :5], reference[:, 11:16]), dim=-1)
  leg_pos = torch.cat((joint_pos[:, :5], joint_pos[:, 9:]), dim=-1)
  ref_joint_vel = torch.cat((reference[:, 16:21], reference[:, 27:32]), dim=-1)
  leg_vel = torch.cat((joint_vel[:, :5], joint_vel[:, 9:]), dim=-1)
  ref_contacts = (reference[:, 32:34] > 0.5).to(contact.dtype)
  ref_lin = reference[:, 34:37]
  ref_ang = reference[:, 37:40]

  reward = (
    torch.exp(-8.0 * torch.sum(torch.square(base_lin[:, :2] - ref_lin[:, :2]), dim=-1))
    + torch.exp(-8.0 * torch.square(base_lin[:, 2] - ref_lin[:, 2]))
    + torch.exp(-2.0 * torch.sum(torch.square(base_ang[:, :2] - ref_ang[:, :2]), dim=-1)) * 0.5
    + torch.exp(-2.0 * torch.square(base_ang[:, 2] - ref_ang[:, 2])) * 0.5
    - torch.sum(torch.square(leg_pos - ref_joint_pos), dim=-1) * 15.0
    - torch.sum(torch.square(leg_vel - ref_joint_vel), dim=-1) * 1.0e-3
    + torch.sum(contact == ref_contacts, dim=-1)
  )
  reward = reward * (cmd_norm > 0.01)
  return _f32(torch.nan_to_num(reward))
