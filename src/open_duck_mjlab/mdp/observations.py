"""Observations matching joystick._get_obs and standing._get_obs."""

from __future__ import annotations

import torch

from mjlab.sensor import BuiltinSensor, ContactSensor

from open_duck_mjlab.constants import (
    ACTUATOR_NAMES,
    DOF_VEL_SCALE,
    FEET_GEOMS,
    JOINT_POS_NOISE,
    JOINT_VEL_NOISE,
)
from open_duck_mjlab.mdp.actions import DuckJointPositionAction
from open_duck_mjlab.mdp.reference import get_reference
from open_duck_mjlab.robots.mini_v2 import robot


def _f32(value: torch.Tensor) -> torch.Tensor:
  """MuJoCo state is float64. The policy weights are float32."""
  if value.dtype == torch.float32:
    return value
  return value.to(dtype=torch.float32)


def _sensor(env, name: str) -> torch.Tensor:
  last_error = None
  for key in (f"robot/{name}", name):
    try:
      sensor = env.scene[key]
    except KeyError as exc:
      last_error = exc
      continue
    if not isinstance(sensor, BuiltinSensor):
      raise TypeError(f"{key} is {type(sensor)}, expected BuiltinSensor")
    return _f32(sensor.data)
  available = sorted(env.scene.sensors)
  raise KeyError(f"Sensor {name} not found. Available: {available}") from last_error


def _action(env) -> DuckJointPositionAction:
  action = env.action_manager.get_term("joint_pos")
  if not isinstance(action, DuckJointPositionAction):
    raise TypeError("joint_pos action is not DuckJointPositionAction")
  return action


def _noise_scale_for_joints() -> list[float]:
  scales = []
  for name in ACTUATOR_NAMES:
    if "_hip" in name:
      scales.append(JOINT_POS_NOISE["hip"])
    elif "_knee" in name:
      scales.append(JOINT_POS_NOISE["knee"])
    elif "_ankle" in name:
      scales.append(JOINT_POS_NOISE["ankle"])
    else:
      scales.append(0.0)
  return scales


_JOINT_POS_NOISE = None


def joint_pos_noise_scales(device) -> torch.Tensor:
  global _JOINT_POS_NOISE
  if _JOINT_POS_NOISE is None or _JOINT_POS_NOISE.device != torch.device(device):
    _JOINT_POS_NOISE = torch.tensor(_noise_scale_for_joints(), dtype=torch.float32, device=device)
  return _JOINT_POS_NOISE


def actuator_joint_ids(env) -> torch.Tensor:
  ids, names = robot(env).find_joints(ACTUATOR_NAMES, preserve_order=True)
  if tuple(names) != ACTUATOR_NAMES:
    raise RuntimeError(f"Actuator joints resolved as {names}")
  return torch.tensor(ids, device=env.device, dtype=torch.long)


def backlash_joint_ids(env) -> torch.Tensor | None:
  """One entry per actuator. -1 where that actuator has no backlash joint."""
  entity = robot(env)
  names = set(entity.joint_names)
  wanted = []
  present = []
  for actuator_name in ACTUATOR_NAMES:
    backlash_name = f"{actuator_name}_backlash"
    if backlash_name in names:
      wanted.append(backlash_name)
      present.append(True)
    else:
      present.append(False)
  if not wanted:
    return None
  ids, resolved = entity.find_joints(wanted, preserve_order=True)
  id_by_name = dict(zip(resolved, ids, strict=True))
  aligned = []
  for actuator_name in ACTUATOR_NAMES:
    backlash_name = f"{actuator_name}_backlash"
    aligned.append(id_by_name.get(backlash_name, -1))
  return torch.tensor(aligned, device=env.device, dtype=torch.long)


def _uniform_noise(value: torch.Tensor, amplitude: float | torch.Tensor) -> torch.Tensor:
  if isinstance(amplitude, torch.Tensor):
    span = amplitude
  else:
    if amplitude == 0.0:
      return value
    span = amplitude
  unit = torch.empty_like(value).uniform_(-1.0, 1.0)
  return value + unit * span


def joint_pos_with_backlash(env) -> torch.Tensor:
  entity = robot(env)
  joint_ids = actuator_joint_ids(env)
  position = entity.data.joint_pos[:, joint_ids]
  backlash_ids = backlash_joint_ids(env)
  if backlash_ids is None:
    return _f32(position)
  extra = torch.zeros_like(position)
  valid = backlash_ids >= 0
  if bool(valid.any()):
    extra[:, valid] = entity.data.joint_pos[:, backlash_ids[valid]]
  return _f32(position + extra)


def default_actuator_pos(env) -> torch.Tensor:
  entity = robot(env)
  return _f32(entity.data.default_joint_pos[:, actuator_joint_ids(env)])


def foot_contact(env) -> torch.Tensor:
  sensor = env.scene["feet_ground_contact"]
  if not isinstance(sensor, ContactSensor):
    raise TypeError("feet_ground_contact is not a ContactSensor")
  found = sensor.data.found
  if found is None:
    raise RuntimeError("Contact sensor is missing the 'found' field")
  if found.ndim == 3:
    found = found.amax(dim=-1)
  order = _foot_order(sensor.primary_names)
  return (found[:, order] > 0).to(dtype=torch.float32)


def feet_air_time(env) -> torch.Tensor:
  sensor = env.scene["feet_ground_contact"]
  air = sensor.data.current_air_time
  return _f32(air[:, _foot_order(sensor.primary_names)])


def _foot_order(names) -> list[int]:
  order = []
  for wanted in FEET_GEOMS:
    matches = [index for index, name in enumerate(names) if name.split("/")[-1] == wanted]
    if len(matches) != 1:
      raise RuntimeError(f"Expected one contact column for {wanted}, found {names}")
    order.append(matches[0])
  return order


def feet_velocity(env) -> torch.Tensor:
  left = _sensor(env, "left_foot_global_linvel")
  right = _sensor(env, "right_foot_global_linvel")
  return _f32(torch.cat((left, right), dim=-1))


def projected_gravity(env) -> torch.Tensor:
  """Gravity in the IMU site frame, matching site_xmat.T @ [0, 0, -1]."""
  quat = _sensor(env, "orientation")
  gravity = quat.new_tensor([0.0, 0.0, -1.0]).expand(quat.shape[0], 3)
  return _f32(_quat_rotate_inverse(quat, gravity))


def _quat_rotate_inverse(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
  xyz = quat[:, 1:]
  t = torch.cross(xyz, vec, dim=-1) * 2.0
  return vec - quat[:, :1] * t + torch.cross(xyz, t, dim=-1)


def policy_state(env) -> torch.Tensor:
  """Actor vector. Cached so the critic can reuse the same noise sample."""
  step = int(env.common_step_counter)
  cached = getattr(env, "_duck_policy_cache", None)
  if cached is not None and cached[0] == step:
    return cached[1]

  level = float(env.cfg.noise_level)
  gyro = _sensor(env, "gyro")
  accel = _sensor(env, "accelerometer")
  if level > 0.0:
    gyro = _uniform_noise(gyro, level * float(env.cfg.gyro_noise))
    accel = _uniform_noise(accel, level * float(env.cfg.accel_noise))

  command = env.command_manager.get_command("command")
  joint_pos = joint_pos_with_backlash(env) - default_actuator_pos(env)
  joint_vel = _f32(robot(env).data.joint_vel[:, actuator_joint_ids(env)] * DOF_VEL_SCALE)
  if level > 0.0:
    joint_pos = _uniform_noise(joint_pos, level * joint_pos_noise_scales(env.device))
    joint_vel = _uniform_noise(joint_vel, level * JOINT_VEL_NOISE * DOF_VEL_SCALE)

  action = _action(env)
  history = action.last_actions
  parts = [
    gyro,
    accel,
    command,
    joint_pos,
    joint_vel,
    history[:, 0],
    history[:, 1],
    history[:, 2],
  ]
  if env.cfg.duck_task == "joystick":
    parts.append(action.motor_targets)
  parts.append(foot_contact(env))
  if env.cfg.duck_task == "joystick":
    parts.append(action.phase)
  value = _f32(torch.cat(parts, dim=-1))
  env._duck_policy_cache = (step, value)
  return value


def clean_gyro(env) -> torch.Tensor:
  return _sensor(env, "gyro")


def clean_accelerometer(env) -> torch.Tensor:
  return _sensor(env, "accelerometer")


def clean_joint_pos_rel(env) -> torch.Tensor:
  return _f32(joint_pos_with_backlash(env) - default_actuator_pos(env))


def clean_joint_vel(env) -> torch.Tensor:
  return _f32(robot(env).data.joint_vel[:, actuator_joint_ids(env)])


def root_height(env) -> torch.Tensor:
  height = robot(env).data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  return _f32(height[:, None])


def actuator_force(env) -> torch.Tensor:
  return _f32(robot(env).data.actuator_force)


def local_linvel(env) -> torch.Tensor:
  return _sensor(env, "local_linvel")


def global_angvel(env) -> torch.Tensor:
  return _sensor(env, "global_angvel")


def reference_motion(env) -> torch.Tensor:
  action = _action(env)
  command = env.command_manager.get_command("command")
  motion = get_reference(env.cfg.reference_path, env.device)
  return _f32(motion.sample(command[:, 0], command[:, 1], command[:, 2], action.phase_index))


def imitation_index(env) -> torch.Tensor:
  return _action(env).phase_index.to(dtype=torch.float32)[:, None]


def imitation_phase(env) -> torch.Tensor:
  return _action(env).phase
