"""Play an exported policy in the MuJoCo viewer.

The observation vector follows the training actor for the task stored in the
ONNX metadata. Joystick policies include motor targets and the gait phase.
Standing policies stop after the three previous actions and the foot contacts.
"""

from __future__ import annotations

import time

import mujoco
import mujoco.viewer
import numpy as np
import onnx
import onnxruntime

from open_duck_mjlab.constants import (
    ACTUATOR_NAMES,
    FEET_GEOMS,
    FLOOR_GEOM,
    HEAD_ACTION_LIMIT,
    HEAD_SLICE,
    JOYSTICK_HEAD_RANGES,
    JOYSTICK_VEL_RANGES,
    SCENES,
    STANDING_HEAD_RANGES,
)


def _metadata(path: str) -> dict[str, str]:
  model = onnx.load(path)
  return {item.key: item.value for item in model.metadata_props}


def _csv(value: str) -> list[str]:
  return [part for part in value.split(",") if part != ""]


def _sensor(model: mujoco.MjModel, data: mujoco.MjData, name: str) -> np.ndarray:
  sensor_id = model.sensor(name).id
  start = int(model.sensor_adr[sensor_id])
  width = int(model.sensor_dim[sensor_id])
  return np.array(data.sensordata[start : start + width], dtype=np.float32)


def _joint_vector(model: mujoco.MjModel, data: mujoco.MjData, names: list[str], field: str) -> np.ndarray:
  values = []
  joint_names = {model.joint(i).name for i in range(model.njnt)}
  for name in names:
    if name not in joint_names:
      values.append(0.0)
      continue
    joint = data.joint(name)
    values.append(float(getattr(joint, field)[0]))
  return np.asarray(values, dtype=np.float32)


def joint_position_with_backlash(
  model: mujoco.MjModel, data: mujoco.MjData, actuator_names: list[str]
) -> np.ndarray:
  position = _joint_vector(model, data, actuator_names, "qpos")
  backlash = _joint_vector(
    model, data, [f"{name}_backlash" for name in actuator_names], "qpos"
  )
  return position + backlash


def foot_contact(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
  contact = np.zeros(len(FEET_GEOMS), dtype=np.float32)
  floor_id = model.geom(FLOOR_GEOM).id
  foot_ids = [model.geom(name).id for name in FEET_GEOMS]
  for index in range(data.ncon):
    geom1 = int(data.contact[index].geom1)
    geom2 = int(data.contact[index].geom2)
    for foot_index, foot_id in enumerate(foot_ids):
      if foot_id in (geom1, geom2) and floor_id in (geom1, geom2):
        contact[foot_index] = 1.0
  return contact


def policy_observation(
  model: mujoco.MjModel,
  data: mujoco.MjData,
  *,
  task: str,
  command: np.ndarray,
  actuator_names: list[str],
  default_position: np.ndarray,
  last_actions: np.ndarray,
  motor_targets: np.ndarray,
  phase: np.ndarray,
  dof_vel_scale: float,
) -> np.ndarray:
  joint_pos = joint_position_with_backlash(model, data, actuator_names) - default_position
  joint_vel = _joint_vector(model, data, actuator_names, "qvel") * dof_vel_scale
  parts = [
    _sensor(model, data, "gyro"),
    _sensor(model, data, "accelerometer"),
    np.asarray(command, dtype=np.float32),
    joint_pos,
    joint_vel,
    last_actions[0],
    last_actions[1],
    last_actions[2],
  ]
  if task == "joystick":
    parts.append(np.asarray(motor_targets, dtype=np.float32))
  parts.append(foot_contact(model, data))
  if task == "joystick":
    parts.append(np.asarray(phase, dtype=np.float32))
  return np.concatenate(parts).astype(np.float32)


class OnnxPolicy:
  def __init__(self, path: str):
    self.session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    self.input_name = self.session.get_inputs()[0].name

  def infer(self, observation: np.ndarray) -> np.ndarray:
    outputs = self.session.run(None, {self.input_name: observation[None].astype(np.float32)})
    return np.asarray(outputs[0][0], dtype=np.float32)


class MujocoInfer:
  def __init__(self, onnx_path: str, scene: str = "flat", backlash: bool = False):
    meta = _metadata(onnx_path)
    if "duck_task" not in meta:
      raise ValueError("ONNX metadata has no duck_task. Export it with OpenDuckRunner.")
    self.task = meta["duck_task"]
    self.dof_vel_scale = float(meta.get("dof_vel_scale", "0.05"))
    self.action_scale = float(meta.get("action_scale_scalar", "0.25"))
    self.max_motor_velocity = float(meta.get("max_motor_velocity", "0"))
    self.use_slew = float(meta.get("use_motor_speed_limits", "0")) > 0.0
    self.phase_steps = int(float(meta.get("phase_steps", "0")))
    self.actuator_names = _csv(meta["actuator_names"]) if "actuator_names" in meta else list(ACTUATOR_NAMES)

    xml_path = SCENES[(scene, backlash)]
    self.model = mujoco.MjModel.from_xml_path(str(xml_path))
    self.model.opt.timestep = 0.002
    self.data = mujoco.MjData(self.model)
    self.decimation = 10

    if "actuator_default_pos" in meta:
      self.default_position = np.asarray(_csv_floats(meta["actuator_default_pos"]), dtype=np.float32)
    else:
      ctrl = self.model.keyframe("home").ctrl
      by_name = {self.model.actuator(i).name: float(ctrl[i]) for i in range(self.model.nu)}
      self.default_position = np.asarray([by_name[name] for name in self.actuator_names], dtype=np.float32)

    self.policy = OnnxPolicy(onnx_path)
    self.commands = np.zeros(7, dtype=np.float32)
    self.last_actions = np.zeros((3, len(self.actuator_names)), dtype=np.float32)
    self._queued_action = np.zeros(len(self.actuator_names), dtype=np.float32)
    self.motor_targets = self.default_position.copy()
    self.prev_motor_targets = self.default_position.copy()
    self.phase_index = 0
    self.phase = np.zeros(2, dtype=np.float32)
    self._reset_requested = False
    self.head_control = self.task == "standing"
    self.velocity_ranges = JOYSTICK_VEL_RANGES
    self.head_ranges = STANDING_HEAD_RANGES if self.task == "standing" else JOYSTICK_HEAD_RANGES
    mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.keyframe("home").id)

  def observation(self) -> np.ndarray:
    return policy_observation(
      self.model,
      self.data,
      task=self.task,
      command=self.commands,
      actuator_names=self.actuator_names,
      default_position=self.default_position,
      last_actions=self.last_actions,
      motor_targets=self.motor_targets,
      phase=self.phase,
      dof_vel_scale=self.dof_vel_scale,
    )

  def _advance_phase(self) -> None:
    if self.task != "joystick" or self.phase_steps <= 0:
      return
    self.phase_index = (self.phase_index + 1) % self.phase_steps
    angle = self.phase_index / self.phase_steps * 2.0 * np.pi
    self.phase[:] = (np.cos(angle), np.sin(angle))

  def apply_action(self, action: np.ndarray) -> None:
    action = np.array(action, dtype=np.float32, copy=True)
    action[HEAD_SLICE] = np.clip(
      action[HEAD_SLICE], -HEAD_ACTION_LIMIT, HEAD_ACTION_LIMIT
    )
    targets = self.default_position + action * self.action_scale
    if self.use_slew and self.max_motor_velocity > 0.0:
      delta = self.max_motor_velocity * self.model.opt.timestep * self.decimation
      targets = np.clip(targets, self.prev_motor_targets - delta, self.prev_motor_targets + delta)
    self.motor_targets = targets.astype(np.float32)
    self.prev_motor_targets = self.motor_targets.copy()
    # The observation that sees this motor target still carries the older action.
    self.last_actions = np.roll(self.last_actions, 1, axis=0)
    self.last_actions[0] = self._queued_action
    self._queued_action = np.asarray(action, dtype=np.float32)
    self.data.ctrl[:] = self.motor_targets

  def reset_to_home(self) -> None:
    """Put the duck back on the home keyframe and clear the policy history."""
    mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.keyframe("home").id)
    mujoco.mj_forward(self.model, self.data)
    self.last_actions[:] = 0.0
    self._queued_action[:] = 0.0
    self.motor_targets = self.default_position.copy()
    self.prev_motor_targets = self.default_position.copy()
    self.phase_index = 0
    self.phase[:] = 0.0
    self.data.ctrl[:] = self.motor_targets

  def fallen(self) -> bool:
    up = _sensor(self.model, self.data, "upvector")
    return float(up[2]) < 0.0 or float(self.data.qpos[2]) < 0.0

  def key_callback(self, keycode: int) -> None:
    if keycode in (257, 259):  # Enter, Backspace
      self._reset_requested = True
      return
    if keycode == 72:  # h
      self.head_control = not self.head_control
    command = np.zeros(7, dtype=np.float32)
    if not self.head_control:
      ranges = self.velocity_ranges
      if keycode == 265:
        command[0] = ranges["lin_vel_x"][1]
      elif keycode == 264:
        command[0] = ranges["lin_vel_x"][0]
      elif keycode == 263:
        command[1] = ranges["lin_vel_y"][1]
      elif keycode == 262:
        command[1] = ranges["lin_vel_y"][0]
      elif keycode == 81:
        command[2] = ranges["ang_vel_yaw"][1]
      elif keycode == 69:
        command[2] = ranges["ang_vel_yaw"][0]
    else:
      ranges = self.head_ranges
      if keycode == 265:
        command[4] = ranges["head_pitch"][1]
      elif keycode == 264:
        command[4] = ranges["head_pitch"][0]
      elif keycode == 263:
        command[5] = ranges["head_yaw"][1]
      elif keycode == 262:
        command[5] = ranges["head_yaw"][0]
      elif keycode == 81:
        command[6] = ranges["head_roll"][1]
      elif keycode == 69:
        command[6] = ranges["head_roll"][0]
    if keycode in (72, 265, 264, 263, 262, 81, 69):
      self.commands = command

  def run(self) -> None:
    with mujoco.viewer.launch_passive(
      self.model,
      self.data,
      show_left_ui=False,
      show_right_ui=False,
      key_callback=self.key_callback,
    ) as viewer:
      counter = 0
      while viewer.is_running():
        start = time.time()
        mujoco.mj_step(self.model, self.data)
        counter += 1
        if self._reset_requested or self.fallen():
          self.reset_to_home()
          self._reset_requested = False
          counter = 0
          viewer.sync()
          continue
        if counter % self.decimation == 0:
          action = self.policy.infer(self.observation())
          self.apply_action(action)
          self._advance_phase()
        viewer.sync()
        remaining = self.model.opt.timestep - (time.time() - start)
        if remaining > 0:
          time.sleep(remaining)


def _csv_floats(value: str) -> list[float]:
  return [float(part) for part in _csv(value)]


def main() -> None:
  import argparse

  parser = argparse.ArgumentParser()
  parser.add_argument("-o", "--onnx_model_path", required=True)
  parser.add_argument("--scene", choices=("flat", "rough"), default="flat")
  parser.add_argument("--backlash", action="store_true")
  args = parser.parse_args()
  MujocoInfer(args.onnx_model_path, args.scene, args.backlash).run()


if __name__ == "__main__":
  main()
