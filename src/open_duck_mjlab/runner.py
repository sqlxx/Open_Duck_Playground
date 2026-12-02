"""ONNX export metadata for the duck observation and action contract."""

import torch
from mjlab.rl.runner import MjlabOnPolicyRunner

from open_duck_mjlab.constants import ACTION_SCALE, DOF_VEL_SCALE
from open_duck_mjlab.mdp.actions import DuckJointPositionAction


def _clip_reward(env) -> None:
  """Train constructs ManagerBasedRlEnv directly, so clip on that instance."""
  if getattr(env, "_duck_reward_clipped", False):
    return
  original = env.step

  def step(action, _original=original):
    observation, reward, terminated, truncated, extras = _original(action)
    reward.clamp_(0.0, 10000.0)
    return observation, reward, terminated, truncated, extras

  env.step = step
  env._duck_reward_clipped = True


class OpenDuckRunner(MjlabOnPolicyRunner):
  export_onnx_on_save = True

  def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
    _clip_reward(env.unwrapped)
    super().__init__(env, train_cfg, log_dir=log_dir, device=device)

  def get_export_metadata(self, run_name: str) -> dict[str, list | str | float]:
    metadata = super().get_export_metadata(run_name)
    env = self.env.unwrapped
    action = env.action_manager.get_term("joint_pos")
    if not isinstance(action, DuckJointPositionAction):
      raise TypeError("Expected DuckJointPositionAction")
    if isinstance(action._offset, torch.Tensor):
      metadata["actuator_default_pos"] = action._offset[0].detach().cpu().tolist()
    else:
      metadata["actuator_default_pos"] = [float(action._offset)] * action.action_dim
    metadata["duck_task"] = env.cfg.duck_task
    metadata["dof_vel_scale"] = DOF_VEL_SCALE
    metadata["action_scale_scalar"] = ACTION_SCALE
    metadata["actuator_names"] = list(action.target_names)
    metadata["max_motor_velocity"] = float(action.cfg.max_motor_velocity)
    metadata["use_motor_speed_limits"] = float(action.cfg.max_motor_velocity > 0.0)
    metadata["phase_steps"] = float(action._phase_steps if action.cfg.track_phase else 0)
    metadata["observation_names"] = list(env.observation_manager.active_terms["actor"])
    return metadata
