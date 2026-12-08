"""Checks the polynomial reference and the actor observation size."""

import numpy as np
import torch

from open_duck_mjlab.constants import (
    ACTION_SCALE,
    ACTUATOR_NAMES,
    HEAD_ACTION_LIMIT,
    HEAD_BIAS_STAGES,
    HEAD_COMMAND_STAGES,
    HEAD_SLICE,
    JOYSTICK_HEAD_RANGES,
    NUM_STEPS_PER_ENV,
    REFERENCE_PATH,
)
from open_duck_mjlab.env import OpenDuckEnv
from open_duck_mjlab.env_cfgs import make_env_cfg
from open_duck_mjlab.mdp.reference import PolyReferenceMotion


def _numpy_frame(motion: PolyReferenceMotion, dx: float, dy: float, dtheta: float, step: int):
  ix = int(torch.argmin((motion.dxs.cpu() - dx).abs()))
  iy = int(torch.argmin((motion.dys.cpu() - dy).abs()))
  itheta = int(torch.argmin((motion.dthetas.cpu() - dtheta).abs()))
  coeffs = motion.coeffs[ix, iy, itheta].cpu().numpy()
  period = motion.nb_steps_in_period
  t = np.clip((step % period) / period, 0.0, 1.0)
  return np.array([np.polyval(np.flip(curve), t) for curve in coeffs])


def test_reference_matches_numpy():
  motion = PolyReferenceMotion(REFERENCE_PATH, "cpu")
  cases = [(0.0, 0.0, 0.0, 0), (0.1, -0.05, 0.2, 7), (-0.15, 0.2, -1.0, 40)]
  for dx, dy, dtheta, step in cases:
    got = motion.sample(
      torch.tensor([dx]),
      torch.tensor([dy]),
      torch.tensor([dtheta]),
      torch.tensor([step]),
    )[0].numpy()
    expected = _numpy_frame(motion, dx, dy, dtheta, step)
    np.testing.assert_allclose(got, expected, rtol=1e-3, atol=1e-3)


def _actor_dim(task: str) -> int:
  cfg = make_env_cfg(task, "flat", backlash=False, play=True)
  cfg.scene.num_envs = 1
  env = OpenDuckEnv(cfg, device="cpu")
  try:
    obs, _ = env.reset()
    names = tuple(env.action_manager.get_term("joint_pos").target_names)
    assert names == ACTUATOR_NAMES
    assert env.sim.mj_model.opt.iterations == 1
    assert env.sim.mj_model.opt.ls_iterations == 5
    action = torch.zeros(1, env.action_manager.total_action_dim, device=env.device)
    _, reward, _, _, _ = env.step(action)
    assert obs["actor"].dtype == torch.float32
    assert obs["critic"].dtype == torch.float32
    assert reward.shape == (1,)
    assert torch.all(reward >= 0.0)
    assert torch.all(reward <= 10000.0)
    return int(obs["actor"].shape[-1])
  finally:
    env.close()


def test_head_actions_are_clipped():
  from open_duck_mjlab.mdp import rewards as rew

  cfg = make_env_cfg("standing", "flat", backlash=False, play=True)
  cfg.scene.num_envs = 1
  env = OpenDuckEnv(cfg, device="cpu")
  try:
    env.reset()
    action = torch.full((1, len(ACTUATOR_NAMES)), HEAD_ACTION_LIMIT + 2.0, device=env.device)
    action[:, 0] = -4.0
    env.step(action)
    term = env.action_manager.get_term("joint_pos")
    raw = term.raw_action[0]
    assert torch.all(raw[HEAD_SLICE].abs() <= HEAD_ACTION_LIMIT)
    assert float(raw[0]) == -4.0
    offset = term._offset[0]
    delta = term.motor_targets[0] - offset
    expected = torch.full((4,), HEAD_ACTION_LIMIT * ACTION_SCALE)
    assert torch.allclose(delta[HEAD_SLICE], expected, atol=1e-4)
    assert abs(float(delta[0]) - (-4.0 * ACTION_SCALE)) < 1e-4
    assert torch.allclose(term.head_overflow[0], torch.full((4,), 2.0), atol=1e-5)
    assert abs(float(rew.head_action_overflow(env)[0]) - 16.0) < 1e-4
    env.step(torch.zeros_like(action))
    assert float(rew.head_action_overflow(env)[0]) == 0.0
  finally:
    env.close()


def test_head_reach_covers_joystick_commands():
  for low, high in JOYSTICK_HEAD_RANGES.values():
    assert max(abs(low), abs(high)) <= HEAD_ACTION_LIMIT * ACTION_SCALE + 1e-6


def test_head_rewards_track_the_command():
  from open_duck_mjlab.mdp import rewards as rew

  cfg = make_env_cfg("joystick", "flat", backlash=False, play=True)
  cfg.scene.num_envs = 1
  env = OpenDuckEnv(cfg, device="cpu")
  try:
    env.reset()
    action = torch.zeros(1, env.action_manager.total_action_dim, device=env.device)
    for _ in range(2):
      env.step(action)
    command = env.command_manager.get_command("command")
    command[:] = 0.0
    assert float(rew.head_pose_tracking(env)[0]) > 0.95
    command[0, 3] = 1.0
    tracking = float(rew.head_pose_tracking(env)[0])
    assert 0.7 < tracking < 0.8
    env._head_bias_ema = None
    first = float(rew.head_pose_bias(env)[0])
    second = float(rew.head_pose_bias(env)[0])
    assert 0.0 < first < second < 0.25
  finally:
    env.close()


def test_head_curriculum_widens_commands_and_ramps_bias():
  cfg = make_env_cfg("joystick", "flat", backlash=False, play=False)
  cfg.scene.num_envs = 2
  env = OpenDuckEnv(cfg, device="cpu")
  try:
    env.reset()
    command_cfg = env.command_manager.get_term("command").cfg
    bias_cfg = env.reward_manager.get_term_cfg("head_pose_bias")
    assert command_cfg.head_scale == HEAD_COMMAND_STAGES[0][1]
    assert bias_cfg.weight == 0.0
    env.common_step_counter = HEAD_COMMAND_STAGES[-1][0] * NUM_STEPS_PER_ENV
    env.curriculum_manager.compute()
    assert command_cfg.head_scale == 1.0
    assert bias_cfg.weight == HEAD_BIAS_STAGES[-1][1]
  finally:
    env.close()


def test_infer_observation_matches_training_width():
  import mujoco

  from open_duck_mjlab.constants import SCENES
  from open_duck_mjlab.mujoco_infer import policy_observation

  model = mujoco.MjModel.from_xml_path(str(SCENES[("flat", False)]))
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, model.keyframe("home").id)
  mujoco.mj_forward(model, data)
  names = list(ACTUATOR_NAMES)
  default = np.zeros(len(names), dtype=np.float32)
  history = np.zeros((3, len(names)), dtype=np.float32)
  common = dict(
    command=np.zeros(7, dtype=np.float32),
    actuator_names=names,
    default_position=default,
    last_actions=history,
    motor_targets=default,
    phase=np.zeros(2, dtype=np.float32),
    dof_vel_scale=0.05,
  )
  standing = policy_observation(model, data, task="standing", **common)
  joystick = policy_observation(model, data, task="joystick", **common)
  assert standing.shape == (85,)
  assert joystick.shape == (101,)


def _root_height(env) -> float:
  duck = env.scene["robot"]
  return float(duck.data.root_link_pos_w[0, 2] - env.scene.env_origins[0, 2])


def test_reset_stands_above_the_floor():
  """Home keyframe height, not the origin. The floor plane does not push upward."""
  cfg = make_env_cfg("joystick", "flat", backlash=False, play=True)
  cfg.scene.num_envs = 1
  env = OpenDuckEnv(cfg, device="cpu")
  try:
    env.reset()
    duck = env.scene["robot"]
    up = env.scene["robot/upvector"].data
    assert 0.14 < _root_height(env) < 0.16
    assert float(up[0, 2]) > 0.99
    action = torch.zeros(1, env.action_manager.total_action_dim, device=env.device)
    for _ in range(5):
      env.step(action)
    assert 0.1 < _root_height(env) < 0.25
    assert float(env.scene["robot/upvector"].data[0, 2]) > 0.8

    pose = duck.data.root_link_pose_w.clone()
    pose[0, 2] = -0.05
    pose[0, 3:7] = torch.tensor([0.0, 1.0, 0.0, 0.0], device=env.device)
    duck.write_root_link_pose_to_sim(pose)
    duck.write_root_link_velocity_to_sim(torch.zeros_like(duck.data.root_link_vel_w))
    env.sim.forward()
    _, _, terminated, _, _ = env.step(action)
    assert bool(terminated)
    assert 0.14 < _root_height(env) < 0.16
    assert float(env.scene["robot/upvector"].data[0, 2]) > 0.99
  finally:
    env.close()


def test_actor_dimensions():
  assert _actor_dim("standing") == 85
  assert _actor_dim("joystick") == 101


if __name__ == "__main__":
  test_head_actions_are_clipped()
  print("head clip ok")
  test_head_reach_covers_joystick_commands()
  print("head reach ok")
  test_head_rewards_track_the_command()
  print("head rewards ok")
  test_head_curriculum_widens_commands_and_ramps_bias()
  print("head curriculum ok")
  test_reference_matches_numpy()
  print("reference ok")
  test_infer_observation_matches_training_width()
  print("infer observation ok")
  test_reset_stands_above_the_floor()
  print("reset height ok")
  test_actor_dimensions()
  print("actor dimensions ok")
