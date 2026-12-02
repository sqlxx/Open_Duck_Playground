"""Checks the polynomial reference and the actor observation size."""

import numpy as np
import torch

from open_duck_mjlab.constants import ACTUATOR_NAMES, REFERENCE_PATH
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


def test_actor_dimensions():
  assert _actor_dim("standing") == 85
  assert _actor_dim("joystick") == 101


if __name__ == "__main__":
  test_reference_matches_numpy()
  print("reference ok")
  test_infer_observation_matches_training_width()
  print("infer observation ok")
  test_actor_dimensions()
  print("actor dimensions ok")
