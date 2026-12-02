"""Register Open Duck joystick and standing tasks with mjlab."""

from mjlab.tasks.registry import register_mjlab_task

from open_duck_mjlab.env_cfgs import make_env_cfg
from open_duck_mjlab.rl_cfg import make_rl_cfg
from open_duck_mjlab.runner import OpenDuckRunner


def _task_id(task: str, terrain: str, backlash: bool) -> str:
  kind = "Joystick" if task == "joystick" else "Standing"
  ground = "Flat" if terrain == "flat" else "Rough"
  gap = "-Backlash" if backlash else ""
  return f"Mjlab-{kind}-{ground}{gap}-OpenDuckMiniV2"


def _register(task: str, terrain: str, backlash: bool) -> None:
  task_id = _task_id(task, terrain, backlash)
  experiment = task_id.removeprefix("Mjlab-").lower().replace("-", "_")
  register_mjlab_task(
    task_id=task_id,
    env_cfg=make_env_cfg(task, terrain, backlash, play=False),
    play_env_cfg=make_env_cfg(task, terrain, backlash, play=True),
    rl_cfg=make_rl_cfg(experiment),
    runner_cls=OpenDuckRunner,
  )


for _task in ("joystick", "standing"):
  for _terrain in ("flat", "rough"):
    for _backlash in (False, True):
      _register(_task, _terrain, _backlash)
