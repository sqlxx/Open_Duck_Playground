"""Open Duck Mini V2 entity loaded from the existing scene MJCF."""

from pathlib import Path

import mujoco

from mjlab.actuator import XmlActuatorCfg
from mjlab.entity import Entity, EntityArticulationInfoCfg, EntityCfg

from open_duck_mjlab.constants import ACTUATOR_NAMES


def _spec_fn(xml_path: Path):
  def load() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(xml_path))

  return load


def make_robot_cfg(xml_path: Path) -> EntityCfg:
  """Wrap a full scene XML, keeping the home keyframe and XML position servos."""
  init = EntityCfg.InitialStateCfg(joint_pos=None)
  return EntityCfg(
    spec_fn=_spec_fn(xml_path),
    init_state=init,
    articulation=EntityArticulationInfoCfg(
      actuators=(
        XmlActuatorCfg(target_names_expr=ACTUATOR_NAMES),
      ),
    ),
  )


def robot(env) -> Entity:
  return env.scene["robot"]
