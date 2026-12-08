"""Joystick and standing task configurations."""

from __future__ import annotations

from dataclasses import dataclass

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.curriculums import reward_curriculum
from mjlab.envs.mdp.events import reset_scene_to_default
from mjlab.envs.mdp.terminations import nan_detection, time_out
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg

from open_duck_mjlab.constants import (
    ACTION_SCALE,
    ACTUATOR_NAMES,
    COMMAND_RESAMPLE_S,
    DECIMATION,
    DOF_VEL_SCALE,
    EPISODE_LENGTH_S,
    FEET_GEOMS,
    FLOOR_GEOM,
    HEAD_BIAS_STAGES,
    HEAD_COMMAND_STAGES,
    JOYSTICK_HEAD_RANGES,
    JOYSTICK_VEL_RANGES,
    MAX_MOTOR_VELOCITY,
    NUM_STEPS_PER_ENV,
    REFERENCE_PATH,
    ROOT_BODY,
    SCENES,
    SIM_DT,
    STANDING_HEAD_RANGES,
    TRACKING_SIGMA,
)
from open_duck_mjlab.mdp.actions import DuckJointPositionActionCfg
from open_duck_mjlab.mdp.commands import DuckCommandCfg
from open_duck_mjlab.mdp import curriculums as duck_curriculums
from open_duck_mjlab.mdp import events as duck_events
from open_duck_mjlab.mdp import observations as obs
from open_duck_mjlab.mdp import rewards as rew
from open_duck_mjlab.mdp.terminations import fallen
from open_duck_mjlab.robots.mini_v2 import make_robot_cfg


@dataclass(kw_only=True)
class OpenDuckEnvCfg(ManagerBasedRlEnvCfg):
  duck_task: str = "joystick"
  noise_level: float = 1.0
  gyro_noise: float = 0.1
  accel_noise: float = 0.05
  tracking_sigma: float = TRACKING_SIGMA
  dof_vel_scale: float = DOF_VEL_SCALE
  use_imitation: bool = True
  ignore_head_in_stand: bool = False
  reference_path: str = str(REFERENCE_PATH)


def _contact_sensor() -> ContactSensorCfg:
  return ContactSensorCfg(
    name="feet_ground_contact",
    primary=ContactMatch(
      mode="geom",
      pattern=FEET_GEOMS,
      entity="robot",
    ),
    secondary=ContactMatch(
      mode="geom",
      pattern=FLOOR_GEOM,
      entity="robot",
    ),
    fields=("found",),
    track_air_time=True,
    reduce="maxforce",
    num_slots=1,
  )


def _observations(task: str) -> dict[str, ObservationGroupCfg]:
  actor_terms = {"policy": ObservationTermCfg(func=obs.policy_state)}
  critic_terms = {
    "policy": ObservationTermCfg(func=obs.policy_state),
    "gyro": ObservationTermCfg(func=obs.clean_gyro),
    "accelerometer": ObservationTermCfg(func=obs.clean_accelerometer),
    "gravity": ObservationTermCfg(func=obs.projected_gravity),
    "linvel": ObservationTermCfg(func=obs.local_linvel),
    "global_angvel": ObservationTermCfg(func=obs.global_angvel),
    "joint_pos": ObservationTermCfg(func=obs.clean_joint_pos_rel),
    "joint_vel": ObservationTermCfg(func=obs.clean_joint_vel),
    "root_height": ObservationTermCfg(func=obs.root_height),
    "actuator_force": ObservationTermCfg(func=obs.actuator_force),
    "contact": ObservationTermCfg(func=obs.foot_contact),
    "feet_vel": ObservationTermCfg(func=obs.feet_velocity),
    "feet_air_time": ObservationTermCfg(func=obs.feet_air_time),
  }
  if task == "joystick":
    critic_terms["reference"] = ObservationTermCfg(func=obs.reference_motion)
    critic_terms["imitation_i"] = ObservationTermCfg(func=obs.imitation_index)
    critic_terms["imitation_phase"] = ObservationTermCfg(func=obs.imitation_phase)
  return {
    "actor": ObservationGroupCfg(
      terms=actor_terms,
      concatenate_terms=True,
      enable_corruption=False,
    ),
    "critic": ObservationGroupCfg(
      terms=critic_terms,
      concatenate_terms=True,
      enable_corruption=False,
    ),
  }


def _rewards(task: str) -> dict[str, RewardTermCfg]:
  if task == "joystick":
    return {
      "tracking_lin_vel": RewardTermCfg(func=rew.tracking_lin_vel, weight=2.5),
      "tracking_ang_vel": RewardTermCfg(func=rew.tracking_ang_vel, weight=6.0),
      "torques": RewardTermCfg(func=rew.torques, weight=-1.0e-3),
      "action_rate": RewardTermCfg(func=rew.action_rate, weight=-0.5),
      "head_action_overflow": RewardTermCfg(func=rew.head_action_overflow, weight=-1.0),
      "stand_still": RewardTermCfg(func=rew.stand_still, weight=-0.2),
      "alive": RewardTermCfg(func=rew.alive, weight=20.0),
      "imitation": RewardTermCfg(func=rew.imitation, weight=1.0),
      "head_pose_tracking": RewardTermCfg(
        func=rew.head_pose_tracking, weight=2.0, params={"std": 0.5}
      ),
      "head_pose_bias": RewardTermCfg(
        func=rew.head_pose_bias, weight=0.0, params={"tau_s": 1.0}
      ),
    }
  return {
    "orientation": RewardTermCfg(func=rew.orientation, weight=-0.5),
    "torques": RewardTermCfg(func=rew.torques, weight=-1.0e-3),
    "action_rate": RewardTermCfg(func=rew.action_rate, weight=-0.375),
    "head_action_overflow": RewardTermCfg(func=rew.head_action_overflow, weight=-1.0),
    "stand_still": RewardTermCfg(func=rew.stand_still, weight=-0.3),
    "alive": RewardTermCfg(func=rew.alive, weight=20.0),
    "head_pos": RewardTermCfg(func=rew.head_pos, weight=-2.0),
  }


def _events(task: str, play: bool, root_vel: float) -> dict[str, EventTermCfg]:
  events = {
    "home_root": EventTermCfg(
      func=duck_events.adopt_home_root,
      mode="startup",
    ),
    "cast_defaults": EventTermCfg(
      func=duck_events.cast_float_defaults,
      mode="startup",
    ),
    "reset_scene_to_default": EventTermCfg(
      func=reset_scene_to_default,
      mode="reset",
    ),
  }
  if not play:
    events["reset_root"] = EventTermCfg(
      func=duck_events.reset_root_yaw,
      mode="reset",
      params={"vel_range": root_vel},
    )
    events["scale_joints"] = EventTermCfg(
      func=duck_events.scale_actuator_joints,
      mode="reset",
    )
    events["push"] = EventTermCfg(
      func=duck_events.push_horizontal,
      mode="interval",
      interval_range_s=(5.0, 10.0),
    )
    events["foot_friction"] = EventTermCfg(
      func=dr.geom_friction,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", geom_names=(FLOOR_GEOM,)),
        "ranges": (0.5, 1.0),
        "operation": "abs",
        "shared_random": True,
      },
    )
    events["frictionloss"] = EventTermCfg(
      func=dr.dof_frictionloss,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=ACTUATOR_NAMES),
        "ranges": (0.9, 1.1),
        "operation": "scale",
      },
    )
    events["armature"] = EventTermCfg(
      func=dr.dof_armature,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=ACTUATOR_NAMES),
        "ranges": (1.0, 1.05),
        "operation": "scale",
      },
    )
    events["torso_com"] = EventTermCfg(
      func=dr.body_ipos,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names=(ROOT_BODY,)),
        "ranges": (-0.05, 0.05),
        "operation": "add",
      },
    )
    events["body_mass"] = EventTermCfg(
      func=dr.body_mass,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "ranges": (0.9, 1.1),
        "operation": "scale",
      },
    )
    events["torso_mass"] = EventTermCfg(
      func=duck_events.add_torso_mass,
      mode="startup",
    )
    events["qpos0"] = EventTermCfg(
      func=dr.joint_default_pos,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=ACTUATOR_NAMES),
        "ranges": (-0.03, 0.03),
        "operation": "add",
      },
    )
    events["pd_gains"] = EventTermCfg(
      func=dr.pd_gains,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot"),
        "kp_range": (0.9, 1.1),
        "kd_range": (1.0, 1.0),
        "operation": "scale",
      },
    )
  del task
  return events


def _curriculum(task: str, play: bool) -> dict[str, CurriculumTermCfg]:
  if task != "joystick" or play:
    return {}
  return {
    "head_command_scale": CurriculumTermCfg(
      func=duck_curriculums.head_command_scale,
      params={
        "stages": [
          {"step": it * NUM_STEPS_PER_ENV, "scale": scale}
          for it, scale in HEAD_COMMAND_STAGES
        ],
      },
    ),
    "head_pose_bias_weight": CurriculumTermCfg(
      func=reward_curriculum,
      params={
        "reward_name": "head_pose_bias",
        "stages": [
          {"step": it * NUM_STEPS_PER_ENV, "weight": weight}
          for it, weight in HEAD_BIAS_STAGES
        ],
      },
    ),
  }


def make_env_cfg(
  task: str,
  terrain: str = "flat",
  backlash: bool = False,
  play: bool = False,
) -> OpenDuckEnvCfg:
  if task not in ("joystick", "standing"):
    raise ValueError(f"Unknown task {task}")
  if terrain not in ("flat", "rough"):
    raise ValueError(f"Unknown terrain {terrain}")

  joystick = task == "joystick"
  head = JOYSTICK_HEAD_RANGES if joystick else STANDING_HEAD_RANGES
  vel = JOYSTICK_VEL_RANGES if joystick else {key: (0.0, 0.0) for key in JOYSTICK_VEL_RANGES}
  root_vel = 0.05 if joystick else 0.5
  xml_path = SCENES[(terrain, backlash)]

  cfg = OpenDuckEnvCfg(
    duck_task=task,
    noise_level=0.0 if play else 1.0,
    gyro_noise=0.1 if joystick else 0.05,
    accel_noise=0.05 if joystick else 0.005,
    use_imitation=joystick,
    ignore_head_in_stand=True,
    reference_path=str(REFERENCE_PATH),
    decimation=DECIMATION,
    episode_length_s=1.0e9 if play else EPISODE_LENGTH_S,
    scene=SceneCfg(
      num_envs=1 if play else 4096,
      env_spacing=2.0,
      entities={"robot": make_robot_cfg(xml_path)},
      sensors=(_contact_sensor(),),
    ),
    sim=SimulationCfg(
      mujoco=MujocoCfg(
        timestep=SIM_DT,
        iterations=1,
        ls_iterations=5,
      ),
    ),
    observations=_observations(task),
    actions={
      "joint_pos": DuckJointPositionActionCfg(
        entity_name="robot",
        actuator_names=ACTUATOR_NAMES,
        scale=ACTION_SCALE,
        use_default_offset=True,
        preserve_order=True,
        delay_steps=1 if play else 3,
        max_motor_velocity=MAX_MOTOR_VELOCITY if joystick else 0.0,
        track_phase=joystick,
        reference_path=str(REFERENCE_PATH),
      ),
    },
    commands={
      "command": DuckCommandCfg(
        lin_vel_x=vel["lin_vel_x"],
        lin_vel_y=vel["lin_vel_y"],
        ang_vel_yaw=vel["ang_vel_yaw"],
        neck_pitch=head["neck_pitch"],
        head_pitch=head["head_pitch"],
        head_yaw=head["head_yaw"],
        head_roll=head["head_roll"],
        fix_velocity=not joystick,
        resampling_time_range=(COMMAND_RESAMPLE_S, COMMAND_RESAMPLE_S),
      ),
    },
    events=_events(task, play, root_vel),
    rewards=_rewards(task),
    curriculum=_curriculum(task, play),
    terminations={
      "fallen": TerminationTermCfg(func=fallen),
      "nan": TerminationTermCfg(func=nan_detection),
      "time_out": TerminationTermCfg(func=time_out, time_out=True),
    },
    scale_rewards_by_dt=True,
  )
  return cfg
