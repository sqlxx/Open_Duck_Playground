"""Names and asset paths shared by the Open Duck mjlab tasks."""

from pathlib import Path

ASSETS = Path(__file__).resolve().parent / "assets"
XML_DIR = ASSETS / "xmls"
REFERENCE_PATH = ASSETS / "data" / "polynomial_coefficients.pkl"

# XML actuator declaration order. Observations and actions follow this order.
ACTUATOR_NAMES = (
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "neck_pitch",
    "head_pitch",
    "head_yaw",
    "head_roll",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
)

FEET_GEOMS = ("left_foot_bottom_tpu", "right_foot_bottom_tpu")
FLOOR_GEOM = "floor"
ROOT_BODY = "trunk_assembly"

# Leg slices in ACTUATOR_NAMES. Head joints sit in between.
LEFT_LEG_SLICE = slice(0, 5)
RIGHT_LEG_SLICE = slice(9, 14)
HEAD_SLICE = slice(5, 9)

JOINT_POS_NOISE = {
    "hip": 0.03,
    "knee": 0.05,
    "ankle": 0.08,
}
JOINT_VEL_NOISE = 2.5

SIM_DT = 0.002
DECIMATION = 10
EPISODE_LENGTH_S = 20.0
ACTION_SCALE = 0.25
DOF_VEL_SCALE = 0.05
# jax.random.randint upper bound is exclusive, so lags are 0, 1, and 2.
ACTION_DELAY_MAX_EXCLUSIVE = 3
MAX_MOTOR_VELOCITY = 5.24
TRACKING_SIGMA = 0.01
COMMAND_RESAMPLE_S = 10.0
NUM_STEPS_PER_ENV = 24
ZERO_COMMAND_PROB = 0.1

JOYSTICK_VEL_RANGES = {
    "lin_vel_x": (-0.15, 0.15),
    "lin_vel_y": (-0.2, 0.2),
    "ang_vel_yaw": (-1.0, 1.0),
}
JOYSTICK_HEAD_RANGES = {
    "neck_pitch": (-0.34, 1.1),
    "head_pitch": (-0.78, 0.78),
    "head_yaw": (-1.5, 1.5),
    "head_roll": (-0.5, 0.5),
}
STANDING_HEAD_RANGES = {
    "neck_pitch": (-0.34, 1.1),
    "head_pitch": (-0.78, 0.78),
    "head_yaw": (-2.7, 2.7),
    "head_roll": (-0.5, 0.5),
}
# The policy drives the head itself, so its residual must reach every joystick
# head command. The home head pose is all zeros.
HEAD_ACTION_LIMIT = max(abs(b) for r in JOYSTICK_HEAD_RANGES.values() for b in r) / ACTION_SCALE

# (training iteration, head command scale). Matches microduck_rl.
HEAD_COMMAND_STAGES = ((0, 0.05), (500, 0.15), (1000, 0.35), (1500, 0.65), (2000, 1.0))
# (training iteration, head_pose_bias weight). Off until a gait exists.
HEAD_BIAS_STAGES = ((0, 0.0), (600, -1.0), (1000, -2.0), (1500, -3.0))

SCENES = {
    ("flat", False): XML_DIR / "scene_flat_terrain.xml",
    ("rough", False): XML_DIR / "scene_rough_terrain.xml",
    ("flat", True): XML_DIR / "scene_flat_terrain_backlash.xml",
    ("rough", True): XML_DIR / "scene_rough_terrain_backlash.xml",
}
