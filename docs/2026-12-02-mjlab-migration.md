# mjlab migration

Open Duck Mini V2 training now runs as an external mjlab task package. Physics is MuJoCo Warp. The trainer is RSL-RL. The old MJX environment and Brax checkpoints are gone.

## Package

`src/open_duck_mjlab/` registers eight tasks through the `mjlab.tasks` entry point:

- `Mjlab-Joystick-{Flat|Rough}[-Backlash]-OpenDuckMiniV2`
- `Mjlab-Standing-{Flat|Rough}[-Backlash]-OpenDuckMiniV2`

Robot XML, meshes, and `polynomial_coefficients.pkl` live in `src/open_duck_mjlab/assets/`. Position servos stay the XML `sts3215` actuators, wrapped with `XmlActuatorCfg`. The home keyframe is the default pose. `sim_dt` is 0.002 s, decimation is 10, and an episode is 20 s. Solver settings follow the MJCF: 1 iteration and 5 linesearch iterations.

## Tasks that stayed

Joystick actor observation, 101 values: gyro, accelerometer, 7-D command, joint position relative to home (actuator angle plus backlash), joint velocity times 0.05, three previous actions, motor target, two foot contacts, and the gait phase. Standing is the same prefix through the three previous actions, then the contacts only: 85 values. Critic observations append the clean IMU, velocities, forces, foot velocity, air time, and, for joystick, the 40-D reference frame.

Action is `default + action * 0.25`. Delay is 0, 1, or 2 control steps because the old JAX sampler treated 3 as an exclusive bound. Joystick also limits motor-target change to `5.24 * 0.02` rad per control step. Standing does not.

Commands are 7-D and resample every 10 s, with a 10% chance of zeros. Joystick velocity ranges stay vx `[-0.15, 0.15]`, vy `[-0.2, 0.2]`, yaw `[-1, 1]`. Standing velocity is always zero and only the head ranges are sampled. Head targets are observations. They are not written into the motor target.

Rewards are multiplied by the 0.02 s control step and clipped to `[0, 10000]`. Joystick uses linear and angular tracking, torque, action rate, stand-still, alive, and imitation. Standing uses orientation, torque, action rate, stand-still with `ignore_head=True`, alive, and `head_pos`. `head_pos` is still multiplied by `(velocity command norm > 0.01)`, so it contributes 0 while standing. Reset base speed is `±0.05` for joystick and `±0.5` for standing.

The imitation reference is a batched torch nearest-neighbor lookup on the polynomial grid. It matches the NumPy `polyval(flip(coeff), t)` evaluation within float32 error. The reward is zero when the velocity command norm is at most 0.01.

Domain randomization at startup covers floor friction, actuated-joint frictionloss and armature, torso center of mass, body mass with an extra torso offset, `qpos0`, and position-servo kp. Pushes add a horizontal velocity of magnitude 0.1 to 1.0 every 5 to 10 s.

Joint-position noise is applied by joint name (hip 0.03, knee 0.05, ankle 0.08). The old index list was written for a 10-joint order and landed on the wrong entries of the 14-actuator vector. The discarded accelerometer `+1.3` write is not part of the observation. IMU delay on projected gravity never entered the actor vector, so it is not ported.

## What did not move

The real-robot runtime still loads one walk ONNX. This package does not add a button that swaps in the standing policy. Standing remains a separate training task.

PPO starts from mjlab's G1 velocity sizes: ELU, layers 512-256-128, observation normalization, adaptive learning rate. Logs use TensorBoard. `OpenDuckRunner` writes one ONNX file when training finishes, with metadata for `duck_task`, actuator names, default pose, action scale, slew limit, and phase length.

`scene_rough_terrain.xml` was missing and is now the non-backlash copy of the rough scene. Heightfield paths are `hfield.png` so they resolve through the model's `meshdir`.

Warp contact on the heightfield is limited to one contact per pair. Reward curves will not match old MJX runs step for step.
