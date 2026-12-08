# Open Duck Playground

Open Duck Mini V2 trains with [mjlab](https://github.com/mujocolab/mjlab): MuJoCo Warp for physics and RSL-RL for PPO. The joystick and standing tasks keep the previous observation layout, rewards, backlash joints, and polynomial imitation reward.

Training needs Linux and an NVIDIA GPU. macOS can reset and play environments on CPU.

## Install

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync
```

On Linux this installs the CUDA 13.0 PyTorch build, which brings `libnccl.so.2`. A driver that reports CUDA 13.2 can run it. If `train` fails with `libnccl.so.2: cannot open shared object file`, the environment was created from the default PyPI wheel. Remove `.venv` and run `uv sync` again.

## Train

```bash
uv run train Mjlab-Joystick-Flat-OpenDuckMiniV2 --env.scene.num-envs 4096
```

Other registered tasks:

- `Mjlab-Joystick-{Flat|Rough}[-Backlash]-OpenDuckMiniV2`
- `Mjlab-Standing-{Flat|Rough}[-Backlash]-OpenDuckMiniV2`

Logs go to `logs/rsl_rl/<experiment>/<run>/`. Checkpoints are `model_*.pt` inside that run directory. When training finishes, one ONNX file is written beside it at `logs/rsl_rl/<experiment>/<run>.onnx`. The filename is the run directory name, which already includes the time. Its metadata includes the joint order, default pose, action scale, and task name. Logging uses TensorBoard:

```bash
uv run tensorboard --logdir logs/rsl_rl
```

Play a checkpoint:

```bash
uv run play Mjlab-Joystick-Flat-OpenDuckMiniV2 --checkpoint-file latest --gpu-ids None
```

`--gpu-ids None` runs on CPU.

## Viewer

```bash
uv run python -m open_duck_mjlab.mujoco_infer -o <run>.onnx --scene flat
```

Add `--backlash` for the backlash model, or `--scene rough` for the heightfield. The viewer reads `duck_task` from the ONNX metadata and builds the matching observation. Arrow keys set a velocity command for a joystick policy, or a head pose for a standing policy. `h` switches that mapping.

Brax checkpoints from the old JAX trainer cannot be resumed.
