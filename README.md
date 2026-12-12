# data4worldmodels

Latent world models learned from robot play, used to plan actions on a real robot.

A recurrent state-space model (RSSM) learns to predict camera images from actions. A cross-entropy method (CEM)
planner then searches for actions inside the model, either to **explore**  or to **reach a
goal image**. The code runs in simulation (Meta-World) and on a Hello Robot Stretch, controlled through end-effector velocities and a gripper.

## World models

| Model | Config | Trained on | Robot state | Code |
|---|---|---|---|---|
| Window RSSM | default | short past + future windows | not used | `src/model/rssm.py` |
| Conditional RSSM (CVAE) | `vae.conditional: True` | same | condition for the encoder, GRU and decoder | `src/model/rssm.py` |
| Multi-camera RSSM | `vae.views: [main, wrist]` | same | optional condition | `src/model/multiview.py` |
| Dreamer-style RSSM | `trans.model: dreamer` | long sequences, with memory carried across steps | observed and reconstructed | `src/model/dreamer_rssm.py` |

## Installation

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements_linux.txt
pip install opencv-python imageio
pip install -e .
```

- **Videos:** `ffmpeg` on your `PATH`.
- **Simulation:** MuJoCo and a small Meta-World edit, described in [QUICKSTART.md](QUICKSTART.md).
- **Robot:** ROS 2 and [stretch_cbf_control](https://github.com/KThompson2002/stretch_cbf_control), which provides the
  end-effector controller, CBF safety filter and keyboard teleop. Follow its
  [installation steps](https://github.com/KThompson2002/stretch_cbf_control#installation).

Run all commands from the repo root.

## Simulation

[QUICKSTART.md](QUICKSTART.md) covers generating a dataset, training and rendering evaluation videos. Once you have a
dataset:

```bash
python -m src.main --config configs_final/button_eig_0
```

## Hardware workflow

> **Safety:** the planner sends velocity commands to a real arm. Always run them through the `cbf_filter` node, which
> keeps the end effector inside a box, and keep the emergency stop within reach.

For every step that moves the robot, first start `ee_velocity` and `cbf_filter` by following
[Running on the robot](https://github.com/KThompson2002/stretch_cbf_control#running-on-the-robot) in
stretch_cbf_control. Launch the filter with the same `plane` and `gripper_mode` as your config's `hardware:` block
(`gripper_mode` is `latch` if the config doesn't set it, but the filter launches in `velocity`).

### 1. Record episodes

```bash
python -m src.collect --config configs_final/hardware_stretch_yz_0 --local \
    --library my_library --source teleop --episodes 10 --steps 100
```

In a second terminal, start the keyboard teleop:

```bash
ros2 run stretch_ee_vel_ctrl_interfaces keyboard_teleop \
    --ros-args -r /velocity_pub/vel_command:=/teleop/vel_command
```

Episodes are saved to `data/hardware/my_library/` at native camera resolution, so one library can train any of the
models. `--source` can also be `scan` or `random`. Recording doesn't need PyTorch.

### 2. Train offline

List your library under `data.libraries` in the config, then run:

```bash
python -m src.main --config configs_final/hardware_dreamer_yz_0    # Dreamer-style model
python -m src.main --config configs_final/hardware_cvae_yz_4       # CVAE
```

Training on recorded episodes doesn't need the robot.

### 3. Make a goal

```bash
# from a recorded frame
python -m src.make_goal --library my_library --episode 0 --step 60 --name cup_up

# or live: teleop to the pose, then press Enter
python -m src.make_goal --config configs_final/hardware_cvae_goal_eval --local --live --name cup_up
```

Goals are saved to `data/goals/`.

### 4. Plan toward the goal on the robot

In `hardware_cvae_goal_eval.yaml`, set `train.load_path` to your run and `closed_loop.goal_path` to your goal, then run:

```bash
python -m src.main --config configs_final/hardware_cvae_goal_eval
```

The `vae:`, `loss:` and `trans:` blocks must match the trained run's, and `hardware.control_period` and
`hardware.max_speed` must match the training data.

### Training on a separate GPU machine

The robot laptop can serve the environment to a trainer running elsewhere:

```bash
# robot laptop
python -m src.env_server --config configs_final/hardware_stretch_yz_0
ssh -N -R 127.0.0.1:6000:127.0.0.1:6000 <user>@<gpu-server>

# GPU server, with hardware.robot: remote in the config
python -m src.main --config configs_final/hardware_stretch_yz_0
```

Set the same `D4WM_ENV_AUTHKEY` on both machines, and keep the server bound to `127.0.0.1` behind the SSH tunnel.

## Configuration

Each experiment is one YAML file in `config/`, passed without its extension. The main switches are:

| Key | Options |
|---|---|
| `closed_loop.policy` | `random`, `informative`, `maxdyn`, `hardware` (on the robot), `hardware_offline` (recorded data only) |
| `closed_loop.objective` | What the hardware planner optimises, e.g. `informative`, `pixel`, `goal` |
| `train.load_path` | Run directory to load weights from |
| `train.eval_only` | Evaluate without training |
| `train.resume` | Continue the run in `train.load_path` (hardware trainers only) |

Results are saved to `runs/<env>/`, in a directory named from the config and its `seed`. **Change the seed for each new
run**, or you may overwrite an earlier one.

## Repository layout

```
config/
  configs_final/        simulation and hardware experiments
  configs_gripper/      simulation with the gripper camera
src/
  main.py               training and evaluation entry point
  trainer.py            window-model trainers and CEM planner
  dreamer_trainer.py    Dreamer-style trainers
  eval.py               evaluation rollouts and videos
  model/                encoders, decoders, RSSMs and losses
  collect.py            record robot episodes
  episode_store.py      episode library format
  dataset.py            load libraries and datasets for training
  make_goal.py          create goal images
  hardware_env.py       Stretch environment (ROS 2)
  env_server.py         serve the robot to a remote trainer
  data_gen/             simulation datasets, raster scans, figures
data/, runs/            datasets and results (not tracked by git)
```

## More documentation

- [QUICKSTART.md](QUICKSTART.md): simulation, from install to evaluation videos
- [stretch_cbf_control](https://github.com/KThompson2002/stretch_cbf_control): robot setup, CBF safety filter,
  end-effector control and teleop (separate repo)

## Credits

Built on model by Jared Berry and Ayush Gaggar.
Hardware support by Kyle Thompson.
