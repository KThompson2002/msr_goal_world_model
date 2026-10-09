"""
Generate an offline dataset by raster-scanning the WX200 workspace on hardware.

Hardware sibling of ``gen_fetch.py``: produces ``data/hardware/<name>.pt`` with
the same keys/shapes (``prev_images``/``actions``/``next_images``) plus a
``metadata.yaml`` entry, so the scan loads through ``E2CDataset`` exactly like
a sim dataset.

The scan is a sequence of "sets". One set is ``sweeps_per_set`` constant-
velocity sweeps, alternating +y / -y, all at the same tilt angle theta
(measured from +y toward +x):

    sweep 1: speed * [sin(theta), +cos(theta)]   for steps_per_sweep steps
    sweep 2: speed * [sin(theta), -cos(theta)]   for steps_per_sweep steps
    sweep 3: speed * [sin(theta), +cos(theta)]   ...
    sweep 4: speed * [sin(theta), -cos(theta)]

theta starts at ``angle_start_deg`` and grows by ``angle_step_deg`` after each
set, so every sweep makes positive-x progress and the zig-zag rasters the
workspace. The CBF filter clamps [dx, dy] at the workspace walls, so the
open-loop plan is safe. After each set the arm stops, returns to the 'Start'
named pose (position_server), and the script pauses ``pause_sec`` seconds so
the object can be repositioned.

The axes generalize via ``progress_axis`` / ``progress_sign`` /
``sweep_first_sign``: the progress component ``progress_sign * sin(theta)``
goes on action index ``progress_axis`` and the sweep component on the other.
The defaults reproduce the WX200 [dx, dy] scan above. For the Stretch in the
``yz`` plane (action [dy, dz], homed at y_max/z_min) use ``progress_axis: 0``,
``progress_sign: -1`` (extend the arm) and ``sweep_first_sign: 1`` (up first).
The hardware env comes from the config's ``hardware:`` block.

With ``hardware.gripper`` the actions get a third, gripper component on the
velocity scale; ``gripper`` picks the schedule: ``closed`` (default),
``open``, or ``alternate_sets`` (open on even sets, closed on odd ones). The env
reopens the gripper when it homes, so each set first sets its gripper state and
waits for it to settle.

After the scan sets, ``teleop_demos`` keyboard-teleop demos of
``teleop_demo_steps`` frames each are recorded into the same dataset (see
:func:`record_teleop_demo`; run the keyboard teleop remapped to
``hardware.teleop_topic``). Each demo starts at the first key press, and the
arm homes between demos. Recorded actions are the env's
``info['action']`` (the gripper as the target in effect).

Author: Kyle Thompson
"""
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from src.data_gen.gen_fetch import process_image, update_dataset_metadata
from src.utils import format_time

# Parameters for standalone runs (``python -m src.data_gen.gen_scan``);
# training runs pass the ``scan:`` block of the config instead.
OUTPUT_NAME = 'hardware_scan_raster'
DEFAULT_SCAN_CFG = {
    'speed': 0.1,            # |v| of each sweep; components stay under the 0.1 action clip
    'steps_per_sweep': 120,    # actions per sweep
    'sweeps_per_set': 4,       # alternating +y/-y sweeps per set, all at one tilt angle
    'num_sets': 12,            # sets of sweeps, tilt angle increments between sets
    'angle_start_deg': 12.0,  # first set's tilt from +y toward +x
    'angle_step_deg': 3.0,    # tilt added after each set
    'pause_sec': 10.0,        # post-set break to reposition the object
    'progress_axis': 0,       # action index that gets the sin(theta) progress component
    'progress_sign': 1.0,     # direction of progress along that axis
    'sweep_first_sign': 1.0,  # direction of the first sweep in each set
    'gripper': 'closed',      # open | closed | alternate_sets (only with hardware.gripper)
    'teleop_demos': 0,        # keyboard-teleop demos recorded after the scan sets
    'teleop_demo_steps': 100, # frames per teleop demo
}
GRIPPER_SCHEDULES = ('open', 'closed', 'alternate_sets')
GRIPPER_SETTLE_SEC = 1.5   # wait after setting a set's gripper state, before its sweeps

PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_PATH = PROJECT_ROOT / "data"


def build_set_actions(set_idx, cfg, action_dim=2, gripper_scale=0.0):
    """
    Actions for one set: alternating sweeps at the set's tilt. With
    ``action_dim == 3`` a constant gripper component (+-``gripper_scale``,
    open/closed per ``cfg['gripper']``) is appended.
    """
    theta = np.deg2rad(cfg['angle_start_deg'] + cfg['angle_step_deg'] * set_idx)
    p_axis = int(cfg['progress_axis'])
    if cfg['gripper'] not in GRIPPER_SCHEDULES:
        raise ValueError(f"scan.gripper must be one of {GRIPPER_SCHEDULES}, got '{cfg['gripper']}'")
    closed = cfg['gripper'] == 'closed' or (cfg['gripper'] == 'alternate_sets' and set_idx % 2 == 1)
    actions = []
    for sweep_idx in range(int(cfg['sweeps_per_set'])):
        sweep_sign = cfg['sweep_first_sign'] * (1.0 if sweep_idx % 2 == 0 else -1.0)
        act = np.zeros(action_dim, dtype=np.float32)
        act[p_axis] = cfg['speed'] * cfg['progress_sign'] * np.sin(theta)
        act[1 - p_axis] = cfg['speed'] * sweep_sign * np.cos(theta)
        if action_dim == 3:
            act[2] = -gripper_scale if closed else gripper_scale
        actions += [act] * int(cfg['steps_per_sweep'])
    return actions

from src.remote_env import control_period, make_hardware_env, uses_ros
from src.state_log import StateLog, log_states_enabled


def record_teleop_demo(env, demo_idx, num_demos, num_steps, period, dataset_name,
                       push, state_log=None, rollout=0):
    """
    Record one keyboard-teleop demo of ``num_steps`` frames into the dataset.

    Hands the arm to the teleop (``env.set_mode('teleop')``) and starts at the
    first key press. Paced like the scan. The action for frame k is the
    command averaged over its period (``env.take_applied()``), known only at
    frame k+1, so it's filled in one step late; ``push`` never uses the
    newest action, so every window it stores is complete.
    """
    env.set_mode('teleop')
    print(f"\n*** TELEOP demo {demo_idx + 1}/{num_demos}: drive with the keyboard teleop on "
          f"the robot laptop; recording starts at the first key press ***")
    try:
        while not env.wait_for_teleop(10.0):
            print(f"Waiting for teleop input (demo {demo_idx + 1}/{num_demos})...")
        env.take_applied()   # start the action average at the first frame

        frame_buffer, act_buffer = [], []
        log_pending = False
        last_send = None
        for step_idx in tqdm(range(num_steps), desc=f"Teleop demo {demo_idx + 1}/{num_demos}"):
            if last_send is not None:
                time.sleep(max(0.0, last_send + period - time.time()))
            raw = env.render()
            applied = np.asarray(env.take_applied(), dtype=np.float32)
            if act_buffer:
                act_buffer[-1] = applied
            if log_pending:
                state_log.set_last_action(applied)
            obs, _, _, _, info = env.step(None)   # read the state; the keyboard drives
            last_send = time.time()
            if state_log is not None:
                # placeholder action until the next frame
                state_log.add(raw, obs, info['action'], epoch=-1, rollout=rollout, step=step_idx,
                              t=last_send, phase='teleop', info=info)
                log_pending = True
            push(frame_buffer, act_buffer, process_image(raw, dataset_name),
                 np.asarray(info['action'], dtype=np.float32))
        if log_pending:
            state_log.set_last_action(env.take_applied())
    finally:
        env.set_mode('policy')   # also stops the arm

def generate_scan_dataset(scan_cfg, dataset_name, past_length=3, pred_length=3, hw_cfg=None):
    """Run the raster scan on hardware and save it as a standard dataset.

    For in-process ROS envs, initializes rclpy only if the caller hasn't, and
    never shuts it down -- the trainer creates its own node on the same context
    afterwards. Remote envs need no ROS here. Returns the path of the saved
    ``.pt``. ``hw_cfg`` is the config's ``hardware:`` block (see
    :func:`src.remote_env.make_hardware_env`).
    """

    start_time = time.perf_counter()
    cfg = {**DEFAULT_SCAN_CFG,
           **{k: v for k, v in (scan_cfg or {}).items() if k in DEFAULT_SCAN_CFG}}
    num_sets = int(cfg['num_sets'])

    if uses_ros(hw_cfg):
        import rclpy
        if not rclpy.ok():
            rclpy.init()
    env = make_hardware_env(hw_cfg)
    action_dim = env.action_space.low.shape[0]
    period = control_period(hw_cfg)
    # Per-frame image + EE position log, saved next to the dataset
    state_log = StateLog() if log_states_enabled(hw_cfg) else None
    dataset_dir = DATA_PATH / dataset_name.split('_')[0]

    prev_windows, act_windows, next_windows = [], [], []

    def push(frame_buffer, act_buffer, img, act):
        """Slide the history buffers and add the window once they're full."""
        if len(frame_buffer) == past_length + pred_length:
            frame_buffer.pop(0)
            act_buffer.pop(0)
        frame_buffer.append(img)
        act_buffer.append(act)
        if len(frame_buffer) == past_length + pred_length:
            prev_windows.append(torch.stack(frame_buffer[0:past_length], dim=0))
            next_windows.append(torch.stack(
                frame_buffer[past_length:(past_length + pred_length)], dim=0))
            act_windows.append(torch.stack(
                [torch.from_numpy(a) for a in
                 act_buffer[past_length - 1:past_length - 1 + pred_length]]
            ))

    num_demos = int(cfg['teleop_demos'])
    try:
        env.reset()  # 'Start' named pose
        for set_idx in range(num_sets):
            # Windows never span a reset: buffers restart every set.
            # step() doesn't hold, so each action runs until the next one; pace
            # the loop at hardware.control_period, as the trainer does, so an
            # action means the same here as in training. frame_buffer[k] is
            # captured right before act_buffer[k] starts.
            frame_buffer, act_buffer = [], []
            plan = build_set_actions(set_idx, cfg, action_dim, float(env.action_space.high[-1]))
            if action_dim == 3:
                # Homing reopens the gripper: set this set's gripper state before
                # the sweeps so no frame shows it mid-motion
                pre = np.zeros(action_dim, dtype=np.float32)
                pre[2] = plan[0][2]
                env.step(pre)
                time.sleep(GRIPPER_SETTLE_SEC)
            last_send = None
            for step_idx, act in enumerate(tqdm(plan, desc=f"Scan set {set_idx + 1}/{num_sets}")):
                if last_send is not None:
                    time.sleep(max(0.0, last_send + period - time.time()))
                raw = env.render()
                img = process_image(raw, dataset_name)
                obs, _, _, _, info = env.step(act)
                last_send = time.time()
                act = np.asarray((info or {}).get('action', act), dtype=np.float32)
                if state_log is not None:
                    # obs is the EE position as the action starts, i.e. where raw was taken
                    state_log.add(raw, obs, act, epoch=-1, rollout=set_idx, step=step_idx,
                                  t=last_send, phase='scan', info=info)
                push(frame_buffer, act_buffer, img, act)

            env.step(np.zeros(action_dim, dtype=np.float32))
            if state_log is not None:
                state_log.save(dataset_dir / f"{dataset_name}_state_log.pt")
            env.reset()
            if set_idx < num_sets - 1 or num_demos > 0:
                print(f"\nSet {set_idx + 1}/{num_sets} done. "
                      f"{cfg['pause_sec']}s to reposition the object...")
                time.sleep(float(cfg['pause_sec']))

        for demo_idx in range(num_demos):
            record_teleop_demo(env, demo_idx, num_demos, int(cfg['teleop_demo_steps']),
                               period, dataset_name, push, state_log,
                               rollout=num_sets + demo_idx)
            if state_log is not None:
                state_log.save(dataset_dir / f"{dataset_name}_state_log.pt")
            env.reset()   # the next demo's wait for a key press is the repositioning break
    finally:
        env.shutdown()  # stop arm, release camera (or close the remote connection)
        env.destroy_node()

    if len(prev_windows) == 0:
        raise RuntimeError('Scan produced no samples -- check camera and arm topics')

    # Saving dataset as dictionary
    dataset_dir.mkdir(parents=True, exist_ok=True)
    out_path = dataset_dir / f"{dataset_name}.pt"
    torch.save({
        "prev_images": torch.stack(prev_windows, dim=0),
        "actions": torch.stack(act_windows, dim=0),
        "next_images": torch.stack(next_windows, dim=0),
    }, out_path)
    print(f'\nSaved dataset to {out_path}')

    update_dataset_metadata(
        dataset_dir=dataset_dir,
        dataset_name=dataset_name,
        params={
            "env_name": "hardware",
            "runtime": format_time(time.perf_counter() - start_time),
            "dataset_size": len(prev_windows),
            "image_shape": list(prev_windows[0].shape[1:]),
            "past_length": past_length,
            "pred_length": pred_length,
            **{k: cfg[k] for k in DEFAULT_SCAN_CFG},
        },
    )
    return out_path


def main():
    import rclpy
    try:
        generate_scan_dataset(DEFAULT_SCAN_CFG, OUTPUT_NAME)
    finally:
        if rclpy.ok():
            rclpy.shutdown()
    print('\n*** DONE ***')


if __name__ == '__main__':
    main()
