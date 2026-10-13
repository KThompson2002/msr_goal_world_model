"""
Open-loop raster-scan action plan, shared by ``gen_scan.py`` and ``src/collect.py``.

Kept free of torch/gym imports so the robot laptop can run the scan. See
``gen_scan.py`` for what a "set" and a sweep are.

Author: Kyle Thompson
"""
import numpy as np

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


def scan_cfg_with_defaults(scan_cfg):
    """The config's ``scan:`` block over :data:`DEFAULT_SCAN_CFG` (unknown keys dropped)."""
    return {**DEFAULT_SCAN_CFG,
            **{k: v for k, v in (scan_cfg or {}).items() if k in DEFAULT_SCAN_CFG}}


def set_theta_deg(set_idx, cfg):
    """Tilt angle of set ``set_idx`` in degrees."""
    return cfg['angle_start_deg'] + cfg['angle_step_deg'] * set_idx


def build_set_actions(set_idx, cfg, action_dim=2, gripper_scale=0.0):
    """
    Actions for one set: alternating sweeps at the set's tilt. With
    ``action_dim == 3`` a constant gripper component (+-``gripper_scale``,
    open/closed per ``cfg['gripper']``) is appended.
    """
    theta = np.deg2rad(set_theta_deg(set_idx, cfg))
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
