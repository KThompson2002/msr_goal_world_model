"""
Turn a hardware state log (``run_path/state_log.pt``, see ``src/state_log.py``)
into an episode library, so a ``hardware_offline`` run can train on what an
online run recorded.

    python -m src.state_log_to_library --log runs/hardware/hardware_cvae_5/state_log.pt \\
        --library hardware_cvae_5_log

then list it under ``data.libraries`` (alone or next to the teleop libraries)
with ``closed_loop.policy: hardware_offline``.

Episodes: one per uninterrupted stretch of frames. A new episode starts when
``epoch``, ``rollout`` or ``phase`` changes, when ``step`` doesn't follow on,
or when two frames are more than ``--max-gap`` control periods apart (a failed
camera read adds no record, so it only shows up as a gap in ``t``). Each
episode's ``source`` is its phase (``rollout`` | ``teleop`` | ``scan``) and
its manifest entry keeps ``epoch``/``rollout``/``first_step`` and the log path.

The recording metadata comes from the run's ``config.yaml`` next to the log
(``--config`` to use another), or is copied from an existing library with
``--like`` so the two can be mixed in one dataset. Frames with a failed EE
read (all zeros) are kept; a conditional dataset already drops their windows.

Author: Kyle Thompson
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from src.collect import PLANE_FIELDS, load_config
from src.dataset import library_path
from src.episode_store import MUST_MATCH, EpisodeLibrary, extra_info, extra_names
from src.state_log import split_segments


def recording_from_config(config, log):
    """Recording metadata as src.collect would write it for this run's env."""
    hw = config.get('hardware') or {}
    action_dim = int(log['action'].shape[1])
    plane = hw.get('plane', 'yz')
    gripper = action_dim > len(PLANE_FIELDS[plane])
    return {
        'robot': 'stretch',
        'plane': plane,
        'control_period': float(hw['control_period']),
        # the env's action_space is float32; match what a live recording stores
        'max_speed': float(np.float32(hw.get('max_speed', 0.05))),
        'action_dim': action_dim,
        'action_fields': list(PLANE_FIELDS[plane]) + (['gripper'] if gripper else []),
        'gripper_mode': hw.get('gripper_mode', 'latch') if gripper else 'latch',
        'camera': hw.get('camera'),
        'resolution': [int(log['images'].shape[1]), int(log['images'].shape[2])],
        **({'extra_cameras': dict(hw['extra_cameras'])} if hw.get('extra_cameras') else {}),
    }


def main():
    parser = argparse.ArgumentParser(description='Convert a hardware state log into an episode library')
    parser.add_argument('--log', required=True, help='state_log.pt to convert.')
    parser.add_argument('--library', required=True,
                        help="New library: a bare name goes under data/hardware/, a path with '/' is "
                             "relative to the repo root.")
    parser.add_argument('--config',
                        help='Config under config/ for the recording metadata (default: config.yaml '
                             'next to the log).')
    parser.add_argument('--like', help='Copy the recording metadata from this library instead.')
    parser.add_argument('--max-gap', type=float, default=2.0,
                        help='Split where frames are more than this many control periods apart.')
    parser.add_argument('--min-length', type=int, default=1, help='Skip episodes shorter than this.')
    parser.add_argument('--phases', nargs='+', help='Only these phases (default: all).')
    args = parser.parse_args()

    out = library_path(args.library)
    if out.exists() and any(out.iterdir()):
        parser.error(f'{out} is not empty; pick a new --library')
    log_path = Path(args.log)
    log = torch.load(log_path, weights_only=False, mmap=True)   # mmap: the raw frames can be many GB
    n = len(log['phase'])
    if n == 0:
        raise SystemExit(f'{log_path} has no records')

    if args.like:
        recording = dict(EpisodeLibrary(library_path(args.like)).recording)
        res = [int(log['images'].shape[1]), int(log['images'].shape[2])]
        if recording.get('resolution') != res:
            raise SystemExit(f"--like {args.like} has resolution {recording.get('resolution')}, "
                             f"the log {res}")
        if recording['action_dim'] != log['action'].shape[1]:
            raise SystemExit(f"--like {args.like} records {recording['action_dim']}D actions, "
                             f"the log {log['action'].shape[1]}D")
    else:
        if args.config:
            config = load_config(args.config)
        else:
            config_path = log_path.parent / 'config.yaml'
            if not config_path.exists():
                parser.error(f'no {config_path}; give --config or --like')
            with open(config_path) as f:
                config = yaml.unsafe_load(f)   # run configs are dumped with python tags
        recording = recording_from_config(config, log)
    print('Recording: ' + ', '.join(f'{k} {recording[k]}' for k in MUST_MATCH))

    library = EpisodeLibrary(out, recording=recording)
    ranges = split_segments(log, recording['control_period'], args.max_gap)
    images, ee_pos, action = log['images'], log['ee_pos'], log['action']
    t, gripper, finger = log['t'], log['gripper_target'], log['finger']
    cams = extra_names(log)   # extra camera frames (e.g. wrist) are carried over as-is
    kept, skipped, frames = 0, 0, 0
    for start, end in ranges:
        phase = log['phase'][start]
        if end - start < args.min_length or (args.phases and phase not in args.phases):
            skipped += 1
            continue
        rec = library.begin(phase, epoch=int(log['epoch'][start]), rollout=int(log['rollout'][start]),
                            first_step=int(log['step'][start]), state_log=str(log_path))
        for i in range(start, end):
            rec.add(images[i].numpy(), ee_pos[i].numpy(), action[i].numpy(), t=float(t[i]),
                    info={'gripper_target': int(gripper[i]), 'finger': float(finger[i]),
                          'finger_effort': float(log['finger_effort'][i]) if 'finger_effort' in log else np.nan,
                          **extra_info(log, i, cams)})
        entry = rec.end()
        kept += 1
        frames += end - start
        print(f"  {entry['file']}: {phase} epoch {entry['epoch']} rollout {entry['rollout']}, "
              f"{entry['length']} frames")
    zero = int((~ee_pos.numpy().any(axis=1)).sum())
    print(f'Wrote {kept} episodes ({frames} of {n} frames) to {out}'
          + (f'; skipped {skipped}' if skipped else '')
          + (f'; {zero} frames have no EE position (failed TF read)' if zero else ''))


if __name__ == '__main__':
    main()
