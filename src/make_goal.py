"""
Make a goal for the ``goal`` planner objective: one native camera frame plus
the measured EE position it was taken at, saved as ``data/goals/<name>.npz``
(with a ``.png`` preview next to it).

The image is stored raw, like the episode library, so the trainer runs it
through the same ``preprocess`` as the training frames. The EE position lets
a conditional model encode the goal, and lets eval report the distance to it.

    # from a recorded frame (step -1 = the episode's last frame)
    python -m src.make_goal --library stretch_yz_3hz_v5 --episode 4 --step 37 --name top_right

    # live: teleop the arm to the goal pose, press Enter to capture
    python -m src.make_goal --config configs_final/hardware_cvae_yz_2 --local --live --name top_right

    # live, continuous: a goal every second while you teleop, saved as the goal
    # sequence data/goals/cup_task/000.npz, 001.npz, ... (Ctrl-C or --count stops)
    python -m src.make_goal --config configs_final/hardware_cvae_yz_2 --local --live --every 1.0 --name cup_task

    # live, from a chosen height (m, base_link z) instead of home; hardware.start_z_range isn't used here
    python -m src.make_goal --config configs_final/hardware_cvae_yz_2 --local --live --start-z 0.95 --name drawer

Teleop demos recorded for the buffer can make goal sequences as they go
(:class:`GoalSnapshotter`): ``src.collect --goal-every SEC``, the scan's
``scan.teleop_goal_every`` and the trainer's ``closed_loop.teleop_goal_every``.

File contents::

    image          (H, W, 3) uint8   native RGB frame
    ee_pos         (3,) float32      measured EE [x, y, z] in base_link
    finger         () float32        measured finger joint position (NaN if unknown)
    finger_effort  () float32        measured gripper effort, ~% max current (NaN if unknown)
    image_<name>   (h, w, 3) uint8   per extra camera (hardware.extra_cameras / the library's
                                     images_<name>), the frame taken with ``image``; previewed
                                     as <goal>_<name>.png. Multi-camera models need them.
    meta           str               JSON: source, library/episode/step or capture time, recording info

Only numpy, yaml and cv2 are needed, so it runs on the robot laptop.

Author: Kyle Thompson
"""
import argparse
import json
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from src.collect import LIBRARY_PATH, PROJECT_ROOT, ask, load_config
from src.episode_store import EpisodeLibrary, extra_names
from src.remote_env import make_hardware_env, move_to_height, uses_ros

GOAL_PATH = PROJECT_ROOT / "data" / "goals"
SETTLE_SEC = 1.0   # let the arm stop moving before the live capture


def from_library(name, episode, step):
    """Frame ``step`` of episode ``episode`` in library ``name`` -> (image, ee_pos, finger, meta, extras)."""
    library = EpisodeLibrary(LIBRARY_PATH / name)
    entry = library.episodes[episode]
    data = library.load_episode(episode)
    T = len(data['images'])
    if not -T <= step < T:
        raise IndexError(f'step {step} out of range for episode {episode} ({T} frames)')
    step = step % T
    if entry.get('max_frame_age') is None:
        print('WARNING: this episode has no frame ages (recorded before the capture-thread fix); '
              'its images may lag ee_pos.')
    meta = {'source': 'library', 'library': name, 'episode': episode, 'file': entry['file'],
            'step': step, 'recording': library.recording}
    finger = float(data['finger'][step]) if 'finger' in data else float('nan')
    effort = float(data['finger_effort'][step]) if 'finger_effort' in data else float('nan')
    # Extra cameras recorded with this frame (skipped where none had arrived)
    extras = {n: data[f'images_{n}'][step] for n in extra_names(data) if data[f'valid_{n}'][step]}
    return data['images'][step], data['ee_pos'][step], finger, effort, meta, extras


def live_extras(info):
    """``{camera: frame}`` of the extra cameras in a step's ``info`` (those that had a frame)."""
    return {n: f for n, f in ((info or {}).get('extra_frames') or {}).items() if f is not None}


@contextmanager
def live_env(config_name, local):
    """The config's hardware env -> (env, hardware config); shut down on exit."""
    config = load_config(config_name)
    hw_cfg = dict(config.get('hardware') or {})
    if local and hw_cfg.get('robot') == 'remote':
        hw_cfg['robot'] = 'stretch'
    ros = uses_ros(hw_cfg)
    if ros:
        import rclpy
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    env = make_hardware_env(hw_cfg)
    try:
        yield env, hw_cfg
    finally:
        env.shutdown()
        env.destroy_node()
        if ros:
            import rclpy
            if rclpy.ok():
                rclpy.shutdown()


def live_meta(env, hw_cfg, config_name, image, source='live'):
    return {'source': source, 'config': config_name, 'camera': hw_cfg.get('camera'),
            'resolution': [int(image.shape[0]), int(image.shape[1])],
            'plane': getattr(env, 'plane', None)}


def from_live(config_name, local, home, start_z=None):
    """Teleop to the goal pose and capture it -> (image, ee_pos, finger, meta, extras)."""
    with live_env(config_name, local) as (env, hw_cfg):
        if home:
            env.reset()
            if start_z is not None:
                move_to_height(env, start_z)
        env.set_mode('teleop_free')   # no step loop here: the keyboard drives directly
        if ask('Drive the arm to the goal pose with the keyboard teleop. '
               'Enter: capture | q: quit > ').lower() == 'q':
            raise SystemExit('Quit without saving.')
        env.set_mode('policy')   # stops the arm
        time.sleep(SETTLE_SEC)
        image = env.render(native=True)
        # ee_pos = env.step(None)[0]
        obs, _, _, _, info = env.step(None)
        ee_pos, finger = obs, float((info or {}).get('finger', np.nan))
        effort = float((info or {}).get('finger_effort', np.nan))

        if image is None:
            raise RuntimeError('Could not read a frame from the camera')
        # render(native=True) also took the extra cameras' native frames; step returns them
        return image, ee_pos, finger, effort, live_meta(env, hw_cfg, config_name, image), live_extras(info)


def stream_live(config_name, local, home, every, count, out_dir, start_z=None):
    """
    Capture a goal every ``every`` s while the keyboard teleop drives, as the
    goal sequence ``out_dir/000.npz, 001.npz, ...`` (filename order = visit
    order). Starts at the first key press; stops after ``count`` goals or on
    Ctrl-C. The arm keeps moving between captures, so each frame and EE
    position are read back to back rather than after a settle.
    """
    with live_env(config_name, local) as (env, hw_cfg):
        if home:
            env.reset()
            if start_z is not None:
                move_to_height(env, start_z)
        env.set_mode('teleop_free')   # no step loop here: the keyboard drives directly
        print(f'Drive with the keyboard teleop; a goal is saved every {every:g} s from the first '
              f'key press{f" ({count} goals)" if count else ""}. Ctrl-C stops.')
        while not env.wait_for_teleop(10.0):
            print('Waiting for teleop input...')
        saved, t0, tick = 0, time.time(), None
        try:
            while not count or saved < count:
                if tick is not None:
                    time.sleep(max(0.0, tick + every - time.time()))
                tick = time.time()
                image = env.render(native=True)
                # ee_pos = np.asarray(env.step(None)[0], dtype=np.float32).reshape(3)
                obs, _, _, _, info = env.step(None)
                ee_pos = np.asarray(obs, dtype=np.float32).reshape(3)
                finger = float((info or {}).get('finger', np.nan))
                effort = float((info or {}).get('finger_effort', np.nan))
                if image is None or not np.any(ee_pos):
                    print(f'  t {tick - t0:5.1f}s: no frame or EE position (failed TF read); skipped')
                    continue
                meta = live_meta(env, hw_cfg, config_name, image, source='live_stream')
                meta.update(index=saved, t=round(tick - t0, 3))
                # save_goal(out_dir / f'{saved:03d}.npz', image, ee_pos, meta)
                save_goal(out_dir / f'{saved:03d}.npz', image, ee_pos, finger, effort, meta, live_extras(info))
                saved += 1
        except KeyboardInterrupt:
            pass
        finally:
            env.set_mode('policy')   # stops the arm
        print(f'Saved {saved} goals to {out_dir}')


class GoalSnapshotter:
    """
    Turn a teleop demo into a goal sequence: a snapshot every ``every`` s of
    recording time (the first one at the first frame), saved by :meth:`save`
    as ``out_dir/000.npz, 001.npz, ...`` in the same format as ``--live
    --every``. Snapshots stay in memory until :meth:`save`, so the control
    loop doesn't wait on disk writes and a discarded demo leaves no goals.

    Call :meth:`offer` with every recorded frame; frames without an image or
    with an all-zero EE position (failed TF read) are passed over, and the
    next good frame takes the snapshot. ``meta`` goes into every goal's meta.
    """
    def __init__(self, every, meta=None):
        if every <= 0:
            raise ValueError(f'goal snapshot period must be > 0, got {every}')
        self.every = float(every)
        self.meta = dict(meta or {})
        self.snaps = []
        self._t0 = None
        self._next = None

    def __len__(self):
        return len(self.snaps)

    def offer(self, image, ee_pos, info=None, t=None):
        """One recorded frame (RGB ``image``, its EE position and the step's ``info``); True if snapshotted."""
        t = time.time() if t is None else t
        if self._t0 is None:
            self._t0 = self._next = t
        ee_pos = np.asarray(ee_pos, dtype=np.float32).reshape(-1)
        if t < self._next or image is None or ee_pos.shape != (3,) or not np.any(ee_pos):
            return False
        info = info or {}
        meta = {**self.meta, 'index': len(self.snaps), 't': round(t - self._t0, 3)}
        self.snaps.append((np.array(image, dtype=np.uint8), ee_pos.copy(),
                           float(info.get('finger', np.nan)), float(info.get('finger_effort', np.nan)),
                           meta, {n: np.array(f, dtype=np.uint8) for n, f in live_extras(info).items()}))
        # Next snapshot is due a full period after this one was due (keeps the grid, skips missed ticks)
        while self._next <= t:
            self._next += self.every
        return True

    def save(self, out_dir, **meta):
        """Write the snapshots as the goal sequence ``out_dir`` (``meta`` added to each); returns how many."""
        out_dir = Path(out_dir)
        if out_dir.exists() and any(out_dir.glob('*.npz')):
            raise FileExistsError(f'{out_dir} already holds goals; not mixing two demos in one sequence')
        for i, (image, ee_pos, finger, effort, snap_meta, extras) in enumerate(self.snaps):
            save_goal(out_dir / f'{i:03d}.npz', image, ee_pos, finger, effort, {**snap_meta, **meta},
                      extras, verbose=False)
        if self.snaps:
            print(f'Saved {len(self.snaps)} goal snapshots (every {self.every:g} s) to {out_dir}')
        return len(self.snaps)


def save_goal(out, image, ee_pos, finger, effort, meta, extras=None, verbose=True):
    """Write one goal (``.npz``) and its ``.png`` preview(s); ``extras``: ``{camera: RGB frame}``."""
    extras = extras or {}
    meta['created'] = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    meta['extra_cameras'] = sorted(extras)
    out.parent.mkdir(parents=True, exist_ok=True)   # --name <sequence>/<NN_name> makes a goal sequence directory
    # np.savez_compressed(out, image=np.asarray(image, dtype=np.uint8), ee_pos=ee_pos,
    #                     meta=np.array(json.dumps(meta)))
    np.savez_compressed(out, image=np.asarray(image, dtype=np.uint8), ee_pos=ee_pos,
                        finger=np.float32(finger), finger_effort=np.float32(effort),
                        meta=np.array(json.dumps(meta)),
                        **{f'image_{n}': np.asarray(f, dtype=np.uint8) for n, f in extras.items()})
    cv2.imwrite(str(out.with_suffix('.png')), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    for n, f in extras.items():
        cv2.imwrite(str(out.with_name(f'{out.stem}_{n}.png')),
                    cv2.cvtColor(np.asarray(f, dtype=np.uint8), cv2.COLOR_RGB2BGR))
    if not verbose:
        return
    if extras:
        print(f'  + {", ".join(extras)} camera image(s)')
    # print(f'Saved {out} ({image.shape[1]}x{image.shape[0]}, '
    #       f'ee_pos [{", ".join(f"{v:.3f}" for v in ee_pos)}])  and a .png preview')
    print(f'Saved {out} ({image.shape[1]}x{image.shape[0]}, '
          f'ee_pos [{", ".join(f"{v:.3f}" for v in ee_pos)}], finger {finger:.3f}) and a .png preview')


def main():
    parser = argparse.ArgumentParser(description='Save a goal image + EE position for the goal objective')
    parser.add_argument('--name', required=True,
                        help='Goal name; saved as data/goals/<name>.npz. For a goal sequence use '
                             '<sequence>/<NN_name> (e.g. cup_task/01_grasp): visited in filename order.')
    parser.add_argument('--library', help='Take the goal from this library under data/hardware/.')
    parser.add_argument('--episode', type=int, default=-1, help='Library episode index (default: last).')
    parser.add_argument('--step', type=int, default=-1, help='Frame within the episode (default: last).')
    parser.add_argument('--live', action='store_true', help='Capture from the robot instead.')
    parser.add_argument('--config', help='--live: config under config/ (its hardware: block is used).')
    parser.add_argument('--local', action='store_true',
                        help='--live: run the Stretch env in this process even if the config says robot: remote.')
    parser.add_argument('--no-home', action='store_true', help='--live: start teleop from the current pose.')
    parser.add_argument('--start-z', type=float,
                        help='--live: after homing, move the EE to this height (m, base_link z) before the teleop '
                             '(default: start at home).')
    parser.add_argument('--force', action='store_true', help='Overwrite an existing goal.')
    parser.add_argument('--every', type=float,
                        help='--live: save a goal every EVERY s while you teleop, as the goal sequence '
                             'data/goals/<name>/000.npz, 001.npz, ... (Ctrl-C stops).')
    parser.add_argument('--count', type=int, default=0, help='--every: stop after this many goals (0: Ctrl-C).')
    args = parser.parse_args()

    if args.live == (args.library is not None):
        parser.error('give exactly one of --library or --live')
    if args.live and not args.config:
        parser.error('--live needs --config')
    if args.start_z is not None:
        if not args.live or args.no_home:
            parser.error('--start-z needs --live, without --no-home')
        if args.start_z <= 0:
            parser.error('--start-z must be > 0 (metres)')
    if args.every is not None:
        if not args.live:
            parser.error('--every needs --live')
        if args.every <= 0:
            parser.error('--every must be > 0')
        out_dir = GOAL_PATH / args.name
        if out_dir.exists() and any(out_dir.iterdir()):
            # --force can't help: leftover goals past the new count would stay in the sequence
            parser.error(f'{out_dir} is not empty; pick a new --name')
        stream_live(args.config, args.local, not args.no_home, args.every, args.count, out_dir,
                    start_z=args.start_z)
        return
    out = GOAL_PATH / f'{args.name}.npz'
    if out.exists() and not args.force:
        parser.error(f'{out} exists; use --force to overwrite')

    if args.live:
        image, ee_pos, finger, effort, meta, extras = from_live(args.config, args.local, home=not args.no_home,
                                                               start_z=args.start_z)
    else:
        image, ee_pos, finger, effort, meta, extras = from_library(args.library, args.episode, args.step)
    if not np.isfinite(finger):
        print('WARNING: no finger reading; this goal cannot be used with the finger in vae.cond_fields')
    ee_pos = np.asarray(ee_pos, dtype=np.float32).reshape(3)
    if not np.any(ee_pos):
        raise RuntimeError('EE position is all zeros (TF lookup failed); not saving this goal')
    save_goal(out, image, ee_pos, finger, effort, meta, extras)


if __name__ == '__main__':
    main()
