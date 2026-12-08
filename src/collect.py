"""
Record hardware episodes into an episode library (see ``src/episode_store.py``).

Collection only: no model, no training, no torch. Runs on the robot laptop
with the env in-process (``--local``), or anywhere that can reach the env
server. Each episode is saved at the camera's native resolution as soon as it
ends; re-running with the same ``--library`` appends to it.

    # laptop, with cbf_filter + ee_velocity running
    python -m src.collect --config configs_final/hardware_stretch_yz_0 --local \\
        --library stretch_yz_v1 --source teleop --episodes 10 --steps 100

    # teleop: run the keyboard teleop remapped to hardware.teleop_topic
    ros2 run stretch_ee_vel_ctrl_interfaces keyboard_teleop \\
        --ros-args -r /velocity_pub/vel_command:=/teleop/vel_command

    # then copy to the GPU server (only new episodes are transferred)
    rsync -av data/hardware/stretch_yz_v1/ <server>:<repo>/data/hardware/stretch_yz_v1/

Sources (where the actions come from):

- ``teleop`` -- the keyboard teleop drives; each episode starts at the first
  key press. Each step sends the latest key command exactly like a model
  action (right after the frame, held for the period), so the action for
  frame k is what was sent (``take_applied``, filled in at frame k+1).
- ``scan``   -- one raster-scan set (``scan:`` block of the config) per
  episode; ``--start-set`` picks the first set.
- ``random`` -- uniform random actions.

Every episode homes the arm first (then moves to a random height with
``hardware.start_z_range``), then (unless ``--auto``) waits at a prompt
so the scene can be rearranged, and afterwards asks whether to keep it.
Pressing Enter in the collect terminal while recording ends the episode early
(``--steps`` / the scan plan length is then only the upper limit). The
loop is paced at ``hardware.control_period``, exactly like the trainer, so an
action means the same thing in collection and on deployment.

Author: Kyle Thompson
"""
import argparse
import select
import sys
import termios
import time
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm

from src.data_gen.scan_plan import (
    build_set_actions,
    scan_cfg_with_defaults,
    set_gripper_state,
    set_theta_deg,
)
from src.episode_store import EpisodeLibrary
from src.remote_env import control_period, make_hardware_env, move_to_random_start, start_z_range, uses_ros

PROJECT_ROOT = Path(__file__).parent.parent
CONFIG_PATH = PROJECT_ROOT / "config"
LIBRARY_PATH = PROJECT_ROOT / "data" / "hardware"
SOURCES = ('teleop', 'scan', 'random')
PLANE_FIELDS = {'yz': ['dy', 'dz'], 'xy': ['dx', 'dy'], 'y': ['dy'], 'z': ['dz']}


def load_config(config_name):
    config_file = config_name if config_name.endswith('.yaml') else f'{config_name}.yaml'
    with open(CONFIG_PATH / config_file) as f:
        return yaml.safe_load(f)


def recording_meta(env, hw_cfg, period, frame):
    """What the library needs to know to interpret actions and frames later."""
    action_dim = int(env.action_space.low.shape[0])
    gripper = action_dim > len(PLANE_FIELDS[env.plane])
    fields = list(PLANE_FIELDS[env.plane]) + (['gripper'] if gripper else [])
    return {
        'robot': 'stretch',   # the env server only serves the Stretch
        'plane': env.plane,
        'control_period': float(period),
        'max_speed': float(env.action_space.high[0]),
        'action_dim': action_dim,
        'action_fields': fields,
        # What the gripper component means; irrelevant (latch) without one
        'gripper_mode': getattr(env, 'gripper_mode', 'latch') if gripper else 'latch',
        'camera': hw_cfg.get('camera'),
        'resolution': [int(frame.shape[0]), int(frame.shape[1])],
        # {name: ROS topic}; their frames are images_<name> etc. in each episode
        **({'extra_cameras': dict(hw_cfg['extra_cameras'])} if hw_cfg.get('extra_cameras') else {}),
    }


def flush_stdin():
    """Drop typed-ahead input, so an Enter pressed earlier doesn't end the next episode."""
    if sys.stdin.isatty():
        termios.tcflush(sys.stdin, termios.TCIFLUSH)


def enter_pressed():
    """True (and the line consumed) if Enter was pressed in this terminal; never blocks."""
    if not sys.stdin.isatty():
        return False
    ready, _, _ = select.select([sys.stdin], [], [], 0.0)
    if ready:
        sys.stdin.readline()
        return True
    return False


def run_episode(env, rec, num_steps, period, policy=None, desc='', goals=None):
    """
    Record one paced episode into ``rec``. ``policy(step) -> action``, or None
    for teleop. Frame k is captured right before action k is sent. Pressing
    Enter in this terminal ends the episode early (``num_steps`` is then just
    the upper limit); it is kept as a normal, complete episode. Returns True if
    the episode was cut short by a camera failure. ``goals``: a
    :class:`src.make_goal.GoalSnapshotter` offered every frame.
    """
    teleop = policy is None
    action_dim = env.action_space.low.shape[0]
    if teleop:
        env.set_mode('teleop')
        print('Drive with the keyboard teleop; recording starts at the first key press.')
        while not env.wait_for_teleop(10.0):
            print('Waiting for teleop input...')
        env.take_applied()   # start the action average at the first frame
    if sys.stdin.isatty():
        print('Press Enter here to end the episode early.')
    flush_stdin()
    truncated = False
    tick = None
    try:
        for step in tqdm(range(num_steps), desc=desc):
            if step > 0 and enter_pressed():
                print(f'\nEnded by hand after {step} frames.')
                break
            # Steps are period apart start to start, so render/step time doesn't add to them
            if tick is not None:
                time.sleep(max(0.0, tick + period - time.time()))
            tick = time.time()
            frame = env.render(native=True)
            if teleop and len(rec):
                # Command averaged over the period that just ended = previous frame's action
                rec.set_last_action(env.take_applied())
            if frame is None:
                print(f'Camera read failed at step {step}; ending the episode here.')
                truncated = True
                break
            act = None if teleop else np.asarray(policy(step), dtype=np.float32)
            obs, _, _, _, info = env.step(act)
            last_send = time.time()
            info = info or {}
            # Commanded action in effect (gripper binarized); teleop: placeholder until the next frame
            rec.add(frame, obs, info.get('action', act), t=last_send, info=info)
            if goals is not None:
                goals.offer(frame, obs, info, t=tick)
        if teleop and not truncated and len(rec):
            # Let the last action run its full period so its average is comparable
            time.sleep(max(0.0, tick + period - time.time()))
            rec.set_last_action(env.take_applied())
    finally:
        if teleop:
            env.set_mode('policy')   # also stops the arm
        else:
            env.step(np.zeros(action_dim, dtype=np.float32))
    return truncated


def ask(prompt):
    """input() that treats Ctrl-D as quit."""
    try:
        return input(prompt).strip()
    except EOFError:
        return 'q'


def main():
    parser = argparse.ArgumentParser(description='Record hardware episodes into an episode library')
    parser.add_argument('--config', required=True,
                        help='Config under config/ (with or without .yaml); its hardware: (and scan:) blocks are used.')
    parser.add_argument('--library', required=True, help='Library name under data/hardware/.')
    parser.add_argument('--source', choices=SOURCES, default='teleop')
    parser.add_argument('--episodes', type=int, default=None,
                        help='Episodes to record (default: 10; scan: the remaining sets).')
    parser.add_argument('--steps', type=int, default=100,
                        help='Frames per episode (teleop/random; a scan episode is one full set).')
    parser.add_argument('--start-set', type=int, default=0, help='scan: first set index.')
    parser.add_argument('--notes', default=None, help='Note stored with every episode of this session.')
    parser.add_argument('--local', action='store_true',
                        help='Run the Stretch env in this process even if the config says robot: remote.')
    parser.add_argument('--auto', action='store_true',
                        help='No prompts: keep every episode and wait --pause s between them.')
    parser.add_argument('--pause', type=float, default=None,
                        help='--auto break between episodes (default: scan.pause_sec).')
    parser.add_argument('--goal-every', type=float, default=0.0,
                        help='teleop: also save a goal snapshot every GOAL_EVERY s of each kept episode, '
                             'as the goal sequence data/goals/<goal-name>/<episode>/000.npz, ... (0: off).')
    parser.add_argument('--goal-name', default=None,
                        help='--goal-every: goal collection under data/goals/ (default: the library name).')
    args = parser.parse_args()
    if args.goal_every < 0:
        parser.error('--goal-every must be >= 0')
    if args.goal_every and args.source != 'teleop':
        parser.error('--goal-every is for teleop episodes')

    config = load_config(args.config)
    hw_cfg = dict(config.get('hardware') or {})
    if args.local and hw_cfg.get('robot') == 'remote':
        hw_cfg['robot'] = 'stretch'
    period = control_period(hw_cfg)
    if period <= 0:
        raise ValueError('hardware.control_period must be set: it defines what one action means')
    scan_cfg = scan_cfg_with_defaults(config.get('scan'))
    num_episodes = args.episodes
    if num_episodes is None:
        num_episodes = int(scan_cfg['num_sets']) - args.start_set if args.source == 'scan' else 10
    pause = float(scan_cfg['pause_sec'] if args.pause is None else args.pause)

    ros = uses_ros(hw_cfg)
    if ros:
        import rclpy
        from rclpy.signals import SignalHandlerOptions
        # Keep the ROS context alive on Ctrl-C so shutdown() can still send a zero command
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    env = make_hardware_env(hw_cfg)
    try:
        start_z_range(hw_cfg, env)   # a bad range fails here, not after homing
        action_dim = int(env.action_space.low.shape[0])
        frame = env.render(native=True)
        if frame is None:
            raise RuntimeError('Could not read a frame from the camera')
        library = EpisodeLibrary(LIBRARY_PATH / args.library,
                                 recording_meta(env, hw_cfg, period, frame))
        print(f'Library {args.library}: {len(library)} episodes so far; recording '
              f'{num_episodes} {args.source} episodes at {1.0 / period:.2f} Hz, '
              f'{frame.shape[1]}x{frame.shape[0]} frames')

        saved = 0
        for ep in range(num_episodes):
            env.reset()   # home (reopens the gripper)
            move_to_random_start(env, hw_cfg)   # hardware.start_z_range; no-op without it
            meta = {'notes': args.notes} if args.notes else {}
            if not args.auto:
                cmd = ask(f'\n[{ep + 1}/{num_episodes}] Arrange the scene. '
                          f'Enter: start | n <note>: start with a note | q: quit > ')
                if cmd.lower() == 'q':
                    break
                if cmd.lower().startswith('n '):
                    meta['notes'] = cmd[2:].strip()
            elif ep > 0:
                print(f'{pause:.0f}s to rearrange the scene...')
                time.sleep(pause)

            policy, num_steps = None, args.steps
            if args.source == 'scan':
                set_idx = args.start_set + ep
                n_axes = len(PLANE_FIELDS[env.plane])
                plan = build_set_actions(set_idx, scan_cfg, action_dim, float(env.action_space.high[-1]),
                                         n_axes=n_axes)
                policy, num_steps = (lambda k, plan=plan: plan[k]), len(plan)
                meta.update({'set': set_idx, 'theta_deg': float(set_theta_deg(set_idx, scan_cfg)),
                             'scan': {k: scan_cfg[k] for k in ('speed', 'steps_per_sweep',
                                                               'sweeps_per_set', 'gripper')}})
                if action_dim > n_axes:
                    # Homing reopens the gripper: set this set's state first so no
                    # frame shows it mid-motion
                    set_gripper_state(env, plan[0][-1], action_dim, hw_cfg)
            elif args.source == 'random':
                policy = lambda k: env.action_space.sample()  # noqa: E731

            rec = library.begin(args.source, **meta)
            goals = None
            if args.goal_every:
                from src.make_goal import GoalSnapshotter   # local: make_goal imports this module
                goals = GoalSnapshotter(args.goal_every, {'source': 'teleop_demo', 'library': args.library,
                                                          'config': args.config, 'camera': hw_cfg.get('camera'),
                                                          'plane': getattr(env, 'plane', None)})
            try:
                truncated = run_episode(env, rec, num_steps, period, policy,
                                        desc=f'{args.source} {ep + 1}/{num_episodes}', goals=goals)
            except KeyboardInterrupt:
                rec.discard()
                print('\nInterrupted: this episode was discarded; earlier ones are saved.')
                raise
            if not args.auto and ask(f'Keep this episode ({len(rec)} frames)? [Y/n] > ').lower() == 'n':
                rec.discard()
                print('Discarded.')
                continue
            entry = rec.end(complete=not truncated)
            if entry is not None:
                saved += 1
                print(f"Saved {entry['file']} ({entry['length']} frames, "
                      f"mean period {entry['mean_period'] or 0:.3f}s)")
                if goals is not None:
                    from src.make_goal import GOAL_PATH
                    goals.save(GOAL_PATH / (args.goal_name or args.library) / Path(entry['file']).stem,
                               episode_file=entry['file'])
        print(f'\nDone: {saved} new episodes, {len(library)} total in {library.path}')
    except KeyboardInterrupt:
        pass
    finally:
        env.shutdown()   # stop the arm, release the camera (or close the connection)
        env.destroy_node()
        if ros:
            import rclpy
            if rclpy.ok():
                rclpy.shutdown()


if __name__ == '__main__':
    main()
