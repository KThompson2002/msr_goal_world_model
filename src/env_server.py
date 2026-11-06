"""
Robot-side env server: exposes a ``StretchHardwareEnv`` to a remote trainer.

Runs on the machine wired to the Stretch (alongside cbf_filter and the
camera). The trainer connects with :class:`src.remote_env.RemoteHardwareEnv`.
One client is served at a time; when it disconnects the server waits for the
next one, so the trainer can be restarted without touching the robot side.

The robot-side settings come from the same config's ``hardware:`` block the
trainer uses; ``robot``, the client-only keys (``host``/``port``/
``connect_timeout``) and ``control_period`` are ignored here. Bind to 127.0.0.1 (default) and reach
the server through an SSH tunnel; see ``src/remote_env.py`` for the setup.

    python -m src.env_server --config configs_final/hardware_stretch_yz_0 [--port 6000]

Author: Kyle Thompson
"""
import argparse
import traceback
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np
import rclpy
import yaml
from rclpy.signals import SignalHandlerOptions

from src.hardware_env import StretchHardwareEnv
from src.remote_env import (DEFAULT_HOST, DEFAULT_PORT, REMOTE_KEYS, TRAINER_KEYS, encode_png,
                            get_authkey, map_extra_frames)

CONFIG_PATH = Path(__file__).parent.parent / "config"


def _spec(env):
    return {
        'low': env.action_space.low,
        'high': env.action_space.high,
        'max_hold': env.max_hold,
        'plane': env.plane,
        'gripper': env.gripper,
        'gripper_mode': env.gripper_mode,
    }


def _handle(env, method, kwargs):
    if method == 'spec':
        return _spec(env)
    if method == 'reset':
        return env.reset()
    if method == 'step':
        action = kwargs.get('action')
        obs, reward, done, truncated, info = env.step(
            None if action is None else np.asarray(action, dtype=np.float32))
        # Extra camera frames ride along with the step; the client decodes them
        return obs, reward, done, truncated, map_extra_frames(info, encode_png)
    if method == 'render':
        if not kwargs.get('native', False):
            return env.render()
        # Full frames are ~1 MB raw; PNG is lossless and several times smaller
        return encode_png(env.render(native=True))
    if method == 'set_mode':
        return env.set_mode(kwargs['mode'])
    if method == 'wait_for_teleop':
        return env.wait_for_teleop(kwargs['wait_s'])
    if method == 'take_applied':
        return env.take_applied()
    raise ValueError(f'unknown method {method!r}')


def serve_client(env, conn):
    """Answer requests until the client disconnects."""
    while True:
        try:
            method, kwargs = conn.recv()
        except (EOFError, ConnectionResetError, OSError):
            return
        try:
            reply = ('ok', _handle(env, method, kwargs))
        except Exception as e:
            env.get_logger().error(f'{method} failed: {e}')
            reply = ('error', f'{type(e).__name__}: {e}\n{traceback.format_exc()}')
        try:
            conn.send(reply)
        except (BrokenPipeError, ConnectionResetError, OSError):
            return


def main():
    parser = argparse.ArgumentParser(description='Serve the Stretch env to a remote trainer')
    parser.add_argument('--config', required=True,
                        help='Config under config/ (with or without .yaml); its hardware: block is used.')
    parser.add_argument('--host', default=DEFAULT_HOST,
                        help='Bind address. Keep 127.0.0.1 and use an SSH tunnel.')
    parser.add_argument('--port', type=int, default=None,
                        help=f'Bind port (default: hardware.port, else {DEFAULT_PORT}).')
    args = parser.parse_args()

    config_file = args.config if args.config.endswith('.yaml') else f'{args.config}.yaml'
    with open(CONFIG_PATH / config_file) as f:
        hw_cfg = dict(yaml.safe_load(f).get('hardware') or {})
    port = args.port or int(hw_cfg.get('port', DEFAULT_PORT))
    for key in ('robot', *REMOTE_KEYS, *TRAINER_KEYS):
        hw_cfg.pop(key, None)

    # Keep the ROS context alive on Ctrl-C so shutdown() can still send a zero command
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    env = StretchHardwareEnv(**hw_cfg)
    try:
        with Listener((args.host, port), authkey=get_authkey()) as listener:
            while True:
                env.get_logger().info(f'Env server waiting for a trainer on {args.host}:{port}')
                try:
                    conn = listener.accept()
                except Exception as e:   # failed auth, half-open connection, ...
                    env.get_logger().warn(f'Rejected connection: {e}')
                    continue
                env.get_logger().info(f'Trainer connected from {listener.last_accepted}')
                with conn:
                    serve_client(env, conn)
                env.set_mode('policy')   # stops the arm: don't leave the last action running
                env.get_logger().info('Trainer disconnected; arm stopped')
    except KeyboardInterrupt:
        pass
    finally:
        env.shutdown()
        env.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
