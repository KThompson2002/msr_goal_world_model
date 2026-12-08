"""
ROS-free entry point for hardware envs, plus the remote env client.

- :func:`make_hardware_env` -- builds the env selected by the config's
  ``hardware:`` block. ROS is imported only for the envs that need it, so this
  module (and the trainer) imports on a GPU server without ROS installed.
- :class:`RemoteHardwareEnv` -- client for ``src/env_server.py``. Same
  interface as :class:`src.hardware_env.StretchHardwareEnv`; every call is one
  blocking request/response over a ``multiprocessing.connection`` socket.

``step`` returns as soon as the server has switched the command; the action
runs until the next ``step``. The server zeroes any command older than
``max_hold`` and stops the arm when the client disconnects, so a stalled or
dropped trainer leaves the robot stopped.

Typical setup (env server on the laptop, trainer on the GPU server)::

    # laptop
    python -m src.env_server --config configs_final/hardware_stretch_yz_0
    autossh -N -R 127.0.0.1:6000:127.0.0.1:6000 <user>@129.105.69.11
    # GPU server, config hardware block: robot: remote, host: 127.0.0.1, port: 6000
    python -m src.main --config configs_final/hardware_stretch_yz_0

Both sides read the shared secret from ``D4WM_ENV_AUTHKEY`` (falls back to a
fixed default, which is only acceptable when the server is bound to
127.0.0.1 and reached through an SSH tunnel).

Author: Kyle Thompson
"""
import os
import time
from multiprocessing.connection import Client

import numpy as np

DEFAULT_HOST = '127.0.0.1'
DEFAULT_PORT = 6000
REMOTE_KEYS = ('host', 'port', 'connect_timeout')   # client-only config keys
TRAINER_KEYS = ('control_period', 'log_states', 'start_z_range')   # read by the trainer/collection, not the env


def control_period(hw_cfg):
    """Minimum seconds between actions (the trainer and scan wait out the rest)."""
    return float((hw_cfg or {}).get('control_period', 0.0))


def start_z_range(hw_cfg, env=None):
    """
    ``hardware.start_z_range``: ``[low, high]`` EE heights (m, base_link) that training rollouts, evals and data
    collection start from, or None (off: start at home). With ``env``, also checks that it can move in z.
    """
    z_range = (hw_cfg or {}).get('start_z_range')
    if z_range is None:
        return None
    if not isinstance(z_range, (list, tuple)) or len(z_range) != 2 or not 0.0 < float(z_range[0]) <= float(z_range[1]):
        raise ValueError(f'hardware.start_z_range must be [low, high] in metres (base_link z), got {z_range!r}')
    if env is not None and 'z' not in (getattr(env, 'plane', None) or ''):
        raise ValueError(f"hardware.start_z_range needs a motion plane with z (yz | z), "
                         f"got {getattr(env, 'plane', None)!r}")
    return float(z_range[0]), float(z_range[1])


def move_to_height(env, target, tol=0.01, stall_s=2.0, dt=0.1, settle_s=0.5):
    """
    Drive the EE to height ``target`` (m, base_link z). Call right after ``env.reset()`` (arm retracted, policy mode).
    Uses normal ``step`` velocities, so cbf_filter's limits apply. If the arm stops getting closer for ``stall_s`` (a
    CBF wall, lost TF) it warns and stays there. Returns the measured height (NaN without a reading).
    """
    if 'z' not in (getattr(env, 'plane', None) or ''):
        raise ValueError(f"a start height needs a motion plane with z (yz | z), got {getattr(env, 'plane', None)!r}")
    axis = env.plane.index('z')
    speed = float(env.action_space.high[axis])
    stop = np.zeros(env.action_space.low.shape[0], dtype=np.float32)
    best, best_time, z = np.inf, time.monotonic(), np.nan
    try:
        obs = env.step(stop)[0]
        while True:
            act = stop.copy()
            if np.any(obs):   # all zeros: failed TF read, stay put
                z = float(obs[2])
                err = target - z
                if abs(err) <= tol:
                    break
                if abs(err) < best - 0.002:
                    best, best_time = abs(err), time.monotonic()
                act[axis] = np.clip(2.0 * err, -speed, speed)
            if time.monotonic() - best_time > stall_s:
                env.get_logger().warning(f'Start height: stopped at z={z:.3f} m, short of {target:.3f} m '
                                         f'(CBF limit or no EE position?)')
                break
            obs = env.step(act)[0]
            time.sleep(dt)
    finally:
        env.step(stop)
    time.sleep(settle_s)   # the first frame shouldn't show the arm still moving
    print(f'Start height: z={z:.3f} m (target {target:.3f})')
    return z


def move_to_random_start(env, hw_cfg):
    """:func:`move_to_height` with a height drawn uniformly from ``hardware.start_z_range``; a no-op without it."""
    z_range = start_z_range(hw_cfg, env)
    if z_range is not None:
        # Own generator: a resumed run (same config seed) doesn't repeat the same heights
        move_to_height(env, float(np.random.default_rng().uniform(*z_range)))


def get_authkey():
    """Shared secret for the env server connection."""
    return os.environ.get('D4WM_ENV_AUTHKEY', 'data4wm-env-server').encode()


def uses_ros(hw_cfg):
    """Whether the env selected by ``hw_cfg`` runs ROS in this process."""
    return (hw_cfg or {}).get('robot', 'wx200') != 'remote'


def encode_png(frame_rgb):
    """RGB frame -> PNG bytes (lossless, several times smaller than raw), None stays None."""
    if frame_rgb is None:
        return None
    import cv2
    ok, buf = cv2.imencode('.png', cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError('PNG encoding of a camera frame failed')
    return buf.tobytes()


def decode_png(png):
    """Inverse of :func:`encode_png`."""
    if png is None:
        return None
    import cv2
    frame = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def map_extra_frames(info, fn):
    """Apply ``fn`` to every frame in ``info['extra_frames']`` (in place; no-op without it)."""
    if info and info.get('extra_frames'):
        info['extra_frames'] = {n: fn(f) for n, f in info['extra_frames'].items()}
    return info


def make_hardware_env(hw_cfg=None):
    """
    Build the hardware env from a config's ``hardware:`` block.

    - ``robot: remote`` -> :class:`RemoteHardwareEnv` (uses ``host``/``port``/
      ``connect_timeout``; the robot-side keys are read by the env server).
    - ``robot: stretch`` -> :class:`src.hardware_env.StretchHardwareEnv`.
    - missing block or ``robot: wx200`` -> legacy WX200 ``HardwareEnv``.

    The ROS envs need ``rclpy.init()`` to have been called first.
    """
    hw_cfg = dict(hw_cfg or {})
    robot = hw_cfg.pop('robot', 'wx200')
    remote_cfg = {k: hw_cfg.pop(k) for k in REMOTE_KEYS if k in hw_cfg}
    for k in TRAINER_KEYS:
        hw_cfg.pop(k, None)
    if robot == 'remote':
        return RemoteHardwareEnv(**remote_cfg)
    if robot == 'stretch':
        from src.hardware_env import StretchHardwareEnv
        return StretchHardwareEnv(**hw_cfg)
    if robot == 'wx200':
        from wx200_motion.hardware_env import HardwareEnv
        return HardwareEnv()
    raise ValueError(f"hardware.robot must be 'remote', 'stretch' or 'wx200', got '{robot}'")


class _PrintLogger:
    """Stand-in for a ROS node logger (the trainer calls env.get_logger())."""
    def info(self, msg, **_):
        print(f'[remote_env] {msg}')

    def warn(self, msg, **_):
        print(f'[remote_env] WARN: {msg}')

    warning = warn

    def error(self, msg, **_):
        print(f'[remote_env] ERROR: {msg}')


class RemoteHardwareEnv:
    """
    Client for the env server. Mirrors ``StretchHardwareEnv``: ``action_space``,
    ``reset``, ``step``, ``render``, ``shutdown`` (plus ``destroy_node`` and
    ``get_logger`` so ROS-env call sites work unchanged).

    Args:
        host: Env server address as seen from this machine (127.0.0.1 when
            going through an SSH tunnel).
        port: Env server port.
        connect_timeout: Seconds to keep retrying the initial connection.
    """
    def __init__(self, host=DEFAULT_HOST, port=DEFAULT_PORT, connect_timeout=30.0):
        self._logger = _PrintLogger()
        self.address = (host, int(port))
        self._conn = self._connect(connect_timeout)

        spec = self._call('spec', timeout=10.0)
        self.max_hold = spec['max_hold']
        self.plane = spec['plane']
        self.n_axes = len(self.plane)   # 'yz' / 'xy' -> 2, line 'y' / 'z' -> 1
        self.gripper = spec.get('gripper', False)
        self.gripper_mode = spec.get('gripper_mode', 'latch')    # older env servers are latch
        self.action_space = type('', (), {})()
        self.action_space.low = np.asarray(spec['low'], dtype=np.float32)
        self.action_space.high = np.asarray(spec['high'], dtype=np.float32)
        self.action_space.shape = self.action_space.low.shape
        self.action_space.dtype = np.float32
        self.action_space.sample = lambda: np.random.uniform(
            self.action_space.low, self.action_space.high).astype(np.float32)
        self._logger.info(f'connected to env server at {host}:{port} '
                          f'({self.plane} plane, max_hold={self.max_hold}s, gripper={self.gripper}'
                          f'{f" ({self.gripper_mode})" if self.gripper else ""})')

    def _connect(self, timeout):
        deadline = time.time() + timeout
        while True:
            try:
                return Client(self.address, authkey=get_authkey())
            except (ConnectionRefusedError, ConnectionResetError, OSError) as e:
                if time.time() > deadline:
                    raise ConnectionError(
                        f'Could not reach env server at {self.address[0]}:{self.address[1]} '
                        f'-- is src.env_server running and the SSH tunnel up? ({e})') from e
                time.sleep(1.0)

    def _call(self, method, timeout, **kwargs):
        """Send one request and wait for its reply; re-raises server-side errors."""
        try:
            self._conn.send((method, kwargs))
            if not self._conn.poll(timeout):
                raise TimeoutError(f'env server did not answer {method!r} within {timeout:.0f}s')
            status, value = self._conn.recv()
        except (EOFError, BrokenPipeError, ConnectionResetError) as e:
            raise ConnectionError(f'lost connection to env server during {method!r}') from e
        if status != 'ok':
            raise RuntimeError(f'env server {method!r} failed: {value}')
        return value

    def get_logger(self):
        return self._logger

    def reset(self):
        """Home the robot (blocks for the whole homing move)."""
        return self._call('reset', timeout=60.0)

    def step(self, action=None):
        """
        Start ``action`` on the robot; it runs until the next ``step``. None just
        reports. Extra camera frames in ``info`` arrive PNG-encoded and are decoded here.
        """
        if action is not None:
            action = np.asarray(action, dtype=np.float32)
        obs, reward, done, truncated, info = self._call('step', timeout=10.0, action=action)
        return obs, reward, done, truncated, map_extra_frames(info, decode_png)

    def render(self, native=False):
        """
        Latest RGB frame from the robot-side camera, or None if the read failed.
        ``native=True`` returns the full camera frame (sent PNG-encoded).
        """
        if not native:
            return self._call('render', timeout=10.0)
        return decode_png(self._call('render', timeout=10.0, native=True))

    def set_mode(self, mode):
        """``'policy'``, ``'teleop'`` or ``'teleop_free'`` (see ``StretchHardwareEnv.set_mode``)."""
        return self._call('set_mode', timeout=10.0, mode=mode)

    def wait_for_teleop(self, timeout):
        """Block until the first teleop command arrives. Returns whether it did."""
        return self._call('wait_for_teleop', timeout=timeout + 10.0, wait_s=timeout)

    def take_applied(self):
        """Time-averaged command since the last call (see ``StretchHardwareEnv.take_applied``)."""
        return self._call('take_applied', timeout=10.0)

    def shutdown(self):
        """Close this client. The server keeps running for the next connection."""
        try:
            self._conn.close()
        except OSError:
            pass

    def destroy_node(self):
        pass
