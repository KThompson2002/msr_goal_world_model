"""
ROS-free entry point for hardware envs, plus the remote env client.

- :func:`make_hardware_env` -- builds the env selected by the config's
  ``hardware:`` block. ROS is imported only for the envs that need it, so this
  module (and the trainer) imports on a GPU server without ROS installed.
- :class:`RemoteHardwareEnv` -- client for ``src/env_server.py``. Same
  interface as :class:`src.hardware_env.StretchHardwareEnv`; every call is one
  blocking request/response over a ``multiprocessing.connection`` socket.

Robot-side timing stays on the server: ``step`` holds the action for
``action_dt`` locally and leaves the arm stopped, so network latency only adds
to planning time, and a dropped connection leaves the robot stopped.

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


def get_authkey():
    """Shared secret for the env server connection."""
    return os.environ.get('D4WM_ENV_AUTHKEY', 'data4wm-env-server').encode()


def uses_ros(hw_cfg):
    """Whether the env selected by ``hw_cfg`` runs ROS in this process."""
    return (hw_cfg or {}).get('robot', 'wx200') != 'remote'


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
        self.action_dt = spec['action_dt']
        self.plane = spec['plane']
        self.action_space = type('', (), {})()
        self.action_space.low = np.asarray(spec['low'], dtype=np.float32)
        self.action_space.high = np.asarray(spec['high'], dtype=np.float32)
        self.action_space.shape = self.action_space.low.shape
        self.action_space.dtype = np.float32
        self.action_space.sample = lambda: np.random.uniform(
            self.action_space.low, self.action_space.high).astype(np.float32)
        self._logger.info(f'connected to env server at {host}:{port} '
                          f'({self.plane} plane, action_dt={self.action_dt}s)')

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

    def step(self, action):
        """Hold ``action`` for ``action_dt`` on the robot side, then stop."""
        return self._call('step', timeout=self.action_dt + 10.0,
                          action=np.asarray(action, dtype=np.float32))

    def render(self):
        """Latest RGB frame from the robot-side camera, or None if the read failed."""
        return self._call('render', timeout=10.0)

    def shutdown(self):
        """Close this client. The server keeps running for the next connection."""
        try:
            self._conn.close()
        except OSError:
            pass

    def destroy_node(self):
        pass
