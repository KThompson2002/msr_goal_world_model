"""
Hardware environments for closed-loop training on real robots.

- :class:`StretchHardwareEnv` -- Hello Robot Stretch driven through the
  ``stretch_ee_vel_control`` package (see ``INTEGRATION.md``). Actions are 2D
  end-effector velocities in the cbf_filter's motion plane (``[dy, dz]`` in
  ``base_link`` for ``plane='yz'``; arm reach is -y, up is +z).
- :func:`make_hardware_env` -- builds the env selected by the config's
  ``hardware:`` block, falling back to the legacy WX200 ``HardwareEnv``.

Each ``step`` holds the action for a fixed ``action_dt`` and then commands
zero, so one action is always the same displacement regardless of how long
planning takes. A timer republishes the current command (zeros between steps)
at ``publish_hz`` so ee_velocity's 0.25 s watchdog never fires mid-action and
the cbf_filter plane hold keeps its latch and integral term. The node is spun
by its own executor thread; callers must not spin it.

Author: Kyle Thompson
"""
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from realtime_servo.msg import RelativeMove
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener


class StretchHardwareEnv(Node):
    """
    Stretch EE velocity env with the same interface as the WX200 ``HardwareEnv``
    (``action_space``, ``step``, ``render``, ``reset``, ``shutdown``).

    Args:
        plane: cbf_filter motion plane, ``'yz'`` or ``'xy'``. Must match the
            ``plane:=`` the cbf_filter was launched with.
        action_dt: Seconds each action is held before commanding zero.
        max_speed: Per-axis action clip in m/s. Keep <= 0.1; ee_velocity
            uniformly scales joint velocities down above roughly that.
        publish_hz: Command republish rate (INTEGRATION.md recommends 10-30 Hz).
        camera: OpenCV device for the observation camera.
        image_size: Side length of the square RGB frame ``render`` returns.
        ready_timeout: Seconds to wait for the home service and EE TF at startup.
    """
    AXES = {'yz': ('y', 'z'), 'xy': ('x', 'y')}

    def __init__(self, plane='yz', action_dt=0.2, max_speed=0.05, publish_hz=20.0,
                 camera='/dev/video2', image_size=64, ready_timeout=10.0):
        super().__init__('stretch_hardware_env')
        if plane not in self.AXES:
            raise ValueError(f"plane must be 'yz' or 'xy', got '{plane}'")
        self.plane = plane
        self.axes = self.AXES[plane]
        self.action_dt = float(action_dt)
        self.image_size = int(image_size)

        # Action space: in-plane EE velocity in base_link
        self.action_space = type('', (), {})()
        self.action_space.low = np.full(2, -max_speed, dtype=np.float32)
        self.action_space.high = np.full(2, max_speed, dtype=np.float32)
        self.action_space.shape = (2,)
        self.action_space.dtype = np.float32
        self.action_space.sample = lambda: np.random.uniform(
            self.action_space.low, self.action_space.high).astype(np.float32)

        # Current command, republished by the timer. The lock also serializes
        # publishing so a stale command can't be sent after step() changes it.
        self._lock = threading.Lock()
        self._cmd = np.zeros(2, dtype=np.float32)
        self._publishing = True

        self.cmd_pub = self.create_publisher(RelativeMove, '/velocity_pub/vel_command', 10)
        self.home_cli = self.create_client(Trigger, '/cbf_filter/home')
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_timer(1.0 / publish_hz, self._publish_cmd)

        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self)
        self._spin_thread = threading.Thread(target=self._executor.spin, daemon=True)
        self._spin_thread.start()

        self.camera = cv2.VideoCapture(camera)
        if self.camera.isOpened():
            self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            self.get_logger().error(f"Failed to open camera {camera}")

        self._wait_until_ready(ready_timeout)

    def _wait_until_ready(self, timeout):
        """Block until cbf_filter's home service and the EE TF are available."""
        if not self.home_cli.wait_for_service(timeout_sec=timeout):
            raise RuntimeError('/cbf_filter/home not available -- is cbf_filter running?')
        deadline = time.time() + timeout
        while self._ee_position() is None:
            if time.time() > deadline:
                raise RuntimeError('No TF base_link -> link_grasp_center -- is ee_velocity running?')
            time.sleep(0.1)
        self.get_logger().info(f'Stretch env ready ({self.plane} plane, '
                               f'action_dt={self.action_dt}s)')

    def _publish_cmd(self):
        with self._lock:
            if not self._publishing:
                return
            msg = RelativeMove()
            setattr(msg, 'd' + self.axes[0], float(self._cmd[0]))
            setattr(msg, 'd' + self.axes[1], float(self._cmd[1]))
            self.cmd_pub.publish(msg)

    def _set_cmd(self, action):
        """Set the command and publish it immediately rather than on the next tick."""
        with self._lock:
            self._cmd = np.asarray(action, dtype=np.float32)
        self._publish_cmd()

    def _ee_position(self):
        try:
            t = self.tf_buffer.lookup_transform('base_link', 'link_grasp_center', rclpy.time.Time())
        except Exception:
            return None
        p = t.transform.translation
        return np.array([p.x, p.y, p.z])

    def step(self, action):
        """
        Hold the in-plane EE velocity ``action`` for ``action_dt``, then stop.

        Returns:
            obs (EE position in base_link), reward, done, truncated, info
        """
        a = np.clip(action, self.action_space.low, self.action_space.high).astype(np.float32)
        self._set_cmd(a)
        time.sleep(self.action_dt)
        self._set_cmd(np.zeros(2))
        return self._get_observation(), 0.0, False, False, {}

    def reset(self):
        """Stop, then home via the blocking ``/cbf_filter/home`` service."""
        with self._lock:
            self._cmd = np.zeros(2, dtype=np.float32)
            self._publishing = False   # no stale commands once homing ends
        try:
            fut = self.home_cli.call_async(Trigger.Request())
            # The executor thread completes the future; don't spin here.
            deadline = time.time() + 35.0
            while not fut.done() and time.time() < deadline:
                time.sleep(0.05)
            res = fut.result() if fut.done() else None
        finally:
            with self._lock:
                self._publishing = True
        if res is None or not res.success:
            raise RuntimeError(f'homing failed: {res.message if res else "no response"}')
        return self._get_observation(), {}

    def render(self):
        """Latest camera frame as an RGB ``(image_size, image_size, 3)`` uint8 array."""
        self.camera.grab()   # drop the frame buffered during the hold
        ret, frame = self.camera.read()
        if not ret:
            self.get_logger().warn("Failed to read frame from camera")
            return None
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return cv2.resize(frame_rgb, (self.image_size, self.image_size))

    def _get_observation(self):
        pos = self._ee_position()
        return pos if pos is not None else np.zeros(3)

    def shutdown(self):
        self.get_logger().info("Shutting down")
        self._set_cmd(np.zeros(2))
        self._executor.shutdown()
        if self.camera.isOpened():
            self.camera.release()
        cv2.destroyAllWindows()


def make_hardware_env(hw_cfg=None):
    """
    Build the hardware env from a config's ``hardware:`` block.

    ``robot: stretch`` gives :class:`StretchHardwareEnv` (remaining keys are its
    kwargs); a missing block or ``robot: wx200`` gives the legacy WX200 env.
    """
    hw_cfg = dict(hw_cfg or {})
    robot = hw_cfg.pop('robot', 'wx200')
    if robot == 'stretch':
        return StretchHardwareEnv(**hw_cfg)
    if robot == 'wx200':
        from wx200_motion.hardware_env import HardwareEnv
        return HardwareEnv()
    raise ValueError(f"hardware.robot must be 'stretch' or 'wx200', got '{robot}'")
