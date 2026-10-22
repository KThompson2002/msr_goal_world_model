"""
Hardware environments for closed-loop training on real robots.

- :class:`StretchHardwareEnv` -- Hello Robot Stretch driven through the
  ``stretch_ee_vel_control`` package (see ``INTEGRATION.md``). Actions are
  end-effector velocities in the cbf_filter's motion plane (``[dy, dz]`` in
  ``base_link`` for ``plane='yz'``; arm reach is -y, up is +z), plus a gripper
  component ``g`` when ``gripper=True``.
- Built through :func:`src.remote_env.make_hardware_env`, and served to a
  remote trainer by ``src/env_server.py``.

``step`` switches the command and returns immediately: each action runs until
the next ``step``, so its duration is the caller's loop period. Capture the
frame for an action (``render``) right before sending it. A timer republishes
the current command at ``publish_hz`` so ee_velocity's 0.25 s watchdog never
fires mid-action and the cbf_filter plane hold keeps its latch and integral
term. Because that keepalive would otherwise defeat the watchdog, the timer
zeroes any command older than ``max_hold`` (stalled trainer, dropped link).
The node is spun by its own executor thread; callers must not spin it.

Gripper: ``g`` is on the velocity scale (+-``max_speed``). ``g`` above
``gripper_deadband * max_speed`` sets the target to open, below minus that to
closed, and anything inside the band keeps it, so stop commands and undecided
planner means never move the gripper. Flips within ``gripper_dwell`` s of the last one are
ignored. Every published message carries the current target (cbf_filter only
forwards changes). The action reported in ``info['action']`` is the command in
effect, with ``g`` as the binarized target (+-``max_speed``).

Teleop: this node is the only publisher to cbf_filter. Run the keyboard teleop
remapped to ``teleop_topic``::

    ros2 run stretch_ee_vel_ctrl_interfaces keyboard_teleop \\
        --ros-args -r /velocity_pub/vel_command:=/teleop/vel_command

In ``'policy'`` mode teleop messages are ignored. In ``'teleop'`` mode each
teleop message is relayed (in-plane velocity and gripper; other axes dropped),
expiring after ``teleop_hold`` s like ee_velocity's watchdog, and ``step``
ignores its action. :meth:`take_applied` returns the time-averaged command
published since its last call, i.e. the action for the period just finished.

Author: Kyle Thompson
"""
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger
from stretch_ee_vel_ctrl_interfaces.msg import RelativeMove
from tf2_ros import Buffer, TransformListener

GRIPPER_OPEN, GRIPPER_CLOSED = 1, -1   # self._grip_target values
FINGER_JOINT = 'joint_gripper_finger_left'


class StretchHardwareEnv(Node):
    """
    Stretch EE velocity env with the same interface as the WX200 ``HardwareEnv``
    (``action_space``, ``step``, ``render``, ``reset``, ``shutdown``).

    Args:
        plane: cbf_filter motion plane, ``'yz'`` or ``'xy'``. Must match the
            ``plane:=`` the cbf_filter was launched with.
        max_hold: Safety limit in seconds: a command not replaced by a new
            ``step`` within this time is zeroed.
        max_speed: Per-axis action clip in m/s. Keep <= 0.1; ee_velocity
            uniformly scales joint velocities down above roughly that.
        publish_hz: Command republish rate (INTEGRATION.md recommends 10-30 Hz).
        camera: OpenCV device for the observation camera.
        image_size: Side length of the square RGB frame ``render`` returns.
        camera_resolution: ``[height, width]`` to request from the camera, or
            None for its default. This is what ``render(native=True)`` returns.
        ready_timeout: Seconds to wait for the home service and EE TF at startup.
        gripper: Add the gripper action component (action becomes 3D).
        gripper_dwell: Seconds after a gripper flip during which further flips
            are ignored (an open/close takes about a second).
        gripper_deadband: Fraction of ``max_speed`` around 0 where ``g`` keeps
            the current gripper target (0 flips on any nonzero ``g``).
        gripper_settle: Seconds ``reset`` waits after reopening a closed gripper.
        teleop_topic: Topic the remapped keyboard teleop publishes on.
        teleop_hold: Seconds a teleop command stays in effect without a new message.
    """
    AXES = {'yz': ('y', 'z'), 'xy': ('x', 'y')}
    MODES = ('policy', 'teleop')

    def __init__(self, plane='yz', max_hold=0.5, max_speed=0.05, publish_hz=20.0,
                 camera='/dev/video2', image_size=64, camera_resolution=None, ready_timeout=10.0,
                 gripper=False, gripper_dwell=1.0, gripper_settle=1.0, gripper_deadband=0.5,
                 teleop_topic='/teleop/vel_command', teleop_hold=0.25):
        super().__init__('stretch_hardware_env')
        if plane not in self.AXES:
            raise ValueError(f"plane must be 'yz' or 'xy', got '{plane}'")
        self.plane = plane
        self.axes = self.AXES[plane]
        self.max_hold = float(max_hold)
        self.max_speed = float(max_speed)
        self.image_size = int(image_size)
        self.gripper = bool(gripper)
        self.gripper_dwell = float(gripper_dwell)
        self.gripper_settle = float(gripper_settle)
        if not 0.0 <= gripper_deadband < 1.0:
            raise ValueError(f'gripper_deadband must be in [0, 1), got {gripper_deadband}')
        self.grip_threshold = float(gripper_deadband) * self.max_speed   # |g| at or below keeps the target
        self.teleop_hold = float(teleop_hold)
        self.action_dim = 3 if self.gripper else 2

        # Action space: in-plane EE velocity in base_link (+ gripper)
        self.action_space = type('', (), {})()
        self.action_space.low = np.full(self.action_dim, -max_speed, dtype=np.float32)
        self.action_space.high = np.full(self.action_dim, max_speed, dtype=np.float32)
        self.action_space.shape = (self.action_dim,)
        self.action_space.dtype = np.float32
        self.action_space.sample = lambda: np.random.uniform(
            self.action_space.low, self.action_space.high).astype(np.float32)

        # Current command, republished by the timer. The lock also serializes
        # publishing so a stale command can't be sent after step() changes it.
        self._lock = threading.Lock()
        self._cmd = np.zeros(2, dtype=np.float32)
        self._cmd_time = time.monotonic()   # when the current command was set
        self._publishing = True
        self._mode = 'policy'
        self._grip_target = GRIPPER_OPEN
        self._grip_time = -np.inf           # monotonic time of the last flip
        self._finger = np.nan               # measured finger joint position
        self._teleop_started = threading.Event()
        # Time integral of the published velocity, for take_applied()
        self._pub_vel = np.zeros(2, dtype=np.float32)
        self._acc = np.zeros(2, dtype=np.float64)
        self._acc_dt = 0.0
        self._acc_last = time.monotonic()

        self.cmd_pub = self.create_publisher(RelativeMove, '/velocity_pub/vel_command', 10)
        self.home_cli = self.create_client(Trigger, '/cbf_filter/home')
        self.create_subscription(RelativeMove, teleop_topic, self._teleop_cb, 10)
        self.create_subscription(JointState, '/joint_states', self._joint_cb, 10)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_timer(1.0 / publish_hz, self._publish_cmd)

        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self)
        self._spin_thread = threading.Thread(target=self._executor.spin, daemon=True)
        self._spin_thread.start()

        # V4L2 explicitly: a path string otherwise opens with FFMPEG, which queues
        # frames (measured ~5 s behind) and stamps them relative to stream start
        self.camera = cv2.VideoCapture(camera, cv2.CAP_V4L2)
        if self.camera.isOpened():
            # The capture thread drains the queue, so frames can't go stale; with
            # 1 buffer the driver drops every other frame (15 fps), with 2 it keeps 30
            self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 2)
            if camera_resolution is not None:
                self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, int(camera_resolution[0]))
                self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, int(camera_resolution[1]))
            self.get_logger().info(
                f'Camera {camera}: {int(self.camera.get(cv2.CAP_PROP_FRAME_WIDTH))}x'
                f'{int(self.camera.get(cv2.CAP_PROP_FRAME_HEIGHT))} native')
        else:
            self.get_logger().error(f"Failed to open camera {camera}")

        # Background capture: keep only the newest frame, so render() never
        # waits on the camera or returns a queued (stale) one
        self._frame = None          # newest BGR frame
        self._frame_time = None     # its capture time, time.monotonic() seconds
        self._frame_cv = threading.Condition()
        self.last_frame_age = np.nan   # age of the frame the last render() returned, s
        self._capturing = self.camera.isOpened()
        self._capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._capture_thread.start()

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
                               f'max_hold={self.max_hold}s, gripper={self.gripper})')

    # ---- command publishing (call with self._lock held unless noted) ----

    def _integrate(self, now):
        dt = now - self._acc_last
        self._acc += self._pub_vel * dt
        self._acc_dt += dt
        self._acc_last = now

    def _publish_cmd(self):
        with self._lock:
            now = time.monotonic()
            self._integrate(now)
            if not self._publishing:
                self._pub_vel = np.zeros(2, dtype=np.float32)
                return
            hold = self.teleop_hold if self._mode == 'teleop' else self.max_hold
            if np.any(self._cmd != 0.0) and now - self._cmd_time > hold:
                self._cmd = np.zeros(2, dtype=np.float32)
                if self._mode == 'policy':
                    self.get_logger().warn(f'No new action within max_hold={self.max_hold}s; stopping')
            msg = RelativeMove()
            setattr(msg, 'd' + self.axes[0], float(self._cmd[0]))
            setattr(msg, 'd' + self.axes[1], float(self._cmd[1]))
            msg.gripper = self._grip_msg_value()
            self.cmd_pub.publish(msg)
            self._pub_vel = self._cmd.copy()

    def _grip_msg_value(self):
        if not self.gripper:
            return RelativeMove.GRIPPER_HOLD
        return (RelativeMove.GRIPPER_OPEN if self._grip_target == GRIPPER_OPEN
                else RelativeMove.GRIPPER_CLOSED)

    def _request_gripper(self, target, force=False):
        """Switch the gripper target unless it flipped within gripper_dwell. Returns True on a flip."""
        now = time.monotonic()
        if target == self._grip_target:
            return False
        if not force and now - self._grip_time < self.gripper_dwell:
            return False
        self._grip_target = target
        self._grip_time = now
        return True

    def _set_cmd(self, vel):
        """Set the velocity command and publish it now rather than on the next tick. No lock held."""
        with self._lock:
            self._cmd = np.asarray(vel, dtype=np.float32)
            self._cmd_time = time.monotonic()
        self._publish_cmd()

    def _applied_action(self):
        """The command in effect, in action format (g as the +-max_speed target)."""
        a = list(self._cmd)
        if self.gripper:
            a.append(self._grip_target * self.max_speed)
        return np.asarray(a, dtype=np.float32)

    # ---- subscriptions (executor thread) ----

    def _teleop_cb(self, msg):
        with self._lock:
            if self._mode != 'teleop':
                return
            vel = np.clip([getattr(msg, 'd' + self.axes[0]), getattr(msg, 'd' + self.axes[1])],
                          -self.max_speed, self.max_speed)
            if self.gripper and msg.gripper != RelativeMove.GRIPPER_HOLD:
                self._request_gripper(GRIPPER_OPEN if msg.gripper == RelativeMove.GRIPPER_OPEN
                                      else GRIPPER_CLOSED)
            if np.any(vel != 0.0) or msg.gripper != RelativeMove.GRIPPER_HOLD:
                self._teleop_started.set()
        self._set_cmd(vel)

    def _joint_cb(self, msg):
        if FINGER_JOINT in msg.name:
            self._finger = float(msg.position[msg.name.index(FINGER_JOINT)])

    # ---- env interface ----

    def _ee_position(self):
        try:
            t = self.tf_buffer.lookup_transform('base_link', 'link_grasp_center', rclpy.time.Time())
        except Exception:
            return None
        p = t.transform.translation
        return np.array([p.x, p.y, p.z])

    def _info(self):
        with self._lock:
            return {'action': self._applied_action(),
                    'gripper_target': int(self._grip_target) if self.gripper else 0,
                    'finger': self._finger,
                    'frame_age': float(self.last_frame_age)}

    def step(self, action=None):
        """
        Start commanding ``action`` and return immediately; it runs until the
        next ``step`` (or ``max_hold``). ``action=None``, or any action in
        teleop mode, leaves the command unchanged and just reports.

        Returns:
            obs (EE position in base_link), reward, done, truncated, info
            (``info['action']`` is the command in effect, gripper binarized)
        """
        if action is not None and self._mode == 'policy':
            a = np.clip(action, self.action_space.low, self.action_space.high).astype(np.float32)
            if self.gripper and abs(a[2]) > self.grip_threshold:
                with self._lock:
                    self._request_gripper(GRIPPER_OPEN if a[2] > 0 else GRIPPER_CLOSED)
            self._set_cmd(a[:2])
        return self._get_observation(), 0.0, False, False, self._info()

    def set_mode(self, mode):
        """``'policy'``: step() drives the arm. ``'teleop'``: the keyboard does. Stops the arm."""
        if mode not in self.MODES:
            raise ValueError(f'mode must be one of {self.MODES}, got {mode!r}')
        with self._lock:
            self._mode = mode
            self._teleop_started.clear()
        self._set_cmd(np.zeros(2))
        if mode == 'teleop':
            self.get_logger().info('*** TELEOP: drive with the keyboard teleop '
                                   '(the rollout starts at the first key press) ***')
        return mode

    def wait_for_teleop(self, timeout):
        """Block until the first teleop command arrives in teleop mode. Returns whether it did."""
        return self._teleop_started.wait(timeout)

    def take_applied(self):
        """
        Time-averaged velocity published since the last call (gripper: target
        now), in action format; resets the average.
        """
        with self._lock:
            self._integrate(time.monotonic())
            vel = self._acc / self._acc_dt if self._acc_dt > 0 else self._pub_vel
            self._acc[:] = 0.0
            self._acc_dt = 0.0
            a = list(vel)
            if self.gripper:
                a.append(self._grip_target * self.max_speed)
            return np.asarray(a, dtype=np.float32)

    def _call_home(self, timeout=35.0, retry_every=3.0):
        """
        Call ``/cbf_filter/home`` and return the first definitive response (None on timeout).

        A service response can be dropped (DDS race: the server's response writer
        not yet matched to this client), leaving the call hanging although
        homing finished. So the request is re-sent every ``retry_every`` s while
        no definitive answer has arrived: during a homing move cbf_filter answers
        'already homing' at once (ignored here, the original call is still
        pending), and once home a new call completes immediately.
        """
        futures = []
        deadline = time.time() + timeout
        next_send = 0.0
        while time.time() < deadline:
            if time.time() >= next_send:
                if futures:
                    self.get_logger().warn('No answer from /cbf_filter/home yet; re-sending the request')
                futures.append(self.home_cli.call_async(Trigger.Request()))
                next_send = time.time() + retry_every
            for fut in futures:
                # The executor thread completes the futures; don't spin here.
                if fut.done() and fut.result() is not None and fut.result().message != 'already homing':
                    return fut.result()
            time.sleep(0.05)
        return None

    def reset(self):
        """Stop, home via the blocking ``/cbf_filter/home`` service, then open the gripper."""
        with self._lock:
            self._cmd = np.zeros(2, dtype=np.float32)
            self._publishing = False   # no stale commands once homing ends
        try:
            res = self._call_home()
        finally:
            with self._lock:
                self._publishing = True
        if res is None or not res.success:
            raise RuntimeError(f'homing failed: {res.message if res else "no response"}')
        if self.gripper:
            with self._lock:
                reopened = self._request_gripper(GRIPPER_OPEN, force=True)
            self._set_cmd(np.zeros(2))
            if reopened:
                time.sleep(self.gripper_settle)
            with self._lock:
                self._grip_time = -np.inf   # settled: the next flip needn't wait out the dwell
        return self._get_observation(), {}

    def _capture_loop(self):
        """Read frames as fast as the camera delivers them; keep the newest."""
        while self._capturing:
            ok, frame = self.camera.read()   # blocks until the next frame (~33 ms at 30 fps)
            if not ok:
                time.sleep(0.01)
                continue
            # V4L2 buffer timestamp is CLOCK_MONOTONIC in ms; fall back to arrival time
            ts = self.camera.get(cv2.CAP_PROP_POS_MSEC) / 1000.0 or time.monotonic()
            with self._frame_cv:
                self._frame, self._frame_time = frame, ts
                self._frame_cv.notify_all()

    def render(self, native=False, max_age=0.1):
        """
        Newest camera frame as an RGB uint8 array: ``(image_size, image_size, 3)``,
        or the camera's full ``(H, W, 3)`` frame with ``native=True``. Returns
        immediately (the capture thread keeps it current); warns if the newest
        frame is older than ``max_age`` s. Its age is kept in ``last_frame_age``.
        """
        with self._frame_cv:
            if self._frame is None:   # startup: wait for the first frame
                self._frame_cv.wait_for(lambda: self._frame is not None, timeout=2.0)
            frame, ts = self._frame, self._frame_time
        if frame is None:
            self.get_logger().warn("No frame from the camera")
            return None
        self.last_frame_age = time.monotonic() - ts
        if self.last_frame_age > max_age:
            self.get_logger().warn(f"Camera frame is {self.last_frame_age * 1000:.0f} ms old")
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if native:
            return frame_rgb
        return cv2.resize(frame_rgb, (self.image_size, self.image_size))

    def _get_observation(self):
        pos = self._ee_position()
        return pos if pos is not None else np.zeros(3)

    def shutdown(self):
        self.get_logger().info("Shutting down")
        with self._lock:
            self._mode = 'policy'
        self._set_cmd(np.zeros(2))
        self._executor.shutdown()
        self._capturing = False
        self._capture_thread.join(timeout=1.0)
        if self.camera.isOpened():
            self.camera.release()
        cv2.destroyAllWindows()
