"""
Hardware environments for closed-loop training on real robots.

- :class:`StretchHardwareEnv` -- Hello Robot Stretch driven through the
  ``stretch_ee_vel_control`` package (see ``INTEGRATION.md``). Actions are
  end-effector velocities in the cbf_filter's motion plane (``[dy, dz]`` in
  ``base_link`` for ``plane='yz'``; arm reach is -y, up is +z), or along its
  1D line (``[dy]`` for ``plane='y'``, ``[dz]`` for ``plane='z'``), plus a
  gripper component ``g`` (always last) when ``gripper=True``.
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
effect, with ``g`` as the binarized target (+-``max_speed``). That is
``gripper_mode='latch'`` (the default).

With ``gripper_mode='velocity'`` (cbf_filter launched with ``gripper_mode:=velocity``)
``g`` is a direction instead: outside the deadband it opens (+) or closes (-)
the gripper at ee_velocity's fixed ``gripper_speed`` for as long as it is
commanded, inside it stops; ee_velocity hard-limits at the open/closed
positions. There is no dwell, and ``max_hold`` stops the gripper like the arm.
``g`` in ``info['action']`` is the commanded value (clipped, before the deadband,
so the model learns the deadband the way it learns the CBF walls; teleop gives
+-``max_speed`` or 0), and :meth:`take_applied` time-averages it like the velocities. ``reset`` opens by
commanding open until the measured finger position (``/joint_states``) stops
rising, i.e. the gripper sits at its open limit, or ``gripper_open_timeout`` s.

Teleop: this node is the only publisher to cbf_filter. Run the keyboard teleop
remapped to ``teleop_topic``::

    ros2 run stretch_ee_vel_ctrl_interfaces keyboard_teleop \\
        --ros-args -r /velocity_pub/vel_command:=/teleop/vel_command

In ``'policy'`` mode teleop messages are ignored. In ``'teleop'`` mode each
keyboard message only updates the latest key command (in-plane velocity and
gripper; other axes dropped; it expires after ``teleop_hold`` s), and each
``step`` (its action is ignored) sends that command exactly like a policy
action: switched right after the frame, published at once, held until the next
``step``. So teleop data has the same timing, message stream and action values
(+-``max_speed`` or 0) as a model rollout, and a recorded demo replays exactly.
``'teleop_free'`` relays each keyboard message as it arrives instead (driving
without a step loop, e.g. goal capture; not for recording actions). :meth:`take_applied` returns the time-averaged command
published since its last call, i.e. the action for the period just finished.

Extra cameras: ``extra_cameras`` maps names to ROS image topics, e.g.
``{wrist: /gripper_camera/color/image_rect_raw/compressed}`` for the camera on
the robot (``sensor_msgs/CompressedImage`` if the topic ends in
``/compressed``, else ``sensor_msgs/Image``). Each ``render`` also takes the
newest frame of every extra camera, at the same size as the main frame
(``native`` or ``image_size``), and the next ``step`` returns them in
``info['extra_frames']`` (``{name: RGB array or None}``) with
``info['extra_frame_age']`` (s since the frame arrived here) and
``info['extra_latency']`` (arrival minus ``header.stamp``, s; only meaningful
with the robot and laptop clocks synced, e.g. chrony). A frame's total age is
roughly age + latency. Without extra cameras ``info`` has none of these keys.

Author: Kyle Thompson
"""
import re
import threading
import time

import cv2
import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rcl_interfaces.msg import ParameterType
from rcl_interfaces.srv import GetParameters
from sensor_msgs.msg import CompressedImage, Image, JointState
from std_srvs.srv import Trigger
from stretch_ee_vel_ctrl_interfaces.msg import RelativeMove
from tf2_ros import Buffer, TransformListener

GRIPPER_OPEN, GRIPPER_CLOSED = 1, -1   # self._grip_target values
FINGER_JOINT = 'joint_gripper_finger_left'


class RosCamera:
    """
    Newest frame of a ROS image topic. The callback only stores the message;
    it is decoded when asked for, so frames nobody renders cost nothing and
    the executor thread (which also republishes commands) is never held up.
    """
    def __init__(self, node, name, topic):
        self.name = name
        self.topic = topic
        self.compressed = topic.rstrip('/').endswith('/compressed')
        self._logger = node.get_logger()
        self._clock = node.get_clock()
        self._lock = threading.Lock()
        self._msg = None
        self._arrival = None      # time.monotonic() when it arrived
        self._latency = np.nan    # arrival - header.stamp, s
        self._first = threading.Event()
        self._warned = set()
        node.create_subscription(CompressedImage if self.compressed else Image, topic,
                                 self._callback, qos_profile_sensor_data)

    def _callback(self, msg):
        now_ns = self._clock.now().nanoseconds
        stamp_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        latency = (now_ns - stamp_ns) / 1e9 if stamp_ns > 0 else np.nan
        with self._lock:
            self._msg, self._arrival, self._latency = msg, time.monotonic(), latency
        self._first.set()

    def wait_first(self, timeout):
        return self._first.wait(timeout)

    def latest(self):
        """``(BGR frame or None, age s, latency s)`` of the newest message."""
        with self._lock:
            msg, arrival, latency = self._msg, self._arrival, self._latency
        if msg is None:
            return None, np.nan, np.nan
        return self._decode(msg), time.monotonic() - arrival, latency

    def _warn_once(self, key, text):
        if key not in self._warned:
            self._warned.add(key)
            self._logger.error(f"Extra camera '{self.name}' ({self.topic}): {text}")

    def _decode(self, msg):
        if self.compressed:
            if 'compressedDepth' in msg.format:
                self._warn_once('depth', 'compressedDepth topics are not supported; use a color topic')
                return None
            frame = cv2.imdecode(np.frombuffer(msg.data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                self._warn_once('decode', f'could not decode a {msg.format!r} frame')
            return frame
        h, w, enc = msg.height, msg.width, msg.encoding
        rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(h, msg.step)
        if enc in ('rgb8', 'bgr8'):
            img = rows[:, :w * 3].reshape(h, w, 3)
            return cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if enc == 'rgb8' else img.copy()
        if enc == 'mono8':
            return cv2.cvtColor(np.ascontiguousarray(rows[:, :w]), cv2.COLOR_GRAY2BGR)
        if enc in ('yuv422_yuy2', 'yuyv'):
            return cv2.cvtColor(rows[:, :w * 2].reshape(h, w, 2), cv2.COLOR_YUV2BGR_YUY2)
        self._warn_once('encoding', f'unsupported encoding {enc!r} (rgb8, bgr8, mono8, yuyv)')
        return None


class StretchHardwareEnv(Node):
    """
    Stretch EE velocity env with the same interface as the WX200 ``HardwareEnv``
    (``action_space``, ``step``, ``render``, ``reset``, ``shutdown``).

    Args:
        plane: cbf_filter motion plane, ``'yz'`` or ``'xy'``, or 1D line
            ``'y'`` or ``'z'``. Must match the ``plane:=`` the cbf_filter was
            launched with.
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
        gripper_mode: ``'latch'`` (``g`` sets a held open/closed target) or
            ``'velocity'`` (``g`` opens/closes at a fixed speed while commanded).
            Must match cbf_filter's ``gripper_mode``; checked at startup.
        gripper_dwell: Latch only: seconds after a gripper flip during which
            further flips are ignored (an open/close takes about a second).
        gripper_deadband: Fraction of ``max_speed`` around 0 where ``g`` keeps
            the current gripper target (latch) or stops the gripper (velocity);
            0 acts on any nonzero ``g``.
        gripper_settle: Latch only: seconds ``reset`` waits after reopening a
            closed gripper.
        gripper_open_timeout: Velocity only: longest ``reset`` keeps commanding
            open while waiting for the finger to stop moving (it normally stops
            well before; reaching this logs a warning).
        teleop_topic: Topic the remapped keyboard teleop publishes on.
        teleop_hold: Seconds a keyboard command stays current without a new message (keep it >= the
            control period, or a key tap between two steps can be missed).
        extra_cameras: ``{name: ROS image topic}`` of cameras whose frames are
            taken with each ``render`` and returned by the next ``step`` (see
            the module docstring). Names: lowercase letters, digits, ``_``.
        extra_max_age: Warn when an extra camera frame is older than this (s,
            arrival age + transport latency). Looser than the main camera's
            0.1 s: a frame from the robot has a WiFi hop and the D405 runs at 15 fps.
    """
    AXES = {'yz': ('y', 'z'), 'xy': ('x', 'y'), 'y': ('y',), 'z': ('z',)}
    MODES = ('policy', 'teleop', 'teleop_free')
    GRIPPER_MODES = ('latch', 'velocity')
    # Velocity-mode reset: the gripper counts as open once the finger reading
    # (rad) hasn't risen by more than GRIP_STALL_EPS for GRIP_STALL_S seconds
    GRIP_STALL_EPS = 0.002
    GRIP_STALL_S = 0.4

    def __init__(self, plane='yz', max_hold=0.5, max_speed=0.05, publish_hz=20.0,
                 camera='/dev/video2', image_size=64, camera_resolution=None, ready_timeout=10.0,
                 gripper=False, gripper_mode='latch', gripper_dwell=1.0, gripper_settle=1.0,
                 gripper_deadband=0.5, teleop_topic='/teleop/vel_command', teleop_hold=0.25,
                 extra_cameras=None, extra_max_age=0.25, gripper_open_timeout=5.0):
        super().__init__('stretch_hardware_env')
        if plane not in self.AXES:
            raise ValueError(f"plane must be one of {list(self.AXES)}, got '{plane}'")
        self.plane = plane
        self.axes = self.AXES[plane]
        self.n_axes = len(self.axes)   # arm velocity components; the gripper (if any) is a[n_axes]
        self.max_hold = float(max_hold)
        self.max_speed = float(max_speed)
        self.image_size = int(image_size)
        self.gripper = bool(gripper)
        if gripper_mode not in self.GRIPPER_MODES:
            raise ValueError(f'gripper_mode must be one of {self.GRIPPER_MODES}, got {gripper_mode!r}')
        self.gripper_mode = gripper_mode
        self.grip_velocity = self.gripper and gripper_mode == 'velocity'
        self.gripper_dwell = float(gripper_dwell)
        self.gripper_settle = float(gripper_settle)
        self.gripper_open_timeout = float(gripper_open_timeout)
        if not 0.0 <= gripper_deadband < 1.0:
            raise ValueError(f'gripper_deadband must be in [0, 1), got {gripper_deadband}')
        self.grip_threshold = float(gripper_deadband) * self.max_speed   # |g| at or below keeps the target
        self.teleop_hold = float(teleop_hold)
        self.extra_max_age = float(extra_max_age)
        self.action_dim = self.n_axes + (1 if self.gripper else 0)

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
        self._cmd = np.zeros(self.n_axes, dtype=np.float32)
        self._cmd_time = time.monotonic()   # when the current command was set
        self._publishing = True
        self._mode = 'policy'
        self._grip_target = GRIPPER_OPEN
        self._grip_time = -np.inf           # monotonic time of the last flip
        self._grip_dir = 0                  # velocity mode: +1 opening, -1 closing, 0 stopped
        self._grip_cmd = 0.0                # velocity mode: commanded g (pre-deadband), as recorded
        self._finger = np.nan               # measured finger joint position
        self._finger_effort = np.nan        # measured gripper effort (~% max current, negative closing)
        self._teleop_started = threading.Event()
        # 'teleop': latest keyboard command (in-plane velocity, gripper message value, arrival time) and, in latch
        # mode, a gripper request since the last step; sent by the next step()
        self._key_vel = np.zeros(self.n_axes, dtype=np.float32)
        self._key_grip = 0
        self._key_time = -np.inf
        self._key_grip_req = 0
        self._step_action = None            # 'teleop': the action the last step sent (take_applied returns it)
        # Time integral of the published velocity (and velocity-mode gripper
        # direction, scaled to max_speed), for take_applied()
        self._pub_vel = np.zeros(self.n_axes + (1 if self.grip_velocity else 0), dtype=np.float32)
        self._acc = np.zeros(self.n_axes + (1 if self.grip_velocity else 0), dtype=np.float64)
        self._acc_dt = 0.0
        self._acc_last = time.monotonic()

        self.cmd_pub = self.create_publisher(RelativeMove, '/velocity_pub/vel_command', 10)
        self.home_cli = self.create_client(Trigger, '/cbf_filter/home')
        self.create_subscription(RelativeMove, teleop_topic, self._teleop_cb, 10)
        self.create_subscription(JointState, '/joint_states', self._joint_cb, 10)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.create_timer(1.0 / publish_hz, self._publish_cmd)

        self.extra_cameras = {}
        for name, topic in (extra_cameras or {}).items():
            if not re.fullmatch(r'[a-z0-9_]+', str(name)):
                raise ValueError(f'extra camera name {name!r}: use lowercase letters, digits and _')
            self.extra_cameras[name] = RosCamera(self, name, str(topic))
        # Extra frames taken by the last render(), handed out by the next step()
        self._extra_lock = threading.Lock()
        self._extra_snapshot = None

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
        if self.gripper:
            self._check_gripper_mode(timeout)
        for cam in self.extra_cameras.values():
            if not cam.wait_first(max(0.0, deadline - time.time()) + 2.0):
                raise RuntimeError(f"No frames on {cam.topic} for extra camera '{cam.name}' -- is the "
                                   f"camera driver running on the robot, and the topic name right?")
            self.get_logger().info(f"Extra camera '{cam.name}': {cam.topic}")
        self.get_logger().info(f'Stretch env ready ({self.plane} plane, '
                               f'max_hold={self.max_hold}s, gripper={self.gripper}'
                               f'{f" ({self.gripper_mode})" if self.gripper else ""})')

    def _check_gripper_mode(self, timeout):
        """Raise unless cbf_filter's gripper_mode matches (a cbf_filter without the parameter is latch)."""
        cli = self.create_client(GetParameters, '/cbf_filter/get_parameters')
        try:
            if not cli.wait_for_service(timeout_sec=timeout):
                raise RuntimeError('/cbf_filter/get_parameters not available')
            fut = cli.call_async(GetParameters.Request(names=['gripper_mode']))
            deadline = time.time() + timeout
            while not fut.done():   # the executor thread completes it
                if time.time() > deadline:
                    raise RuntimeError('No answer from /cbf_filter/get_parameters')
                time.sleep(0.05)
            values = fut.result().values
            remote = (values[0].string_value.lower()
                      if values and values[0].type == ParameterType.PARAMETER_STRING else 'latch')
        finally:
            self.destroy_client(cli)
        if remote != self.gripper_mode:
            raise RuntimeError(f"hardware.gripper_mode is '{self.gripper_mode}' but cbf_filter runs "
                               f"gripper_mode:={remote}; relaunch one of them to match")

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
                self._pub_vel = np.zeros_like(self._pub_vel)
                return
            hold = self.teleop_hold if self._mode == 'teleop_free' else self.max_hold
            if (np.any(self._cmd != 0.0) or self._grip_cmd != 0.0) and now - self._cmd_time > hold:
                self._cmd = np.zeros(self.n_axes, dtype=np.float32)
                self._set_grip_dir(0)
                self._step_action = None   # the step's action no longer ran its whole period
                if self._mode != 'teleop_free':
                    self.get_logger().warning(f'No new action within max_hold={self.max_hold}s; stopping')
            msg = RelativeMove()
            for axis, v in zip(self.axes, self._cmd):
                setattr(msg, 'd' + axis, float(v))
            msg.gripper = self._grip_msg_value()
            self.cmd_pub.publish(msg)
            self._pub_vel = self._applied_velocity()

    def _grip_msg_value(self):
        if not self.gripper:
            return RelativeMove.GRIPPER_HOLD
        if self.grip_velocity:   # +1/-1/0 == GRIPPER_OPEN/CLOSED/HOLD
            return int(self._grip_dir)
        return (RelativeMove.GRIPPER_OPEN if self._grip_target == GRIPPER_OPEN
                else RelativeMove.GRIPPER_CLOSED)

    def _set_grip_dir(self, d, g=None):
        """
        Velocity mode: set the gripper direction ``d`` that is published, and the
        commanded ``g`` that is recorded (default ``d * max_speed``; ``step`` passes
        the raw clipped action, so the deadband is left for the model to learn,
        like the CBF). The last nonzero direction is the reported target.
        """
        self._grip_dir = int(d)
        self._grip_cmd = float(d * self.max_speed if g is None else g)
        if d != 0:
            self._grip_target = GRIPPER_OPEN if d > 0 else GRIPPER_CLOSED

    def _applied_velocity(self):
        """The commanded action, for the take_applied average (gripper too in velocity mode)."""
        if self.grip_velocity:
            return np.append(self._cmd, self._grip_cmd).astype(np.float32)
        return self._cmd.copy()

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
        """The command in effect, in action format (g as the +-max_speed target, or direction)."""
        if self.grip_velocity:
            return self._applied_velocity()
        a = list(self._cmd)
        if self.gripper:
            a.append(self._grip_target * self.max_speed)
        return np.asarray(a, dtype=np.float32)

    # ---- subscriptions (executor thread) ----

    def _teleop_cb(self, msg):
        with self._lock:
            if self._mode not in ('teleop', 'teleop_free'):
                return
            vel = np.clip([getattr(msg, 'd' + axis) for axis in self.axes],
                          -self.max_speed, self.max_speed)
            if np.any(vel != 0.0) or msg.gripper != RelativeMove.GRIPPER_HOLD:
                self._teleop_started.set()
            if self._mode == 'teleop':
                # Only remembered: the next step() sends it, like a policy action
                self._key_vel = np.asarray(vel, dtype=np.float32)
                self._key_grip = int(msg.gripper)
                self._key_time = time.monotonic()
                if msg.gripper != RelativeMove.GRIPPER_HOLD:
                    self._key_grip_req = int(msg.gripper)
                return
            if self.grip_velocity:
                # Each message is a direction; HOLD (e.g. an arm key) stops the gripper
                self._set_grip_dir(int(np.sign(msg.gripper)))
            elif self.gripper and msg.gripper != RelativeMove.GRIPPER_HOLD:
                self._request_gripper(GRIPPER_OPEN if msg.gripper == RelativeMove.GRIPPER_OPEN
                                      else GRIPPER_CLOSED)
        self._set_cmd(vel)

    def _joint_cb(self, msg):
        if FINGER_JOINT in msg.name:
            i = msg.name.index(FINGER_JOINT)
            self._finger = float(msg.position[i])
            if len(msg.effort) > i:
                self._finger_effort = float(msg.effort[i])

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
            info = {'action': self._applied_action(),
                    'gripper_target': int(self._grip_target) if self.gripper else 0,
                    'grip_dir': int(self._grip_dir) if self.grip_velocity else 0,
                    'finger': self._finger,
                    'finger_effort': self._finger_effort,
                    'frame_age': float(self.last_frame_age)}
        if self.extra_cameras:
            with self._extra_lock:   # frames of the render() before this step, handed out once
                snap, self._extra_snapshot = self._extra_snapshot, None
            names = list(self.extra_cameras)
            snap = snap or {n: (None, np.nan, np.nan) for n in names}
            info['extra_frames'] = {n: snap[n][0] for n in names}
            info['extra_frame_age'] = {n: float(snap[n][1]) for n in names}
            info['extra_latency'] = {n: float(snap[n][2]) for n in names}
        return info

    def step(self, action=None):
        """
        Start commanding ``action`` and return immediately; it runs until the
        next ``step`` (or ``max_hold``). ``action=None``, or any action in
        teleop mode, leaves the command unchanged and just reports.

        Returns:
            obs (EE position in base_link), reward, done, truncated, info
            (``info['action']`` is the command in effect: gripper binarized in
            latch mode, the commanded ``g`` in velocity mode)
        """
        if self._mode == 'teleop':
            self._apply_action(self._key_action())
            with self._lock:
                self._step_action = self._applied_action()
        elif action is not None and self._mode == 'policy':
            self._apply_action(action)
        return self._get_observation(), 0.0, False, False, self._info()

    def _apply_action(self, action):
        """Switch to ``action`` (clipped) and publish it now; it runs until the next one. No lock held."""
        a = np.clip(action, self.action_space.low, self.action_space.high).astype(np.float32)
        n = self.n_axes
        if self.grip_velocity:
            with self._lock:   # inside the deadband stops the gripper; g is recorded as commanded
                self._set_grip_dir(np.sign(a[n]) if abs(a[n]) > self.grip_threshold else 0, g=a[n])
        elif self.gripper and abs(a[n]) > self.grip_threshold:
            with self._lock:
                self._request_gripper(GRIPPER_OPEN if a[n] > 0 else GRIPPER_CLOSED)
        self._set_cmd(a[:n])

    def _key_action(self):
        """
        'teleop': the latest keyboard command as a policy action (gripper +-max_speed or 0), zero once it is older
        than ``teleop_hold``. Latch mode uses any gripper key pressed since the last step, so a tap isn't lost.
        """
        with self._lock:
            fresh = time.monotonic() - self._key_time <= self.teleop_hold
            a = list(self._key_vel if fresh else np.zeros(self.n_axes, dtype=np.float32))
            if self.gripper:
                g = (self._key_grip if fresh else 0) if self.grip_velocity else self._key_grip_req
                a.append(float(np.sign(g)) * self.max_speed)
            self._key_grip_req = 0
        return np.asarray(a, dtype=np.float32)

    def set_mode(self, mode):
        """
        ``'policy'``: step() sends its action. ``'teleop'``: step() sends the latest keyboard command (recording).
        ``'teleop_free'``: the keyboard drives directly, message by message. Stops the arm.
        """
        if mode not in self.MODES:
            raise ValueError(f'mode must be one of {self.MODES}, got {mode!r}')
        with self._lock:
            self._mode = mode
            self._teleop_started.clear()
            self._set_grip_dir(0)
            self._key_vel = np.zeros(self.n_axes, dtype=np.float32)
            self._key_grip, self._key_time, self._key_grip_req = 0, -np.inf, 0
            self._step_action = None
        self._set_cmd(np.zeros(self.n_axes))
        if mode != 'policy':
            self.get_logger().info('*** TELEOP: drive with the keyboard teleop '
                                   '(the rollout starts at the first key press) ***')
        return mode

    def wait_for_teleop(self, timeout):
        """Block until the first teleop command arrives in teleop mode. Returns whether it did."""
        return self._teleop_started.wait(timeout)

    def take_applied(self):
        """
        Time-averaged velocity published since the last call (gripper: target
        now in latch mode, time-averaged direction in velocity mode), in action
        format; resets the average. In ``'teleop'`` mode: exactly the action the
        last ``step`` sent (it ran the whole period), unless max_hold cut it short.
        """
        with self._lock:
            self._integrate(time.monotonic())
            vel = self._acc / self._acc_dt if self._acc_dt > 0 else self._pub_vel
            self._acc[:] = 0.0
            self._acc_dt = 0.0
            if self._mode == 'teleop' and self._step_action is not None:
                return self._step_action.copy()
            a = list(vel)
            if self.gripper and not self.grip_velocity:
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
                    self.get_logger().warning('No answer from /cbf_filter/home yet; re-sending the request')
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
            self._cmd = np.zeros(self.n_axes, dtype=np.float32)
            self._set_grip_dir(0)
            self._publishing = False   # no stale commands once homing ends
        try:
            res = self._call_home()
        finally:
            with self._lock:
                self._publishing = True
        if res is None or not res.success:
            raise RuntimeError(f'homing failed: {res.message if res else "no response"}')
        if self.grip_velocity:
            self._open_gripper_fully()
        elif self.gripper:
            with self._lock:
                reopened = self._request_gripper(GRIPPER_OPEN, force=True)
            self._set_cmd(np.zeros(self.n_axes))
            if reopened:
                time.sleep(self.gripper_settle)
            with self._lock:
                self._grip_time = -np.inf   # settled: the next flip needn't wait out the dwell
        return self._get_observation(), {}

    def _open_gripper_fully(self):
        """
        Velocity mode: command open until the measured finger stops rising (it
        is at ee_velocity's open limit, or the hardware's), then stop. Doesn't
        depend on gripper_speed or how fast the motor really follows it.
        """
        start = time.monotonic()
        deadline = start + self.gripper_open_timeout
        best, best_time = -np.inf, start   # highest finger reading, and when it was reached
        stalled = False
        while time.monotonic() < deadline:
            # Re-set the command each tick so max_hold doesn't zero it
            with self._lock:
                self._set_grip_dir(+1)
            self._set_cmd(np.zeros(self.n_axes))
            time.sleep(0.05)
            now, finger = time.monotonic(), self._finger
            if np.isfinite(finger) and finger > best + self.GRIP_STALL_EPS:
                best, best_time = finger, now
            elif np.isfinite(best) and now - best_time >= self.GRIP_STALL_S:
                stalled = True
                break
        with self._lock:
            self._set_grip_dir(0)   # ee_velocity then holds the measured (open) position
        self._set_cmd(np.zeros(self.n_axes))
        if not stalled:
            why = ('no finger reading on /joint_states' if not np.isfinite(best)
                   else f'finger still moving at {best:.3f} rad')
            self.get_logger().warning(f'Gripper open timed out after {self.gripper_open_timeout:.1f}s '
                                      f'({why}); it may not be fully open')
        else:
            self.get_logger().info(f'Gripper open: finger {best:.3f} rad after {now - start:.2f}s')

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
        Also takes the extra cameras' frames for the next ``step``'s ``info``.
        """
        with self._frame_cv:
            if self._frame is None:   # startup: wait for the first frame
                self._frame_cv.wait_for(lambda: self._frame is not None, timeout=2.0)
            frame, ts = self._frame, self._frame_time
        if frame is None:
            self.get_logger().warning("No frame from the camera")
            with self._extra_lock:
                self._extra_snapshot = None
            return None
        self.last_frame_age = time.monotonic() - ts
        if self.last_frame_age > max_age:
            self.get_logger().warning(f"Camera frame is {self.last_frame_age * 1000:.0f} ms old")
        if self.extra_cameras:
            self._snapshot_extra(native, self.extra_max_age)
        return self._to_rgb(frame, native)

    def _to_rgb(self, frame_bgr, native):
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if native:
            return frame_rgb
        return cv2.resize(frame_rgb, (self.image_size, self.image_size))

    def _snapshot_extra(self, native, max_age):
        """Take every extra camera's newest frame for the next step()'s info."""
        snap = {}
        for name, cam in self.extra_cameras.items():
            frame, age, latency = cam.latest()
            total = age + (latency if np.isfinite(latency) else 0.0)
            if frame is None:
                self.get_logger().warning(f"No frame from extra camera '{name}'", throttle_duration_sec=5.0)
            elif total > max_age:
                self.get_logger().warning(
                    f"Extra camera '{name}' frame is {total * 1000:.0f} ms old "
                    f"({age * 1000:.0f} here + {latency * 1000:.0f} transport)",
                    throttle_duration_sec=5.0)
            snap[name] = (None if frame is None else self._to_rgb(frame, native), age, latency)
        with self._extra_lock:
            self._extra_snapshot = snap

    def _get_observation(self):
        pos = self._ee_position()
        return pos if pos is not None else np.zeros(3)

    def shutdown(self):
        self.get_logger().info("Shutting down")
        with self._lock:
            self._mode = 'policy'
        self._set_cmd(np.zeros(self.n_axes))
        self._executor.shutdown()
        self._capturing = False
        self._capture_thread.join(timeout=1.0)
        if self.camera.isOpened():
            self.camera.release()
        cv2.destroyAllWindows()
