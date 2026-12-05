"""Central master state machine (asynchronous).

    IDLE -> PERCEIVE_OBJECT -> COMPUTE_STANDOFF -> NAV2_APPROACH -> COMPUTE_ARM_IK
         -> EXECUTE_GRASP -> NAV2_DELIVER -> IDLE          (any failure -> FAILED -> IDLE)

Fully asynchronous: a 10 Hz timer advances the machine. Every action / service
call is started with *_async and its future is polled on later ticks, so no
callback ever blocks and a plain single-threaded executor is enough (the
lab 5 main.py pattern of spin_until_future_complete inside callbacks deadlocks
once Nav2 and the arm are called from the same node).

Each state is a queue of steps. A step returns a future (Trigger response or
nav bool) or a plain bool; the queue advances when the future is done and
successful, and the state fails on a False result or a per-step timeout.

  PERCEIVE_OBJECT  /open_gripper, arm -> scan pose, average fresh ``block`` TFs in map.
                   Not seen within perceive_timeout_sec -> SEARCH: look left, look
                   right (arm pan), turn the base ~60 deg in place and look
                   center/left/right again, up to search_base_turns turns
                   (5 x 60 deg = the full circle). Then fail "block not found".
  COMPUTE_STANDOFF StandoffCalculator (d_standoff back along robot->block line)
  NAV2_APPROACH    tuck arm, NavigateToPose to the standoff goal
  COMPUTE_ARM_IK   arm -> scan pose, so101_arm_planner ~/compute_ik
  EXECUTE_GRASP    /open_gripper, pre-grasp, grasp, /close_gripper, lift, check, tuck
  NAV2_DELIVER     NavigateToPose to drop_pose, ~/place, /open_gripper, lift, tuck
                   [, return to start if return_home]

Modes (param ``mode``), so the arm and TurtleBot halves can be tested apart:
  full      everything above
  arm_only  no Nav2/map: COMPUTE_ARM_IK -> EXECUTE_GRASP -> place in front -> IDLE
  nav_only  no arm: arm steps are skipped and the grasp is a short wait. The
            block comes from TF ``block`` in map (camera or fake_block_publisher).

Gripper: std_srvs/Trigger services /open_gripper and /close_gripper (provided by
so101_arm_planner, which also offers the lab-style /toggle_gripper). Explicit
open/close is used here because toggling is unsafe if a step was retried.

    ros2 service call /state_machine/start  std_srvs/srv/Trigger
    ros2 service call /state_machine/cancel std_srvs/srv/Trigger
    ros2 topic echo /state_machine/state
"""

import time
from collections import deque
from enum import Enum

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import Twist
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.task import Future
from rclpy.time import Time
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from mobile_manipulation.geometry import (quat_to_yaw, robust_center, search_plan,
                                          turn_command, wrap_angle, yaw_to_quat)
from mobile_manipulation.standoff_calculator import StandoffCalculator

MODES = ("full", "arm_only", "nav_only")


class S(Enum):
    IDLE = 0
    PERCEIVE_OBJECT = 1
    COMPUTE_STANDOFF = 2
    NAV2_APPROACH = 3
    COMPUTE_ARM_IK = 4
    EXECUTE_GRASP = 5
    NAV2_DELIVER = 6
    FAILED = 99


class StateMachine(Node):
    def __init__(self):
        super().__init__("state_machine")
        p = self.declare_parameter
        self.mode = p("mode", "full").value
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got '{self.mode}'")
        self._use_arm = self.mode != "nav_only"
        self._use_nav = self.mode != "arm_only"

        self.map_frame = p("map_frame", "map").value
        self.robot_frame = p("robot_frame", "base_footprint").value
        self.block_frame = p("block_frame", "block").value
        self.drop_pose = [float(v) for v in p("drop_pose", [1.0, 0.0, 0.0]).value]
        self.return_home = bool(p("return_home", False).value)
        self.perceive_samples = int(p("perceive_samples", 5).value)
        self.perceive_timeout = float(p("perceive_timeout_sec", 3.0).value)  # per view
        self.perceive_max_spread = float(p("perceive_max_spread", 0.05).value)
        self.block_max_age = float(p("block_max_age_sec", 1.0).value)
        self.nav_timeout = float(p("nav_timeout_sec", 120.0).value)
        self.arm_timeout = float(p("arm_step_timeout_sec", 30.0).value)
        self.nav_only_dwell = float(p("nav_only_dwell_sec", 3.0).value)
        self.verify_grasp = bool(p("verify_grasp", True).value)
        self.gripper_joint = p("gripper_joint", "gripper").value
        self.gripper_empty_threshold = float(p("gripper_empty_threshold", -0.6).value)
        self.object_diameter = float(p("object_diameter", 0.065).value)
        # Search when the block isn't in view (see search_plan in geometry.py).
        self.search_base_turns = int(p("search_base_turns", 5).value)
        self.search_turn_rad = float(p("search_turn_rad", 1.05).value)
        # Rotate-in-place controller, as in lab 8 turtlebot_control (Twist on /cmd_vel,
        # yaw from TF odom -> robot). Kept slow: the arm sticks out while scanning.
        self.odom_frame = p("odom_frame", "odom").value
        self.turn_kp = float(p("turn_kp", 1.5).value)
        self.turn_max_w = float(p("turn_max_angular", 0.5).value)
        self.turn_min_w = float(p("turn_min_angular", 0.15).value)
        self.turn_tol = float(p("turn_tolerance", 0.05).value)
        arm_ns = p("arm_planner_ns", "/so101_arm_planner").value.rstrip("/")

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)
        self._standoff = StandoffCalculator(
            self, self._tf_buffer, self.map_frame, self.robot_frame,
            p("d_standoff", 0.35).value, p("arm_on_back", False).value)
        self._nav_ac = ActionClient(self, NavigateToPose, p("nav_action", "navigate_to_pose").value)

        def cli(name):
            return self.create_client(Trigger, name)
        self._srv = {
            "scan_pose": cli(f"{arm_ns}/scan_pose"),
            "scan_left": cli(f"{arm_ns}/scan_left"),
            "scan_right": cli(f"{arm_ns}/scan_right"),
            "compute_ik": cli(f"{arm_ns}/compute_ik"),
            "pregrasp": cli(f"{arm_ns}/move_to_pregrasp"),
            "grasp": cli(f"{arm_ns}/move_to_grasp"),
            "lift": cli(f"{arm_ns}/lift"),
            "place": cli(f"{arm_ns}/place"),
            "tuck": cli(f"{arm_ns}/tuck"),
            "open": cli(p("open_gripper_srv", "/open_gripper").value),
            "close": cli(p("close_gripper_srv", "/close_gripper").value),
        }

        self._gripper_pos = None
        self.create_subscription(JointState, p("joint_states_topic", "/follower/joint_states").value,
                                 self._on_js, qos_profile_sensor_data)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._state_pub = self.create_publisher(String, "~/state", latched)
        self._marker_pub = self.create_publisher(MarkerArray, "~/markers", latched)
        self._cmd_vel_pub = self.create_publisher(Twist, p("cmd_vel_topic", "/cmd_vel").value, 10)
        self.create_service(Trigger, "~/start", self._srv_start)
        self.create_service(Trigger, "~/cancel", self._srv_cancel)

        self.state = S.IDLE
        self._steps = deque()
        self._after = None          # callable run when the step queue empties
        self._pending = None        # (label, future, deadline)
        self._nav_handle = None
        self._sampling = False
        self._samples, self._stamps = [], set()
        self._sample_deadline = 0.0
        self._block_map = None
        self._standoff_goal = None
        self._home = None
        self._search = deque()
        self._search_total = 0
        self._turn_target = None    # yaw in odom_frame while turning
        self._turn_future = None
        self._publish("IDLE")
        self.create_timer(0.1, self._tick)
        self.create_timer(0.05, self._turn_loop)  # 20 Hz, like the lab 8 controller
        self.get_logger().info(f"state_machine ready (mode {self.mode}): ~/start, ~/cancel, ~/state")

    # --------------------------------------------------------------- plumbing
    def _on_js(self, msg: JointState):
        if self.gripper_joint in msg.name:
            self._gripper_pos = msg.position[msg.name.index(self.gripper_joint)]

    def _publish(self, text):
        self._state_pub.publish(String(data=text))
        self._publish_markers(text)

    def _publish_markers(self, text):
        """Yellow sphere = target ball, blue arrow = standoff goal, white text = state."""
        stamp = self.get_clock().now().to_msg()
        markers = []

        def marker(mid, mtype, frame):
            m = Marker()
            m.header.frame_id, m.header.stamp = frame, stamp
            m.ns, m.id, m.type, m.action = "state_machine", mid, mtype, Marker.ADD
            m.pose.orientation.w = 1.0
            m.color.a = 1.0
            return m

        if self._block_map is not None:
            m = marker(0, Marker.SPHERE, self.map_frame)
            m.pose.position.x, m.pose.position.y, m.pose.position.z = (
                float(v) for v in self._block_map)
            m.scale.x = m.scale.y = m.scale.z = self.object_diameter
            m.color.r = m.color.g = 1.0
            markers.append(m)
        if self._standoff_goal is not None:
            m = marker(1, Marker.ARROW, self.map_frame)
            m.pose.position.x, m.pose.position.y = self._standoff_goal[:2]
            (m.pose.orientation.x, m.pose.orientation.y,
             m.pose.orientation.z, m.pose.orientation.w) = yaw_to_quat(self._standoff_goal[2])
            m.scale.x, m.scale.y, m.scale.z = 0.25, 0.04, 0.04
            m.color.b = 1.0
            markers.append(m)
        m = marker(2, Marker.TEXT_VIEW_FACING, self.robot_frame)
        m.pose.position.z = 0.5
        m.scale.z = 0.08
        m.color.r = m.color.g = m.color.b = 1.0
        m.text = text
        markers.append(m)
        self._marker_pub.publish(MarkerArray(markers=markers))

    def _enter(self, state: S, steps=(), after=None):
        self.state = state
        self._steps = deque(steps)
        self._after = after
        self._pending = None
        self.get_logger().info(f"--> {state.name}")
        self._publish(state.name)

    def _fail(self, reason: str):
        self.get_logger().error(f"FAILED in {self.state.name}: {reason}")
        self._cancel_nav()
        self._stop_turn(False)
        self._search.clear()
        if self._use_arm and self._srv["tuck"].service_is_ready():
            self._srv["tuck"].call_async(Trigger.Request())  # best effort, not awaited
        self.state, self._steps, self._pending, self._sampling = S.IDLE, deque(), None, False
        self._publish(f"FAILED: {reason}")

    def _call(self, key):
        """Step: async Trigger call to an arm/gripper service (skipped without an arm)."""
        if not self._use_arm:
            return (key, lambda: True, 1.0)

        def start():
            client = self._srv[key]
            if not client.service_is_ready():
                self.get_logger().error(f"service {client.srv_name} not available")
                return False
            return client.call_async(Trigger.Request())
        return (key, start, self.arm_timeout)

    def _nav(self, label, goal_fn):
        """Step: NavigateToPose to goal_fn() -> (x, y, yaw) (skipped without Nav2)."""
        if not self._use_nav:
            return (label, lambda: True, 1.0)

        def start():
            x, y, yaw = goal_fn()
            if not self._nav_ac.server_is_ready():
                self.get_logger().error("Nav2 navigate_to_pose not available")
                return False
            goal = NavigateToPose.Goal()
            goal.pose = self._standoff.to_pose_stamped((x, y, yaw))
            self.get_logger().info(f"{label}: ({x:.2f}, {y:.2f}, yaw {yaw:.2f})")
            out = Future()

            def on_result(rf):
                self._nav_handle = None
                out.set_result(rf.result().status == GoalStatus.STATUS_SUCCEEDED)

            def on_goal(gf):
                handle = gf.result()
                if handle is None or not handle.accepted:
                    out.set_result(False)
                    return
                self._nav_handle = handle
                handle.get_result_async().add_done_callback(on_result)

            self._nav_ac.send_goal_async(goal).add_done_callback(on_goal)
            return out
        return (label, start, self.nav_timeout)

    def _wait(self, label, seconds):
        """Step: non-blocking pause."""
        def start():
            out = Future()
            timer = None

            def done():
                timer.cancel()
                out.set_result(True)
            timer = self.create_timer(seconds, done)
            return out
        return (label, start, seconds + 5.0)

    def _turn(self, label, angle):
        """Step: rotate the base in place by angle (rad) with /cmd_vel."""
        if not self._use_nav:
            return (label, lambda: True, 1.0)

        def start():
            yaw = self._yaw()
            if yaw is None:
                self.get_logger().error(f"no TF {self.odom_frame} -> {self.robot_frame}")
                return False
            self._turn_target = wrap_angle(yaw + angle)
            self._turn_future = Future()
            return self._turn_future
        return (label, start, abs(angle) / max(self.turn_min_w, 1e-3) + 5.0)

    def _yaw(self):
        try:
            q = self._tf_buffer.lookup_transform(
                self.odom_frame, self.robot_frame, Time()).transform.rotation
        except TransformException:
            return None
        return quat_to_yaw(q.x, q.y, q.z, q.w)

    def _turn_loop(self):
        if self._turn_future is None:
            return
        yaw = self._yaw()
        if yaw is None:  # skip this tick, like the lab controller
            return
        w, done = turn_command(self._turn_target - yaw, self.turn_kp, self.turn_max_w,
                               self.turn_min_w, self.turn_tol)
        if done:
            self._stop_turn(True)
            return
        cmd = Twist()
        cmd.angular.z = w
        self._cmd_vel_pub.publish(cmd)

    def _stop_turn(self, success):
        if self._turn_future is None:
            return
        self._cmd_vel_pub.publish(Twist())
        fut, self._turn_future = self._turn_future, None
        if not fut.done():
            fut.set_result(success)

    def _check(self, label, fn):
        """Step: synchronous check fn() -> bool."""
        return (label, fn, 1.0)

    def _cancel_nav(self):
        if self._nav_handle is not None:
            self._nav_handle.cancel_goal_async()
            self._nav_handle = None

    @staticmethod
    def _ok(result) -> bool:
        if isinstance(result, bool):
            return result
        return bool(getattr(result, "success", False))

    def _run_steps(self) -> bool:
        """Advance the step queue. Returns True when the queue is finished."""
        now = time.monotonic()
        if self._pending is not None:
            label, fut, deadline = self._pending
            if not fut.done():
                if now > deadline:
                    self._fail(f"step '{label}' timed out")
                return False
            res = fut.result()
            if not self._ok(res):
                msg = getattr(res, "message", "")
                self._fail(f"step '{label}' failed{': ' + msg if msg else ''}")
                return False
            self._pending = None
        while self._steps:
            label, start, timeout = self._steps.popleft()
            res = start()
            if isinstance(res, bool):
                if not res:
                    self._fail(f"step '{label}' failed")
                    return False
                continue
            self._pending = (label, res, now + timeout)
            return False
        return True

    # ------------------------------------------------------------------- FSM
    def _tick(self):
        if self.state in (S.IDLE, S.FAILED):
            return
        if self.state == S.PERCEIVE_OBJECT and self._sampling:
            self._sample_block()
            return
        if self._run_steps() and self.state not in (S.IDLE, S.FAILED):
            after, self._after = self._after, None
            if after is not None:
                after()

    def _start(self):
        self._block_map = self._standoff_goal = self._home = None
        if not self._use_nav:  # arm_only: the block is already in front of the arm
            self._compute_arm_ik()
            return
        robot = self._standoff.robot_xy()
        if robot is None:
            self._fail("no robot pose in map: set 2D Pose Estimate in RViz (or initial_pose)")
            return
        self._home = (robot[0], robot[1], 0.0)
        self._search = deque(search_plan(self.search_base_turns, self._use_arm, self._use_nav))
        self._search_total = len(self._search)
        self._enter(S.PERCEIVE_OBJECT, [self._call("open"), self._call("scan_pose")],
                    after=self._begin_sampling)

    def _begin_sampling(self):
        self._samples, self._stamps = [], set()
        self._sample_deadline = time.monotonic() + self.perceive_timeout
        self._sampling = True

    def _sample_block(self):
        try:
            tf = self._tf_buffer.lookup_transform(self.map_frame, self.block_frame, Time())
            stamp = Time.from_msg(tf.header.stamp).nanoseconds
            age = (self.get_clock().now().nanoseconds - stamp) / 1e9
            if age <= self.block_max_age and stamp not in self._stamps:
                self._stamps.add(stamp)
                t = tf.transform.translation
                self._samples.append((t.x, t.y, t.z))
        except TransformException:
            pass
        if len(self._samples) >= self.perceive_samples:
            center, spread = robust_center(self._samples, self.perceive_max_spread)
            if center is None:  # inconsistent detections: start over
                self.get_logger().warn(f"block samples disagree ({spread * 100:.1f} cm), resampling")
                self._samples, self._stamps = [], set()
            else:
                self._sampling = False
                self._block_map = np.asarray(center)
                self.get_logger().info(
                    f"Block in {self.map_frame}: ({center[0]:.2f}, {center[1]:.2f})")
                self._compute_standoff()
                return
        if time.monotonic() > self._sample_deadline:
            self._sampling = False
            self._next_search_view()

    def _next_search_view(self):
        """Block not seen from this view: move the camera/base and look again."""
        if not self._search:
            self._fail("block not found (searched every direction)")
            return
        actions = self._search.popleft()
        n = self._search_total - len(self._search)
        steps = []
        for a in actions:
            if a == "turn":
                steps.append(self._turn("search turn", self.search_turn_rad))
            else:
                steps.append(self._call(a))
        self.get_logger().info(f"Block not in view; search {n}/{self._search_total}: "
                               f"{' + '.join(actions)}")
        self._enter(S.PERCEIVE_OBJECT, steps, after=self._begin_sampling)
        self._publish(f"PERCEIVE_OBJECT (search {n}/{self._search_total})")

    def _compute_standoff(self):
        self._enter(S.COMPUTE_STANDOFF)
        goal = self._standoff.compute(self._block_map[:2])
        if goal is None:
            self._fail("no robot pose in map (localized?)")
            return
        self._standoff_goal = goal
        self._enter(S.NAV2_APPROACH,
                    [self._call("tuck"), self._nav("approach", lambda: self._standoff_goal)],
                    after=self._compute_arm_ik)

    def _compute_arm_ik(self):
        self._enter(S.COMPUTE_ARM_IK,
                    [self._call("open"), self._call("scan_pose"), self._call("compute_ik")],
                    after=self._execute_grasp)

    def _holding_block(self) -> bool:
        if not self.verify_grasp:
            return True
        if self._gripper_pos is None:
            self.get_logger().warn("no gripper joint state; skipping grasp check")
            return True
        holding = self._gripper_pos > self.gripper_empty_threshold
        if not holding:
            self.get_logger().error(f"gripper closed to {self._gripper_pos:.2f}: missed the block")
        return holding

    def _execute_grasp(self):
        if not self._use_arm:
            steps = [self._wait("pretend grasp", self.nav_only_dwell)]
        else:
            steps = [
                self._call("pregrasp"), self._call("grasp"),
                self._call("close"), self._call("lift"),
                self._check("verify_grasp", self._holding_block),
                self._call("tuck"),
            ]
        self._enter(S.EXECUTE_GRASP, steps, after=self._deliver)

    def _deliver(self):
        steps = [
            self._nav("deliver", lambda: tuple(self.drop_pose)),
            self._call("place"), self._call("open"), self._call("lift"), self._call("tuck"),
        ]
        if self.return_home and self._home is not None:
            steps.append(self._nav("home", lambda: self._home))
        self._enter(S.NAV2_DELIVER, steps, after=self._done)

    def _done(self):
        self.get_logger().info("Task complete")
        self.state = S.IDLE
        self._publish("IDLE (done)")

    # --------------------------------------------------------------- services
    def _srv_start(self, _req, res):
        if self.state not in (S.IDLE, S.FAILED):
            res.success, res.message = False, f"already running ({self.state.name})"
            return res
        self._start()
        res.success = self.state != S.IDLE
        res.message = "started" if res.success else "failed to start (see /state_machine/state)"
        return res

    def _srv_cancel(self, _req, res):
        if self.state in (S.IDLE, S.FAILED):
            res.success, res.message = True, "nothing running"
            return res
        self._fail("canceled by user")
        res.success, res.message = True, "canceled"
        return res


def main(args=None):
    rclpy.init(args=args)
    node = StateMachine()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._cancel_nav()
        node._stop_turn(False)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
