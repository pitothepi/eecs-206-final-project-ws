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

  PERCEIVE_OBJECT  /open_gripper, arm -> search pose (camera level), average fresh
                   ``block`` TFs in map.
                   Not seen within perceive_timeout_sec -> SEARCH: look left, look
                   right (arm pan), turn the base ~60 deg in place and look
                   center/left/right again, up to search_base_turns turns
                   (5 x 60 deg = the full circle). Then fail "block not found".
  COMPUTE_STANDOFF StandoffCalculator (d_standoff back along robot->block line)
  NAV2_APPROACH    tuck arm, then:
                   1. NavigateToPose to a staging pose staging_distance from the
                      block, facing it (room to turn; loose xy tolerance)
                   2. Nav2 Spin in place so the arm side (back if arm_on_back)
                      points at the block from where the robot actually stopped
                   2b. re-measure the block up close (approach pose, then scan
                      pose); not seen -> skip step 3 rather than drive in blind
                   2c. Spin again to face the re-measured block (within
                      turn_tolerance: BackUp is straight)
                   4. check: re-measure (scan pose), re-aim, back up the remainder
                   3. Nav2 BackUp (arm on back) / DriveOnHeading (front) straight
                      in until base_footprint is d_standoff from the block
                   approach_mode direct: no staging drive and no tuck. Nav2 Spin
                   to put the arm side toward the block (the far estimate is only
                   trusted for its bearing), then one servo backup the whole way
                   in, the camera starting level (servo_start_s) for a far block.
                   Nav2 navigation is only used afterwards, to deliver / go home.
                   The servo drives /cmd_vel directly: no costmap obstacle check.
  COMPUTE_ARM_IK   arm -> scan pose, so101_arm_planner ~/compute_ik
  EXECUTE_GRASP    /open_gripper, pre-grasp, grasp, /close_gripper, lift, check, carry
  NAV2_DELIVER     NavigateToPose to drop_pose (or the start pose if drop_at_start),
                   deliver_mode handoff (default): ~/present (arm straight up), wait
                   until a person takes it (jaws close empty, arm tugged, or
                   ~/release), /open_gripper, tuck; nobody within
                   handoff_timeout_sec -> place it instead.
                   deliver_mode place: ~/place, /open_gripper, lift, tuck
                   [, return to start if return_home and not drop_at_start]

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
    ros2 service call /state_machine/release std_srvs/srv/Trigger   (let go during a handoff)
    ros2 topic echo /state_machine/state
"""

import math
import time
from collections import deque
from enum import Enum

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import Twist
from builtin_interfaces.msg import Duration
from nav2_msgs.action import BackUp, DriveOnHeading, NavigateToPose, Spin
from rcl_interfaces.msg import SetParametersResult
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.task import Future
from rclpy.time import Time
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from mobile_manipulation.geometry import (facing_yaw, quat_to_yaw, robust_center, search_plan,
                                          turn_command, wrap_angle, yaw_to_quat)
from mobile_manipulation.servo_backup import (JumpFilter, ServoParams, bearing_error,
                                              pan_step, ramp_toward, servo_command,
                                              tilt_step)
from mobile_manipulation.standoff_calculator import StandoffCalculator
from mobile_manipulation.grip_monitor import GripMonitor
from mobile_manipulation.handoff import HandoffMonitor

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
        # Deliver to where the mission was started (pose incl. heading) instead of drop_pose.
        self.drop_at_start = bool(p("drop_at_start", True).value)
        self.perceive_samples = int(p("perceive_samples", 5).value)
        self.perceive_timeout = float(p("perceive_timeout_sec", 3.0).value)  # per view
        # Arm views (so101_arm_planner services) tried in order until the block is seen.
        # Re-measure from staging: the long-range estimate can be far off (usually short),
        # so after the usual view look farther (search_pose: camera level), then panned
        # left/right. Not scan_pose: from staging the block is >1 m away, beyond what it
        # sees (~0.5 m), so anything it reports there is false (it was: the jaw).
        # Check after the backup: close first, then the approach view in case the
        # backup stopped short.
        self.remeasure_views = list(p("remeasure_views", [
            "approach_pose", "search_pose", "scan_left", "scan_right"]).value)
        self.check_views = list(p("check_views", ["scan_pose", "approach_pose"]).value)
        self.perceive_max_spread = float(p("perceive_max_spread", 0.05).value)
        # Far away, 1 px of box jitter moves the floor-plane range by ~d^2 / (cam height * fx)
        # (~9 cm at 3 m): the allowed spread grows to perceive_spread_per_m2 * d^2.
        self.perceive_spread_per_m2 = float(p("perceive_spread_per_m2", 0.03).value)
        # Share of the samples that must agree (the rest are flicker frames, ignored).
        self.perceive_min_inliers = float(p("perceive_min_inliers", 0.6).value)
        self.block_max_age = float(p("block_max_age_sec", 1.0).value)
        self.nav_timeout = float(p("nav_timeout_sec", 120.0).value)
        self.deliver_tolerance = float(p("deliver_xy_tolerance", 0.35).value)
        self.arm_timeout = float(p("arm_step_timeout_sec", 30.0).value)
        self.nav_only_dwell = float(p("nav_only_dwell_sec", 3.0).value)
        self.verify_grasp = bool(p("verify_grasp", True).value)
        self.gripper_joint = p("gripper_joint", "gripper").value
        self.gripper_empty_threshold = float(p("gripper_empty_threshold", -0.85).value)
        self.grasp_max_attempts = int(p("grasp_max_attempts", 3).value)
        self.grasp_verify_duration = float(p("grasp_verify_duration_sec", 1.0).value)
        self.grasp_loss_duration = float(p("grasp_loss_duration_sec", 0.5).value)
        self.grasp_feedback_age = float(p("grasp_feedback_max_age_sec", 0.5).value)
        self.grasp_verify_timeout = float(p("grasp_verify_timeout_sec", 3.0).value)
        self.grasp_verify_samples = int(p("grasp_verify_samples", 5).value)
        self.grasp_loss_samples = int(p("grasp_loss_samples", 3).value)
        if (not math.isfinite(self.gripper_empty_threshold) or
                not 1 <= self.grasp_max_attempts <= 10 or
                not 0 < self.grasp_feedback_age <= 1.0 or
                not 0 < self.grasp_loss_duration < self.grasp_verify_timeout or
                not 0 < self.grasp_verify_duration < self.grasp_verify_timeout or
                self.grasp_verify_samples < 2 or self.grasp_loss_samples < 2):
            raise ValueError("invalid grasp monitoring parameters")
        # Delivery: "handoff" holds the block straight up (~/present) until a person
        # takes it; "place" sets it on the floor (~/place). A handoff nobody takes
        # within handoff_timeout_sec falls back to placing it.
        self.deliver_mode = p("deliver_mode", "handoff").value
        if self.deliver_mode not in ("handoff", "place"):
            raise ValueError(f"deliver_mode must be handoff or place, got '{self.deliver_mode}'")
        self.handoff_timeout = float(p("handoff_timeout_sec", 60.0).value)
        self.handoff_settle = float(p("handoff_settle_sec", 1.5).value)
        self.handoff_empty_sec = float(p("handoff_empty_sec", 0.3).value)
        self.handoff_tug_rad = float(p("handoff_tug_rad", 0.10).value)  # 0 = no tug detection
        self.handoff_release_wait = float(p("handoff_release_wait_sec", 2.0).value)
        self.arm_joints = list(p("arm_joints", [
            "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]).value)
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
        # "Face block" Spin: Nav2 aborts it if the simulated sweep of the footprint
        # touches a lethal cell. Within face_tolerance of the target heading counts
        # as done; otherwise retry from where it stopped up to face_retries times.
        self.face_tol = float(p("face_tolerance", 0.26).value)
        self.face_retries = int(p("face_retries", 1).value)
        # Approach: Nav2 to a staging pose, Spin to aim the arm side, then a
        # straight Nav2 BackUp / DriveOnHeading in to d_standoff.
        self.staging_distance = float(p("staging_distance", 0.7).value)
        self.final_approach_speed = float(p("final_approach_speed", 0.05).value)
        self.min_final_approach = float(p("min_final_approach", 0.02).value)
        # Final approach: "servo" = one closed-loop backup with the camera on the block
        # (base keeps it on the center line, arm tilts to keep it in view) until
        # d_standoff; "staged" = the old re-measure / BackUp / check / BackUp sequence;
        # "direct" = no Nav2 staging drive: face the block from where the search found
        # it and servo the whole way in (the long-range estimate only sets the heading).
        self.approach_mode = p("approach_mode", "servo").value
        if self.approach_mode not in ("servo", "staged", "direct"):
            raise ValueError("approach_mode must be servo, staged or direct, "
                             f"not {self.approach_mode!r}")
        # direct: the camera starts at this point of the tilt path (-1 = the level search
        # view, for a far block) and moves there before the block is first seen.
        self.servo_start_s = float(p("servo_start_s", -1.0).value)
        sp = ServoParams()
        self.servo = ServoParams(**{k: float(p(f"servo_{k}", getattr(sp, k)).value)
                                    for k in sp.__dataclass_fields__})
        self.servo_timeout = float(p("servo_timeout_sec", 90.0).value)
        self.servo_lost_sec = float(p("servo_lost_sec", 0.8).value)       # stop the base
        self.servo_lost_fail_sec = float(p("servo_lost_fail_sec", 6.0).value)  # give up
        self.servo_lost_ok = float(p("servo_lost_ok_dist", 0.10).value)  # ...unless this close
        self.servo_settle = int(p("servo_settle_cycles", 5).value)
        # Tracking stops this much short of d_standoff, while the view is clean (closer,
        # the block slides to the image bottom and under the jaws); the planner then
        # remembers the block (odom) and the base backs in the rest blind.
        self.servo_view_margin = float(p("servo_view_margin", 0.10).value)
        # Block unseen for servo_lost_sec (also at the start): base holds, the arm sweeps
        # its pan offset over [servo_pan_min, servo_pan_max] at this rate. Giving up waits
        # for at least one full sweep there and back.
        self.servo_search_rate = float(p("servo_search_rate", 0.4).value)  # rad/s
        self._servo_estimate = None  # block (odom x, y) from the last tracking backup
        self.camera_frame = p("camera_frame", "wrist_camera_optical_frame").value
        # Where the tilt keeps the block in the image, as the angle from the optical
        # axis (negative = above center). -9 deg ~ row 120 of 360 (fy 411, cy 186): above
        # the moving jaw's tip (row ~225), which otherwise occludes it up close.
        self.servo_image_angle = math.radians(float(p("servo_image_angle_deg", -9.0).value))
        # ...and horizontally (negative = left of center): -14 deg ~ column 225 of 640,
        # left of the moving jaw (columns ~385-540). The arm pans to hold it there.
        self.servo_image_h_angle = math.radians(
            float(p("servo_image_h_angle_deg", -14.0).value))
        self._servo = None
        arm_ns = p("arm_planner_ns", "/so101_arm_planner").value.rstrip("/")

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)
        self._standoff = StandoffCalculator(
            self, self._tf_buffer, self.map_frame, self.robot_frame,
            p("d_standoff", 0.40).value, p("arm_on_back", False).value)
        self._nav_ac = ActionClient(self, NavigateToPose, p("nav_action", "navigate_to_pose").value)
        self._spin_ac = ActionClient(self, Spin, p("spin_action", "spin").value)
        self._backup_ac = ActionClient(self, BackUp, p("backup_action", "backup").value)
        self._drive_ac = ActionClient(
            self, DriveOnHeading, p("drive_on_heading_action", "drive_on_heading").value)

        def cli(name):
            return self.create_client(Trigger, name)
        self._srv = {
            "scan_pose": cli(f"{arm_ns}/scan_pose"),
            "search_pose": cli(f"{arm_ns}/search_pose"),
            "approach_pose": cli(f"{arm_ns}/approach_pose"),
            "scan_left": cli(f"{arm_ns}/scan_left"),
            "scan_right": cli(f"{arm_ns}/scan_right"),
            "compute_ik": cli(f"{arm_ns}/compute_ik"),
            "pregrasp": cli(f"{arm_ns}/move_to_pregrasp"),
            "grasp": cli(f"{arm_ns}/move_to_grasp"),
            "lift": cli(f"{arm_ns}/lift"),
            "place": cli(f"{arm_ns}/place"),
            "tuck": cli(f"{arm_ns}/tuck"),
            "carry": cli(f"{arm_ns}/carry"),
            "present": cli(f"{arm_ns}/present"),
            "open": cli(p("open_gripper_srv", "/open_gripper").value),
            "close": cli(p("close_gripper_srv", "/close_gripper").value),
            "track_start": cli(f"{arm_ns}/track_start"),
            "remember_target": cli(f"{arm_ns}/remember_target"),
        }
        bad = [v for v in self.remeasure_views + self.check_views if v not in self._srv]
        if bad:
            raise ValueError(f"remeasure_views/check_views: unknown arm views {bad}; "
                             f"use {sorted(self._srv)}")

        self._gripper_pos = None
        self._grip_sample = None
        self._grip_monitor = None
        self._arm_q = {}
        self._handoff = None         # (HandoffMonitor, future, deadline) while waiting
        self._handoff_timed_out = False
        self._grasp_attempts = 0
        self._verify_deadline = None
        self._verify_next = None
        self._blocked_arm_future = None
        self._nav_generation = 0
        self.create_subscription(JointState, p("joint_states_topic", "/follower/joint_states").value,
                                 self._on_js, qos_profile_sensor_data)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._state_pub = self.create_publisher(String, "~/state", latched)
        self._marker_pub = self.create_publisher(MarkerArray, "~/markers", latched)
        self._cmd_vel_pub = self.create_publisher(Twist, p("cmd_vel_topic", "/cmd_vel").value, 10)
        self._track_pub = self.create_publisher(Float64, f"{arm_ns}/track_s", 10)
        self._track_pan_pub = self.create_publisher(Float64, f"{arm_ns}/track_pan", 10)
        self.create_service(Trigger, "~/start", self._srv_start)
        self.create_service(Trigger, "~/cancel", self._srv_cancel)
        self.create_service(Trigger, "~/release", self._srv_release)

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
        self.add_on_set_parameters_callback(self._on_set_params)
        self.get_logger().info(f"state_machine ready (mode {self.mode}): ~/start, ~/cancel, ~/state")

    # --------------------------------------------------------------- plumbing
    def _on_js(self, msg: JointState):
        for name, q in zip(msg.name, msg.position):
            if name in self.arm_joints:
                self._arm_q[name] = float(q)
        if self.gripper_joint in msg.name:
            i = msg.name.index(self.gripper_joint)
            if i < len(msg.position):
                q = float(msg.position[i])
                self._gripper_pos = q
                stamp = Time.from_msg(msg.header.stamp).nanoseconds
                # Keep the newest stamped sample, not a delayed out-of-order packet.
                if self._grip_sample is None or stamp > self._grip_sample[1]:
                    self._grip_sample = (q, stamp, time.monotonic())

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
        # Never send another arm motion over an outstanding grasp service, or
        # open/tuck an object whose holding state is uncertain.
        grip_sensitive = (self._grip_monitor is not None or
                          (self.verify_grasp and self._use_arm and
                           self.state in (S.COMPUTE_ARM_IK, S.EXECUTE_GRASP, S.NAV2_DELIVER)))
        if grip_sensitive and self._pending is not None:
            label, fut, _ = self._pending
            if label in self._srv and not fut.done():
                self._blocked_arm_future = fut
        self._stop_grip_monitor()
        self._handoff = None
        self._cancel_nav()
        self._stop_turn(False)
        self._stop_servo(False)
        self._search.clear()
        if not grip_sensitive and self._use_arm and self._srv["tuck"].service_is_ready():
            self._srv["tuck"].call_async(Trigger.Request())  # original non-grasp recovery
        self.state, self._steps, self._pending, self._sampling = S.IDLE, deque(), None, False
        self._after = None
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

    def _nav(self, label, goal_fn, close_enough=None):
        """Step: NavigateToPose to goal_fn() -> (x, y, yaw) (skipped without Nav2).

        close_enough (m): finish as soon as Nav2's feedback puts the robot this
        close to the goal (heading ignored), cancelling the rest. A per-goal
        tolerance looser than Nav2's global xy_goal_tolerance.
        """
        target = {}

        def make_goal():
            x, y, yaw = goal_fn()
            target["xy"] = (x, y)
            goal = NavigateToPose.Goal()
            goal.pose = self._standoff.to_pose_stamped((x, y, yaw))
            self.get_logger().info(f"{label}: ({x:.2f}, {y:.2f}, yaw {yaw:.2f})"
                                   + (f", done within {close_enough:.2f} m" if close_enough else ""))
            return goal

        def reached(fb):
            p = fb.feedback.current_pose.pose.position
            d = math.hypot(p.x - target["xy"][0], p.y - target["xy"][1])
            if d <= close_enough:
                self.get_logger().info(f"{label}: {d:.2f} m from goal, close enough")
                return True
            return False
        return self._action(label, self._nav_ac, make_goal, self.nav_timeout,
                            done_fn=reached if close_enough else None)

    def _action(self, label, client, goal_fn, timeout, done_fn=None):
        """Step: send goal_fn() to a Nav2 action (skipped without Nav2).

        goal_fn runs when the step starts; it returns the goal, None to fail the
        step, or True to skip it. done_fn(feedback) -> True ends the step early
        with success and cancels the goal.
        """
        if not self._use_nav:
            return (label, lambda: True, 1.0)

        def start():
            if not client.server_is_ready():
                self.get_logger().error(f"Nav2 action '{client._action_name}' not available")
                return False
            goal = goal_fn()
            if goal is None or goal is True:
                return goal is True
            out = Future()
            generation = self._nav_generation

            handles = []

            def on_result(rf):
                if self._nav_handle in handles:
                    self._nav_handle = None
                if not out.done():  # not already finished early by done_fn
                    out.set_result(rf.result().status == GoalStatus.STATUS_SUCCEEDED)

            def on_feedback(fb):
                if generation != self._nav_generation or out.done() or not done_fn(fb):
                    return
                out.set_result(True)
                if handles:
                    handles[0].cancel_goal_async()  # Nav2 stops the robot

            def on_goal(gf):
                handle = gf.result()
                if handle is None or not handle.accepted:
                    out.set_result(False)
                    return
                handles.append(handle)
                if generation != self._nav_generation or out.done():
                    # The mission may have been canceled before goal acceptance.
                    handle.cancel_goal_async()
                    return
                self._nav_handle = handle
                handle.get_result_async().add_done_callback(on_result)

            client.send_goal_async(
                goal, feedback_callback=on_feedback if done_fn else None,
            ).add_done_callback(on_goal)
            return out
        return (label, start, timeout)

    @staticmethod
    def _duration(seconds):
        return Duration(sec=int(seconds), nanosec=int((seconds % 1.0) * 1e9))

    def _robot_map_pose(self, why):
        """(x, y, yaw) of the robot in map, or None (logged)."""
        try:
            tf = self._tf_buffer.lookup_transform(self.map_frame, self.robot_frame, Time())
        except TransformException as e:
            self.get_logger().error(f"{why}: no robot pose in {self.map_frame}: {e}")
            return None
        t, q = tf.transform.translation, tf.transform.rotation
        return t.x, t.y, quat_to_yaw(q.x, q.y, q.z, q.w)

    def _spread_limit(self, samples):
        """Allowed sample spread: perceive_max_spread, or perceive_spread_per_m2 * d^2
        for a block d m from the robot, whichever is larger."""
        try:
            tf = self._tf_buffer.lookup_transform(self.map_frame, self.robot_frame, Time())
        except TransformException:
            return self.perceive_max_spread
        t = tf.transform.translation
        mid = np.median(np.asarray(samples, dtype=float), axis=0)
        d = math.hypot(mid[0] - t.x, mid[1] - t.y)
        return max(self.perceive_max_spread, self.perceive_spread_per_m2 * d * d)

    def _spin_to_face_block(self, label="face block", tolerance=None):
        """Step 2: Nav2 Spin so the arm side points at the block from where we stopped.

        If Spin aborts (e.g. "Collision Ahead": something in the local costmap
        within the footprint's turning circle), re-check the heading: within
        face_tolerance -> carry on (BackUp and the close-up re-detection absorb a
        small error); else retry from where it stopped, face_retries times.
        tolerance overrides face_tolerance (the re-aim after the re-measure is
        tighter: BackUp is straight, so heading error becomes sideways offset).
        """
        tol = self.face_tol if tolerance is None else tolerance

        def face_delta():
            pose = self._robot_map_pose(label)
            if pose is None:
                return None
            want = facing_yaw(pose[:2], self._block_map[:2], self._standoff.arm_on_back)
            return wrap_angle(want - pose[2])

        def make_goal():
            delta = face_delta()
            if delta is None:
                return None
            self.get_logger().info(f"{label}: spin {math.degrees(delta):.1f} deg")
            if abs(delta) < self.turn_tol:
                return True
            # Spin's target_yaw is relative, sign = direction.
            return Spin.Goal(target_yaw=float(delta),
                             time_allowance=self._duration(self.nav_timeout))

        _, spin_start, timeout = self._action(
            label, self._spin_ac, make_goal, self.nav_timeout)

        def start(tries_left=self.face_retries):
            if self._use_nav and not self._spin_ac.server_is_ready():
                # Don't let "already within face_tolerance" hide a missing Nav2.
                self.get_logger().error(f"{label}: Nav2 Spin server not available")
                return False
            res = spin_start()
            if res is True:
                return True
            out = Future()

            def finish(ok):
                if not out.done():
                    out.set_result(bool(ok))

            def settle(ok):
                if ok:
                    finish(True)
                    return
                delta = face_delta()
                if delta is None:
                    finish(False)
                    return
                short = math.degrees(abs(delta))
                if abs(delta) <= tol:
                    self.get_logger().warn(
                        f"{label}: Spin stopped {short:.0f} deg short, within "
                        f"tolerance; continuing")
                    finish(True)
                elif tries_left > 0:
                    self.get_logger().warn(
                        f"{label}: Spin stopped {short:.0f} deg short; retrying "
                        f"({tries_left} left)")
                    nxt = start(tries_left - 1)
                    if isinstance(nxt, bool):
                        finish(nxt)
                    else:
                        nxt.add_done_callback(lambda f: finish(f.result()))
                else:
                    self.get_logger().error(
                        f"{label}: Spin stopped {short:.0f} deg short, no retries left "
                        f"(check the local costmap around the robot)")
                    finish(False)

            if isinstance(res, bool):  # False: server missing / no pose
                settle(False)
            else:
                res.add_done_callback(lambda f: settle(f.result()))
            return out
        return (label, start, timeout * (1 + max(self.face_retries, 0)))

    def _remeasure_block(self, views=("approach_pose", "scan_pose"), label="re-measure"):
        """Step 2b: measure the block again from the staging pose before driving in.

        The search estimate comes from a nearly level camera, where 1 deg of camera
        pitch error (arm zero, camera mount) moves a 1.7 m range by ~0.2 m. From
        staging (~0.7 m) the same error costs a few cm. Tries each view in order
        (remeasure_views / check_views; e.g. approach_pose: floor ~0.4-1.4 m behind the
        robot, search_pose: level, farther, scan_pose: ~0.35-0.9 m). Not seen in any:
        _remeasured stays False and the next backup is skipped.
        """
        def start():
            self._remeasured = False
            if not self._use_arm:
                return True
            out = Future()

            def finish(ok):
                if not out.done():
                    out.set_result(ok)

            def look(i):
                if i >= len(views):
                    self.get_logger().warn(f"{label}: block not seen")
                    finish(True)
                    return
                client = self._srv[views[i]]
                if not client.service_is_ready():
                    self.get_logger().error(f"service {client.srv_name} not available")
                    finish(False)
                    return

                def moved(f):
                    if not self._ok(f.result()):
                        self.get_logger().error(f"{label}: {views[i]} failed")
                        finish(False)
                        return
                    self._collect_block(lambda center: seen(center, i))
                client.call_async(Trigger.Request()).add_done_callback(moved)

            def seen(center, i):
                if center is None:
                    look(i + 1)
                    return
                old = self._block_map
                shift = math.hypot(center[0] - old[0], center[1] - old[1])
                self._block_map = np.asarray(center)
                self._remeasured = True
                self.get_logger().info(
                    f"{label} ({views[i]}): block at ({center[0]:.2f}, {center[1]:.2f}), "
                    f"{shift:.2f} m from the previous estimate")
                finish(True)

            look(0)
            return out
        return (label, start,
                len(views) * (self.arm_timeout + self.perceive_timeout) + 5.0)

    def _collect_block(self, done):
        """Sample fresh ``block`` TFs (stamped after this call) for perceive_timeout;
        done(center or None) with the robust center of perceive_samples samples."""
        start_ns = self.get_clock().now().nanoseconds
        deadline = time.monotonic() + self.perceive_timeout
        samples, stamps, state = [], set(), {"timer": None}
        diag = {"seen": 0, "tf_err": None, "spread": None, "limit": None}

        def end(center):
            if state["timer"] is not None:
                state["timer"].cancel()
                self.destroy_timer(state["timer"])
                state["timer"] = None
                done(center)

        def poll():
            if state["timer"] is None:
                return
            try:
                tf = self._tf_buffer.lookup_transform(self.map_frame, self.block_frame, Time())
                stamp = Time.from_msg(tf.header.stamp).nanoseconds
                if stamp > start_ns and stamp not in stamps:
                    stamps.add(stamp)
                    diag["seen"] += 1
                    t = tf.transform.translation
                    samples.append((t.x, t.y, t.z))
            except TransformException as e:
                diag["tf_err"] = str(e).split("\n")[0][:120]
            if len(samples) >= self.perceive_samples:
                limit = self._spread_limit(samples)
                center, spread = robust_center(samples, limit, self.perceive_min_inliers)
                if center is not None:
                    end(center)
                    return
                diag["spread"] = spread if diag["spread"] is None else min(diag["spread"], spread)
                diag["limit"] = limit
                samples.pop(0)  # slide: drop the oldest, try again on the next one
            if time.monotonic() > deadline:
                why = f"{diag['seen']} fresh samples"
                if diag["spread"] is not None:
                    why += (f", never {self.perceive_min_inliers:.0%} agreeing (best "
                            f"{diag['spread'] * 100:.1f} cm > {diag['limit'] * 100:.0f} cm)")
                if diag["seen"] == 0 and diag["tf_err"]:
                    why += f"; last TF error: {diag['tf_err']}"
                self.get_logger().info(f"view gave no position: {why}")
                end(None)
        state["timer"] = self.create_timer(0.05, poll)  # faster than the detector

    def _final_approach(self, label="final approach"):
        """Step 3: straight in (BackUp for a back-mounted arm) until d_standoff from the block."""
        back = self._standoff.arm_on_back
        client, cls = (self._backup_ac, BackUp) if back else (self._drive_ac, DriveOnHeading)

        def make_goal():
            if self._use_arm and not self._remeasured:
                self.get_logger().warn(
                    f"{label}: skipped, block not re-measured from staging "
                    "(won't back up on the long-range estimate)")
                return True
            pose = self._robot_map_pose(label)
            if pose is None:
                return None
            dist = math.hypot(self._block_map[0] - pose[0], self._block_map[1] - pose[1])
            travel = dist - self._standoff.d_standoff
            self.get_logger().info(
                f"{label}: block {dist:.2f} m away, "
                f"{'backing up' if back else 'driving'} {travel:.2f} m")
            if travel < self.min_final_approach:
                return True
            speed = max(self.final_approach_speed, 1e-3)
            goal = cls.Goal(speed=float(speed),
                            time_allowance=self._duration(travel / speed + 10.0))
            goal.target.x = float(travel)  # BackUp takes a positive distance and drives backward
            return goal
        return self._action(label, client, make_goal, self.nav_timeout)

    def _odom_pose(self):
        """(x, y, yaw) of the robot in odom, or None."""
        try:
            tf = self._tf_buffer.lookup_transform(self.odom_frame, self.robot_frame, Time())
        except TransformException:
            return None
        t, q = tf.transform.translation, tf.transform.rotation
        return t.x, t.y, quat_to_yaw(q.x, q.y, q.z, q.w)

    def _servo_backup(self, label="servo backup", blind=False, start_s=None):
        """Step: back up to d_standoff while the camera watches the block (in odom,
        so SLAM jumps don't matter); the base keeps it on the center line and
        the arm tilts (planner ~/track_s) to keep it vertically centered.
        Tracking stops servo_view_margin short of d_standoff. blind: steer to the
        tracked estimate without the camera, the rest of the way to d_standoff.
        start_s: until the block is first seen, tilt the camera from the approach
        view (s = 0, where ~/track_start leaves it) toward this s."""
        def start():
            now = time.monotonic()
            if blind and self._servo_estimate is None:
                self.get_logger().error(f"{label}: no tracked block estimate")
                return False
            self._servo = {
                "future": Future(), "label": label, "t0": now, "seen": None, "s": 0.0, "pan": 0.0,
                "stamp": None, "start_ns": self.get_clock().now().nanoseconds,
                "filter": JumpFilter(), "settle": 0, "d_err": None, "log": 0.0,
                "blind": blind, "s_start": start_s,
                "timer": self.create_timer(0.1, self._servo_tick)}
            if blind:
                self._servo["filter"].update(self._servo_estimate)
                self._servo["seen"] = now
            else:
                self._servo_estimate = None
            self.servo.stop_dist = self._standoff.d_standoff + (
                0.0 if blind else max(self.servo_view_margin, 0.0))
            self.get_logger().info(f"{label}: backing in to {self.servo.stop_dist:.2f} m, "
                                   "tracking the block")
            return self._servo["future"]
        return (label, start, self.servo_timeout + 5.0)

    def _servo_tick(self):
        st = self._servo
        if st is None:
            return
        now = time.monotonic()
        if now - st["t0"] > self.servo_timeout:
            self.get_logger().error(f"{st['label']}: timed out")
            self._stop_servo(False)
            return
        fresh = False
        if st["blind"]:
            st["seen"] = now  # steering to the stored estimate, never "lost"
        try:  # block in odom at the image time (compensates the robot's motion)
            if st["blind"]:
                raise TransformException("blind")
            tf = self._tf_buffer.lookup_transform(self.odom_frame, self.block_frame, Time())
            stamp = Time.from_msg(tf.header.stamp).nanoseconds
            if stamp != st["stamp"] and stamp > st["start_ns"]:
                st["stamp"] = stamp
                t = tf.transform.translation
                if st["filter"].update((t.x, t.y)):
                    st["seen"], fresh = now, True
        except TransformException:
            pass
        pose = self._odom_pose()
        since = now - (st["seen"] if st["seen"] is not None else st["t0"])
        if pose is None or st["filter"].value is None or since > self.servo_lost_sec:
            self._cmd_vel_pub.publish(Twist())  # hold still until it's seen again
            ramped = False
            if st["seen"] is None and st["s_start"] is not None:  # never seen yet
                s = ramp_toward(st["s"], st["s_start"], self.servo.tilt_rate_max * 0.1)
                ramped, st["s"] = s != st["s"], s
            if not st["blind"] and since > self.servo_lost_sec:
                self._servo_sweep(st)  # publishes s too
            elif ramped:
                self._track_pan_pub.publish(Float64(data=float(st["pan"])))
                self._track_pub.publish(Float64(data=float(st["s"])))
            span = self.servo.pan_max - self.servo.pan_min
            fail_after = max(self.servo_lost_fail_sec, self.servo_lost_sec + 0.5 +
                             2.0 * span / max(self.servo_search_rate, 1e-3))
            if since > fail_after:
                close = st["d_err"] is not None and abs(st["d_err"]) <= self.servo_lost_ok
                self.get_logger().warn(
                    f"{st['label']}: block lost for {since:.1f} s" +
                    (f", {st['d_err'] * 100:.0f} cm from the goal: grasping anyway"
                     if close else ""))
                self._stop_servo(close)
            return
        dist, err = bearing_error(pose[:2], pose[2], st["filter"].value,
                                  self._standoff.arm_on_back)
        st["d_err"] = dist - self.servo.stop_dist
        v, w, done = servo_command(dist, err, self.servo, self._standoff.arm_on_back)
        st["settle"] = st["settle"] + 1 if done else 0
        if now - st["log"] > 1.0:
            st["log"] = now
            self.get_logger().info(f"{st['label']}: block {dist:.2f} m, bearing "
                                   f"{math.degrees(err):+.0f} deg, tilt s {st['s']:+.2f}, "
                                   f"pan {st['pan']:+.2f}")
        if st["settle"] >= self.servo_settle:
            self.get_logger().info(f"{st['label']}: in place, block {dist:.2f} m, "
                                   f"bearing {math.degrees(err):+.1f} deg")
            self._stop_servo(True)
            return
        cmd = Twist()
        cmd.linear.x, cmd.angular.z = float(v), float(w)
        self._cmd_vel_pub.publish(cmd)
        st["sweep_dir"] = None
        if fresh and not st["blind"]:  # tilt the camera toward the block's image position
            try:
                c = self._tf_buffer.lookup_transform(self.camera_frame, self.block_frame,
                                                     Time()).transform.translation
                if c.z > 0:
                    st["s"] = tilt_step(st["s"], math.atan2(c.y, c.z) - self.servo_image_angle,
                                        0.1, self.servo)
                    st["h_err"] = math.atan2(c.x, c.z) - self.servo_image_h_angle
                    st["pan"] = pan_step(st["pan"], st["h_err"], 0.1, self.servo)
                    self._track_pan_pub.publish(Float64(data=float(st["pan"])))  # before s:
                    self._track_pub.publish(Float64(data=float(st["s"])))  # s sends the goal
            except TransformException:
                pass

    def _servo_sweep(self, st):
        """One 0.1 s step of the pan search sweep: first toward the side the block was
        last seen on (h_err > 0: right of the target column, which a positive pan
        offset brings back), bouncing between the pan limits."""
        d = st.get("sweep_dir")
        if d is None:
            d = 1.0 if st.get("h_err", 0.0) >= 0.0 else -1.0
            self.get_logger().info(f"{st['label']}: block not in view; sweeping the arm pan")
        pan = st["pan"] + d * self.servo_search_rate * 0.1
        if pan >= self.servo.pan_max:
            pan, d = self.servo.pan_max, -1.0
        elif pan <= self.servo.pan_min:
            pan, d = self.servo.pan_min, 1.0
        st["pan"], st["sweep_dir"] = pan, d
        self._track_pan_pub.publish(Float64(data=float(pan)))  # before s: s sends the goal
        self._track_pub.publish(Float64(data=float(st["s"])))

    def _stop_servo(self, success):
        st, self._servo = self._servo, None
        if st is None:
            return
        st["timer"].cancel()
        self.destroy_timer(st["timer"])
        self._cmd_vel_pub.publish(Twist())
        if success and not st["blind"]:
            self._servo_estimate = st["filter"].value
        if not st["future"].done():
            st["future"].set_result(success)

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
        """Step: rotate the base in place by angle (rad) with /cmd_vel.

        angle may be a callable, evaluated when the step starts; it returns the
        angle, or None to fail the step.
        """
        if not self._use_nav:
            return (label, lambda: True, 1.0)

        def start():
            a = angle() if callable(angle) else angle
            if a is None:
                return False
            yaw = self._yaw()
            if yaw is None:
                self.get_logger().error(f"no TF {self.odom_frame} -> {self.robot_frame}")
                return False
            self._turn_target = wrap_angle(yaw + a)
            self._turn_future = Future()
            return self._turn_future
        worst = math.pi if callable(angle) else abs(angle)
        return (label, start, worst / max(self.turn_min_w, 1e-3) + 5.0)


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
        self._nav_generation += 1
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
            try:
                res = fut.result()
            except Exception as exc:
                self._fail(f"step '{label}' raised {exc!r}")
                return False
            if not self._ok(res):
                msg = getattr(res, "message", "")
                self._fail(f"step '{label}' failed{': ' + msg if msg else ''}")
                return False
            self._pending = None
        while self._steps:
            label, start, timeout = self._steps.popleft()
            try:
                res = start()
            except Exception as exc:
                self._fail(f"step '{label}' raised {exc!r}")
                return False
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
        if self._grip_monitor is not None and self._grip_tick():
            return
        if self._handoff is not None:
            self._handoff_tick()
        if self._run_steps() and self.state not in (S.IDLE, S.FAILED):
            after, self._after = self._after, None
            if after is not None:
                after()

    def _start(self):
        self._stop_grip_monitor()
        self._handoff = None
        self._grasp_attempts = 0
        self._grip_sample = None
        self._block_map = self._standoff_goal = self._home = None
        self._remeasured = False
        if not self._use_nav:  # arm_only: the block is already in front of the arm
            self._compute_arm_ik()
            return
        robot = self._standoff.robot_xy()
        if robot is None:
            self._fail("no robot pose in map: set 2D Pose Estimate in RViz (or initial_pose)")
            return
        pose = self._robot_map_pose("start")
        self._home = tuple(pose) if pose is not None else (robot[0], robot[1], 0.0)
        if self.drop_at_start:
            self.get_logger().info(f"drop-off = start pose ({self._home[0]:.2f}, "
                                   f"{self._home[1]:.2f}, yaw {self._home[2]:.2f})")
        self._search = deque(search_plan(self.search_base_turns, self._use_arm, self._use_nav))
        self._search_total = len(self._search)
        self._enter(S.PERCEIVE_OBJECT, [self._call("open"), self._call("search_pose")],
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
            limit = self._spread_limit(self._samples)
            center, spread = robust_center(self._samples, limit, self.perceive_min_inliers)
            if center is None:  # inconsistent: drop the oldest, try with the next sample
                self.get_logger().warn(f"block samples disagree ({spread * 100:.1f} cm > "
                                       f"{limit * 100:.0f} cm), sliding",
                                       throttle_duration_sec=1.0)
                self._samples.pop(0)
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
        if self.approach_mode == "direct" and self._use_arm and self._use_nav:
            # No staging drive: the far search estimate is only trusted for the
            # heading. Face the block from here and servo the whole way in.
            # (The goal is only the RViz marker.)
            self._standoff_goal = self._standoff.compute(self._block_map[:2])
            self._enter(S.NAV2_APPROACH, [
                self._spin_to_face_block(),  # 1. aim the arm side (bearing only)
                self._call("open"),          # the jaw mask assumes an open gripper
                self._call("track_start"),   # 2. tracking path checked, camera at s = 0
                self._servo_backup(start_s=self.servo_start_s),  # 3. tilt up, find, back in
                self._call("remember_target"),  # 4. fix from the last view (odom)
            ] + ([
                self._servo_backup("final backup", blind=True),  # 5. optional: the rest blind
            ] if self.servo_view_margin > 0 else []), after=self._compute_arm_ik)
            return
        # Staging pose: staging_distance out, FACING the block, so Nav2 never has to
        # manoeuvre or reverse near it. Spin + straight approach do the rest.
        goal = self._standoff.compute(self._block_map[:2],
                                      distance=max(self.staging_distance,
                                                   self._standoff.d_standoff),
                                      face_front=True)
        if goal is None:
            self._fail("no robot pose in map (localized?)")
            return
        self._standoff_goal = goal
        if self.approach_mode == "servo" and self._use_arm and self._use_nav:
            self._enter(S.NAV2_APPROACH, [
                self._call("tuck"),
                self._nav("staging", lambda: self._standoff_goal),  # 1. room to turn
                self._spin_to_face_block(),                          # 2. aim the arm side
                self._call("open"),          # the jaw mask assumes an open gripper
                self._call("track_start"),   # 3. camera on the block, path checked
                self._servo_backup(),          # 4. back in, watching, to d_standoff + margin
                self._call("remember_target"),  # 5. fix from the last view (odom)
            ] + ([
                self._servo_backup("final backup", blind=True),  # 6. optional: the rest blind
            ] if self.servo_view_margin > 0 else []), after=self._compute_arm_ik)
            return
        self._enter(S.NAV2_APPROACH, [
            self._call("tuck"),
            self._nav("staging", lambda: self._standoff_goal),  # 1. room to turn
            self._spin_to_face_block(),                          # 2. aim the arm side
            self._remeasure_block(tuple(self.remeasure_views)),  # 2b. look again, up close
            self._spin_to_face_block("re-aim", self.turn_tol),     # 2c. face the new estimate
            self._final_approach(),                              # 3. straight in
            # 4. Close the loop: one open-loop BackUp landed 0.1-0.2 m short (approach
            # view range error and/or wheel slip). Look again from close up, where the
            # estimate is best, re-aim and back up the remainder.
            self._remeasure_block(tuple(self.check_views), "check"),
            self._spin_to_face_block("re-aim 2", self.turn_tol),
            self._final_approach("final correction"),
        ], after=self._compute_arm_ik)

    def _stop_grip_monitor(self):
        self._grip_monitor = None
        self._verify_deadline = None
        self._verify_next = None
        return True  # usable as a synchronous step before intentional release

    def _compute_arm_ik(self):
        self._stop_grip_monitor()
        if self.verify_grasp and self._use_arm:
            self._grasp_attempts += 1
            self.get_logger().info(
                f"Grasp attempt {self._grasp_attempts}/{self.grasp_max_attempts}")
        # The arm planner requires new target TFs after the scan service returns.
        # No offsets: every attempt uses the new estimated center and Chase's IK.
        self._enter(S.COMPUTE_ARM_IK,
                    [self._call("open"), self._call("scan_pose"), self._call("compute_ik")],
                    after=self._execute_grasp)

    def _execute_grasp(self):
        if not self._use_arm:
            self._enter(S.EXECUTE_GRASP, [self._wait("pretend grasp", self.nav_only_dwell)],
                        after=self._deliver)
        elif not self.verify_grasp:
            # Explicit rollback option for supervised comparisons.
            self._enter(S.EXECUTE_GRASP,
                        [self._call("pregrasp"), self._call("grasp"), self._call("close"),
                         self._call("lift"), self._call("carry")], after=self._deliver)
        else:
            self._enter(S.EXECUTE_GRASP,
                        [self._call("pregrasp"), self._call("grasp"), self._call("close")],
                        after=self._begin_monitored_lift)

    def _begin_monitored_lift(self):
        # Only after the close service completes; never count the intentional
        # open gripper or its closing transient as evidence of success.
        self._grip_monitor = GripMonitor(
            self.gripper_empty_threshold, self.grasp_verify_duration,
            self.grasp_loss_duration, self.grasp_feedback_age,
            self.grasp_verify_samples, self.grasp_loss_samples,
            time.monotonic(), self.get_clock().now().nanoseconds)
        self._enter(S.EXECUTE_GRASP, [self._call("lift")], after=self._verify_after_lift)

    def _verify_after_lift(self):
        self._begin_grip_window(self._carry_verified, "after lift")

    def _carry_verified(self):
        # Held up off the floor for the drive back (tuck dragged the plush).
        self._enter(S.EXECUTE_GRASP, [self._call("carry")], after=self._verify_after_carry)

    def _verify_after_carry(self):
        # A second settled window prevents starting the base with a newly
        # slipping grasp that has not yet crossed the loss-duration threshold.
        self._begin_grip_window(self._deliver, "after carry")

    def _begin_grip_window(self, next_step, label):
        self._grip_monitor.reset_holding_window()
        self._verify_deadline = time.monotonic() + self.grasp_verify_timeout
        self._verify_next = next_step
        self._publish(f"EXECUTE_GRASP (verifying {label})")

    def _grip_tick(self):
        """Called at the existing 10 Hz mission tick, including in-flight moves.

        True means this tick was consumed by verification/recovery. During an
        active arm service, latch evidence but wait for the motion result;
        never start a competing arm action. A delivery goal is canceled on loss.
        """
        m = self._grip_monitor
        now = time.monotonic()
        fault = m.update(now, self.get_clock().now().nanoseconds, self._grip_sample)
        if fault is not None:
            if self._pending is not None:
                label, fut, _ = self._pending
                if label in self._srv:
                    if not fut.done():
                        return False  # original timeout handling remains active
                    try:
                        result = fut.result()
                    except Exception:
                        return False  # original step runner reports failure
                    if not self._ok(result):
                        return False  # hardware/planning fault takes precedence
                    self._pending = None  # successful motion reached a safe boundary
            if (self.state == S.EXECUTE_GRASP and m.confirmed_empty() and
                    self._grasp_attempts < self.grasp_max_attempts):
                self.get_logger().warn(
                    f"Confirmed missed/lost grasp ({m.reason}); reacquiring object")
                self._compute_arm_ik()  # base remains parked, fresh IK, no offset
            else:
                detail = ("grasp attempts exhausted" if self.state == S.EXECUTE_GRASP
                          and m.confirmed_empty() else "grasp lost or uncertain")
                self._fail(f"{detail}: {m.reason}")
            return True
        if self._verify_deadline is not None:
            if m.holding_ready():
                self.get_logger().info(f"Grasp angle verified: {m.last_q:.3f} rad")
                next_step = self._verify_next
                self._verify_deadline = None
                self._verify_next = None
                next_step()
            elif now >= self._verify_deadline:
                self._fail("grasp verification uncertain: no stable holding or empty evidence")
            return True
        return False

    def _deliver(self):
        at_start = self.drop_at_start and self._home is not None
        drop = self._home if at_start else tuple(self.drop_pose)
        steps = [self._nav("deliver", lambda: drop, close_enough=self.deliver_tolerance or None)]
        if self.deliver_mode == "handoff" and self._use_arm:
            steps.append(self._call("present"))
            if self._grip_monitor is not None:
                # From here on an empty gripper means a person took it, not a drop.
                steps.append(self._check("handoff", self._stop_grip_monitor))
            steps.append(self._wait_for_taker())
            self._enter(S.NAV2_DELIVER, steps, after=lambda: self._after_handoff(at_start))
            return
        steps.extend(self._place_steps())
        steps.extend(self._home_steps(at_start))
        self._enter(S.NAV2_DELIVER, steps, after=self._done)

    def _place_steps(self):
        steps = [self._call("place")]
        if self._grip_monitor is not None:
            steps.append(self._check("intentional release", self._stop_grip_monitor))
        steps.extend([self._call("open"), self._call("lift"), self._call("tuck")])
        return steps

    def _home_steps(self, at_start):
        if self.return_home and self._home is not None and not at_start:
            return [self._nav("home", lambda: self._home)]
        return []

    def _wait_for_taker(self):
        """Step: hold still until a person takes the block (HandoffMonitor), someone
        calls ~/release, or handoff_timeout_sec passes (then _after_handoff places it)."""
        def start():
            now = time.monotonic()
            self._handoff_timed_out = False
            fut = Future()
            mon = HandoffMonitor(self.gripper_empty_threshold, self.handoff_empty_sec,
                                 self.handoff_tug_rad, self.handoff_settle, now)
            self._handoff = (mon, fut, now + self.handoff_timeout)
            self.get_logger().info("Holding the block up: take it, or call ~/release")
            self._publish("NAV2_DELIVER (handoff: take it)")
            return fut
        return ("wait for pickup", start, self.handoff_timeout + 5.0)

    def _handoff_tick(self):
        mon, _, deadline = self._handoff
        now = time.monotonic()
        arm = [self._arm_q.get(n) for n in self.arm_joints]
        if mon.update(now, self._gripper_pos, None if None in arm else arm):
            self._finish_handoff(f"taken ({mon.reason})")
        elif now >= deadline:
            self._handoff_timed_out = True
            self._finish_handoff(f"nobody took it in {self.handoff_timeout:.0f} s")

    def _finish_handoff(self, reason):
        _, fut, _ = self._handoff
        self._handoff = None
        self.get_logger().info(f"Handoff: {reason}")
        if not fut.done():
            fut.set_result(True)

    def _after_handoff(self, at_start):
        if self._handoff_timed_out:
            self.get_logger().warn("Nobody took the block; placing it on the floor")
            steps = self._place_steps()
        else:
            steps = [self._call("open"), self._wait("let go", self.handoff_release_wait),
                     self._call("tuck")]
        steps.extend(self._home_steps(at_start))
        self._enter(S.NAV2_DELIVER, steps, after=self._done)

    def _done(self):
        self.get_logger().info("Task complete")
        self.state = S.IDLE
        self._publish("IDLE (done)")

    # --------------------------------------------------------------- services
    def _missing_nav2(self):
        """Nav2 actions this run needs whose servers aren't up (none in arm_only)."""
        if not self._use_nav:
            return []
        clients = [self._nav_ac, self._spin_ac]
        if self.approach_mode == "staged":
            clients.append(self._backup_ac if self._standoff.arm_on_back else self._drive_ac)
        return [c._action_name for c in clients if not c.server_is_ready()]

    def _on_set_params(self, params):
        """approach_mode can be changed between runs (ros2 param set, RViz menu)."""
        for prm in params:
            if prm.name != "approach_mode":
                continue
            if prm.value not in ("servo", "staged", "direct"):
                return SetParametersResult(
                    successful=False, reason="approach_mode must be servo, staged or direct")
            if self.state not in (S.IDLE, S.FAILED):
                return SetParametersResult(
                    successful=False, reason=f"not while running ({self.state.name})")
        for prm in params:
            if prm.name == "approach_mode" and prm.value != self.approach_mode:
                self.approach_mode = prm.value
                self.get_logger().info(f"approach_mode -> {self.approach_mode}")
        return SetParametersResult(successful=True)

    def _srv_start(self, _req, res):
        if self._blocked_arm_future is not None:
            if not self._blocked_arm_future.done():
                res.success, res.message = False, "previous arm service still active; inspect robot"
                return res
            self._blocked_arm_future = None
        if self.state not in (S.IDLE, S.FAILED):
            res.success, res.message = False, f"already running ({self.state.name})"
            return res
        missing = self._missing_nav2()
        if missing:
            res.success = False
            res.message = (f"Nav2 not ready ({', '.join(missing)} missing): check that Nav2 "
                           "came up (a leftover launch with the same node names stops it)")
            self.get_logger().error(f"not starting: {res.message}")
            self._publish("IDLE (Nav2 not ready)")
            return res
        self._start()
        res.success = self.state != S.IDLE
        res.message = "started" if res.success else "failed to start (see /state_machine/state)"
        return res

    def _srv_release(self, _req, res):
        if self._handoff is None:
            res.success, res.message = False, "not holding the block out for a handoff"
            return res
        self._finish_handoff("released by ~/release")
        res.success, res.message = True, "releasing"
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
        node._stop_servo(False)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
