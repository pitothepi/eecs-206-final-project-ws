"""Supervisory mission node: find -> approach -> pick -> deliver -> place.

Architecture (fixes the PDF draft's deadlocks):
  - ONE node. TF listener, Nav2 action client, arm service clients and the
    subscriptions all live on it, in a reentrant callback group.
  - A MultiThreadedExecutor spins the node; the mission itself runs as plain
    sequential code in a worker thread that blocks on Events. Nothing ever
    blocks inside an executor callback.
  - The mission starts only on /start_mission (std_srvs/Trigger) and can be
    stopped with /cancel_mission. Progress is published on /mission_state and
    drawn in RViz on /mission_markers.

Modes (param ``mode``), so the arm and robot teams can test separately:
  full      everything (default)
  arm_only  no driving: scan -> pick -> place -> tuck. Block located in the arm
            base frame (bench/table test; no map or TurtleBot needed)
  nav_only  no arm: park next to the block (vision or ``fake_block_xy``) ->
            drop-off spot -> home

States:
  IDLE -> LOCALIZE -> SCAN -> [SEARCH] -> PLAN_STANDOFF -> TUCK -> NAV_APPROACH
  -> SCAN_FINE -> PREGRASP -> GRASP -> CLOSE -> LIFT -> VERIFY_GRASP -> TUCK
  -> NAV_DELIVER -> PLACE -> RELEASE -> TUCK -> NAV_HOME -> DONE
  (any failure -> FAILED)
"""

import math
import threading
import time
from enum import Enum
from typing import Optional

import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from mobile_manipulation.arm_client import ArmClient, ArmError
from mobile_manipulation.block_locator import BlockLocator
from mobile_manipulation.geometry import (
    grasp_targets,
    is_reachable,
    quat_to_yaw,
    solve_standoff,
    top_down_quat,
    wrap_angle,
    yaw_to_quat,
)
from mobile_manipulation.nav_client import NavClient

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
MODES = ("full", "arm_only", "nav_only")


class State(Enum):
    IDLE = 0
    LOCALIZE = 1
    SCAN = 2
    SEARCH = 3
    PLAN_STANDOFF = 4
    TUCK = 5
    NAV_APPROACH = 6
    SCAN_FINE = 7
    PREGRASP = 8
    GRASP = 9
    CLOSE = 10
    LIFT = 11
    VERIFY_GRASP = 12
    NAV_DELIVER = 13
    PLACE = 14
    RELEASE = 15
    NAV_HOME = 16
    DONE = 17
    FAILED = 18


class MissionAbort(RuntimeError):
    pass


class MissionNode(Node):
    def __init__(self):
        super().__init__("mission_node")
        self._declare_params()
        p = self._p

        self.mode = str(p("mode")).strip().lower()
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got '{self.mode}'")
        self._use_arm = self.mode != "nav_only"
        self._use_nav = self.mode != "arm_only"

        self._cb = ReentrantCallbackGroup()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.arm = ArmClient(self, self._cb, base_frame=p("arm_base_frame"),
                             call_timeout_sec=p("arm_call_timeout_sec"),
                             default_duration=p("arm_move_duration_sec"),
                             gripper_duration=p("gripper_duration_sec"))
        self.nav = NavClient(self, self._cb)
        self.locator = BlockLocator(self, self.tf_buffer, block_frame=p("block_frame"),
                                    max_age_sec=p("block_max_age_sec"))

        best_effort = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT,
                                 history=HistoryPolicy.KEEP_LAST, depth=1)
        self._gripper_pos: Optional[float] = None
        self.create_subscription(JointState, p("joint_states_topic"), self._on_joints,
                                 best_effort, callback_group=self._cb)

        # Nav2 AMCL publishes /amcl_pose latched (transient local).
        latched = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             history=HistoryPolicy.KEEP_LAST, depth=1)
        self._amcl_std: Optional[float] = None
        self.create_subscription(PoseWithCovarianceStamped, "amcl_pose", self._on_amcl,
                                 latched, callback_group=self._cb)
        self._initial_pose_pub = self.create_publisher(
            PoseWithCovarianceStamped, "initialpose", 10)

        self._state = State.IDLE
        self._state_pub = self.create_publisher(String, "mission_state", 10)
        self._marker_pub = self.create_publisher(MarkerArray, "mission_markers", 10)
        self._block_marker = None     # (frame, xyz)
        self._standoff_marker = None  # (x, y, yaw) in map
        self.create_timer(1.0, self._publish_state, callback_group=self._cb)

        self._worker: Optional[threading.Thread] = None
        self._cancel = threading.Event()
        self.create_service(Trigger, "start_mission", self._on_start, callback_group=self._cb)
        self.create_service(Trigger, "cancel_mission", self._on_cancel, callback_group=self._cb)

        self.get_logger().info(
            f"mission_node ready (mode={self.mode}). Call /start_mission to begin.")

    # ------------------------------------------------------------------ params
    def _declare_params(self):
        defaults = {
            "mode": "full",
            # frames / topics
            "map_frame": "map",
            "base_frame": "base_footprint",
            "arm_base_frame": "follower/base_link",
            "block_frame": "block",
            "joint_states_topic": "/follower/joint_states",
            # localization
            "require_localization": True,
            "max_localization_std": 0.25,
            "set_initial_pose": False,
            "initial_pose": [0.0, 0.0, 0.0],  # x, y, yaw in map
            # standoff: where the block should sit in base_footprint when parked
            "p_des": [0.30, 0.0],
            # arm reach annulus in arm base frame (meters) and pan limit (rad)
            "reach_r_min": 0.10,
            "reach_r_max": 0.30,
            "reach_max_abs_pan": 1.2,
            # joint presets, order = ARM_JOINTS
            "scan_joints": [0.0, -1.0, 0.6, 1.2, 0.0],
            "tuck_joints": [0.0, -1.57, 1.57, 0.75, 0.0],
            "search_pan_offsets": [-0.6, 0.6],
            "search_base_turns": 5,
            "search_turn_rad": 1.05,
            # arm speed (safety): minimum duration of every move
            "arm_move_duration_sec": 3.0,
            "gripper_duration_sec": 1.0,
            # grasp
            "grasp_base_rotvec": [0.0, math.pi, 0.0],
            "pregrasp_height": 0.08,
            "grasp_z_offset": 0.0,
            "min_floor_clearance": 0.01,
            "gripper_open": 1.2,
            # Command (nearly) fully closed: with a block the jaw stalls on it at a
            # larger value; without one it reaches ~gripper_closed => "missed".
            "gripper_closed": -0.75,
            "gripper_empty_threshold": -0.6,
            "grasp_attempts": 2,
            # place (in arm base frame; z is height of fingertips above floor)
            "place_xy": [0.22, 0.0],
            "place_z_above_floor": 0.02,
            # arm_only bench test: floor height in the arm base frame when there
            # is no base_footprint TF (table surface = arm base plane -> 0.0)
            "bench_floor_z": 0.0,
            # navigation
            "drop_pose": [1.0, 0.0, 0.0],  # x, y, yaw in map
            "approach_attempts": 3,
            "return_home": True,
            "nav_timeout_sec": 120.0,
            # nav_only: fixed block position instead of vision
            "use_fake_block": False,
            "fake_block_xy": [1.0, 0.0],
            "nav_only_dwell_sec": 3.0,
            # perception
            "block_max_age_sec": 1.0,
            "locate_duration_sec": 1.5,
            "locate_max_spread": 0.02,
            "settle_sec": 1.0,
            "arm_call_timeout_sec": 30.0,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)

    def _p(self, name):
        return self.get_parameter(name).value

    def _joints(self, name):
        values = list(self._p(name))
        if len(values) != len(ARM_JOINTS):
            raise MissionAbort(f"param {name} needs {len(ARM_JOINTS)} values")
        return dict(zip(ARM_JOINTS, values))

    # --------------------------------------------------------------- callbacks
    def _on_joints(self, msg: JointState):
        if "gripper" in msg.name:
            self._gripper_pos = float(msg.position[msg.name.index("gripper")])

    def _on_amcl(self, msg: PoseWithCovarianceStamped):
        c = msg.pose.covariance
        self._amcl_std = math.sqrt(max(c[0], c[7], 0.0))

    def _publish_state(self):
        self._state_pub.publish(String(data=self._state.name))

    def _set_state(self, s: State):
        self._state = s
        self.get_logger().info(f"=== {s.name} ===")
        self._publish_state()
        self._publish_markers()

    def _on_start(self, _req, res):
        if self._worker is not None and self._worker.is_alive():
            res.success, res.message = False, f"Mission already running ({self._state.name})"
            return res
        self._cancel.clear()
        self._block_marker = self._standoff_marker = None
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()
        res.success, res.message = True, f"Mission started (mode={self.mode})"
        return res

    def _on_cancel(self, _req, res):
        self._cancel.set()
        self.nav.cancel()
        res.success, res.message = True, "Cancel requested (arm stops after current move)"
        return res

    # ----------------------------------------------------------------- markers
    def _marker(self, mid, mtype, frame):
        m = Marker()
        m.header.frame_id = frame
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = "mission"
        m.id = mid
        m.type = mtype
        m.action = Marker.ADD
        m.pose.orientation.w = 1.0
        return m

    def _publish_markers(self):
        arr = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)

        if self._block_marker is not None:
            frame, xyz = self._block_marker
            m = self._marker(0, Marker.CUBE, frame)
            m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in xyz)
            m.scale.x = m.scale.y = m.scale.z = 0.04
            m.color.g, m.color.a = 1.0, 0.9
            arr.markers.append(m)

        if self._standoff_marker is not None:
            x, y, yaw = self._standoff_marker
            m = self._marker(1, Marker.ARROW, self._p("map_frame"))
            m.pose.position.x, m.pose.position.y = float(x), float(y)
            (m.pose.orientation.x, m.pose.orientation.y,
             m.pose.orientation.z, m.pose.orientation.w) = yaw_to_quat(yaw)
            m.scale.x, m.scale.y, m.scale.z = 0.3, 0.05, 0.05
            m.color.b, m.color.r, m.color.a = 1.0, 0.2, 0.9
            arr.markers.append(m)

        text_frame = self._p("base_frame") if self._use_nav else self._p("arm_base_frame")
        m = self._marker(2, Marker.TEXT_VIEW_FACING, text_frame)
        m.pose.position.z = 0.5
        m.scale.z = 0.08
        m.color.r = m.color.g = m.color.b = m.color.a = 1.0
        m.text = f"{self.mode}: {self._state.name}"
        arr.markers.append(m)
        self._marker_pub.publish(arr)

    # ----------------------------------------------------------------- helpers
    def _check_cancel(self):
        if self._cancel.is_set():
            raise MissionAbort("canceled by /cancel_mission")

    def _settle(self):
        time.sleep(float(self._p("settle_sec")))

    def _robot_pose(self):
        try:
            tf = self.tf_buffer.lookup_transform(
                self._p("map_frame"), self._p("base_frame"), Time(),
                timeout=Duration(seconds=2.0))
        except TransformException as e:
            raise MissionAbort(f"no robot pose in map: {e}")
        t, q = tf.transform.translation, tf.transform.rotation
        return t.x, t.y, quat_to_yaw(q.x, q.y, q.z, q.w)

    def _nav(self, x, y, yaw, label):
        self._check_cancel()
        if not self.nav.go(x, y, yaw, frame=self._p("map_frame"),
                           timeout_sec=float(self._p("nav_timeout_sec")), label=label):
            raise MissionAbort(f"{label} failed")

    def _locate(self, frame):
        self._settle()
        block = self.locator.locate(frame, duration_sec=float(self._p("locate_duration_sec")),
                                    max_spread=float(self._p("locate_max_spread")))
        if block is not None:
            self._block_marker = (frame, block)
            self._publish_markers()
        return block

    def _arm_joints(self, name, label):
        """Move to a joint preset (no-op without an arm)."""
        if self._use_arm:
            self.arm.go_to_joints(self._joints(name), label=label)

    def _tuck(self):
        if not self._use_arm:
            return
        self._set_state(State.TUCK)
        self.arm.go_to_joints(self._joints("tuck_joints"), label="tuck")

    # ------------------------------------------------------------ localization
    def _localize(self):
        self._set_state(State.LOCALIZE)
        if self._p("set_initial_pose"):
            x, y, yaw = (float(v) for v in self._p("initial_pose"))
            msg = PoseWithCovarianceStamped()
            msg.header.frame_id = self._p("map_frame")
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.pose.pose.position.x, msg.pose.pose.position.y = x, y
            (msg.pose.pose.orientation.x, msg.pose.pose.orientation.y,
             msg.pose.pose.orientation.z, msg.pose.pose.orientation.w) = yaw_to_quat(yaw)
            cov = [0.0] * 36
            cov[0] = cov[7] = 0.25
            cov[35] = 0.07
            msg.pose.covariance = cov
            self._initial_pose_pub.publish(msg)
            self.get_logger().info(f"Published initial pose ({x:.2f}, {y:.2f}, {yaw:.2f})")
            time.sleep(2.0)

        if not self._p("require_localization"):
            return
        t0 = time.monotonic()
        while self._amcl_std is None and time.monotonic() - t0 < 3.0:
            time.sleep(0.1)
        if self._amcl_std is None:
            raise MissionAbort("robot not localized: no /amcl_pose. "
                               "Set '2D Pose Estimate' in RViz (or set_initial_pose).")
        max_std = float(self._p("max_localization_std"))
        if self._amcl_std > max_std:
            raise MissionAbort(
                f"robot not localized: AMCL std {self._amcl_std:.2f} m > {max_std:.2f} m. "
                "Set '2D Pose Estimate' in RViz, or drive a little so AMCL converges.")
        self.get_logger().info(f"Localized (AMCL std {self._amcl_std:.2f} m)")

    # ------------------------------------------------------------------ phases
    def _scan_with_pan_sweep(self, frame):
        """Look at the scan pose, then the pan offsets. Returns block xyz or None."""
        scan = self._joints("scan_joints")
        self.arm.go_to_joints(scan, label="scan pose")
        block = self._locate(frame)
        if block is not None:
            return block
        for off in self._p("search_pan_offsets"):
            self._check_cancel()
            j = dict(scan)
            j["shoulder_pan"] = scan["shoulder_pan"] + float(off)
            self.arm.go_to_joints(j, label=f"search pan {off:+.2f}")
            block = self._locate(frame)
            if block is not None:
                return block
        return None

    def _find_block_in_map(self):
        """SCAN + SEARCH: block xyz in map (fake, or camera with pan sweep + base turns)."""
        self._set_state(State.SCAN)
        if self._p("use_fake_block"):
            fx, fy = (float(v) for v in self._p("fake_block_xy"))
            block = [fx, fy, 0.0]
            self._block_marker = (self._p("map_frame"), block)
            self.get_logger().info(f"Using fake block at ({fx:.2f}, {fy:.2f})")
            return block

        if not self._use_arm:
            # Camera is on the arm; without arm control just look from the current pose.
            block = self._locate(self._p("map_frame"))
            if block is None:
                raise MissionAbort("block not visible (nav_only: set use_fake_block)")
            return block

        block = self._scan_with_pan_sweep(self._p("map_frame"))
        if block is not None:
            return block

        self._set_state(State.SEARCH)
        for turn in range(1, int(self._p("search_base_turns")) + 1):
            x, y, yaw = self._robot_pose()
            self._tuck()
            self._set_state(State.SEARCH)
            self._nav(x, y, wrap_angle(yaw + float(self._p("search_turn_rad"))),
                      label=f"search turn {turn}")
            block = self._scan_with_pan_sweep(self._p("map_frame"))
            if block is not None:
                return block
        raise MissionAbort("block not found")

    def _approach(self, block_map):
        """PLAN_STANDOFF/NAV_APPROACH/SCAN_FINE until block is in reach.

        Returns the block in the arm frame, or None when there is no arm (nav_only).
        """
        arm_frame = self._p("arm_base_frame")
        for attempt in range(1, int(self._p("approach_attempts")) + 1):
            self._set_state(State.PLAN_STANDOFF)
            rx, ry, _ = self._robot_pose()
            sx, sy, syaw = solve_standoff(block_map[:2], (rx, ry), self._p("p_des"))
            self._standoff_marker = (sx, sy, syaw)
            self.get_logger().info(f"Standoff #{attempt}: ({sx:.2f}, {sy:.2f}, yaw {syaw:.2f})")

            self._tuck()
            self._set_state(State.NAV_APPROACH)
            self._nav(sx, sy, syaw, label=f"approach #{attempt}")
            if not self._use_arm:
                return None

            self._set_state(State.SCAN_FINE)
            self.arm.go_to_joints(self._joints("scan_joints"), label="scan pose")
            block_arm = self._locate(arm_frame)
            if block_arm is not None and is_reachable(
                    block_arm[:2], self._p("reach_r_min"), self._p("reach_r_max"),
                    self._p("reach_max_abs_pan")):
                return block_arm

            # Refresh the map estimate (closer view is more accurate) and retry.
            refreshed = self._locate(self._p("map_frame"))
            if refreshed is not None:
                block_map = refreshed
            self.get_logger().warn(
                f"Block not reachable after approach #{attempt}: "
                f"{None if block_arm is None else block_arm.round(3).tolist()}")
        raise MissionAbort("could not park within arm reach")

    def _floor_z_in_arm(self):
        origin = self.locator.frame_origin_in(
            self._p("arm_base_frame"), self._p("base_frame"),
            timeout_sec=0.5 if self.mode == "arm_only" else 2.0)
        if origin is not None:
            return float(origin[2])
        if self.mode == "arm_only":
            z = float(self._p("bench_floor_z"))
            self.get_logger().info(f"No base_footprint TF (bench test): floor z = {z:.3f}")
            return z
        raise MissionAbort("no TF between arm base and base_footprint (mount TF missing?)")

    def _pick(self, block_arm):
        floor_z = self._floor_z_in_arm()
        for _attempt in range(int(self._p("grasp_attempts"))):
            self._check_cancel()
            pre, grasp, quat = grasp_targets(
                block_arm, floor_z, self._p("pregrasp_height"), self._p("grasp_z_offset"),
                self._p("min_floor_clearance"), self._p("grasp_base_rotvec"))

            self._set_state(State.PREGRASP)
            self.arm.set_gripper(self._p("gripper_open"), label="open")
            self.arm.go_to_pose(pre, quat, label="pregrasp")

            self._set_state(State.GRASP)
            self.arm.go_to_pose(grasp, quat, strategy="cartesian", label="descend")

            self._set_state(State.CLOSE)
            self.arm.set_gripper(self._p("gripper_closed"), label="close")
            time.sleep(0.5)

            self._set_state(State.LIFT)
            self.arm.go_to_pose(pre, quat, strategy="cartesian", label="lift")

            self._set_state(State.VERIFY_GRASP)
            time.sleep(0.3)
            g = self._gripper_pos
            if g is None:
                self.get_logger().warn("No gripper feedback; assuming grasp succeeded")
                return
            if g > float(self._p("gripper_empty_threshold")):
                self.get_logger().info(f"Grasp OK (gripper at {g:.2f})")
                return
            self.get_logger().warn(f"Grasp missed (gripper closed to {g:.2f}); re-scanning")
            self.arm.set_gripper(self._p("gripper_open"), label="open")
            self.arm.go_to_joints(self._joints("scan_joints"), label="scan pose")
            new = self._locate(self._p("arm_base_frame"))
            if new is not None:
                block_arm = new
        raise MissionAbort("grasp failed")

    def _place(self):
        floor_z = self._floor_z_in_arm()
        px, py = (float(v) for v in self._p("place_xy"))
        z = floor_z + float(self._p("place_z_above_floor"))
        quat = top_down_quat((px, py), self._p("grasp_base_rotvec"))
        above = (px, py, z + float(self._p("pregrasp_height")))

        self._set_state(State.PLACE)
        self.arm.go_to_pose(above, quat, label="above place")
        self.arm.go_to_pose((px, py, z), quat, strategy="cartesian", label="lower")
        self._set_state(State.RELEASE)
        self.arm.set_gripper(self._p("gripper_open"), label="release")
        self.arm.go_to_pose(above, quat, strategy="cartesian", label="retreat")

    # -------------------------------------------------------------------- main
    def _wait_for_servers(self):
        if self._use_arm and not self.arm.wait_ready(5.0):
            raise MissionAbort("arm services (/go_to_pose, /go_to_joints) unavailable")
        if self._use_nav and not self.nav.wait_ready(5.0):
            raise MissionAbort("Nav2 navigate_to_pose unavailable")

    def _run_arm_only(self):
        self._set_state(State.SCAN)
        block_arm = self._scan_with_pan_sweep(self._p("arm_base_frame"))
        if block_arm is None:
            raise MissionAbort("block not found from the scan poses")
        if not is_reachable(block_arm[:2], self._p("reach_r_min"), self._p("reach_r_max"),
                            self._p("reach_max_abs_pan")):
            raise MissionAbort(f"block out of reach: {block_arm.round(3).tolist()}")
        self._pick(block_arm)
        self._place()
        self._tuck()

    def _run_with_nav(self):
        self._localize()
        home = self._robot_pose()

        block_map = self._find_block_in_map()
        block_arm = self._approach(block_map)
        if self._use_arm:
            self._pick(block_arm)
            self._tuck()
        else:
            self.get_logger().info(
                f"nav_only: parked next to block, waiting {self._p('nav_only_dwell_sec')}s")
            time.sleep(float(self._p("nav_only_dwell_sec")))

        self._set_state(State.NAV_DELIVER)
        dx, dy, dyaw = (float(v) for v in self._p("drop_pose"))
        self._nav(dx, dy, dyaw, label="deliver")
        if self._use_arm:
            self._place()
            self._tuck()

        if self._p("return_home"):
            self._set_state(State.NAV_HOME)
            self._nav(*home, label="home")

    def _run(self):
        t0 = time.monotonic()
        try:
            self._wait_for_servers()
            if self.mode == "arm_only":
                self._run_arm_only()
            else:
                self._run_with_nav()
            self._set_state(State.DONE)
            self.get_logger().info(f"Mission complete in {time.monotonic() - t0:.1f}s")
        except (MissionAbort, ArmError) as e:
            self.get_logger().error(f"Mission failed in {self._state.name}: {e}")
            self._set_state(State.FAILED)
            self._safe_stop()
        except Exception as e:  # noqa: BLE001 - never leave the robot mid-motion silently
            self.get_logger().error(f"Unexpected error in {self._state.name}: {e!r}")
            self._set_state(State.FAILED)
            self._safe_stop()

    def _safe_stop(self):
        if self._use_nav:
            self.nav.cancel()
        if self._use_arm:
            try:
                self.arm.go_to_joints(self._joints("tuck_joints"), label="safe tuck")
            except Exception as e:  # noqa: BLE001
                self.get_logger().error(f"Safe tuck failed: {e}")


def main(args=None):
    rclpy.init(args=args)
    node = MissionNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node._cancel.set()
        node.nav.cancel()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
