"""SO-101 arm IK & workspace-clearance controller (MoveIt /compute_ik + FollowJointTrajectory).

Same pattern as the lab 5 UR7e planner (planning/ik.py + main.py), with the
SO-101's real names:

  lab 5 (UR7e)                                    SO-101 (this repo)
  group ur_manipulator                            manipulator              (so101_arm.srdf)
  IK link wrist_3_link + GRIPPER_LENGTH 0.14      gripper_frame_link (fingertips) + 0.0
  /scaled_joint_trajectory_controller/...         /follower/arm_trajectory_controller/follow_joint_trajectory
  /toggle_gripper (provided elsewhere)            provided HERE, plus /open_gripper and /close_gripper,
                                                  driving /follower/gripper_controller/gripper_cmd

Heights of the IK link (geometry.wrist_z_targets):
    z_pregrasp = z_object + gripper_length + pre_grasp_clearance   (0.10 m)
    z_grasp    = z_object + gripper_length + table_clearance
and z_grasp is never lower than floor + gripper_length + min_floor_clearance,
so the wrist can't be driven into the floor/table by a bad detection.

gripper_length is 0.0 by default because the SRDF tip gripper_frame_link is
already at the fingertips (adding the length again would put the fingers above
the object). The target is a tennis-ball-sized ball (6.5 cm): z_object is its
CENTER (3.25 cm up), so table_clearance defaults to -0.01 to put the fingertips
just below the equator and close the jaws on the widest part. Tune on the arm.

Requires the team's existing MoveIt bringup:
    bench:     ros2 launch so101_bringup follower_moveit_demo.launch.py use_cameras:=true
    TurtleBot: robot_bringup.launch.py (Pi) + mission.launch.py (laptop, runs move_group)
    + something publishing TF ``block`` (block_pose_node or vision_pose_node)

Services (all std_srvs/Trigger):
    ~/compute_ik       locate block in arm_base_frame, solve IK for pre-grasp & grasp
    ~/move_to_pregrasp ~/move_to_grasp ~/lift ~/place ~/scan_pose ~/scan_left ~/scan_right ~/tuck
    /open_gripper /close_gripper /toggle_gripper
"""

import math
import threading
import time
from typing import Dict, List, Optional

import rclpy
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration as DurationMsg
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.msg import MoveItErrorCodes
from moveit_msgs.srv import GetCartesianPath, GetPositionIK
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener, TransformException
from trajectory_msgs.msg import JointTrajectoryPoint

from mobile_manipulation.block_locator import BlockLocator
from mobile_manipulation.geometry import top_down_quat, wrist_z_targets
from mobile_manipulation.grasp_reliability import validate_trajectory

# parallel_gripper_action_controller uses control_msgs/action/ParallelGripperCommand.
# Fall back to the classic GripperCommand if this control_msgs build lacks it.
try:
    from control_msgs.action import ParallelGripperCommand as _GripperAction
    _PARALLEL = True
except ImportError:  # pragma: no cover
    from control_msgs.action import GripperCommand as _GripperAction
    _PARALLEL = False


def _duration(sec: float) -> DurationMsg:
    sec = max(0.0, float(sec))
    return DurationMsg(sec=int(sec), nanosec=int((sec % 1.0) * 1e9))


class So101ArmPlanner(Node):
    def __init__(self):
        super().__init__("so101_arm_planner")
        p = self.declare_parameter
        self.group = p("group_name", "manipulator").value
        self.ik_link = p("ik_link", "gripper_frame_link").value
        # TF name of the arm base: "base_link" on the bench (follower_moveit_demo,
        # no prefix), "follower/base_link" on the TurtleBot (robot_bringup adds the
        # prefix so it doesn't clash with the TB3 base_link).
        self.arm_base_frame = p("arm_base_frame", "base_link").value
        # Frame of the IK request. MoveIt's model is never prefixed, so this stays
        # "base_link"; targets are computed in arm_base_frame, which is the same frame.
        self.ik_frame = p("ik_frame", "base_link").value
        self.block_frame = p("block_frame", "block").value
        self.floor_frame = p("floor_frame", "").value  # "" -> use bench_floor_z
        self.bench_floor_z = float(p("bench_floor_z", 0.0).value)
        self.joint_names: List[str] = list(p("arm_joints", [
            "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]).value)
        self.gripper_joint = p("gripper_joint", "gripper").value

        self.gripper_length = float(p("gripper_length", 0.0).value)
        self.pre_grasp_clearance = float(p("pre_grasp_clearance", 0.10).value)
        self.table_clearance = float(p("table_clearance", -0.01).value)
        self.min_floor_clearance = float(p("min_floor_clearance", 0.01).value)
        self.grasp_base_rotvec = list(p("grasp_base_rotvec", [0.0, math.pi, 0.0]).value)
        self.place_xy = list(p("place_xy", [0.22, 0.0]).value)
        self.block_height = float(p("block_height", 0.065).value)  # ball diameter
        self.place_clearance = float(p("place_clearance", 0.01).value)
        self.tuck_joints = list(p("tuck_joints", [0.0, -1.57, 1.57, 0.75, 0.0]).value)
        # Camera looks down at the floor past the gripper (TUNE).
        self.scan_joints = list(p("scan_joints", [0.0, -1.0, 0.6, 1.2, 0.0]).value)
        # Search: look left/right by panning the scan pose (shoulder_pan = joint 0).
        self.search_pan_offset = float(p("search_pan_offset", 0.6).value)

        self.gripper_open = float(p("gripper_open", 1.5).value)
        self.gripper_closed = float(p("gripper_closed", -0.75).value)
        self.gripper_max_effort = float(p("gripper_max_effort", 0.0).value)
        self.move_duration = float(p("move_duration_sec", 3.0).value)
        self.ik_timeout = float(p("ik_timeout_sec", 1.0).value)
        self.avoid_collisions = bool(p("avoid_collisions", True).value)
        self.call_timeout = float(p("call_timeout_sec", 20.0).value)
        self.use_cartesian_grasp = bool(p("use_cartesian_grasp", True).value)
        self.cartesian_step = float(p("cartesian_step_m", 0.01).value)
        self.cartesian_jump = float(p("cartesian_max_joint_step_rad", 0.35).value)
        self.cartesian_scale = float(p("cartesian_velocity_scale", 0.15).value)
        self.cartesian_accel = float(p("cartesian_acceleration_scale", 0.15).value)
        self.cartesian_max_duration = float(p("cartesian_max_duration_sec", 20.0).value)
        self.cartesian_start_tol = float(p("cartesian_start_tolerance_rad", 0.05).value)
        if (not 0 < self.cartesian_step <= 0.02 or not 0 < self.cartesian_jump <= 0.5 or
                not 0 < self.cartesian_scale <= 1 or not 0 < self.cartesian_accel <= 1 or
                not 0 < self.cartesian_max_duration <= 30 or not 0 < self.cartesian_start_tol <= 0.1):
            raise ValueError("invalid Cartesian path parameters")

        cb = ReentrantCallbackGroup()
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)
        self._locator = BlockLocator(self, self._tf_buffer, self.block_frame,
                                     float(p("block_max_age_sec", 1.0).value))

        self._ik_cli = self.create_client(GetPositionIK, p("ik_service", "/compute_ik").value,
                                          callback_group=cb)
        self._cart_cli = self.create_client(GetCartesianPath,
                                           p("cartesian_service", "/compute_cartesian_path").value,
                                           callback_group=cb)
        self._traj_ac = ActionClient(self, FollowJointTrajectory, p(
            "trajectory_action", "/follower/arm_trajectory_controller/follow_joint_trajectory").value,
            callback_group=cb)
        self._grip_ac = ActionClient(self, _GripperAction, p(
            "gripper_action", "/follower/gripper_controller/gripper_cmd").value,
            callback_group=cb)

        self._js_lock = threading.Lock()
        self._joints: Dict[str, float] = {}
        self.create_subscription(JointState, p("joint_states_topic", "/follower/joint_states").value,
                                 self._on_js, qos_profile_sensor_data, callback_group=cb)

        # Only one arm motion at a time.
        self._busy = threading.Lock()
        self._pregrasp: Optional[List[float]] = None
        self._grasp: Optional[List[float]] = None
        self._pregrasp_target = self._grasp_target = None
        self._place_pre = self._place_target = self._place_pre_target = None
        self._js_received = None
        self._js_stamp_ns = None

        srv = lambda name, fn: self.create_service(Trigger, name, self._guarded(fn), callback_group=cb)
        srv("~/compute_ik", self._compute_grasp_ik)
        srv("~/move_to_pregrasp", lambda: self._move_stored(self._pregrasp, "pre-grasp"))
        srv("~/move_to_grasp", self._descend_grasp)
        srv("~/lift", self._lift_grasp)
        srv("~/place", self._place)
        srv("~/retract_place", self._retract_place)
        srv("~/scan_pose", lambda: self._result(self.execute(self.scan_joints), "scan pose"))
        srv("~/scan_left", lambda: self._result(self.execute(self._panned_scan(+1)), "scan left"))
        srv("~/scan_right", lambda: self._result(self.execute(self._panned_scan(-1)), "scan right"))
        srv("~/tuck", lambda: self._result(self.execute(self.tuck_joints), "tucked"))
        srv("/open_gripper", lambda: self._result(self.set_gripper(self.gripper_open), "opened"))
        srv("/close_gripper", lambda: self._result(self.set_gripper(self.gripper_closed), "closed"))
        srv("/toggle_gripper", self._toggle_gripper)
        self.get_logger().info(
            f"so101_arm_planner ready (group {self.group}, IK link {self.ik_link}, "
            f"base {self.arm_base_frame}, gripper action {'Parallel' if _PARALLEL else ''}GripperCommand)")

    # ------------------------------------------------------------------ utils
    def _on_js(self, msg: JointState):
        with self._js_lock:
            self._joints.update(zip(msg.name, msg.position))
            required = self.joint_names + [self.gripper_joint]
            if len(msg.name) == len(msg.position) and all(n in msg.name for n in required):
                self._js_received = time.monotonic()
                self._js_stamp_ns = Time.from_msg(msg.header.stamp).nanoseconds

    def _joint_state(self) -> JointState:
        with self._js_lock:
            js = JointState(name=list(self._joints), position=list(self._joints.values()))
        return js

    def _wait(self, future, timeout: float):
        done = threading.Event()
        future.add_done_callback(lambda _f: done.set())
        if not done.wait(timeout):
            return None
        return future.result()

    def _guarded(self, fn):
        """Wrap fn() -> (ok, message) as a Trigger callback; reject if busy."""
        def cb(_req, res):
            if not self._busy.acquire(blocking=False):
                res.success, res.message = False, "arm busy"
                return res
            try:
                res.success, res.message = fn()
            except Exception as e:  # keep the service alive on bugs
                self.get_logger().error(f"{e!r}")
                res.success, res.message = False, repr(e)
            finally:
                self._busy.release()
            return res
        return cb

    @staticmethod
    def _result(ok: bool, msg: str):
        return ok, (msg if ok else f"failed: {msg}")

    # -------------------------------------------------------------------- IK
    def compute_ik(self, xyz, quat, seed: Optional[List[float]] = None) -> Optional[List[float]]:
        """IK for ik_link at xyz/quat (arm_base_frame). Returns arm joint values or None."""
        if not self._ik_cli.wait_for_service(timeout_sec=5.0):
            self.get_logger().error("/compute_ik unavailable (is move_group running?)")
            return None
        req = GetPositionIK.Request()
        r = req.ik_request
        r.group_name = self.group
        r.ik_link_name = self.ik_link
        r.avoid_collisions = self.avoid_collisions
        r.timeout = _duration(self.ik_timeout)
        r.robot_state.joint_state = self._joint_state()
        if seed is not None:  # seed the arm joints (e.g. grasp from pre-grasp solution)
            js = r.robot_state.joint_state
            for name, val in zip(self.joint_names, seed):
                if name in js.name:
                    js.position[js.name.index(name)] = val
                else:
                    js.name.append(name)
                    js.position.append(val)
        ps = PoseStamped()
        ps.header.frame_id = self.ik_frame
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = (float(v) for v in xyz)
        (ps.pose.orientation.x, ps.pose.orientation.y,
         ps.pose.orientation.z, ps.pose.orientation.w) = (float(v) for v in quat)
        r.pose_stamped = ps

        res = self._wait(self._ik_cli.call_async(req), self.call_timeout)
        if res is None:
            self.get_logger().error("/compute_ik timed out")
            return None
        if res.error_code.val != MoveItErrorCodes.SUCCESS:
            self.get_logger().error(
                f"IK failed (code {res.error_code.val}) for ({xyz[0]:.3f}, {xyz[1]:.3f}, "
                f"{xyz[2]:.3f}): unreachable, or orientation impossible for the 5-DOF arm")
            return None
        sol = dict(zip(res.solution.joint_state.name, res.solution.joint_state.position))
        try:
            return [float(sol[n]) for n in self.joint_names]
        except KeyError as e:
            self.get_logger().error(f"IK solution missing joint {e}")
            return None

    def _floor_z(self) -> float:
        if self.floor_frame:
            origin = self._locator.frame_origin_in(self.arm_base_frame, self.floor_frame)
            if origin is not None:
                return float(origin[2])
            raise RuntimeError(f"No TF for {self.floor_frame}; refusing floor-level motion")
        return self.bench_floor_z

    def _compute_grasp_ik(self):
        self._pregrasp = self._grasp = None
        self._pregrasp_target = self._grasp_target = None
        self._place_pre = self._place_target = self._place_pre_target = None
        # The scan action just finished. Never accept a TF from an earlier view.
        block = self._locator.locate(self.arm_base_frame,
                                     not_before_ns=self.get_clock().now().nanoseconds)
        if block is None:
            return False, f"LOCALIZATION_FAILED: block not visible in {self.arm_base_frame}"
        z_pre, z_grasp = wrist_z_targets(block[2], self.gripper_length, self.pre_grasp_clearance,
                                         self.table_clearance, self._floor_z(),
                                         self.min_floor_clearance)
        quat = top_down_quat(block[:2], self.grasp_base_rotvec)
        pre = self.compute_ik((block[0], block[1], z_pre), quat)
        grasp = self.compute_ik((block[0], block[1], z_grasp), quat, seed=pre) if pre else None
        if pre is None or grasp is None:
            self._pregrasp = self._grasp = None
            return False, "IK failed (see log); re-park closer or adjust p_des"
        self._pregrasp, self._grasp = pre, grasp
        self._pregrasp_target = ((float(block[0]), float(block[1]), float(z_pre)), quat)
        self._grasp_target = ((float(block[0]), float(block[1]), float(z_grasp)), quat)
        return True, (f"block ({block[0]:.3f}, {block[1]:.3f}, {block[2]:.3f}); "
                      f"z_pre {z_pre:.3f}, z_grasp {z_grasp:.3f}")

    # ------------------------------------------------------------- execution
    def execute(self, positions: List[float], duration: float = 0.0) -> bool:
        """Send one joint-space waypoint to the trajectory controller and wait."""
        if not self._traj_ac.wait_for_server(timeout_sec=5.0):
            self.get_logger().error("FollowJointTrajectory server unavailable "
                                    "(use follower_split.launch.py arm_trajectory_controller)")
            return False
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(self.joint_names)
        goal.trajectory.points = [JointTrajectoryPoint(
            positions=[float(v) for v in positions],
            time_from_start=_duration(duration or self.move_duration))]
        return self._send_and_wait(self._traj_ac, goal, "trajectory")

    def _cartesian_move(self, target, expected_start, label):
        """Plan from fresh actual joints; execute only a complete, timed path.

        The target is expressed in the unprefixed MoveIt arm-base frame, just
        like the existing IK requests. A single end waypoint is interpolated
        by MoveIt at cartesian_step_m; no blind joint-space fallback.
        """
        if target is None or expected_start is None:
            return False, f"{label}: target not initialized"
        if not self._cart_cli.wait_for_service(timeout_sec=3.0):
            return False, "Cartesian service unavailable (/compute_cartesian_path)"
        # Full real arm + jaw state is needed for planning. Check recent receipt.
        with self._js_lock:
            if (self._js_received is None or time.monotonic() - self._js_received > 0.5 or
                    self._js_stamp_ns is None or not 0 <= self.get_clock().now().nanoseconds - self._js_stamp_ns <= 500000000):
                return False, "Cartesian start joint state missing or stale"
            joints = dict(self._joints)
        required = self.joint_names + [self.gripper_joint]
        if any(n not in joints or not math.isfinite(joints[n]) for n in required):
            return False, "Cartesian start joint state incomplete"
        start = [float(joints[n]) for n in self.joint_names]
        xyz, quat = target
        start_xyz, start_quat = expected_start
        # A straight move from the wrong starting point is not a vertical grasp.
        # Confirm the nominal tool center is at the expected start before planning.
        prefix = self.arm_base_frame.rpartition("/")[0]
        tip = f"{prefix}/{self.ik_link}" if prefix else self.ik_link
        try:
            tf = self._tf_buffer.lookup_transform(self.arm_base_frame, tip, Time())
        except TransformException as exc:
            return False, f"{label}: missing tool TF: {exc}"
        stamp = Time.from_msg(tf.header.stamp).nanoseconds
        if not 0 <= self.get_clock().now().nanoseconds - stamp <= 500000000:
            return False, f"{label}: stale tool TF"
        t, q = tf.transform.translation, tf.transform.rotation
        actual_xyz = (t.x, t.y, t.z)
        actual_quat = (q.x, q.y, q.z, q.w)
        if not all(math.isfinite(v) for v in actual_xyz + actual_quat):
            return False, f"{label}: invalid tool TF"
        distance = math.sqrt(sum((a-b)**2 for a,b in zip(actual_xyz, start_xyz)))
        dot = abs(sum(a*b for a,b in zip(actual_quat, start_quat)))
        if distance > 0.015 or dot < math.cos(0.15/2):
            return False, f"{label}: tool not at expected starting pose (error {distance:.3f} m)"
        req = GetCartesianPath.Request()
        req.header.frame_id = self.ik_frame
        req.header.stamp = self.get_clock().now().to_msg()
        req.group_name = self.group
        req.link_name = self.ik_link
        req.start_state.joint_state = JointState(name=required,
                                                 position=[float(joints[n]) for n in required])
        waypoint = Pose()
        waypoint.position.x, waypoint.position.y, waypoint.position.z = map(float, xyz)
        (waypoint.orientation.x, waypoint.orientation.y,
         waypoint.orientation.z, waypoint.orientation.w) = map(float, quat)
        req.waypoints = [waypoint]
        req.max_step = self.cartesian_step
        req.jump_threshold = 2.0  # relative jump test in Humble
        req.avoid_collisions = True
        if hasattr(req, "max_velocity_scaling_factor"):
            req.max_velocity_scaling_factor = self.cartesian_scale
        if hasattr(req, "max_acceleration_scaling_factor"):
            req.max_acceleration_scaling_factor = self.cartesian_accel
        # Also request absolute jump protection on builds that support the fields.
        if hasattr(req, "revolute_jump_threshold"):
            req.revolute_jump_threshold = self.cartesian_jump
        res = self._wait(self._cart_cli.call_async(req), 5.0)
        if res is None:
            return False, f"{label}: Cartesian planning timed out"
        if (res.error_code.val != MoveItErrorCodes.SUCCESS or
                not math.isfinite(res.fraction) or res.fraction < 1.0 - 1e-6):
            return False, f"{label}: incomplete Cartesian plan ({res.fraction:.1%})"
        traj = res.solution.joint_trajectory
        names = list(traj.joint_names)
        if len(names) != len(self.joint_names) or set(names) != set(self.joint_names):
            return False, f"{label}: unexpected trajectory joint names {names}"
        order = [names.index(n) for n in self.joint_names]
        # Validate the returned timing, positions and jumps BEFORE sending any motion.
        try:
            positions = [[float(pt.positions[i]) for i in order] for pt in traj.points]
            times = [pt.time_from_start.sec + pt.time_from_start.nanosec * 1e-9 for pt in traj.points]
            validate_trajectory(start, positions, times, self.cartesian_start_tol,
                                self.cartesian_jump, self.cartesian_max_duration)
        except (ValueError, IndexError, TypeError) as exc:
            return False, f"{label}: unsafe trajectory: {exc}"
        if not self._traj_ac.wait_for_server(timeout_sec=3.0):
            return False, "trajectory controller unavailable"
        # Recheck actual start after planning. No execution if it has changed.
        with self._js_lock:
            latest = [self._joints.get(n, float("nan")) for n in self.joint_names]
            jaw = self._joints.get(self.gripper_joint, float("nan"))
            recent = (self._js_received is not None and time.monotonic() - self._js_received <= 0.5 and
                      self._js_stamp_ns is not None and
                      0 <= self.get_clock().now().nanoseconds - self._js_stamp_ns <= 500000000)
        if (not recent or any(not math.isfinite(v) for v in latest + [jaw]) or
                max(abs(a-b) for a,b in zip(latest, start)) > self.cartesian_start_tol or
                abs(jaw-joints[self.gripper_joint]) > self.cartesian_start_tol):
            return False, f"{label}: joint state changed during planning"
        # Keep MoveIt's velocity/acceleration timing; reorder all joint fields to match controller.
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(self.joint_names)
        for pt, pos in zip(traj.points, positions):
            out = JointTrajectoryPoint(positions=pos, time_from_start=pt.time_from_start)
            for field in ("velocities", "accelerations"):
                values = list(getattr(pt, field))
                if values:
                    if len(values) != len(names) or any(not math.isfinite(v) for v in values):
                        return False, f"{label}: invalid {field}"
                    setattr(out, field, [float(values[i]) for i in order])
            goal.trajectory.points.append(out)
        self.get_logger().info(f"{label}: executing complete Cartesian path, {len(times)} points, {times[-1]:.2f}s")
        ok = self._send_and_wait(self._traj_ac, goal, label)
        return self._result(ok, label)

    def _descend_grasp(self):
        if self.use_cartesian_grasp:
            return self._cartesian_move(self._grasp_target, self._pregrasp_target, "grasp descent")
        return self._move_stored(self._grasp, "grasp")

    def _lift_grasp(self):
        if self.use_cartesian_grasp:
            return self._cartesian_move(self._pregrasp_target, self._grasp_target, "grasp lift")
        return self._move_stored(self._pregrasp, "lift")

    def _retract_place(self):
        if self.use_cartesian_grasp:
            return self._cartesian_move(self._place_pre_target, self._place_target, "placement retract")
        return self._move_stored(self._place_pre, "placement retract")

    def set_gripper(self, position: float) -> bool:
        if not self._grip_ac.wait_for_server(timeout_sec=5.0):
            self.get_logger().error("gripper action server unavailable")
            return False
        goal = _GripperAction.Goal()
        if _PARALLEL:
            goal.command = JointState(name=[self.gripper_joint], position=[float(position)])
        else:
            goal.command.position = float(position)
            goal.command.max_effort = self.gripper_max_effort
        # allow_stalling: closing on the block stalls -> still counts as done.
        return self._send_and_wait(self._grip_ac, goal, "gripper",
                                   accept_stall=math.isclose(position, self.gripper_closed))

    def _send_and_wait(self, client, goal, label, accept_stall=False) -> bool:
        handle = self._wait(client.send_goal_async(goal), 10.0)
        if handle is None or not handle.accepted:
            self.get_logger().error(f"{label}: goal rejected / no response")
            return False
        res = self._wait(handle.get_result_async(), self.move_duration * 3 + self.call_timeout)
        if res is None:
            self.get_logger().error(f"{label}: timed out, canceling")
            handle.cancel_goal_async()
            return False
        if res.status == GoalStatus.STATUS_SUCCEEDED:
            return True
        if (accept_stall and res.status == GoalStatus.STATUS_ABORTED and
                getattr(res.result, "stalled", False)):
            return True
        self.get_logger().error(f"{label}: finished with status {res.status} "
                                f"({getattr(res.result, 'error_string', '')})")
        return False

    def _move_stored(self, joints, label):
        if joints is None:
            return False, "call ~/compute_ik first"
        return self._result(self.execute(joints), label)

    def _place(self):
        self._place_pre = self._place_target = self._place_pre_target = None
        z = self._floor_z() + self.block_height / 2.0 + self.place_clearance
        z_pre, z_place = wrist_z_targets(z, self.gripper_length, self.pre_grasp_clearance, 0.0)
        quat = top_down_quat(self.place_xy, self.grasp_base_rotvec)
        pre = self.compute_ik((self.place_xy[0], self.place_xy[1], z_pre), quat)
        place = self.compute_ik((self.place_xy[0], self.place_xy[1], z_place), quat, seed=pre) \
            if pre else None
        if pre is None or place is None:
            return False, "place IK failed; adjust place_xy"
        self._place_pre = pre
        self._place_pre_target = ((float(self.place_xy[0]), float(self.place_xy[1]), float(z_pre)), quat)
        self._place_target = ((float(self.place_xy[0]), float(self.place_xy[1]), float(z_place)), quat)
        if not self.execute(pre):
            return False, "failed: pre-placement motion"
        if self.use_cartesian_grasp:
            return self._cartesian_move(self._place_target, self._place_pre_target, "placement descent")
        return self._result(self.execute(place), "at place pose (now open the gripper)")

    def _panned_scan(self, direction: int) -> List[float]:
        joints = list(self.scan_joints)
        joints[0] += direction * self.search_pan_offset  # +pan turns the arm left
        return joints

    def _toggle_gripper(self):
        with self._js_lock:
            cur = self._joints.get(self.gripper_joint)
        if cur is None:
            return False, "no gripper joint state yet"
        mid = 0.5 * (self.gripper_open + self.gripper_closed)
        target, label = ((self.gripper_closed, "closed") if cur > mid
                         else (self.gripper_open, "opened"))
        return self._result(self.set_gripper(target), label)


def main(args=None):
    rclpy.init(args=args)
    node = So101ArmPlanner()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
