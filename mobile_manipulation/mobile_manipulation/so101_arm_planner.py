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
    z_pregrasp = z_object + gripper_length + pre_grasp_clearance   (0.05 m)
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
    ~/move_to_pregrasp ~/move_to_grasp ~/lift ~/place ~/scan_pose ~/tuck ~/carry
    ~/present                                (hold the block straight up for a person)
    ~/search_pose ~/scan_left ~/scan_right   (search views: level camera, panned)
    ~/approach_pose                          (re-measure from staging, 35 deg down)
    /open_gripper /close_gripper /toggle_gripper
"""

import math
import os
import struct
import threading
import time
from typing import Dict, List, Optional

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration as DurationMsg
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import PoseStamped
from moveit_msgs.msg import Constraints, JointConstraint, MoveItErrorCodes
from moveit_msgs.srv import GetMotionPlan, GetPositionIK, GetStateValidity
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import JointState
from moveit_msgs.msg import CollisionObject, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene
from shape_msgs.msg import Mesh, MeshTriangle, SolidPrimitive
from geometry_msgs.msg import Point
from geometry_msgs.msg import Pose
from std_msgs.msg import Float64
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener
from trajectory_msgs.msg import JointTrajectoryPoint

from mobile_manipulation.block_locator import BlockLocator
from mobile_manipulation.geometry import top_down_quat, wrist_z_targets

# The gripper action must match the controller in follower_split_controllers.yaml:
#   position_controllers/GripperActionController (default; Humble and Jazzy)
#       -> control_msgs/action/GripperCommand            (parallel_gripper: false)
#   parallel_gripper_action_controller/GripperActionController (Jazzy+ only)
#       -> control_msgs/action/ParallelGripperCommand    (parallel_gripper: true)
from control_msgs.action import GripperCommand
try:
    from control_msgs.action import ParallelGripperCommand
except ImportError:  # pragma: no cover
    ParallelGripperCommand = None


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
        self.pre_grasp_clearance = float(p("pre_grasp_clearance", 0.05).value)
        self.table_clearance = float(p("table_clearance", -0.025).value)
        self.min_floor_clearance = float(p("min_floor_clearance", 0.01).value)
        self.grasp_base_rotvec = list(p("grasp_base_rotvec", [0.0, math.pi, 0.0]).value)
        # Grasp/place approach tilts to try, in order (deg from straight down,
        # leaning outward). Straight down only reaches ~0.3 m from the arm base.
        self.grasp_tilts = [math.radians(float(t)) for t in
                            p("grasp_tilts_deg", [15.0, 30.0, 45.0, 0.0]).value]
        # Gripper rolls to try at each tilt (deg about the approach axis). 0 puts
        # the moving jaw on the far side, useless on a tilted approach. 180 would put
        # it straight toward the robot but needs wrist_roll ~180, past its ~+-160 deg
        # limit; +-155 gets within ~25 deg of that (the fixed jaw is the backstop on
        # the far side). -135/-125: partway, keeps the wrist camera off the floor at
        # ~0.40 m reach. +-90: jaws close sideways.
        self.grasp_rolls = [math.radians(float(r)) for r in
                            p("grasp_rolls_deg", [-155.0, 155.0, -135.0, -125.0, 90.0, -90.0]).value]
        # Tried at every tilt before any other roll (sideways grips succeed more often
        # on the plush, and each failed IK costs ~1 s).
        self.grasp_rolls_first = [math.radians(float(r)) for r in
                                  p("grasp_rolls_first_deg", [90.0, -90.0]).value]
        self.place_xy = list(p("place_xy", [0.22, 0.0]).value)
        self.block_height = float(p("block_height", 0.065).value)  # ball diameter
        self.place_clearance = float(p("place_clearance", 0.01).value)
        self.tuck_joints = list(p("tuck_joints", [0.0, -1.57, 1.57, 0.75, 0.0]).value)
        # Carrying the block back: gripper level, straight out the back, tip ~0.245 m from
        # the arm base and ~0.20 m above the floor (tuck drags a held plush on the floor).
        self.carry_joints = list(p("carry_joints", [0.0, -1.57, 1.3, 0.27, 0.0]).value)
        # Handing the block to a person: arm straight up, fingertips pointing up, tip
        # ~0.53 m above the arm base and ~7 cm behind it (URDF FK).
        self.present_joints = list(p("present_joints", [0.0, -0.25, -1.3, -0.05, 0.0]).value)
        # Close-up view before grasping: camera looks down at the floor past the gripper.
        self.scan_joints = list(p("scan_joints", [0.0, -1.0, 0.6, 1.2, 0.0]).value)
        # Search view: camera level and higher, looking straight back (see pipeline.yaml).
        self.search_joints = list(p("search_joints", [-0.43, -0.24, -1.29, 1.51, 0.0]).value)
        # Re-measure from staging: camera 35 deg down, floor ~0.4-1.4 m behind the robot.
        self.approach_joints = list(p("approach_joints", [-0.54, -0.5, 0.1, 1.06, 0.0]).value)
        # Search: look left/right by panning the search pose (shoulder_pan = joint 0).
        self.search_pan_offset = float(p("search_pan_offset", 0.6).value)

        self.gripper_open = float(p("gripper_open", 1.5).value)
        self.gripper_closed = float(p("gripper_closed", -0.95).value)
        self.gripper_max_effort = float(p("gripper_max_effort", 0.0).value)
        self.move_duration = float(p("move_duration_sec", 3.0).value)
        self.ik_timeout = float(p("ik_timeout_sec", 1.0).value)
        self.avoid_collisions = bool(p("avoid_collisions", True).value)
        self.call_timeout = float(p("call_timeout_sec", 20.0).value)
        # MoveIt world obstacles (frame ik_frame = the arm base), so IK keeps the arm,
        # gripper and wrist camera clear of them. The floor plane comes from
        # floor_frame / bench_floor_z. body_boxes: flat list, 6 numbers per box
        # [cx, cy, cz, sx, sy, sz] (m, arm base frame); zero-size boxes are ignored.
        # Collision-checked arm motion. Each move: if the straight joint-space line
        # from the current pose is collision-free (sampled every check_step rad,
        # /check_state_validity), send it as before; otherwise plan with OMPL
        # (/plan_kinematic_path) and send that trajectory. No path -> the move fails
        # (never falls back to the unchecked straight move).
        self.plan_paths = bool(p("plan_paths", True).value)
        self.check_step = float(p("path_check_step_rad", 0.05).value)
        self.planning_time = float(p("planning_time_sec", 5.0).value)
        self.planning_attempts = int(p("planning_attempts", 3).value)
        self.planner_id = p("planner_id", "RRTConnect").value
        self.max_vel_scaling = float(p("max_velocity_scaling", 0.15).value)
        self.add_floor = bool(p("add_floor", True).value)
        self.floor_padding = float(p("floor_padding", -0.005).value)
        self.body_boxes = [float(v) for v in p("body_boxes", [0.0] * 6).value]
        # Trailer plate (meshes/trailer.stl, from Trailer.step, mm, STEP frame) placed in
        # the arm base frame by [x, y, z, yaw]. Default from the CAD: the SO-101 base
        # screws into the plate's pocket (arm origin = STEP (0, 78) mm, arm +x = STEP -y,
        # base bottom on the 2.4 mm-deep pocket floor). Triangles under the arm's own
        # base (trailer_cutout: [xmin, xmax, ymax, zmax], arm frame) are dropped, or
        # base_link would touch the trailer in every pose. "" = no trailer.
        self.trailer_mesh = p("trailer_mesh", "").value
        self.trailer_pose = [float(v) for v in p("trailer_pose", [0.078, 0.0, 0.0114, math.pi / 2]).value]
        self.trailer_scale = float(p("trailer_scale", 0.001).value)
        self.trailer_cutout = [float(v) for v in p("trailer_cutout", [-0.026, 0.069, 0.059, 0.012]).value]
        self._trailer = self._load_trailer()

        cb = ReentrantCallbackGroup()
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)
        self._locator = BlockLocator(self, self._tf_buffer, self.block_frame,
                                     float(p("block_max_age_sec", 1.0).value))
        # Share of the grasp-time samples that must agree (rest: flicker/occlusion).
        self.locate_min_inliers = float(p("locate_min_inliers", 0.6).value)
        # Re-grasp: if the block isn't located, reuse the last grasp target (kept in
        # odom so small base motion is compensated) if it is younger than this (s).
        # 0 turns it off. Cleared by tuck and place.
        self.regrasp_fallback_sec = float(p("regrasp_fallback_sec", 120.0).value)
        self.odom_frame = p("odom_frame", "odom").value
        self._last_target = None  # (xyz in odom_frame, monotonic time)

        self._ik_cli = self.create_client(GetPositionIK, p("ik_service", "/compute_ik").value,
                                          callback_group=cb)
        self._traj_ac = ActionClient(self, FollowJointTrajectory, p(
            "trajectory_action", "/follower/arm_trajectory_controller/follow_joint_trajectory").value,
            callback_group=cb)
        self.parallel_gripper = bool(p("parallel_gripper", False).value)
        if self.parallel_gripper and ParallelGripperCommand is None:
            raise RuntimeError("parallel_gripper: true but this control_msgs has no "
                               "ParallelGripperCommand")
        self._grip_type = ParallelGripperCommand if self.parallel_gripper else GripperCommand
        self._grip_ac = ActionClient(self, self._grip_type, p(
            "gripper_action", "/follower/gripper_controller/gripper_cmd").value,
            callback_group=cb)

        self._scene_cli = self.create_client(ApplyPlanningScene, "/apply_planning_scene",
                                             callback_group=cb)
        self._valid_cli = self.create_client(GetStateValidity, "/check_state_validity",
                                             callback_group=cb)
        self._plan_cli = self.create_client(GetMotionPlan, "/plan_kinematic_path",
                                            callback_group=cb)
        self._scene_done = False
        self._scene_timer = self.create_timer(2.0, self._try_scene, callback_group=cb)

        self._js_lock = threading.Lock()
        self._joints: Dict[str, float] = {}
        self.create_subscription(JointState, p("joint_states_topic", "/follower/joint_states").value,
                                 self._on_js, qos_profile_sensor_data, callback_group=cb)

        # Only one arm motion at a time.
        self._busy = threading.Lock()
        self._pregrasp: Optional[List[float]] = None
        self._grasp: Optional[List[float]] = None
        # Camera tracking (servo backup): the arm follows s in [-1, 1] along the
        # collision-checked path search_joints (-1) - approach_joints (0) - scan_joints
        # (1). ~/track_start arms it; any other arm service stops it.
        self._track_active = False
        self._track_last = 0.0
        self.track_rate_hz = float(p("track_rate_hz", 5.0).value)
        self.track_move_sec = float(p("track_move_sec", 0.35).value)
        # Pan offset (shoulder_pan) on top of the tilt path, to hold the block left of the
        # jaws in the image. track_start collision-checks the whole s x pan range.
        self.track_pan_min = float(p("track_pan_min", -0.3).value)
        self.track_pan_max = float(p("track_pan_max", 0.6).value)
        self._track_pan = 0.0
        # Past scan (s 1..2): a steeper look-down, so the block stays in view (left of
        # the jaws, off the bottom edge) down to ~0.33 m. Dropped (s <= 1) if it collides.
        self.close_joints = [float(v) for v in p("close_joints",
                                                  [0.126, -1.545, 0.977, 1.467, 0.0]).value]
        self._track_s_max = 2.0
        self.create_subscription(Float64, "~/track_s", self._on_track_s, 10,
                                 callback_group=cb)
        self.create_subscription(Float64, "~/track_pan", self._on_track_pan, 10,
                                 callback_group=cb)

        srv = lambda name, fn: self.create_service(Trigger, name, self._guarded(fn), callback_group=cb)
        srv("~/compute_ik", self._compute_grasp_ik)
        srv("~/track_start", self._track_start)
        srv("~/remember_target", self._remember_target)
        srv("~/move_to_pregrasp", lambda: self._move_stored(self._pregrasp, "pre-grasp"))
        srv("~/move_to_grasp", lambda: self._move_stored(self._grasp, "grasp"))
        srv("~/lift", lambda: self._move_stored(self._pregrasp, "lift"))
        srv("~/place", self._place)
        srv("~/scan_pose", lambda: self._result(self.execute(self.scan_joints), "scan pose"))
        srv("~/search_pose", lambda: self._result(self.execute(self.search_joints), "search pose"))
        srv("~/approach_pose", lambda: self._result(self.execute(self.approach_joints),
                                                    "approach pose"))
        srv("~/scan_left", lambda: self._result(self.execute(self._panned_scan(+1)), "scan left"))
        srv("~/scan_right", lambda: self._result(self.execute(self._panned_scan(-1)), "scan right"))
        srv("~/tuck", lambda: self._result(self._forget_target() or
                                           self.execute(self.tuck_joints), "tucked"))
        srv("~/carry", lambda: self._result(self.execute(self.carry_joints), "carry pose"))
        srv("~/present", lambda: self._result(self.execute(self.present_joints), "present pose"))
        srv("/open_gripper", lambda: self._result(self.set_gripper(self.gripper_open), "opened"))
        srv("/close_gripper", lambda: self._result(self.set_gripper(self.gripper_closed), "closed"))
        srv("/toggle_gripper", self._toggle_gripper)
        self.get_logger().info(
            f"so101_arm_planner ready (group {self.group}, IK link {self.ik_link}, "
            f"base {self.arm_base_frame}, gripper action {self._grip_type.__name__})")

    # ------------------------------------------------------------------ utils
    def _on_js(self, msg: JointState):
        with self._js_lock:
            self._joints.update(zip(msg.name, msg.position))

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
            self._track_active = False  # any arm service ends camera tracking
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
    def compute_ik(self, xyz, quat, seed: Optional[List[float]] = None,
                   quiet: bool = False) -> Optional[List[float]]:
        """IK for ik_link at xyz/quat (arm_base_frame). Returns arm joint values or None.
        quiet: don't log an unreachable pose as an error (caller tries alternatives)."""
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
            (self.get_logger().info if quiet else self.get_logger().error)(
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
            self.get_logger().warn(f"No TF for {self.floor_frame}; using bench_floor_z")
        return self.bench_floor_z

    # ------------------------------------------------------------ world model
    def _world_objects(self) -> Optional[List[CollisionObject]]:
        """Floor + body boxes, or None if the floor height isn't known yet."""
        objs = []

        def box(name, center, size):
            o = CollisionObject()
            o.header.frame_id = self.ik_frame
            o.id = name
            prim = SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[float(v) for v in size])
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = (float(v) for v in center)
            pose.orientation.w = 1.0
            o.primitives, o.primitive_poses, o.operation = [prim], [pose], CollisionObject.ADD
            return o

        if self.add_floor:
            if self.floor_frame:
                origin = self._locator.frame_origin_in(self.arm_base_frame, self.floor_frame)
                if origin is None:
                    return None
                z = float(origin[2])
            else:
                z = self.bench_floor_z
            top = z + self.floor_padding
            objs.append(box("floor", (0.0, 0.0, top - 0.05), (3.0, 3.0, 0.1)))
        if self._trailer is not None:
            objs.append(self._trailer)
        b = self.body_boxes
        for i in range(len(b) // 6):
            c, sz = b[6 * i:6 * i + 3], b[6 * i + 3:6 * i + 6]
            if min(sz) > 0.0:
                objs.append(box(f"body_{i}", c, sz))
        return objs

    def _load_trailer(self) -> Optional[CollisionObject]:
        path = self.trailer_mesh
        if not path:
            return None
        if not os.path.isabs(path):
            from ament_index_python.packages import get_package_share_directory
            path = os.path.join(get_package_share_directory("mobile_manipulation"), path)
        try:
            data = open(path, "rb").read()
            n = struct.unpack("<I", data[80:84])[0]
            tri = []
            for i in range(n):  # binary STL: normal(3f) v0 v1 v2 (9f) attr(H)
                v = struct.unpack_from("<9f", data, 84 + 50 * i + 12)
                tri.append((v[0:3], v[3:6], v[6:9]))
        except (OSError, struct.error) as e:
            self.get_logger().error(f"trailer mesh {path}: {e}")
            return None
        x0, y0, z0, yaw = self.trailer_pose
        c, s, k = math.cos(yaw), math.sin(yaw), self.trailer_scale
        xmin, xmax, ymax, zmax = self.trailer_cutout

        def tf(v):
            x, y, z = v[0] * k, v[1] * k, v[2] * k
            return (c * x - s * y + x0, s * x + c * y + y0, z + z0)

        mesh, index, dropped = Mesh(), {}, 0
        for t in tri:
            pts = [tf(v) for v in t]
            if any(xmin < q[0] < xmax and abs(q[1]) < ymax and q[2] < zmax for q in pts):
                dropped += 1
                continue
            ids = []
            for q in pts:
                key = tuple(round(a, 6) for a in q)
                if key not in index:
                    index[key] = len(mesh.vertices)
                    mesh.vertices.append(Point(x=key[0], y=key[1], z=key[2]))
                ids.append(index[key])
            mesh.triangles.append(MeshTriangle(vertex_indices=ids))
        o = CollisionObject()
        o.header.frame_id = self.ik_frame
        o.id = "trailer"
        o.meshes, o.mesh_poses, o.operation = [mesh], [Pose()], CollisionObject.ADD
        o.mesh_poses[0].orientation.w = 1.0
        self.get_logger().info(f"trailer: {len(mesh.triangles)} triangles "
                               f"({dropped} under the arm base dropped)")
        return o

    def _apply_scene(self, wait: bool) -> bool:
        objs = self._world_objects()
        if objs is None or not self._scene_cli.service_is_ready():
            return False
        req = ApplyPlanningScene.Request()
        req.scene = PlanningScene(is_diff=True)
        req.scene.world.collision_objects = objs
        fut = self._scene_cli.call_async(req)
        if not wait:
            fut.add_done_callback(lambda f: self._scene_applied(f, objs))
            return True
        res = self._wait(fut, 5.0)
        return self._scene_applied(fut if res is not None else None, objs)

    def _scene_applied(self, fut, objs) -> bool:
        ok = fut is not None and fut.result() is not None and fut.result().success
        if ok and not self._scene_done:
            self._scene_done = True
            floor = [o for o in objs if o.id == "floor"]
            self.get_logger().info(
                "MoveIt world: " + ", ".join(o.id for o in objs)
                + (f" (floor top z {floor[0].primitive_poses[0].position.z + 0.05:.3f} in "
                   f"{self.ik_frame})" if floor else ""))
        return ok

    def _try_scene(self):
        """Timer: add the world objects once move_group and the floor TF are up."""
        if self._scene_done:
            self._scene_timer.cancel()
            return
        self._apply_scene(wait=False)

    def _compute_grasp_ik(self):
        # The preceding scan has finished. Require new detections each time.
        not_before = self.get_clock().now().nanoseconds
        self._pregrasp = self._grasp = None
        # Re-apply: the floor follows the mount TF, and move_group may have restarted.
        if (self.add_floor or self.body_boxes) and not self._apply_scene(wait=True):
            self.get_logger().warn("couldn't update the MoveIt world (floor); IK without it")
        block = self._locator.locate(self.arm_base_frame, not_before_ns=not_before,
                                     min_inlier_frac=self.locate_min_inliers)
        if block is not None:
            odom_xyz = self._transform_point(self.odom_frame, self.arm_base_frame, block)
            if odom_xyz is not None:
                self._last_target = (odom_xyz, time.monotonic())
        elif self._last_target is not None and self.regrasp_fallback_sec > 0 and \
                time.monotonic() - self._last_target[1] <= self.regrasp_fallback_sec:
            block = self._transform_point(self.arm_base_frame, self.odom_frame,
                                          self._last_target[0])
            if block is not None:
                self.get_logger().warn(
                    f"block not located; re-grasping at the last target "
                    f"({time.monotonic() - self._last_target[1]:.0f} s old)")
        if block is None:
            return False, f"block not visible in {self.arm_base_frame}"
        z_pre, z_grasp = wrist_z_targets(block[2], self.gripper_length, self.pre_grasp_clearance,
                                         self.table_clearance, self._floor_z(),
                                         self.min_floor_clearance)
        found = self._tilted_ik(block[:2], z_pre, z_grasp)
        if found is None:
            self._pregrasp = self._grasp = None
            r = math.hypot(block[0], block[1])
            return False, (f"IK failed at every tilt (block {r:.2f} m from the arm base); "
                           f"re-park closer or allow more tilt (grasp_tilts_deg)")
        self._pregrasp, self._grasp, tilt = found
        return True, (f"block ({block[0]:.3f}, {block[1]:.3f}, {block[2]:.3f}); "
                      f"z_pre {z_pre:.3f}, z_grasp {z_grasp:.3f}, tilt {math.degrees(tilt):.0f} deg")

    def _tilted_ik(self, xy, z_pre, z_low):
        """Pre-grasp and low IK at xy; pre and low share the orientation. Order:
        each roll in grasp_rolls_first at every tilt, then each tilt in grasp_tilts
        with the remaining grasp_rolls. Returns (pre, low, tilt) or None."""
        first = list(self.grasp_rolls_first)
        rest = [r for r in self.grasp_rolls
                if all(abs(r - f) > 1e-6 for f in first)]
        order = [(t, r) for r in first for t in self.grasp_tilts] + \
                [(t, r) for t in self.grasp_tilts for r in rest]
        for tilt, roll in order:
            quat = top_down_quat(xy, self.grasp_base_rotvec, tilt, roll)
            pre = self.compute_ik((xy[0], xy[1], z_pre), quat, quiet=True)
            low = self.compute_ik((xy[0], xy[1], z_low), quat, seed=pre, quiet=True) \
                if pre else None
            if pre is not None and low is not None:
                self.get_logger().info(f"IK ok at tilt {math.degrees(tilt):.0f} deg, "
                                       f"roll {math.degrees(roll):.0f} deg")
                return pre, low, tilt
        self.get_logger().error(
            f"IK failed for ({xy[0]:.3f}, {xy[1]:.3f}) z {z_pre:.3f}/{z_low:.3f} at tilts "
            f"{[round(math.degrees(t)) for t in self.grasp_tilts]} deg x rolls "
            f"{[round(math.degrees(r)) for r in self.grasp_rolls]} deg")
        return None

    # ------------------------------------------------------------- execution
    def execute(self, positions: List[float], duration: float = 0.0) -> bool:
        """Move the arm to joint positions and wait: the straight joint-space move if
        it is collision-free (or plan_paths is off), else an OMPL-planned path."""
        if not self._traj_ac.wait_for_server(timeout_sec=5.0):
            self.get_logger().error("FollowJointTrajectory server unavailable "
                                    "(use follower_split.launch.py arm_trajectory_controller)")
            return False
        target = [float(v) for v in positions]
        duration = duration or self.move_duration
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = list(self.joint_names)
        if self.plan_paths:
            straight = self._straight_path_clear(target)
            if straight is None:
                return False
            if not straight:
                traj = self._plan_path(target, duration)
                if traj is None:
                    return False
                goal.trajectory = traj
                return self._send_and_wait(self._traj_ac, goal, "planned trajectory")
        goal.trajectory.points = [JointTrajectoryPoint(
            positions=target, time_from_start=_duration(duration))]
        return self._send_and_wait(self._traj_ac, goal, "trajectory")

    def _arm_now(self) -> Optional[List[float]]:
        with self._js_lock:
            if not all(n in self._joints for n in self.joint_names):
                return None
            return [self._joints[n] for n in self.joint_names]

    def _state_check(self, base: JointState, q: List[float]):
        """/check_state_validity for arm joints q (rest from base); None on timeout."""
        req = GetStateValidity.Request()
        req.group_name = self.group
        js = JointState(name=list(base.name), position=list(base.position))
        for name, v in zip(self.joint_names, q):
            if name in js.name:
                js.position[js.name.index(name)] = v
            else:
                js.name.append(name)
                js.position.append(v)
        req.robot_state.joint_state = js
        return self._wait(self._valid_cli.call_async(req), 5.0)

    def _straight_path_clear(self, target: List[float]) -> Optional[bool]:
        """True if every sample of the straight joint-space move (start excluded) is
        collision-free; False if one isn't; None if it can't be checked."""
        start = self._arm_now()
        if start is None:
            self.get_logger().error("no joint states: can't collision-check the move")
            return None
        if not self._valid_cli.wait_for_service(timeout_sec=5.0):
            self.get_logger().error("/check_state_validity unavailable (is move_group "
                                    "running?); not moving unchecked")
            return None
        if not self._scene_done:
            self.get_logger().warn("MoveIt world (floor) not applied yet; checking without it")
        span = max(abs(t - s0) for t, s0 in zip(target, start))
        n = max(1, int(math.ceil(span / max(self.check_step, 1e-3))))
        base = self._joint_state()
        for i in range(1, n + 1):
            a = i / n
            q = [s0 + a * (t - s0) for s0, t in zip(start, target)]
            req = GetStateValidity.Request()
            req.group_name = self.group
            js = JointState(name=list(base.name), position=list(base.position))
            for name, v in zip(self.joint_names, q):
                if name in js.name:
                    js.position[js.name.index(name)] = v
                else:
                    js.name.append(name)
                    js.position.append(v)
            req.robot_state.joint_state = js
            res = self._wait(self._valid_cli.call_async(req), 5.0)
            if res is None:
                self.get_logger().error("/check_state_validity timed out; not moving unchecked")
                return None
            if not res.valid:
                hits = sorted({tuple(sorted((c.contact_body_1, c.contact_body_2)))
                               for c in res.contacts})
                self.get_logger().info(
                    f"straight move collides at {100 * a:.0f}% "
                    f"({', '.join(f'{x}/{y}' for x, y in hits) or 'invalid state'}); planning")
                return False
        return True

    def _plan_path(self, target: List[float], min_duration: float):
        """OMPL path from the current state to target (JointTrajectory) or None."""
        if not self._plan_cli.wait_for_service(timeout_sec=5.0):
            self.get_logger().error("/plan_kinematic_path unavailable (is move_group running?)")
            return None
        req = GetMotionPlan.Request()
        mp = req.motion_plan_request
        mp.group_name = self.group
        mp.pipeline_id = "ompl"
        mp.planner_id = self.planner_id
        mp.num_planning_attempts = self.planning_attempts
        mp.allowed_planning_time = self.planning_time
        mp.max_velocity_scaling_factor = self.max_vel_scaling
        mp.max_acceleration_scaling_factor = self.max_vel_scaling
        mp.start_state.joint_state = self._joint_state()
        c = Constraints()
        for name, v in zip(self.joint_names, target):
            c.joint_constraints.append(JointConstraint(
                joint_name=name, position=float(v), tolerance_above=0.01,
                tolerance_below=0.01, weight=1.0))
        mp.goal_constraints = [c]
        res = self._wait(self._plan_cli.call_async(req), self.planning_time + 10.0)
        if res is None:
            self.get_logger().error("/plan_kinematic_path timed out")
            return None
        r = res.motion_plan_response
        if r.error_code.val != MoveItErrorCodes.SUCCESS or not r.trajectory.joint_trajectory.points:
            self.get_logger().error(f"no collision-free path (code {r.error_code.val}); "
                                    f"not moving")
            return None
        traj = r.trajectory.joint_trajectory
        # Keep only the arm joints the controller expects, in its order.
        idx = [traj.joint_names.index(n) for n in self.joint_names]
        end = traj.points[-1].time_from_start
        total = end.sec + end.nanosec * 1e-9
        k = max(1.0, min_duration / total) if total > 0 else 1.0  # never faster than before
        pts = []
        for pt in traj.points:
            t = (pt.time_from_start.sec + pt.time_from_start.nanosec * 1e-9) * k
            pts.append(JointTrajectoryPoint(
                positions=[pt.positions[i] for i in idx],
                velocities=[pt.velocities[i] / k for i in idx] if pt.velocities else [],
                accelerations=[pt.accelerations[i] / k ** 2 for i in idx]
                if pt.accelerations else [],
                time_from_start=_duration(t)))
        traj.joint_names, traj.points = list(self.joint_names), pts
        self.get_logger().info(f"planned path: {len(pts)} points, {total * k:.1f} s")
        return traj

    def set_gripper(self, position: float) -> bool:
        if not self._grip_ac.wait_for_server(timeout_sec=5.0):
            self.get_logger().error("gripper action server unavailable")
            return False
        goal = self._grip_type.Goal()
        if self.parallel_gripper:
            goal.command = JointState(name=[self.gripper_joint], position=[float(position)])
        else:
            goal.command.position = float(position)
            goal.command.max_effort = self.gripper_max_effort
        # allow_stalling: closing on the block stalls -> still counts as done.
        return self._send_and_wait(self._grip_ac, goal, "gripper", accept_stall=True)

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
        if accept_stall and getattr(res.result, "stalled", False):
            return True
        self.get_logger().error(f"{label}: finished with status {res.status} "
                                f"({getattr(res.result, 'error_string', '')})")
        return False

    def _move_stored(self, joints, label):
        if joints is None:
            return False, "call ~/compute_ik first"
        return self._result(self.execute(joints), label)

    def _remember_target(self):
        """Locate the block from the current view (no arm motion) and keep it in odom
        as the fallback grasp target: compute_ik uses a consistent fresh detection if
        it gets one, else this. Not finding the block isn't an error."""
        not_before = self.get_clock().now().nanoseconds
        block = self._locator.locate(self.arm_base_frame, not_before_ns=not_before,
                                     min_inlier_frac=self.locate_min_inliers)
        if block is None:
            return True, "block not located; the grasp will need a fresh detection"
        odom_xyz = self._transform_point(self.odom_frame, self.arm_base_frame, block)
        if odom_xyz is None:
            return True, "no odom TF; not remembered"
        self._last_target = (odom_xyz, time.monotonic())
        return True, (f"remembered block ({block[0]:.3f}, {block[1]:.3f}, {block[2]:.3f}) "
                      f"in {self.arm_base_frame}")

    def _track_point(self, s: float, pan: float = 0.0) -> List[float]:
        """s: -1 search, 0 approach, 1 scan, 2 close (straight joint-space segments)."""
        s = max(-1.0, min(self._track_s_max, float(s)))
        pan = max(self.track_pan_min, min(self.track_pan_max, float(pan)))
        if s > 1.0:
            a, b, k = self.scan_joints, self.close_joints, s - 1.0
        else:
            a = self.approach_joints
            b = self.scan_joints if s >= 0 else self.search_joints
            k = abs(s)
        q = [float(x + k * (y - x)) for x, y in zip(a, b)]
        q[0] += pan  # shoulder_pan
        return q

    def _track_grid_clear(self) -> Optional[bool]:
        """Collision-check the tracking range: s every 0.1, pan offset every ~0.1 rad.
        A collision past scan (s > 1) only drops the close segment."""
        if not self._valid_cli.wait_for_service(timeout_sec=5.0):
            return None
        base = self._joint_state()
        n_pan = max(1, int(math.ceil((self.track_pan_max - self.track_pan_min) / 0.1)))
        self._track_s_max = 2.0
        for i in range(-10, 21):
            if i > 10 and self._track_s_max <= 1.0:
                break
            for j in range(n_pan + 1):
                pan = self.track_pan_min + j * (self.track_pan_max - self.track_pan_min) / n_pan
                res = self._state_check(base, self._track_point(i / 10.0, pan))
                if res is None:
                    return None
                if not res.valid:
                    hits = sorted({tuple(sorted((c.contact_body_1, c.contact_body_2)))
                                   for c in res.contacts})
                    if i > 10:
                        self.get_logger().warn(
                            f"close tracking pose collides at s {i / 10:+.1f}, pan {pan:+.2f} "
                            f"({', '.join(f'{x}/{y}' for x, y in hits) or 'invalid state'}); "
                            "tracking only to the scan pose (fix close_joints)")
                        self._track_s_max = 1.0
                        break
                    self.get_logger().error(
                        f"tracking range collides at s {i / 10:+.1f}, pan {pan:+.2f} ("
                        f"{', '.join(f'{x}/{y}' for x, y in hits) or 'invalid state'})")
                    return False
        return True

    def _track_start(self):
        """Move to the approach view and collision-check the tracking path both ways."""
        if not self.execute(self.approach_joints):
            return False, "couldn't reach the approach pose"
        for name, target in (("scan", self.scan_joints), ("search", self.search_joints)):
            clear = self._straight_path_clear([float(v) for v in target])
            if clear is None:
                return False, "can't collision-check the tracking path"
            if not clear:
                return False, f"tracking path approach -> {name} pose collides"
        clear = self._track_grid_clear()
        if not clear:
            return False, ("tracking pan range collides (narrow track_pan_min/max)"
                           if clear is False else "can't collision-check the tracking range")
        self._track_pan = 0.0
        self._track_active = True
        return True, "tracking (s = 0, approach pose)"

    def _on_track_pan(self, msg: Float64):
        self._track_pan = float(msg.data)  # used by the next ~/track_s goal

    def _on_track_s(self, msg: Float64):
        """Follow the tracking path: a short trajectory to s, replacing the last one."""
        now = time.monotonic()
        if not self._track_active or now - self._track_last < 1.0 / self.track_rate_hz:
            return
        if not self._busy.acquire(blocking=False):
            return
        try:
            if not self._track_active:
                return
            goal = FollowJointTrajectory.Goal()
            goal.trajectory.joint_names = list(self.joint_names)
            goal.trajectory.points = [JointTrajectoryPoint(
                positions=self._track_point(msg.data, self._track_pan),
                time_from_start=_duration(self.track_move_sec))]
            self._traj_ac.send_goal_async(goal)
            self._track_last = now
        finally:
            self._busy.release()

    def _forget_target(self):
        """Drop the re-grasp fallback target (returns None, for use in lambdas)."""
        self._last_target = None

    def _transform_point(self, target, source, xyz):
        """xyz (source frame) in target frame via the latest TF, or None."""
        try:
            tf = self._tf_buffer.lookup_transform(target, source, Time())
        except TransformException as e:
            self.get_logger().warn(f"TF {target} <- {source}: {e}")
            return None
        q, t = tf.transform.rotation, tf.transform.translation
        x, y, z, w = q.x, q.y, q.z, q.w
        rot = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        return rot @ np.asarray(xyz, dtype=float) + np.array([t.x, t.y, t.z])

    def _place(self):
        self._last_target = None
        z = self._floor_z() + self.block_height / 2.0 + self.place_clearance
        z_pre, z_place = wrist_z_targets(z, self.gripper_length, self.pre_grasp_clearance, 0.0)
        found = self._tilted_ik(self.place_xy, z_pre, z_place)
        if found is None:
            return False, "place IK failed; adjust place_xy"
        pre, place, _ = found
        ok = self.execute(pre) and self.execute(place)
        return self._result(ok, "at place pose (now open the gripper)")

    def _panned_scan(self, direction: int) -> List[float]:
        joints = list(self.search_joints)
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
