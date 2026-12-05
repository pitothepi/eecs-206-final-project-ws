"""Blocking wrappers around cartesian_motion_node's services.

so101_kinematics/cartesian_motion_node provides:
  /go_to_pose    (so101_kinematics_msgs/srv/GoToPose)   -- IK + plan + execute
  /go_to_joints  (so101_kinematics_msgs/srv/GoToJoints) -- joint-space plan + execute
Both return only after the trajectory has finished.

Call these from a worker thread; the node's executor must be spinning in
other threads (MultiThreadedExecutor) for the futures to complete.
"""

import threading
from typing import Dict, Sequence

from geometry_msgs.msg import PoseStamped
from rclpy.callback_groups import CallbackGroup
from rclpy.node import Node

from so101_kinematics_msgs.srv import GoToJoints, GoToPose


class ArmError(RuntimeError):
    pass


class ArmClient:
    def __init__(self, node: Node, cb_group: CallbackGroup, base_frame: str,
                 pose_service: str = "/go_to_pose",
                 joints_service: str = "/go_to_joints",
                 call_timeout_sec: float = 30.0,
                 default_duration: float = 3.0,
                 gripper_duration: float = 1.0):
        self._node = node
        self.base_frame = base_frame
        self._timeout = call_timeout_sec
        # Safety: cartesian_motion_node treats duration=0 as "auto from joint
        # speed", which can be fast. Every move gets at least these durations.
        self.default_duration = float(default_duration)
        self.gripper_duration = float(gripper_duration)
        self._pose_cli = node.create_client(GoToPose, pose_service, callback_group=cb_group)
        self._joints_cli = node.create_client(
            GoToJoints, joints_service, callback_group=cb_group)

    def wait_ready(self, timeout_sec: float = 10.0) -> bool:
        return (self._pose_cli.wait_for_service(timeout_sec=timeout_sec)
                and self._joints_cli.wait_for_service(timeout_sec=timeout_sec))

    def _call(self, client, request, label: str):
        if not client.wait_for_service(timeout_sec=5.0):
            raise ArmError(f"{label}: service {client.srv_name} unavailable")
        done = threading.Event()
        future = client.call_async(request)
        future.add_done_callback(lambda _f: done.set())
        if not done.wait(self._timeout):
            raise ArmError(f"{label}: no response within {self._timeout:.0f}s")
        res = future.result()
        if res is None or not res.success:
            raise ArmError(f"{label}: {res.message if res else 'no result'}")
        self._node.get_logger().info(f"{label}: {res.message}")

    def go_to_pose(self, xyz: Sequence[float], quat: Sequence[float],
                   strategy: str = "", duration: float = 0.0, label: str = "go_to_pose"):
        """Move the fingertip frame (gripper_frame_link) to xyz/quat in base_frame."""
        req = GoToPose.Request()
        ps = PoseStamped()
        ps.header.frame_id = self.base_frame
        ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = (float(v) for v in xyz)
        (ps.pose.orientation.x, ps.pose.orientation.y,
         ps.pose.orientation.z, ps.pose.orientation.w) = (float(v) for v in quat)
        req.target = ps
        req.strategy = strategy
        req.duration = float(duration) if duration > 0 else self.default_duration
        self._call(self._pose_cli, req, f"{label} -> ({xyz[0]:.3f}, {xyz[1]:.3f}, {xyz[2]:.3f})")

    def go_to_joints(self, joints: Dict[str, float], duration: float = 0.0,
                     label: str = "go_to_joints"):
        """Joint-space move; joints not listed keep their measured value."""
        req = GoToJoints.Request()
        req.joint_names = list(joints.keys())
        req.positions = [float(v) for v in joints.values()]
        req.duration = float(duration) if duration > 0 else self.default_duration
        self._call(self._joints_cli, req, label)

    def set_gripper(self, position: float, duration: float = 0.0, label: str = "gripper"):
        self.go_to_joints({"gripper": position},
                          duration=duration if duration > 0 else self.gripper_duration,
                          label=f"{label} -> {position:.2f}")
