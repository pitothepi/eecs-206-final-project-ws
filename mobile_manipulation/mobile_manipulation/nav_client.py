"""Blocking NavigateToPose client that lives on the caller's node.

The PDF version created a separate, never-spun Node, so its callbacks could
never fire. Here the ActionClient is attached to the mission node and its
futures are resolved by that node's MultiThreadedExecutor while the mission
worker thread waits on Events.
"""

import threading
import time

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.callback_groups import CallbackGroup
from rclpy.node import Node

from mobile_manipulation.geometry import yaw_to_quat


class NavClient:
    def __init__(self, node: Node, cb_group: CallbackGroup,
                 action_name: str = "navigate_to_pose"):
        self._node = node
        self._client = ActionClient(node, NavigateToPose, action_name,
                                    callback_group=cb_group)
        self._lock = threading.Lock()
        self._goal_handle = None
        self._last_fb_log = 0.0

    def wait_ready(self, timeout_sec: float = 10.0) -> bool:
        return self._client.wait_for_server(timeout_sec=timeout_sec)

    def make_pose(self, x: float, y: float, yaw: float, frame: str = "map") -> PoseStamped:
        p = PoseStamped()
        p.header.frame_id = frame
        p.header.stamp = self._node.get_clock().now().to_msg()
        p.pose.position.x, p.pose.position.y = float(x), float(y)
        (p.pose.orientation.x, p.pose.orientation.y,
         p.pose.orientation.z, p.pose.orientation.w) = yaw_to_quat(yaw)
        return p

    def _feedback_cb(self, fb_msg):
        now = time.monotonic()
        if now - self._last_fb_log > 2.0:
            self._last_fb_log = now
            self._node.get_logger().info(
                f"Nav2: {fb_msg.feedback.distance_remaining:.2f} m remaining")

    def go(self, x: float, y: float, yaw: float, frame: str = "map",
           timeout_sec: float = 120.0, label: str = "nav") -> bool:
        """Drive to (x, y, yaw). Returns True only on STATUS_SUCCEEDED."""
        if not self._client.wait_for_server(timeout_sec=5.0):
            self._node.get_logger().error("Nav2 navigate_to_pose server unavailable")
            return False

        goal = NavigateToPose.Goal()
        goal.pose = self.make_pose(x, y, yaw, frame)
        self._node.get_logger().info(f"{label}: goal ({x:.2f}, {y:.2f}, yaw {yaw:.2f}) in {frame}")

        accepted = threading.Event()
        send_future = self._client.send_goal_async(goal, feedback_callback=self._feedback_cb)
        send_future.add_done_callback(lambda _f: accepted.set())
        if not accepted.wait(10.0):
            self._node.get_logger().error(f"{label}: no goal response")
            return False
        handle = send_future.result()
        if handle is None or not handle.accepted:
            self._node.get_logger().error(f"{label}: goal rejected")
            return False

        with self._lock:
            self._goal_handle = handle
        finished = threading.Event()
        result_future = handle.get_result_async()
        result_future.add_done_callback(lambda _f: finished.set())
        ok = finished.wait(timeout_sec)
        with self._lock:
            self._goal_handle = None

        if not ok:
            self._node.get_logger().error(f"{label}: timeout after {timeout_sec:.0f}s, canceling")
            handle.cancel_goal_async()
            return False
        status = result_future.result().status
        success = status == GoalStatus.STATUS_SUCCEEDED
        log = self._node.get_logger().info if success else self._node.get_logger().error
        log(f"{label}: finished with status {status}")
        return success

    def cancel(self):
        """Cancel the active goal (safe to call from any thread)."""
        with self._lock:
            handle = self._goal_handle
        if handle is not None:
            handle.cancel_goal_async()
