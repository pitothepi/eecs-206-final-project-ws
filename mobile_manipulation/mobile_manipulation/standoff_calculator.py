"""Standoff calculator & Nav2 client.

Looks up the target (TF frame ``target_frame``, default ``block``) in ``map``,
computes a parking goal ``d_standoff`` back from it along the robot->target
line, facing it, and sends that goal to Nav2 (nav2_msgs/action/NavigateToPose):

    theta  = atan2(y_obj - y_robot, x_obj - x_robot)
    x_goal = x_obj - d_standoff * cos(theta)
    y_goal = y_obj - d_standoff * sin(theta)
    yaw    = theta                      (facing the target)

Why not drive to (x_obj, y_obj)? The goal would be inside the target (and, for
anything tall enough for the LiDAR to see, inside a lethal costmap cell), and
the arm needs the target at a fixed reachable spot in front of the base anyway.
(The 6.5 cm ball itself is below the Burger's LDS plane, so the costmap usually
does not see it; d_standoff is about arm reach.)

For an arm mounted on the BACK, set arm_on_back:=true: the goal is then on the
far side of the line and the robot faces away from the target.

Standalone node (TurtleBot-only testing):
    ros2 run mobile_manipulation standoff_calculator
    ros2 service call /standoff_calculator/compute  std_srvs/srv/Trigger   # goal only
    ros2 service call /standoff_calculator/approach std_srvs/srv/Trigger   # goal + drive
The goal is also published on ~/goal (PoseStamped) for RViz.

state_machine.py imports StandoffCalculator and does the same steps itself.
"""

import math
from typing import Optional, Tuple

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener

from mobile_manipulation.block_locator import BlockLocator
from mobile_manipulation.geometry import standoff_along_line, yaw_to_quat
from mobile_manipulation.nav_client import NavClient

Pose2D = Tuple[float, float, float]


class StandoffCalculator:
    """TF lookups + standoff math. Holds no ROS entities of its own."""

    def __init__(self, node: Node, tf_buffer: Buffer, map_frame: str = "map",
                 robot_frame: str = "base_footprint", d_standoff: float = 0.40,
                 arm_on_back: bool = False):
        self._node = node
        self._tf = tf_buffer
        self.map_frame = map_frame
        self.robot_frame = robot_frame
        self.d_standoff = abs(float(d_standoff))
        self.arm_on_back = bool(arm_on_back)

    def robot_xy(self) -> Optional[Tuple[float, float]]:
        try:
            tf = self._tf.lookup_transform(self.map_frame, self.robot_frame, Time())
        except TransformException as e:
            self._node.get_logger().error(f"No robot pose ({self.map_frame} <- "
                                          f"{self.robot_frame}): {e}")
            return None
        return tf.transform.translation.x, tf.transform.translation.y

    def compute(self, target_xy, robot_xy=None, distance=None,
                face_front=False) -> Optional[Pose2D]:
        """Standoff goal (x, y, yaw) in map_frame for a target at target_xy.

        distance overrides d_standoff (e.g. the staging distance). face_front
        makes the goal face the target even with arm_on_back (the robot then
        turns around in place before the final approach).
        """
        if robot_xy is None:
            robot_xy = self.robot_xy()
            if robot_xy is None:
                return None
        d = abs(float(distance)) if distance is not None else self.d_standoff
        if self.arm_on_back and not face_front:
            d = -d
        x, y, yaw = standoff_along_line(target_xy, robot_xy, d)
        dist = math.hypot(target_xy[0] - robot_xy[0], target_xy[1] - robot_xy[1])
        self._node.get_logger().info(
            f"Standoff: target ({target_xy[0]:.2f}, {target_xy[1]:.2f}), robot "
            f"({robot_xy[0]:.2f}, {robot_xy[1]:.2f}), {dist:.2f} m away -> goal "
            f"({x:.2f}, {y:.2f}, yaw {math.degrees(yaw):.0f} deg)")
        return x, y, yaw

    def to_pose_stamped(self, goal: Pose2D) -> PoseStamped:
        p = PoseStamped()
        p.header.frame_id = self.map_frame
        p.header.stamp = self._node.get_clock().now().to_msg()
        p.pose.position.x, p.pose.position.y = float(goal[0]), float(goal[1])
        (p.pose.orientation.x, p.pose.orientation.y,
         p.pose.orientation.z, p.pose.orientation.w) = yaw_to_quat(goal[2])
        return p


class StandoffCalculatorNode(Node):
    def __init__(self):
        super().__init__("standoff_calculator")
        p = self.declare_parameter
        self.map_frame = p("map_frame", "map").value
        self.target_frame = p("target_frame", "block").value
        self.nav_timeout = float(p("nav_timeout_sec", 120.0).value)
        self.locate_duration = float(p("locate_duration_sec", 1.5).value)
        self.locate_max_spread = float(p("locate_max_spread", 0.05).value)

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)
        self._calc = StandoffCalculator(
            self, self._tf_buffer, self.map_frame,
            p("robot_frame", "base_footprint").value,
            p("d_standoff", 0.40).value, p("arm_on_back", False).value)
        self._locator = BlockLocator(self, self._tf_buffer, self.target_frame,
                                     float(p("target_max_age_sec", 1.0).value))

        cb = ReentrantCallbackGroup()
        self._nav = NavClient(self, cb, p("nav_action", "navigate_to_pose").value)
        self._goal_pub = self.create_publisher(PoseStamped, "~/goal", 10)
        self.create_service(Trigger, "~/compute", self._srv_compute, callback_group=cb)
        self.create_service(Trigger, "~/approach", self._srv_approach, callback_group=cb)
        self.get_logger().info("standoff_calculator ready: ~/compute, ~/approach")

    def _goal(self) -> Optional[Pose2D]:
        target = self._locator.locate(self.map_frame, self.locate_duration,
                                      max_spread=self.locate_max_spread)
        if target is None:
            return None
        goal = self._calc.compute((target[0], target[1]))
        if goal is not None:
            self._goal_pub.publish(self._calc.to_pose_stamped(goal))
        return goal

    def _srv_compute(self, _req, res):
        goal = self._goal()
        res.success = goal is not None
        res.message = (f"goal {goal[0]:.3f} {goal[1]:.3f} {goal[2]:.3f}" if goal
                       else f"target '{self.target_frame}' not found in {self.map_frame}")
        return res

    def _srv_approach(self, _req, res):
        goal = self._goal()
        if goal is None:
            res.success, res.message = False, "no standoff goal (target not visible?)"
            return res
        res.success = self._nav.go(*goal, frame=self.map_frame,
                                   timeout_sec=self.nav_timeout, label="approach")
        res.message = "arrived" if res.success else "Nav2 failed"
        return res


def main(args=None):
    rclpy.init(args=args)
    node = StandoffCalculatorNode()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node._nav.cancel()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
