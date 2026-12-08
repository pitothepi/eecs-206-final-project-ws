"""Publish a fake ``block`` TF for testing without the camera.

Stands in for block_perception's block_pose_node. Unlike
``static_transform_publisher``, it re-stamps the transform with the current
time, so BlockLocator sees it as a fresh detection.

    ros2 run mobile_manipulation fake_block_publisher --ros-args \
        -p parent_frame:=map -p x:=1.5 -p y:=0.3 -p z:=0.0325

For an arm_only bench test use parent_frame:=follower/base_link and a point
in front of the arm, e.g. x:=0.2 y:=0.0 z:=0.0325.
"""

import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from tf2_ros import TransformBroadcaster


class FakeBlockPublisher(Node):
    def __init__(self):
        super().__init__("fake_block_publisher")
        self.declare_parameter("parent_frame", "map")
        self.declare_parameter("child_frame", "block")
        self.declare_parameter("x", 1.0)
        self.declare_parameter("y", 0.0)
        self.declare_parameter("z", 0.0325)  # center of a 6.5 cm ball
        self.declare_parameter("rate_hz", 5.0)
        self._br = TransformBroadcaster(self)
        self.create_timer(1.0 / float(self.get_parameter("rate_hz").value), self._tick)
        self.get_logger().info(
            f"Fake block at ({self._p('x')}, {self._p('y')}, {self._p('z')}) "
            f"in {self._p('parent_frame')}")

    def _p(self, name):
        return self.get_parameter(name).value

    def _tick(self):
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = self._p("parent_frame")
        t.child_frame_id = self._p("child_frame")
        t.transform.translation.x = float(self._p("x"))
        t.transform.translation.y = float(self._p("y"))
        t.transform.translation.z = float(self._p("z"))
        t.transform.rotation.w = 1.0
        self._br.sendTransform(t)


def main(args=None):
    rclpy.init(args=args)
    node = FakeBlockPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
