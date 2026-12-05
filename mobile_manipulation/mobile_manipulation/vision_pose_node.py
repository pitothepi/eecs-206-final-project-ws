"""Perception & 3D pose node: pixel centroid (u, v) [+ depth] -> TF of the target.

Inputs
  camera_info_topic (sensor_msgs/CameraInfo)   intrinsics fx, fy, cx, cy from K
  centroid_topic    (geometry_msgs/PointStamped) x = u [px], y = v [px],
                                                 z = depth Z [m] along the optical
                                                 axis, or <= 0 if unknown

Output
  TF  camera_frame -> child_frame   (default wrist_camera_optical_frame -> block)

Back-projection (pinhole, ROS optical frame):
    X = (u - cx) * Z / fx,   Y = (v - cy) * Z / fy

The SO-101 wrist camera is plain RGB, so normally there is no depth. When
z <= 0 the node finds Z by intersecting the pixel ray with the plane of the
object's center (z = block_height / 2 in floor_frame; for the ball, its
diameter / 2), since the object is always on the floor.

Note: block_perception/block_pose_node already does HSV detection + this
projection in one node and is what mission.launch.py runs. Use this node when
another detector publishes only a pixel centroid.

Why a dynamic TF and not StaticTransformBroadcaster: the target moves relative
to the camera every time the arm or base moves. A static transform is latched
forever with one value, so the consumers (BlockLocator, the arm planner) could
never tell a fresh detection from an old one. Set use_static_broadcaster:=true
only for a camera and object that never move.
"""

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped, TransformStamped
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo
from tf2_ros import (Buffer, StaticTransformBroadcaster, TransformBroadcaster,
                     TransformException, TransformListener)

from mobile_manipulation.geometry import backproject, depth_from_plane, quat_to_matrix


class VisionPoseNode(Node):
    def __init__(self):
        super().__init__("vision_pose_node")
        p = self.declare_parameter
        self.camera_info_topic = p("camera_info_topic", "/follower/camera_info").value
        self.centroid_topic = p("centroid_topic", "/vision/target_centroid").value
        # Repo camera frame (so101_gs_cam.yaml). The roadmap's
        # camera_color_optical_frame is a RealSense name and does not exist here.
        self.camera_frame = p("camera_frame", "wrist_camera_optical_frame").value
        # "block" is what state_machine / so101_arm_planner look up.
        self.child_frame = p("child_frame", "block").value
        self.floor_frame = p("floor_frame", "base_footprint").value
        self.block_height = float(p("block_height", 0.065).value)  # ball diameter
        self.min_depth = float(p("min_depth", 0.05).value)
        self.max_depth = float(p("max_depth", 3.0).value)
        self.use_static = bool(p("use_static_broadcaster", False).value)

        self._K = None  # (fx, fy, cx, cy)
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)
        self._br = StaticTransformBroadcaster(self) if self.use_static else TransformBroadcaster(self)

        self.create_subscription(CameraInfo, self.camera_info_topic, self._on_info,
                                 qos_profile_sensor_data)
        self.create_subscription(PointStamped, self.centroid_topic, self._on_centroid, 10)
        self.get_logger().info(
            f"vision_pose_node: {self.centroid_topic} + {self.camera_info_topic} -> "
            f"TF {self.camera_frame} -> {self.child_frame} "
            f"({'static' if self.use_static else 'dynamic'})")

    def _on_info(self, msg: CameraInfo):
        fx, fy, cx, cy = msg.k[0], msg.k[4], msg.k[2], msg.k[5]
        if fx <= 0.0 or fy <= 0.0:
            self.get_logger().warn("CameraInfo has no intrinsics (is the camera calibrated?)",
                                   throttle_duration_sec=5.0)
            return
        if self._K is None:
            self.get_logger().info(f"Intrinsics fx={fx:.1f} fy={fy:.1f} cx={cx:.1f} cy={cy:.1f}")
        self._K = (fx, fy, cx, cy)

    def _floor_depth(self, u, v, stamp):
        """Depth along the optical axis to the block-center plane, or None."""
        try:
            tf = self._tf_buffer.lookup_transform(self.floor_frame, self.camera_frame, stamp)
        except TransformException:
            try:  # fall back to the latest transform
                tf = self._tf_buffer.lookup_transform(self.floor_frame, self.camera_frame, Time())
            except TransformException as e:
                self.get_logger().warn(f"No TF {self.floor_frame} <- {self.camera_frame}: {e}",
                                       throttle_duration_sec=2.0)
                return None
        q = tf.transform.rotation
        t = tf.transform.translation
        fx, fy, cx, cy = self._K
        return depth_from_plane(u, v, fx, fy, cx, cy,
                                quat_to_matrix((q.x, q.y, q.z, q.w)),
                                np.array([t.x, t.y, t.z]),
                                self.block_height / 2.0)

    def _on_centroid(self, msg: PointStamped):
        if self._K is None:
            self.get_logger().warn("Waiting for CameraInfo", throttle_duration_sec=5.0)
            return
        u, v, depth = msg.point.x, msg.point.y, msg.point.z
        stamp = Time.from_msg(msg.header.stamp)
        if stamp.nanoseconds == 0:
            stamp = self.get_clock().now()

        if depth <= 0.0:
            depth = self._floor_depth(u, v, stamp)
            if depth is None:
                return
        if not (self.min_depth <= depth <= self.max_depth):
            self.get_logger().warn(f"Depth {depth:.2f} m out of range, ignoring",
                                   throttle_duration_sec=2.0)
            return

        fx, fy, cx, cy = self._K
        X, Y, Z = backproject(u, v, depth, fx, fy, cx, cy)

        tf = TransformStamped()
        tf.header.stamp = stamp.to_msg()
        tf.header.frame_id = msg.header.frame_id or self.camera_frame
        tf.child_frame_id = self.child_frame
        tf.transform.translation.x, tf.transform.translation.y = X, Y
        tf.transform.translation.z = Z
        tf.transform.rotation.w = 1.0
        self._br.sendTransform(tf)


def main(args=None):
    rclpy.init(args=args)
    node = VisionPoseNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
