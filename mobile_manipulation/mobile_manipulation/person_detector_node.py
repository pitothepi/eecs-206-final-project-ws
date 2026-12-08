"""Person detector: YOLO-World with the prompt "person" -> TF ``person``.

A subclass of block_perception's YoloWorldNode (the vision submodule is not
changed), so the camera model, undistortion, TF lookup at the image stamp and
ray / plane intersection are the same as for the plushie. What differs:

  * parameters from config/person_detector.yaml: prompt "person", TF child frame
    ``person``, box limits for a tall, large target (max_aspect 5, max_area_frac
    0.9, truncated boxes OK), 5 m range, 2 Hz;
  * the anchor pixel is the TOP CENTRE of the box (geometry.person_anchor), and
    the plane it is intersected with is at head height (person_height). In the
    carry pose the camera rarely sees the feet but sees the head from ~1.5 m.
    A 10 cm height error moves a 3 m estimate by ~0.2 m: fine for the standoff.
  * its own debug topics (/person_detector/...), so it can run next to the
    plushie detector, which hard-codes /block_detector/....

The held plushie covers the centre-right of the image in the carry pose; the
state machine's left / right views move a person into the clear part.

mission.launch.py starts it (use_person_detector). By hand:
    ros2 run mobile_manipulation person_detector_node --ros-args \\
        --params-file $(ros2 pkg prefix mobile_manipulation)/share/mobile_manipulation/config/person_detector.yaml \\
        -p image_topic:=/follower/image_relay -p camera_info_topic:=/follower/camera_info
Needs `pip install ultralytics` (as detector:=yolo does).
"""

import sys

import rclpy
from sensor_msgs.msg import Image

from block_perception.yolo_world_node import YoloWorldNode
from mobile_manipulation.geometry import person_anchor

NODE_NAME = "person_detector_node"


class PersonDetectorNode(YoloWorldNode):
    def __init__(self):
        super().__init__()  # node name comes from the __node remap (see main)
        self.person_height = float(self.declare_parameter("person_height", 1.65).value)
        # The base node intersects the anchor ray with z = block_height / 2.
        self.block_height = 2.0 * self.person_height
        self.debug_pub = self.create_publisher(Image, "/person_detector/debug_image", 10)
        self.yolo_debug_pub = self.create_publisher(
            Image, "/person_detector/yolo_debug_image", 10)
        self.get_logger().info(
            f"person_detector_node: '{self.target_class}' -> TF {self.block_frame}, "
            f"head plane at {self.person_height:.2f} m")

    def detect_block(self, bgr):
        det = super().detect_block(bgr)
        if det is None:
            return None
        _u, _v, area, contour = det
        pts = contour.reshape(-1, 2)
        x1, y1 = pts.min(axis=0)
        x2 = pts.max(axis=0)[0]
        anchor = person_anchor((x1, y1, x2), self.margin)
        if anchor is None:
            self.get_logger().warn("person's head is cut off at the top of the image",
                                   throttle_duration_sec=2.0)
            return None
        return anchor[0], anchor[1], area, contour


def main(args=None):
    args = list(sys.argv if args is None else args)
    # YoloWorldNode hard-codes its node name; rename it unless the launch file did,
    # so params keyed by person_detector_node apply and it never clashes with the
    # plushie detector.
    if not any(a.startswith("__node:=") or a.startswith("__name:=") for a in args):
        args += ["--ros-args", "-r", f"__node:={NODE_NAME}"]
    rclpy.init(args=args)
    node = PersonDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
