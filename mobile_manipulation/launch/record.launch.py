"""Record a mission trial to a rosbag (run on the laptop).

    ros2 launch mobile_manipulation record.launch.py
    ros2 launch mobile_manipulation record.launch.py name:=trial03

Bags go to ~/bags/<name> (default: trial_<date>_<time>). Images are recorded
compressed only, to keep bags small. Stop with Ctrl-C. Replay later with
`ros2 bag play ~/bags/<name>` and rviz/mission.rviz for videos.
"""

import os
from datetime import datetime

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration

TOPICS = [
    "/tf", "/tf_static",
    "/scan", "/odom", "/amcl_pose", "/plan", "/cmd_vel", "/map",
    "/state_machine/state", "/state_machine/markers",
    "/follower/joint_states",
    "/follower/image_raw/compressed",
    # /block_detector/debug_image is raw 1080p (block_pose_node publishes it
    # without image_transport), so it is left out; replay the compressed
    # camera through block_pose_node to regenerate it if needed.
]


def _record(context):
    name = LaunchConfiguration("name").perform(context) or \
        datetime.now().strftime("trial_%Y%m%d_%H%M%S")
    out_dir = os.path.expanduser(LaunchConfiguration("bag_dir").perform(context))
    os.makedirs(out_dir, exist_ok=True)
    return [ExecuteProcess(
        cmd=["ros2", "bag", "record", "-o", os.path.join(out_dir, name), *TOPICS],
        output="screen",
    )]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("name", default_value=""),
        DeclareLaunchArgument("bag_dir", default_value="~/bags"),
        OpaqueFunction(function=_record),
    ])
