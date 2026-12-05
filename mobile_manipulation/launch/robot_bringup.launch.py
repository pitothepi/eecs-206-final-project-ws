"""Runs ON THE TURTLEBOT3 RASPBERRY PI (arm + wrist camera USB are plugged in here).

Start the TB3 base separately first, as in the course labs:
    ros2 launch turtlebot3_bringup robot.launch.py
Then:
    ros2 launch mobile_manipulation robot_bringup.launch.py mount_x:=0.12 mount_z:=0.0 mount_yaw:=0.0

Starts:
  - SO-101 follower (ros2_control + robot_state_publisher) with frame_prefix
    "follower/" so its base_link does not clash with the TB3 base_link, and the
    6-joint forward_controller that cartesian_motion_node drives.
  - Wrist camera only (gscam). Its image is consumed on the laptop through the
    compressed transport; raw 1080p is far too big for Wi-Fi.
  - Static TF base_link -> follower/base_link (the measured arm mount).
  - Optionally cartesian_motion_node, if robokin/Placo runs well on the Pi.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    bringup = get_package_share_directory("so101_bringup")
    pkg = get_package_share_directory("mobile_manipulation")
    lc = LaunchConfiguration

    follower = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(bringup, "launch", "follower.launch.py")),
        launch_arguments={
            "namespace": "follower",
            "frame_prefix": "follower/",
            "hardware_type": lc("hardware_type"),
            "usb_port": lc("usb_port"),
            "joint_config_file": lc("joint_config_file"),
            "arm_controller": "forward_controller",
            "enable_wrist_cam": "true",
            "use_rviz": "false",
        }.items(),
    )

    cameras = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(bringup, "launch", "cameras.launch.py")),
        launch_arguments={"cameras_config": lc("cameras_config")}.items(),
        condition=IfCondition(lc("use_camera")),
    )

    # Arm mount: TB3 base_link -> SO-101 base. Measure with a tape measure.
    # mount_yaw = 0 for a front-mounted arm, 3.14159 for a back-mounted arm.
    mount_tf = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="arm_mount_tf",
        arguments=[
            "--x", lc("mount_x"), "--y", lc("mount_y"), "--z", lc("mount_z"),
            "--roll", "0", "--pitch", "0", "--yaw", lc("mount_yaw"),
            "--frame-id", "base_link", "--child-frame-id", "follower/base_link",
        ],
    )

    motion = Node(
        package="so101_kinematics",
        executable="cartesian_motion_node",
        name="cartesian_motion_node",
        output="screen",
        parameters=[{"base_frame": "follower/base_link"}],
        condition=IfCondition(lc("run_motion_node")),
    )

    # Optional: hide LiDAR angles blocked by the arm/platform. Publishes
    # /scan_filtered; then launch the laptop side with scan_topic:=scan_filtered.
    scan_filter = Node(
        package="laser_filters",
        executable="scan_to_scan_filter_chain",
        name="scan_to_scan_filter_chain",
        parameters=[lc("scan_filter_config")],
        remappings=[("scan", "/scan"), ("scan_filtered", "/scan_filtered")],
        condition=IfCondition(lc("use_scan_filter")),
    )

    return LaunchDescription([
        DeclareLaunchArgument("use_scan_filter", default_value="false"),
        DeclareLaunchArgument(
            "scan_filter_config",
            default_value=os.path.join(pkg, "config", "laser_filter.yaml")),
        DeclareLaunchArgument("hardware_type", default_value="real"),  # real | mock
        DeclareLaunchArgument("usb_port", default_value="/dev/so101_follower"),
        DeclareLaunchArgument("joint_config_file", default_value=""),
        DeclareLaunchArgument("use_camera", default_value="true"),
        DeclareLaunchArgument(
            "cameras_config",
            default_value=os.path.join(pkg, "config", "wrist_camera_only.yaml")),
        DeclareLaunchArgument("mount_x", default_value="0.12", description="TUNE (m)"),
        DeclareLaunchArgument("mount_y", default_value="0.0", description="TUNE (m)"),
        DeclareLaunchArgument("mount_z", default_value="0.0", description="TUNE (m)"),
        DeclareLaunchArgument("mount_yaw", default_value="0.0",
                              description="0 = front mount, 3.14159 = back mount"),
        DeclareLaunchArgument("run_motion_node", default_value="false",
                              description="true only if robokin/Placo works on the Pi"),
        follower,
        cameras,
        mount_tf,
        motion,
        scan_filter,
    ])
