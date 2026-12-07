"""Runs ON THE TURTLEBOT3 RASPBERRY PI (arm + wrist camera USB are plugged in here).

Start the TB3 base separately first, as in the course labs:
    ros2 launch turtlebot3_bringup robot.launch.py
Then:
    ros2 launch mobile_manipulation robot_bringup.launch.py
(defaults: arm on the BACK, mount_x:=-0.12 mount_yaw:=3.14159; front mount: mount_x:=0.12 mount_yaw:=0.0)

This is the team's existing arm bringup (so101_bringup/follower_split.launch.py,
the same one follower_moveit_demo uses: arm_trajectory_controller +
gripper_controller), with what the mobile robot adds:
  - frame_prefix "follower/" so the arm's base_link doesn't clash with the
    TB3 base_link (MoveIt's model stays unprefixed; see so101_arm_planner ik_frame).
  - Static TF base_link -> follower/base_link (the measured arm mount).
  - Wrist camera only (gscam). Its images carry frame_id
    "wrist_camera_optical_frame", so an identity TF links that name to the
    prefixed URDF frame follower/wrist_camera_optical_frame.
  - Optional LiDAR filter (use_scan_filter, off by default). The Pi only runs the
    stock TB3 stack, so mission.launch.py runs the filter on the laptop instead.
move_group runs on the laptop (mission.launch.py).
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _static_tf(name, parent, child, xyz=("0", "0", "0"), yaw="0", condition=None):
    return Node(
        package="tf2_ros", executable="static_transform_publisher", name=name,
        arguments=["--x", xyz[0], "--y", xyz[1], "--z", xyz[2],
                   "--roll", "0", "--pitch", "0", "--yaw", yaw,
                   "--frame-id", parent, "--child-frame-id", child],
        condition=condition,
    )


def generate_launch_description():
    bringup = get_package_share_directory("so101_bringup")
    pkg = get_package_share_directory("mobile_manipulation")
    lc = LaunchConfiguration

    follower = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(bringup, "launch", "follower_split.launch.py")),
        launch_arguments={
            "namespace": "follower",
            "frame_prefix": "follower/",
            "hardware_type": lc("hardware_type"),
            "usb_port": lc("usb_port"),
            "joint_config_file": lc("joint_config_file"),
            "arm_controller": "arm_trajectory_controller",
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
    # mount_yaw = 0 for a front-mounted arm, 3.14159 for a back-mounted arm (default).
    mount_tf = _static_tf("arm_mount_tf", "base_link", "follower/base_link",
                          (lc("mount_x"), lc("mount_y"), lc("mount_z")), lc("mount_yaw"))
    camera_alias_tf = _static_tf("wrist_camera_frame_alias",
                                 "follower/wrist_camera_optical_frame",
                                 "wrist_camera_optical_frame",
                                 condition=IfCondition(lc("use_camera")))

    scan_filter = Node(
        package="laser_filters",
        executable="scan_to_scan_filter_chain",
        name="scan_to_scan_filter_chain",
        parameters=[lc("scan_filter_config")],
        remappings=[("scan", "/scan"), ("scan_filtered", "/scan_filtered")],
        condition=IfCondition(lc("use_scan_filter")),
    )

    return LaunchDescription([
        DeclareLaunchArgument("hardware_type", default_value="real"),  # real | mock
        DeclareLaunchArgument("usb_port", default_value="/dev/so101_follower"),
        DeclareLaunchArgument("joint_config_file", default_value=""),
        DeclareLaunchArgument("use_camera", default_value="true"),
        DeclareLaunchArgument(
            "cameras_config",
            default_value=os.path.join(pkg, "config", "wrist_camera_only.yaml")),
        DeclareLaunchArgument("mount_x", default_value="-0.12",
                              description="TUNE (m); negative = behind base_link (back mount)"),
        DeclareLaunchArgument("mount_y", default_value="0.0", description="TUNE (m)"),
        DeclareLaunchArgument("mount_z", default_value="0.0", description="TUNE (m)"),
        DeclareLaunchArgument("mount_yaw", default_value="3.14159",
                              description="0 = front mount, 3.14159 = back mount (default)"),
        DeclareLaunchArgument("use_scan_filter", default_value="false",
                              description="normally false: mission.launch.py filters on the laptop"),
        DeclareLaunchArgument(
            "scan_filter_config",
            default_value=os.path.join(pkg, "config", "laser_filter.yaml")),
        follower,
        cameras,
        mount_tf,
        camera_alias_tf,
        scan_filter,
    ])
