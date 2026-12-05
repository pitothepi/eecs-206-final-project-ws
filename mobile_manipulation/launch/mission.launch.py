"""Runs ON THE LAPTOP.

    ros2 launch mobile_manipulation mission.launch.py map:=$HOME/maps/lab_map.yaml
    ros2 service call /start_mission std_srvs/srv/Trigger

Starts:
  - Nav2 (turtlebot3_navigation2, burger params) with a patched param file:
    footprint polygon instead of robot_radius (TB3 + caster platform + tucked
    arm), tighter goal tolerances, optional reversing for a back-mounted arm,
    optional filtered laser topic.
  - image_transport republisher: /follower/image_raw/compressed -> /follower/image_relay
    (we must NOT subscribe to the Pi's raw 1080p topic over Wi-Fi).
  - block_perception/block_pose_node (floor plane = vision_target_frame).
  - so101_kinematics/cartesian_motion_node (unless it runs on the Pi).
  - mobile_manipulation/mission_node, and RViz with the mission view.

Mode (full | arm_only | nav_only) is a mission_node parameter, e.g.
    ros2 launch mobile_manipulation mission.launch.py mode:=nav_only use_vision:=false
"""

import os
import tempfile

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from mobile_manipulation.nav2_params import find_burger_params, write_patched_params


def _nav2(context):
    lc = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    if lc("use_nav2").lower() != "true":
        return []
    tb3_nav = get_package_share_directory("turtlebot3_navigation2")
    src = lc("nav2_params") or find_burger_params(tb3_nav, os.environ.get("ROS_DISTRO", ""))
    out = write_patched_params(
        src,
        os.path.join(tempfile.gettempdir(), "mobile_manipulation_nav2_params.yaml"),
        footprint=lc("footprint"),
        xy_tol=float(lc("xy_goal_tolerance")),
        yaw_tol=float(lc("yaw_goal_tolerance")),
        min_vel_x=-0.10 if lc("allow_reverse").lower() == "true" else None,
        scan_topic=lc("scan_topic"),
    )
    return [IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(tb3_nav, "launch", "navigation2.launch.py")),
        launch_arguments={
            "map": lc("map"),
            "params_file": out,
            "use_sim_time": lc("use_sim_time"),
            "use_rviz": "false",  # we start our own RViz below
        }.items(),
    )]


# Launch args that override mission.yaml only when given (empty = keep yaml value).
MISSION_OVERRIDES = ["mode", "require_localization", "set_initial_pose", "initial_pose",
                     "use_fake_block", "fake_block_xy", "drop_pose", "p_des"]


def _mission(context):
    lc = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    overrides = {"use_sim_time": lc("use_sim_time").lower() == "true"}
    for name in MISSION_OVERRIDES:
        value = lc(name).strip()
        if value:
            overrides[name] = yaml.safe_load(value)  # "true" -> bool, "[1, 2]" -> list
    for key in ("initial_pose", "fake_block_xy", "drop_pose", "p_des"):
        if key in overrides:
            overrides[key] = [float(v) for v in overrides[key]]
    return [Node(
        package="mobile_manipulation",
        executable="mission_node",
        name="mission_node",
        output="screen",
        parameters=[lc("mission_params"), overrides],
    )]


def generate_launch_description():
    pkg = get_package_share_directory("mobile_manipulation")
    vision_params = os.path.join(
        get_package_share_directory("block_perception"), "config", "block_pose_green.yaml")
    lc = LaunchConfiguration
    sim = {"use_sim_time": lc("use_sim_time")}

    republish = Node(
        package="image_transport",
        executable="republish",
        name="wrist_image_republish",
        arguments=["compressed", "raw"],
        remappings=[
            ("in/compressed", "/follower/image_raw/compressed"),
            ("out", "/follower/image_relay"),
        ],
        condition=IfCondition(lc("use_vision")),
    )

    vision = Node(
        package="block_perception",
        executable="block_pose_node",
        name="block_pose_node",
        output="screen",
        parameters=[vision_params, sim, {
            "image_topic": "/follower/image_relay",
            "camera_info_topic": "/follower/camera_info",
            "target_frame": lc("vision_target_frame"),
            "block_height": lc("block_height"),
        }],
        condition=IfCondition(lc("use_vision")),
    )

    motion = Node(
        package="so101_kinematics",
        executable="cartesian_motion_node",
        name="cartesian_motion_node",
        output="screen",
        parameters=[sim, {"base_frame": "follower/base_link"}],
        condition=IfCondition(lc("run_motion_node")),
    )

    mission = OpaqueFunction(function=_mission)

    rviz = Node(
        package="rviz2",
        executable="rviz2",
        name="mission_rviz",
        arguments=["-d", os.path.join(pkg, "rviz", "mission.rviz")],
        parameters=[sim],
        condition=IfCondition(lc("use_rviz")),
    )

    return LaunchDescription([
        DeclareLaunchArgument("map", default_value=os.path.expanduser("~/maps/lab_map.yaml")),
        DeclareLaunchArgument("mode", default_value="",
                              description="full | arm_only | nav_only (empty = mission.yaml)"),
        DeclareLaunchArgument("set_initial_pose", default_value=""),
        DeclareLaunchArgument("initial_pose", default_value="", description="[x, y, yaw]"),
        DeclareLaunchArgument("use_fake_block", default_value=""),
        DeclareLaunchArgument("fake_block_xy", default_value="", description="[x, y]"),
        DeclareLaunchArgument("drop_pose", default_value="", description="[x, y, yaw]"),
        DeclareLaunchArgument("p_des", default_value="",
                              description="[x, y]; negative x for a back-mounted arm"),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        DeclareLaunchArgument("use_nav2", default_value="true"),
        DeclareLaunchArgument("use_vision", default_value="true"),
        DeclareLaunchArgument("use_rviz", default_value="true"),
        DeclareLaunchArgument("run_motion_node", default_value="true",
                              description="false if cartesian_motion_node runs on the Pi"),
        DeclareLaunchArgument("require_localization", default_value="",
                              description="false for SLAM/sim without AMCL (empty = yaml)"),
        DeclareLaunchArgument("nav2_params", default_value="",
                              description="base Nav2 params (default: TB3 burger.yaml)"),
        DeclareLaunchArgument(
            "footprint",
            default_value="[[0.40, 0.13], [0.40, -0.13], [-0.12, -0.13], [-0.12, 0.13]]",
            description="TUNE: TB3 + caster platform + tucked arm, in base_footprint (m)"),
        DeclareLaunchArgument("xy_goal_tolerance", default_value="0.05"),
        DeclareLaunchArgument("yaw_goal_tolerance", default_value="0.10"),
        DeclareLaunchArgument("allow_reverse", default_value="false",
                              description="true for a back-mounted arm"),
        DeclareLaunchArgument("scan_topic", default_value="scan",
                              description="scan_filtered if the Pi runs the laser filter"),
        DeclareLaunchArgument("vision_target_frame", default_value="base_footprint",
                              description="floor-plane frame; follower/base_link for bench tests"),
        DeclareLaunchArgument("block_height", default_value="0.025"),
        DeclareLaunchArgument("mission_params",
                              default_value=os.path.join(pkg, "config", "mission.yaml")),
        OpaqueFunction(function=_nav2),
        republish,
        vision,
        motion,
        mission,
        rviz,
    ])
