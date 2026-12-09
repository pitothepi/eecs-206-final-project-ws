"""Preview / test the arm's MoveIt world without the full mission.

Starts move_group, MoveIt RViz and so101_arm_planner (which adds the floor, the
trailer and any body_boxes to the planning scene on startup; it only moves the arm
when one of its services is called). RViz shows the scene under MotionPlanning >
Scene Geometry; RobotModel > Collision Enabled shows the collision boxes.

  ros2 launch mobile_manipulation arm_scene.launch.py
  ros2 launch mobile_manipulation arm_scene.launch.py floor_z:=0.0      # arm on a bench
  ros2 launch mobile_manipulation arm_scene.launch.py use_move_group:=false  # move_group already up

Don't run it next to mission.launch.py (that already runs the planner and move_group).
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _setup(context):
    def lc(name):
        return LaunchConfiguration(name).perform(context)

    moveit = os.path.join(get_package_share_directory("so101_moveit_config"), "launch")
    params = lc("pipeline_params") or os.path.join(
        get_package_share_directory("mobile_manipulation"), "config", "pipeline.yaml")
    actions = []
    if lc("use_move_group").lower() == "true":
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(moveit, "move_group.launch.py")),
            launch_arguments={"namespace": "follower", "variant": "follower"}.items()))
    if lc("use_rviz").lower() == "true":
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(moveit, "moveit_rviz.launch.py")),
            launch_arguments={"namespace": "follower", "variant": "follower"}.items()))
    # Floor height from a fixed number, not TF, so this works without the TurtleBot.
    actions.append(Node(
        package="mobile_manipulation", executable="so101_arm_planner",
        name="so101_arm_planner", output="screen",
        parameters=[params, {"floor_frame": "", "bench_floor_z": float(lc("floor_z")),
                             "arm_base_frame": "base_link"}]))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("floor_z", default_value="-0.0216",
                              description="floor height in the arm base frame (m); "
                                          "-0.0216 = arm on the robot (mount_z 0.0116 above TB3 base_link, "
                                          "itself 0.010 above the floor), 0.0 = bench"),
        DeclareLaunchArgument("use_move_group", default_value="true"),
        DeclareLaunchArgument("use_rviz", default_value="true"),
        DeclareLaunchArgument("pipeline_params", default_value=""),
        OpaqueFunction(function=_setup),
    ])
