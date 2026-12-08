"""Full pipeline dry run with NO real hardware: Gazebo TurtleBot3 + mock arm + fake block.

Terminal 1 (simulated TurtleBot3 Burger in the standard world):
    export TURTLEBOT3_MODEL=burger
    ros2 launch turtlebot3_gazebo turtlebot3_world.launch.py
Terminal 2:
    ros2 launch mobile_manipulation dry_run.launch.py            # mode:=nav_only also works
Terminal 3:
    ros2 service call /state_machine/start std_srvs/srv/Trigger

The robot spawns at (-2.0, -0.5) in turtlebot3_world; that is passed to AMCL as
its initial pose. The fake block and drop-off spot sit in free space of that
world (between the pillars); move them with launch args. The mock arm
"executes" trajectories instantly, so arm states pass quickly.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression


def generate_launch_description():
    pkg = get_package_share_directory("mobile_manipulation")
    lc = LaunchConfiguration
    back = ["abs(float('", lc("mount_yaw"), "')) > 1.0"]

    robot = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(pkg, "launch", "robot_bringup.launch.py")),
        launch_arguments={
            "hardware_type": "mock",
            "use_camera": "false",
            "mount_x": lc("mount_x"),
            "mount_yaw": lc("mount_yaw"),
        }.items(),
    )

    pipeline = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(pkg, "launch", "mission.launch.py")),
        launch_arguments={
            "map": lc("map"),
            "mode": lc("mode"),
            "use_sim_time": "true",
            "use_vision": "false",
            "initial_pose": "[-2.0, -0.5, 0.0]",
            "fake_block_xy": PythonExpression(["'[", lc("block_x"), ", ", lc("block_y"), "]'"]),
            "drop_pose": PythonExpression(["'[", lc("drop_x"), ", ", lc("drop_y"), ", 0.0]'"]),
            "fake_person_xy": lc("fake_person_xy"),
            "arm_on_back": PythonExpression(["'true' if "] + back + [" else 'false'"]),
        }.items(),
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            "map",
            default_value=os.path.join(
                get_package_share_directory("turtlebot3_navigation2"), "map", "map.yaml")),
        DeclareLaunchArgument("mode", default_value="full"),
        DeclareLaunchArgument("block_x", default_value="-1.6"),
        DeclareLaunchArgument("block_y", default_value="0.5"),
        DeclareLaunchArgument("drop_x", default_value="0.55"),
        DeclareLaunchArgument("drop_y", default_value="-0.55"),
        DeclareLaunchArgument("fake_person_xy", default_value="[0.55, 0.55]",
                              description="fake person TF in map; \"\" = nobody (falls "
                                          "back to the drop-off pose)"),
        DeclareLaunchArgument("mount_x", default_value="-0.12"),
        DeclareLaunchArgument("mount_yaw", default_value="3.14159",
                              description="3.14159 = back-mounted arm (default), 0.0 = front"),
        robot,
        pipeline,
    ])
