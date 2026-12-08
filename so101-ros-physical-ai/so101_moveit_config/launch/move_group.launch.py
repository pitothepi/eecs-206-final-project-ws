import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from moveit_configs_utils import MoveItConfigsBuilder

# The config files use the MoveIt >= 2.6 (Jazzy) pipeline format: planning_plugins,
# request_adapters and response_adapters as lists, default_planning_request_adapters/*
# names. Humble's MoveIt 2.5 wants planning_plugin and request_adapters as single
# strings, under default_planner_request_adapters/*, and has no response adapters
# (time parameterization is a request adapter there; move_group validates and
# publishes the path itself).
_HUMBLE_REQUEST_ADAPTER = {
    "default_planning_request_adapters/ResolveConstraintFrames":
        "default_planner_request_adapters/ResolveConstraintFrames",
    "default_planning_request_adapters/ValidateWorkspaceBounds":
        "default_planner_request_adapters/FixWorkspaceBounds",
    "default_planning_request_adapters/CheckStartStateBounds":
        "default_planner_request_adapters/FixStartStateBounds",
    "default_planning_request_adapters/CheckStartStateCollision":
        "default_planner_request_adapters/FixStartStateCollision",
}
_TIME_PARAM = "default_planning_response_adapters/AddTimeOptimalParameterization"


def _to_humble_pipelines(pipelines):
    for name in pipelines.get("planning_pipelines", []):
        cfg = pipelines.get(name)
        if not isinstance(cfg, dict) or "planning_plugins" not in cfg:
            continue
        cfg["planning_plugin"] = cfg.pop("planning_plugins")[0]
        adapters = [_HUMBLE_REQUEST_ADAPTER[a] for a in cfg.get("request_adapters", [])
                    if a in _HUMBLE_REQUEST_ADAPTER]
        if _TIME_PARAM in cfg.pop("response_adapters", []):
            adapters.insert(0, "default_planner_request_adapters/AddTimeOptimalParameterization")
        cfg["request_adapters"] = " ".join(adapters)


def generate_launch_description():
    namespace = LaunchConfiguration("namespace")
    use_sim_time = LaunchConfiguration("use_sim_time")
    variant = LaunchConfiguration("variant")

    xacro_path = os.path.join(
        get_package_share_directory("so101_description"),
        "urdf",
        "so101_arm.urdf.xacro",
    )

    moveit_config = (
        MoveItConfigsBuilder("so101_arm", package_name="so101_moveit_config")
        .robot_description(
            file_path=xacro_path,
            mappings={
                "variant": variant,
                "use_ros2_control": "false",
                # Wrist camera + bracket collision boxes, so IK keeps them clear.
                # Pose = follower_split.launch.py defaults (CAD).
                "enable_wrist_cam": "true",
                "cam_wrist_xyz": "0.002669 0.068404 -0.004105",
                "cam_wrist_rpy": "-1.570796 1.134464 -1.570796",
            },
        )
        .robot_description_semantic() # uses your SRDF in so101_moveit_config
        .robot_description_kinematics()
        .planning_pipelines(pipelines=["ompl", "pilz_industrial_motion_planner"])
        .pilz_cartesian_limits(
            file_path="config/pilz_cartesian_limits.yaml"
        )
        .joint_limits()
        .trajectory_execution(
            file_path="config/moveit_controllers.yaml",
            moveit_manage_controllers=False, # don't let MoveIt switch controllers
        )
        .to_moveit_configs()
    )
    if os.environ.get("ROS_DISTRO") == "humble":
        _to_humble_pipelines(moveit_config.planning_pipelines)

    # Run in root namespace (MoveIt + namespaces is buggy, all reference
    # projects do this).  Remap joint_states so move_group finds the
    # topic published inside the controller namespace.
    move_group_node = Node(
        package="moveit_ros_move_group",
        executable="move_group",
        output="screen",
        parameters=[moveit_config.to_dict(), {"use_sim_time": use_sim_time}],
        remappings=[("joint_states", ["/", namespace, "/joint_states"])],
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument("namespace", default_value="follower"),
            DeclareLaunchArgument("use_sim_time", default_value="false"),
            DeclareLaunchArgument("variant", default_value="follower"),
            move_group_node,
        ]
    )