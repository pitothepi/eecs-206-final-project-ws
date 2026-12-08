"""Runs ON THE LAPTOP: Nav2 + vision + MoveIt + arm planner + state machine + RViz.

Full robot (Pi runs turtlebot3_bringup + robot_bringup.launch.py):
    ros2 launch mobile_manipulation mission.launch.py map:=$HOME/maps/lab_map.yaml
    ros2 service call /state_machine/start std_srvs/srv/Trigger

Arm on a table (the team's existing bringup runs the arm, camera and move_group):
    ros2 launch so101_bringup follower_moveit_demo.launch.py use_cameras:=true use_rviz:=false
    ros2 launch mobile_manipulation mission.launch.py bench:=true

TurtleBot without the arm (fake block at a map position):
    ros2 launch mobile_manipulation mission.launch.py mode:=nav_only use_vision:=false \
        use_move_group:=false fake_block_xy:="[1.5, 0.3]"

Defaults assume the arm is mounted on the BACK of the TurtleBot (arm_on_back,
footprint) and that /scan is filtered here on the laptop. Nav2 always drives
forward to a staging pose facing the block; the state machine then uses Nav2
Spin + BackUp to turn around and back in (see state_machine.py).
Front-mounted arm: arm_on_back:=false footprint:=<front polygon>.

Starts:
  - laser_filters scan_to_scan_filter_chain (config/laser_filter.yaml):
    /scan -> /scan_filtered, hiding the arm/platform. Nav2 uses /scan_filtered.
    It runs here because the Pi only runs the stock TB3 stack.
  - Nav2 (turtlebot3_navigation2, burger params) with a patched param file:
    footprint polygon (TB3 + caster platform + tucked arm), tighter goal
    tolerances, optional reversing, optional filtered scan, optional AMCL
    initial pose.
  - image_transport republisher /follower/image_raw/compressed -> /follower/image_relay
    (never pull the Pi's raw 1080p over Wi-Fi).
  - block_perception/block_pose_node, or yolo_world_node with detector:=yolo
    (TF ``block``, floor plane in vision_target_frame).
  - person_detector_node (use_person_detector): YOLO-World "person" -> TF ``person``
    (config/person_detector.yaml), for deliver_to: person.
  - move_group (so101_moveit_config) for /compute_ik.
  - so101_arm_planner + state_machine with config/pipeline.yaml, and RViz.
"""

import os
import tempfile

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from mobile_manipulation.nav2_params import find_burger_params, write_patched_params


def _setup(context):
    lc = lambda n: LaunchConfiguration(n).perform(context).strip()  # noqa: E731
    on = lambda n: lc(n).lower() == "true"  # noqa: E731
    bench = on("bench")
    sim = {"use_sim_time": on("use_sim_time")}
    pkg = get_package_share_directory("mobile_manipulation")
    actions = []
    diameter = float(lc("object_diameter"))

    # --- LiDAR filter (laptop side; the Pi runs only the stock TB3 stack) -----
    use_filter = on("use_scan_filter") and on("use_nav2") and not bench
    scan_topic = lc("scan_topic") or ("scan_filtered" if use_filter else "scan")
    if use_filter:
        actions.append(Node(
            package="laser_filters", executable="scan_to_scan_filter_chain",
            name="scan_to_scan_filter_chain",
            parameters=[lc("scan_filter_config") or os.path.join(pkg, "config", "laser_filter.yaml"),
                        sim],
            remappings=[("scan", "/scan"), ("scan_filtered", "/scan_filtered")],
        ))

    # --- Nav2 ------------------------------------------------------------
    if on("use_nav2") and not bench:
        tb3_nav = get_package_share_directory("turtlebot3_navigation2")
        src = lc("nav2_params") or find_burger_params(tb3_nav, os.environ.get("ROS_DISTRO", ""))
        initial_pose = yaml.safe_load(lc("initial_pose")) if lc("initial_pose") else None
        out = write_patched_params(
            src,
            os.path.join(tempfile.gettempdir(), "mobile_manipulation_nav2_params.yaml"),
            footprint=lc("footprint"),
            xy_tol=float(lc("xy_goal_tolerance")),
            yaw_tol=float(lc("yaw_goal_tolerance")),
            min_vel_x=-0.10 if on("allow_reverse") else None,
            scan_topic=scan_topic,
            initial_pose=initial_pose,
        )
        # nav2_bringup directly, not turtlebot3_navigation2's navigation2.launch.py:
        # that one has no use_rviz arg and always opens a second RViz (two
        # 2D Pose Estimate tools, two windows stacked on top of each other).
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory("nav2_bringup"), "launch", "bringup_launch.py")),
            launch_arguments={"map": lc("map"), "params_file": out,
                              "use_sim_time": lc("use_sim_time")}.items(),
        ))

    # --- Vision ------------------------------------------------------------
    if on("use_vision"):
        if bench:  # camera is plugged into this machine: use the raw image directly
            image_topic = "/follower/image_raw"
        else:
            image_topic = "/follower/image_relay"
            actions.append(Node(
                package="image_transport", executable="republish",
                name="wrist_image_republish", arguments=["compressed", "raw"],
                remappings=[("in/compressed", "/follower/image_raw/compressed"),
                            ("out", image_topic)],
            ))
        # detector:=hsv  -> block_pose_node, color threshold (config/block_pose.yaml,
        #                   yellow hue 20-35; e.g. vision_params:=.../block_pose_green.yaml)
        # detector:=yolo -> yolo_world_node, YOLO-World text prompt (config/yolo_world.yaml;
        #                   needs `pip install ultralytics`, best on a GPU)
        # Both publish the same ``block`` TF, so only one ever runs.
        detector = lc("detector").lower() or "hsv"
        if detector not in ("hsv", "yolo"):
            raise RuntimeError(f"detector:={detector}: use hsv or yolo")
        node_name = "yolo_world_node" if detector == "yolo" else "block_pose_node"
        vision_params = lc("vision_params") or os.path.join(
            get_package_share_directory("block_perception"), "config",
            "yolo_world.yaml" if detector == "yolo" else "block_pose.yaml")
        overrides = {
            "image_topic": image_topic,
            "camera_info_topic": "/follower/camera_info",
            "target_frame": "base_link" if bench else lc("vision_target_frame"),
            "block_height": diameter,  # plane at diameter/2 = ball center
            # Search range: the vision team's default is 1.5 m. Far positions are
            # rougher, but stage 4 re-measures the ball up close before grasping.
            "max_range_m": float(lc("vision_max_range")),
        }
        if detector == "yolo":
            # Absolute path: a bare name makes ultralytics download it into the cwd.
            overrides["model_path"] = os.path.expanduser(lc("yolo_model"))
            if lc("yolo_target"):
                overrides["target_class"] = lc("yolo_target")
        actions.append(Node(
            package="block_perception", executable=node_name, name=node_name,
            output="screen", parameters=[vision_params, sim, overrides],
        ))

        # Person detector (deliver_to: person): YOLO-World "person" -> TF person.
        # Head-height plane, so its target_frame must have the floor at z = 0.
        if on("use_person_detector"):
            person_over = {
                "image_topic": image_topic,
                "camera_info_topic": "/follower/camera_info",
                "target_frame": "base_link" if bench else lc("vision_target_frame"),
                "person_height": float(lc("person_height")),
                "target_class": lc("person_class"),
                "model_path": os.path.expanduser(lc("yolo_model")),
            }
            actions.append(Node(
                package="mobile_manipulation", executable="person_detector_node",
                name="person_detector_node", output="screen",
                parameters=[os.path.join(pkg, "config", "person_detector.yaml"), sim,
                            person_over],
            ))

    # --- MoveIt (bench: follower_moveit_demo already runs move_group) --------
    if on("use_move_group") and not bench:
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(
                get_package_share_directory("so101_moveit_config"), "launch",
                "move_group.launch.py")),
            launch_arguments={"namespace": "follower", "variant": "follower",
                              "use_sim_time": lc("use_sim_time")}.items(),
        ))

    # --- Test helper: fake block in map ----------------------------------------
    if lc("fake_block_xy"):
        x, y = (float(v) for v in yaml.safe_load(lc("fake_block_xy")))
        actions.append(Node(
            package="mobile_manipulation", executable="fake_block_publisher",
            name="fake_block_publisher",
            parameters=[sim, {"parent_frame": "map", "x": x, "y": y, "z": diameter / 2.0}],
        ))
    if lc("fake_person_xy"):  # a fake person TF at head height, like the detector's
        x, y = (float(v) for v in yaml.safe_load(lc("fake_person_xy")))
        actions.append(Node(
            package="mobile_manipulation", executable="fake_block_publisher",
            name="fake_person_publisher",
            parameters=[sim, {"parent_frame": "map", "child_frame": "person", "x": x, "y": y,
                              "z": float(lc("person_height"))}],
        ))

    # --- Arm planner + state machine -----------------------------------------
    params = lc("pipeline_params") or os.path.join(pkg, "config", "pipeline.yaml")
    arm_over = dict(sim, block_height=diameter)
    if bench:
        arm_over.update({"arm_base_frame": "base_link", "floor_frame": ""})
    mode = lc("mode") or ("arm_only" if bench else "")
    if on("use_arm") and mode != "nav_only":
        actions.append(Node(
            package="mobile_manipulation", executable="so101_arm_planner",
            name="so101_arm_planner", output="screen", parameters=[params, arm_over]))

    fsm_over = dict(sim, object_diameter=diameter)
    if mode:
        fsm_over["mode"] = mode
    if lc("drop_pose"):
        fsm_over["drop_pose"] = [float(v) for v in yaml.safe_load(lc("drop_pose"))]
        fsm_over["drop_at_start"] = False  # an explicit drop_pose wins
    if lc("d_standoff"):
        fsm_over["d_standoff"] = float(lc("d_standoff"))
    if lc("arm_on_back"):
        fsm_over["arm_on_back"] = on("arm_on_back")
    if lc("deliver_to"):
        fsm_over["deliver_to"] = lc("deliver_to")
    actions.append(Node(
        package="mobile_manipulation", executable="state_machine", name="state_machine",
        output="screen", parameters=[params, fsm_over]))

    if on("use_rviz") and not bench:
        actions.append(Node(
            package="rviz2", executable="rviz2", name="pipeline_rviz",
            arguments=["-d", os.path.join(pkg, "rviz", "mission.rviz")], parameters=[sim]))
    return actions


def generate_launch_description():
    args = [
        ("map", os.path.expanduser("~/maps/lab_map.yaml"), ""),
        ("bench", "false", "true: arm on a table with follower_moveit_demo running"),
        ("mode", "", "full | arm_only | nav_only (empty = pipeline.yaml; bench -> arm_only)"),
        ("use_sim_time", "false", ""),
        ("use_nav2", "true", ""),
        ("use_vision", "true", ""),
        ("use_move_group", "true", "false if move_group already runs"),
        ("use_arm", "true", "start so101_arm_planner (never in nav_only)"),
        ("use_rviz", "true", ""),
        ("fake_block_xy", "", "[x, y] in map: publish a fake block (testing)"),
        ("fake_person_xy", "", "[x, y] in map: publish a fake person TF (testing)"),
        ("deliver_to", "", "person | start (empty = pipeline.yaml)"),
        ("use_person_detector", "true",
         "run person_detector_node (YOLO-World 'person', needs ultralytics; needs use_vision)"),
        ("person_class", "person", "YOLO-World prompt for the person detector"),
        ("person_height", "1.65", "m: head-height plane the person detector localizes on"),
        ("drop_pose", "", "[x, y, yaw] in map (empty: start pose, or pipeline.yaml if drop_at_start false)"),
        ("d_standoff", "", "m (empty = pipeline.yaml)"),
        ("arm_on_back", "", "true for a back-mounted arm (empty = pipeline.yaml)"),
        ("initial_pose", "", "[x, y, yaw]: AMCL starts here (taped start spot / Gazebo)"),
        ("nav2_params", "", "base Nav2 params (default: TB3 burger.yaml)"),
        ("footprint", "[[0.110344, 0.121015], [0.110344, -0.120019], [-0.365080, -0.120019], [-0.365080, 0.121015]]",
         "TUNE: TB3 + caster platform + tucked arm, in base_footprint (m); "
         "default = arm on the back (front mount: [[0.40, 0.13], [0.40, -0.13], "
         "[-0.12, -0.13], [-0.12, 0.13]])"),
        ("xy_goal_tolerance", "0.15",
         "m, for NavigateToPose (staging, drop-off). Loose on purpose: Spin + BackUp "
         "re-aim and set the final distance. Too tight and DWB circles near the goal."),
        ("yaw_goal_tolerance", "0.10", "rad (the Spin step re-aims at the block afterwards)"),
        ("allow_reverse", "false", "let NavigateToPose drive backward (not needed: BackUp does the final reverse)"),
        ("use_scan_filter", "true", "run the LiDAR filter here: /scan -> /scan_filtered"),
        ("scan_filter_config", "", "laser_filters params (default: config/laser_filter.yaml)"),
        ("scan_topic", "", "Nav2 scan topic (empty: scan_filtered if use_scan_filter else scan)"),
        ("vision_target_frame", "base_footprint", "floor-plane frame for block_pose_node"),
        ("object_diameter", "0.10", "target height (m), plushie ~10 cm (UNMEASURED, confirm); "
         "floor plane for vision at half of it, and grasp/place heights"),
        ("detector", "hsv", "hsv (block_pose_node) | yolo (yolo_world_node, needs ultralytics)"),
        ("yolo_target", "", "YOLO-World text prompt, e.g. 'yellow plush toy' (empty = yolo_world.yaml)"),
        ("yolo_model", "~/models/yolov8s-worldv2.pt", "YOLO-World weights (downloaded here if missing)"),
        ("vision_params", "", "detector params (default: block_pose.yaml / yolo_world.yaml)"),
        ("vision_max_range", "2.5", "ignore detections farther than this from the robot (m)"),
        ("pipeline_params", "", "params file (default: config/pipeline.yaml)"),
    ]
    return LaunchDescription(
        [DeclareLaunchArgument(n, default_value=v, description=d) for n, v, d in args]
        + [OpaqueFunction(function=_setup)])
