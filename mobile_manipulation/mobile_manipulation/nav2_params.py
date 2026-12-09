"""Patch the stock TurtleBot3 burger Nav2 params for this robot (pure Python + yaml).

Changes applied by ``patch_nav2_params``:
  - every ``robot_radius`` (local + global costmap) -> ``footprint`` polygon, so
    the caster platform and the tucked arm are part of the robot's outline
  - every ``xy_goal_tolerance`` / ``yaw_goal_tolerance`` (goal checker and DWB,
    kept equal) -> our values. Don't go much below ~0.1 m: DWB on the Burger
    circles around the goal trying to hit it. The state machine fixes heading.
  - optionally every ``min_vel_x`` -> negative, to allow reversing (back-mounted arm)
  - optionally the laser topic (AMCL ``scan_topic`` and costmap observation
    sources ``topic: /scan``) -> a filtered scan topic
  - a ``behavior_server`` section (Spin / BackUp / DriveOnHeading), if missing.
    The TB3 Humble burger.yaml still names it ``recoveries_server`` (pre-Humble),
    so Humble's behavior_server would otherwise run on built-in defaults. The
    state machine's final approach uses these actions.
  - optionally AMCL ``set_initial_pose`` + ``initial_pose`` (x, y, yaw), so the
    robot is localized at a taped start spot without clicking 2D Pose Estimate
"""

import glob
import os

import yaml

DEFAULT_SCAN_TOPIC = "scan"

# Nav2 Humble behavior_server. Collision checks use the local costmap and the
# published (patched) footprint. Rotation kept gentle: the tucked arm sticks out.
BEHAVIOR_SERVER = {
    "costmap_topic": "local_costmap/costmap_raw",
    "footprint_topic": "local_costmap/published_footprint",
    "cycle_frequency": 10.0,
    "behavior_plugins": ["spin", "backup", "drive_on_heading", "wait"],
    "spin": {"plugin": "nav2_behaviors/Spin"},
    "backup": {"plugin": "nav2_behaviors/BackUp"},
    "drive_on_heading": {"plugin": "nav2_behaviors/DriveOnHeading"},
    "wait": {"plugin": "nav2_behaviors/Wait"},
    "global_frame": "odom",
    "robot_base_frame": "base_link",
    "transform_tolerance": 0.1,
    "simulate_ahead_time": 2.0,
    "max_rotational_vel": 0.6,
    "min_rotational_vel": 0.3,
    "rotational_acc_lim": 1.5,
}


# slam_toolbox (map as we go) overrides on top of its online_sync defaults.
# LDS-02 (LD08, this robot) reaches 8 m (LDS-01: 3.5 m); frequent map updates and small travel thresholds so the
# global costmap fills in while the robot spins in place to search.
SLAM_OVERRIDES = {
    "mode": "mapping",
    "odom_frame": "odom",
    "map_frame": "map",
    "base_frame": "base_footprint",
    "max_laser_range": 8.0,
    "resolution": 0.05,
    "map_update_interval": 1.0,
    "minimum_travel_distance": 0.15,
    "minimum_travel_heading": 0.2,
    "transform_timeout": 0.5,
}


def find_burger_params(share_dir: str, distro: str = "") -> str:
    """Locate burger.yaml in turtlebot3_navigation2 (layout differs between releases)."""
    candidates = [os.path.join(share_dir, "param", "burger.yaml")]
    candidates += glob.glob(os.path.join(share_dir, "param", "*", "burger.yaml"))
    candidates.sort(key=lambda p: 0 if distro and f"/{distro}/" in p.replace("\\", "/") else 1)
    for c in candidates:
        if os.path.isfile(c):
            return c
    raise FileNotFoundError(f"burger.yaml not found under {share_dir}/param")


def patch_nav2_params(params, footprint: str, xy_tol: float, yaw_tol: float,
                      min_vel_x=None, scan_topic: str = DEFAULT_SCAN_TOPIC,
                      initial_pose=None, slam_defaults=None, slam_scan_topic=None):
    """Rewrite a loaded Nav2 params dict in place and return it."""
    scan_topic = scan_topic.strip("/") or DEFAULT_SCAN_TOPIC
    rename_scan = scan_topic != DEFAULT_SCAN_TOPIC

    def walk(node):
        if isinstance(node, dict):
            if "robot_radius" in node:
                del node["robot_radius"]
                node["footprint"] = footprint
            for key in list(node.keys()):
                value = node[key]
                if key == "xy_goal_tolerance":
                    node[key] = xy_tol
                elif key == "yaw_goal_tolerance":
                    node[key] = yaw_tol
                elif key == "min_vel_x" and min_vel_x is not None:
                    node[key] = min_vel_x
                elif rename_scan and key == "scan_topic":
                    node[key] = scan_topic
                elif (rename_scan and key == "topic" and isinstance(value, str)
                      and value.strip("/") == DEFAULT_SCAN_TOPIC):
                    node[key] = "/" + scan_topic
                else:
                    walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(params)

    if "behavior_server" not in params:
        params["behavior_server"] = {"ros__parameters": dict(BEHAVIOR_SERVER)}

    if initial_pose is not None:
        x, y, yaw = (float(v) for v in initial_pose)
        amcl = params.setdefault("amcl", {}).setdefault("ros__parameters", {})
        amcl["set_initial_pose"] = True
        amcl["initial_pose"] = {"x": x, "y": y, "z": 0.0, "yaw": yaw}

    if slam_defaults is not None:
        # nav2_bringup's slam:=True passes this file to slam_toolbox when it has a
        # slam_toolbox section (otherwise slam_toolbox reads /scan, not the filtered one).
        slam = dict((slam_defaults.get("slam_toolbox") or {}).get("ros__parameters") or {})
        slam.update(SLAM_OVERRIDES)
        slam["scan_topic"] = "/" + (slam_scan_topic or scan_topic).strip("/")
        params["slam_toolbox"] = {"ros__parameters": slam}
    return params


def write_patched_params(src_path: str, out_path: str, **kwargs) -> str:
    with open(src_path) as f:
        params = yaml.safe_load(f)
    patch_nav2_params(params, **kwargs)
    with open(out_path, "w") as f:
        yaml.safe_dump(params, f)
    return out_path
