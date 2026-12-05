"""Patch the stock TurtleBot3 burger Nav2 params for this robot (pure Python + yaml).

Changes applied by ``patch_nav2_params``:
  - every ``robot_radius`` (local + global costmap) -> ``footprint`` polygon, so
    the caster platform and the tucked arm are part of the robot's outline
  - every ``xy_goal_tolerance`` / ``yaw_goal_tolerance`` -> tighter values
    (TB3 default 0.25 m is too coarse to park within arm reach)
  - optionally every ``min_vel_x`` -> negative, to allow reversing (back-mounted arm)
  - optionally the laser topic (AMCL ``scan_topic`` and costmap observation
    sources ``topic: /scan``) -> a filtered scan topic
  - optionally AMCL ``set_initial_pose`` + ``initial_pose`` (x, y, yaw), so the
    robot is localized at a taped start spot without clicking 2D Pose Estimate
"""

import glob
import os

import yaml

DEFAULT_SCAN_TOPIC = "scan"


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
                      initial_pose=None):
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

    if initial_pose is not None:
        x, y, yaw = (float(v) for v in initial_pose)
        amcl = params.setdefault("amcl", {}).setdefault("ros__parameters", {})
        amcl["set_initial_pose"] = True
        amcl["initial_pose"] = {"x": x, "y": y, "z": 0.0, "yaw": yaw}
    return params


def write_patched_params(src_path: str, out_path: str, **kwargs) -> str:
    with open(src_path) as f:
        params = yaml.safe_load(f)
    patch_nav2_params(params, **kwargs)
    with open(out_path, "w") as f:
        yaml.safe_dump(params, f)
    return out_path
