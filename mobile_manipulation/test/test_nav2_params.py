import copy

import pytest
import yaml

from mobile_manipulation.nav2_params import (
    find_burger_params,
    patch_nav2_params,
    write_patched_params,
)

BURGER_LIKE = yaml.safe_load("""
amcl:
  ros__parameters:
    scan_topic: scan
controller_server:
  ros__parameters:
    general_goal_checker: {xy_goal_tolerance: 0.25, yaw_goal_tolerance: 0.25}
    FollowPath: {min_vel_x: 0.0, max_vel_x: 0.22, xy_goal_tolerance: 0.25}
local_costmap:
  local_costmap:
    ros__parameters:
      robot_radius: 0.1
      voxel_layer:
        observation_sources: scan
        scan: {topic: /scan, data_type: LaserScan}
global_costmap:
  global_costmap:
    ros__parameters:
      robot_radius: 0.1
      obstacle_layer:
        scan: {topic: /scan, data_type: LaserScan}
""")

FP = "[[0.4,0.13],[0.4,-0.13],[-0.12,-0.13],[-0.12,0.13]]"


def _patched(**kw):
    p = copy.deepcopy(BURGER_LIKE)
    args = dict(footprint=FP, xy_tol=0.05, yaw_tol=0.1)
    args.update(kw)
    return patch_nav2_params(p, **args)


def test_footprint_replaces_robot_radius():
    p = _patched()
    for cm in ("local_costmap", "global_costmap"):
        rp = p[cm][cm]["ros__parameters"]
        assert "robot_radius" not in rp
        assert rp["footprint"] == FP


def test_goal_tolerances():
    cs = _patched()["controller_server"]["ros__parameters"]
    assert cs["general_goal_checker"] == {"xy_goal_tolerance": 0.05, "yaw_goal_tolerance": 0.1}
    assert cs["FollowPath"]["xy_goal_tolerance"] == 0.05


def test_reverse_only_when_requested():
    assert _patched()["controller_server"]["ros__parameters"]["FollowPath"]["min_vel_x"] == 0.0
    p = _patched(min_vel_x=-0.1)
    assert p["controller_server"]["ros__parameters"]["FollowPath"]["min_vel_x"] == -0.1


def test_scan_topic_untouched_by_default():
    p = _patched()
    assert p["amcl"]["ros__parameters"]["scan_topic"] == "scan"
    assert p["local_costmap"]["local_costmap"]["ros__parameters"]["voxel_layer"]["scan"]["topic"] == "/scan"


def test_scan_topic_rewrite():
    p = _patched(scan_topic="scan_filtered")
    assert p["amcl"]["ros__parameters"]["scan_topic"] == "scan_filtered"
    local = p["local_costmap"]["local_costmap"]["ros__parameters"]["voxel_layer"]
    glob_ = p["global_costmap"]["global_costmap"]["ros__parameters"]["obstacle_layer"]
    assert local["scan"]["topic"] == "/scan_filtered"
    assert glob_["scan"]["topic"] == "/scan_filtered"
    assert local["observation_sources"] == "scan"  # source *name* must not change


def test_find_and_write(tmp_path):
    (tmp_path / "param" / "humble").mkdir(parents=True)
    src = tmp_path / "param" / "humble" / "burger.yaml"
    src.write_text(yaml.safe_dump(BURGER_LIKE))
    found = find_burger_params(str(tmp_path), "humble")
    assert found == str(src)
    out = write_patched_params(found, str(tmp_path / "out.yaml"),
                               footprint=FP, xy_tol=0.05, yaw_tol=0.1)
    assert "footprint" in (tmp_path / "out.yaml").read_text()
    assert out.endswith("out.yaml")


def test_find_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_burger_params(str(tmp_path))


def test_slam_section_added_with_filtered_scan():
    defaults = {"slam_toolbox": {"ros__parameters": {"scan_topic": "/scan", "solver_plugin": "x",
                                                     "max_laser_range": 20.0}}}
    p = _patched(scan_topic="scan_filtered", slam_defaults=defaults)
    slam = p["slam_toolbox"]["ros__parameters"]
    assert slam["scan_topic"] == "/scan_filtered"
    assert slam["solver_plugin"] == "x"  # other defaults kept
    assert slam["max_laser_range"] == 3.5 and slam["mode"] == "mapping"


def test_no_slam_section_by_default():
    p = _patched()
    assert "slam_toolbox" not in p


def test_initial_pose_sets_amcl():
    from mobile_manipulation.nav2_params import patch_nav2_params
    params = {"amcl": {"ros__parameters": {"set_initial_pose": False}}}
    patch_nav2_params(params, "[[0,0]]", 0.05, 0.1, initial_pose=[-2.0, -0.5, 0.3])
    amcl = params["amcl"]["ros__parameters"]
    assert amcl["set_initial_pose"] is True
    assert amcl["initial_pose"] == {"x": -2.0, "y": -0.5, "z": 0.0, "yaw": 0.3}


def test_behavior_server_added_for_spin_and_backup():
    p = _patched()
    bs = p["behavior_server"]["ros__parameters"]
    assert {"spin", "backup", "drive_on_heading"} <= set(bs["behavior_plugins"])
    assert bs["backup"]["plugin"] == "nav2_behaviors/BackUp"
    assert bs["footprint_topic"] == "local_costmap/published_footprint"


def test_existing_behavior_server_kept():
    src = copy.deepcopy(BURGER_LIKE)
    src["behavior_server"] = {"ros__parameters": {"cycle_frequency": 5.0}}
    patch_nav2_params(src, footprint=FP, xy_tol=0.05, yaw_tol=0.1)
    assert src["behavior_server"]["ros__parameters"] == {"cycle_frequency": 5.0}
