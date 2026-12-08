"""Checks pipeline.yaml's arm poses against the SO-101 URDF in this repo.

Forward kinematics uses the joint origins read from so101_description's xacro
files, the arm mount from robot_bringup.launch.py and the wrist camera pose from
follower_split.launch.py (defaults, CAD-measured). Everything is in the TB3
``base_footprint`` frame: x forward, z up; the arm is on the back (x < 0).
"""

import math
import os
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
URDF_DIR = os.path.join(PKG, "..", "so101-ros-physical-ai", "so101_description", "urdf")
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]

# robot_bringup.launch.py defaults (base_link -> follower/base_link) and the TB3
# base_footprint -> base_link offset.
MOUNT_XYZ, MOUNT_YAW, BASE_LINK_Z = (-0.101882, 0.0005, 0.01161), math.pi, 0.010
# follower_split.launch.py defaults: gripper_link -> wrist_camera_link.
CAM_XYZ, CAM_RPY = (0.002669, 0.068404, -0.004105), (-1.570796, 1.134464, -1.570796)
FOOTPRINT_BACK_X = -0.365   # mission.launch.py footprint, rear edge
LIDAR_TOP_Z = 0.19          # TB3 Burger LDS, top of the scan head


def _params():
    with open(os.path.join(PKG, "config", "pipeline.yaml")) as f:
        return yaml.safe_load(f)


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = (math.cos(r), math.sin(r), math.cos(p), math.sin(p),
                              math.cos(y), math.sin(y))
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _T(xyz, rot=np.eye(3)):
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = rot, xyz
    return m


def _urdf_joints():
    joints = {}
    for name in ("so101_arm_common.xacro", os.path.join("end_effectors", "so101_ee_common.xacro")):
        for j in ET.parse(os.path.join(URDF_DIR, name)).getroot().iter("joint"):
            o, lim = j.find("origin"), j.find("limit")
            joints[j.get("name")] = dict(
                xyz=[float(v) for v in o.get("xyz").split()],
                rpy=[float(v) for v in o.get("rpy").split()],
                limit=(float(lim.get("lower")), float(lim.get("upper"))) if lim is not None else None)
    return joints


@pytest.fixture(scope="module")
def urdf():
    if not os.path.isdir(URDF_DIR):
        pytest.skip("so101_description not found next to mobile_manipulation")
    return _urdf_joints()


def _fk(urdf, q):
    """Frames in base_footprint: dict of shoulder/elbow/wrist positions, tip and camera."""
    m = _T((0, 0, BASE_LINK_Z)) @ _T(MOUNT_XYZ, _rpy(0, 0, MOUNT_YAW))
    pts = []
    for name, a in zip(ARM_JOINTS, q):
        j = urdf[name]
        m = m @ _T(j["xyz"], _rpy(*j["rpy"]))
        pts.append(m[:3, 3].copy())
        m = m @ _T((0, 0, 0), _rpy(0, 0, a))
    g = urdf["gripper_frame_joint"]
    tip = m @ _T(g["xyz"], _rpy(*g["rpy"]))
    cam = m @ _T(CAM_XYZ, _rpy(*CAM_RPY)) @ _T((0, 0, 0), _rpy(-math.pi / 2, 0, -math.pi / 2))
    return dict(shoulder=pts[1], elbow=pts[2], wrist=pts[3], tip=tip, cam=cam)


def _camera_view(frames):
    z = frames["cam"][:3, 2]  # optical axis
    return (math.degrees(math.asin(z[2])),
            math.degrees(math.atan2(z[1], z[0])) % 360.0)


def test_every_arm_pose_is_within_joint_limits(urdf):
    arm = _params()["so101_arm_planner"]["ros__parameters"]
    for key in ("tuck_joints", "scan_joints", "search_joints", "approach_joints",
                "carry_joints"):
        q = arm[key]
        assert len(q) == len(ARM_JOINTS), key
        for name, v in zip(ARM_JOINTS, q):
            lo, hi = urdf[name]["limit"]
            assert lo <= v <= hi, f"{key} {name}={v} outside [{lo}, {hi}]"
    for d in (+1, -1):  # carry_left / carry_right
        pan = arm["carry_joints"][0] + d * arm["carry_pan_offset"]
        lo, hi = urdf["shoulder_pan"]["limit"]
        assert lo <= pan <= hi


def test_fk_matches_the_documented_search_pose(urdf):
    # pipeline.yaml: search pose = camera level, ~0.30 m up, looking straight back.
    arm = _params()["so101_arm_planner"]["ros__parameters"]
    f = _fk(urdf, arm["search_joints"])
    pitch, az = _camera_view(f)
    assert pitch == pytest.approx(0.0, abs=3.0)
    assert az == pytest.approx(180.0, abs=3.0)
    assert f["cam"][2, 3] == pytest.approx(0.30, abs=0.02)


def test_carry_pose_holds_the_object_up_compact_and_looking_back(urdf):
    arm = _params()["so101_arm_planner"]["ros__parameters"]
    f = _fk(urdf, arm["carry_joints"])
    pitch, az = _camera_view(f)
    # Camera tilted up to see a standing person, looking straight back.
    assert 10.0 <= pitch <= 25.0
    assert az == pytest.approx(180.0, abs=5.0)
    # Balanced: the wrist is over the shoulder; the payload is only the gripper out.
    assert abs(f["wrist"][0] - f["shoulder"][0]) < 0.03
    # Object (fingertips + ~5 cm of plushie) inside the Nav2 footprint.
    assert f["tip"][0, 3] - 0.05 > FOOTPRINT_BACK_X - 0.005
    # Elbow and object above the LiDAR plane; object well off the floor.
    assert f["elbow"][2] > LIDAR_TOP_Z
    assert f["tip"][2, 3] > 0.3
