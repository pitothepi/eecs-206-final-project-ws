import math

import numpy as np
import pytest

from mobile_manipulation.geometry import (
    grasp_targets,
    is_reachable,
    quat_to_matrix,
    quat_to_yaw,
    robust_center,
    solve_standoff,
    top_down_quat,
    world_to_base,
    wrap_angle,
    yaw_to_quat,
)


@pytest.mark.parametrize("p_des", [(0.30, 0.0), (-0.30, 0.0), (0.25, 0.05)])
@pytest.mark.parametrize("block", [(2.0, 1.0), (-1.0, 0.5), (0.0, -3.0)])
def test_standoff_puts_block_at_p_des(block, p_des):
    robot = (0.3, -0.2)
    pose = solve_standoff(block, robot, p_des)
    in_base = world_to_base(block, pose)
    assert in_base == pytest.approx(p_des, abs=1e-9)


def test_front_mount_faces_block_back_mount_faces_away():
    robot, block = (0.0, 0.0), (2.0, 0.0)
    x, y, yaw = solve_standoff(block, robot, (0.3, 0.0))
    assert (x, y) == pytest.approx((1.7, 0.0))
    assert yaw == pytest.approx(0.0)

    x, y, yaw = solve_standoff(block, robot, (-0.3, 0.0))
    assert (x, y) == pytest.approx((1.7, 0.0))  # same spot, between robot and block
    assert abs(wrap_angle(yaw - math.pi)) < 1e-9  # facing away


def test_standoff_rejects_zero_p_des():
    with pytest.raises(ValueError):
        solve_standoff((1, 1), (0, 0), (0.0, 0.0))


def test_yaw_quat_roundtrip():
    for yaw in np.linspace(-3.0, 3.0, 13):
        assert quat_to_yaw(*yaw_to_quat(yaw)) == pytest.approx(yaw)


def test_top_down_tool_z_points_down_and_follows_pan():
    for xy in [(0.2, 0.0), (0.2, 0.1), (0.15, -0.15)]:
        R = quat_to_matrix(top_down_quat(xy))
        # Tool z axis points straight down for the [0, pi, 0] base orientation.
        assert R[:, 2] == pytest.approx([0.0, 0.0, -1.0], abs=1e-9)
        # Tool x axis is the "Down" pose's x rotated by the pan angle.
        phi = math.atan2(xy[1], xy[0])
        assert R[:, 0] == pytest.approx([-math.cos(phi), -math.sin(phi), 0.0], abs=1e-9)


def test_top_down_tilt_leans_outward():
    for xy in [(0.3, 0.0), (0.3, 0.1), (0.2, -0.2)]:
        phi = math.atan2(xy[1], xy[0])
        for tilt in (0.0, math.radians(15), math.radians(45)):
            z = quat_to_matrix(top_down_quat(xy, tilt=tilt))[:, 2]
            assert z == pytest.approx([math.sin(tilt) * math.cos(phi),
                                       math.sin(tilt) * math.sin(phi),
                                       -math.cos(tilt)], abs=1e-9)


def test_roll_turns_jaw_axis_about_approach():
    xy = (0.3, 0.1)
    phi = math.atan2(xy[1], xy[0])
    inward = [-math.cos(phi), -math.sin(phi), 0.0]
    for tilt in (0.0, math.radians(30)):
        R0 = quat_to_matrix(top_down_quat(xy, tilt=tilt))
        R = quat_to_matrix(top_down_quat(xy, tilt=tilt, roll=math.pi))
        assert R[:, 2] == pytest.approx(R0[:, 2], abs=1e-9)          # same approach axis
        assert R[:, 0] == pytest.approx(-R0[:, 0], abs=1e-9)         # jaw axis flipped
        # roll pi: tool -x (the moving jaw's side) points back toward the arm base
        assert float(np.dot(-R[:, 0], inward)) > 0.8
        Rs = quat_to_matrix(top_down_quat(xy, tilt=tilt, roll=math.pi / 2))
        assert abs(float(np.dot(Rs[:, 0], inward))) < 1e-9           # sideways


def test_grasp_targets_respect_floor_clearance():
    pre, grasp, _ = grasp_targets(
        (0.2, 0.0, -0.10), floor_z=-0.10, pregrasp_height=0.08,
        grasp_z_offset=0.0, min_floor_clearance=0.01)
    assert grasp[2] == pytest.approx(-0.09)  # clamped above floor
    assert pre[2] == pytest.approx(-0.01)


def test_reachability():
    assert is_reachable((0.2, 0.0), 0.1, 0.3)
    assert not is_reachable((0.05, 0.0), 0.1, 0.3)
    assert not is_reachable((0.0, 0.2), 0.1, 0.3, max_abs_pan=1.0)


def test_robust_center():
    pts = [(1.0, 1.0, 0.0), (1.01, 1.0, 0.0), (0.99, 1.0, 0.0)]
    c, spread = robust_center(pts, 0.02)
    assert c == pytest.approx([1.0, 1.0, 0.0])
    c, spread = robust_center(pts + [(1.5, 1.0, 0.0)], 0.02)
    assert c is None and spread > 0.4
    assert robust_center([], 0.02)[0] is None


def test_robust_center_ignores_an_outlier_with_min_inlier_frac():
    pts = [(3.0, 0.0, 0.0), (3.02, 0.0, 0.0), (2.98, 0.0, 0.0), (3.01, 0.0, 0.0),
           (3.6, 0.1, 0.0)]  # one flicker frame
    assert robust_center(pts, 0.1)[0] is None            # strict: one bad frame fails it
    c, spread = robust_center(pts, 0.1, min_inlier_frac=0.6)
    assert c == pytest.approx([3.005, 0.0, 0.0])       # median of the 4 good ones
    assert spread < 0.03


def test_robust_center_still_fails_when_samples_split():
    pts = [(1.0, 0, 0), (1.0, 0, 0), (2.0, 0, 0), (2.0, 0, 0), (3.0, 0, 0)]
    c, spread = robust_center(pts, 0.1, min_inlier_frac=0.6)
    assert c is None and spread == pytest.approx(1.0)
