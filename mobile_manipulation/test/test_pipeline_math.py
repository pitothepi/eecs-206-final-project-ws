import math

import numpy as np
import pytest

from mobile_manipulation.geometry import (
    backproject,
    depth_from_plane,
    solve_standoff,
    standoff_along_line,
    wrist_z_targets,
)

K = dict(fx=600.0, fy=600.0, cx=320.0, cy=240.0)


def test_backproject_center_pixel_is_on_axis():
    assert backproject(320, 240, 0.5, **K) == pytest.approx((0.0, 0.0, 0.5))


def test_backproject_roundtrip():
    X, Y, Z = backproject(420, 140, 0.8, **K)
    assert 600 * X / Z + 320 == pytest.approx(420)
    assert 600 * Y / Z + 240 == pytest.approx(140)


def test_backproject_rejects_nonpositive_depth():
    with pytest.raises(ValueError):
        backproject(1, 1, 0.0, **K)


def test_depth_from_plane_camera_looking_straight_down():
    # Optical z pointing down (-z of floor frame), camera 0.4 m above the floor.
    R = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]], dtype=float)
    origin = np.array([0.1, 0.0, 0.4])
    Z = depth_from_plane(320, 240, **K, cam_rotation=R, cam_origin=origin, plane_z=0.0125)
    assert Z == pytest.approx(0.4 - 0.0125)
    # The back-projected point lands on the plane.
    p_cam = np.array(backproject(400, 300, depth_from_plane(
        400, 300, **K, cam_rotation=R, cam_origin=origin, plane_z=0.0125), **K))
    assert (R @ p_cam + origin)[2] == pytest.approx(0.0125)


def test_depth_from_plane_ray_away_returns_none():
    R = np.eye(3)  # optical z = floor +z, looking up
    assert depth_from_plane(320, 240, **K, cam_rotation=R,
                            cam_origin=np.array([0, 0, 0.4]), plane_z=0.0) is None


def test_standoff_along_line_matches_spec_formula():
    obj, robot, d = (2.0, 1.0), (0.0, 0.0), 0.35
    x, y, yaw = standoff_along_line(obj, robot, d)
    th = math.atan2(obj[1] - robot[1], obj[0] - robot[0])
    assert (x, y) == pytest.approx((obj[0] - d * math.cos(th), obj[1] - d * math.sin(th)))
    assert yaw == pytest.approx(th)
    assert (x, y, yaw) == pytest.approx(solve_standoff(obj, robot, (d, 0.0)))


def test_wrist_z_targets_formula_and_floor_clamp():
    assert wrist_z_targets(0.0125, 0.0, 0.10, 0.0) == pytest.approx((0.1125, 0.0125))
    assert wrist_z_targets(0.0125, 0.05, 0.10, 0.02) == pytest.approx((0.1625, 0.0825))
    # A low detection is clamped above the floor.
    _, zg = wrist_z_targets(-0.02, 0.0, 0.10, 0.0, z_floor=0.0, min_floor_clearance=0.01)
    assert zg == pytest.approx(0.01)


from mobile_manipulation.geometry import search_plan, turn_command  # noqa: E402


def test_turn_command_clips_and_stops():
    assert turn_command(0.01, 1.5, 0.5, 0.15, 0.05) == (0.0, True)
    assert turn_command(1.0, 1.5, 0.5, 0.15, 0.05) == (0.5, False)        # clipped
    assert turn_command(-1.0, 1.5, 0.5, 0.15, 0.05) == (-0.5, False)
    assert turn_command(0.06, 1.5, 0.5, 0.15, 0.05) == (0.15, False)      # min speed
    w, _ = turn_command(2 * math.pi - 0.3, 1.5, 0.5, 0.15, 0.05)          # wraps to -0.3
    assert w == pytest.approx(-0.45)


def test_search_plan_full_covers_a_circle():
    plan = search_plan(5, use_arm=True, use_base=True)
    assert plan[:2] == [["scan_left"], ["scan_right"]]
    assert sum(a.count("turn") for a in plan) == 5
    assert plan[2] == ["search_pose", "turn"]
    assert len(plan) == 2 + 5 * 3


def test_search_plan_modes():
    assert search_plan(5, use_arm=False, use_base=True) == [["turn"]] * 5
    assert search_plan(5, use_arm=True, use_base=False) == [["scan_left"], ["scan_right"]]


def test_facing_yaw_front_and_back():
    from mobile_manipulation.geometry import facing_yaw
    # Target straight +x of the robot.
    assert facing_yaw((0.0, 0.0), (1.0, 0.0)) == pytest.approx(0.0)
    assert abs(facing_yaw((0.0, 0.0), (1.0, 0.0), back=True)) == pytest.approx(math.pi)
    # Target straight +y: front faces +90 deg, back mount faces -90 deg.
    assert facing_yaw((1.0, 1.0), (1.0, 2.0)) == pytest.approx(math.pi / 2)
    assert facing_yaw((1.0, 1.0), (1.0, 2.0), back=True) == pytest.approx(-math.pi / 2)


def test_facing_yaw_corrects_parking_offset():
    # Planned standoff for a back mount, then the robot stops 0.15 m to the side:
    # the re-aimed heading must still put the back on the target.
    from mobile_manipulation.geometry import facing_yaw
    target = (2.0, 0.0)
    gx, gy, gyaw = standoff_along_line(target, (0.0, 0.0), -0.35)
    actual = (gx, gy + 0.15)
    yaw = facing_yaw(actual, target, back=True)
    back_dir = (math.cos(yaw + math.pi), math.sin(yaw + math.pi))
    to_target = np.subtract(target, actual)
    to_target /= np.linalg.norm(to_target)
    assert np.dot(back_dir, to_target) == pytest.approx(1.0)
    assert abs(yaw - gyaw) > math.radians(10)  # the planned yaw alone would miss
