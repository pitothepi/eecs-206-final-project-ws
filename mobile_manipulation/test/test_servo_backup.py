"""ROS-free tests for the closed-loop servo backup math."""
import math

import pytest

from mobile_manipulation.servo_backup import (JumpFilter, ServoParams, bearing_error,
                                              pan_step, ramp_toward, servo_command,
                                              tilt_step)

P = ServoParams()


def test_ramp_toward_steps_then_lands_on_target():
    s = 0.0
    for _ in range(13):  # 13 x 0.08 > 1: the last step lands exactly on -1
        s = ramp_toward(s, -1.0, 0.08)
    assert s == -1.0
    assert ramp_toward(0.0, -1.0, 0.08) == pytest.approx(-0.08)
    assert ramp_toward(0.5, 0.55, 0.08) == 0.55


def test_bearing_error_zero_when_block_straight_behind():
    dist, err = bearing_error((0.0, 0.0), 0.0, (-1.0, 0.0), back=True)
    assert dist == pytest.approx(1.0)
    assert err == pytest.approx(0.0)


def test_bearing_error_sign_turns_toward_block():
    # block behind and to the left: one control step must shrink the error
    robot_yaw = 0.0
    _, err = bearing_error((0.0, 0.0), robot_yaw, (-1.0, 0.3), back=True)
    _, w, _ = servo_command(1.0, err, P)
    _, err_after = bearing_error((0.0, 0.0), robot_yaw + w * 0.1, (-1.0, 0.3), back=True)
    assert abs(err_after) < abs(err)


def test_backs_up_when_far_and_aligned():
    v, w, done = servo_command(1.0, 0.0, P, back=True)
    assert v == pytest.approx(-P.v_max) and w == 0.0 and not done


def test_slows_down_near_the_goal_but_keeps_moving():
    v, _, _ = servo_command(P.stop_dist + 0.025, 0.0, P)
    assert -P.v_max < v <= -P.v_min


def test_drives_forward_if_too_close():
    v, _, _ = servo_command(P.stop_dist - 0.1, 0.0, P, back=True)
    assert v > 0


def test_turns_in_place_when_badly_misaligned():
    v, w, done = servo_command(1.0, 0.6, P)
    assert v == 0.0 and w == pytest.approx(P.w_max) and not done


def test_done_inside_tolerances():
    v, w, done = servo_command(P.stop_dist + 0.01, 0.02, P)
    assert done and v == 0.0 and w == 0.0


def test_closed_loop_simulation_reaches_the_goal():
    # robot at origin facing +x, block 1.3 m behind and 0.25 m to the side
    x, y, yaw, block = 0.0, 0.0, 0.0, (-1.3, 0.25)
    for _ in range(1200):  # 120 s at 10 Hz
        dist, err = bearing_error((x, y), yaw, block)
        v, w, done = servo_command(dist, err, P)
        if done:
            break
        yaw += w * 0.1
        x += v * math.cos(yaw) * 0.1
        y += v * math.sin(yaw) * 0.1
    dist, err = bearing_error((x, y), yaw, block)
    assert done
    assert dist == pytest.approx(P.stop_dist, abs=P.dist_tol)
    assert abs(err) <= P.angle_tol


def test_tilt_moves_toward_the_block_and_saturates():
    assert tilt_step(0.0, 0.2, 0.1, P) > 0.0          # below center: tilt down
    assert tilt_step(0.0, -0.2, 0.1, P) < 0.0         # above center: tilt up
    assert tilt_step(P.s_max - 0.01, 1.0, 1.0, P) == P.s_max
    assert tilt_step(0.0, 10.0, 0.1, P) == pytest.approx(P.tilt_rate_max * 0.1)


def test_pan_step_direction_and_limits():
    assert pan_step(0.0, 0.2, 0.1, P) > 0.0           # right of target: pan (moves it left)
    assert pan_step(0.0, -0.2, 0.1, P) < 0.0
    assert pan_step(P.pan_max - 0.01, 1.0, 1.0, P) == P.pan_max
    assert pan_step(P.pan_min + 0.01, -1.0, 1.0, P) == P.pan_min
    assert pan_step(0.0, 10.0, 0.1, P) == pytest.approx(P.pan_rate_max * 0.1)


def test_jump_filter_rejects_single_outlier_and_resets_on_persistent_jump():
    f = JumpFilter(alpha=1.0, max_jump=0.15, reset_after=3)
    assert f.update((1.0, 0.0))
    assert not f.update((2.0, 0.0))            # one flicker: ignored
    assert f.value == (1.0, 0.0)
    assert f.update((1.02, 0.0))               # back to normal
    assert not f.update((2.0, 0.0)) and not f.update((2.0, 0.0))
    assert f.update((2.0, 0.0))                # third in a row: accept the move
    assert f.value == (2.0, 0.0)
