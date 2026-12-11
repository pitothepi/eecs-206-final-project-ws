"""Closed-loop final approach: back up toward the block while the wrist camera
watches it (ROS-free math; the state machine runs the loop).

The base turns to keep the block on the robot's center line (behind it for a
back-mounted arm) and backs up until the block is ``stop_dist`` from
base_footprint. The arm moves along a tilt path (search -> approach -> scan
pose, parameter s in [-1, 1]) to keep the block near the image's vertical
center, so the view tilts down as the robot closes in and the floor-plane range
estimate keeps improving (its error grows with distance squared).
"""

import math
from dataclasses import dataclass
from typing import Optional, Tuple

from mobile_manipulation.geometry import wrap_angle


@dataclass
class ServoParams:
    stop_dist: float = 0.35      # m, base_footprint to block at the end
    dist_tol: float = 0.02       # m
    angle_tol: float = 0.05      # rad
    kv: float = 0.5              # 1/s: backing speed per meter of distance error
    v_max: float = 0.06          # m/s
    v_min: float = 0.015         # m/s: slowest speed that still moves the robot
    kw: float = 1.5              # 1/s
    w_max: float = 0.4           # rad/s
    turn_first: float = 0.35     # rad: bearing error above which the base only turns
    k_tilt: float = 1.0          # s per rad of vertical image angle per second
    tilt_rate_max: float = 0.4   # s per second
    s_min: float = -1.0          # search pose
    s_max: float = 2.0           # 1 scan pose, 2 close pose (planner close_joints)
    k_pan: float = 1.5           # rad of arm pan offset per rad of horizontal image angle per s
    pan_rate_max: float = 0.5    # rad/s
    pan_min: float = -0.3        # rad, offset added to shoulder_pan along the tilt path
    pan_max: float = 0.6         # (the planner collision-checks this whole range)


def bearing_error(robot_xy, robot_yaw, block_xy, back: bool = True) -> Tuple[float, float]:
    """(distance, bearing error) of the block from the robot; the error is 0 when
    the block is straight behind (back) or ahead, positive when it is
    counter-clockwise of that (turn CCW, w > 0, to fix)."""
    dx, dy = block_xy[0] - robot_xy[0], block_xy[1] - robot_xy[1]
    dist = math.hypot(dx, dy)
    ahead = math.atan2(dy, dx) - robot_yaw
    return dist, wrap_angle(ahead - math.pi if back else ahead)


def servo_command(dist: float, err: float, p: ServoParams,
                  back: bool = True) -> Tuple[float, float, bool]:
    """(v, w, at_goal): base velocities toward stop_dist with the block centered."""
    w = max(-p.w_max, min(p.w_max, p.kw * err))
    d_err = dist - p.stop_dist
    at_goal = abs(d_err) <= p.dist_tol and abs(err) <= p.angle_tol
    if abs(d_err) <= p.dist_tol or abs(err) > p.turn_first:
        speed = 0.0
    else:
        speed = min(p.v_max, max(p.v_min, p.kv * abs(d_err)))
        speed = math.copysign(speed, d_err)  # > 0: still too far, close in
    v = -speed if back else speed
    if abs(err) <= p.angle_tol:
        w = 0.0 if at_goal else w
    return v, w, at_goal


def tilt_step(s: float, vert_angle: float, dt: float, p: ServoParams) -> float:
    """Move s to bring the block to the image's vertical center. vert_angle > 0:
    block below the center (optical y down), so tilt further down (s up)."""
    rate = max(-p.tilt_rate_max, min(p.tilt_rate_max, p.k_tilt * vert_angle))
    return max(p.s_min, min(p.s_max, s + rate * dt))


def pan_step(pan: float, horiz_angle: float, dt: float, p: ServoParams) -> float:
    """Move the arm pan offset to bring the block to the target image column.
    horiz_angle > 0: block right of the target (optical x right); a positive pan
    offset moves it left (about 1 rad of image angle per rad of pan)."""
    rate = max(-p.pan_rate_max, min(p.pan_rate_max, p.k_pan * horiz_angle))
    return max(p.pan_min, min(p.pan_max, pan + rate * dt))


def ramp_toward(value: float, target: float, step: float) -> float:
    """Move value at most step toward target (lands exactly on it)."""
    if abs(target - value) <= step:
        return float(target)
    return value + math.copysign(step, target - value)


class JumpFilter:
    """Smooths block positions; ignores a sample that jumps more than max_jump
    from the estimate unless reset_after such samples come in a row (the block
    really moved, or the first fix was wrong)."""

    def __init__(self, alpha: float = 0.5, max_jump: float = 0.15, reset_after: int = 3):
        self.alpha, self.max_jump, self.reset_after = alpha, max_jump, reset_after
        self.value: Optional[Tuple[float, float]] = None
        self._jumps = 0

    def update(self, xy) -> bool:
        """Feed a sample; True if it was used."""
        x, y = float(xy[0]), float(xy[1])
        if self.value is None:
            self.value = (x, y)
            return True
        if math.hypot(x - self.value[0], y - self.value[1]) > self.max_jump:
            self._jumps += 1
            if self._jumps < self.reset_after:
                return False
            self.value = (x, y)
            self._jumps = 0
            return True
        self._jumps = 0
        a = self.alpha
        self.value = (a * x + (1 - a) * self.value[0], a * y + (1 - a) * self.value[1])
        return True
