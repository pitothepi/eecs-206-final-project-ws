"""Pure geometry helpers for the mobile manipulation mission (no ROS imports).

Conventions
-----------
- Quaternions are (x, y, z, w), matching geometry_msgs/Quaternion field order.
- 2D poses are (x, y, yaw) in a planar frame such as ``map``.
- ``p_des`` is where we want the block to end up, expressed in the robot's
  ``base_footprint`` frame (x forward, y left), when the robot is parked.
"""

import math

import numpy as np


def wrap_angle(a: float) -> float:
    """Wrap an angle to (-pi, pi]."""
    return math.atan2(math.sin(a), math.cos(a))


def yaw_to_quat(yaw: float):
    """Yaw about +z -> quaternion (x, y, z, w)."""
    return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))


def quat_to_yaw(x: float, y: float, z: float, w: float) -> float:
    """Extract yaw (rotation about +z) from a quaternion."""
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quat_multiply(q1, q2):
    """Hamilton product q1 * q2, both (x, y, z, w)."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return (
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    )


def rotvec_to_quat(rotvec):
    """Axis-angle vector (rad) -> quaternion (x, y, z, w)."""
    v = np.asarray(rotvec, dtype=float)
    angle = float(np.linalg.norm(v))
    if angle < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    axis = v / angle
    s = math.sin(angle / 2.0)
    return (axis[0] * s, axis[1] * s, axis[2] * s, math.cos(angle / 2.0))


def quat_to_matrix(q) -> np.ndarray:
    """Quaternion (x, y, z, w) -> 3x3 rotation matrix."""
    x, y, z, w = q
    n = x * x + y * y + z * z + w * w
    s = 2.0 / n
    xx, yy, zz = x * x * s, y * y * s, z * z * s
    xy, xz, yz = x * y * s, x * z * s, y * z * s
    wx, wy, wz = w * x * s, w * y * s, w * z * s
    return np.array([
        [1 - (yy + zz), xy - wz, xz + wy],
        [xy + wz, 1 - (xx + zz), yz - wx],
        [xz - wy, yz + wx, 1 - (xx + yy)],
    ])


def world_to_base(point_xy, base_pose):
    """Express a planar world point in a base frame at pose (x, y, yaw)."""
    bx, by, byaw = base_pose
    dx, dy = point_xy[0] - bx, point_xy[1] - by
    c, s = math.cos(byaw), math.sin(byaw)
    return (c * dx + s * dy, -s * dx + c * dy)


def solve_standoff(block_xy, robot_xy, p_des):
    """Base pose (x, y, yaw) that places the block at ``p_des`` in the base frame.

    The heading is chosen so the block keeps the same bearing it has from the
    robot's current position (no sideways detour): the robot faces the block
    for a front-mounted arm (p_des.x > 0) and faces away for a back-mounted arm
    (p_des.x < 0).

    Derivation: block_in_base = R(-yaw) (block - r) = p_des
                =>  r = block - R(yaw) p_des
    """
    bx, by = float(block_xy[0]), float(block_xy[1])
    rx, ry = float(robot_xy[0]), float(robot_xy[1])
    px, py = float(p_des[0]), float(p_des[1])
    if math.hypot(px, py) < 1e-9:
        raise ValueError("p_des must not be the base origin")

    dx, dy = bx - rx, by - ry
    bearing = math.atan2(dy, dx) if math.hypot(dx, dy) > 1e-6 else 0.0
    yaw = wrap_angle(bearing - math.atan2(py, px))

    c, s = math.cos(yaw), math.sin(yaw)
    x = bx - (c * px - s * py)
    y = by - (s * px + c * py)
    return (x, y, yaw)


def top_down_quat(target_xy, base_rotvec=(0.0, math.pi, 0.0)):
    """Orientation for a top-down grasp at ``target_xy`` (arm base frame).

    The SO-101 is 5-DOF, so the tool yaw is tied to the pan angle. We take the
    repo's "Down" orientation (rotvec [0, pi, 0] in so101_planned_control_node)
    and rotate it about base +z by the pan angle atan2(y, x).
    """
    phi = math.atan2(float(target_xy[1]), float(target_xy[0]))
    q_pan = yaw_to_quat(phi)
    q_down = rotvec_to_quat(base_rotvec)
    return quat_multiply(q_pan, q_down)


def grasp_targets(block_xyz, floor_z, pregrasp_height, grasp_z_offset,
                  min_floor_clearance, base_rotvec=(0.0, math.pi, 0.0)):
    """Pre-grasp and grasp fingertip targets for a block, in the arm base frame.

    ``gripper_frame_link`` (the IK tip) is already at the fingertips, so the
    grasp height is the block center plus a small offset -- *not* plus a
    gripper length.

    Returns (pregrasp_xyz, grasp_xyz, quat).
    """
    bx, by, bz = (float(v) for v in block_xyz)
    grasp_z = max(bz + grasp_z_offset, floor_z + min_floor_clearance)
    pre_z = grasp_z + pregrasp_height
    quat = top_down_quat((bx, by), base_rotvec)
    return (bx, by, pre_z), (bx, by, grasp_z), quat


def is_reachable(target_xy, r_min, r_max, max_abs_pan=math.pi):
    """Coarse annular reach check in the arm base frame."""
    r = math.hypot(float(target_xy[0]), float(target_xy[1]))
    pan = math.atan2(float(target_xy[1]), float(target_xy[0]))
    return r_min <= r <= r_max and abs(pan) <= max_abs_pan


def robust_center(points, max_spread):
    """Median of 3D samples; None if any sample is farther than max_spread.

    Returns (center, spread) where spread is the largest distance of a sample
    from the median.
    """
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or len(pts) == 0:
        return None, float("inf")
    center = np.median(pts, axis=0)
    spread = float(np.max(np.linalg.norm(pts - center, axis=1)))
    if spread > max_spread:
        return None, spread
    return center, spread
