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


def top_down_quat(target_xy, base_rotvec=(0.0, math.pi, 0.0), tilt=0.0, roll=0.0):
    """Orientation for a top-down grasp at ``target_xy`` (arm base frame).

    The SO-101 is 5-DOF, so the tool yaw is tied to the pan angle. We take the
    repo's "Down" orientation (rotvec [0, pi, 0] in so101_planned_control_node)
    and rotate it about base +z by the pan angle atan2(y, x).

    tilt (rad) leans the approach axis (tool z) outward, away from the arm base,
    in the vertical plane through the target: tool z = (sin tilt * radial,
    -cos tilt). Straight down is out of reach past ~0.3 m; a tilted grasp
    reaches further.

    roll (rad) turns the gripper about its own approach axis (tool z). The jaws
    close along tool x and the SO-101's moving jaw is on the tool's -x side. At
    roll 0 tool +x points back toward the arm base, so the moving jaw is on the
    far side; roll pi puts it on the near side (past the SO-101's wrist_roll
    limit; ~+-155 deg is reachable), +-pi/2 on either side.
    """
    phi = math.atan2(float(target_xy[1]), float(target_xy[0]))
    q_pan = yaw_to_quat(phi)
    q_tilt = rotvec_to_quat((0.0, -float(tilt), 0.0))
    q_down = rotvec_to_quat(base_rotvec)
    q_roll = yaw_to_quat(float(roll))
    return quat_multiply(quat_multiply(quat_multiply(q_pan, q_tilt), q_down), q_roll)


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


# ---------------------------------------------------------------------------
# Helpers for the MoveIt pipeline nodes (vision_pose_node, standoff_calculator,
# so101_arm_planner, state_machine).
# ---------------------------------------------------------------------------

def backproject(u, v, depth, fx, fy, cx, cy):
    """Pixel (u, v) at depth Z (m, along the optical axis) -> camera-frame XYZ.

    Pinhole model in the ROS optical frame (x right, y down, z forward):
        X = (u - cx) * Z / fx,   Y = (v - cy) * Z / fy
    """
    if depth <= 0.0:
        raise ValueError("depth must be positive")
    return ((u - cx) * depth / fx, (v - cy) * depth / fy, float(depth))


def depth_from_plane(u, v, fx, fy, cx, cy, cam_rotation, cam_origin, plane_z):
    """Depth Z at which pixel (u, v)'s ray meets the plane z = plane_z.

    For a plain RGB camera there is no depth sensor, but the block is always on
    the floor, so the ray through the pixel is intersected with the plane of
    the block's center. ``cam_rotation`` (3x3) and ``cam_origin`` (3,) give the
    camera optical frame's pose in the frame where the plane is z = plane_z.
    Returns None if the ray is parallel to the plane or points away from it.
    """
    ray_cam = np.array([(u - cx) / fx, (v - cy) / fy, 1.0])  # Z = 1 along the ray
    ray = np.asarray(cam_rotation, dtype=float) @ ray_cam
    if abs(ray[2]) < 1e-9:
        return None
    t = (plane_z - float(cam_origin[2])) / ray[2]
    return t if t > 0.0 else None  # t equals the optical-axis depth Z


def standoff_along_line(obj_xy, robot_xy, d_standoff):
    """Goal d_standoff back from the object on the robot->object line, facing it.

        theta = atan2(y_obj - y_robot, x_obj - x_robot)
        x_goal = x_obj - d * cos(theta),  y_goal = y_obj - d * sin(theta)

    Equivalent to solve_standoff(obj, robot, (d, 0)); a negative d gives the
    pose for an arm on the back (robot faces away from the object).
    """
    return solve_standoff(obj_xy, robot_xy, (float(d_standoff), 0.0))


def facing_yaw(robot_xy, target_xy, back=False):
    """Map yaw that points the robot's front (or back, if back) at target_xy."""
    yaw = math.atan2(target_xy[1] - robot_xy[1], target_xy[0] - robot_xy[0])
    return wrap_angle(yaw + math.pi) if back else yaw


def wrist_z_targets(z_object, gripper_length, pre_grasp_clearance, grasp_clearance,
                    z_floor=None, min_floor_clearance=0.0):
    """(z_pregrasp, z_grasp) for the IK link, optionally clamped above the floor.

        z_pregrasp = z_object + gripper_length + pre_grasp_clearance
        z_grasp    = z_object + gripper_length + grasp_clearance

    With the SO-101 IK tip ``gripper_frame_link`` (already at the fingertips)
    gripper_length must be 0, otherwise the length is counted twice.
    """
    z_grasp = z_object + gripper_length + grasp_clearance
    if z_floor is not None:
        z_grasp = max(z_grasp, z_floor + gripper_length + min_floor_clearance)
    z_pre = max(z_object + gripper_length + pre_grasp_clearance, z_grasp)
    return z_pre, z_grasp


def person_anchor(box, margin=5):
    """Pixel to localize a person from a detection box (x1, y1, x2, y2, ...).

    The wrist camera (carry pose: ~0.37 m up, 20 deg up) rarely sees the feet, but
    sees the head from ~1.5 m out, so the anchor is the TOP CENTRE of the box; it
    is intersected with a plane at head height. Returns (u, v), or None if the
    box touches the top of the image (head cut off: the top is not the head).
    """
    x1, y1, x2 = float(box[0]), float(box[1]), float(box[2])
    if y1 < margin:
        return None
    return (x1 + x2) / 2.0, y1


# ---------------------------------------------------------------------------
# Search behavior (state_machine)
# ---------------------------------------------------------------------------

def turn_command(yaw_error, kp, max_w, min_w, tolerance):
    """Rotate-in-place P controller (the lab 8 turtlebot_control pattern).

    Returns (angular_z, done). The error is wrapped to (-pi, pi]; the command
    is clipped to +-max_w, and raised to min_w so the TB3 doesn't stall on
    static friction close to the target.
    """
    err = wrap_angle(yaw_error)
    if abs(err) <= tolerance:
        return 0.0, True
    w = max(-max_w, min(max_w, kp * err))
    if abs(w) < min_w:
        w = math.copysign(min_w, err)
    return w, False


def search_plan(base_turns, use_arm, use_base, center="search_pose",
                left="scan_left", right="scan_right"):
    """Order of search views after the first straight-ahead look fails.

    Each entry is a list of actions done before looking again:
      left / right / center   arm views (default the level search pose; the person
                              search passes carry_left / carry_right / carry_pose)
      "turn"                  rotate the base in place
    Pattern: left, right, then turn and look center/left/right, repeated.
    """
    sweep = [[left], [right]] if use_arm else []
    plan = list(sweep)
    if use_base:
        center = [center] if use_arm else []
        for _ in range(int(base_turns)):
            plan.append(center + ["turn"])
            plan.extend(sweep)
    return plan
