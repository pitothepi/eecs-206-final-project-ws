#!/usr/bin/env python3
"""Wrist-camera pitch calibration with a ruler.

The detector's range comes from intersecting the camera ray with the plane
z = object_height / 2. With the camera nearly level (search_pose) a 1 deg pitch
error is ~15 cm at 1.5 m, so a small mount / joint-offset error shows up as a big
range error. This script measures the error against ruler distances and turns it
into a camera tilt correction.

Setup: mission.launch.py (or robot_bringup + move_group + so101_arm_planner +
detector) running, state machine idle, robot parked. Put the plush on the floor
straight behind the robot (on its center line) and measure from the rear edge of
the trailer (prong tips) to the plush's CENTER.

  # one placement per run (moves the arm through the views, then tucks):
  python3 camera_pitch_cal.py --gap 0.30
  python3 camera_pitch_cal.py --gap 0.80
  python3 camera_pitch_cal.py --gap 1.30
  # fit and print the correction:
  python3 camera_pitch_cal.py --fit

Results accumulate in --out (default ~/camera_pitch_cal.json); --reset clears it.

Model per sample: camera at height h above the detector's plane, true horizontal
distance d_t from the camera to the plush, estimated d_e. Pitch error
delta = atan(h / d_e) - atan(h / d_t)  (> 0: the model thinks the camera looks
further down than it does, so ranges come out short). One delta for all views
-> camera tilt (fix cam_wrist_rpy); different per view -> arm joint offsets.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

# Trailer rear edge (prong tips) in the arm base frame: meshes/trailer.stl placed by
# trailer_pose spans x -0.06 .. 0.19 m (pipeline.yaml / so101_arm_planner).
TRAILER_EDGE_ARM_X = 0.19
CAM_RPY = (-1.468267, 1.132001, -1.457625)  # current cam_wrist_rpy (follower_split / MoveIt):
# the CAD angle tilted up 2.75 deg about the camera's y, fitted Dec 8 (search/approach/rolled views)


def ros_measure(args):
    import rclpy
    from rclpy.node import Node
    from rclpy.time import Time
    from rclpy.duration import Duration
    from std_srvs.srv import Trigger
    from tf2_ros import Buffer, TransformListener, TransformException

    rclpy.init()
    node = Node("camera_pitch_cal")
    buf = Buffer()
    TransformListener(buf, node)

    def spin_for(sec):
        end = time.monotonic() + sec
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.05)

    def lookup(target, source, timeout=2.0):
        end = time.monotonic() + timeout
        while True:
            try:
                return buf.lookup_transform(target, source, Time())
            except TransformException as e:
                if time.monotonic() > end:
                    raise RuntimeError(f"TF {target} <- {source}: {e}")
                rclpy.spin_once(node, timeout_sec=0.05)

    def call(name):
        cli = node.create_client(Trigger, f"{args.planner}/{name}")
        if not cli.wait_for_service(timeout_sec=5.0):
            raise RuntimeError(f"{args.planner}/{name} not available (is the planner running?)")
        fut = cli.call_async(Trigger.Request())
        end = time.monotonic() + 60.0
        while not fut.done() and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.05)
        if not fut.done() or not fut.result().success:
            raise RuntimeError(f"{name} failed: {fut.result().message if fut.done() else 'timeout'}")

    from sensor_msgs.msg import JointState
    from moveit_msgs.srv import GetStateValidity
    from control_msgs.action import FollowJointTrajectory
    from trajectory_msgs.msg import JointTrajectoryPoint
    from rclpy.action import ActionClient
    from builtin_interfaces.msg import Duration as DurMsg

    arm = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
    joints = {}
    node.create_subscription(JointState, args.joint_states,
                             lambda m: joints.update(zip(m.name, m.position)), 10)
    valid_cli = node.create_client(GetStateValidity, "/check_state_validity")
    traj_ac = ActionClient(node, FollowJointTrajectory, args.trajectory_action)

    def wait_fut(fut, sec):
        end = time.monotonic() + sec
        while not fut.done() and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.05)
        return fut.result() if fut.done() else None

    def move_joints(target):
        """Straight joint-space move, only if every 0.05 rad sample is collision-free
        (MoveIt scene incl. floor and trailer). Raises instead of moving unchecked."""
        if not all(n in joints for n in arm):
            raise RuntimeError("no arm joint states")
        if not valid_cli.wait_for_service(timeout_sec=5.0):
            raise RuntimeError("/check_state_validity unavailable; not moving unchecked")
        start = [joints[n] for n in arm]
        span = max(abs(a - b) for a, b in zip(target, start))
        n = max(1, int(math.ceil(span / 0.05)))
        names = list(joints)
        for i in range(1, n + 1):
            q = dict(joints)
            q.update({nm: s0 + i / n * (t - s0) for nm, s0, t in zip(arm, start, target)})
            req = GetStateValidity.Request(); req.group_name = "manipulator"
            req.robot_state.joint_state = JointState(name=names, position=[q[k] for k in names])
            res = wait_fut(valid_cli.call_async(req), 5.0)
            if res is None:
                raise RuntimeError("/check_state_validity timed out; not moving")
            if not res.valid:
                hits = sorted({tuple(sorted((c.contact_body_1, c.contact_body_2))) for c in res.contacts})
                raise RuntimeError(f"path collides at {100 * i / n:.0f}%: {hits}; not moving")
        if not traj_ac.wait_for_server(timeout_sec=5.0):
            raise RuntimeError("trajectory action unavailable")
        sec = max(4.0, span / 0.4)
        goal = FollowJointTrajectory.Goal(); goal.trajectory.joint_names = arm
        goal.trajectory.points = [JointTrajectoryPoint(
            positions=[float(v) for v in target],
            time_from_start=DurMsg(sec=int(sec), nanosec=int((sec % 1) * 1e9)))]
        gh = wait_fut(traj_ac.send_goal_async(goal), 5.0)
        if gh is None or not gh.accepted:
            raise RuntimeError("trajectory goal rejected")
        r = wait_fut(gh.get_result_async(), sec + 10.0)
        if r is None or r.result.error_code != 0:
            raise RuntimeError(f"trajectory failed: {getattr(getattr(r, 'result', None), 'error_string', 'timeout')}")

    custom = {}
    for spec in args.pose or []:
        name, vals = spec.split("=")
        custom[name] = [float(v) for v in vals.split(",")]
        assert len(custom[name]) == 5, spec

    spin_for(1.0)
    # Ground truth: plush center on the robot's center line, gap behind the trailer edge.
    t = lookup(args.robot_frame, args.arm_frame, timeout=15.0)  # /tf_static can take a few s
    q = t.transform.rotation
    yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
    edge = np.array([t.transform.translation.x + math.cos(yaw) * TRAILER_EDGE_ARM_X,
                     t.transform.translation.y + math.sin(yaw) * TRAILER_EDGE_ARM_X])
    back = np.array([math.cos(yaw), math.sin(yaw)])  # arm's +x: out the back
    truth = np.array([edge[0] + back[0] * args.gap, 0.0])  # center line: y = 0
    print(f"trailer edge at x {edge[0]:+.3f} in {args.robot_frame}; plush truth "
          f"({truth[0]:+.3f}, {truth[1]:+.3f}), {np.hypot(*truth):.3f} m from the origin")

    rows = []
    try:
        views = list(args.views) + list(custom)
        for view in views:
            print(f"-- {view}: moving ...", flush=True)
            try:
                if view in custom:
                    call(args.via)  # planner-checked move to a known pose first
                    move_joints(custom[view])
                else:
                    call(view)
            except RuntimeError as e:
                print(f"   {view}: {e}; skipped")
                continue
            spin_for(args.settle)
            start = node.get_clock().now().nanoseconds
            samples, stamps = [], set()
            end = time.monotonic() + args.sample_sec
            while time.monotonic() < end:
                rclpy.spin_once(node, timeout_sec=0.05)
                try:
                    tb = buf.lookup_transform(args.robot_frame, args.block_frame, Time())
                except TransformException:
                    continue
                st = Time.from_msg(tb.header.stamp).nanoseconds
                if st > start and st not in stamps:
                    stamps.add(st)
                    p = tb.transform.translation
                    samples.append((p.x, p.y, p.z))
            if len(samples) < 2:
                print(f"   {view}: not detected ({len(samples)} samples); skipped")
                continue
            est = np.median(np.array(samples), axis=0)
            tc = lookup(args.robot_frame, args.camera_frame)
            cam = np.array([tc.transform.translation.x, tc.transform.translation.y,
                            tc.transform.translation.z])
            row = {"view": view, "joints": [joints.get(n) for n in arm], "gap": args.gap, "truth": truth.tolist(), "est": est.tolist(),
                   "cam": cam.tolist(), "n": len(samples),
                   "spread": float(np.max(np.linalg.norm(np.array(samples)[:, :2] - est[:2], axis=1)))}
            rows.append(row)
            d_t = float(np.hypot(*(truth - cam[:2])))
            d_e = float(np.hypot(*(est[:2] - cam[:2])))
            print(f"   {view}: est ({est[0]:+.3f}, {est[1]:+.3f}) from {len(samples)} samples "
                  f"(spread {row['spread']:.3f} m); camera->plush {d_e:.3f} m est vs {d_t:.3f} m true "
                  f"({d_e - d_t:+.3f}), delta {math.degrees(_delta(row)):+.2f} deg")
    finally:
        if args.tuck:
            try:
                call("tuck")
            except RuntimeError as e:
                print(f"tuck: {e}")
        node.destroy_node()
        rclpy.shutdown()
    return rows


def _delta(row):
    cam, est, truth = np.array(row["cam"]), np.array(row["est"]), np.array(row["truth"])
    h = cam[2] - est[2]  # camera above the detector's plane (est z = plane height)
    d_e = np.hypot(*(est[:2] - cam[:2]))
    d_t = np.hypot(*(truth - cam[:2]))
    return math.atan2(h, d_e) - math.atan2(h, d_t)


def fit(rows):
    if not rows:
        sys.exit("no measurements yet")
    from scipy.spatial.transform import Rotation as R
    by_view = {}
    for r in rows:
        by_view.setdefault(r["view"], []).append(r)
    print(f"{'view':15s} {'n':>2s}  {'delta deg (each placement)':40s} mean")
    means = {}
    for view, rs in by_view.items():
        ds = [math.degrees(_delta(r)) for r in rs]
        means[view] = float(np.mean(ds))
        each = ", ".join(f"{d:+.2f}@{r['gap']:.2f}m" for d, r in zip(ds, rs))
        print(f"{view:15s} {len(rs):2d}  {each:40s} {means[view]:+.2f}")
    allds = [math.degrees(_delta(r)) for r in rows]
    mean, spread = float(np.mean(allds)), float(np.ptp(allds))
    print(f"\nall views: mean {mean:+.2f} deg, range {spread:.2f} deg")
    if len(means) > 1 and np.ptp(list(means.values())) > 0.75:
        print("Views disagree by > 0.75 deg: likely arm joint offsets (pose-dependent), not "
              "only the camera mount. A single tilt fix will help most where it was fitted.")
    # Correction: tilt the modeled camera UP by delta about its own y (left) axis.
    # wrist_camera_link: x = optical axis, y left, z up. R_new = R_old * Ry(-delta).
    for label, d in [("all views", mean)] + [(f"{v} only", m) for v, m in means.items()]:
        r_old = R.from_euler("xyz", CAM_RPY)
        r_new = r_old * R.from_euler("y", -math.radians(d))
        rpy = r_new.as_euler("xyz")
        print(f'cam_wrist_rpy for {label:22s}: "{rpy[0]:.6f} {rpy[1]:.6f} {rpy[2]:.6f}"')
    print("\nResiduals with the all-views correction (est -> corrected vs truth, camera->plush m):")
    for r in rows:
        cam, est, truth = np.array(r["cam"]), np.array(r["est"]), np.array(r["truth"])
        h = cam[2] - est[2]
        d_e, d_t = np.hypot(*(est[:2] - cam[:2])), np.hypot(*(truth - cam[:2]))
        ang = math.atan2(h, d_e) - math.radians(mean)
        d_c = h / math.tan(ang) if ang > 1e-3 else float("inf")
        print(f"  {r['view']:15s} gap {r['gap']:.2f}: {d_e:.3f} -> {d_c:.3f} vs {d_t:.3f} "
              f"({d_c - d_t:+.3f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gap", type=float, help="trailer rear edge -> plush center (m), ruler")
    ap.add_argument("--fit", action="store_true", help="fit the stored measurements")
    ap.add_argument("--reset", action="store_true", help="clear stored measurements")
    ap.add_argument("--out", default=os.path.expanduser("~/camera_pitch_cal.json"))
    ap.add_argument("--views", nargs="+", default=["search_pose", "approach_pose", "scan_pose"])
    ap.add_argument("--pose", action="append", metavar="NAME=j1,j2,j3,j4,j5",
                    help="extra view by joint angles (rad), reached via --via then a collision-checked straight move")
    ap.add_argument("--via", default="approach_pose", help="planner pose to pass through before a --pose")
    ap.add_argument("--joint-states", default="/follower/joint_states")
    ap.add_argument("--trajectory-action", default="/follower/arm_trajectory_controller/follow_joint_trajectory")
    ap.add_argument("--planner", default="/so101_arm_planner")
    ap.add_argument("--robot-frame", default="base_footprint")
    ap.add_argument("--arm-frame", default="follower/base_link")
    ap.add_argument("--camera-frame", default="follower/wrist_camera_link")
    ap.add_argument("--block-frame", default="block")
    ap.add_argument("--sample-sec", type=float, default=4.0)
    ap.add_argument("--settle", type=float, default=1.0)
    ap.add_argument("--no-tuck", dest="tuck", action="store_false")
    args = ap.parse_args()

    rows = json.load(open(args.out)) if os.path.exists(args.out) and not args.reset else []
    if args.reset and not args.gap:
        json.dump([], open(args.out, "w"))
        print(f"cleared {args.out}")
        return
    if args.gap is not None:
        rows += ros_measure(args)
        json.dump(rows, open(args.out, "w"), indent=1)
        print(f"{len(rows)} measurements in {args.out}")
    if args.fit:
        fit(rows)
    if args.gap is None and not args.fit:
        ap.print_help()


if __name__ == "__main__":
    main()
