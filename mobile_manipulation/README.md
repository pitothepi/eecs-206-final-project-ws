# mobile_manipulation

The pick-and-deliver pipeline for the TurtleBot3 Burger + SO-101. It finds a yellow, tennis-ball-sized ball (6.5 cm) on the floor, parks next to it with Nav2, picks it up with MoveIt, drives it to a drop-off spot, and places it.

It is built on the team's existing arm stack instead of replacing it:
- **Arm:** `so101_bringup/follower_split.launch.py`, which is what `follower_moveit_demo` uses. It provides `arm_trajectory_controller` (FollowJointTrajectory) and `gripper_controller`.
- **IK:** MoveIt `move_group` (`so101_moveit_config`), via `/compute_ik`.
- **Vision:** `block_perception/block_pose_node` with the vision team's yellow config (`block_pose.yaml`, HSV hue 20–35). It publishes the TF `block` (the frame name stayed `block` even though the target is now a ball).

## Nodes

| Node | Does |
|---|---|
| `state_machine` | Async FSM: IDLE → PERCEIVE_OBJECT → COMPUTE_STANDOFF → NAV2_APPROACH → COMPUTE_ARM_IK → EXECUTE_GRASP → NAV2_DELIVER → IDLE. If the block isn't in view, PERCEIVE_OBJECT **searches**: it looks left and right (arm pan), then turns the base about 60° in place and looks again, up to a full circle. Services `/state_machine/start` and `/state_machine/cancel`. Publishes `/state_machine/state` and `/state_machine/markers` (RViz). |
| `standoff_calculator` | Computes the parking goal `d_standoff` (0.465 m) back from the block on the robot→block line, facing it, and sends it to Nav2 (`NavigateToPose`). The state machine imports its class. Run alone, it offers `~/compute` and `~/approach` for TurtleBot-only tests. |
| `so101_arm_planner` | IK with `/compute_ik` (group `manipulator`, link `gripper_frame_link`), then moves through FollowJointTrajectory. Services: `~/compute_ik`, `~/move_to_pregrasp`, `~/move_to_grasp`, `~/lift`, `~/place`, `~/scan_pose`, `~/scan_left`, `~/scan_right`, `~/tuck`, `~/present`, `/open_gripper`, `/close_gripper`, `/toggle_gripper`. |
| `vision_pose_node` | Optional. Takes a pixel centroid `(u, v[, Z])` on `/vision/target_centroid` plus CameraInfo and publishes TF `block`. With no depth, it intersects the pixel ray with the floor. Only needed if a detector publishes pixels instead of the TF. |
| `fake_block_publisher` | Testing. Publishes a fake `block` TF in `map`. |

Helpers (no ROS nodes): `geometry.py` (standoff and grasp math), `block_locator.py` (stable block position from TF), `nav_client.py`, `nav2_params.py` (patches the Nav2 params).

## Where things run

| Machine | Command |
|---|---|
| Raspberry Pi | `turtlebot3_bringup robot.launch.py` and `robot_bringup.launch.py`. The latter runs `follower_split` with the `follower/` TF prefix, the wrist camera, and the arm mount TF. |
| Laptop | `mission.launch.py`: Nav2 with patched params, a compressed→raw image relay, `block_pose_node`, `move_group`, `so101_arm_planner`, `state_machine` and RViz. |

The `follower/` prefix keeps the arm's `base_link` from clashing with the TurtleBot's `base_link`. MoveIt's model isn't prefixed, so the arm planner works out targets in the TF frame `follower/base_link` and sends them to IK as `base_link` (the `ik_frame` parameter). They are the same frame.

## Modes (test each half separately)

| `mode` | Needs | Does |
|---|---|---|
| `full` | Arm, camera, TurtleBot, Nav2 | Everything. |
| `arm_only` | Arm + camera. No TurtleBot or map. | Pick in front of the arm → place → tuck. |
| `nav_only` | TurtleBot + Nav2. No arm. | Park by the block → wait → drive to the drop-off spot. The block comes from `fake_block_xy` or the camera. |

```bash
# Arm team, table test (the team's existing bringup, then the pipeline in bench mode):
ros2 launch so101_bringup follower_moveit_demo.launch.py use_cameras:=true use_rviz:=false
ros2 launch mobile_manipulation mission.launch.py bench:=true
ros2 service call /state_machine/start std_srvs/srv/Trigger

# Robot team, no arm:
ros2 launch turtlebot3_bringup robot.launch.py                                  # Pi
ros2 launch mobile_manipulation mission.launch.py mode:=nav_only use_vision:=false \
    use_move_group:=false fake_block_xy:="[1.5, 0.3]"                           # laptop
ros2 service call /state_machine/start std_srvs/srv/Trigger
```

To step through the arm by hand (bench), call the planner services in order: `scan_pose`, `compute_ik`, `/open_gripper`, `move_to_pregrasp`, `move_to_grasp`, `/close_gripper`, `lift`.

## Before every run: localization
The state machine won't start without a robot pose in `map`. Click **2D Pose Estimate** in RViz. For repeated trials from a taped start spot, pass `initial_pose:="[x, y, yaw]"` to `mission.launch.py` instead; AMCL then starts there.

**No saved map:** `slam:=true` runs slam_toolbox, which maps as it goes, instead of the saved map and AMCL. The start spot becomes the map origin, so you don't set a pose estimate, and `drop_at_start` drops off at (0, 0). slam_toolbox reads `/scan_slam`, a fixed 360-beam copy of `/scan_filtered` made by `scan_resampler` (the LDS-02's beam count changes every scan, and slam_toolbox drops any scan whose count differs from the first). It uses the LDS-02's 8 m range and map updates every 1 s; the overrides are in `nav2_params.py`. Unseen space counts as free: the planner may route through a wall it hasn't seen yet, then replan once the wall appears. Save a map you like with `ros2 run nav2_map_server map_saver_cli -f ~/maps/new_map`.

## Tuning checklist (real robot)

| Value | Where | How to get it |
|---|---|---|
| `mount_x/y/z`, `mount_yaw` | `robot_bringup.launch.py` args | Tape-measure from the TB3 `base_link` to the arm base. Yaw is 0 for a front mount, π for a back mount. **Defaults are for the back mount** (`mount_x` −0.12, `mount_yaw` π). |
| `footprint` | `mission.launch.py` arg | A polygon around the TB3, the caster platform and the tucked arm. |
| `d_standoff`, `arm_on_back` | `config/pipeline.yaml` | The distance from `base_footprint` to where the arm grasps best. `arm_on_back: true` and `allow_reverse:=true` are the defaults (back mount); set both false for a front mount. |
| `xy_goal_tolerance`, `yaw_goal_tolerance` | `mission.launch.py` args | Defaults 0.15 m / 0.10 rad. Keep xy loose: below ~0.1 m DWB circles around the goal. After parking, the state machine turns in place so the arm side points exactly at the block (`face_block_after_approach`, accuracy `turn_tolerance`). |
| `search_joints` | `pipeline.yaml` | Search view: camera level, looking straight back, arm straight up with the wrist bent to level the camera (~0.40 m up; the old pose was ~0.30 m). `scan_left` / `scan_right` pan it by `search_pan_offset`. |
| `scan_joints` | `pipeline.yaml` | Close-up view before grasping: the wrist camera must look **down** at the floor past the gripper. |
| `search_pan_offset`, `search_turn_rad` | `pipeline.yaml` | The camera views should overlap a little: pan the arm by hand and watch the debug image. |
| `turn_min_angular` | `pipeline.yaml` | The lowest `/cmd_vel` turn rate at which the robot still actually turns. |
| `tuck_joints` | `pipeline.yaml` | The arm must stay below the LiDAR (about 0.17 m). Otherwise use the LiDAR filter. |
| `object_diameter` | `mission.launch.py` arg | The target's height (default 0.10, the plushie's estimated size; confirm with a ruler). It sets the vision floor plane, the grasp height and the place height. |
| `object_height` | `mission.launch.py` arg | The plush's height if it differs from `object_diameter` (not spherical). The height is what matters: the detector intersects the camera ray with a plane at **height/2**, which sets the range estimate and the grasp height, and the planner uses it for the place height. Empty = `object_diameter`, which then only sizes the RViz marker. Too tall a value makes the plush look closer than it is. |
| `table_clearance`, `pre_grasp_clearance` | `pipeline.yaml` | `z_obj` is the ball's center. The default −0.025 stabs the fingertips 2.5 cm below the plush's center. The IK link is at the fingertips (`gripper_length: 0`). |
| `grasp_tilts_deg` | `pipeline.yaml` | Approach tilts tried in order (default 15, 30, 45, 0 deg from straight down; 15 first so the moving jaw scoops; leaning away from the arm). Straight down reaches ~0.25-0.3 m from the arm base; 30 deg ~0.36 m, 45 deg ~0.40 m (pick_ik, 5 cm pre-grasp). Applies to place too. |
| `grasp_rolls_deg` | `pipeline.yaml` | Gripper rolls tried at each tilt (default −155, 155, −135, −125, 90, −90 deg). Roll 0 puts the moving jaw on the far side, which can't grasp on a tilted approach; ±155 puts it ~25 deg off straight toward the robot (180 is past wrist_roll's ~±160 deg limit); −135/−125 keep the wrist camera off the floor at ~0.40 m reach; ±90 closes from the sides. |
| `gripper_open` | `pipeline.yaml` | The jaws must open wider than the ball (default 1.5, the SRDF "open"). |
| `vision_max_range` | `mission.launch.py` arg | How far away the ball can be detected (default 2.5 m; the vision team's own default is 1.5). Lower it if far-away yellow things cause false detections. |
| Yellow HSV range | `vision/config/block_pose.yaml` or `vision_params:=` | Look at `/block_detector/debug_image`: only the ball should light up. Raise the upper hue to about 40 if a greenish-yellow ball is only partly detected. |
| `gripper_closed`, `gripper_empty_threshold` | `pipeline.yaml` | Read the gripper joint after closing, once with the block and once without. |
| `move_duration_sec` | `pipeline.yaml` | Start slow (5 s). |
| `deliver_xy_tolerance` | `pipeline.yaml` | Default 0.35 m. The drop-off goal counts as reached (and Nav2 is cancelled) once the robot is this close, heading ignored. 0 = Nav2's own tolerances. |
| `drop_at_start`, `drop_pose`, `place_xy` | `pipeline.yaml` | `drop_at_start: true` (default) drops off at the pose where the mission started; a `drop_pose:=[x, y, yaw]` launch arg overrides it. Otherwise click `drop_pose` on the map in RViz. |
| LiDAR filter angles | `config/laser_filter.yaml` | Only if the arm or platform shows up in `/scan`. |
| `trailer_pose`, `body_boxes` | `pipeline.yaml` | Obstacles in the arm's MoveIt world, along with the floor. `trailer_pose` places `meshes/trailer.stl` (from `Trailer.step`) in the arm base frame; the default is from the CAD, with the arm base in its pocket. Check both in RViz with `arm_scene.launch.py`. |
| `deliver_mode`, `present_joints`, `handoff_*` | `pipeline.yaml` | At the drop-off, `handoff` (default) holds the plush straight up (`present_joints`, fingertips ~0.53 m above the arm base) until a person takes it: the jaws close past `gripper_empty_threshold` (pulled out), an arm joint is pushed more than `handoff_tug_rad` (a tug), or `ros2 service call /state_machine/release std_srvs/srv/Trigger`. Then it opens and tucks. Nobody within `handoff_timeout_sec` (60 s) → it places the plush on the floor. `deliver_mode: place` = always place on the floor. |
| `carry_joints` | `so101_arm_planner` param (add to `pipeline.yaml` to change) | Arm pose for the drive back after a grasp. The default `[0, -1.57, 1.3, 0.27, 0]` holds the gripper level, straight out the back, about 20 cm above the floor (`tuck` dragged the plush). The fingertips are 0.245 m behind the arm base, inside the Nav2 footprint; a big plush can stick out a few cm past it. |
| `plan_paths`, `planning_time_sec` | `pipeline.yaml` | With `plan_paths` on (the default), every arm move is collision-checked. The straight joint move is used if it's clear; otherwise OMPL plans a path around obstacles. If there is no collision-free path, the arm doesn't move, and the log says `no collision-free path`. |

### Where this differs from the lab 5 (UR7e) spec
- The IK link is `gripper_frame_link`, not `wrist_3_link`, and `gripper_length` is 0. The SO-101 tip is already at the fingertips.
- `table_clearance` defaults to −0.01 (the spec says +0.02 m). The target is a ball, so the jaws should close just below its center (its widest part), not above it. A floor clamp, `min_floor_clearance`, protects the wrist instead.
- The block TF is dynamic, not static, because the block moves relative to the camera.

## Arm collision world (RViz preview)
`so101_arm_planner` adds the floor, the trailer and any `body_boxes` to MoveIt's planning scene. Every arm move is checked against them and against the arm itself, including the wrist camera. `moveit_rviz.launch.py` only shows the scene while the planner is running. To see it without the mission:
```bash
ros2 launch mobile_manipulation arm_scene.launch.py            # arm on the robot (floor 21.6 mm below the arm base)
ros2 launch mobile_manipulation arm_scene.launch.py floor_z:=0.0   # arm on a bench
```
In RViz, MotionPlanning > Scene Geometry shows the floor and trailer, and RobotModel > Collision Enabled shows the arm's collision boxes. The planner only moves the arm when one of its services is called. Don't run this together with `mission.launch.py`.

## LiDAR filter
On by default, and run **on the laptop** by `mission.launch.py` (the Pi only runs the stock TB3 stack): `laser_filters` reads `/scan`, hides the window in `config/laser_filter.yaml` (behind the robot, where the arm is), and publishes `/scan_filtered`, which Nav2 uses. Turn it off with `use_scan_filter:=false`.

## Recording trials
```bash
ros2 launch mobile_manipulation record.launch.py name:=trial01     # Ctrl-C to stop; bag in ~/bags/trial01
```

## Dry run without hardware (Gazebo + mock arm + fake block)
```bash
export TURTLEBOT3_MODEL=burger
ros2 launch turtlebot3_gazebo turtlebot3_world.launch.py           # terminal 1
ros2 launch mobile_manipulation dry_run.launch.py                  # terminal 2 (mode:=nav_only, mount_yaw:=0.0 for a front mount also work)
ros2 service call /state_machine/start std_srvs/srv/Trigger        # terminal 3
```

## Tests
```
colcon test --packages-select mobile_manipulation   # or: python -m pytest test
```
- `test_geometry.py` checks the parking math (front and back mounts), the grasp orientation, the floor clearance limit, and the outlier rejection.
- `test_pipeline_math.py` checks the back-projection, the floor-ray depth, the standoff formula, the wrist heights, the turn controller, and the search order.
- `test_nav2_params.py` checks the footprint, tolerances, reversing, scan topic, and AMCL initial pose.
