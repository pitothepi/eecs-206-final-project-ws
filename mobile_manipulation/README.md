# mobile_manipulation

The mission supervisor for the TurtleBot3 Burger + SO-101 robot. It finds the green block on the floor, drives to it, picks it up, carries it to a set drop-off spot, and places it.

## How it fits together

| Machine | What runs there |
|---|---|
| Raspberry Pi | `turtlebot3_bringup` and `robot_bringup.launch.py`. That launch file starts the arm's ros2_control with the `follower/` frame prefix, the wrist camera (gscam), the static TF for the arm mount (`base_link → follower/base_link`), and the optional LiDAR filter. |
| Laptop | `mission.launch.py`. It starts Nav2 with patched burger params, converts the compressed camera stream back to raw, then runs `block_pose_node`, `cartesian_motion_node`, `mission_node` and RViz. |

`mission_node` is a single node. A MultiThreadedExecutor keeps it running, and the mission itself runs in a separate worker thread, so it waits on events and never blocks inside a callback. It uses:
- **Nav2** through the `navigate_to_pose` action.
- **The arm** through `/go_to_pose` and `/go_to_joints` (from `so101_kinematics/cartesian_motion_node`). The gripper is moved with `/go_to_joints` on the `gripper` joint.
- **Vision** through the TF frame `block`, which `block_pose_node` publishes. The node averages about 1 s of readings to get a stable position.

States are published on `/mission_state` and drawn in RViz on `/mission_markers` (green cube = block, blue arrow = parking goal, text = state):
```
LOCALIZE → SCAN → [SEARCH] → PLAN_STANDOFF → TUCK → NAV_APPROACH → SCAN_FINE → PREGRASP → GRASP
→ CLOSE → LIFT → VERIFY_GRASP → TUCK → NAV_DELIVER → PLACE → RELEASE → TUCK → NAV_HOME → DONE | FAILED
```

## Modes (test each half separately)

| `mode` | Needs | Does |
|---|---|---|
| `full` | Arm, camera, TurtleBot, Nav2 | The whole mission. |
| `arm_only` | Arm + camera (or a fake block). No TurtleBot or map. | Scan → pick → place → tuck, all in the arm's own frame. Bench or table test. |
| `nav_only` | TurtleBot + Nav2. No arm. | Park next to the block → wait → drive to the drop-off spot → return home. The block position comes from `fake_block_xy` (with `use_fake_block:=true`) or from the camera. |

```bash
# Arm team, table test, no TurtleBot:
ros2 launch mobile_manipulation robot_bringup.launch.py use_camera:=true      # Pi or laptop with the arm
ros2 launch mobile_manipulation mission.launch.py mode:=arm_only use_nav2:=false use_rviz:=false \
    vision_target_frame:=follower/base_link
#   (no camera? ros2 run mobile_manipulation fake_block_publisher --ros-args
#    -p parent_frame:=follower/base_link -p x:=0.2 -p y:=0.0)

# Robot team, no arm:
ros2 launch mobile_manipulation mission.launch.py mode:=nav_only use_vision:=false run_motion_node:=false \
    use_fake_block:=true fake_block_xy:="[1.5, 0.3]"
```

## Before every run: localization
`mission_node` won't drive until AMCL knows where the robot is (`require_localization`). Click **2D Pose Estimate** in RViz on the robot's real position. Or, for repeated trials from a taped start spot, set `set_initial_pose: true` and `initial_pose` in `mission.yaml`.

## Tuning checklist (real robot)

| Value | Where | How to get it |
|---|---|---|
| `mount_x/y/z`, `mount_yaw` | `robot_bringup.launch.py` args | Tape-measure from the TB3 `base_link` to the arm's base. Yaw is 0 if the arm is on the front, π if it's on the back. |
| `footprint` | `mission.launch.py` arg | A polygon around the TB3, the caster platform and the tucked arm. |
| `allow_reverse` | `mission.launch.py` arg | Set `true` if the arm is on the back. |
| `p_des`, `reach_r_min/max` | `config/mission.yaml` | Run a reach test at floor height. A front-mounted arm gives a positive x, a back-mounted one a negative x. |
| `scan_joints` | `config/mission.yaml` | Pick a pose where the camera looks **down** at the floor past the end of the arm. |
| `tuck_joints` | `config/mission.yaml` | The arm must stay below the LiDAR (about 0.17 m). Otherwise use the LiDAR filter (below). |
| `arm_move_duration_sec` | `config/mission.yaml` | Start slow (5 s), then lower it. |
| `gripper_closed`, `gripper_empty_threshold` | `config/mission.yaml` | Read the gripper joint after closing, once with the block in the jaw and once without. |
| `drop_pose`, `initial_pose` | `config/mission.yaml` | Click the spot on the map in RViz and read off the coordinates. |
| LiDAR filter angles | `config/laser_filter.yaml` | Only needed if the arm or platform shows up in `/scan` in RViz. |

## LiDAR filter (only if needed)
If the arm or caster platform shows up in the laser scan, Nav2 will treat it as an obstacle stuck to the robot. To filter those angles out:
```bash
ros2 launch mobile_manipulation robot_bringup.launch.py use_scan_filter:=true   # Pi: publishes /scan_filtered
ros2 launch mobile_manipulation mission.launch.py scan_topic:=scan_filtered     # laptop: AMCL + costmaps use it
```

## Recording trials
```bash
ros2 launch mobile_manipulation record.launch.py name:=trial01     # Ctrl-C to stop; bag in ~/bags/trial01
```

## Dry run without hardware (Gazebo + mock arm + fake block)
```bash
export TURTLEBOT3_MODEL=burger
ros2 launch turtlebot3_gazebo turtlebot3_world.launch.py           # terminal 1
ros2 launch mobile_manipulation dry_run.launch.py                  # terminal 2 (mode:=nav_only, mount_yaw:=3.14159 also work)
ros2 service call /start_mission std_srvs/srv/Trigger              # terminal 3
```

## Tests
```
colcon test --packages-select mobile_manipulation   # or: python -m pytest test
```
- `test_geometry.py` checks the parking math (front and back mounts), the grasp orientation, the floor clearance limit, and the outlier rejection on detections.
- `test_nav2_params.py` checks the Nav2 param patching: footprint, tolerances, reversing, and the scan topic.
