# CLAUDE.md

EE106A final project: a TurtleBot3 Burger with an SO-101 arm on top finds a **plushie** on the floor, parks next to it with Nav2, picks it up with MoveIt, drives it to a drop-off spot and places it.

## Target object: a plushie (docs and code still say "ball" / "block")
- The target is a plushie. `mobile_manipulation/README.md`, `pipeline.yaml` comments and the code still describe a rigid 6.5 cm yellow tennis ball, and the TF frame is still `block`. Treat "ball" and "block" in names as legacy; don't rename the `block` TF without changing every consumer (vision node, `block_locator.py`, state machine, RViz).
- The ball assumptions that matter for a soft plushie: `object_diameter` (sets the vision floor plane and the grasp/place heights), `table_clearance` (closes just below the center of a sphere), `gripper_open`, and `gripper_closed` / `gripper_empty_threshold` (a squishy object closes further than a rigid one). Recheck these against the real plushie rather than trusting the defaults.
- Vision is color thresholding (HSV) in `vision/config/block_pose.yaml` (yellow, hue 20–35); `block_pose_green.yaml` is an alternative. Make sure the range matches the plushie's color.

## Layout
- Colcon workspace root: `project_ws/` (holds `build/`, `install/`, `log/`). **The git repo is `src/`**, not the workspace root.
- `mobile_manipulation/`: the team's pipeline (state machine, Nav2 parking, arm planner). Main doc: `mobile_manipulation/README.md`.
- `vision/` (git submodule, package `block_perception`): `block_pose_node` detects the target and publishes the `block` TF. Its README is empty; see `vision/docs/arm_camera_test.md` and the code.
- `so101-ros-physical-ai/`: vendored upstream SO-101 arm stack (bringup, MoveIt config, description, kinematics, teleop). Has its own detailed READMEs. `feetech_ros2_driver/` inside it is a submodule on a fork branch (`feat/joint-config-and-calibration`). Its `pixi.toml` targets ROS Jazzy and is **not** used here; ignore it. Packages like `so101_inference`, `policy_server`, `rosbag_to_lerobot`, `episode_recorder` are upstream learning tooling and are not part of the mission.
- `magic_words.txt`: the run commands in order, per machine. Most up-to-date cheat sheet.

## Build and test
ROS 2 **Humble**, plain colcon (no symlink install), run from the workspace root:
```bash
cd ~/ee106a/fa26/class/ee106a-afe/repos/project_ws   # adjust to your checkout
source /opt/ros/humble/setup.bash
colcon build                      # or: colcon build --packages-select mobile_manipulation
source install/setup.bash
colcon test --packages-select mobile_manipulation   # or: cd src/mobile_manipulation && python -m pytest test
```
Python packages are not symlink-installed, so rebuild after editing them before launching.

## Runtime architecture (details in `mobile_manipulation/README.md`)
- **Raspberry Pi**: `turtlebot3_bringup robot.launch.py` and `mobile_manipulation robot_bringup.launch.py` (arm via `follower_split`, wrist camera, arm mount TF).
- **Laptop**: `mobile_manipulation mission.launch.py` (Nav2, image relay, `block_pose_node`, `move_group`, `so101_arm_planner`, `state_machine`, RViz).
- Both machines: same `ROS_DOMAIN_ID`, `TURTLEBOT3_MODEL=burger`, synced clocks.
- Start with `ros2 service call /state_machine/start std_srvs/srv/Trigger` after setting the robot pose in RViz (or `initial_pose:=`).
- After the grasp the arm holds the plushie in `carry_joints` (not `tuck`) and, with `deliver_to: person` (default), the state machine finds a person (`person_detector_node`, TF `person`), approaches front first, presents the arm side and opens after `handover_wait_sec`. No person found -> the old drop-off. `test/test_carry_pose.py` checks the carry pose by FK against the URDF.
- Test modes: `mode:=full | arm_only | nav_only`, `bench:=true` for arm on a table, `dry_run.launch.py` for Gazebo without hardware.

## Gotchas
- **TF prefix**: the arm's TF tree uses the `follower/` prefix so its `base_link` doesn't collide with the TurtleBot's. MoveIt's model is unprefixed, so the arm planner computes targets in `follower/base_link` and sends them to IK as `base_link` (`ik_frame` param).
- IK link is `gripper_frame_link` (fingertips), `gripper_length: 0`. The README notes where this differs from the lab 5 UR7e spec.
- **The arm is mounted on the back.** Defaults reflect this: `mount_x` −0.12 / `mount_yaw` π (`robot_bringup`, `dry_run`), `arm_on_back: true` (`pipeline.yaml`), `allow_reverse` true and a rear-extended `footprint` (`mission.launch.py`).
- **The Pi runs only the stock TB3 stack plus `robot_bringup`**, so the LiDAR filter (`laser_filters`, `config/laser_filter.yaml`) runs on the laptop in `mission.launch.py`: `/scan` → `/scan_filtered`, used by Nav2. `use_scan_filter:=false` turns it off. `robot_bringup`'s own `use_scan_filter` stays off.
- Most tunables live in `mobile_manipulation/config/pipeline.yaml` and `mission.launch.py` args; the README has a tuning table.

## Status
As of the last commits (Dec 2026), the Nav2 movement planner was described as a template still needing testing on the real robot.
