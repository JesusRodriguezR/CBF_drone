#!/usr/bin/env bash
set -Eeuo pipefail

# Open the complete simulation and monitoring workflow in separate desktop
# terminals. Run this from a logged-in Ubuntu desktop session.

RECOVERY_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_DIR="$RECOVERY_DIR/ros_workspace"
MODEL_DIR="$RECOVERY_DIR/external/crazyflie_simulation_models/crazyflie-simulation/simulator_files/gazebo"

fail() {
  printf 'Error: %s\n' "$*" >&2
  exit 1
}

command -v gnome-terminal >/dev/null 2>&1 || fail 'gnome-terminal is required; run this from the Ubuntu desktop.'
[[ -f /opt/ros/humble/setup.bash ]] || fail 'ROS 2 Humble is not installed. Run install_and_build.sh first.'
[[ -f "$WORKSPACE_DIR/install/setup.bash" ]] || fail 'The workspace is not built. Run install_and_build.sh first.'

mkdir -p /tmp/ros2_logs

open_ros_window() {
  local title="$1"
  local ros_command="$2"
  local terminal_command

  printf -v terminal_command \
    'source %q && source %q && export ROS_LOG_DIR=/tmp/ros2_logs && export GZ_SIM_RESOURCE_PATH=%q:"${GZ_SIM_RESOURCE_PATH:-}" && %s; exec bash' \
    /opt/ros/humble/setup.bash \
    "$WORKSPACE_DIR/install/setup.bash" \
    "$MODEL_DIR" \
    "$ros_command"

  gnome-terminal --title="$title" --working-directory="$WORKSPACE_DIR" -- bash -lc "$terminal_command"
}

open_ros_window \
  'Crazyflie Gazebo + camera + impairment GUI' \
  'ros2 launch ros_gz_crazyflie_bringup crazyflie_simulation.launch.py camera_view:=true impairment_gui:=true baseline_perception:=true perception_log_path:=/tmp/perception_monitoring.csv'

# Give Gazebo and the bridge time to start before the visualizer and trial
# subscribe to the odometry and FSM topics.
printf 'Waiting for the simulation bridge to publish /crazyflie/odom'
set +u
source /opt/ros/humble/setup.bash
source "$WORKSPACE_DIR/install/setup.bash"
set -u
export ROS_LOG_DIR=/tmp/ros2_logs
for _ in $(seq 1 60); do
  if ros2 topic list 2>/dev/null | grep -Fxq '/crazyflie/odom'; then
    printf ' ready.\n'
    break
  fi
  printf '.'
  sleep 1
done

open_ros_window \
  'Greenhouse FSM visualizer' \
  'ros2 run ros_gz_crazyflie_control greenhouse_fsm_visualizer'

open_ros_window \
  'Greenhouse monitoring FSM trial' \
  'ros2 run ros_gz_crazyflie_control greenhouse_fsm_trial --ros-args -p n_lanes:=1 -p observation_duration:=1.5 -p observation_min_frames:=3'

printf 'Opened three terminal windows. Keep them open while the simulation is running.\n'
printf 'Perception data will be saved to /tmp/perception_monitoring.csv\n'
