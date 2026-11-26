#!/usr/bin/env bash
set -Eeuo pipefail

# Install ROS 2 Humble and the runtime/build dependencies for this restored
# Crazyflie Gazebo workspace, then build the workspace.

RECOVERY_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_DIR="$RECOVERY_DIR/ros_workspace"

fail() {
  printf 'Error: %s\n' "$*" >&2
  exit 1
}

[[ -f /etc/os-release ]] || fail 'Cannot identify the operating system.'
# shellcheck disable=SC1091
source /etc/os-release
[[ "${ID:-}" == ubuntu && "${VERSION_ID:-}" == "22.04" ]] || \
  fail 'This installer targets Ubuntu 22.04 (Jammy), the platform documented for this workspace.'

command -v sudo >/dev/null 2>&1 || fail 'sudo is required to install system packages.'
command -v curl >/dev/null 2>&1 || fail 'curl is required. Install it, then rerun this script.'
sudo -v

printf '\n==> Enabling Ubuntu Universe and preparing the ROS package source\n'
sudo apt-get update
sudo apt-get install -y software-properties-common curl ca-certificates
sudo add-apt-repository -y universe

# Install the official ROS repository configuration package. It supplies the
# signing key and apt source for this Ubuntu release.
ROS_APT_SOURCE_VERSION="$(curl -fsSL https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest \
  | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' \
  | head -n 1)"
[[ -n "$ROS_APT_SOURCE_VERSION" ]] || fail 'Could not determine the latest ros2-apt-source release.'
ROS_APT_SOURCE_DEB="/tmp/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.${UBUNTU_CODENAME:-jammy}_all.deb"
curl -fL --retry 3 \
  "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.${UBUNTU_CODENAME:-jammy}_all.deb" \
  -o "$ROS_APT_SOURCE_DEB"
sudo dpkg -i "$ROS_APT_SOURCE_DEB"
rm -f "$ROS_APT_SOURCE_DEB"

printf '\n==> Installing ROS 2 Humble, Gazebo integration, and project tools\n'
sudo apt-get update
sudo apt-get install -y \
  ros-humble-desktop \
  ros-humble-ros-gz \
  ros-humble-sdformat-urdf \
  ros-humble-joint-state-publisher-gui \
  ros-humble-rqt-image-view \
  python3-colcon-common-extensions \
  python3-rosdep \
  python3-tk \
  python3-numpy

printf '\n==> Initializing rosdep\n'
if [[ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]]; then
  sudo rosdep init
else
  printf 'rosdep is already initialized.\n'
fi
rosdep update

printf '\n==> Installing any remaining package.xml dependencies\n'
# shellcheck disable=SC1091
source /opt/ros/humble/setup.bash
rosdep install --from-paths "$WORKSPACE_DIR/src" --ignore-src --rosdistro humble -r -y

printf '\n==> Building the recovery workspace\n'
cd "$WORKSPACE_DIR"
colcon build --symlink-install

printf '\nInstallation and build completed. In each new terminal, run:\n'
printf '  source /opt/ros/humble/setup.bash\n'
printf '  source "%s/install/setup.bash"\n' "$WORKSPACE_DIR"
printf '  export GZ_SIM_RESOURCE_PATH="%s/external/crazyflie_simulation_models/crazyflie-simulation/simulator_files/gazebo:${GZ_SIM_RESOURCE_PATH:-}"\n' "$RECOVERY_DIR"
printf '\nThen launch the simulation with:\n'
printf '  ros2 launch ros_gz_crazyflie_bringup crazyflie_simulation.launch.py\n'
