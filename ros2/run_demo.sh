#!/usr/bin/env bash
# Usage: ros2/run_demo.sh [layout] [viewer true|false]
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source /opt/ros/jazzy/setup.bash
source "$ROOT/scripts/env.sh"
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export OMP_NUM_THREADS=1
viewer="${2:-false}"
if [ "$viewer" = true ]; then export MUJOCO_GL=glfw; unset PYOPENGL_PLATFORM; fi

python "$ROOT/ros2/sonic_node.py" &
controller=$!
trap 'kill "$controller" 2>/dev/null || true' EXIT
python "$ROOT/ros2/sim_node.py" --ros-args -p layout:="${1:-agv_fast}" -p viewer:="$viewer"
python "$ROOT/ros2/plot_telemetry.py"
