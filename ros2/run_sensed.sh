#!/usr/bin/env bash
# Usage: ros2/run_sensed.sh [layout]     (RECORD=file.npz keeps frames for scripts/render_sensed.py)
# CAMERA=true adds the AGV detector of the agv-synthetic-detector project.
# FLEET=true lets the AGV brake while the robot is in its lane.
# RL=$PWD/models/rl_navigator.npz walks with the learned navigator instead (scripts/rl_train.py).
# The built-in navigator on the LiDAR scan and the AMCL pose, with the map of assets/maps.
set -eom pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common_env.sh"
OUT="$ROOT/outputs/phase7"
mkdir -p "$OUT"
layout="${1:-agv_fast}"
/usr/bin/python3 "$ROOT/ros2/make_nav_params.py" "$OUT"
trap cleanup EXIT

python "$ROOT/ros2/sonic_node.py" > "$OUT/sonic_$layout.log" 2>&1 &
/opt/ros/jazzy/bin/ros2 launch nav2_bringup localization_launch.py map:="$ROOT/assets/maps/aisle.yaml" \
  params_file:="$OUT/nav2.yaml" use_sim_time:=True use_composition:=False \
  > "$OUT/amcl_$layout.log" 2>&1 &
python "$ROOT/ros2/nav_sim_node.py" --ros-args -p sensed:=true -p camera:="${CAMERA:-false}" -p fleet:="${FLEET:-false}" -p rl:="${RL:-none}" -p layout:="$layout" -p seconds:=60.0 \
  -p log:="$OUT/sensed_$layout.csv" ${RECORD:+-p record:="$RECORD"} > "$OUT/sim_$layout.log" 2>&1 &
wait $!
grep -h "g1_mujoco_sim" "$OUT/sim_$layout.log" | tail -1
