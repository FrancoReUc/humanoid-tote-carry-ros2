#!/usr/bin/env bash
# Build the aisle map with slam_toolbox. Output: outputs/phase5/aisle.{pgm,yaml}
set -eom pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common_env.sh"
/usr/bin/python3 "$ROOT/ros2/make_nav_params.py" "$OUT"
trap cleanup EXIT

python "$ROOT/ros2/sonic_node.py" > "$OUT/map_sonic.log" 2>&1 &
/opt/ros/jazzy/bin/ros2 launch slam_toolbox online_async_launch.py \
  use_sim_time:=true slam_params_file:="$OUT/slam.yaml" > "$OUT/slam.log" 2>&1 &
python "$ROOT/ros2/nav_sim_node.py" --ros-args -p mapping:=true -p seconds:=35.0 \
  -p log:="$OUT/mapping.csv" > "$OUT/map_sim.log" 2>&1 &
sim=$!
sleep 27
/opt/ros/jazzy/bin/ros2 run nav2_map_server map_saver_cli -f "$OUT/aisle" \
  --ros-args -p use_sim_time:=true -p map_subscribe_transient_local:=true
wait "$sim"
