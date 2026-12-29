#!/usr/bin/env bash
# Usage: ros2/run_nav.sh [layout]   (needs the map of run_mapping.sh)
set -eom pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common_env.sh"
layout="${1:-static_only}"
/usr/bin/python3 "$ROOT/ros2/make_nav_params.py" "$OUT"
trap cleanup EXIT

python "$ROOT/ros2/sonic_node.py" > "$OUT/nav_sonic_$layout.log" 2>&1 &
/opt/ros/jazzy/bin/ros2 launch nav2_bringup bringup_launch.py map:="$OUT/aisle.yaml" \
  params_file:="$OUT/nav2.yaml" use_sim_time:=True use_composition:=False \
  > "$OUT/nav2_$layout.log" 2>&1 &
python "$ROOT/ros2/nav_sim_node.py" --ros-args -p layout:="$layout" -p seconds:=90.0 \
  -p log:="$OUT/nav_$layout.csv" > "$OUT/nav_sim_$layout.log" 2>&1 &
sim=$!
for _ in $(seq 60); do
  grep -q "Managed nodes are active.*" "$OUT/nav2_$layout.log" 2>/dev/null &&
    [ "$(grep -c "Managed nodes are active" "$OUT/nav2_$layout.log")" -ge 2 ] && break
  sleep 1
done
/opt/ros/jazzy/bin/ros2 action send_goal /navigate_to_pose nav2_msgs/action/NavigateToPose \
  "{pose: {header: {frame_id: map}, pose: {position: {x: 5.0, y: 0.0}, orientation: {w: 1.0}}}}" \
  > "$OUT/goal_$layout.log" 2>&1 &
wait "$sim"
grep -h "g1_mujoco_sim" "$OUT/nav_sim_$layout.log" | tail -1
