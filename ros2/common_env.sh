# Sourced by the launch scripts.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source /opt/ros/jazzy/setup.bash
source "$ROOT/scripts/env.sh"
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export OMP_NUM_THREADS=1
OUT="$ROOT/outputs/phase5"
mkdir -p "$OUT"
# Stop every background job, with its children, when the script ends.
cleanup() {
  for pid in $(jobs -p); do kill -INT -- "-$pid" 2>/dev/null || true; done
  sleep 3
  for pid in $(jobs -p); do kill -KILL -- "-$pid" 2>/dev/null || true; done
}
