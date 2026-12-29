"""Topic names and setup shared by the two ROS 2 nodes."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

JOINT_STATES = "/g1/joint_states"
IMU = "/g1/imu"
ODOM = "/g1/odom"
CMD_VEL = "/g1/cmd_vel"
TARGETS = "/g1/joint_targets"
STATE = "/g1/nav_state"
JOINT_NAMES_COUNT = 29


def stamp_key(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec
