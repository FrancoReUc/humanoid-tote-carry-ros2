#!/usr/bin/env bash
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HUMANOID_PROJECT_ROOT="$PROJECT_ROOT"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONNOUSERSITE=1
export ROS_LOG_DIR="$PROJECT_ROOT/outputs/ros_logs"
mkdir -p "$ROS_LOG_DIR"
export HUMANOID_ENV="$HOME/miniforge3/envs/humanoid_rl_ros2"
export PATH="$HUMANOID_ENV/bin:$PATH"
export PYTHONPATH="$PROJECT_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
