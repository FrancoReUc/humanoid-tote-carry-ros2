#!/usr/bin/env bash
# usage: SONIC_CARRY=/path/to/workdir [MODE=eval RESIDUAL=...] run.sh NUM_ENVS
set -eo pipefail
: "${SONIC_CARRY:?folder filled by install.sh}" "${OMNI_KIT_ACCEPT_EULA:?set to YES once you have accepted the NVIDIA Omniverse licence}"
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$SONIC_CARRY/env"
export WANDB_MODE=disabled TERM=xterm
python "$HERE/${SCRIPT:-carry_rl.py}"
cd "$SONIC_CARRY/repo"
python gear_sonic/${RUN:-carry_rl_run.py} +checkpoint=sonic_release/last.pt +headless=True ++num_envs="$1" \
  ++manager_env.config.terrain_type=plane +use_encoder=g1 ++manager_env.commands.motion.sample_from_n_initial_frames=${START:-500} \
  "++manager_env.commands.motion.motion_lib_cfg.motion_file=${ROBOT:-$PWD/sample_data/robot_filtered}" \
  "++manager_env.commands.motion.motion_lib_cfg.smpl_motion_file=${SMPL:-$PWD/sample_data/smpl_filtered}"
