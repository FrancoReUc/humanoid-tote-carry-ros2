#!/usr/bin/env bash
# Environment for SONIC training in its own folder: Isaac Sim 5.1, Isaac Lab 2.3.2, SONIC weights.
# usage: SONIC_CARRY=/path/to/workdir install.sh   (tens of GB)
set -eo pipefail
: "${SONIC_CARRY:?target folder}" "${OMNI_KIT_ACCEPT_EULA:?set to YES once you have accepted the NVIDIA Omniverse licence}"
mkdir -p "$SONIC_CARRY" && cd "$SONIC_CARRY"
source "$(conda info --base)/etc/profile.d/conda.sh"
[ -d env ] || conda create -y -q -p "$PWD/env" python=3.11
conda activate "$PWD/env"
python -m pip install -q --upgrade pip
python -m pip install -q "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
python -m pip install -q torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
[ -d IsaacLab ] || git clone -q --depth 1 --branch v2.3.2 https://github.com/isaac-sim/IsaacLab.git
python -m pip install -q "setuptools<70"
python -m pip install -q flatdict==4.0.1 --no-build-isolation
(cd IsaacLab && TERM=xterm ./isaaclab.sh --install none)
[ -d repo ] || GIT_LFS_SKIP_SMUDGE=1 git clone -q --depth 1 https://github.com/NVlabs/GR00T-WholeBodyControl.git repo
(cd repo && git lfs pull --include="gear_sonic/data/**")
python -m pip install -q -e "repo/gear_sonic[training]"
python -m pip install -q huggingface_hub "pyarrow<20" datasets==3.6.0 tensordict==0.9.1 vector_quantize_pytorch==1.27.21
(cd repo && python download_from_hf.py --training --no-smpl && python download_from_hf.py --sample)
echo "done: $SONIC_CARRY"
