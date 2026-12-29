# Carrying a physical tote: a trained correction on top of SONIC

Isaac Lab task in which the G1 holds a tote between its hands while SONIC walks.
SONIC is frozen; a small network adds corrections to its leg and waist targets and
to a fixed carry pose of the arms. It is trained with PPO, with load mass and
centre of mass randomised.

```bash
export SONIC_CARRY=$HOME/sonic-carry
export OMNI_KIT_ACCEPT_EULA=YES        # only if you accept NVIDIA's licence
./install.sh                           # tens of GB

# train (about 40 min per 1000 iterations on an RTX 4070 SUPER)
MODE=train BLIND=1 ITERATIONS=1001 MAX_MASS=11 RESIDUAL=$SONIC_CARRY/residual.pt ./run.sh 2048

# evaluate; RESIDUAL=none runs SONIC alone
MODE=eval BLIND=1 RESIDUAL=$PWD/models/residual_v3_blind.pt ./run.sh 1000
MODE=eval RESIDUAL=none ./run.sh 1000
```

Walks with turns and stops (made with the MuJoCo demo's SONIC, then packed for
Isaac Lab with its environment's Python):

```bash
python make_motions.py                 # MuJoCo environment of this repository
python pack_motions.py                 # $SONIC_CARRY/env/bin/python
START=25 ROBOT=$SONIC_CARRY/motions/turns/robot SMPL=$SONIC_CARRY/motions/turns/smpl \
  MODE=eval BLIND=1 RESIDUAL=$PWD/models/residual_v3_blind.pt ./run.sh 1000
```

| File | Content |
|---|---|
| `scene_setup.py` | SONIC environment with the tote added |
| `carry_rl.py` | PPO training and evaluation |
| `make_motions.py`, `pack_motions.py` | walking references with turns and stops |
| `render_gif.py` | replay of recorded episodes in MuJoCo |
| `zigzag.sh` | zigzag route on 24 random layouts, with and without the correction |
| `zigzag_drive.py`, `zigzag_brain.py` | Isaac Lab physics, navigation in a MuJoCo copy |
| `zigzag_layouts.py`, `zigzag_mirror.py` | obstacle layouts, tote in the MuJoCo scene |
| `zigzag_gif.py`, `zigzag_results.json` | replay clip, raw results of the 48 runs |
| `models/residual_v3_blind.pt` | the actor sees only the robot's own state |
| `models/residual_v2.pt` | the actor also sees the exact tote pose |

The published models were trained in stages of 600, 2000 (v2) and 1000 (v3)
iterations, each starting from the previous one. `render_gif.py` takes `.npz`
copies of the arrays in the file written when `TRAJ` is set.

SONIC is NVIDIA's model (NVIDIA Open Model License); its code and weights are
downloaded by `install.sh` and are not part of this repository.
