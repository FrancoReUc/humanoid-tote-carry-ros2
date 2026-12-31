# Shelf pick and carry

A Unitree G1 with three-finger hands walks up to a shelf, takes a loose crate by
its side bars, carries it about 13 m in a zigzag between three obstacles and puts
it down on a table. The crate weighs 1 to 6 kg. Everything runs in simulation.

![G1 picking a 6 kg crate from a shelf and carrying it to a table](../docs/shelf_chain.gif)

The clip shows one successful run with a 6 kg crate, at 4x speed (2x while picking
and putting down). The panel on the right shows the plan view and the active skill.

## Method

The task is a chain of skills. The main steps end with a check, and the approach
to the shelf and to the table is repeated when the check fails.

| Skill | How it works |
|---|---|
| Walk up | A head depth camera finds the crate; the robot stops at arm's length |
| Pick | Fingers close around the bars, the crate is lifted 4 cm |
| Carry | Backs out, then follows the route by pure pursuit |
| To the table | Stops in front of the table |
| Put down, let go, step back | Lowers the crate until it stands, then opens the hands |

- **Legs and waist:** NVIDIA SONIC, a pretrained whole-body controller. It was not
  trained in this project.
- **Arms:** scripted wrist targets, damped least squares IK and a slow correction
  for the load.
- **Learned part:** a small residual network trained with PPO in Isaac Lab adds
  corrections to all 43 joints, fingers included.
- **Camera:** simulated depth with noise. No marker and no colour is used. The lid
  is square, so the side bars are needed to tell its heading.

## Results

The full chain was run in MuJoCo on 96 random situations that were not used for
tuning. Shelf height, crate position, mass, centre of mass and start pose vary.
Success means that the crate stands level on the table at the end.

| Controller | Success | 1 kg | 2.5 kg | 4 kg | 6 kg |
|---|---|---|---|---|---|
| Script with residual network A (used) | 85/96 | 21/24 | 22/24 | 22/24 | 20/24 |
| Script only | 78/96 | 21/24 | 19/24 | 20/24 | 18/24 |
| Script with residual network B | 71/96 | 19/24 | 20/24 | 21/24 | 11/24 |

Network A was trained on the pick and a short walk. Network B was trained further
on 28 long random routes. The gap between network A and the script alone is small
and could be chance.

With network A, the median distance between the crate and its intended place is
6 cm, and the largest is 23 cm. The robot reached the table position at the first
try in 45 of the 85 successful runs. It touched an obstacle in 2 of the 96 runs.

### What made the difference

Before the changes below, no 6 kg crate reached the table. Most of the gain came
from the control, not from the network:

- Carrying the crate 6 cm closer to the body. Further out, its weight made the
  robot walk forward even when it was told to step back.
- Lifting it 4 cm instead of 6 cm when it leaves the shelf.
- Standing closer to low shelves, where the arms reach less far.

### Transfer between simulators

| Long routes in Isaac Lab | Success |
|---|---|
| Network B | 916/1008 |
| Script only | 606/1008 |
| Network A | 480/1008 |

Network B is clearly ahead in the simulator it was trained in and falls behind in
MuJoCo. The cause is not known yet.

## Limitations

- Simulation only; nothing was tested on a real robot.
- The positions of the robot, the table and the obstacles come from the simulator.
  Only the crate is found by the camera, starting from a guess within 5 cm.
- Of the 11 failures, 8 are crates lost while leaving the shelf or on the way.
- The obstacles do not move.

## Run

Follow the setup in the [main README](../README.md) (environment and SONIC models).
The hands are read from a clone of
[GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl):

```bash
export SONIC_REPO=/path/to/GR00T-WholeBodyControl
source scripts/env.sh
cd shelf_chain
DRAW=22 python chain.py 46 data/network_a.npz              # one case, as in the clip
DRAW=22 python chaingif.py 46 chain.gif data/network_a.npz
./run_set.sh ../outputs/shelf_a 22 5 a                     # 48 cases, 5 at a time
```

The tables use sets 22 and 23; every run is listed in [results.csv](results.csv).
The Isaac Lab training code is not included.

| File | Content |
|---|---|
| `chain.py` | The skills and their checks |
| `fshelf.py`, `brake.py` | Walking up, stopping, finger pick |
| `eye.py` | Head depth camera and crate pose |
| `hook.py`, `fingers.py`, `palmup.py` | Hand model and arm control |
| `mj.py`, `pick.py`, `carry_mujoco.py` | Simulation, network inputs, SONIC |
