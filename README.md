# Humanoid tote carry with ROS 2

A Unitree G1 (29 DoF) takes crates from a shelf with its fingers and carries loads
through a warehouse. Everything runs in simulation.

## Shelf pick and carry

The robot takes a loose crate (1 to 6 kg) from a shelf with its fingers, carries it
about 13 m between obstacles and puts it down on a table. A head depth camera finds
the crate. This is a chain of skills on top of SONIC, with a small learned correction.

![G1 picking a 6 kg crate from a shelf and carrying it to a table](docs/shelf_chain.gif)

The clip shows one successful run. Over 96 random situations not used for tuning
(MuJoCo), the crate ended level on the table in 85, against 78 without the learned
correction, a gap that could be chance. Method, tables and limitations are in
[shelf_chain](shelf_chain/).

## Warehouse carry

The robot carries a 2.5 kg tote down an aisle, goes around a pallet and gives way
to a moving AGV.

![G1 carrying a tote past a pallet and an AGV](docs/demo.gif)

The project compares locomotion policies trained here (PPO in MJX and Isaac Lab)
with NVIDIA SONIC, a pretrained whole-body controller. SONIC was not trained in
this project; it drives the legs and waist, and the warehouse demo uses it.
The arms always use classical bimanual control (damped least squares IK and PD).

## Results

### Warehouse task with SONIC

Success means reaching the goal without a fall or any contact.

| Layouts | Success | Falls |
|---|---|---|
| 11 hand-written | 11/11 | 0 |
| 30 random (seed 7) | 30/30 | 0 |
| 60 random (seeds 11 and 23), not used for tuning | 60/60 | 0 |

Two facts about SONIC are built into the task settings. It walks slower than
asked while carrying, so the forward command is multiplied by 1.3. It keeps
walking about 0.3 m after a stop command, so the navigator plans its stops with
that distance. Both values were chosen using the first two rows.
The best policy trained here reached 3/11.

### Straight walk with loads and pushes

Command 0.6 m/s for 6 s. Pushes last 0.1 s, with 2.5 kg, 8 trials per force.

![Distance with load and push survival](docs/ablation.png)

| Controller | Distance with 2.5 kg | No fall at 320 N |
|---|---|---|
| NVIDIA SONIC (pretrained) | 2.64 m | 8/8 |
| Isaac Lab v8 | 3.32 m | 8/8 |
| Isaac Lab v11 | 3.28 m | 4/8 |
| MJX with domain randomization | 1.50 m | 1/8 |
| MJX without domain randomization | 1.31 m | 7/8 |

The MJX policies barely move forward, so their push survival is not comparable
with the others. This test uses the command as is, without the 1.3 factor.

### Zigzag route

A 52 m route with six corners, boxes, a pallet and five AGVs in two lanes. The
classical navigator drives each straight leg with the LiDAR and the camera
detector, using the true pose, and pure pursuit takes the corners. The robot
reaches the end in 134 s with no contact. It is a single scenario.

![Zigzag route with boxes and AGVs](docs/route.gif)

```bash
python scripts/route_demo.py
```

### Navigation without ground truth

The results above use the true pose and range hits labelled as static or moving.
`perception.py` replaces both: hits that lie on the SLAM map are dropped, the rest
are clustered and tracked, and an object counts as moving only once it moves. In
the ROS 2 run the pose comes from AMCL.

| Success, no contacts | 11 layouts | 30 random | fresh layouts |
|---|---|---|---|
| True pose, labelled hits | 11/11 | 30/30 | 60/60 |
| True pose, LiDAR and map | 11/11 | 24/30 | 55/60 |
| AMCL pose, LiDAR and map | 11/11 | not run | 22/30 |
| True pose, plus camera detector | 10/11 | 26/30 | 58/60 |
| AMCL pose, plus camera detector | 10/11 | not run | 26/30 |

The perception was adjusted while looking at the first two columns, so the fresh
column is the fair one. Without the labels, a parked AGV is just another obstacle
until it starts, and by then the robot is often close to the pallet. Backing out
when stuck recovers most of these runs, not all: some still end in contacts or a
fall.

The camera rows add a YOLO11 detector, trained on synthetic images in a separate
project, so that an AGV counts as a vehicle while it still stands
(`vehicle_camera.py`; `CAMERA=true ros2/run_sensed.sh`). With AMCL, 3 of 41 runs
end in a fall with the camera and 5 without it. The ROS runs are not exactly
repeatable, so small differences between them mean little.

![Robot and its LiDAR view](docs/perception.gif)

```bash
ros2/run_sensed.sh pallet_right
python scripts/eval_sensed.py
```

### Learned navigator

A second navigator replaces the hand-written planner with a small network that
reads the LiDAR, the pose estimate and its own recent commands. SONIC still does
the walking.

![Classical and learned navigator on the same layout](docs/learned_navigator.gif)

The clip shows a layout picked because the classical navigator does not finish it.

| Success, no contacts (falls) | Classical, with camera | Learned, LiDAR only |
|---|---|---|
| 101 layouts, true pose, 40 s limit | 85 (2) | 100 (0) |
| 41 layouts, AMCL pose in ROS, 60 s limit | 37 (0) | 30 (11) |

The learned navigator is ahead with the true pose and clearly behind with AMCL,
where it falls often, so the classical one remains the default. It is also slower
(about 29 s against 24 s) and specific to this aisle. Neither solves an AGV that
stops in its own lane.

How it was trained:

1. Record how SONIC follows random velocity commands (`rl_collect_sonic.py`).
2. Fit a motion model and a fall-risk model to it (`rl_fit_motion.py`).
3. In a planar GPU simulator built on those models, imitate a hand-written pilot
   that sees the true state, using only the LiDAR (`rl_train.py --imitate`).

What did not work (measured before a later fix to how the tote weight turns with
the robot):

- PPO from scratch learned to pass the pallet but never to wait for the AGV,
  also when the actor saw the true state.
- Continuing from the imitation policy with PPO made it faster (18 s), but it
  fell once and touched obstacles in the 101 layouts.
- Letting the AGV brake for the robot (`FLEET=true`) did not raise success
  (92 of 101 with and without) and added contacts, so it is off by default.

```bash
RL=$PWD/models/rl_navigator.npz ros2/run_sensed.sh default
python scripts/eval_sensed.py --modes rl
```

Training needs PyTorch with a CUDA GPU, which `requirements.txt` does not include.

## ROS 2 nodes

| Node | Role |
|---|---|
| `ros2/sim_node.py` | MuJoCo, simulated range sensing, navigation, arm control, telemetry |
| `ros2/sonic_node.py` | SONIC ONNX models: state and velocity command to joint targets |

The nodes exchange `JointState`, `Imu`, `Odometry` and `TwistStamped` messages.
The loop is lockstep, so a run is repeatable: physics advances only when the
targets for the current state arrive.

![Telemetry of one run](docs/telemetry.png)

## Setup

Tested on Ubuntu 24.04 with ROS 2 Jazzy and Python 3.12. The launch script
expects a conda environment at `~/miniforge3/envs/humanoid_rl_ros2`.

```bash
conda create -n humanoid_rl_ros2 python=3.12
conda activate humanoid_rl_ros2
pip install -r requirements.txt
```

Download `model_encoder.onnx`, `model_decoder.onnx` and `planner_sonic.onnx`
from [nvidia/GEAR-SONIC](https://huggingface.co/nvidia/GEAR-SONIC) into
`outputs/sonic_work/third_party/sonic/`.

## Run

```bash
ros2/run_demo.sh agv_fast
ros2/run_demo.sh agv_fast true    # with the MuJoCo viewer
```

Without ROS 2:

```bash
source scripts/env.sh
python scripts/eval_sonic_baseline.py
python scripts/check_stop_distance.py
python scripts/ablation_phase3.py
python -m pytest -q
```

## Carrying a physical tote (Isaac Lab)

In the warehouse task the tote is placed in the hands at every step, so it cannot
fall. This experiment makes it a real body resting on the hands, and trains a
small correction on top of the frozen SONIC controller ([isaac_carry](isaac_carry/)).

![10 kg tote: SONIC alone and with the correction](docs/carry_10kg.gif)

The clip is one episode picked to show the difference.

| Success in 20 s (of 200 per mass) | SONIC alone | Correction, robot state only | Correction, exact tote pose |
|---|---|---|---|
| 2.5 kg | 198 | 200 | 200 |
| 4 kg | 189 | 199 | 200 |
| 6 kg | 88 | 191 | 196 |
| 8 kg | 50 | 142 | 161 |
| 10 kg | 49 | 106 | 131 |
| Total (of 1000) | 574 | 838 | 888 |
| Robot falls | 140 | 45 | 23 |

Success means no robot fall and no lost tote. Each mass is tested with the centre
of mass centred, moved 8 cm back or forward, and 10 cm to the side. A load moved
forward is still the hard case: at 10 kg it is always lost.

The same models on walks they were not trained on (success of 1000):

| Walk | SONIC alone | Correction, robot state only | Correction, exact tote pose |
|---|---|---|---|
| Turns | 699 | 830 | 644 |
| Stops | 690 | 821 | 731 |
| Turns and stops | 699 | 831 | 660 |

The version that only sees the robot holds up on these walks. The one trained with
the exact tote pose does worse than SONIC alone when the robot turns.

![8 kg tote while turning and stopping](docs/carry_turns.gif)

Read these numbers with care:

- Training used only a straight walk (SONIC's sample motion).
- The arms start from a carry pose set by hand, and the tote has a rim that rests
  on the hands. Holding a plain box by friction did much worse.
- The arm joints are stiffer than in SONIC's own settings.
- Simulation only. The MuJoCo warehouse demo still places the tote in the hands.

### The zigzag route with a tote that can fall

Here Isaac Lab runs the physics of the robot, the tote and the correction, while a
MuJoCo copy of the warehouse follows the robot, simulates the LiDAR and the
camera, navigates and runs SONIC ([zigzag_brain.py](isaac_carry/zigzag_brain.py)).

![Zigzag route with three loads, SONIC alone and with the correction](docs/carry_zigzag.gif)

The clip shows one run of each of three hand-set layouts. For the numbers, 24
random layouts were run with and without the correction (6 layouts per mass),
using the version that sees only the robot.

| Reached the goal | SONIC alone | SONIC + correction |
|---|---|---|
| 3 kg | 4 of 6 | 6 of 6 |
| 5 kg | 6 of 6 | 5 of 6 |
| 7 kg | 0 of 6 | 4 of 6 |
| 9 kg | 0 of 6 | 0 of 6 |
| Total | 10 of 24 | 15 of 24 |

- At 7 kg SONIC alone lost the tote every time and the corrected robot never did;
  its two failures ran out of time (240 s).
- At 3 and 5 kg there is no clear difference.
- At 9 kg both lose the tote within 3 s of starting from a standstill. The cause
  has not been examined.
- At 7 kg the corrected runs touched walls or obstacles 22 times in total.
- Obstacles exist only in the MuJoCo copy, so in Isaac Lab nothing can knock the
  tote.
- Six layouts per mass is a small sample.

```bash
SONIC_CARRY=$HOME/sonic-carry OMNI_KIT_ACCEPT_EULA=YES isaac_carry/zigzag.sh outputs/zigzag
```

## Limitations

- Simulation only. Nothing was tested on a real robot.
- The learned navigator fails when a vehicle stands behind the robot from the
  start: in training that always meant that no AGV would come.
- The tote is placed at the carry pose every step. Its weight is applied to the
  torso as a force and a torque, but its inertia and contacts do not push back.
- The range sensing is simulated: the LiDAR does not see the robot or the tote.
  The main results also assume a perfect pose and labelled hits (see above).
- The AGV follows a fixed path.
- SONIC observes the arm joints of its own planner instead of the real ones;
  with the real ones it crouches and falls.
- The Isaac Lab v11 policy depends on a walking reference that is not included.

## Third-party components

- Unitree G1 model from
  [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie),
  BSD-3-Clause, see `assets/unitree_g1/LICENSE`.
- SONIC from
  [GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl):
  code under Apache-2.0, weights under the NVIDIA Open Model License. The
  weights are not included in this repository.

## License

MIT, see `LICENSE`. Third-party models and weights keep their own licenses.

**Keywords:** humanoid robot, Unitree G1, loco-manipulation, warehouse
navigation, obstacle avoidance, AGV, LiDAR, SLAM, AMCL, ROS 2 Jazzy, MuJoCo,
NVIDIA SONIC, imitation learning, DAgger, PPO, sim-to-sim.
