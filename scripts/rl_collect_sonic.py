"""Record how SONIC carrying the tote moves under random velocity commands.

The log is the training data for the motion model of the fast RL simulator
(scripts/rl_fit_motion.py): commands and planar pose at 10 Hz on an open floor,
including stops, starts, reversing and abrupt changes.
"""

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import eval_sensed as sensed_eval  # noqa: E402
import eval_sonic_baseline as es  # noqa: E402
import verify_mjx_policies as vmp  # noqa: E402
from g1_tote_carry import policy_interface as pi  # noqa: E402
from g1_tote_carry import sonic_task as st  # noqa: E402

SECONDS = 20.0
PERIOD = 0.1     # decision period of the RL policy
STEPS = int(round(PERIOD / pi.CONTROL_DT))


class _NoContacts:
    def update(self, *args):
        pass


def random_command(rng):
    kind = rng.random()
    if kind < 0.15:
        return np.zeros(3)
    vx = -rng.uniform(0.3, 0.45) if kind < 0.25 else rng.uniform(0.3, 0.6)
    wz = 0.0 if rng.random() < 0.3 else rng.uniform(-0.8, 0.8)
    return np.array([vx, 0.0, wz])


def run(seed):
    rng = np.random.default_rng(seed)
    sim = vmp.CarrySimulation(2.5)
    es.apply_gains(sim)
    sim.reset()
    # CarrySimulation has no AGV; step_sonic only needs these two members.
    sim.time, sim.set_agv = 0.0, lambda t: None
    d = sim.data
    task = st.SonicTask(es.sc.SonicController(es.DEFAULT_MODELS))
    task.reset(d.qpos[:36])
    command, hold, rows, fell = np.zeros(3), 0, [], False
    for i in range(int(round(SECONDS / PERIOD))):
        if hold == 0:
            command, hold = random_command(rng), int(rng.integers(3, 25))
        hold -= 1
        rows.append((command[0], command[2], d.qpos[0], d.qpos[1], vmp.yaw_of(d.qpos[3:7])))
        for _ in range(STEPS):
            targets = task.targets(d.qpos[:36], d.qvel[6:35], d.sensordata[sim.gyro:sim.gyro + 3], d.qpos[3:7], command)
            es.step_sonic(sim, targets, _NoContacts())
        if sim.fallen():
            fell = True
            break
    return np.array(rows, dtype=np.float32), fell


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=480)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", default=str(ROOT / "outputs" / "rl" / "sonic_motion.npz"))
    args = parser.parse_args()
    with Pool(args.workers, initializer=sensed_eval.single_thread) as pool:
        episodes = []
        for rows, fell in pool.imap(run, range(args.episodes), chunksize=1):
            episodes.append((rows, fell))
            if len(episodes) % 40 == 0:
                print(f"{len(episodes)}/{args.episodes} falls={sum(f for _, f in episodes)}", flush=True)
    np.savez_compressed(
        args.output, data=np.concatenate([r for r, _ in episodes]),
        length=np.array([len(r) for r, _ in episodes]), fell=np.array([f for _, f in episodes]),
    )
    print(f"saved {args.output}: {sum(len(r) for r, _ in episodes) * PERIOD:.0f} s, "
          f"falls={sum(f for _, f in episodes)}/{args.episodes}")


if __name__ == "__main__":
    main()
