"""How much tote mass and centre-of-mass offset SONIC tolerates, without training.

Open floor, the same 23 s of walking, turning and stopping in five variants,
with commands in the range the navigator uses (abrupt commands make SONIC fall
even with the nominal load). Only the effect on balance is measured: the arms are position
controlled and the load acts on the torso, so grip and arm strength are not.
"""

import argparse
import json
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

MASSES = (2.5, 4.0, 6.0, 8.0, 10.0, 12.0)
# Centre of mass moved (forward, left) from the carry point, metres.
OFFSETS = {"centred": (0.0, 0.0), "back 0.10": (-0.1, 0.0), "forward 0.10": (0.1, 0.0),
           "forward 0.20": (0.2, 0.0), "side 0.10": (0.0, 0.1), "side 0.20": (0.0, 0.2)}
# (seconds, vx, wz): the range of commands the navigator uses, no reversing.
SCRIPT = ((4, 0.45, 0.0), (3, 0.36, 0.4), (3, 0.36, -0.4), (2, 0.0, 0.0), (4, 0.45, 0.0), (3, 0.36, 0.3),
          (2, 0.0, 0.0), (2, 0.45, 0.0))
VARIANTS = 10


class _NoContacts:
    def update(self, *args):
        pass


def run(job):
    mass, name, variant = job
    sim = vmp.CarrySimulation(2.5)
    sim.tote_mass = mass        # past the 5 kg the training task allows, on purpose
    es.apply_gains(sim)
    sim.reset()
    sim.time, sim.set_agv = 0.0, lambda t: None
    offset = OFFSETS[name]
    load = sim.load_tote
    sim.load_tote = lambda: load(offset)
    d = sim.data
    task = st.SonicTask(es.sc.SonicController(es.DEFAULT_MODELS))
    task.reset(d.qpos[:36])
    mirror = -1.0 if variant % 2 else 1.0
    stretch = 1.0 + 0.07 * variant      # shifts where in the gait each command arrives
    for seconds, vx, wz in SCRIPT:
        command = np.array([vx, 0.0, wz * mirror])
        for _ in range(int(round(seconds * stretch / pi.CONTROL_DT))):
            targets = task.targets(d.qpos[:36], d.qvel[6:35], d.sensordata[sim.gyro:sim.gyro + 3], d.qpos[3:7], command)
            es.step_sonic(sim, targets, _NoContacts())
            if sim.fallen():
                return mass, name, variant, True
    return mass, name, variant, False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", default=str(ROOT / "outputs" / "phase7" / "tote_load.json"))
    args = parser.parse_args()
    jobs = [(m, n, v) for m in MASSES for n in OFFSETS for v in range(VARIANTS)]
    with Pool(args.workers, initializer=sensed_eval.single_thread, maxtasksperchild=6) as pool:
        rows = []
        for row in pool.imap(run, jobs, chunksize=1):
            rows.append(row)
            Path(args.output).write_text(json.dumps(rows))     # kept if the run is interrupted
            print(f"{len(rows)}/{len(jobs)}", flush=True)
    print("LOAD falls out of %d runs" % VARIANTS)
    print("LOAD " + f"{'mass kg':8s}" + "".join(f"{n:>14s}" for n in OFFSETS))
    for m in MASSES:
        print("LOAD " + f"{m:<8.1f}" + "".join(f"{sum(f for a, b, _, f in rows if (a, b) == (m, n)):>14d}" for n in OFFSETS))


if __name__ == "__main__":
    main()
