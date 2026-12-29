"""Measure how SONIC carrying the tote follows velocity commands on an open floor."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import eval_sonic_baseline as es  # noqa: E402
import verify_mjx_policies as vmp  # noqa: E402
from g1_tote_carry import policy_interface as pi  # noqa: E402
from g1_tote_carry import sonic_task as st  # noqa: E402

VX = (0.3, 0.45, 0.6)
WZ = (-0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8)
WARMUP, SECONDS = 1.5, 3.0   # walk straight, then hold the command


class _NoContacts:
    def update(self, *args):
        pass


def run(vx, wz):
    sim = vmp.CarrySimulation(2.5)
    es.apply_gains(sim)
    sim.reset()
    # CarrySimulation has no AGV; step_sonic only needs these two members.
    sim.time, sim.set_agv = 0.0, lambda t: None
    d = sim.data
    task = st.SonicTask(es.sc.SonicController(es.DEFAULT_MODELS))
    task.reset(d.qpos[:36])
    poses = []
    for i in range(int(round((WARMUP + SECONDS) / pi.CONTROL_DT))):
        turning = i * pi.CONTROL_DT >= WARMUP
        command = np.array([vx, 0.0, wz if turning else 0.0])
        targets = task.targets(d.qpos[:36], d.qvel[6:35], d.sensordata[sim.gyro:sim.gyro + 3], d.qpos[3:7], command)
        es.step_sonic(sim, targets, _NoContacts())
        if turning:
            poses.append((d.qpos[0], d.qpos[1], vmp.yaw_of(d.qpos[3:7])))
    p = np.array(poses)
    yaw = np.unwrap(p[:, 2])
    travelled = np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1).sum()
    second = int(1.0 / pi.CONTROL_DT)
    return {
        "vx": vx, "wz": wz, "fell": sim.fallen(),
        "speed": float(travelled / SECONDS),
        "yaw_rate": float((yaw[-1] - yaw[second]) / (SECONDS - 1.0)),
        "yaw_after_1s_deg": float(np.degrees(yaw[second] - yaw[0])),
    }


def main():
    cases = [(v, w) for v in VX for w in WZ]
    with ProcessPoolExecutor(12) as pool:
        rows = list(pool.map(run, *zip(*cases)))
    out = ROOT / "outputs" / "phase6"
    out.mkdir(parents=True, exist_ok=True)
    (out / "sonic_response.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(f"vx={r['vx']:.2f} wz={r['wz']:+.1f} speed={r['speed']:.2f} yaw_rate={r['yaw_rate']:+.2f} "
              f"first_second={r['yaw_after_1s_deg']:+.0f}deg fell={r['fell']}")


if __name__ == "__main__":
    main()
