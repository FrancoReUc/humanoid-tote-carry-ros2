"""Closed-loop MuJoCo ablation: straight walk with tote loads and lateral pushes.

Every controller runs the same protocol as verify_mjx_policies.py: command
0.6 m/s for 6 s. A push is a 0.1 s lateral force on the torso. The simulation is
deterministic, so push trials vary the push instant and its direction.
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import eval_sonic_baseline as es  # noqa: E402
import verify_mjx_policies as vmp  # noqa: E402
from g1_tote_carry import policy_interface as pi  # noqa: E402
from g1_tote_carry import policy_profiles_v13 as profiles  # noqa: E402
from g1_tote_carry import sonic_controller as sc  # noqa: E402

COMMAND = (0.6, 0.0, 0.0)
SECONDS = 6.0
MASSES = (0.0, 1.0, 2.5, 4.0, 5.0)
PUSH_MASS = 2.5
PUSH_FORCES = (0.0, 40.0, 80.0, 120.0, 160.0, 200.0, 240.0, 280.0, 320.0)
PUSH_TIMES = (3.0, 3.1, 3.2, 3.3)
PUSH_SECONDS = 0.1
CONTROLLERS = {
    "mjx_dr": "g1_mjx_dr.onnx",
    "mjx_no_dr": "g1_mjx_no_dr.onnx",
    "isaac_v8": "g1_isaac_sim2sim.onnx",
    "isaac_v11": "g1_isaac_v11_mid.onnx",
    "sonic": None,
}


class LegPolicy:
    def __init__(self, name):
        path = ROOT / "models" / CONTROLLERS[name]
        self.policy = pi.OnnxLocomotionPolicy(path)
        profile_name = "isaac_sim2sim" if name == "isaac_v8" else path.name
        self.profile = profiles.profile_for(profile_name)

    def reset(self, sim):
        self.prev = np.zeros(pi.ACTION_DIM, dtype=np.float32)
        self.phase = 0.0

    def step(self, sim, push):
        m, d = sim.model, sim.data
        cmd = np.asarray(COMMAND, dtype=np.float32)
        action = self.policy(sim.observe(cmd, self.prev, self.phase))
        self.prev = action
        targets = profiles.leg_targets(np.clip(action, -4.0, 4.0), self.phase, COMMAND[0], self.profile, COMMAND[2])
        d.ctrl[sim.spec.legs.actuator_ids] = targets
        d.ctrl[sim.spec.waist.actuator_ids] = pi.CARRY_WAIST_POS
        finish_step(sim, push)
        self.phase = (self.phase + pi.CONTROL_DT / self.profile.gait_period) % 1.0


class Sonic:
    def __init__(self):
        self.controller = sc.SonicController(es.DEFAULT_MODELS)

    def reset(self, sim):
        es.apply_gains(sim)
        self.controller.reset(sim.data.qpos[:sc.QPOS_DIM])

    def step(self, sim, push):
        d, c = sim.data, self.controller
        c.set_command(COMMAND[0], COMMAND[2], True)
        q = d.qpos[:sc.QPOS_DIM].copy()
        dq = d.qvel[6:6 + sc.NUM_JOINTS].copy()
        # Same as the AGV evaluation: SONIC sees its planned arm joints.
        if c.motion is not None:
            frame = min(c.frame, len(c.motion[0]) - 1)
            q[22:36] = c.motion[0][frame, 22:36]
            dq[15:29] = c.motion[1][frame, 15:29]
        targets = c.step(q, dq, d.sensordata[sim.gyro:sim.gyro + 3], d.qpos[3:7])
        d.ctrl[es.actuator_ids(sim)[:15]] = targets[:15]
        finish_step(sim, push)


def finish_step(sim, push):
    """Arm control, tote weight and push, as in CarrySimulation.step_control."""
    m, d = sim.model, sim.data
    yaw = vmp.yaw_of(d.qpos[3:7])
    q_arm, _, _ = sim.controller.solve_bimanual(d, sim.tote_target(), yaw)
    sim.controller.apply_position_targets(d, q_arm)
    d.xfrc_applied[sim.torso, 2] = -9.81 * sim.tote_mass
    d.xfrc_applied[sim.torso, 4] = 9.81 * sim.tote_mass * 0.3
    d.xfrc_applied[sim.torso, 1] = push
    for _ in range(vmp.DECIMATION):
        mujoco.mj_step(m, d)
    sim.place_tote()
    mujoco.mj_forward(m, d)


def run_trial(name, mass, force=0.0, push_time=3.0):
    sim = vmp.CarrySimulation(mass)
    sim.reset()
    agent = Sonic() if name == "sonic" else LegPolicy(name)
    agent.reset(sim)
    d = sim.data
    start = d.qpos[:2].copy()
    fell_at = None
    for i in range(int(round(SECONDS / pi.CONTROL_DT))):
        t = i * pi.CONTROL_DT
        push = force if push_time - 1e-9 <= t < push_time + PUSH_SECONDS - 1e-9 else 0.0
        agent.step(sim, push)
        if sim.fallen():
            fell_at = round((i + 1) * pi.CONTROL_DT, 2)
            break
    return {
        "controller": name,
        "tote_mass_kg": mass,
        "push_n": force,
        "push_time_s": push_time if force else None,
        "fell_at_s": fell_at,
        "distance_x_m": round(float(d.qpos[0] - start[0]), 3),
        "lateral_y_m": round(float(d.qpos[1] - start[1]), 3),
        "final_yaw_deg": round(float(np.degrees(vmp.yaw_of(d.qpos[3:7]))), 1),
    }


def trials():
    for name in CONTROLLERS:
        for mass in MASSES:
            yield (name, mass, 0.0, 3.0)
        for force in PUSH_FORCES[1:]:
            for push_time in PUSH_TIMES:
                for sign in (1.0, -1.0):
                    yield (name, PUSH_MASS, sign * force, push_time)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(ROOT / "outputs" / "phase3" / "ablation.json"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run_trial, *zip(*trials())))
    report = {"command": COMMAND, "seconds": SECONDS, "push_seconds": PUSH_SECONDS, "results": rows}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=1))
    for name in CONTROLLERS:
        own = [r for r in rows if r["controller"] == name]
        loads = {r["tote_mass_kg"]: (r["distance_x_m"], r["fell_at_s"]) for r in own if not r["push_n"]}
        pushes = {}
        for force in PUSH_FORCES[1:]:
            hits = [r for r in own if abs(r["push_n"]) == force]
            pushes[int(force)] = f"{sum(r['fell_at_s'] is None for r in hits)}/{len(hits)}"
        print(name, "loads(m, fell_at):", loads, "\n  push survival:", pushes)


if __name__ == "__main__":
    main()
