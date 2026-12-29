"""CPU MuJoCo gait evaluation of locomotion policies, each with its own profile.

Physics, tote, arm IK, push and fall checks follow run_case in
verify_mjx_policies. Only the phase clock and the leg target mapping differ.

reference_tracking_rmse_deg compares every policy with the same time-based
reference: the v10 speed-adapted cycle at phase (t / 1.04) mod 1. The
phase-aligned value is the minimum over a constant circular phase offset.
"""

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from verify_mjx_policies import CarrySimulation, projected_gravity, yaw_of  # noqa: E402
from g1_tote_carry import policy_interface as pi  # noqa: E402
from g1_tote_carry import reference_gait  # noqa: E402
from g1_tote_carry.policy_profiles import ISAAC_V10, leg_targets, profile_for  # noqa: E402

DEFAULT_POLICIES = {
    "mjx_dr": ROOT / "models" / "g1_mjx_dr.onnx",
    "mjx_no_dr": ROOT / "models" / "g1_mjx_no_dr.onnx",
    "isaac_v6": ROOT / "models" / "archive" / "g1_isaac_v6_sim2sim.onnx",
    "isaac_v8": ROOT / "models" / "g1_isaac_sim2sim.onnx",
}
KNOWN_PATHS = dict(
    DEFAULT_POLICIES,
    isaac_sim2sim=ROOT / "models" / "g1_isaac_sim2sim.onnx",
    isaac_v10=ROOT / "models" / "g1_isaac_v10.onnx",
)
CASES = (("tote_0kg", 0.0, None), ("tote_2.5kg", 2.5, None), ("tote_2.5kg_push", 2.5, 3.0))
COMMAND = (0.6, 0.0, 0.0)
PUSH_FORCE = 80.0
BASELINE_KEYS = ("distance_x_m", "max_abs_yaw_deg", "mean_pitch_deg", "fell_at_s")
SAGITTAL = (0, 3, 4)
LATERAL = (1, 2, 5)
PHASE_SHIFTS = 104


def step_control(sim, targets, push):
    """CarrySimulation.step_control with precomputed leg targets."""
    m, d = sim.model, sim.data
    d.ctrl[sim.spec.legs.actuator_ids] = targets
    d.ctrl[sim.spec.waist.actuator_ids] = pi.CARRY_WAIST_POS
    yaw = yaw_of(d.qpos[3:7])
    q_arm, _, _ = sim.controller.solve_bimanual(d, sim.tote_target(), yaw)
    sim.controller.apply_position_targets(d, q_arm)
    d.xfrc_applied[sim.torso, 2] = -9.81 * sim.tote_mass
    d.xfrc_applied[sim.torso, 4] = 9.81 * sim.tote_mass * 0.3
    d.xfrc_applied[sim.torso, 1] = push
    for _ in range(int(round(pi.CONTROL_DT / m.opt.timestep))):
        mujoco.mj_step(m, d)
    sim.place_tote()
    mujoco.mj_forward(m, d)


def foot_tilt_deg(xmat):
    return float(np.degrees(np.arccos(np.clip(xmat[8], -1.0, 1.0))))


def feet_in_contact(sim, feet):
    m, d = sim.model, sim.data
    bodies = set()
    for i in range(d.ncon):
        contact = d.contact[i]
        bodies.add(int(m.geom_bodyid[contact.geom1]))
        bodies.add(int(m.geom_bodyid[contact.geom2]))
    return [foot for foot in feet if foot in bodies]


def symmetry_rad(q, gait_period):
    """Mirror error between one leg and the other half a gait period later."""
    half = int(round(0.5 * gait_period / pi.CONTROL_DT))
    if len(q) <= half + 5:
        return None
    errors = []
    for joints, sign in ((SAGITTAL, -1.0), (LATERAL, 1.0)):
        for j in joints:
            errors.append(np.mean(np.abs(q[:-half, j] + sign * q[half:, j + 6])))
            errors.append(np.mean(np.abs(q[:-half, j + 6] + sign * q[half:, j])))
    return float(np.mean(errors))


def tracking_rmse_deg(q, times, forward_speed, cycle):
    """Returns the time-aligned RMSE, the best phase-shifted RMSE and that shift."""
    phase = np.mod(times / ISAAC_V10.gait_period, 1.0)
    shifts = np.arange(PHASE_SHIFTS) / PHASE_SHIFTS
    rmse = np.array([
        np.sqrt(np.mean((q - reference_gait.reference_leg_pos(phase + s, forward_speed, cycle)) ** 2))
        for s in shifts
    ])
    best = int(np.argmin(rmse))
    return float(np.degrees(rmse[0])), float(np.degrees(rmse[best])), float(shifts[best])


def evaluate_case(policy, profile, cycle, tote_mass, push_time, seconds=6.0, cmd=COMMAND):
    sim = CarrySimulation(tote_mass)
    sim.reset()
    cmd = np.asarray(cmd, dtype=np.float32)
    prev = np.zeros(pi.ACTION_DIM, dtype=np.float32)
    phase = 0.0
    x0 = float(sim.data.qpos[0])
    feet = [
        mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_ankle_roll_link")
        for side in ("left", "right")
    ]
    q, actions, pitch, yaws, stance_tilt = [], [], [], [], []
    fell_at = None
    for i in range(int(round(seconds / pi.CONTROL_DT))):
        t = i * pi.CONTROL_DT
        action = policy(sim.observe(cmd, prev, phase))
        prev = action
        push = PUSH_FORCE if push_time is not None and push_time <= t < push_time + 0.1 else 0.0
        targets = leg_targets(np.clip(action, -4.0, 4.0), phase, float(cmd[0]), profile)
        step_control(sim, targets, push)
        phase = (phase + pi.CONTROL_DT / profile.gait_period) % 1.0

        d = sim.data
        q.append(d.qpos[sim.spec.legs.qpos_adr].copy())
        actions.append(np.array(action, dtype=np.float64))
        pitch.append(np.degrees(np.arcsin(np.clip(projected_gravity(d.qpos[3:7])[0], -1.0, 1.0))))
        yaws.append(np.degrees(yaw_of(d.qpos[3:7])))
        stance_tilt += [foot_tilt_deg(d.xmat[foot]) for foot in feet_in_contact(sim, feet)]
        if sim.fallen():
            fell_at = (i + 1) * pi.CONTROL_DT
            break

    q, actions = np.asarray(q), np.asarray(actions)
    n = len(q)
    knees = np.degrees(q[:, [3, 9]])
    # State i is measured after control step i, at time (i + 1) * CONTROL_DT.
    times = (np.arange(n) + 1) * pi.CONTROL_DT
    rmse, aligned, shift = tracking_rmse_deg(q, times, float(cmd[0]), cycle)
    symmetry = symmetry_rad(q, profile.gait_period)
    return {
        "fell_at_s": fell_at,
        "survival_s": round(n * pi.CONTROL_DT, 2),
        "distance_x_m": round(float(sim.data.qpos[0]) - x0, 3),
        "max_abs_yaw_deg": round(float(np.max(np.abs(yaws))), 1),
        "action_delta_rms": round(float(np.sqrt(np.mean(np.diff(actions, axis=0) ** 2))), 4) if n > 1 else None,
        "symmetry_rad": None if symmetry is None else round(symmetry, 3),
        "mean_knee_deg": round(float(knees.mean()), 1),
        "min_knee_deg": round(float(knees.min()), 1),
        "max_knee_deg": round(float(knees.max()), 1),
        # Same window as run_case: the last two thirds of the rollout.
        "mean_pitch_deg": round(float(np.mean(pitch[n // 3:])), 2),
        "stance_foot_tilt_deg": round(float(np.mean(stance_tilt)), 1) if stance_tilt else None,
        "reference_tracking_rmse_deg": round(rmse, 2),
        "reference_tracking_rmse_aligned_deg": round(aligned, 2),
        "reference_best_phase_shift": round(shift, 3),
    }


def check_baseline(results, baseline_path):
    if not baseline_path.exists():
        print(f"baseline not found, comparison skipped: {baseline_path}")
        return
    baseline = json.loads(baseline_path.read_text())
    names = [n for n in results if n in baseline]
    if not names:
        print("no evaluated policy is in the baseline, comparison skipped")
        return
    for name in names:
        diffs = [
            f"{case}.{key}: baseline {baseline[name][case][key]} now {metrics[key]}"
            for case, metrics in results[name].items()
            for key in BASELINE_KEYS
            if metrics[key] != baseline[name][case][key]
        ]
        print(f"baseline {name}: " + ("MATCH" if not diffs else "DIFFERENT\n  " + "\n  ".join(diffs)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--policies",
        nargs="+",
        default=list(DEFAULT_POLICIES),
        help="policy names, or NAME=PATH.onnx",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--baseline", default=str(ROOT / "outputs" / "v10_work" / "baseline_before.json"))
    args = parser.parse_args()

    cycle = reference_gait.load_cycle()
    results = {}
    for entry in args.policies:
        name, _, path = entry.partition("=")
        if not path and name not in KNOWN_PATHS:
            parser.error(f"unknown policy {name!r}; pass it as NAME=PATH.onnx")
        profile = profile_for(name)
        policy = pi.OnnxLocomotionPolicy(path or KNOWN_PATHS[name])
        results[name] = {}
        for case, mass, push_time in CASES:
            metrics = evaluate_case(policy, profile, cycle, mass, push_time)
            results[name][case] = metrics
            print(name, case, json.dumps(metrics), flush=True)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2))
    check_baseline(results, Path(args.baseline))


if __name__ == "__main__":
    main()
