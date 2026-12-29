"""CPU MuJoCo gait evaluation at 1.0 and 0.6 m/s, each policy with its own profile.

Simulation helpers come from evaluate_v10. Every policy is compared with the
same reference: the full walking cycle (gain 1.0) at phase (t / 1.04) mod 1.
The phase-aligned value is the minimum over a constant circular phase offset.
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

from evaluate_v10 import (  # noqa: E402
    CASES, KNOWN_PATHS, PHASE_SHIFTS, PUSH_FORCE,
    check_baseline, feet_in_contact, foot_tilt_deg, step_control, symmetry_rad,
)
from verify_mjx_policies import CarrySimulation, projected_gravity, yaw_of  # noqa: E402
from g1_tote_carry import policy_interface as pi  # noqa: E402
from g1_tote_carry import reference_gait_v11  # noqa: E402
from g1_tote_carry.policy_profiles_v11 import leg_targets, profile_for  # noqa: E402

V10_ONNX = ROOT / "outputs" / "v10_work" / "onnx"
PATHS = dict(
    KNOWN_PATHS,
    isaac_v10_mid=V10_ONNX / "isaac_v10_mid.onnx",
    isaac_v10_latest=V10_ONNX / "isaac_v10_latest.onnx",
    isaac_v11=ROOT / "models" / "g1_isaac_v11.onnx",
)
DEFAULT_POLICIES = ("mjx_dr", "mjx_no_dr", "isaac_v6", "isaac_v8", "isaac_v10_mid", "isaac_v10_latest")
BASELINE_SPEED = 0.6


def tracking_rmse_deg(q, times, cycle):
    """Returns the time-aligned RMSE, the best phase-shifted RMSE and that shift."""
    phase = np.mod(times / reference_gait_v11.GAIT_PERIOD, 1.0)
    shifts = np.arange(PHASE_SHIFTS) / PHASE_SHIFTS
    speed = reference_gait_v11.REFERENCE_SPEED
    rmse = np.array([
        np.sqrt(np.mean((q - reference_gait_v11.reference_leg_pos(phase + s, speed, cycle)) ** 2))
        for s in shifts
    ])
    best = int(np.argmin(rmse))
    return float(np.degrees(rmse[0])), float(np.degrees(rmse[best])), float(shifts[best])


def evaluate_case(policy, profile, cycle, speed, tote_mass, push_time, seconds=6.0):
    sim = CarrySimulation(tote_mass)
    sim.reset()
    cmd = np.array([speed, 0.0, 0.0], dtype=np.float32)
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
    rmse, aligned, shift = tracking_rmse_deg(q, times, cycle)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policies", nargs="+", default=list(DEFAULT_POLICIES), help="policy names, or NAME=PATH.onnx")
    parser.add_argument("--speed", nargs="+", type=float, default=[1.0, BASELINE_SPEED], help="forward commands in m/s")
    parser.add_argument("--output", default=str(ROOT / "outputs" / "v11_work" / "eval_v11.json"))
    parser.add_argument("--baseline", default=str(ROOT / "outputs" / "v10_work" / "baseline_before.json"))
    args = parser.parse_args()

    selected = []
    for entry in args.policies:
        name, _, path = entry.partition("=")
        if not path and name not in PATHS:
            parser.error(f"unknown policy {name!r}; pass it as NAME=PATH.onnx")
        path = Path(path or PATHS[name])
        if not path.exists():
            parser.error(f"ONNX file for {name!r} not found: {path}")
        selected.append((name, path, profile_for(name)))

    cycle = reference_gait_v11.load_cycle()
    results = {}
    for name, path, profile in selected:
        policy = pi.OnnxLocomotionPolicy(path)
        results[name] = {}
        for speed in args.speed:
            key = f"{speed:g}mps"
            results[name][key] = {}
            for case, mass, push_time in CASES:
                metrics = evaluate_case(policy, profile, cycle, speed, mass, push_time)
                results[name][key][case] = metrics
                print(name, key, case, json.dumps(metrics), flush=True)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2))
    key = f"{BASELINE_SPEED:g}mps"
    if BASELINE_SPEED in args.speed:
        check_baseline({n: r[key] for n, r in results.items()}, Path(args.baseline))


if __name__ == "__main__":
    main()
