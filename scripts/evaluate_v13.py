"""CPU MuJoCo command response of a walking policy: turning, speed and gait quality.

    python3 scripts/evaluate_v13.py --onnx outputs/v13_work/onnx/isaac_v13_mid.onnx

The profile is taken from the ONNX file name, so an isaac_v13 model runs with its
command-dependent residual scales. Use --profile to name it explicitly, for
example --profile isaac_v11 for a v11 or v12 model.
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

from evaluate_v10 import feet_in_contact, step_control  # noqa: E402
from verify_mjx_policies import CarrySimulation, yaw_of  # noqa: E402
from g1_tote_carry import policy_interface as pi  # noqa: E402
from g1_tote_carry.policy_profiles_v13 import leg_targets, profile_for  # noqa: E402

# name: (command as a function of time, duration in seconds)
CASES = {
    "straight_1.0": (lambda t: (1.0, 0.0, 0.0), 6.0),
    "straight_0.6": (lambda t: (0.6, 0.0, 0.0), 6.0),
    "turn_left": (lambda t: (0.6, 0.0, 0.5), 6.0),
    "turn_right": (lambda t: (0.6, 0.0, -0.5), 6.0),
    "tight_left": (lambda t: (0.2, 0.0, 0.8), 6.0),
    "tight_right": (lambda t: (0.2, 0.0, -0.8), 6.0),
    "stop_restart": (lambda t: (1.0, 0.0, 0.0) if t < 3.0 or t >= 5.0 else (0.0, 0.0, 0.0), 8.0),
}


def run_case(policy, profile, command, seconds, tote_mass=2.5):
    sim = CarrySimulation(tote_mass)
    sim.reset()
    m, d = sim.model, sim.data
    feet = [
        mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_ankle_roll_link")
        for side in ("left", "right")
    ]
    prev = np.zeros(pi.ACTION_DIM, dtype=np.float32)
    phase, fell_at, distance = 0.0, None, 0.0
    yaws, heights, contacts = [yaw_of(d.qpos[3:7])], [], []
    touchdowns, steps, air = [None, None], [], [0, 0]
    for i in range(int(round(seconds / pi.CONTROL_DT))):
        cmd = np.array(command(i * pi.CONTROL_DT), dtype=np.float32)
        action = policy(sim.observe(cmd, prev, phase))
        prev = action
        targets = leg_targets(np.clip(action, -4.0, 4.0), phase, float(cmd[0]), profile, float(cmd[2]))
        start = d.qpos[0:2].copy()
        step_control(sim, targets, 0.0)
        phase = (phase + pi.CONTROL_DT / profile.gait_period) % 1.0
        distance += float(np.linalg.norm(d.qpos[0:2] - start))
        yaws.append(yaw_of(d.qpos[3:7]))
        heights.append([float(d.xpos[f][2]) for f in feet])
        touching = feet_in_contact(sim, feet)
        contacts.append([f in touching for f in feet])
        for k, foot in enumerate(feet):
            if foot not in touching:
                air[k] += 1
                continue
            # A touchdown after at least 0.1 s in the air; stride is measured per foot.
            if air[k] * pi.CONTROL_DT >= 0.1:
                position = d.xpos[foot][:2].copy()
                if touchdowns[k] is not None and cmd[0] > 0.0:
                    steps.append(float(np.linalg.norm(position - touchdowns[k])))
                touchdowns[k] = position
            air[k] = 0
        if sim.fallen():
            fell_at = round((i + 1) * pi.CONTROL_DT, 2)
            break
    heights, contacts = np.array(heights), np.array(contacts)
    duration = len(heights) * pi.CONTROL_DT
    # Highest lift of each swing above that foot's median height while planted.
    lifts = []
    for k in range(2):
        if not contacts[:, k].any():
            continue
        ground = np.median(heights[contacts[:, k], k])
        swing = []
        for h, c in zip(heights[:, k], contacts[:, k]):
            if not c:
                swing.append(h - ground)
                continue
            if len(swing) * pi.CONTROL_DT >= 0.1:
                lifts.append(max(swing))
            swing = []
    return {
        "fell_at_s": fell_at,
        "yaw_change_deg": round(float(np.degrees(np.unwrap(yaws)[-1] - yaws[0])), 1),
        "mean_speed_mps": round(distance / duration, 3),
        "mean_stride_m": round(float(np.mean(steps)), 3) if steps else None,
        "strides_per_s": round(len(steps) / duration, 2),
        "mean_swing_clearance_m": round(float(np.mean(lifts)), 3) if lifts else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--profile", default=None, help="policy profile name; defaults to the ONNX file name")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    profile = profile_for(args.profile or args.onnx)
    policy = pi.OnnxLocomotionPolicy(args.onnx)
    results = {}
    for name, (command, seconds) in CASES.items():
        results[name] = run_case(policy, profile, command, seconds)
        print(f"{name:13s} {json.dumps(results[name])}", flush=True)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({"policy": args.onnx, "profile": profile.name, "results": results}, indent=2))


if __name__ == "__main__":
    main()
