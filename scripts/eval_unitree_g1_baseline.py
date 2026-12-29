"""Baseline: the official Unitree RL Gym pretrained G1 policy in the warehouse AGV task.

The policy is the TorchScript LSTM policy shipped with unitree_rl_gym
(BSD-3-Clause). It runs in AgvCarrySimulation with the 2.5 kg tote, the
classical arm controller, the avoidance navigator and the collision and gait
monitors of eval_agv_avoidance.py, on the same 11 layouts as the local
policy comparison. Its actions are applied as in the official deploy script,
target = default_angles + 0.25 * action, without any walking profile.

Differences from the official deploy setup, all recorded in the report:
  - The scene actuators are used unchanged; their PD gains are higher than the
    official ones.
  - The robot carries the tote with its arms and starts from the same pose as
    the local policies (bent knees), not from the Unitree default angles.
"""

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import eval_agv_avoidance as ev  # noqa: E402
from g1_tote_carry import policy_interface as pi  # noqa: E402

THIRD_PARTY = ROOT / "outputs" / "controller_compare" / "third_party"
DEFAULT_POLICY = THIRD_PARTY / "unitree_g1_motion.pt"
DEFAULT_OUTPUT = ROOT / "outputs" / "controller_compare" / "unitree_g1_baseline.json"

# Values of deploy/deploy_mujoco/configs/g1.yaml (saved as unitree_g1_deploy.yaml).
DEFAULT_ANGLES = np.array([-0.1, 0.0, 0.0, 0.3, -0.2, 0.0, -0.1, 0.0, 0.0, 0.3, -0.2, 0.0], dtype=np.float32)
ANG_VEL_SCALE = 0.25
DOF_VEL_SCALE = 0.05
CMD_SCALE = np.array([2.0, 2.0, 0.25], dtype=np.float32)
ACTION_SCALE = 0.25
GAIT_PERIOD = 0.8
OFFICIAL_KP = (100, 100, 100, 150, 40, 40, 100, 100, 100, 150, 40, 40)
OFFICIAL_KD = (2, 2, 2, 4, 2, 2, 2, 2, 2, 4, 2, 2)

LAYOUTS = tuple(ev.LAYOUTS) + (
    replace(ev.DEFAULT, name="held_pallet_mid", pallet_x=3.1),
    replace(ev.DEFAULT, name="held_agv_medium", agv_speed=0.6),
    replace(ev.DEFAULT, name="held_agv_delay2", agv_delay_s=2.0),
    replace(ev.DEFAULT, name="held_near_delay", pallet_x=2.5, agv_delay_s=1.5),
)


class UnitreePolicy:
    """The TorchScript policy; its LSTM state persists between calls until reset()."""

    STATE_BUFFERS = ("hidden_state", "cell_state")

    def __init__(self, path):
        torch.set_num_threads(1)
        self.module = torch.jit.load(str(path), map_location="cpu")
        self.module.eval()
        buffers = dict(self.module.named_buffers())
        missing = [name for name in self.STATE_BUFFERS if name not in buffers]
        if missing:
            raise ValueError(f"LSTM state buffers not found: {missing}; found {sorted(buffers)}")
        self.state = [buffers[name] for name in self.STATE_BUFFERS]
        self.reset()

    def reset(self):
        with torch.no_grad():
            for buffer in self.state:
                buffer.zero_()

    def __call__(self, obs):
        with torch.inference_mode(False), torch.no_grad():
            action = self.module(torch.from_numpy(obs).unsqueeze(0))
        return action.numpy().reshape(pi.ACTION_DIM).astype(np.float32)


def observe(sim, cmd, prev_action, phase):
    d = sim.data
    obs = np.concatenate([
        d.sensordata[sim.gyro:sim.gyro + 3] * ANG_VEL_SCALE,
        pi.projected_gravity(d.qpos[3:7]),
        np.asarray(cmd, dtype=np.float32) * CMD_SCALE,
        d.qpos[sim.spec.legs.qpos_adr] - DEFAULT_ANGLES,
        d.qvel[sim.spec.legs.dof_adr] * DOF_VEL_SCALE,
        prev_action,
        pi.gait_phase_features(phase),
    ]).astype(np.float32)
    if obs.shape != (pi.OBS_DIM,):
        raise ValueError(f"observation has shape {obs.shape}, expected ({pi.OBS_DIM},)")
    return obs


def run_rollout(layout, policy, seconds=40.0, config=ev.NavConfig(), smoothing=None):
    """The avoidance rollout of eval_agv_avoidance.run_rollout with the Unitree policy."""
    smoother = ev.CommandSmoother(smoothing) if smoothing is not None else None
    policy.reset()
    sim = ev.AgvCarrySimulation(layout)
    sim.reset()
    d = sim.data
    monitor = ev.CollisionMonitor(sim.model, d)
    navigator = ev.AvoidanceNavigator(sim.model, config)
    gait = ev.GaitMonitor(sim.model)
    prev = np.zeros(pi.ACTION_DIM, dtype=np.float32)
    fell_at, goal_at = None, None
    path, state_time, max_yaw = [], {}, 0.0
    for i in range(int(round(seconds / pi.CONTROL_DT))):
        cmd = navigator.command(sim.time, d)
        state = navigator.state
        if smoother is not None:
            cmd = smoother(sim.time, cmd)
        state_time[state] = state_time.get(state, 0.0) + pi.CONTROL_DT
        # As in the official deploy loop, the first inference uses t = one control step.
        phase = ((i + 1) * pi.CONTROL_DT % GAIT_PERIOD) / GAIT_PERIOD
        prev = policy(observe(sim, cmd, prev, phase))
        sim.step_targets(DEFAULT_ANGLES + ACTION_SCALE * prev, monitor)
        gait.update(sim.model, d, cmd)
        monitor.measure_clearance()
        yaw = float(np.degrees(ev.yaw_from_quat(d.qpos[3:7])))
        max_yaw = max(max_yaw, abs(yaw))
        if i % 5 == 0:
            path.append({
                "t": round(sim.time, 2), "x": round(float(d.qpos[0]), 3), "y": round(float(d.qpos[1]), 3),
                "yaw_deg": round(yaw, 1), "cmd": [round(float(v), 3) for v in cmd], "state": state,
                "agv_x": round(float(d.qpos[sim.agv_adr]), 3),
            })
        if sim.fallen():
            fell_at = round(sim.time, 2)
            break
        if d.qpos[0] >= config.goal_x:
            goal_at = round(sim.time, 2)
            break
    collisions = monitor.summary()
    return {
        "layout": asdict(layout),
        "held_out": layout.name.startswith("held_"),
        "mode": "avoidance",
        "goal_x": config.goal_x,
        "goal_reached": goal_at is not None,
        "goal_time_s": goal_at,
        "success": goal_at is not None and fell_at is None and collisions["collision_count"] == 0,
        "fell_at_s": fell_at,
        "duration_s": round(sim.time, 2),
        "final_x_m": round(float(d.qpos[0]), 3),
        "final_y_m": round(float(d.qpos[1]), 3),
        "max_abs_yaw_deg": round(max_yaw, 1),
        **collisions,
        "gait": gait.summary(),
        "state_time_s": {k: round(v, 2) for k, v in state_time.items()},
        "path": path,
    }


def gain_report():
    """PD gains of the scene's leg actuators next to the official ones."""
    sim = ev.AgvCarrySimulation(ev.DEFAULT)
    ids = sim.spec.legs.actuator_ids
    return {
        "joints": list(sim.spec.legs.names),
        "scene_kp": [float(v) for v in sim.spec.kp[ids]],
        "scene_kv": [float(v) for v in sim.spec.kv[ids]],
        "scene_joint_damping": [float(v) for v in sim.model.dof_damping[sim.spec.legs.dof_adr]],
        "official_kp": list(OFFICIAL_KP),
        "official_kd": list(OFFICIAL_KD),
        "note": "the scene actuators are used unchanged and differ from the official deploy gains",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", default=str(DEFAULT_POLICY))
    parser.add_argument("--layouts", nargs="+", default=[l.name for l in LAYOUTS], choices=[l.name for l in LAYOUTS])
    parser.add_argument("--seconds", type=float, default=40.0)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--smooth-commands", action="store_true",
                        help="filter the yaw-rate commands of the navigator (off by default)")
    args = parser.parse_args()
    smoothing = ev.SmoothingConfig() if args.smooth_commands else None

    path = Path(args.policy).resolve()
    policy = UnitreePolicy(path)
    gains = gain_report()
    print(f"scene leg kp {gains['scene_kp']}\nofficial leg kp {gains['official_kp']}", flush=True)
    results = []
    for layout in LAYOUTS:
        if layout.name not in args.layouts:
            continue
        row = run_rollout(layout, policy, args.seconds, smoothing=smoothing)
        results.append(row)
        print(
            f"{layout.name:16s} success={row['success']!s:5s} goal={row['goal_reached']!s:5s} "
            f"fell={row['fell_at_s']} t={row['duration_s']} end=({row['final_x_m']}, {row['final_y_m']}) "
            f"collisions={row['collision_count']} {row['collisions_by_obstacle']} "
            f"clear={row['min_clearance_overall_m']} stride={row['gait']['mean_stride_m']} "
            f"touchdowns/s={row['gait']['touchdowns_per_s']}",
            flush=True,
        )
    report = {
        "policy": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
        "policy_source": "Unitree RL Gym pretrained G1 policy (BSD-3-Clause)",
        "action": "leg target = default_angles + 0.25 * action, no walking profile, no action clipping",
        "default_angles": [round(float(v), 3) for v in DEFAULT_ANGLES],
        "gait_period_s": GAIT_PERIOD,
        "tote_mass_kg": ev.TOTE_MASS,
        "scene": str(ev.AGV_SCENE.relative_to(ROOT)),
        "initial_pose": "AgvCarrySimulation.reset (bent-knee pose of the local policies)",
        "sensing": "simulated range sensing (mj_ray) with labelled hits and perfect localization",
        "pd_gains": gains,
        "command_smoothing": None if smoothing is None else asdict(smoothing),
        "summary": {
            "rollouts": len(results),
            "success": sum(r["success"] for r in results),
            "goal_reached": sum(r["goal_reached"] for r in results),
            "falls": sum(r["fell_at_s"] is not None for r in results),
            "collisions": sum(r["collision_count"] for r in results),
            **ev.gait_summary(results),
        },
        "results": results,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=1))
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
