"""Baseline: the pretrained NVIDIA SONIC controller and planner in the warehouse AGV task.

SONIC drives the legs and the waist from the velocity commands of the avoidance
navigator. The classical arm controller holds the 2.5 kg tote as in
eval_agv_avoidance.py, on the same 11 layouts, collision monitor, fall check and
success definition as eval_unitree_g1_baseline.py.

The SONIC PD gains are set on the leg and waist actuators of the loaded model
only; the scene file and the arm gains are unchanged. With --sonic-arms (for
diagnosis) SONIC also drives the arms, still with the arm gains of the scene,
and the tote is still placed at the carry pose.
"""

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import eval_agv_avoidance as ev  # noqa: E402
import verify_mjx_policies as vmp  # noqa: E402
from g1_tote_carry import policy_interface as pi  # noqa: E402
from g1_tote_carry import sonic_controller as sc  # noqa: E402
from g1_tote_carry import sonic_task as st  # noqa: E402

DEFAULT_MODELS = ROOT / "outputs" / "sonic_work" / "third_party" / "sonic"
DEFAULT_OUTPUT = ROOT / "outputs" / "phase3" / "sonic_eval.json"

# The layouts of eval_unitree_g1_baseline.py, repeated here because that script needs torch.
LAYOUTS = tuple(ev.LAYOUTS) + (
    replace(ev.DEFAULT, name="held_pallet_mid", pallet_x=3.1),
    replace(ev.DEFAULT, name="held_agv_medium", agv_speed=0.6),
    replace(ev.DEFAULT, name="held_agv_delay2", agv_delay_s=2.0),
    replace(ev.DEFAULT, name="held_near_delay", pallet_x=2.5, agv_delay_s=1.5),
)


def actuator_ids(sim):
    """Actuator ids of the 29 joints in MuJoCo (qpos) order."""
    groups = (sim.spec.legs, sim.spec.waist, sim.spec.arms)
    qpos_adr = np.concatenate([g.qpos_adr for g in groups])
    if not np.array_equal(qpos_adr, np.arange(7, sc.QPOS_DIM)):
        raise ValueError("the scene joint order does not match the SONIC joint order")
    return np.concatenate([g.actuator_ids for g in groups])


def apply_gains(sim):
    m = sim.model
    count = len(sim.spec.legs.actuator_ids) + len(sim.spec.waist.actuator_ids)
    ids = actuator_ids(sim)[:count]
    m.actuator_gainprm[ids, 0] = sc.KP[:count]
    m.actuator_biasprm[ids, 1] = -sc.KP[:count]
    m.actuator_biasprm[ids, 2] = -sc.KD[:count]


def step_sonic(sim, targets, monitor, sonic_arms=False):
    """AgvCarrySimulation.step_targets with the waist (and optionally arms) from SONIC."""
    m, d = sim.model, sim.data
    ids = actuator_ids(sim)
    d.ctrl[ids[:15]] = targets[:15]
    if sonic_arms:
        d.ctrl[ids[15:]] = targets[15:]
    else:
        yaw = vmp.yaw_of(d.qpos[3:7])
        q_arm, _, _ = sim.controller.solve_bimanual(d, sim.tote_target(), yaw)
        sim.controller.apply_position_targets(d, q_arm)
    sim.load_tote()
    for _ in range(vmp.DECIMATION):
        sim.set_agv(sim.time)
        mujoco.mj_step(m, d)
        monitor.update(sim.time)
        sim.time += m.opt.timestep
    sim.set_agv(sim.time)
    sim.place_tote()
    mujoco.mj_forward(m, d)
    monitor.update(sim.time)


def run_rollout(layout, controller, seconds=40.0, tote_mass=ev.TOTE_MASS, sonic_arms=False, config=st.nav_config(), hide_arm_observation=True, min_forward=st.MIN_FORWARD, speed_gain=st.SPEED_GAIN, arm_reference=False, navigator_factory=ev.AvoidanceNavigator, fleet_factory=None):
    sim = ev.AgvCarrySimulation(layout, tote_mass)
    apply_gains(sim)
    sim.reset()
    if fleet_factory is not None:
        sim.fleet = fleet_factory(layout, lambda: (*sim.data.qpos[:2], ev.yaw_from_quat(sim.data.qpos[3:7])))
    controller.arm_reference = pi.CARRY_ARM_POS if arm_reference else None
    d = sim.data
    task = st.SonicTask(controller, speed_gain, min_forward, hide_arm_observation)
    task.reset(d.qpos[:sc.QPOS_DIM])
    monitor = ev.CollisionMonitor(sim.model, d)
    navigator = navigator_factory(sim.model, config)
    gait = ev.GaitMonitor(sim.model)
    fell_at, goal_at = None, None
    path, state_time, max_yaw = [], {}, 0.0
    for i in range(int(round(seconds / pi.CONTROL_DT))):
        cmd = navigator.command(sim.time, d)
        state = navigator.state
        state_time[state] = state_time.get(state, 0.0) + pi.CONTROL_DT
        targets = task.targets(
            d.qpos[:sc.QPOS_DIM], d.qvel[6:6 + sc.NUM_JOINTS],
            d.sensordata[sim.gyro:sim.gyro + 3], d.qpos[3:7], cmd,
        )
        step_sonic(sim, targets, monitor, sonic_arms)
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
        "plan_count": controller.plan_count,
        **collisions,
        "gait": gait.summary(),
        "state_time_s": {k: round(v, 2) for k, v in state_time.items()},
        "path": path,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default=str(DEFAULT_MODELS))
    parser.add_argument("--layouts", nargs="+", default=[l.name for l in LAYOUTS], choices=[l.name for l in LAYOUTS])
    parser.add_argument("--seconds", type=float, default=40.0)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--unloaded", action="store_true", help="tote mass 0, so no tote force compensation")
    parser.add_argument("--sonic-arms", action="store_true", help="let SONIC drive the arms (diagnosis)")
    parser.add_argument("--min-forward", type=float, default=st.MIN_FORWARD,
                        help="raise small positive forward commands to this speed for SONIC")
    parser.add_argument("--hide-arm-observation", action=argparse.BooleanOptionalAction, default=True,
                        help="show SONIC the planned arm joints while the classical arm controller holds the tote")
    parser.add_argument("--speed-gain", type=float, default=st.SPEED_GAIN, help="factor on forward commands")
    parser.add_argument("--arm-reference", action="store_true", help="put the carry posture in the SONIC reference")
    parser.add_argument("--give-way-distance", type=float, default=float("inf"))
    args = parser.parse_args()
    tote_mass = 0.0 if args.unloaded else ev.TOTE_MASS

    controller = sc.SonicController(args.models)
    results = []
    for layout in LAYOUTS:
        if layout.name not in args.layouts:
            continue
        row = run_rollout(layout, controller, args.seconds, tote_mass, args.sonic_arms, hide_arm_observation=args.hide_arm_observation, min_forward=args.min_forward,
                          speed_gain=args.speed_gain, arm_reference=args.arm_reference,
                          config=st.nav_config(give_way_distance=args.give_way_distance))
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
        "policy": "NVIDIA SONIC encoder, decoder and kinematic planner (pretrained ONNX)",
        "tote_mass_kg": tote_mass,
        "sonic_arms": args.sonic_arms,
        "hide_arm_observation": args.hide_arm_observation,
        "min_forward": args.min_forward,
        "speed_gain": args.speed_gain,
        "arm_reference": args.arm_reference,
        "give_way_distance": args.give_way_distance,
        "scene": str(ev.AGV_SCENE.relative_to(ROOT)),
        "initial_pose": "AgvCarrySimulation.reset (bent-knee pose of the local policies)",
        "sensing": "simulated range sensing (mj_ray) with labelled hits and perfect localization",
        "pd_gains": {
            "note": "SONIC gains on legs and waist, set in memory; scene arm gains unchanged",
            "kp": [round(float(v), 3) for v in sc.KP[:15]],
            "kd": [round(float(v), 3) for v in sc.KD[:15]],
        },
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
