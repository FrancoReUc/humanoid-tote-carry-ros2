"""CPU MuJoCo diagnostic: walk the warehouse aisle past a pallet and a moving AGV.

Modes per layout:
  baseline        constant command [1, 0, 0] into the walking policy
  avoidance       velocity commands from g1_tote_carry.navigation
  ideal_tracker   NOT a walking result. The robot is placed where the navigation
                  commands would take it if they were followed exactly, with no
                  policy and no physics stepping. It checks the navigation logic
                  and the collision measurement separately from the policy.

The AGV follows a prescribed path and never reacts to the robot. Collisions are
contacts between any robot body or the tote and the pallet, crate, AGV or racks
(rack structure and stored goods). The tote is placed kinematically every control
step, as in the other evaluation scripts, so tote contacts are detected but do
not push the walking robot back.
"""

import argparse
import json
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import verify_mjx_policies as vmp  # noqa: E402
from g1_tote_carry import policy_interface as pi  # noqa: E402
from g1_tote_carry.command_smoothing import CommandSmoother, SmoothingConfig  # noqa: E402
from g1_tote_carry.navigation import AvoidanceNavigator, NavConfig, yaw_from_quat  # noqa: E402
from g1_tote_carry.policy_profiles_v13 import leg_targets, profile_for  # noqa: E402

AGV_SCENE = ROOT / "assets" / "warehouse_agv_scene.xml"
TOTE_MASS = 2.5
BASELINE_COMMAND = (1.0, 0.0, 0.0)
MODES = ("baseline", "avoidance", "ideal_tracker")
CATEGORIES = {"pallet_": "pallet", "crate_": "crate", "agv_": "agv", "rack_": "rack", "stock_": "rack"}
EVENT_GAP_S = 0.25
CLEARANCE_CAP = 1.0


@dataclass(frozen=True)
class Layout:
    name: str
    pallet_x: float = 2.8
    pallet_y: float = 0.50
    agv_x0: float = 6.5
    agv_y: float = -0.50
    agv_speed: float = 0.4      # toward -x
    agv_delay_s: float = 0.0
    agv_end_x: float = -3.5

    def agv_state(self, t):
        x = self.agv_x0 - self.agv_speed * max(0.0, t - self.agv_delay_s)
        if x <= self.agv_end_x:
            return self.agv_end_x, 0.0
        return x, -self.agv_speed if t > self.agv_delay_s else 0.0


DEFAULT = Layout("default")
LAYOUTS = (
    DEFAULT,
    replace(DEFAULT, name="pallet_right", pallet_y=-0.50, agv_y=0.50),
    replace(DEFAULT, name="pallet_near", pallet_x=2.2),
    replace(DEFAULT, name="pallet_far", pallet_x=3.6),
    replace(DEFAULT, name="agv_fast", agv_speed=0.8),
    replace(DEFAULT, name="agv_late", agv_delay_s=4.0),
    replace(DEFAULT, name="static_only", agv_x0=-3.5, agv_speed=0.0),
)


class AgvCarrySimulation(vmp.CarrySimulation):
    def __init__(self, layout, tote_mass=TOTE_MASS):
        original = vmp.SCENE
        vmp.SCENE = AGV_SCENE
        try:
            super().__init__(tote_mass)
        finally:
            vmp.SCENE = original
        m = self.model
        self.layout = layout
        m.body_pos[m.body("pallet").id][:2] = (layout.pallet_x, layout.pallet_y)
        m.body_pos[m.body("agv").id][1] = layout.agv_y
        joint = m.joint("agv_slide").id
        self.agv_adr = int(m.jnt_qposadr[joint])
        self.agv_dof = int(m.jnt_dofadr[joint])
        self.time = 0.0
        self.fleet = None     # a g1_tote_carry.fleet.Fleet drives the AGV instead of the layout

    def reset(self):
        super().reset()
        self.time = 0.0
        self.set_agv(0.0)
        mujoco.mj_forward(self.model, self.data)

    def set_agv(self, t):
        x, v = self.layout.agv_state(t) if self.fleet is None else self.fleet.state(t)
        self.data.qpos[self.agv_adr] = x
        self.data.qvel[self.agv_dof] = v

    def step_targets(self, targets, monitor):
        """One control step with precomputed leg targets; contacts are checked every substep."""
        m, d = self.model, self.data
        d.ctrl[self.spec.legs.actuator_ids] = targets
        d.ctrl[self.spec.waist.actuator_ids] = pi.CARRY_WAIST_POS
        yaw = vmp.yaw_of(d.qpos[3:7])
        q_arm, _, _ = self.controller.solve_bimanual(d, self.tote_target(), yaw)
        self.controller.apply_position_targets(d, q_arm)
        self.load_tote()
        for _ in range(vmp.DECIMATION):
            self.set_agv(self.time)
            mujoco.mj_step(m, d)
            monitor.update(self.time)
            self.time += m.opt.timestep
        self.set_agv(self.time)
        self.place_tote()
        mujoco.mj_forward(m, d)
        monitor.update(self.time)

    def step_ideal(self, cmd, monitor):
        """Move the whole robot exactly as commanded (navigation and measurement check only)."""
        d = self.data
        yaw = yaw_from_quat(d.qpos[3:7])
        c, s = np.cos(yaw), np.sin(yaw)
        d.qpos[0] += (c * cmd[0] - s * cmd[1]) * pi.CONTROL_DT
        d.qpos[1] += (s * cmd[0] + c * cmd[1]) * pi.CONTROL_DT
        yaw += cmd[2] * pi.CONTROL_DT
        d.qpos[3:7] = [np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]
        d.qvel[:] = 0.0
        self.time += pi.CONTROL_DT
        self.set_agv(self.time)
        mujoco.mj_forward(self.model, d)
        self.place_tote()
        mujoco.mj_forward(self.model, d)
        monitor.update(self.time, pi.CONTROL_DT)


class CollisionMonitor:
    """Contacts and geometric clearance between the robot or tote and the obstacles."""

    def __init__(self, model, data):
        self.model, self.data = model, data
        pelvis, tote = model.body("pelvis").id, model.body("tote").id
        collidable = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
        self.actor, self.category = {}, {}
        for g in range(model.ngeom):
            if not collidable[g]:
                continue
            body = int(model.geom_bodyid[g])
            if body == tote:
                self.actor[g] = "tote"
            elif model.body_rootid[body] == model.body_rootid[pelvis]:
                self.actor[g] = "robot"
            else:
                name = model.geom(g).name
                for prefix, category in CATEGORIES.items():
                    if name.startswith(prefix):
                        self.category[g] = category
        self.actor_ids = np.array(sorted(self.actor))
        self.obstacle_ids = np.array(sorted(self.category))
        self.last_seen, self.events = {}, []
        self.contact_steps = {}
        self.contact_time = {}
        self.min_clearance = {c: CLEARANCE_CAP for c in ("pallet", "crate", "agv", "rack")}

    def update(self, t, dt=None):
        """Record contacts present at time t; dt is the duration that sample stands for."""
        m, d = self.model, self.data
        touching = {}
        for i in range(d.ncon):
            contact = d.contact[i]
            a, b = int(contact.geom1), int(contact.geom2)
            if b in self.actor:
                a, b = b, a
            if a in self.actor and b in self.category and contact.dist <= 0.0:
                part = m.body(int(m.geom_bodyid[a])).name
                touching.setdefault((self.actor[a], self.category[b]), set()).add(part)
        for key, parts in touching.items():
            previous = self.last_seen.get(key)
            if previous is None or t - previous > EVENT_GAP_S:
                self.events.append({
                    "t": round(t, 3), "actor": key[0], "obstacle": key[1], "bodies": sorted(parts),
                })
            # One entry per time step, so repeated samples at the same t are not counted twice.
            step = int(round(t / m.opt.timestep))
            if self.contact_steps.get(key) != step:
                self.contact_steps[key] = step
                self.contact_time[key] = self.contact_time.get(key, 0.0) + (dt or m.opt.timestep)
            self.last_seen[key] = t

    def measure_clearance(self):
        """Signed geometry distance, capped at CLEARANCE_CAP; negative means overlap."""
        m, d = self.model, self.data
        ids = self.obstacle_ids
        rot = d.geom_xmat[ids].reshape(-1, 3, 3)
        center = d.geom_xpos[ids] + np.einsum("nij,nj->ni", rot, m.geom_aabb[ids, :3])
        half = np.einsum("nij,nj->ni", np.abs(rot), m.geom_aabb[ids, 3:])
        gap = np.abs(d.geom_xpos[self.actor_ids][:, None, :] - center[None]) - half[None]
        # Lower bound: bounding sphere of the actor geom to bounding box of the obstacle geom.
        bound = np.linalg.norm(np.clip(gap, 0.0, None), axis=-1) - m.geom_rbound[self.actor_ids][:, None]
        for a, o in zip(*np.nonzero(bound < CLEARANCE_CAP)):
            category = self.category[int(ids[o])]
            best = self.min_clearance[category]
            if bound[a, o] >= best:
                continue
            dist = mujoco.mj_geomDistance(m, d, int(self.actor_ids[a]), int(ids[o]), CLEARANCE_CAP, None)
            self.min_clearance[category] = min(best, float(dist))

    def summary(self):
        by_obstacle, by_actor = {}, {}
        for event in self.events:
            by_obstacle[event["obstacle"]] = by_obstacle.get(event["obstacle"], 0) + 1
            by_actor[event["actor"]] = by_actor.get(event["actor"], 0) + 1
        return {
            "collision_count": len(self.events),
            "collisions_by_obstacle": by_obstacle,
            "collisions_by_actor": by_actor,
            "contact_time_s": {f"{a}-{o}": round(v, 3) for (a, o), v in sorted(self.contact_time.items())},
            "collision_events": self.events,
            "min_clearance_m": {k: round(v, 3) for k, v in self.min_clearance.items()},
            "min_clearance_overall_m": round(min(self.min_clearance.values()), 3),
        }


class GaitMonitor:
    """Same-foot stride length and touchdown rate while a forward speed is commanded."""

    MIN_AIR_S = 0.1   # shorter lifts are not counted, as in evaluate_v13

    def __init__(self, model):
        self.feet = [model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]
        self.strides, self.touchdowns, self.walking_steps = [], 0, 0
        self.stop()

    def stop(self):
        """Forget the last touchdowns, so that no stride spans a stop."""
        self.last, self.air = [None, None], [0, 0]

    def update(self, model, data, cmd):
        """Call once per control step, after the physics step."""
        if cmd[0] <= 0.0:
            self.stop()
            return
        self.walking_steps += 1
        touching = set()
        for i in range(data.ncon):
            contact = data.contact[i]
            touching.add(int(model.geom_bodyid[contact.geom1]))
            touching.add(int(model.geom_bodyid[contact.geom2]))
        for k, foot in enumerate(self.feet):
            if foot not in touching:
                self.air[k] += 1
                continue
            if self.air[k] * pi.CONTROL_DT >= self.MIN_AIR_S:
                position = data.xpos[foot][:2].copy()
                if self.last[k] is not None:
                    self.strides.append(float(np.linalg.norm(position - self.last[k])))
                self.last[k] = position
                self.touchdowns += 1
            self.air[k] = 0

    def summary(self):
        walking = self.walking_steps * pi.CONTROL_DT
        return {
            "walking_time_s": round(walking, 2),
            "stride_count": len(self.strides),
            "mean_stride_m": round(float(np.mean(self.strides)), 3) if self.strides else None,
            "touchdowns_per_s": round(self.touchdowns / walking, 2) if walking else None,
        }


def gait_summary(rows):
    """Stride and cadence over several rollouts, weighted by strides and walking time."""
    gaits = [r["gait"] for r in rows if r["gait"] is not None]
    count = sum(g["stride_count"] for g in gaits)
    walking = sum(g["walking_time_s"] for g in gaits)
    stride = sum(g["mean_stride_m"] * g["stride_count"] for g in gaits if g["stride_count"])
    touchdowns = sum(g["touchdowns_per_s"] * g["walking_time_s"] for g in gaits if g["walking_time_s"])
    return {
        "mean_stride_m": round(stride / count, 3) if count else None,
        "touchdowns_per_s": round(touchdowns / walking, 2) if walking else None,
    }


def run_rollout(layout, mode, policy=None, profile=None, seconds=40.0, config=NavConfig(), smoothing=None):
    """smoothing: a SmoothingConfig to filter the commands of the avoidance mode; None leaves them unchanged."""
    smoother = CommandSmoother(smoothing) if smoothing is not None and mode == "avoidance" else None
    sim = AgvCarrySimulation(layout)
    sim.reset()
    monitor = CollisionMonitor(sim.model, sim.data)
    navigator = AvoidanceNavigator(sim.model, config)
    prev = np.zeros(pi.ACTION_DIM, dtype=np.float32)
    phase, fell_at, goal_at = 0.0, None, None
    path, state_time, max_yaw = [], {}, 0.0
    d = sim.data
    # The ideal tracker does not walk, so it has no gait to measure.
    gait = None if mode == "ideal_tracker" else GaitMonitor(sim.model)
    for i in range(int(round(seconds / pi.CONTROL_DT))):
        if mode == "baseline":
            cmd, state = np.array(BASELINE_COMMAND, dtype=np.float32), "BASELINE"
        else:
            cmd = navigator.command(sim.time, d)
            state = navigator.state
            if smoother is not None:
                cmd = smoother(sim.time, cmd)
        state_time[state] = state_time.get(state, 0.0) + pi.CONTROL_DT
        if mode == "ideal_tracker":
            sim.step_ideal(cmd, monitor)
        else:
            action = policy(sim.observe(cmd, prev, phase))
            prev = action
            targets = leg_targets(np.clip(action, -4.0, 4.0), phase, float(cmd[0]), profile, float(cmd[2]))
            sim.step_targets(targets, monitor)
            gait.update(sim.model, d, cmd)
            phase = (phase + pi.CONTROL_DT / profile.gait_period) % 1.0
        monitor.measure_clearance()
        yaw = float(np.degrees(yaw_from_quat(d.qpos[3:7])))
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
        "mode": mode,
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
        "gait": None if gait is None else gait.summary(),
        "state_time_s": {k: round(v, 2) for k, v in state_time.items()},
        "path": path,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--onnx", default=str(ROOT / "models" / "g1_isaac_v11_mid.onnx"))
    parser.add_argument("--profile", default=None, help="policy profile name; defaults to the ONNX file name")
    parser.add_argument("--layouts", nargs="+", default=[l.name for l in LAYOUTS], choices=[l.name for l in LAYOUTS])
    parser.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    parser.add_argument("--seconds", type=float, default=40.0)
    parser.add_argument("--output", default=str(ROOT / "outputs" / "agv_work" / "avoidance_probe.json"))
    parser.add_argument("--smooth-commands", action="store_true",
                        help="filter the yaw-rate commands of the avoidance mode (off by default)")
    parser.add_argument("--turn-gain", type=float, default=None, help="turn gain of this policy; default 1")
    parser.add_argument("--turn-bias", type=float, default=None, help="turn bias of this policy in rad/s; default 0")
    args = parser.parse_args()
    calibration = {k: v for k, v in (("turn_gain", args.turn_gain), ("turn_bias", args.turn_bias)) if v is not None}
    if calibration and not args.smooth_commands:
        parser.error("--turn-gain and --turn-bias need --smooth-commands")
    smoothing = SmoothingConfig(**calibration) if args.smooth_commands else None

    onnx = Path(args.onnx).resolve()
    profile = profile_for(args.profile or onnx)
    policy = pi.OnnxLocomotionPolicy(onnx)
    results = []
    for layout in LAYOUTS:
        if layout.name not in args.layouts:
            continue
        for mode in args.modes:
            row = run_rollout(layout, mode, policy, profile, args.seconds, smoothing=smoothing)
            results.append(row)
            print(
                f"{layout.name:13s} {mode:13s} success={row['success']!s:5s} goal={row['goal_reached']!s:5s} "
                f"fell={row['fell_at_s']} t={row['duration_s']} end=({row['final_x_m']}, {row['final_y_m']}) "
                f"collisions={row['collision_count']} {row['collisions_by_obstacle']} "
                f"clear={row['min_clearance_overall_m']}"
                + ("" if row["gait"] is None else
                   f" stride={row['gait']['mean_stride_m']} touchdowns/s={row['gait']['touchdowns_per_s']}"),
                flush=True,
            )
    report = {
        "policy": str(onnx.relative_to(ROOT)) if onnx.is_relative_to(ROOT) else str(onnx),
        "profile": profile.name,
        "tote_mass_kg": TOTE_MASS,
        "scene": str(AGV_SCENE.relative_to(ROOT)),
        "sensing": "simulated range sensing (mj_ray) with labelled hits and perfect localization",
        "note": "ideal_tracker rows are a navigation and measurement check, not walking results",
        "collision_event_gap_s": EVENT_GAP_S,
        "clearance_cap_m": CLEARANCE_CAP,
        "summary": {
            mode: {
                "rollouts": sum(r["mode"] == mode for r in results),
                "success": sum(r["success"] for r in results if r["mode"] == mode),
                "goal_reached": sum(r["goal_reached"] for r in results if r["mode"] == mode),
                "falls": sum(r["fell_at_s"] is not None for r in results if r["mode"] == mode),
                "collisions": sum(r["collision_count"] for r in results if r["mode"] == mode),
                **gait_summary([r for r in results if r["mode"] == mode]),
            }
            for mode in args.modes
        },
        "results": results,
    }
    if smoothing is not None:
        report["command_smoothing"] = asdict(smoothing)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=1))
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
