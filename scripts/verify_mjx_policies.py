"""Closed-loop CPU MuJoCo verification of exported MJX locomotion policies."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from g1_tote_carry import policy_interface as pi
from g1_tote_carry import robot_spec as spec
from g1_tote_carry.upper_body_controller import BimanualUpperBodyController, set_tote_mass, tote_tilt_deg

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "assets" / "warehouse_tote_scene.xml"
PHYSICS_DT = 0.002
DECIMATION = int(round(pi.CONTROL_DT / PHYSICS_DT))
MIN_BASE_HEIGHT = 0.45


def projected_gravity(quat):
    w, x, y, z = quat
    return np.array([
        -2.0 * (x * z - w * y),
        -2.0 * (y * z + w * x),
        -(1.0 - 2.0 * (x * x + y * y)),
    ])


def yaw_of(quat):
    w, x, y, z = quat
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class CarrySimulation:
    """G1 walks in the warehouse while the arms hold the tote level in front of the torso."""

    def __init__(self, tote_mass):
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.model.opt.timestep = PHYSICS_DT
        set_tote_mass(self.model, max(tote_mass, 1e-3))
        self.tote_mass = tote_mass
        self.data = mujoco.MjData(self.model)
        self.spec = spec.RobotSpec(self.model)
        self.controller = BimanualUpperBodyController(self.model)
        self.tote_adr = self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "tote_freejoint")]
        self.tote_dof = self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "tote_freejoint")]
        self.torso = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.foot_sites = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, f"{s}_foot") for s in ("left", "right")
        ]
        self.gyro = self.model.sensor_adr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu-pelvis-angular-velocity")]

    def reset(self):
        m, d = self.model, self.data
        mujoco.mj_resetDataKeyframe(m, d, 0)
        d.qpos[self.spec.legs.qpos_adr] = pi.DEFAULT_LEG_POS
        d.qpos[2] = 0.755
        mujoco.mj_forward(m, d)
        q_arm, _, _ = self.controller.solve_bimanual(d, self.tote_target())
        self.arm_target = q_arm
        d.qpos[self.spec.arms.qpos_adr] = q_arm
        mujoco.mj_forward(m, d)
        self.place_tote()

    def tote_target(self):
        d = self.data
        yaw = yaw_of(d.qpos[3:7])
        c, s = np.cos(yaw), np.sin(yaw)
        offset = np.array([c * spec.DEFAULT_TOTE_POS[0], s * spec.DEFAULT_TOTE_POS[0], spec.DEFAULT_TOTE_POS[2]])
        return np.array([d.qpos[0], d.qpos[1], 0.0]) + offset

    TOTE_REACH = 0.3      # m, weight of the tote ahead of the torso

    def load_tote(self, com_offset=(0.0, 0.0)):
        """Weight of the carried tote on the torso, turning with the robot.

        com_offset moves the centre of mass of the load (forward, left) from the carry point.
        """
        d = self.data
        yaw = yaw_of(d.qpos[3:7])
        c, s = np.cos(yaw), np.sin(yaw)
        forward, left = self.TOTE_REACH + com_offset[0], com_offset[1]
        rx, ry = c * forward - s * left, s * forward + c * left
        weight = 9.81 * self.tote_mass
        d.xfrc_applied[self.torso, 2] = -weight
        d.xfrc_applied[self.torso, 3] = -weight * ry
        d.xfrc_applied[self.torso, 4] = weight * rx

    def place_tote(self):
        """The tote is held by the hands, so it follows the commanded level carry pose."""
        d = self.data
        yaw = yaw_of(d.qpos[3:7])
        target = self.tote_target()
        adr = self.tote_adr
        d.qpos[adr:adr + 3] = target
        d.qpos[adr + 3:adr + 7] = [np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]
        d.qvel[self.tote_dof:self.tote_dof + 6] = 0.0

    def observe(self, cmd, prev_action, phase):
        d = self.data
        return pi.build_observation(
            d.sensordata[self.gyro:self.gyro + 3],
            d.qpos[3:7],
            cmd,
            d.qpos[self.spec.legs.qpos_adr],
            d.qvel[self.spec.legs.dof_adr],
            prev_action,
            phase,
        )

    def step_control(self, action, push):
        m, d = self.model, self.data
        d.ctrl[self.spec.legs.actuator_ids] = pi.action_to_leg_targets(np.clip(action, -4.0, 4.0))
        d.ctrl[self.spec.waist.actuator_ids] = pi.CARRY_WAIST_POS
        yaw = yaw_of(d.qpos[3:7])
        q_arm, _, _ = self.controller.solve_bimanual(d, self.tote_target(), yaw)
        self.controller.apply_position_targets(d, q_arm)
        d.xfrc_applied[self.torso, 2] = -9.81 * self.tote_mass
        d.xfrc_applied[self.torso, 4] = 9.81 * self.tote_mass * 0.3
        d.xfrc_applied[self.torso, 1] = push
        for _ in range(DECIMATION):
            mujoco.mj_step(m, d)
        self.place_tote()
        mujoco.mj_forward(m, d)

    def fallen(self):
        d = self.data
        return bool(d.qpos[2] < MIN_BASE_HEIGHT or projected_gravity(d.qpos[3:7])[2] > -0.5 or not np.isfinite(d.qpos).all())


def run_case(policy, tote_mass, push_time=None, seconds=6.0, cmd=(0.6, 0.0, 0.0), push_force=80.0):
    sim = CarrySimulation(tote_mass)
    sim.reset()
    cmd = np.asarray(cmd, dtype=np.float32)
    prev = np.zeros(pi.ACTION_DIM, dtype=np.float32)
    phase = 0.0
    x0, y0 = float(sim.data.qpos[0]), float(sim.data.qpos[1])
    log = {k: [] for k in ("vx", "pitch", "yaw", "foot_l", "foot_r", "tilt", "hand_err")}
    fell_at = None
    steps = int(round(seconds / pi.CONTROL_DT))
    for i in range(steps):
        t = i * pi.CONTROL_DT
        obs = sim.observe(cmd, prev, phase)
        action = policy(obs)
        prev = action
        push = 0.0
        if push_time is not None and push_time <= t < push_time + 0.1:
            push = push_force
        sim.step_control(action, push)
        phase = (phase + pi.CONTROL_DT / pi.GAIT_PERIOD) % 1.0
        d = sim.data
        yaw = yaw_of(d.qpos[3:7])
        c, s = np.cos(yaw), np.sin(yaw)
        log["vx"].append(c * d.qvel[0] + s * d.qvel[1])
        log["pitch"].append(np.degrees(np.arcsin(np.clip(projected_gravity(d.qpos[3:7])[0], -1.0, 1.0))))
        log["yaw"].append(np.degrees(yaw))
        log["foot_l"].append(d.site_xpos[sim.foot_sites[0], 2])
        log["foot_r"].append(d.site_xpos[sim.foot_sites[1], 2])
        log["tilt"].append(tote_tilt_deg(d, sim.model))
        targets = sim.controller.handle_targets(d.qpos[sim.tote_adr:sim.tote_adr + 3], yaw)
        log["hand_err"].append(max(sim.controller.hand_errors(d, targets).values()))
        if sim.fallen():
            fell_at = (i + 1) * pi.CONTROL_DT
            break
    d = sim.data
    n = len(log["vx"])
    k = n // 3
    dx = float(d.qpos[0]) - x0
    dy = float(d.qpos[1]) - y0
    return {
        "tote_mass_kg": tote_mass,
        "push": push_time is not None,
        "survival_s": round(n * pi.CONTROL_DT, 2),
        "fell_at_s": fell_at,
        "distance_x_m": round(dx, 3),
        "distance_xy_m": round(float(np.hypot(dx, dy)), 3),
        "lateral_y_m": round(dy, 3),
        "mean_forward_speed_mps": round(float(np.mean(log["vx"])), 3),
        "velocity_error_mps": round(float(np.mean(np.abs(np.asarray(log["vx"]) - cmd[0]))), 3),
        "mean_pitch_deg": round(float(np.mean(log["pitch"][k:])), 2),
        "final_yaw_deg": round(float(log["yaw"][-1]), 1),
        "max_abs_yaw_deg": round(float(np.max(np.abs(log["yaw"]))), 1),
        "foot_clearance_m": {
            "left": round(float(np.max(log["foot_l"][k:])), 3),
            "right": round(float(np.max(log["foot_r"][k:])), 3),
        },
        "max_tote_tilt_deg": round(float(np.max(log["tilt"])), 2),
        "max_hand_handle_error_mm": round(float(np.max(log["hand_err"])) * 1000.0, 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--output", default=str(ROOT / "outputs" / "phase2a_mjx_verification.json"))
    args = parser.parse_args()
    results = {}
    for name in ("mjx_dr", "mjx_no_dr"):
        policy = pi.OnnxLocomotionPolicy(ROOT / "models" / f"g1_{name}.onnx")
        results[name] = {
            "tote_0kg": run_case(policy, 0.0, seconds=args.seconds),
            "tote_2.5kg": run_case(policy, 2.5, seconds=args.seconds),
            "tote_2.5kg_push": run_case(policy, 2.5, push_time=3.0, seconds=args.seconds),
        }
        for case, metrics in results[name].items():
            print(name, case, json.dumps(metrics))
    Path(args.output).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
