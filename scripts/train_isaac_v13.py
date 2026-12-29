"""Train a G1 lower-body tote-carry locomotion policy in Isaac Lab with PPO (rsl_rl).

v13 keeps the v11 reference gait, the 47 observation / 12 action layout and the
v11 imitation and upright rewards, and is trained from scratch:
    leg_target = reference(phase, forward_command) + scale(command) * action
The scale is 0.15, and ramps to 0.30 for hip roll and hip yaw while turning
(residual_scale_v13). Command mix:
    stand 12 %, straight 0.9-1.0 m/s 35 %, forward 0-1.0 m/s 13 %,
    forward 0.2-1.0 m/s + yaw rate 0.1-0.8 rad/s 40 %
Lateral commands are not sampled. Added penalties keep step length, cadence,
foot clearance and forward speed, so that turning is not done with tiny steps.

It needs g1_walk_cycle.npz (from scripts/extract_walk_reference.py) and its
source motion g1_walk.npz in outputs/reference_walk/. Evaluate the exported
model with the isaac_v13 policy profile (policy_profiles_v13).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[1]
CYCLE_PATH = ROOT / "outputs" / "reference_walk" / "g1_walk_cycle.npz"
MOTION_PATH = CYCLE_PATH.with_name("g1_walk.npz")
GAIT_PERIOD = 1.04

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=700)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-name", default="isaac_v13")
    # Reward scale overrides; None keeps the REWARD_SCALES value.
    parser.add_argument("--action-rate-scale", type=float, default=None)
    parser.add_argument("--action-acc-scale", type=float, default=None)
    parser.add_argument("--heading-scale", type=float, default=None)
    parser.add_argument("--yaw-rate-scale", type=float, default=None)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if not CYCLE_PATH.exists():
        parser.error(f"walk cycle file not found: {CYCLE_PATH}. Run: python3 scripts/extract_walk_reference.py")
    if not MOTION_PATH.exists():
        parser.error(f"walking reference not found: {MOTION_PATH}")
    args.headless = True
    app = AppLauncher(args).app
else:
    args = argparse.Namespace(
        iterations=700, num_envs=4096, seed=0, run_name="isaac_v13",
        action_rate_scale=None, action_acc_scale=None, heading_scale=None, yaw_rate_scale=None,
    )

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse

import importlib.util


def _load(name):
    spec_ = importlib.util.spec_from_file_location(name, ROOT / "src" / "g1_tote_carry" / f"{name}.py")
    module = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(module)
    return module


pi = _load("policy_interface")
spec = _load("robot_spec")
reference_gait = _load("reference_gait_v11")
residual = _load("residual_scale_v13")

G1_USD = ROOT / "assets" / "unitree_g1" / "usd" / "isaac_g1" / "configuration" / "g1_29dof_with_hand_rev_1_0_physics.usd"

PHYSICS_DT = 0.002
DECIMATION = 10
EPISODE_S = 20.0
MIN_BASE_HEIGHT = 0.45
MAX_TILT_COS = 0.5
STANCE_RATIO = reference_gait.STANCE_RATIO
CONTACT_PHASE_OFFSET = reference_gait.CONTACT_PHASE_OFFSET
assert residual.BASE_SCALE == reference_gait.RESIDUAL_SCALE
# Command categories and their fractions (they sum to 1).
COMMAND_MIX = {
    "stand": 0.12,
    "straight": 0.35,
    "forward": 0.13,
    "turn": 0.40,
}
STRAIGHT_SPEED_RANGE = (0.9, 1.0)
FORWARD_SPEED_RANGE = (0.0, 1.0)
# Turning keeps some forward speed, because below STAND_SPEED the reference is the
# standing pose. The lower end matches the recovery speed of the navigator.
TURN_SPEED_RANGE = (0.2, 1.0)
YAW_RATE_RANGE = (0.1, 0.8)  # magnitude; the sign is random
RESAMPLE_STEPS = 250
MAX_HEADING_ERROR = 1.0
PITCH_REF = float(np.radians(reference_gait.PELVIS_PITCH_REF_DEG))
PITCH_SIGMA = float(np.radians(5.0))
IMITATION_SIGMA_SQ = 0.05
FOOT_GROUND_Z = 0.0333

REWARD_SCALES = {
    "tracking_lin_vel": 3.0,
    "forward_progress": 2.0,
    "overspeed": -6.0,
    "tracking_ang_vel": 2.0,
    "lin_vel_z": -1.0,
    "ang_vel_xy": -0.25,
    "orientation": -10.0,
    "base_height": -10.0,
    "gait_contact": 0.4,
    "swing_clearance": 1.5,
    "stance_clearance": 0.5,
    "feet_air_time": 0.5,
    "action_rate": -0.08,
    "action_acc": -0.02,
    "torques": -2.0e-5,
    "dof_vel": -5.0e-4,
    "joint_deviation": -0.1,
    "alive": 0.25,
    "termination": -5.0,
    "lateral_vel": -0.5,
    "heading": -4.0,
    "yaw_rate": -2.0,
    "stall": -1.5,
    "reference_imitation": 10.0,
    "pelvis_upright": 2.0,
    # New in v13.
    "step_length": -2.0,
    "cadence": -1.0,
    "foot_drag": -1.5,
    "speed_shortfall": -1.5,
}
# Terms applied after the non-negative floor, and the survival offset that covers
# them at their largest (heading 4, yaw rate 2, v13 terms 6).
UNFLOORED = ("action_rate", "action_acc", "heading", "yaw_rate", "step_length", "cadence", "foot_drag", "speed_shortfall")
SURVIVAL_OFFSET = 12.0
MIN_STRIDE_RATIO = 0.8    # of the stride that the command implies
MIN_AIR_TIME = 0.1        # shorter lifts are contact chatter, not steps
HALF_TRACK = 0.12         # m, for the shorter stride of the inner foot in a turn
MIN_CLEARANCE_RATIO = 0.6  # of the reference clearance
HIP_TURN_RELAX = 0.5      # share of the hip roll/yaw imitation weight removed in a full turn

LEG_GAINS = {
    ".*_hip_pitch_joint": (500.0, 10.32, 88.0),
    ".*_hip_roll_joint": (500.0, 15.80, 139.0),
    ".*_hip_yaw_joint": (500.0, 5.78, 88.0),
    ".*_knee_joint": (500.0, 9.08, 139.0),
    ".*_ankle_pitch_joint": (500.0, 4.92, 50.0),
    ".*_ankle_roll_joint": (500.0, 4.54, 50.0),
}


def leg_actuators():
    actuators = {}
    for i, (name, (kp, kv, effort)) in enumerate(LEG_GAINS.items()):
        actuators[f"leg_{i}"] = ImplicitActuatorCfg(
            joint_names_expr=[name], stiffness=kp, damping=kv, effort_limit_sim=effort
        )
    actuators["upper"] = ImplicitActuatorCfg(
        joint_names_expr=["waist_.*_joint", ".*_shoulder_.*_joint", ".*_elbow_joint", ".*_wrist_.*_joint"],
        stiffness=500.0,
        damping=10.0,
    )
    return actuators


@configclass
class G1ToteCarryEnvCfg(DirectRLEnvCfg):
    episode_length_s = EPISODE_S
    decimation = DECIMATION
    action_space = pi.ACTION_DIM
    observation_space = pi.OBS_DIM
    state_space = 0

    sim: SimulationCfg = SimulationCfg(dt=PHYSICS_DT, render_interval=DECIMATION, device="cuda:0")
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
    )
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=2.5, replicate_physics=True)
    robot: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=str(G1_USD),
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False,
                max_depenetration_velocity=1.0,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=4,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.755)),
        actuators=leg_actuators(),
    )
    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*", history_length=3, track_air_time=True
    )


class G1ToteCarryEnv(DirectRLEnv):
    cfg: G1ToteCarryEnvCfg

    def __init__(self, cfg, render_mode=None, **kwargs):
        cycle = reference_gait.load_cycle(CYCLE_PATH)
        if not np.isclose(cycle.period_s, GAIT_PERIOD):
            raise ValueError(f"walk cycle period {cycle.period_s} s does not match GAIT_PERIOD {GAIT_PERIOD} s")
        super().__init__(cfg, render_mode, **kwargs)
        robot = self.robot
        self.leg_ids, leg_names = robot.find_joints(list(spec.LEG_JOINTS), preserve_order=True)
        assert tuple(leg_names) == tuple(spec.LEG_JOINTS), leg_names
        upper_names = list(spec.WAIST_JOINTS) + list(spec.ARM_JOINTS)
        self.upper_ids, upper_names = robot.find_joints(upper_names, preserve_order=True)
        self.foot_body_ids, _ = robot.find_bodies(["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True)
        self.foot_sensor_ids, _ = self.contact_sensor.find_bodies(
            ["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True
        )
        self.torso_ids, _ = robot.find_bodies(["torso_link"])

        n, dev = self.num_envs, self.device
        self.default_leg = torch.tensor(pi.DEFAULT_LEG_POS, device=dev)
        self.ref_cycle = torch.tensor(cycle.leg_pos.copy(), device=dev)
        self.ref_stand = torch.tensor(cycle.stand_pos.copy(), device=dev)
        clearance = reference_gait.load_foot_clearance(MOTION_PATH)
        self.ref_clearance = torch.tensor(clearance.copy(), device=dev)
        self.leg_targets = self.default_leg.repeat(n, 1)
        upper_target = np.concatenate([pi.CARRY_WAIST_POS, pi.CARRY_ARM_POS])
        self.upper_target = torch.tensor(upper_target, device=dev).repeat(n, 1)
        self.actions = torch.zeros(n, pi.ACTION_DIM, device=dev)
        self.prev_action = torch.zeros_like(self.actions)
        self.prev_prev_action = torch.zeros_like(self.actions)
        self.commands = torch.zeros(n, 3, device=dev)
        self.heading_ref = torch.zeros(n, device=dev)
        self.phase = torch.zeros(n, device=dev)
        self.target_phase = torch.zeros(n, device=dev)
        self.load = torch.zeros(n, device=dev)
        self.push_timer = torch.zeros(n, device=dev)
        # Per foot: last touchdown, and the errors of the last complete stride.
        self.touch_pos = torch.zeros(n, 2, 2, device=dev)
        self.touch_time = torch.zeros(n, 2, device=dev)
        self.touch_valid = torch.zeros(n, 2, dtype=torch.bool, device=dev)
        self.stride_short = torch.zeros(n, 2, device=dev)
        self.cadence_err = torch.zeros(n, 2, device=dev)
        self.episode_sums = {k: torch.zeros(n, device=dev) for k in REWARD_SCALES}

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot)
        self.contact_sensor = ContactSensor(self.cfg.contact_sensor)
        self.cfg.terrain.num_envs = self.scene.cfg.num_envs
        self.cfg.terrain.env_spacing = self.scene.cfg.env_spacing
        self.terrain = self.cfg.terrain.class_type(self.cfg.terrain)
        self.scene.clone_environments(copy_from_source=False)
        self.scene.filter_collisions(global_prim_paths=[self.cfg.terrain.prim_path])
        self.scene.articulations["robot"] = self.robot
        self.scene.sensors["contact_sensor"] = self.contact_sensor
        light = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light.func("/World/Light", light)

    def _randomize_friction(self):
        view = self.robot.root_physx_view
        materials = view.get_material_properties()
        friction = torch.empty(materials.shape[0], 1).uniform_(0.4, 1.2)
        materials[:, :, 0] = friction
        materials[:, :, 1] = friction
        view.set_material_properties(materials, torch.arange(materials.shape[0]))

    def _sample_commands(self, n):
        dev = self.device
        edges = torch.tensor(list(COMMAND_MIX.values()), device=dev).cumsum(0)[:-1]
        kind = torch.bucketize(torch.rand(n, device=dev), edges, right=True)
        names = list(COMMAND_MIX)

        def uniform(low, high):
            return low + (high - low) * torch.rand(n, device=dev)

        def is_kind(name):
            return kind == names.index(name)

        cmd = torch.zeros(n, 3, device=dev)
        for name, speeds in (
            ("straight", STRAIGHT_SPEED_RANGE),
            ("forward", FORWARD_SPEED_RANGE),
            ("turn", TURN_SPEED_RANGE),
        ):
            cmd[:, 0] = torch.where(is_kind(name), uniform(*speeds), cmd[:, 0])
        sign = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
        cmd[:, 2] = torch.where(is_kind("turn"), sign * uniform(*YAW_RATE_RANGE), cmd[:, 2])
        # A forward command too small to start the reference gait is a standing command.
        cmd[:, 0] = torch.where(cmd[:, 0] < reference_gait.STAND_SPEED, 0.0, cmd[:, 0])
        return cmd

    def _yaw(self, quat):
        return torch.atan2(
            2.0 * (quat[:, 0] * quat[:, 3] + quat[:, 1] * quat[:, 2]),
            1.0 - 2.0 * (quat[:, 2] ** 2 + quat[:, 3] ** 2),
        )

    def _reference(self, phase, forward_speed):
        return reference_gait.torch_reference_leg_pos(phase, forward_speed, self.ref_cycle, self.ref_stand)

    def _pre_physics_step(self, actions):
        self.prev_prev_action = self.prev_action.clone()
        self.prev_action = self.actions.clone()
        self.actions = actions.clamp(-4.0, 4.0).clone()
        # Targets use the phase and command of the observation the action came from,
        # so compute them before the clock advances. Evaluation does the same.
        self.target_phase = self.phase.clone()
        scale = residual.torch_residual_scale(self.commands[:, 0], self.commands[:, 2])
        self.leg_targets = self._reference(self.target_phase, self.commands[:, 0]) + scale * self.actions
        self.phase = torch.remainder(self.phase + self.step_dt / GAIT_PERIOD, 1.0)
        self.heading_ref += self.commands[:, 2] * self.step_dt

        self.push_timer -= self.step_dt
        push_ids = (self.push_timer <= 0.0).nonzero(as_tuple=False).squeeze(-1)
        if len(push_ids) > 0:
            vel = self.robot.data.root_vel_w[push_ids].clone()
            kick = torch.empty(len(push_ids), 2, device=self.device).uniform_(0.4, 0.8)
            sign = torch.where(torch.rand(len(push_ids), 2, device=self.device) < 0.5, -1.0, 1.0)
            vel[:, 0:2] += kick * sign
            self.robot.write_root_velocity_to_sim(vel, env_ids=push_ids)
            self.push_timer[push_ids] = torch.empty(len(push_ids), device=self.device).uniform_(3.0, 5.0)

        forces = torch.zeros(self.num_envs, 1, 3, device=self.device)
        forces[:, 0, 2] = -9.81 * self.load
        torso_quat = self.robot.data.body_quat_w[:, self.torso_ids[0]]
        lever = torch.zeros(self.num_envs, 3, device=self.device)
        lever[:, 0] = 0.3
        local_force = quat_apply_inverse(torso_quat, forces[:, 0])
        torques = torch.cross(lever, local_force, dim=-1).unsqueeze(1)
        local_forces = local_force.unsqueeze(1)
        self.robot.set_external_force_and_torque(local_forces, torques, body_ids=self.torso_ids, is_global=False)

    def _apply_action(self):
        self.robot.set_joint_position_target(self.leg_targets, joint_ids=self.leg_ids)
        self.robot.set_joint_position_target(self.upper_target, joint_ids=self.upper_ids)

    def _foot_contacts(self):
        forces = self.contact_sensor.data.net_forces_w_history[:, :, self.foot_sensor_ids, :]
        return forces.norm(dim=-1).max(dim=1).values > 1.0

    def _clear_strides(self, ids):
        self.touch_valid[ids] = False
        self.touch_time[ids] = (self.episode_length_buf[ids] * self.step_dt).unsqueeze(-1)
        self.stride_short[ids] = 0.0
        self.cadence_err[ids] = 0.0

    def _stride_terms(self, cmd, first_contact, last_air):
        """Stride length and timing errors in [0, 1], held until the next touchdown of that foot.

        A foot that stops stepping while walking is commanded counts as a full cadence error.
        """
        walking = cmd[:, 0] > 0.1
        now = (self.episode_length_buf * self.step_dt).unsqueeze(-1)
        foot_xy = self.robot.data.body_pos_w[:, self.foot_body_ids, :2]
        touchdown = first_contact.bool() & (last_air > MIN_AIR_TIME)
        complete = touchdown & self.touch_valid
        expected = (cmd[:, 0] - cmd[:, 2].abs() * HALF_TRACK).clamp(min=0.0) * GAIT_PERIOD
        wanted = (MIN_STRIDE_RATIO * expected).unsqueeze(-1)
        stride = (foot_xy - self.touch_pos).norm(dim=-1)
        short = (1.0 - stride / wanted.clamp(min=0.05)).clamp(0.0, 1.0)
        self.stride_short = torch.where(complete, short, self.stride_short)
        # Only strides faster than 0.8 period are tiny quick steps.
        elapsed = now - self.touch_time
        quick = ((MIN_STRIDE_RATIO * GAIT_PERIOD - elapsed) / (MIN_STRIDE_RATIO * GAIT_PERIOD)).clamp(0.0, 1.0)
        self.cadence_err = torch.where(complete, quick, self.cadence_err)
        self.touch_pos = torch.where(touchdown.unsqueeze(-1), foot_xy, self.touch_pos)
        self.touch_time = torch.where(touchdown, now, self.touch_time)
        self.touch_valid |= touchdown
        overdue = now - self.touch_time > 1.5 * GAIT_PERIOD
        cadence = torch.where(overdue, torch.ones_like(self.cadence_err), self.cadence_err)
        return self.stride_short.mean(dim=-1) * walking, cadence.mean(dim=-1) * walking

    def _get_observations(self):
        robot = self.robot
        angle = 2.0 * np.pi * self.phase
        obs = torch.cat(
            [
                robot.data.root_ang_vel_b * pi.ANG_VEL_SCALE,
                robot.data.projected_gravity_b,
                self.commands,
                robot.data.joint_pos[:, self.leg_ids] - self.default_leg,
                robot.data.joint_vel[:, self.leg_ids] * pi.DOF_VEL_SCALE,
                self.actions,
                torch.stack([torch.sin(angle), torch.cos(angle)], dim=-1),
            ],
            dim=-1,
        )
        return {"policy": torch.nan_to_num(obs)}

    def _get_dones(self):
        gravity = self.robot.data.projected_gravity_b
        fell = (self.robot.data.root_pos_w[:, 2] < MIN_BASE_HEIGHT) | (gravity[:, 2] > -MAX_TILT_COS)
        fell |= ~torch.isfinite(self.robot.data.root_pos_w).all(dim=-1)
        timeout = self.episode_length_buf >= self.max_episode_length - 1
        self.fell = fell
        return fell, timeout

    def _get_rewards(self):
        robot = self.robot
        cmd = self.commands
        lin_b = robot.data.root_lin_vel_b
        ang_b = robot.data.root_ang_vel_b
        gravity = robot.data.projected_gravity_b
        height = robot.data.root_pos_w[:, 2]
        # Error to the integrated yaw-rate command. The reference is kept within
        # MAX_HEADING_ERROR of the robot so that the error cannot wind up.
        yaw = self._yaw(robot.data.root_quat_w)
        heading_err = torch.atan2(torch.sin(yaw - self.heading_ref), torch.cos(yaw - self.heading_ref))
        heading_err = heading_err.clamp(-MAX_HEADING_ERROR, MAX_HEADING_ERROR)
        self.heading_ref = yaw - heading_err
        contact = self._foot_contacts()
        moving = cmd.norm(dim=-1) > 0.05

        schedule = self.phase + CONTACT_PHASE_OFFSET
        leg_phase = torch.remainder(torch.stack([schedule, schedule + 0.5], dim=-1), 1.0)
        stance = leg_phase < STANCE_RATIO
        gait = torch.where(stance == contact, 1.0, -0.5).mean(dim=-1)
        gait = torch.where(moving, gait, contact.all(dim=-1).float())

        clearance = reference_gait.torch_foot_clearance(self.phase, self.ref_clearance)
        ref_height = torch.where(stance, torch.zeros_like(clearance), clearance)
        foot_height = robot.data.body_pos_w[:, self.foot_body_ids, 2]
        height_err = (foot_height - FOOT_GROUND_Z - ref_height) ** 2 * moving.unsqueeze(-1)
        swing_count = (~stance).sum(dim=-1).clamp(min=1)
        stance_count = stance.sum(dim=-1).clamp(min=1)
        forward_ratio = (lin_b[:, 0] / cmd[:, 0].clamp(min=0.2)).clamp(0.0, 1.0)
        gait_gate = torch.where(cmd[:, 0] > 0.1, forward_ratio, torch.ones_like(forward_ratio))
        gait = gait * torch.where(gait > 0.0, gait_gate, torch.ones_like(gait))
        swing_err = (torch.where(stance, torch.zeros_like(height_err), torch.exp(-height_err / 0.0012))).sum(-1)
        swing_err = swing_err / swing_count * moving * gait_gate
        stance_err = (torch.where(stance, torch.exp(-height_err / 0.001), torch.zeros_like(height_err))).sum(-1)
        stance_err = stance_err / stance_count * moving * gait_gate

        first_contact = self.contact_sensor.compute_first_contact(self.step_dt)[:, self.foot_sensor_ids]
        last_air = self.contact_sensor.data.last_air_time[:, self.foot_sensor_ids]
        leg_pos = robot.data.joint_pos[:, self.leg_ids]

        # While turning, hip roll and yaw may leave the reference more than the other joints.
        blend = residual.torch_turn_blend(cmd[:, 0], cmd[:, 2])
        weight = torch.ones_like(leg_pos)
        weight[:, list(residual.TURN_JOINTS)] -= HIP_TURN_RELAX * blend.unsqueeze(-1)
        reference_err = (weight * (leg_pos - self._reference(self.target_phase, cmd[:, 0])) ** 2).mean(dim=-1)

        step_length_err, cadence_err = self._stride_terms(cmd, first_contact, last_air)
        # Feet that stay low while the reference swings them: shuffling.
        lifted = (~stance) & (ref_height > 0.03) & moving.unsqueeze(-1)
        drag = 1.0 - (foot_height - FOOT_GROUND_Z) / (MIN_CLEARANCE_RATIO * ref_height).clamp(min=0.01)
        foot_drag = (drag.clamp(0.0, 1.0) * lifted).sum(-1) / lifted.sum(-1).clamp(min=1)
        wanted_speed = MIN_STRIDE_RATIO * cmd[:, 0]
        shortfall = ((wanted_speed - lin_b[:, 0]) / wanted_speed.clamp(min=0.05)).clamp(0.0, 1.0)
        shortfall = shortfall * (cmd[:, 0] > 0.1)

        # Positive is forward lean, the same convention as the evaluation.
        pitch = torch.asin(gravity[:, 0].clamp(-1.0, 1.0))

        terms = {
            "tracking_lin_vel": torch.exp(-((cmd[:, :2] - lin_b[:, :2]) ** 2).sum(-1) / 0.18),
            "forward_progress": torch.where(cmd[:, 0] > 0.1, torch.minimum(lin_b[:, 0].clamp(min=-0.5), cmd[:, 0]), torch.zeros_like(lin_b[:, 0])),
            "overspeed": (lin_b[:, 0] - cmd[:, 0]).clamp(min=0.0) ** 2,
            "tracking_ang_vel": torch.exp(-((cmd[:, 2] - ang_b[:, 2]) ** 2) / 0.25),
            "lin_vel_z": lin_b[:, 2] ** 2,
            "ang_vel_xy": (ang_b[:, :2] ** 2).sum(-1),
            "orientation": (gravity[:, :2] ** 2).sum(-1),
            "base_height": (height - 0.75) ** 2,
            "gait_contact": gait,
            "swing_clearance": swing_err,
            "stance_clearance": stance_err,
            "feet_air_time": ((last_air - 0.15).clamp(0.0, 0.35) * first_contact).sum(-1) * moving * gait_gate,
            "action_rate": ((self.actions - self.prev_action) ** 2).sum(-1),
            "action_acc": ((self.actions - 2.0 * self.prev_action + self.prev_prev_action) ** 2).sum(-1),
            "torques": (robot.data.applied_torque ** 2).sum(-1),
            "dof_vel": (robot.data.joint_vel[:, self.leg_ids] ** 2).sum(-1),
            "joint_deviation": (leg_pos[:, 1:3].abs().sum(-1) + leg_pos[:, 7:9].abs().sum(-1)) * (1.0 - HIP_TURN_RELAX * blend),
            "alive": torch.ones_like(height),
            "termination": self.fell.float(),
            "lateral_vel": (lin_b[:, 1] - cmd[:, 1]) ** 2,
            "heading": heading_err.pow(2).clamp(max=1.0),
            "yaw_rate": (ang_b[:, 2] - cmd[:, 2]).pow(2).clamp(max=1.0),
            "stall": ((cmd[:, 0] > 0.1) & (lin_b[:, 0] < (0.5 * cmd[:, 0]).clamp(max=0.25))).float(),
            "reference_imitation": torch.exp(-reference_err / IMITATION_SIGMA_SQ),
            "pelvis_upright": torch.exp(-((pitch - PITCH_REF) / PITCH_SIGMA) ** 2),
            "step_length": step_length_err,
            "cadence": cadence_err,
            "foot_drag": foot_drag,
            "speed_shortfall": shortfall,
        }
        reward = torch.zeros(self.num_envs, device=self.device)
        unfloored_penalty = torch.zeros(self.num_envs, device=self.device)
        for name, value in terms.items():
            scaled = value * REWARD_SCALES[name]
            self.episode_sums[name] += scaled
            if name in UNFLOORED:
                unfloored_penalty += scaled
            else:
                reward += scaled
        self.vel_error = (cmd[:, :2] - lin_b[:, :2]).norm(dim=-1)
        # Keep the floored part non-negative so ending an episode early is not profitable,
        # and apply the fall penalty on top of that.
        # Smoothness, heading and gait quality penalties must stay active even when the other
        # terms are floored, so they are applied after the floor. SURVIVAL_OFFSET covers the
        # heading and gait penalties, but very jerky actions can still make a step negative.
        reward = reward.clamp(min=0.0) + unfloored_penalty + SURVIVAL_OFFSET
        reward = reward - 30.0 * self.fell.float()
        # New commands take effect after this step was scored, and are seen in the next observation.
        resample = (self.episode_length_buf % RESAMPLE_STEPS == 0) & (self.episode_length_buf > 0)
        ids = resample.nonzero(as_tuple=False).squeeze(-1)
        if len(ids) > 0:
            self.commands[ids] = self._sample_commands(len(ids))
            self.heading_ref[ids] = yaw[ids]
            self._clear_strides(ids)
        return reward

    def _reset_idx(self, env_ids):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self.robot._ALL_INDICES
        self.robot.reset(env_ids)
        super()._reset_idx(env_ids)
        n = len(env_ids)

        self.commands[env_ids] = self._sample_commands(n)
        self.phase[env_ids] = torch.rand(n, device=self.device)
        joint_pos = self.robot.data.default_joint_pos[env_ids].clone()
        joint_vel = torch.zeros_like(joint_pos)
        reference = self._reference(self.phase[env_ids], self.commands[env_ids, 0])
        joint_pos[:, self.leg_ids] = reference + torch.empty(n, 12, device=self.device).uniform_(-0.05, 0.05)
        joint_pos[:, self.upper_ids] = self.upper_target[env_ids]
        root = self.robot.data.default_root_state[env_ids].clone()
        root[:, :3] += self.scene.env_origins[env_ids]
        root[:, 2] = 0.755
        root[:, 7:] = 0.0
        self.heading_ref[env_ids] = self._yaw(root[:, 3:7])
        self.robot.write_root_pose_to_sim(root[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(root[:, 7:], env_ids)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

        load = torch.empty(n, device=self.device).uniform_(0.0, 5.0)
        load[torch.rand(n, device=self.device) < 0.35] = 0.0
        self.load[env_ids] = load
        self.push_timer[env_ids] = torch.empty(n, device=self.device).uniform_(3.0, 5.0)
        self.actions[env_ids] = 0.0
        self.prev_action[env_ids] = 0.0
        self.prev_prev_action[env_ids] = 0.0
        self._clear_strides(env_ids)
        for value in self.episode_sums.values():
            value[env_ids] = 0.0


def runner_cfg():
    return {
        "seed": args.seed,
        "device": "cuda:0",
        "num_steps_per_env": 24,
        "max_iterations": args.iterations,
        "obs_groups": {"actor": ["policy"], "critic": ["policy"]},
        "clip_actions": 4.0,
        "check_for_nan": True,
        "save_interval": 1000000,
        "experiment_name": args.run_name,
        "run_name": "",
        "logger": "tensorboard",
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": [512, 256, 128],
            "activation": "elu",
            "obs_normalization": False,
            "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
        },
        "critic": {
            "class_name": "MLPModel",
            "hidden_dims": [512, 256, 128],
            "activation": "elu",
            "obs_normalization": False,
            "distribution_cfg": None,
        },
        "algorithm": {
            "class_name": "PPO",
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "learning_rate": 1.0e-3,
            "schedule": "adaptive",
            "gamma": 0.99,
            "lam": 0.95,
            "entropy_coef": 0.005,
            "desired_kl": 0.01,
            "max_grad_norm": 1.0,
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "normalize_advantage_per_mini_batch": False,
            "rnd_cfg": None,
        },
    }


def main():
    import types

    if importlib.util.find_spec("git") is None:
        stub = types.ModuleType("git")

        class _Repo:
            def __init__(self, *a, **k):
                raise(ImportError("git is unavailable"))

        stub.Repo = _Repo
        stub.InvalidGitRepositoryError = RuntimeError
        sys.modules["git"] = stub

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner

    for name in ("action_rate", "action_acc", "heading", "yaw_rate"):
        value = getattr(args, f"{name}_scale")
        if value is not None:
            REWARD_SCALES[name] = value
    print(f"[isaac_v13] reward scales: {REWARD_SCALES}", flush=True)

    torch.manual_seed(args.seed)
    cfg = G1ToteCarryEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    env = G1ToteCarryEnv(cfg)
    env._randomize_friction()
    wrapped = RslRlVecEnvWrapper(env, clip_actions=4.0)

    log_dir = ROOT / "outputs" / "isaac_logs" / args.run_name
    ckpt_dir = ROOT / "checkpoints" / args.run_name
    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    runner = OnPolicyRunner(wrapped, runner_cfg(), log_dir=str(log_dir), device="cuda:0")

    early_iter = max(1, int(args.iterations * 0.1))
    mid_iter = max(1, int(args.iterations * 0.5))
    saved = {}
    history = []
    best_score = -float("inf")
    start = time.time()

    def save(name, iteration):
        path = ckpt_dir / f"{name}.pt"
        runner.save(str(path), infos={"iteration": iteration})
        saved[name] = {"path": str(path.relative_to(ROOT)), "iteration": iteration}

    for it in range(1, args.iterations + 1):
        runner.learn(num_learning_iterations=1, init_at_random_ep_len=(it == 1))
        logger = runner.logger
        mean_ret = float(np.mean(logger.rewbuffer)) if len(logger.rewbuffer) > 0 else float("nan")
        mean_len = float(np.mean(logger.lenbuffer)) if len(logger.lenbuffer) > 0 else float("nan")
        steps = it * args.num_envs * 24
        row = {
            "iteration": it,
            "steps": steps,
            "episode_return": mean_ret,
            "episode_length": mean_len,
            "velocity_error": float(env.vel_error.mean()),
            "wall_time_s": time.time() - start,
        }
        history.append(row)
        if it % 10 == 0 or it == 1:
            sps = steps / (time.time() - start)
            print(
                f"[isaac_v13] it {it}/{args.iterations} steps {steps} return {mean_ret:.2f} "
                f"len {mean_len:.1f} vel_err {row['velocity_error']:.3f} {sps:,.0f} steps/s",
                flush=True,
            )
        if it == early_iter:
            save("early", it)
        if it == mid_iter:
            save("mid", it)
            save("pre_farming", it)
        if len(logger.rewbuffer) > 0 and it > early_iter and mean_ret > best_score:
            best_score = mean_ret
            save("best", it)

    save("latest", args.iterations)
    if "best" not in saved:
        save("best", args.iterations)
    elapsed = time.time() - start
    result = {
        "run": args.run_name,
        "reward_scales": dict(REWARD_SCALES),
        "gait_period": GAIT_PERIOD,
        "residual": True,
        "residual_scale": residual.BASE_SCALE,
        "turn_residual_scale": residual.TURN_SCALE,
        "turn_residual_joints": residual.TURN_JOINTS,
        "turn_residual_ramp_radps": (residual.TURN_DEADBAND, residual.TURN_FULL),
        "reference_gain": reference_gait.WALK_GAIN,
        "command_mix": COMMAND_MIX,
        "speed_ranges_mps": {
            "straight": STRAIGHT_SPEED_RANGE,
            "forward": FORWARD_SPEED_RANGE,
            "turn": TURN_SPEED_RANGE,
        },
        "yaw_rate_range_radps": YAW_RATE_RANGE,
        "resample_steps": RESAMPLE_STEPS,
        "stance_ratio": STANCE_RATIO,
        "contact_phase_offset": CONTACT_PHASE_OFFSET,
        "pelvis_pitch_ref_deg": reference_gait.PELVIS_PITCH_REF_DEG,
        "num_envs": args.num_envs,
        "iterations": args.iterations,
        "steps_per_env_per_iteration": 24,
        "total_steps": args.iterations * args.num_envs * 24,
        "wall_time_s": elapsed,
        "steps_per_second": args.iterations * args.num_envs * 24 / elapsed,
        "checkpoints": saved,
        "best_score": best_score,
        "history": history,
        "final": history[-1],
    }
    (ROOT / "outputs" / f"{args.run_name}_training.json").write_text(json.dumps(result, indent=2))
    print(f"done {args.run_name}: {result['total_steps']} steps in {elapsed:.1f} s", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
