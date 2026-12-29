"""Train a G1 lower-body tote-carry locomotion policy in Isaac Lab with PPO (rsl_rl).

The policy uses the shared 47-dim observation and 12-dim leg action interface from
g1_tote_carry.policy_interface, so the exported ONNX model can be evaluated
zero-shot in the CPU MuJoCo warehouse scene.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=600)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-name", default="isaac_sim2sim")
    # Reward scale overrides; None keeps the REWARD_SCALES value.
    parser.add_argument("--action-rate-scale", type=float, default=None)
    parser.add_argument("--action-acc-scale", type=float, default=None)
    parser.add_argument("--heading-scale", type=float, default=None)
    parser.add_argument("--yaw-rate-scale", type=float, default=None)
    # Gait quality penalties are off by default; pass a negative value to enable.
    parser.add_argument("--symmetry-scale", type=float, default=None)
    parser.add_argument("--foot-flat-scale", type=float, default=None)
    parser.add_argument("--foot-slip-scale", type=float, default=None)
    parser.add_argument("--upright-pitch-scale", type=float, default=None)
    parser.add_argument("--knee-bend-scale", type=float, default=None)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    app = AppLauncher(args).app
else:
    args = argparse.Namespace(
        iterations=600, num_envs=4096, seed=0, run_name="isaac_sim2sim",
        action_rate_scale=None, action_acc_scale=None, heading_scale=None, yaw_rate_scale=None,
        symmetry_scale=None, foot_flat_scale=None, foot_slip_scale=None,
        upright_pitch_scale=None, knee_bend_scale=None,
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

G1_USD = ROOT / "assets" / "unitree_g1" / "usd" / "isaac_g1" / "configuration" / "g1_29dof_with_hand_rev_1_0_physics.usd"

PHYSICS_DT = 0.002
DECIMATION = 10
EPISODE_S = 20.0
MIN_BASE_HEIGHT = 0.45
MAX_TILT_COS = 0.5
STANCE_RATIO = 0.56
SWING_HEIGHT = 0.11
FOOT_GROUND_Z = 0.0333
KNEE_BEND_TARGET = 0.35
# Per-leg mirror signs: hip pitch, hip roll, hip yaw, knee, ankle pitch, ankle roll.
MIRROR_SIGN = (1.0, -1.0, -1.0, 1.0, 1.0, -1.0)

REWARD_SCALES = {
    "tracking_lin_vel": 4.5,
    "forward_progress": 2.0,
    "overspeed": -6.0,
    "tracking_ang_vel": 1.5,
    "lin_vel_z": -1.0,
    "ang_vel_xy": -0.25,
    "orientation": -10.0,
    "base_height": -10.0,
    "gait_contact": 0.4,
    "swing_clearance": 1.5,
    "stance_clearance": 0.5,
    "feet_air_time": 0.5,
    "action_rate": -0.02,
    "action_acc": -0.005,
    "torques": -2.0e-5,
    "dof_vel": -5.0e-4,
    "joint_deviation": -0.1,
    "alive": 0.25,
    "termination": -5.0,
    "lateral_vel": -0.5,
    "heading": -3.0,
    "yaw_rate": -1.5,
    "stall": -1.5,
    "leg_symmetry": 0.0,
    "foot_flat": 0.0,
    "foot_slip": 0.0,
    "upright_pitch": 0.0,
    "knee_bend": 0.0,
}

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
        upper_target = np.concatenate([pi.CARRY_WAIST_POS, pi.CARRY_ARM_POS])
        self.upper_target = torch.tensor(upper_target, device=dev).repeat(n, 1)
        self.actions = torch.zeros(n, pi.ACTION_DIM, device=dev)
        self.prev_action = torch.zeros_like(self.actions)
        self.prev_prev_action = torch.zeros_like(self.actions)
        self.commands = torch.zeros(n, 3, device=dev)
        self.phase = torch.zeros(n, device=dev)
        self.load = torch.zeros(n, device=dev)
        self.push_timer = torch.zeros(n, device=dev)
        # Ring buffer of leg positions covering half a gait period.
        self.half_period_steps = round(pi.GAIT_PERIOD / 2.0 / self.step_dt)
        self.leg_history = torch.zeros(n, self.half_period_steps, len(spec.LEG_JOINTS), device=dev)
        self.history_count = torch.zeros(n, dtype=torch.long, device=dev)
        self.mirror_sign = torch.tensor(MIRROR_SIGN, device=dev)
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
        cmd = torch.zeros(n, 3, device=self.device)
        cmd[:, 0] = torch.empty(n, device=self.device).uniform_(0.0, 0.8)
        cmd[:, 1] = torch.empty(n, device=self.device).uniform_(-0.25, 0.25)
        cmd[:, 2] = torch.empty(n, device=self.device).uniform_(-0.5, 0.5)
        straight = torch.rand(n, device=self.device) < 0.5
        cmd[straight, 2] = 0.0
        stand = torch.rand(n, device=self.device) < 0.1
        cmd[stand] = 0.0
        return cmd

    def _pre_physics_step(self, actions):
        self.prev_prev_action = self.prev_action.clone()
        self.prev_action = self.actions.clone()
        self.actions = actions.clamp(-4.0, 4.0).clone()
        self.phase = torch.remainder(self.phase + self.step_dt / pi.GAIT_PERIOD, 1.0)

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
        targets = self.default_leg + pi.ACTION_SCALE * self.actions
        self.robot.set_joint_position_target(targets, joint_ids=self.leg_ids)
        self.robot.set_joint_position_target(self.upper_target, joint_ids=self.upper_ids)

    def _foot_contacts(self):
        forces = self.contact_sensor.data.net_forces_w_history[:, :, self.foot_sensor_ids, :]
        return forces.norm(dim=-1).max(dim=1).values > 1.0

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

    def _leg_symmetry_error(self, leg_pos):
        env_ids = torch.arange(self.num_envs, device=self.device)
        slot = self.history_count % self.half_period_steps
        past = self.leg_history[env_ids, slot]  # written half a period ago
        left, right = leg_pos[:, :6], leg_pos[:, 6:]
        past_left, past_right = past[:, :6], past[:, 6:]
        error = torch.cat(
            [left - self.mirror_sign * past_right, right - self.mirror_sign * past_left], dim=-1
        )
        valid = self.history_count >= self.half_period_steps
        self.leg_history[env_ids, slot] = leg_pos
        self.history_count += 1
        return (error ** 2).mean(dim=-1) * valid

    def _get_rewards(self):
        robot = self.robot
        resample = (self.episode_length_buf % 250 == 0) & (self.episode_length_buf > 0)
        ids = resample.nonzero(as_tuple=False).squeeze(-1)
        if len(ids) > 0:
            self.commands[ids] = self._sample_commands(len(ids))

        cmd = self.commands
        lin_b = robot.data.root_lin_vel_b
        ang_b = robot.data.root_ang_vel_b
        gravity = robot.data.projected_gravity_b
        height = robot.data.root_pos_w[:, 2]
        yaw = torch.atan2(
            2.0 * (robot.data.root_quat_w[:, 0] * robot.data.root_quat_w[:, 3]
                   + robot.data.root_quat_w[:, 1] * robot.data.root_quat_w[:, 2]),
            1.0 - 2.0 * (robot.data.root_quat_w[:, 2] ** 2 + robot.data.root_quat_w[:, 3] ** 2),
        )
        contact = self._foot_contacts()
        moving = cmd.norm(dim=-1) > 0.05

        leg_phase = torch.stack([self.phase, torch.remainder(self.phase + 0.5, 1.0)], dim=-1)
        stance = leg_phase < STANCE_RATIO
        gait = torch.where(stance == contact, 1.0, -0.5).mean(dim=-1)
        gait = torch.where(moving, gait, contact.all(dim=-1).float())

        swing_phase = ((leg_phase - STANCE_RATIO) / (1.0 - STANCE_RATIO)).clamp(0.0, 1.0)
        ref_height = torch.where(stance, torch.zeros_like(swing_phase), SWING_HEIGHT * torch.sin(np.pi * swing_phase))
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
        straight = cmd[:, 2].abs() < 0.1
        leg_pos = robot.data.joint_pos[:, self.leg_ids]

        # World-frame horizontal components of each foot z axis (quat is w, x, y, z).
        w, x, y, z = robot.data.body_quat_w[:, self.foot_body_ids].unbind(dim=-1)
        foot_tilt = (2.0 * (x * z + w * y)) ** 2 + (2.0 * (y * z - w * x)) ** 2
        foot_speed = (robot.data.body_lin_vel_w[:, self.foot_body_ids, :2] ** 2).sum(-1)
        contact_count = contact.sum(dim=-1).clamp(min=1)

        terms = {
            "tracking_lin_vel": torch.exp(-((cmd[:, :2] - lin_b[:, :2]) ** 2).sum(-1) / 0.18),
            "forward_progress": torch.where(cmd[:, 0] > 0.1, lin_b[:, 0].clamp(-0.5, 1.0), torch.zeros_like(lin_b[:, 0])),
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
            "joint_deviation": leg_pos[:, 1:3].abs().sum(-1) + leg_pos[:, 7:9].abs().sum(-1),
            "alive": torch.ones_like(height),
            "termination": self.fell.float(),
            "lateral_vel": (lin_b[:, 1] - cmd[:, 1]) ** 2,
            "heading": yaw.pow(2).clamp(max=1.0) * straight,
            "yaw_rate": ang_b[:, 2].pow(2).clamp(max=1.0) * straight,
            "stall": ((cmd[:, 0] > 0.1) & (lin_b[:, 0] < 0.25)).float(),
            "leg_symmetry": self._leg_symmetry_error(leg_pos),
            "foot_flat": (foot_tilt * contact).sum(-1) / contact_count,
            "foot_slip": (foot_speed * contact).sum(-1) / contact_count,
            # Penalize both forward and backward lean (either sign of projected gravity x).
            "upright_pitch": gravity[:, 0] ** 2,
            "knee_bend": ((leg_pos[:, [3, 9]] - KNEE_BEND_TARGET).clamp(min=0.0) ** 2).sum(-1),
        }
        reward = torch.zeros(self.num_envs, device=self.device)
        unfloored_penalty = torch.zeros(self.num_envs, device=self.device)
        for name, value in terms.items():
            scaled = value * REWARD_SCALES[name]
            self.episode_sums[name] += scaled
            if name in (
                "action_rate", "action_acc", "heading", "yaw_rate",
                "leg_symmetry", "foot_flat", "foot_slip", "upright_pitch", "knee_bend",
            ):
                unfloored_penalty += scaled
            else:
                reward += scaled
        self.vel_error = (cmd[:, :2] - lin_b[:, :2]).norm(dim=-1)
        # Keep the floored part non-negative so ending an episode early is not profitable,
        # and apply the fall penalty on top of that.
        # Smoothness penalties must stay active even when the other terms are floored, and so
        # must the heading and gait quality penalties, so all of them are applied after the floor.
        # The +6.0 survival offset covers the heading penalties (at most 4.5 at default scales),
        # but very jerky actions, larger scales or the gait quality penalties can still make a
        # surviving step negative.
        reward = reward.clamp(min=0.0) + unfloored_penalty + 6.0
        reward = reward - 30.0 * self.fell.float()
        return reward

    def _reset_idx(self, env_ids):
        if env_ids is None or len(env_ids) == self.num_envs:
            env_ids = self.robot._ALL_INDICES
        self.robot.reset(env_ids)
        super()._reset_idx(env_ids)
        n = len(env_ids)

        joint_pos = self.robot.data.default_joint_pos[env_ids].clone()
        joint_vel = torch.zeros_like(joint_pos)
        joint_pos[:, self.leg_ids] = self.default_leg + torch.empty(n, 12, device=self.device).uniform_(-0.05, 0.05)
        joint_pos[:, self.upper_ids] = self.upper_target[env_ids]
        root = self.robot.data.default_root_state[env_ids].clone()
        root[:, :3] += self.scene.env_origins[env_ids]
        root[:, 2] = 0.755
        root[:, 7:] = 0.0
        self.robot.write_root_pose_to_sim(root[:, :7], env_ids)
        self.robot.write_root_velocity_to_sim(root[:, 7:], env_ids)
        self.robot.write_joint_state_to_sim(joint_pos, joint_vel, None, env_ids)

        self.commands[env_ids] = self._sample_commands(n)
        self.phase[env_ids] = torch.rand(n, device=self.device)
        load = torch.empty(n, device=self.device).uniform_(0.0, 5.0)
        load[torch.rand(n, device=self.device) < 0.35] = 0.0
        self.load[env_ids] = load
        self.push_timer[env_ids] = torch.empty(n, device=self.device).uniform_(3.0, 5.0)
        self.actions[env_ids] = 0.0
        self.prev_action[env_ids] = 0.0
        self.prev_prev_action[env_ids] = 0.0
        self.leg_history[env_ids] = 0.0
        self.history_count[env_ids] = 0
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

    overrides = {
        "action_rate": args.action_rate_scale,
        "action_acc": args.action_acc_scale,
        "heading": args.heading_scale,
        "yaw_rate": args.yaw_rate_scale,
        "leg_symmetry": args.symmetry_scale,
        "foot_flat": args.foot_flat_scale,
        "foot_slip": args.foot_slip_scale,
        "upright_pitch": args.upright_pitch_scale,
        "knee_bend": args.knee_bend_scale,
    }
    for name, value in overrides.items():
        if value is not None:
            REWARD_SCALES[name] = value
    print(f"[isaac_sim2sim] reward scales: {REWARD_SCALES}", flush=True)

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
                f"[isaac_sim2sim] it {it}/{args.iterations} steps {steps} return {mean_ret:.2f} "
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
