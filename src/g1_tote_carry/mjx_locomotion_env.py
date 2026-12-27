"""Vectorized MJX locomotion environment for the Unitree G1 lower body."""

from pathlib import Path

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from brax.envs.base import Env, State
from mujoco import mjx

from g1_tote_carry import policy_interface as pi
from g1_tote_carry import robot_spec as spec

ROOT = Path(__file__).resolve().parents[2]
MJX_SCENE = ROOT / "assets" / "unitree_g1" / "scene_mjx.xml"

PHYSICS_DT = 0.004
SUBSTEPS = 5
EPISODE_STEPS = 1000
MIN_BASE_HEIGHT = 0.45
MAX_TILT_COS = 0.5

REWARD_SCALES = {
    "tracking_lin_vel": 4.5,
    "forward_progress": 2.0,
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
    "heading": -4.0,
    "yaw_rate": -2.0,
    "stall": -1.5,
}

STANCE_RATIO = 0.56
SWING_HEIGHT = 0.11
FOOT_GROUND_Z = 0.0


class G1LocomotionEnv(Env):
    """G1 walks following [vx, vy, wz] commands while holding the tote posture.

    mode "mjx_dr": tote load 0-5 kg as a force and pitch torque on the torso,
    randomized foot friction and random horizontal pushes.
    mode "mjx_no_dr": no load, nominal friction, no pushes.
    """

    def __init__(self, mode="mjx_dr", match_deploy_gains=True):
        if mode not in ("mjx_dr", "mjx_no_dr"):
            raise ValueError(f"unknown mode {mode}")
        self.mode = mode
        self.dr = mode == "mjx_dr"

        model = mujoco.MjModel.from_xml_path(str(MJX_SCENE))
        model.opt.timestep = PHYSICS_DT
        if match_deploy_gains:
            # Match the position servo gains of the warehouse deployment model.
            deploy = mujoco.MjModel.from_xml_path(str(ROOT / "assets" / "warehouse_tote_scene.xml"))
            model.actuator_gainprm[:, 0] = deploy.actuator_gainprm[: model.nu, 0]
            model.actuator_biasprm[:, 1] = deploy.actuator_biasprm[: model.nu, 1]
            model.actuator_biasprm[:, 2] = deploy.actuator_biasprm[: model.nu, 2]
        self.mj_model = model
        self.mjx_model = mjx.put_model(model)

        names = lambda obj, n: mujoco.mj_name2id(model, obj, n)
        self.leg_qpos = jp.array([model.jnt_qposadr[names(mujoco.mjtObj.mjOBJ_JOINT, n)] for n in spec.LEG_JOINTS])
        self.leg_dof = jp.array([model.jnt_dofadr[names(mujoco.mjtObj.mjOBJ_JOINT, n)] for n in spec.LEG_JOINTS])
        upper = spec.WAIST_JOINTS + spec.ARM_JOINTS
        self.upper_qpos = jp.array([model.jnt_qposadr[names(mujoco.mjtObj.mjOBJ_JOINT, n)] for n in upper])
        self.upper_act = jp.array([names(mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in upper])
        self.upper_target = jp.array(np.concatenate([pi.CARRY_WAIST_POS, pi.CARRY_ARM_POS]))
        self.leg_act = jp.array([names(mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in spec.LEG_JOINTS])

        self.pelvis = names(mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.torso = names(mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.feet_sites = jp.array([names(mujoco.mjtObj.mjOBJ_SITE, f"{s}_foot") for s in ("left", "right")])
        foot_geoms = [
            [i for i in range(model.ngeom)
             if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith(f"{s}_foot")
             and "box" not in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or "")]
            for s in ("left", "right")
        ]
        self.foot_geoms = jp.array(foot_geoms)
        self.floor_geom = names(mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.gyro_adr = model.sensor_adr[names(mujoco.mjtObj.mjOBJ_SENSOR, "gyro_pelvis")]

        key = names(mujoco.mjtObj.mjOBJ_KEY, "knees_bent")
        qpos0 = model.key_qpos[key].copy()
        qpos0[np.asarray(self.upper_qpos)] = np.asarray(self.upper_target)
        self.qpos0 = jp.array(qpos0)
        self.default_leg = jp.array(pi.DEFAULT_LEG_POS)
        self.nominal_friction = float(model.pair_friction[0, 0])
        self.foot_pair_ids = jp.array([
            i for i in range(model.npair)
            if self.floor_geom in (model.pair_geom1[i], model.pair_geom2[i])
            and (model.pair_geom1[i] in np.asarray(self.foot_geoms) or model.pair_geom2[i] in np.asarray(self.foot_geoms))
        ])
        self.default_pose_legs = jp.array(qpos0[np.asarray(self.leg_qpos)])

    @property
    def observation_size(self):
        return pi.OBS_DIM

    @property
    def action_size(self):
        return pi.ACTION_DIM

    @property
    def dt(self):
        return pi.CONTROL_DT

    @property
    def backend(self):
        return "mjx"

    def _feet_contact(self, data):
        ncon = data.contact.dist.shape[0]
        geom = data.contact.geom
        active = jp.arange(ncon) < data.ncon
        touch = active & (data.contact.dist < 0.001)
        floor = (geom[:, 0] == self.floor_geom) | (geom[:, 1] == self.floor_geom)
        other = jp.where(geom[:, 0] == self.floor_geom, geom[:, 1], geom[:, 0])
        is_foot = (other[None, :] == self.foot_geoms[:, :, None]).any(axis=1)
        return (touch & floor & is_foot).any(axis=1)

    def _observe(self, data, cmd, prev_action, phase):
        quat = data.qpos[3:7]
        w, x, y, z = quat
        gravity = jp.array([
            -2.0 * (x * z - w * y),
            -2.0 * (y * z + w * x),
            -(1.0 - 2.0 * (x * x + y * y)),
        ])
        gyro = data.sensordata[self.gyro_adr:self.gyro_adr + 3]
        angle = 2.0 * jp.pi * phase
        return jp.concatenate([
            gyro * pi.ANG_VEL_SCALE,
            gravity,
            cmd,
            data.qpos[self.leg_qpos] - self.default_leg,
            data.qvel[self.leg_dof] * pi.DOF_VEL_SCALE,
            prev_action,
            jp.array([jp.sin(angle), jp.cos(angle)]),
        ]).astype(jp.float32)

    def _sample_command(self, rng):
        k1, k2, k3, k4 = jax.random.split(rng, 4)
        cmd = jp.array([
            jax.random.uniform(k1, minval=0.0, maxval=0.8),
            jax.random.uniform(k2, minval=-0.25, maxval=0.25),
            jax.random.uniform(k3, minval=-0.5, maxval=0.5),
        ])
        stand = jax.random.uniform(k4) < 0.1
        cmd = cmd.at[2].set(jp.where(jax.random.uniform(k4) < 0.5, 0.0, cmd[2]))
        return jp.where(stand, jp.zeros(3), cmd)

    def reset(self, rng):
        rng, k_cmd, k_phase, k_load, k_fric, k_push, k_q = jax.random.split(rng, 7)
        data = mjx.make_data(self.mjx_model)
        noise = jax.random.uniform(k_q, (12,), minval=-0.05, maxval=0.05)
        qpos = self.qpos0.at[self.leg_qpos].add(noise)
        data = data.replace(qpos=qpos, qvel=jp.zeros(self.mj_model.nv), ctrl=jp.zeros(self.mj_model.nu))

        load = jax.random.uniform(k_load, minval=0.0, maxval=5.0) if self.dr else 0.0
        friction = jax.random.uniform(k_fric, minval=0.4, maxval=1.2) if self.dr else self.nominal_friction
        pair_friction = self.mjx_model.pair_friction.at[self.foot_pair_ids, 0:2].set(friction)
        model = self.mjx_model.replace(pair_friction=pair_friction)
        data = mjx.forward(model, data)

        cmd = self._sample_command(k_cmd)
        phase = jax.random.uniform(k_phase)
        push_interval = jax.random.uniform(k_push, minval=3.0, maxval=5.0)

        info = {
            "rng": rng,
            "cmd": cmd,
            "phase": phase,
            "step": jp.zeros((), jp.int32),
            "last_action": jp.zeros(12),
            "last_last_action": jp.zeros(12),
            "feet_air_time": jp.zeros(2),
            "last_contact": jp.zeros(2, dtype=bool),
            "load": jp.asarray(load, dtype=jp.float32),
            "push_interval": push_interval,
            "model": model,
        }
        obs = self._observe(data, cmd, info["last_action"], phase)
        metrics = {k: jp.zeros(()) for k in REWARD_SCALES}
        metrics["vel_error"] = jp.zeros(())
        return State(data, obs, jp.zeros(()), jp.zeros(()), metrics, info)

    def step(self, state, action):
        info = state.info
        model = info["model"]
        data = state.pipeline_state
        action = jp.clip(action, -4.0, 4.0)

        leg_target = self.default_leg + pi.ACTION_SCALE * action
        ctrl = jp.zeros(self.mj_model.nu).at[self.leg_act].set(leg_target).at[self.upper_act].set(self.upper_target)

        rng, k_push_t, k_push_d, k_cmd = jax.random.split(info["rng"], 4)
        t = info["step"] * pi.CONTROL_DT
        do_push = self.dr & (info["push_interval"] <= pi.CONTROL_DT)
        kick = jax.random.uniform(k_push_d, (2,), minval=0.4, maxval=0.8)
        sign = jp.where(jax.random.uniform(k_push_t, (2,)) < 0.5, -1.0, 1.0)
        qvel = data.qvel.at[0:2].add(jp.where(do_push, kick * sign, 0.0))
        next_interval = jp.where(
            do_push, jax.random.uniform(k_push_t, minval=3.0, maxval=5.0), info["push_interval"] - pi.CONTROL_DT
        )

        load = info["load"]
        xfrc = jp.zeros((self.mj_model.nbody, 6))
        # Tote weight pulls down at the hands, about 0.3 m in front of the torso.
        xfrc = xfrc.at[self.torso, 2].set(-9.81 * load)
        xfrc = xfrc.at[self.torso, 4].set(9.81 * load * 0.3)

        def substep(d, _):
            d = d.replace(ctrl=ctrl, qfrc_applied=d.qfrc_applied * 0.0, xfrc_applied=xfrc)
            return mjx.step(model, d), None

        data = data.replace(qvel=qvel)
        data, _ = jax.lax.scan(substep, data, None, SUBSTEPS)

        phase = jp.mod(info["phase"] + pi.CONTROL_DT / pi.GAIT_PERIOD, 1.0)
        contact = self._feet_contact(data)
        contact_filt = contact | info["last_contact"]
        first_contact = (info["feet_air_time"] > 0.0) & contact_filt
        feet_air_time = info["feet_air_time"] + pi.CONTROL_DT

        cmd = info["cmd"]
        lin_vel = data.qvel[0:3]
        yaw = self._yaw(data.qpos[3:7])
        c, s = jp.cos(yaw), jp.sin(yaw)
        local_lin = jp.array([c * lin_vel[0] + s * lin_vel[1], -s * lin_vel[0] + c * lin_vel[1], lin_vel[2]])
        local_ang = self._local_ang_vel(data)

        gravity = self._gravity(data.qpos[3:7])
        height = data.qpos[2]
        fell = (height < MIN_BASE_HEIGHT) | (gravity[2] > -MAX_TILT_COS) | jp.isnan(data.qpos).any()
        step_count = info["step"] + 1
        timeout = step_count >= EPISODE_STEPS

        leg_phase = jp.stack([phase, jp.mod(phase + 0.5, 1.0)])
        stance = leg_phase < STANCE_RATIO
        moving = jp.linalg.norm(cmd) > 0.05
        gait = jp.where(stance == contact, 1.0, -0.5).mean()
        gait = jp.where(moving, gait, jp.all(contact).astype(jp.float32))

        # Reference swing profile: foot site rises to SWING_HEIGHT mid-swing and stays low in stance.
        swing_phase = jp.clip((leg_phase - STANCE_RATIO) / (1.0 - STANCE_RATIO), 0.0, 1.0)
        ref_height = jp.where(stance, 0.0, SWING_HEIGHT * jp.sin(jp.pi * swing_phase))
        foot_height = data.site_xpos[self.feet_sites, 2]
        height_err = jp.square(foot_height - FOOT_GROUND_Z - ref_height) * moving
        swing_count = jp.maximum(jp.sum(~stance), 1.0)
        stance_count = jp.maximum(jp.sum(stance), 1.0)
        # Gait rewards are scaled by achieved forward speed so marching in place earns little.
        forward_ratio = jp.clip(local_lin[0] / jp.maximum(cmd[0], 0.2), 0.0, 1.0)
        gait_gate = jp.where(cmd[0] > 0.1, forward_ratio, 1.0)
        gait = gait * jp.where(gait > 0.0, gait_gate, 1.0)
        swing_err = jp.sum(jp.where(stance, 0.0, jp.exp(-height_err / 0.0012))) / swing_count * moving * gait_gate
        stance_err = jp.sum(jp.where(stance, jp.exp(-height_err / 0.001), 0.0)) / stance_count * moving * gait_gate

        rewards = {
            "tracking_lin_vel": jp.exp(-jp.sum(jp.square(cmd[:2] - local_lin[:2])) / 0.18),
            "forward_progress": jp.where(cmd[0] > 0.1, jp.clip(local_lin[0], -0.5, 1.0), 0.0),
            "tracking_ang_vel": jp.exp(-jp.square(cmd[2] - local_ang[2]) / 0.25),
            "lin_vel_z": jp.square(lin_vel[2]),
            "ang_vel_xy": jp.sum(jp.square(local_ang[:2])),
            "orientation": jp.sum(jp.square(gravity[:2])),
            "base_height": jp.square(height - 0.75),
            "gait_contact": gait,
            "swing_clearance": swing_err,
            "stance_clearance": stance_err,
            "feet_air_time": jp.sum(jp.clip(feet_air_time - 0.15, 0.0, 0.35) * first_contact) * moving * gait_gate,
            "action_rate": jp.sum(jp.square(action - info["last_action"])),
            "action_acc": jp.sum(jp.square(action - 2.0 * info["last_action"] + info["last_last_action"])),
            "torques": jp.sum(jp.square(data.actuator_force)),
            "dof_vel": jp.sum(jp.square(data.qvel[self.leg_dof])),
            "joint_deviation": jp.sum(jp.abs(data.qpos[self.leg_qpos][1:3])) + jp.sum(jp.abs(data.qpos[self.leg_qpos][7:9])),
            "alive": 1.0,
            "termination": fell.astype(jp.float32),
            "lateral_vel": jp.square(local_lin[1] - cmd[1]),
            "heading": jp.minimum(jp.square(yaw), 1.0) * (jp.abs(cmd[2]) < 0.1),
            "yaw_rate": jp.minimum(jp.square(local_ang[2]), 1.0) * (jp.abs(cmd[2]) < 0.1),
            "stall": ((cmd[0] > 0.1) & (local_lin[0] < 0.25)).astype(jp.float32),
        }
        scaled = {k: v * REWARD_SCALES[k] for k, v in rewards.items()}
        reward = sum(scaled.values())
        reward = jp.clip(reward, -10.0, 10.0)

        resample = step_count % 250 == 0
        new_cmd = jp.where(resample, self._sample_command(k_cmd), cmd)

        info.update(
            rng=rng,
            cmd=new_cmd,
            phase=phase,
            step=step_count,
            last_last_action=info["last_action"],
            last_action=action,
            feet_air_time=feet_air_time * ~contact_filt,
            last_contact=contact,
            push_interval=next_interval,
        )
        obs = self._observe(data, new_cmd, action, phase)
        obs = jp.nan_to_num(obs)
        done = (fell | timeout).astype(jp.float32)
        metrics = dict(scaled)
        metrics["vel_error"] = jp.linalg.norm(cmd[:2] - local_lin[:2])
        return state.replace(pipeline_state=data, obs=obs, reward=reward, done=done, metrics=metrics, info=info)

    @staticmethod
    def _yaw(quat):
        w, x, y, z = quat
        return jp.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    @staticmethod
    def _gravity(quat):
        w, x, y, z = quat
        return jp.array([
            -2.0 * (x * z - w * y),
            -2.0 * (y * z + w * x),
            -(1.0 - 2.0 * (x * x + y * y)),
        ])

    def _local_ang_vel(self, data):
        return data.sensordata[self.gyro_adr:self.gyro_adr + 3]
