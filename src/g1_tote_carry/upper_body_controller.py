import mujoco
import numpy as np

from g1_tote_carry import robot_spec as spec


def _rot_error(current, desired):
    """Orientation error as a rotation vector, both inputs are 3x3 rotation matrices."""
    rel = desired @ current.T
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rel.flatten())
    vel = np.zeros(3)
    mujoco.mju_quat2Vel(vel, quat, 1.0)
    return vel


class BimanualUpperBodyController:
    """Damped least-squares IK plus joint PD for the 14 arm joints.

    The tote is commanded to stay level in the world frame. Handle targets are
    computed from that level tote pose, so torso pitch or roll does not tilt
    the tote. Each arm solves position IK, with an optional orientation task
    that keeps the palm facing the handle.
    """

    def __init__(self, model, damping=0.02, max_step=0.15, orientation_weight=0.0):
        self.model = model
        self.spec = spec.RobotSpec(model)
        self.damping = damping
        self.max_step = max_step
        self.orientation_weight = orientation_weight
        self.grasp_bodies = {
            side: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_wrist_yaw_link")
            for side in ("left", "right")
        }

    def grasp_point(self, data, side):
        body = self.grasp_bodies[side]
        rot = data.xmat[body].reshape(3, 3)
        return data.xpos[body] + rot @ spec.GRASP_OFFSET[side]

    def handle_targets(self, tote_pos, tote_yaw=0.0):
        """World positions of both handles for a level tote at tote_pos."""
        c, s = np.cos(tote_yaw), np.sin(tote_yaw)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        return {side: np.asarray(tote_pos) + rot @ spec.HANDLE_OFFSET[side] for side in ("left", "right")}

    def _arm_ids(self, side):
        group = self.spec.left_arm if side == "left" else self.spec.right_arm
        return group

    def solve_arm(self, data, side, target, desired_rot=None, iterations=200, tolerance=1e-5):
        group = self._arm_ids(side)
        body = self.grasp_bodies[side]
        use_ori = desired_rot is not None and self.orientation_weight > 0.0
        for _ in range(iterations):
            mujoco.mj_kinematics(self.model, data)
            mujoco.mj_comPos(self.model, data)
            point = self.grasp_point(data, side)
            err_pos = np.asarray(target) - point
            jacp = np.zeros((3, self.model.nv))
            jacr = np.zeros((3, self.model.nv))
            mujoco.mj_jac(self.model, data, jacp, jacr, point, body)
            if use_ori:
                err_rot = _rot_error(data.xmat[body].reshape(3, 3), desired_rot)
                err = np.concatenate([err_pos, self.orientation_weight * err_rot])
                jac = np.vstack([jacp[:, group.dof_adr], self.orientation_weight * jacr[:, group.dof_adr]])
            else:
                err = err_pos
                jac = jacp[:, group.dof_adr]
            if np.linalg.norm(err_pos) < tolerance and (not use_ori or np.linalg.norm(err_rot) < 1e-3):
                break
            lhs = jac @ jac.T + (self.damping ** 2) * np.eye(jac.shape[0])
            dq = jac.T @ np.linalg.solve(lhs, err)
            dq = np.clip(dq, -self.max_step, self.max_step)
            q = data.qpos[group.qpos_adr] + dq
            limits = self.model.jnt_range[group.joint_ids]
            data.qpos[group.qpos_adr] = np.clip(q, limits[:, 0], limits[:, 1])
        mujoco.mj_kinematics(self.model, data)
        mujoco.mj_comPos(self.model, data)
        return float(np.linalg.norm(np.asarray(target) - self.grasp_point(data, side)))

    def solve_bimanual(self, data, tote_pos, tote_yaw=0.0):
        targets = self.handle_targets(tote_pos, tote_yaw)
        errors = {side: self.solve_arm(data, side, targets[side]) for side in ("left", "right")}
        q_des = data.qpos[self.spec.arms.qpos_adr].copy()
        return q_des, errors, targets

    def pd_torque(self, data, q_des, kp=None, kd=None):
        """Joint-space PD / impedance torque for the arm joints, clipped to torque limits."""
        group = self.spec.arms
        kp = self.spec.kp[group.actuator_ids] if kp is None else np.asarray(kp)
        kd = self.spec.kv[group.actuator_ids] if kd is None else np.asarray(kd)
        q = data.qpos[group.qpos_adr]
        qd = data.qvel[group.dof_adr]
        tau = kp * (np.asarray(q_des) - q) - kd * qd
        limits = self.spec.torque_limits[group.actuator_ids]
        return np.clip(tau, limits[:, 0], limits[:, 1])

    def apply_position_targets(self, data, q_des):
        data.ctrl[self.spec.arms.actuator_ids] = q_des

    def hand_errors(self, data, targets):
        return {side: float(np.linalg.norm(targets[side] - self.grasp_point(data, side))) for side in ("left", "right")}


def tote_tilt_deg(data, model):
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tote")
    rot = data.xmat[body].reshape(3, 3)
    # Angle between tote z axis and world z.
    cos_tilt = np.clip(rot[2, 2], -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_tilt)))


def set_tote_mass(model, mass):
    lo, hi = spec.TOTE_MASS_RANGE
    if not lo <= mass <= hi:
        raise ValueError(f"tote mass must be within [{lo}, {hi}] kg")
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tote")
    base = model.body_mass[body]
    model.body_mass[body] = mass
    if base > 0:
        model.body_inertia[body] *= mass / base
    mujoco.mj_setConst(model, mujoco.MjData(model))
