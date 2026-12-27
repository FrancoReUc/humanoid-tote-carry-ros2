from dataclasses import dataclass

import numpy as np

LEG_JOINTS = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
)

WAIST_JOINTS = (
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
)

LEFT_ARM_JOINTS = (
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
)

RIGHT_ARM_JOINTS = (
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

ARM_JOINTS = LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS
ALL_JOINTS = LEG_JOINTS + WAIST_JOINTS + ARM_JOINTS

NUM_ACTUATED_DOF = 29

# Palm center of the rubber hand, expressed in the wrist yaw link frame.
# Shifted 3 cm forward from the palm center along the hand axis so the wrist
# links stay clear of the tote handle bars in the carry posture.
GRASP_OFFSET = {
    "left": np.array([0.135, -0.005, 0.0]),
    "right": np.array([0.135, 0.005, 0.0]),
}

# Handle centers in the tote body frame.
HANDLE_OFFSET = {
    "left": np.array([0.0, 0.215, 0.075]),
    "right": np.array([0.0, -0.215, 0.075]),
}

DEFAULT_TOTE_POS = np.array([0.38, 0.0, 0.83])
TOTE_MASS_RANGE = (0.0, 5.0)
DEFAULT_TOTE_MASS = 3.0


@dataclass(frozen=True)
class JointGroup:
    names: tuple
    joint_ids: np.ndarray
    qpos_adr: np.ndarray
    dof_adr: np.ndarray
    actuator_ids: np.ndarray


def _group(model, names):
    import mujoco

    joint_ids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names])
    if np.any(joint_ids < 0):
        missing = [n for n, i in zip(names, joint_ids) if i < 0]
        raise ValueError(f"missing joints: {missing}")
    actuator_ids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in names])
    return JointGroup(
        names=tuple(names),
        joint_ids=joint_ids,
        qpos_adr=model.jnt_qposadr[joint_ids].copy(),
        dof_adr=model.jnt_dofadr[joint_ids].copy(),
        actuator_ids=actuator_ids,
    )


class RobotSpec:
    def __init__(self, model):
        self.model = model
        self.legs = _group(model, LEG_JOINTS)
        self.waist = _group(model, WAIST_JOINTS)
        self.left_arm = _group(model, LEFT_ARM_JOINTS)
        self.right_arm = _group(model, RIGHT_ARM_JOINTS)
        self.arms = _group(model, ARM_JOINTS)
        self.lower_body = _group(model, LEG_JOINTS)

        key = self._stand_key()
        self.stand_qpos = model.key_qpos[key].copy()
        self.stand_ctrl = model.key_ctrl[key].copy()

        # Position actuators store kp and kv. kv is negative in the bias term.
        self.kp = model.actuator_gainprm[:, 0].copy()
        self.kv = -model.actuator_biasprm[:, 2].copy()
        self.torque_limits = model.actuator_forcerange.copy()

    def _stand_key(self):
        import mujoco

        key = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "stand")
        if key < 0:
            raise ValueError("stand keyframe not found")
        return key

    def joint_qpos(self, qpos, group):
        return qpos[group.qpos_adr]
