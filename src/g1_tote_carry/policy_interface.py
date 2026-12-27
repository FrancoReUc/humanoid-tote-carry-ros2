"""Shared 50 Hz proprioceptive interface for G1 lower-body locomotion policies.

Both the MJX policies (Phase 2A) and the Isaac Lab policies (Phase 2B) use this
observation and action layout, so any exported ONNX policy is drop-in
interchangeable.

Observation (47, float32):
  base_ang_vel (3, pelvis frame) | projected_gravity (3, pelvis frame) |
  vel_cmd [vx, vy, wz] (3) | leg_dof_pos - default_leg_pos (12) |
  leg_dof_vel (12) | prev_action (12) | gait_phase [sin, cos] (2)
Action (12, float32):
  leg joint position offsets, target = default_leg_pos + action_scale * action
"""

from pathlib import Path

import numpy as np

OBS_DIM = 47
ACTION_DIM = 12
CONTROL_DT = 0.02
ACTION_SCALE = 0.45
GAIT_PERIOD = 0.8
ANG_VEL_SCALE = 0.25
DOF_VEL_SCALE = 0.05

# Knees-bent standing pose used as the action offset origin.
DEFAULT_LEG_POS = np.array(
    [-0.312, 0.0, 0.0, 0.669, -0.363, 0.0, -0.312, 0.0, 0.0, 0.669, -0.363, 0.0],
    dtype=np.float32,
)

# Tote-carrying arm posture (IK solution for the default tote pose).
CARRY_ARM_POS = np.array(
    [-0.272, 0.4622, -0.0818, 0.4374, -0.532, -0.2003, -0.2102,
     -0.272, -0.4622, 0.0818, 0.4374, 0.532, -0.2003, 0.2102],
    dtype=np.float32,
)
CARRY_WAIST_POS = np.zeros(3, dtype=np.float32)

OBS_LAYOUT = (
    ("base_ang_vel", 3),
    ("projected_gravity", 3),
    ("vel_cmd", 3),
    ("leg_dof_pos", 12),
    ("leg_dof_vel", 12),
    ("prev_action", 12),
    ("gait_phase", 2),
)


def projected_gravity(quat):
    """Gravity direction [0, 0, -1] expressed in the body frame of quat (w, x, y, z)."""
    w, x, y, z = np.asarray(quat, dtype=np.float64)
    return np.array(
        [
            -2.0 * (x * z - w * y),
            -2.0 * (y * z + w * x),
            -(1.0 - 2.0 * (x * x + y * y)),
        ],
        dtype=np.float32,
    )


def gait_phase_features(phase):
    angle = 2.0 * np.pi * np.asarray(phase)
    return np.stack([np.sin(angle), np.cos(angle)], axis=-1).astype(np.float32)


def build_observation(base_ang_vel, base_quat, vel_cmd, leg_pos, leg_vel, prev_action, phase):
    obs = np.concatenate(
        [
            np.asarray(base_ang_vel, dtype=np.float32) * ANG_VEL_SCALE,
            projected_gravity(base_quat),
            np.asarray(vel_cmd, dtype=np.float32),
            np.asarray(leg_pos, dtype=np.float32) - DEFAULT_LEG_POS,
            np.asarray(leg_vel, dtype=np.float32) * DOF_VEL_SCALE,
            np.asarray(prev_action, dtype=np.float32),
            gait_phase_features(phase),
        ]
    ).astype(np.float32)
    if obs.shape != (OBS_DIM,):
        raise ValueError(f"observation has shape {obs.shape}, expected ({OBS_DIM},)")
    return obs


def action_to_leg_targets(action):
    return DEFAULT_LEG_POS + ACTION_SCALE * np.asarray(action, dtype=np.float32)


class OnnxLocomotionPolicy:
    """Runs an exported locomotion policy with onnxruntime on CPU."""

    def __init__(self, path):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(Path(path)), options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def __call__(self, obs):
        obs = np.asarray(obs, dtype=np.float32).reshape(1, OBS_DIM)
        action = self.session.run([self.output_name], {self.input_name: obs})[0]
        return np.asarray(action, dtype=np.float32).reshape(ACTION_DIM)
