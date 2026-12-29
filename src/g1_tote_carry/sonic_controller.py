"""Pretrained NVIDIA SONIC whole-body controller with its kinematic planner for the G1.

Three ONNX models are run on the CPU:
  planner_sonic.onnx  velocity command -> 30 Hz reference motion (root pose and joints)
  model_encoder.onnx  50 Hz reference motion window -> 64 token values
  model_decoder.onnx  tokens and robot history -> 29 joint actions

The conventions follow the official deploy code (g1_deploy_onnx_ref.cpp,
localmotion_kplanner.hpp, policy_parameters.hpp). Joint vectors are in MuJoCo
order unless a name says IsaacLab. Quaternions are w, x, y, z.

Differences from the official deploy code:
  - The planner runs synchronously inside step().
  - The first planner context repeats the measured qpos, so the planner frame
    starts at the world frame of the robot.
  - The history buffers are filled with the first measured sample on the first step.
  - Command changes below a threshold do not trigger a new plan (see
    SonicController._needs_replan), because the commands here change every step.

Velocity command mapping (SonicController.set_command):
  - not moving, or vx and wz both about zero: planner idle mode.
  - otherwise walk mode with target speed vx (mode default if vx <= 0).
  - desired facing = current heading + clip(wz * HEADING_LOOKAHEAD_S, +-MAX_YAW_CORRECTION).
  - movement direction = desired facing, or its opposite if vx < 0 (backward);
    the current heading if vx is about zero.
    Note that the walk mode then still walks at its default speed while turning.
"""

from collections import deque
from pathlib import Path

import numpy as np

NUM_JOINTS = 29
QPOS_DIM = 7 + NUM_JOINTS
CONTROL_DT = 0.02
CONTROL_HZ = 50.0
PLANNER_HZ = 30.0

ISAACLAB_TO_MUJOCO = np.array([
    0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18, 2, 5, 8, 11, 15, 19, 21, 23, 25, 27, 12, 16, 20, 22, 24, 26, 28,
])
MUJOCO_TO_ISAACLAB = np.array([
    0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11, 17, 24, 18, 25, 19, 26, 20, 27, 21, 28,
])
DEFAULT_ANGLES = np.array([
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
    -0.312, 0.0, 0.0, 0.669, -0.363, 0.0,
    0.0, 0.0, 0.0,
    0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
    0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0,
])

# Motor constants and gain formulas of policy_parameters.hpp.
ARMATURE = {"5020": 0.003609725, "7520_14": 0.010177520, "7520_22": 0.025101925, "4010": 0.00425}
EFFORT_LIMIT = {"5020": 25.0, "7520_14": 88.0, "7520_22": 139.0, "4010": 5.0}
NATURAL_FREQ = 10.0 * 2.0 * np.pi
DAMPING_RATIO = 2.0
STIFFNESS = {k: a * NATURAL_FREQ ** 2 for k, a in ARMATURE.items()}
DAMPING = {k: 2.0 * DAMPING_RATIO * a * NATURAL_FREQ for k, a in ARMATURE.items()}

_LEG_MOTORS = ("7520_22", "7520_22", "7520_14", "7520_22", "5020", "5020")
_ARM_MOTORS = ("5020", "5020", "5020", "5020", "5020", "4010", "4010")
MOTORS = _LEG_MOTORS * 2 + ("7520_14", "5020", "5020") + _ARM_MOTORS * 2
# Ankles and waist roll/pitch are driven by two motors each.
_GAIN_FACTOR = np.ones(NUM_JOINTS)
_GAIN_FACTOR[[4, 5, 10, 11, 13, 14]] = 2.0

ACTION_SCALE = np.array([0.25 * EFFORT_LIMIT[m] / STIFFNESS[m] for m in MOTORS])
KP = _GAIN_FACTOR * np.array([STIFFNESS[m] for m in MOTORS])
KD = _GAIN_FACTOR * np.array([DAMPING[m] for m in MOTORS])

TOKEN_DIM = 64
HISTORY_FRAMES = 10
FUTURE_FRAMES = 10
FUTURE_STEP = 5
# Encoder observations in the order of observation_config.yaml.
ENCODER_LAYOUT = (
    ("encoder_mode_4", 4),
    ("motion_joint_positions_10frame_step5", 290),
    ("motion_joint_velocities_10frame_step5", 290),
    ("motion_root_z_position_10frame_step5", 10),
    ("motion_root_z_position", 1),
    ("motion_anchor_orientation", 6),
    ("motion_anchor_orientation_10frame_step5", 60),
    ("motion_joint_positions_lowerbody_10frame_step5", 120),
    ("motion_joint_velocities_lowerbody_10frame_step5", 120),
    ("vr_3point_local_target", 9),
    ("vr_3point_local_orn_target", 12),
    ("smpl_joints_10frame_step1", 720),
    ("smpl_anchor_orientation_10frame_step1", 60),
    ("motion_joint_positions_wrists_10frame_step1", 60),
)
ENCODER_DIM = sum(size for _, size in ENCODER_LAYOUT)
G1_ENCODER_MODE = 0
# Decoder history observations after the token, in the order of observation_config.yaml.
HISTORY_LAYOUT = (("base_ang_vel", 3), ("body_q", 29), ("body_dq", 29), ("last_action", 29), ("gravity", 3))
DECODER_DIM = TOKEN_DIM + HISTORY_FRAMES * sum(size for _, size in HISTORY_LAYOUT)

MODE_IDLE = 0
MODE_SLOW_WALK = 1
MODE_WALK = 2
RANDOM_SEED = 1234
ALLOWED_TOKENS = (1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0)

CONTEXT_FRAMES = 4
CONTEXT_OFFSET = 2          # 50 Hz frames ahead of the current frame
BLEND_FRAMES = 8
REPLAN_INTERVAL_S = 1.0
MIN_REPLAN_S = 0.1          # the official planner thread period
SPEED_THRESHOLD = 0.1       # m/s
FACING_THRESHOLD = 0.2      # rad
HEADING_LOOKAHEAD_S = 1.0
MAX_YAW_CORRECTION = 1.0    # rad
ZERO_COMMAND = 1e-3


def quat_conjugate(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def quat_to_matrix(q):
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def quat_slerp(q0, q1, t):
    q0 = np.asarray(q0, dtype=np.float64) / np.linalg.norm(q0)
    q1 = np.asarray(q1, dtype=np.float64) / np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + t * (q1 - q0)
    else:
        angle = np.arccos(dot)
        q = (np.sin((1.0 - t) * angle) * q0 + np.sin(t * angle) * q1) / np.sin(angle)
    return q / np.linalg.norm(q)


def yaw_of(q):
    w, x, y, z = q
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def heading_quat(q):
    half = 0.5 * yaw_of(q)
    return np.array([np.cos(half), 0.0, 0.0, np.sin(half)])


def heading_offset(robot_quat, reference_quat):
    """Yaw rotation that takes the reference heading onto the robot heading."""
    return quat_mul(heading_quat(robot_quat), quat_conjugate(heading_quat(reference_quat)))


def anchor_orientation(base_quat, delta_heading, reference_quat):
    """First two columns of the robot-to-reference rotation matrix, row by row."""
    relative = quat_mul(quat_conjugate(base_quat), quat_mul(delta_heading, reference_quat))
    return quat_to_matrix(relative)[:, :2].reshape(6)


def gravity_direction(base_quat):
    return quat_to_matrix(base_quat).T @ np.array([0.0, 0.0, -1.0])


def mujoco_to_isaaclab_order(values):
    return np.asarray(values)[..., MUJOCO_TO_ISAACLAB]


def isaaclab_to_mujoco_order(values):
    return np.asarray(values)[..., ISAACLAB_TO_MUJOCO]


def action_to_targets(action_isaaclab):
    return DEFAULT_ANGLES + isaaclab_to_mujoco_order(action_isaaclab) * ACTION_SCALE


def encoder_observation(joint_pos, joint_vel, anchors):
    """g1 mode input: joint_pos and joint_vel (10, 29) in IsaacLab order, anchors (10, 6)."""
    parts = {
        "encoder_mode_4": np.array([G1_ENCODER_MODE, 0, 0, 0]),
        "motion_joint_positions_10frame_step5": joint_pos,
        "motion_joint_velocities_10frame_step5": joint_vel,
        "motion_anchor_orientation_10frame_step5": anchors,
    }
    obs = np.concatenate([
        np.ravel(parts[name]) if name in parts else np.zeros(size) for name, size in ENCODER_LAYOUT
    ]).astype(np.float32)
    if obs.shape != (ENCODER_DIM,):
        raise ValueError(f"encoder observation has shape {obs.shape}, expected ({ENCODER_DIM},)")
    return obs


def decoder_observation(token, history):
    """history: name -> sequence of HISTORY_FRAMES samples, oldest first."""
    obs = np.concatenate(
        [np.ravel(token)] + [np.ravel(np.array(history[name])) for name, _ in HISTORY_LAYOUT]
    ).astype(np.float32)
    if obs.shape != (DECODER_DIM,):
        raise ValueError(f"decoder observation has shape {obs.shape}, expected ({DECODER_DIM},)")
    return obs


def sample_qpos(qpos, position):
    """Interpolate a (T, 36) qpos sequence at a fractional frame index, clamped to its ends."""
    position = float(np.clip(position, 0.0, len(qpos) - 1))
    f0 = int(position)
    f1 = min(f0 + 1, len(qpos) - 1)
    w = position - f0
    out = (1.0 - w) * qpos[f0] + w * qpos[f1]
    out[3:7] = quat_slerp(qpos[f0, 3:7], qpos[f1, 3:7], w)
    return out


def joint_velocities(qpos):
    """Finite-difference joint velocities of a 50 Hz qpos sequence; the last frame is repeated."""
    if len(qpos) < 2:
        return np.zeros((len(qpos), NUM_JOINTS))
    vel = np.diff(qpos[:, 7:], axis=0) * CONTROL_HZ
    return np.vstack([vel, vel[-1:]])


def resample_to_50hz(qpos_30hz):
    """Return (qpos, joint_vel) at 50 Hz from a 30 Hz (T, 36) sequence."""
    qpos_30hz = np.asarray(qpos_30hz, dtype=np.float64)
    frames = int(len(qpos_30hz) * CONTROL_HZ // PLANNER_HZ)
    qpos = np.array([sample_qpos(qpos_30hz, i * PLANNER_HZ / CONTROL_HZ) for i in range(frames)])
    return qpos, joint_velocities(qpos)


def blend_motions(old, new, current_frame, generated_frame):
    """Cross-fade from the playing motion to a new one that starts at generated_frame.

    old and new are (qpos, joint_vel). The result starts at current_frame of the old
    motion. Returns None if the new motion is already over.
    """
    length = generated_frame - current_frame + len(new[0])
    if length <= 0:
        return None
    start = max(0, generated_frame - current_frame)
    qpos = np.empty((length, QPOS_DIM))
    vel = np.empty((length, NUM_JOINTS))
    for f in range(length):
        i_old = int(np.clip(f + current_frame, 0, len(old[0]) - 1))
        i_new = int(np.clip(f + current_frame - generated_frame, 0, len(new[0]) - 1))
        w = float(np.clip((f - start) / BLEND_FRAMES, 0.0, 1.0))
        qpos[f] = (1.0 - w) * old[0][i_old] + w * new[0][i_new]
        qpos[f, 3:7] = quat_slerp(old[0][i_old, 3:7], new[0][i_new, 3:7], w)
        vel[f] = (1.0 - w) * old[1][i_old] + w * new[1][i_new]
    return qpos, vel


class SonicController:
    def __init__(self, model_dir):
        import onnxruntime as ort

        model_dir = Path(model_dir)

        def load(name):
            return ort.InferenceSession(str(model_dir / name), providers=["CPUExecutionProvider"])

        self.planner = load("planner_sonic.onnx")
        self.encoder = load("model_encoder.onnx")
        self.decoder = load("model_decoder.onnx")
        # 14 arm joint angles that replace the planned arms in the encoder
        # reference, like has_upper_body_data_ in the official deploy code.
        self.arm_reference = None
        self._clear()

    def _clear(self):
        self.command = (0.0, 0.0, False)
        self.motion = None          # (qpos (T, 36), joint_vel (T, 29)) at 50 Hz
        self.frame = 0
        self.history = {name: deque(maxlen=HISTORY_FRAMES) for name, _ in HISTORY_LAYOUT}
        self.last_action = np.zeros(NUM_JOINTS)
        self.delta_heading = None
        self.planned = None         # (mode, speed, facing yaw) of the last plan
        self.planned_backward = False
        self.since_plan = 0.0
        self.plan_count = 0

    def reset(self, qpos36):
        self._clear()
        self.initial_quat = np.array(qpos36[3:7], dtype=np.float64)

    def set_command(self, vx, wz, moving: bool):
        self.command = (float(vx), float(wz), bool(moving))

    def _desired_plan(self, base_quat):
        """(mode, target speed, facing yaw, movement yaw or None) in the planner frame."""
        vx, wz, moving = self.command
        offset = 0.0 if self.delta_heading is None else yaw_of(self.delta_heading)
        heading = yaw_of(base_quat) - offset
        if not moving or (abs(vx) < ZERO_COMMAND and abs(wz) < ZERO_COMMAND):
            return MODE_IDLE, -1.0, heading, None
        facing = heading + float(np.clip(wz * HEADING_LOOKAHEAD_S, -MAX_YAW_CORRECTION, MAX_YAW_CORRECTION))
        if vx <= -ZERO_COMMAND:
            return MODE_WALK, -vx, facing, facing + np.pi   # walk backward, still facing ahead
        speed = vx if vx > 0.0 else -1.0
        return MODE_WALK, speed, facing, facing if abs(vx) >= ZERO_COMMAND else heading

    def _needs_replan(self, mode, speed, facing):
        if self.motion is None or mode != self.planned[0]:
            return True
        if mode == MODE_IDLE or self.since_plan < MIN_REPLAN_S - 1e-9:
            return False
        turn = np.angle(np.exp(1j * (facing - self.planned[2])))
        return (self.since_plan >= REPLAN_INTERVAL_S - 1e-9
                or abs(speed - self.planned[1]) > SPEED_THRESHOLD
                or abs(turn) > FACING_THRESHOLD)

    def _context(self, qpos36):
        if self.motion is None:
            return np.tile(qpos36, (CONTEXT_FRAMES, 1))
        start = self.frame + CONTEXT_OFFSET
        return np.array([
            sample_qpos(self.motion[0], start + n * CONTROL_HZ / PLANNER_HZ) for n in range(CONTEXT_FRAMES)
        ])

    def _replan(self, qpos36, mode, speed, facing, movement):
        def direction(yaw):
            if yaw is None:
                return np.zeros((1, 3), np.float32)
            return np.array([[np.cos(yaw), np.sin(yaw), 0.0]], np.float32)

        qpos, frames = self.planner.run(["mujoco_qpos", "num_pred_frames"], {
            "context_mujoco_qpos": self._context(qpos36)[None].astype(np.float32),
            "target_vel": np.array([speed], np.float32),
            "mode": np.array([mode], np.int64),
            "movement_direction": direction(movement),
            "facing_direction": direction(facing),
            "random_seed": np.array([RANDOM_SEED], np.int64),
            "has_specific_target": np.zeros((1, 1), np.int64),
            "specific_target_positions": np.zeros((1, 4, 3), np.float32),
            "specific_target_headings": np.zeros((1, 4), np.float32),
            "allowed_pred_num_tokens": np.array([ALLOWED_TOKENS], np.int64),
            "height": np.array([-1.0], np.float32),
        })
        count = int(np.ravel(frames)[0])
        generated = qpos[0, :count]
        if count < 2 or not np.isfinite(generated).all():
            raise RuntimeError(f"planner returned an invalid motion of {count} frames")
        new = resample_to_50hz(generated)
        if self.motion is None:
            self.motion, self.frame = new, 0
        else:
            blended = blend_motions(self.motion, new, self.frame, self.frame + CONTEXT_OFFSET)
            if blended is not None:
                self.motion, self.frame = blended, 0
        self.planned = (mode, speed, facing)
        self.since_plan = 0.0
        self.plan_count += 1

    def _record(self, qpos36, joint_vel, base_ang_vel, base_quat):
        sample = {
            "base_ang_vel": np.array(base_ang_vel, dtype=np.float64),
            "body_q": mujoco_to_isaaclab_order(qpos36[7:] - DEFAULT_ANGLES),
            "body_dq": mujoco_to_isaaclab_order(joint_vel),
            "last_action": self.last_action.copy(),
            "gravity": gravity_direction(base_quat),
        }
        for name, buffer in self.history.items():
            buffer.append(sample[name])
            while len(buffer) < HISTORY_FRAMES:
                buffer.append(sample[name])

    def step(self, qpos36, joint_vel_mujoco29, base_ang_vel, base_quat):
        """One 50 Hz control step; returns joint position targets in MuJoCo order."""
        qpos36 = np.array(qpos36, dtype=np.float64)
        base_quat = np.array(base_quat, dtype=np.float64)
        self._record(qpos36, np.asarray(joint_vel_mujoco29), base_ang_vel, base_quat)
        mode, speed, facing, movement = self._desired_plan(base_quat)
        backward = self.command[0] <= -ZERO_COMMAND and mode == MODE_WALK
        if backward != self.planned_backward or self._needs_replan(mode, speed, facing):
            self._replan(qpos36, mode, speed, facing, movement)
            self.planned_backward = backward
        qpos, vel = self.motion
        if self.delta_heading is None:
            self.delta_heading = heading_offset(self.initial_quat, qpos[0, 3:7])
        frames = np.minimum(self.frame + FUTURE_STEP * np.arange(FUTURE_FRAMES), len(qpos) - 1)
        joint_pos, joint_vel = qpos[frames, 7:].copy(), vel[frames].copy()
        if self.arm_reference is not None:
            joint_pos[:, 15:] = self.arm_reference
            joint_vel[:, 15:] = 0.0
        obs = encoder_observation(
            mujoco_to_isaaclab_order(joint_pos),
            mujoco_to_isaaclab_order(joint_vel),
            np.array([anchor_orientation(base_quat, self.delta_heading, qpos[f, 3:7]) for f in frames]),
        )
        token = self.encoder.run(None, {"obs_dict": obs[None]})[0][0]
        obs = decoder_observation(token, self.history)
        action = self.decoder.run(None, {"obs_dict": obs[None]})[0][0].astype(np.float64)
        self.last_action = action
        self.frame = min(self.frame + 1, len(qpos) - 1)
        self.since_plan += CONTROL_DT
        return action_to_targets(action)
