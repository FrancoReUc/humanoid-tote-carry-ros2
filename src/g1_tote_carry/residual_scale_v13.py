"""Command-dependent residual scales of the isaac_v13 policy.

    leg_target = reference(phase, forward_command) + scale(command) * action

Straight walking and standing use the v11 scale on all 12 joints. While turning
and walking forward, hip roll and hip yaw of both legs ramp up to TURN_SCALE:

    blend = clip((|wz| - TURN_DEADBAND) / (TURN_FULL - TURN_DEADBAND), 0, 1)
    blend = 0 if vx < MIN_FORWARD_SPEED

Training and evaluation both use this module. It has no package imports, so that
Isaac Lab can load it by file path.
"""

import numpy as np

BASE_SCALE = 0.15
TURN_SCALE = 0.30
TURN_DEADBAND = 0.1        # rad/s; small heading corrections keep the straight gait
TURN_FULL = 0.4            # rad/s
MIN_FORWARD_SPEED = 0.05   # below this the reference is the standing pose
# left hip roll, left hip yaw, right hip roll, right hip yaw
TURN_JOINTS = (1, 2, 7, 8)
ACTION_DIM = 12


def turn_blend(forward_speed, yaw_rate):
    blend = np.clip((np.abs(yaw_rate) - TURN_DEADBAND) / (TURN_FULL - TURN_DEADBAND), 0.0, 1.0)
    return np.where(np.asarray(forward_speed) >= MIN_FORWARD_SPEED, blend, 0.0)


def residual_scale(forward_speed, yaw_rate):
    """Scales of shape (..., 12) for scalar or array commands."""
    blend = turn_blend(forward_speed, yaw_rate)
    scale = np.full(np.shape(blend) + (ACTION_DIM,), BASE_SCALE, dtype=np.float64)
    scale[..., list(TURN_JOINTS)] += (TURN_SCALE - BASE_SCALE) * np.expand_dims(blend, -1)
    return scale.astype(np.float32)


def torch_turn_blend(forward_speed, yaw_rate):
    """Batched version of turn_blend; both arguments have shape (n,)."""
    blend = ((yaw_rate.abs() - TURN_DEADBAND) / (TURN_FULL - TURN_DEADBAND)).clamp(0.0, 1.0)
    return blend * (forward_speed >= MIN_FORWARD_SPEED)


def torch_residual_scale(forward_speed, yaw_rate):
    """Batched version of residual_scale, shape (n, 12)."""
    blend = torch_turn_blend(forward_speed, yaw_rate)
    scale = blend.new_full((blend.shape[0], ACTION_DIM), BASE_SCALE)
    scale[:, list(TURN_JOINTS)] += (TURN_SCALE - BASE_SCALE) * blend.unsqueeze(-1)
    return scale
