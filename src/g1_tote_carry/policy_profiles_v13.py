"""Policy selection including isaac_v13; other names behave as in policy_profiles_v11."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from g1_tote_carry import policy_profiles
from g1_tote_carry import policy_profiles_v11
from g1_tote_carry import reference_gait_v11
from g1_tote_carry import residual_scale_v13


@dataclass(frozen=True)
class PolicyProfileV13(policy_profiles.PolicyProfile):
    """v11 reference gait with command-dependent residual scales."""


ISAAC_V13 = PolicyProfileV13(
    "isaac_v13", reference_gait_v11.GAIT_PERIOD, True, reference_gait_v11.DEFAULT_CYCLE_PATH
)


def profile_for(name):
    key = Path(str(name)).name
    if key.endswith(".onnx"):
        key = key[: -len(".onnx")]
    if key.startswith("g1_"):
        key = key[len("g1_"):]
    if key == ISAAC_V13.name or key.startswith(ISAAC_V13.name + "_"):
        return ISAAC_V13
    return policy_profiles_v11.profile_for(name)


def leg_targets(action, phase, forward_speed, profile, yaw_rate=None):
    """yaw_rate is the commanded wz. It is required for v13 and ignored by older profiles."""
    if not isinstance(profile, PolicyProfileV13):
        return policy_profiles_v11.leg_targets(action, phase, forward_speed, profile)
    if yaw_rate is None:
        raise ValueError("the isaac_v13 profile needs the commanded yaw rate")
    cycle = reference_gait_v11.load_cycle(profile.reference_path)
    reference = reference_gait_v11.reference_leg_pos(phase, forward_speed, cycle)
    scale = residual_scale_v13.residual_scale(forward_speed, yaw_rate)
    return reference + scale * np.asarray(action, dtype=np.float32)
