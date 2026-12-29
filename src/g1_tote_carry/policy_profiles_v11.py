"""Policy selection including isaac_v11; other names behave as in policy_profiles."""

from dataclasses import dataclass
from pathlib import Path

from g1_tote_carry import policy_profiles
from g1_tote_carry import reference_gait_v11


@dataclass(frozen=True)
class PolicyProfileV11(policy_profiles.PolicyProfile):
    residual_scale: float = reference_gait_v11.RESIDUAL_SCALE


ISAAC_V11 = PolicyProfileV11(
    "isaac_v11", reference_gait_v11.GAIT_PERIOD, True, reference_gait_v11.DEFAULT_CYCLE_PATH
)


def profile_for(name):
    key = Path(str(name)).name
    if key.endswith(".onnx"):
        key = key[: -len(".onnx")]
    if key.startswith("g1_"):
        key = key[len("g1_"):]
    if key == ISAAC_V11.name or key.startswith(ISAAC_V11.name + "_"):
        return ISAAC_V11
    return policy_profiles.profile_for(name)


def leg_targets(action, phase, forward_speed, profile):
    if isinstance(profile, PolicyProfileV11):
        cycle = reference_gait_v11.load_cycle(profile.reference_path)
        return reference_gait_v11.residual_leg_targets(action, phase, forward_speed, cycle)
    return policy_profiles.leg_targets(action, phase, forward_speed, profile)
