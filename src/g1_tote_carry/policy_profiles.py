"""Per-policy gait clock and action mapping.

The 47-dim observation and 12-dim action layout in policy_interface is shared by
all policies. Profiles only describe how the phase clock advances and how an
action becomes leg position targets.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from g1_tote_carry import policy_interface as pi
from g1_tote_carry import reference_gait

DEFAULT_POLICY_NAMES = ("mjx_dr", "mjx_no_dr", "isaac_v6", "isaac_sim2sim", "isaac_v8")

# ONNX file stems that differ from the policy name after removing the "g1_" prefix.
_FILE_ALIASES = {"isaac_v6_sim2sim": "isaac_v6"}


@dataclass(frozen=True)
class PolicyProfile:
    name: str
    gait_period: float
    residual: bool
    reference_path: Path = None

    @property
    def action_offset(self):
        """Fixed action offset, or None when the offset follows the walk reference."""
        return None if self.residual else pi.DEFAULT_LEG_POS


ISAAC_V10 = PolicyProfile("isaac_v10", 1.04, True, reference_gait.DEFAULT_CYCLE_PATH)


def profile_for(name):
    """Profile for a policy name or an ONNX file name or path.

    Unknown names raise, so a residual policy is never run with the wrong mapping.
    """
    key = Path(str(name)).name
    if key.endswith(".onnx"):
        key = key[: -len(".onnx")]
    if key.startswith("g1_"):
        key = key[len("g1_"):]
    key = _FILE_ALIASES.get(key, key)
    if key == ISAAC_V10.name or key.startswith(ISAAC_V10.name + "_"):
        return ISAAC_V10
    if key in DEFAULT_POLICY_NAMES:
        return PolicyProfile(key, pi.GAIT_PERIOD, False)
    raise KeyError(f"no policy profile for {name!r}")


def leg_targets(action, phase, forward_speed, profile):
    if profile.residual:
        cycle = reference_gait.load_cycle(profile.reference_path)
        return reference_gait.residual_leg_targets(action, phase, forward_speed, cycle)
    return profile.action_offset + pi.ACTION_SCALE * np.asarray(action, dtype=np.float32)
