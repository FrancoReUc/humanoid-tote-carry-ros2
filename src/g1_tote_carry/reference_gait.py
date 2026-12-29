"""Speed-adapted walking reference for the 12 leg joints.

The reference blends from the standing pose toward one recorded walking cycle:

    gain = clip(forward_speed / 0.6, 0, 1) * 0.75
    reference = stand + gain * (cycle(phase) - stand)

phase is the normalized gait phase used by the observation. A residual policy
commands leg_target = reference + ACTION_SCALE * action.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

try:
    from g1_tote_carry import policy_interface as pi
except ImportError:
    # Isaac Lab loads these modules by file path, without the package installed.
    import importlib.util

    _spec = importlib.util.spec_from_file_location(
        "policy_interface", Path(__file__).resolve().with_name("policy_interface.py")
    )
    pi = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(pi)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CYCLE_PATH = ROOT / "outputs" / "reference_walk" / "g1_walk_cycle.npz"
FULL_GAIN_SPEED = 0.6
MAX_GAIN = 0.75


@dataclass(frozen=True)
class WalkCycle:
    leg_pos: np.ndarray
    stand_pos: np.ndarray
    period_s: float
    reference_speed_mps: float


@lru_cache(maxsize=None)
def _load(path):
    with np.load(path) as data:
        leg_pos = np.array(data["leg_pos"], dtype=np.float32)
        stand_pos = np.array(data["stand_pos"], dtype=np.float32)
        period_s = float(data["period_s"])
        speed = float(data["reference_speed_mps"])
    if leg_pos.ndim != 2 or leg_pos.shape[1] != 12 or stand_pos.shape != (12,):
        raise ValueError(f"bad walk cycle in {path}: leg_pos {leg_pos.shape}, stand_pos {stand_pos.shape}")
    leg_pos.setflags(write=False)
    stand_pos.setflags(write=False)
    return WalkCycle(leg_pos, stand_pos, period_s, speed)


def load_cycle(path=None):
    path = Path(path) if path is not None else DEFAULT_CYCLE_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"walk cycle file not found: {path}. "
            "Create it with: python3 scripts/extract_walk_reference.py"
        )
    return _load(str(path.resolve()))


def speed_gain(forward_speed):
    return np.clip(np.asarray(forward_speed, dtype=np.float64) / FULL_GAIN_SPEED, 0.0, 1.0) * MAX_GAIN


def reference_leg_pos(phase, forward_speed, cycle=None):
    """Leg reference of shape (..., 12) for scalar or array phase and speed."""
    cycle = cycle if cycle is not None else load_cycle()
    n = len(cycle.leg_pos)
    pos = np.mod(np.asarray(phase, dtype=np.float64), 1.0) * n
    base = np.floor(pos)
    weight = (pos - base)[..., None]
    i0 = base.astype(np.int64) % n
    i1 = (i0 + 1) % n
    pose = cycle.leg_pos[i0] * (1.0 - weight) + cycle.leg_pos[i1] * weight
    gain = speed_gain(forward_speed)[..., None]
    return (cycle.stand_pos + gain * (pose - cycle.stand_pos)).astype(np.float32)


def residual_leg_targets(action, phase, forward_speed, cycle=None):
    return reference_leg_pos(phase, forward_speed, cycle) + pi.ACTION_SCALE * np.asarray(action, dtype=np.float32)


def torch_reference_leg_pos(phase, forward_speed, leg_pos, stand_pos):
    """Batched torch version of reference_leg_pos.

    phase and forward_speed have shape (n,), leg_pos (samples, 12), stand_pos (12,).
    """
    import torch

    n = leg_pos.shape[0]
    pos = torch.remainder(phase, 1.0) * n
    base = torch.floor(pos)
    weight = (pos - base).unsqueeze(-1)
    i0 = base.long() % n
    i1 = (i0 + 1) % n
    pose = leg_pos[i0] * (1.0 - weight) + leg_pos[i1] * weight
    gain = (forward_speed / FULL_GAIN_SPEED).clamp(0.0, 1.0).unsqueeze(-1) * MAX_GAIN
    return stand_pos + gain * (pose - stand_pos)
