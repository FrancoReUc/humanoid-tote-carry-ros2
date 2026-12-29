"""Full-amplitude walking reference for the isaac_v11 residual policy.

    reference = stand                  if forward_speed < 0.05
    reference = cycle(phase), gain 1.0 otherwise
    leg_target = reference + RESIDUAL_SCALE * action

The same module holds the gait schedule measured on the source motion, so that
the contact and clearance rewards use the timing of the reference.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np

try:
    from g1_tote_carry import reference_gait
except ImportError:
    # Isaac Lab loads these modules by file path, without the package installed.
    import importlib.util

    _spec = importlib.util.spec_from_file_location(
        "reference_gait", Path(__file__).resolve().with_name("reference_gait.py")
    )
    reference_gait = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(reference_gait)

DEFAULT_CYCLE_PATH = reference_gait.DEFAULT_CYCLE_PATH
DEFAULT_MOTION_PATH = DEFAULT_CYCLE_PATH.with_name("g1_walk.npz")
load_cycle = reference_gait.load_cycle

GAIT_PERIOD = 1.04
REFERENCE_SPEED = 1.0
RESIDUAL_SCALE = 0.15
WALK_GAIN = 1.0
STAND_SPEED = 0.05

# Stance schedule of the source motion (foot planted): left from phase 0.75 to
# 0.25, right from 0.25 to 0.75. With schedule_phase = phase + offset, the left
# foot is in stance while schedule_phase mod 1 < STANCE_RATIO and the right foot
# half a period later.
STANCE_RATIO = 0.52
CONTACT_PHASE_OFFSET = 0.25

# Pelvis pitch of the source motion, positive is forward lean.
PELVIS_PITCH_REF_DEG = -1.8

# Frames of the source motion that form the cycle (see extract_walk_reference.py).
CYCLE_FRAMES = slice(64, 116)


def speed_gain(forward_speed):
    return np.where(np.asarray(forward_speed, dtype=np.float64) >= STAND_SPEED, WALK_GAIN, 0.0)


def _interpolate(table, phase):
    n = len(table)
    pos = np.mod(np.asarray(phase, dtype=np.float64), 1.0) * n
    base = np.floor(pos)
    weight = (pos - base)[..., None]
    i0 = base.astype(np.int64) % n
    return table[i0] * (1.0 - weight) + table[(i0 + 1) % n] * weight


def reference_leg_pos(phase, forward_speed, cycle=None):
    """Leg reference of shape (..., 12) for scalar or array phase and speed."""
    cycle = cycle if cycle is not None else load_cycle()
    gain = speed_gain(forward_speed)[..., None]
    return (cycle.stand_pos + gain * (_interpolate(cycle.leg_pos, phase) - cycle.stand_pos)).astype(np.float32)


def residual_leg_targets(action, phase, forward_speed, cycle=None):
    return reference_leg_pos(phase, forward_speed, cycle) + RESIDUAL_SCALE * np.asarray(action, dtype=np.float32)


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
    pose = leg_pos[i0] * (1.0 - weight) + leg_pos[(i0 + 1) % n] * weight
    gain = (forward_speed >= STAND_SPEED).to(leg_pos.dtype).unsqueeze(-1) * WALK_GAIN
    return stand_pos + gain * (pose - stand_pos)


@lru_cache(maxsize=None)
def _load_clearance(path):
    with np.load(path) as data:
        names = [str(n) for n in data["body_names"]]
        feet = [names.index(f"{side}_ankle_roll_link") for side in ("left", "right")]
        height = np.array(data["body_pos_w"][CYCLE_FRAMES][:, feet, 2], dtype=np.float32)
    # Each foot's clearance is measured from its median height while planted.
    ground = np.array([np.median(h[h < h.min() + 0.015]) for h in height.T], dtype=np.float32)
    clearance = np.clip(height - ground, 0.0, None)
    clearance.setflags(write=False)
    return clearance


def load_foot_clearance(path=None):
    """Ankle clearance of shape (samples, 2), left and right, over one cycle."""
    path = Path(path) if path is not None else DEFAULT_MOTION_PATH
    if not path.exists():
        raise FileNotFoundError(f"walking reference not found: {path}")
    return _load_clearance(str(path.resolve()))


def torch_foot_clearance(phase, clearance):
    """phase (n,), clearance (samples, 2) -> (n, 2)."""
    import torch

    n = clearance.shape[0]
    pos = torch.remainder(phase, 1.0) * n
    base = torch.floor(pos)
    weight = (pos - base).unsqueeze(-1)
    i0 = base.long() % n
    return clearance[i0] * (1.0 - weight) + clearance[(i0 + 1) % n] * weight
