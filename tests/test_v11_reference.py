from pathlib import Path

import numpy as np
import pytest

from g1_tote_carry import policy_interface as pi
from g1_tote_carry import policy_profiles
from g1_tote_carry import reference_gait
from g1_tote_carry import reference_gait_v11 as v11
from g1_tote_carry.policy_profiles_v11 import leg_targets, profile_for

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "models" / "g1_isaac_sim2sim.onnx"
ACTION = np.linspace(-1.0, 1.0, 12, dtype=np.float32)

needs_cycle = pytest.mark.skipif(not v11.DEFAULT_CYCLE_PATH.exists(), reason="local walk cycle file is not present")
needs_motion = pytest.mark.skipif(not v11.DEFAULT_MOTION_PATH.exists(), reason="local walk motion is not present")


def cycle_phases():
    cycle = v11.load_cycle()
    return cycle, np.arange(len(cycle.leg_pos)) / len(cycle.leg_pos)


@pytest.mark.parametrize("name", ["isaac_v11", "g1_isaac_v11.onnx", "g1_isaac_v11_mid.onnx"])
def test_v11_profile(name):
    profile = profile_for(name)
    assert profile.gait_period == 1.04
    assert profile.residual
    assert profile.residual_scale == 0.15
    assert pi.ACTION_SCALE == 0.45


@pytest.mark.parametrize(
    "name", ["mjx_dr", "mjx_no_dr", "isaac_v6", "isaac_sim2sim", "isaac_v8", "isaac_v10", "g1_isaac_v10_mid.onnx"]
)
def test_old_profiles_unchanged(name):
    assert profile_for(name) == policy_profiles.profile_for(name)


def test_unknown_policy_raises():
    with pytest.raises(KeyError):
        profile_for("isaac_v110")


@needs_cycle
def test_full_cycle_at_reference_speed():
    cycle, phase = cycle_phases()
    for speed in (0.05, 0.6, 1.0):
        np.testing.assert_allclose(v11.reference_leg_pos(phase, speed), cycle.leg_pos, atol=1e-6)
    target = leg_targets(ACTION, 0.25, 1.0, profile_for("isaac_v11"))
    np.testing.assert_allclose(target, cycle.leg_pos[len(phase) // 4] + 0.15 * ACTION, atol=1e-6)


@needs_cycle
def test_standing_command_gives_standing_pose():
    cycle, phase = cycle_phases()
    np.testing.assert_allclose(v11.reference_leg_pos(phase, 0.0), np.tile(cycle.stand_pos, (len(phase), 1)), atol=1e-6)


@needs_cycle
def test_v10_behaviour_unchanged_at_0_6():
    cycle, phase = cycle_phases()
    expected = cycle.stand_pos + 0.75 * (cycle.leg_pos - cycle.stand_pos)
    np.testing.assert_allclose(reference_gait.reference_leg_pos(phase, 0.6), expected, atol=1e-6)
    target = leg_targets(ACTION, 0.25, 0.6, profile_for("isaac_v10"))
    np.testing.assert_allclose(target, expected[len(phase) // 4] + 0.45 * ACTION, atol=1e-6)


@needs_motion
def test_contact_schedule_matches_reference_foot_height():
    """Scheduled stance feet are low and mid-swing feet are lifted in the source motion."""
    clearance = v11.load_foot_clearance()
    phase = np.arange(len(clearance)) / len(clearance)
    schedule = phase[:, None] + v11.CONTACT_PHASE_OFFSET + np.array([0.0, 0.5])
    stance = np.mod(schedule, 1.0) < v11.STANCE_RATIO
    assert clearance[stance].mean() < 0.01
    assert clearance[~stance].mean() > 0.05
    assert 0.09 < clearance.max() < 0.14


@needs_cycle
def test_torch_lookup_matches_numpy():
    torch = pytest.importorskip("torch")
    cycle = v11.load_cycle()
    rng = np.random.default_rng(0)
    phase = rng.uniform(0.0, 1.0, 512).astype(np.float32)
    speed = rng.uniform(-0.2, 1.2, 512).astype(np.float32)
    speed[:3] = (0.0, 0.05, 1.0)
    got = v11.torch_reference_leg_pos(
        torch.tensor(phase), torch.tensor(speed),
        torch.tensor(cycle.leg_pos.copy()), torch.tensor(cycle.stand_pos.copy()),
    )
    np.testing.assert_allclose(got.numpy(), v11.reference_leg_pos(phase, speed), atol=1e-5)


def test_shared_onnx_interface_unchanged():
    import onnxruntime as ort

    session = ort.InferenceSession(str(POLICY), providers=["CPUExecutionProvider"])
    assert session.get_inputs()[0].shape == [1, 47]
    assert session.get_outputs()[0].shape == [1, 12]
