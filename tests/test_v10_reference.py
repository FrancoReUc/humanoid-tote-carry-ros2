from pathlib import Path

import mujoco
import numpy as np
import pytest

from g1_tote_carry import policy_interface as pi
from g1_tote_carry import reference_gait
from g1_tote_carry import robot_spec as spec
from g1_tote_carry.policy_profiles import leg_targets, profile_for

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "assets" / "warehouse_tote_scene.xml"
POLICY = ROOT / "models" / "g1_isaac_sim2sim.onnx"

needs_cycle = pytest.mark.skipif(
    not reference_gait.DEFAULT_CYCLE_PATH.exists(), reason="local walk cycle file is not present"
)


@pytest.mark.parametrize(
    "name",
    [
        "mjx_dr", "mjx_no_dr", "isaac_v6", "isaac_sim2sim", "isaac_v8",
        "g1_mjx_dr.onnx", "g1_mjx_no_dr.onnx", "g1_isaac_sim2sim.onnx",
        "models/archive/g1_isaac_v6_sim2sim.onnx",
    ],
)
def test_existing_policies_keep_default_profile(name):
    profile = profile_for(name)
    assert profile.gait_period == 0.8
    assert not profile.residual
    action = np.linspace(-1.0, 1.0, 12, dtype=np.float32)
    np.testing.assert_array_equal(leg_targets(action, 0.3, 0.6, profile), pi.action_to_leg_targets(action))


@pytest.mark.parametrize("name", ["isaac_v10", "g1_isaac_v10.onnx", "g1_isaac_v10_mid.onnx"])
def test_v10_profile(name):
    profile = profile_for(name)
    assert profile.gait_period == 1.04
    assert profile.residual


def test_unknown_policy_raises():
    with pytest.raises(KeyError):
        profile_for("isaac_v100")


def test_missing_cycle_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="extract_walk_reference"):
        reference_gait.load_cycle(tmp_path / "absent.npz")


@needs_cycle
def test_standing_command_gives_standing_pose():
    cycle = reference_gait.load_cycle()
    np.testing.assert_allclose(cycle.stand_pos, pi.DEFAULT_LEG_POS, atol=1e-5)
    phase = np.linspace(0.0, 1.0, 101)
    ref = reference_gait.reference_leg_pos(phase, 0.0)
    np.testing.assert_allclose(ref, np.tile(cycle.stand_pos, (101, 1)), atol=1e-6)


@needs_cycle
def test_speed_gain_and_periodicity():
    cycle = reference_gait.load_cycle()
    expected = cycle.stand_pos + 0.75 * (cycle.leg_pos - cycle.stand_pos)
    phase = np.arange(len(cycle.leg_pos)) / len(cycle.leg_pos)
    for speed in (0.6, 0.8, 1.5):
        np.testing.assert_allclose(reference_gait.reference_leg_pos(phase, speed), expected, atol=1e-6)
    np.testing.assert_allclose(
        reference_gait.reference_leg_pos(1.25, 0.6), reference_gait.reference_leg_pos(0.25, 0.6), atol=1e-6
    )


@needs_cycle
def test_reference_within_joint_limits():
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    limits = model.jnt_range[spec.RobotSpec(model).legs.joint_ids]
    phase = np.linspace(0.0, 1.0, 521)
    for speed in (0.0, 0.3, 0.6, 0.8):
        ref = reference_gait.reference_leg_pos(phase, speed)
        assert (ref >= limits[:, 0]).all() and (ref <= limits[:, 1]).all()


@needs_cycle
def test_torch_lookup_matches_numpy():
    torch = pytest.importorskip("torch")
    cycle = reference_gait.load_cycle()
    rng = np.random.default_rng(0)
    phase = rng.uniform(0.0, 1.0, 512).astype(np.float32)
    speed = rng.uniform(-0.2, 1.0, 512).astype(np.float32)
    got = reference_gait.torch_reference_leg_pos(
        torch.tensor(phase), torch.tensor(speed),
        torch.tensor(cycle.leg_pos.copy()), torch.tensor(cycle.stand_pos.copy()),
    )
    np.testing.assert_allclose(got.numpy(), reference_gait.reference_leg_pos(phase, speed), atol=1e-5)


def test_shared_onnx_interface_unchanged():
    import onnxruntime as ort

    session = ort.InferenceSession(str(POLICY), providers=["CPUExecutionProvider"])
    assert session.get_inputs()[0].shape == [1, 47]
    assert session.get_outputs()[0].shape == [1, 12]
