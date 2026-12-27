from pathlib import Path

import numpy as np
import pytest

from g1_tote_carry import policy_interface as pi
from g1_tote_carry import robot_spec as spec

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
SCENE = ROOT / "assets" / "warehouse_tote_scene.xml"


def test_observation_builder_shape_and_layout():
    obs = pi.build_observation(
        np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]), np.array([0.6, 0.0, 0.0]),
        pi.DEFAULT_LEG_POS, np.zeros(12), np.zeros(12), 0.0,
    )
    assert obs.shape == (pi.OBS_DIM,) == (47,)
    assert obs.dtype == np.float32
    np.testing.assert_allclose(obs[3:6], [0.0, 0.0, -1.0], atol=1e-6)
    np.testing.assert_allclose(obs[6:9], [0.6, 0.0, 0.0])
    np.testing.assert_allclose(obs[45:47], [0.0, 1.0], atol=1e-6)


def test_action_scale_maps_to_leg_targets():
    targets = pi.action_to_leg_targets(np.ones(12))
    np.testing.assert_allclose(targets, pi.DEFAULT_LEG_POS + pi.ACTION_SCALE)
    assert 0.4 <= pi.ACTION_SCALE <= 0.5


def test_wrist_links_clear_tote_handles():
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    rs = spec.RobotSpec(model)
    data.qpos[rs.legs.qpos_adr] = pi.DEFAULT_LEG_POS
    data.qpos[rs.arms.qpos_adr] = pi.CARRY_ARM_POS
    tote = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "tote_freejoint")]
    data.qpos[tote:tote + 3] = spec.DEFAULT_TOTE_POS
    mujoco.mj_forward(model, data)
    tote_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tote")
    tote_geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == tote_body]
    wrist_geoms = [
        g for g in range(model.ngeom)
        if "wrist" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g]) or "")
        and model.geom_contype[g] == 1
    ]
    assert wrist_geoms
    for w in wrist_geoms:
        clearance = min(mujoco.mj_geomDistance(model, data, w, t, 1.0, None) for t in tote_geoms)
        assert clearance > 0.0


POLICIES = [MODELS / "g1_mjx_dr.onnx", MODELS / "g1_mjx_no_dr.onnx"]


@pytest.mark.parametrize("path", POLICIES)
def test_onnx_policy_interface(path):
    import onnxruntime as ort

    assert path.exists()
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inp, out = session.get_inputs()[0], session.get_outputs()[0]
    assert inp.shape == [1, 47] and inp.type == "tensor(float)"
    assert out.shape == [1, 12] and out.type == "tensor(float)"
    action = pi.OnnxLocomotionPolicy(path)(np.zeros(47, dtype=np.float32))
    assert action.shape == (12,) and np.isfinite(action).all()


def test_onnx_matches_flax_checkpoint():
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    from export_onnx import parity

    for name, ckpt in (("mjx_dr", "latest"), ("mjx_no_dr", "best")):
        checkpoint = ROOT / "checkpoints" / name / f"{ckpt}.pkl"
        if not checkpoint.exists():
            pytest.skip("training checkpoints are not stored in the repository")
        assert parity(checkpoint, MODELS / f"g1_{name}.onnx") < 1e-5


def test_closed_loop_warehouse_walk_survives():
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    from verify_mjx_policies import run_case

    for path in POLICIES:
        result = run_case(pi.OnnxLocomotionPolicy(path), 2.5, seconds=4.0)
        assert result["fell_at_s"] is None
        assert result["distance_x_m"] > 0.3
