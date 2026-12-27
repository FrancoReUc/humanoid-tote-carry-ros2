from pathlib import Path
import sys

import numpy as np
import pytest

from g1_tote_carry import policy_interface as pi

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "models" / "g1_isaac_sim2sim.onnx"
CHECKPOINT = ROOT / "checkpoints" / "isaac_sim2sim" / "mid.pt"


def test_isaac_onnx_policy_interface():
    import onnxruntime as ort

    assert POLICY.exists()
    session = ort.InferenceSession(str(POLICY), providers=["CPUExecutionProvider"])
    inp, out = session.get_inputs()[0], session.get_outputs()[0]
    assert inp.name == "obs" and inp.shape == [1, 47] and inp.type == "tensor(float)"
    assert out.name == "action" and out.shape == [1, 12] and out.type == "tensor(float)"
    action = pi.OnnxLocomotionPolicy(POLICY)(np.zeros(47, dtype=np.float32))
    assert action.shape == (12,) and action.dtype == np.float32 and np.isfinite(action).all()


def test_isaac_onnx_matches_actor_weights():
    import onnx
    from onnx import numpy_helper

    if not CHECKPOINT.exists():
        pytest.skip("training checkpoints are not stored in the repository")
    try:
        import torch
    except ImportError:
        pytest.skip("torch is not installed in this environment")

    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)["actor_state_dict"]
    model = onnx.load(str(POLICY))
    initializers = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    for i in range(4):
        np.testing.assert_allclose(initializers[f"W{i}"], state[f"mlp.{2 * i}.weight"].numpy(), atol=0.0)
        np.testing.assert_allclose(initializers[f"B{i}"], state[f"mlp.{2 * i}.bias"].numpy(), atol=0.0)

    rng = np.random.default_rng(0)
    obs = rng.normal(0.0, 1.0, (256, 47)).astype(np.float32)
    x = torch.tensor(obs)
    with torch.no_grad():
        for i in range(4):
            x = x @ state[f"mlp.{2 * i}.weight"].T + state[f"mlp.{2 * i}.bias"]
            if i < 3:
                x = torch.nn.functional.elu(x)
    import onnxruntime as ort

    session = ort.InferenceSession(str(POLICY), providers=["CPUExecutionProvider"])
    got = np.concatenate([session.run(["action"], {"obs": o[None]})[0] for o in obs])
    assert float(np.max(np.abs(x.numpy() - got))) < 1e-5


def test_isaac_policy_zero_shot_tote_carry_survives():
    sys.path.insert(0, str(ROOT / "scripts"))
    from verify_mjx_policies import run_case

    policy = pi.OnnxLocomotionPolicy(POLICY)
    for mass, push_time in ((0.0, None), (2.5, None), (2.5, 3.0)):
        result = run_case(policy, mass, seconds=6.0, push_time=push_time)
        assert result["fell_at_s"] is None
        assert result["survival_s"] == pytest.approx(6.0)
    loaded = run_case(policy, 2.5, seconds=6.0, push_time=3.0)
    assert loaded["distance_x_m"] > 2.0
