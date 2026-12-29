"""isaac_v13 residual scales, its evaluation profile and the training reward code."""

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from g1_tote_carry import policy_profiles_v11 as v11  # noqa: E402
from g1_tote_carry import policy_profiles_v13 as v13  # noqa: E402
from g1_tote_carry import reference_gait_v11, residual_scale_v13  # noqa: E402

TURN = [1, 2, 7, 8]
OTHER = [i for i in range(12) if i not in TURN]


def test_straight_and_standing_keep_v11_scale():
    for vx, wz in ((1.0, 0.0), (0.6, 0.1), (0.6, -0.1), (0.0, 0.8), (0.0, 0.0)):
        np.testing.assert_allclose(residual_scale_v13.residual_scale(vx, wz), 0.15)


@pytest.mark.parametrize("wz", [0.4, 0.8, -0.8])
def test_turning_raises_only_hip_roll_and_yaw(wz):
    scale = residual_scale_v13.residual_scale(0.6, wz)
    np.testing.assert_allclose(scale[TURN], 0.30)
    np.testing.assert_allclose(scale[OTHER], 0.15)


def test_scale_ramps_between_deadband_and_full_turn():
    scale = residual_scale_v13.residual_scale(np.array([0.6, 0.6]), np.array([0.25, -0.25]))
    np.testing.assert_allclose(scale[:, TURN], 0.225, rtol=1e-6)


def test_torch_scale_matches_numpy():
    torch = pytest.importorskip("torch")
    vx = np.array([0.0, 0.04, 0.05, 0.6, 0.6, 0.6], dtype=np.float32)
    wz = np.array([0.8, 0.8, 0.8, 0.0, -0.3, 0.5], dtype=np.float32)
    got = residual_scale_v13.torch_residual_scale(torch.tensor(vx), torch.tensor(wz)).numpy()
    np.testing.assert_allclose(got, residual_scale_v13.residual_scale(vx, wz), rtol=1e-6)


def test_profile_selection():
    for name in ("isaac_v13", "g1_isaac_v13_mid.onnx", "outputs/x/isaac_v13_latest.onnx"):
        assert v13.profile_for(name) is v13.ISAAC_V13
    assert v13.profile_for("g1_isaac_v11_mid.onnx") is v11.ISAAC_V11
    with pytest.raises(KeyError):
        v11.profile_for("isaac_v13")


def test_profile_leg_targets():
    if not reference_gait_v11.DEFAULT_CYCLE_PATH.exists():
        pytest.skip("walk cycle file not available")
    action = np.ones(12, dtype=np.float32)
    reference = reference_gait_v11.reference_leg_pos(0.3, 0.6)
    turning = v13.leg_targets(action, 0.3, 0.6, v13.ISAAC_V13, 0.6)
    np.testing.assert_allclose(turning - reference, residual_scale_v13.residual_scale(0.6, 0.6), atol=1e-6)
    straight = v13.leg_targets(action, 0.3, 0.6, v13.ISAAC_V13, 0.0)
    np.testing.assert_allclose(straight, v11.leg_targets(action, 0.3, 0.6, v11.ISAAC_V11), atol=1e-6)
    # v11 is unaffected by the yaw rate.
    np.testing.assert_array_equal(
        v13.leg_targets(action, 0.3, 0.6, v11.ISAAC_V11, 0.8), v11.leg_targets(action, 0.3, 0.6, v11.ISAAC_V11)
    )
    with pytest.raises(ValueError):
        v13.leg_targets(action, 0.3, 0.6, v13.ISAAC_V13)


@pytest.fixture
def train(monkeypatch):
    """The v13 training module with Isaac Lab replaced by empty stand-ins."""
    torch = pytest.importorskip("torch")

    class Anything:
        def __init__(self, *args, **kwargs):
            pass

        def __getattr__(self, name):
            return Anything()

        def __call__(self, *args, **kwargs):
            return Anything()

        def __class_getitem__(cls, item):
            return cls

    names = (
        "isaaclab", "isaaclab.app", "isaaclab.sim", "isaaclab.actuators", "isaaclab.assets", "isaaclab.envs",
        "isaaclab.scene", "isaaclab.sensors", "isaaclab.terrains", "isaaclab.utils", "isaaclab.utils.math",
    )
    stand_in = type("StandIn", (Anything,), {"InitialStateCfg": Anything})
    for name in names:
        module = types.ModuleType(name)
        module.__getattr__ = lambda attr: stand_in
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules["isaaclab.utils"].configclass = lambda cls: cls
    sys.modules["isaaclab.sim"].__getattr__ = lambda attr: Anything()
    sys.modules["isaaclab"].sim = sys.modules["isaaclab.sim"]
    spec = importlib.util.spec_from_file_location("train_isaac_v13_test", ROOT / "scripts" / "train_isaac_v13.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(0)
    return module


def test_command_mix(train):
    torch = pytest.importorskip("torch")
    assert sum(train.COMMAND_MIX.values()) == pytest.approx(1.0)
    assert "lateral" not in train.COMMAND_MIX and "combined" not in train.COMMAND_MIX
    cmd = train.G1ToteCarryEnv._sample_commands(types.SimpleNamespace(device="cpu"), 20000)
    assert torch.all(cmd[:, 1] == 0.0)
    turning = cmd[:, 2] != 0.0
    assert turning.float().mean().item() == pytest.approx(0.40, abs=0.02)
    assert cmd[turning, 0].min() >= 0.2
    assert cmd[turning, 2].abs().min() >= 0.1 and cmd[turning, 2].abs().max() <= 0.8


def fake_env(train, n, cmd):
    torch = pytest.importorskip("torch")
    env = types.SimpleNamespace(
        step_dt=0.02, num_envs=n, device="cpu", foot_body_ids=[0, 1],
        episode_length_buf=torch.zeros(n, dtype=torch.long),
        touch_pos=torch.zeros(n, 2, 2), touch_time=torch.zeros(n, 2),
        touch_valid=torch.zeros(n, 2, dtype=torch.bool),
        stride_short=torch.zeros(n, 2), cadence_err=torch.zeros(n, 2),
        robot=types.SimpleNamespace(data=types.SimpleNamespace(body_pos_w=torch.zeros(n, 2, 3))),
    )
    return env, torch.tensor(cmd, dtype=torch.float32)


def walk(train, stride, period):
    """Both feet step every `period` seconds, advancing `stride` metres each time."""
    torch = pytest.importorskip("torch")
    env, cmd = fake_env(train, 1, [[1.0, 0.0, 0.0]])
    every = int(round(period / env.step_dt))
    for i in range(1, 4 * every + 1):
        env.episode_length_buf[:] = i
        down = torch.full((1, 2), i % every == 0)
        env.robot.data.body_pos_w[..., 0] = stride * (i // every)
        terms = train.G1ToteCarryEnv._stride_terms(env, cmd, down, torch.full((1, 2), 0.3))
    return [t.item() for t in terms]


def test_tiny_and_quick_steps_are_penalized(train):
    assert walk(train, stride=1.04, period=1.04) == [0.0, 0.0]
    short, quick = walk(train, stride=0.2, period=0.4)
    assert short > 0.7 and quick > 0.4
    short, _ = walk(train, stride=0.0, period=1.04)   # marching in place
    assert short == 1.0


def test_no_steps_while_walking_is_penalized(train):
    torch = pytest.importorskip("torch")
    env, cmd = fake_env(train, 2, [[0.6, 0.0, 0.5], [0.0, 0.0, 0.0]])
    env.episode_length_buf[:] = 100
    none = torch.zeros(2, 2, dtype=torch.bool)
    short, cadence = train.G1ToteCarryEnv._stride_terms(env, cmd, none, torch.zeros(2, 2))
    assert cadence.tolist() == [1.0, 0.0]
    assert short.tolist() == [0.0, 0.0]


def test_reward_function_runs(train):
    torch = pytest.importorskip("torch")
    n = 4
    env, cmd = fake_env(train, n, [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.6, 0.0, 0.5], [0.2, 0.0, -0.8]])
    zeros = lambda *shape: torch.zeros(n, *shape)
    env.commands = cmd
    env.phase, env.target_phase, env.heading_ref = zeros(), zeros(), zeros()
    env.actions, env.prev_action, env.prev_prev_action = zeros(12), zeros(12), zeros(12)
    env.fell = torch.zeros(n, dtype=torch.bool)
    env.leg_ids = list(range(12))
    env.ref_clearance = torch.full((10, 2), 0.08)
    env.episode_sums = {k: zeros() for k in train.REWARD_SCALES}
    data = env.robot.data
    for name, shape in (("root_lin_vel_b", (3,)), ("root_ang_vel_b", (3,)), ("root_pos_w", (3,)),
                        ("joint_pos", (12,)), ("joint_vel", (12,)), ("applied_torque", (12,))):
        setattr(data, name, zeros(*shape))
    data.projected_gravity_b = torch.tensor([0.0, 0.0, -1.0]).repeat(n, 1)
    data.root_quat_w = torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(n, 1)
    env.contact_sensor = types.SimpleNamespace(
        data=types.SimpleNamespace(last_air_time=zeros(2)),
        compute_first_contact=lambda dt: zeros(2),
    )
    env.foot_sensor_ids = [0, 1]
    env._yaw = lambda quat: zeros()
    env._foot_contacts = lambda: torch.ones(n, 2, dtype=torch.bool)
    env._reference = lambda phase, speed: zeros(12)
    env._stride_terms = lambda *args: train.G1ToteCarryEnv._stride_terms(env, *args)
    reward = train.G1ToteCarryEnv._get_rewards(env)
    assert torch.isfinite(reward).all()
    # A robot that stands still under a walking command is penalized; a standing one is not.
    assert env.episode_sums["speed_shortfall"][0] == 0.0
    assert torch.all(env.episode_sums["speed_shortfall"][1:] < 0.0)
    assert env.episode_sums["foot_drag"][0] == 0.0
    assert torch.all(env.episode_sums["foot_drag"][1:] < 0.0)
