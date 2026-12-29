import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from g1_tote_carry import sonic_controller as sc  # noqa: E402


def standing_qpos():
    return np.concatenate([[0.0, 0.0, 0.76, 1.0, 0.0, 0.0, 0.0], sc.DEFAULT_ANGLES])


def test_observation_lengths():
    assert sc.ENCODER_DIM == 1762
    assert sc.DECODER_DIM == 994
    obs = sc.encoder_observation(np.ones((10, 29)), np.full((10, 29), 2.0), np.full((10, 6), 3.0))
    assert obs.shape == (1762,)
    # mode (4), joint positions, joint velocities, then root z (10 + 1) and one anchor (6) left at zero.
    assert np.all(obs[:4] == 0.0)
    assert np.all(obs[4:294] == 1.0) and np.all(obs[294:584] == 2.0)
    assert np.all(obs[584:601] == 0.0) and np.all(obs[601:661] == 3.0)
    assert np.all(obs[661:] == 0.0)
    history = {name: [np.full(size, i) for i in range(10)] for name, size in sc.HISTORY_LAYOUT}
    obs = sc.decoder_observation(np.zeros(64), history)
    assert obs.shape == (994,)
    assert obs[64] == 0.0 and obs[93] == 9.0     # base angular velocity, oldest first


def test_joint_mapping_round_trip():
    values = np.arange(29)
    assert sorted(sc.ISAACLAB_TO_MUJOCO) == list(range(29))
    assert np.array_equal(sc.isaaclab_to_mujoco_order(sc.mujoco_to_isaaclab_order(values)), values)
    assert np.array_equal(sc.mujoco_to_isaaclab_order(sc.isaaclab_to_mujoco_order(values)), values)


def test_action_to_target():
    assert np.allclose(sc.action_to_targets(np.zeros(29)), sc.DEFAULT_ANGLES)
    action = np.arange(29) * 0.1
    targets = sc.action_to_targets(action)
    for i in range(29):
        assert np.isclose(targets[i], sc.DEFAULT_ANGLES[i] + action[sc.ISAACLAB_TO_MUJOCO[i]] * sc.ACTION_SCALE[i])


def test_gains_follow_motor_formulas():
    stiffness = 0.003609725 * (20.0 * np.pi) ** 2
    assert np.isclose(sc.KP[4], 2.0 * stiffness)
    assert np.isclose(sc.KP[15], stiffness)
    assert np.isclose(sc.ACTION_SCALE[4], 0.25 * 25.0 / stiffness)
    assert np.isclose(sc.KD[0], 4.0 * 0.025101925 * 20.0 * np.pi)


def test_anchor_orientation_removes_initial_heading():
    half = 0.4
    robot = np.array([np.cos(half), 0.0, 0.0, np.sin(half)])
    reference = np.array([1.0, 0.0, 0.0, 0.0])
    delta = sc.heading_offset(robot, reference)
    assert np.allclose(sc.anchor_orientation(robot, delta, reference), [1, 0, 0, 1, 0, 0])


def test_resample_to_50hz():
    motion = np.tile(standing_qpos(), (30, 1))
    motion[:, 0] = np.arange(30) / 30.0          # 1 m/s
    motion[:, 7] = np.arange(30) / 30.0 * 0.5    # 0.5 rad/s
    angle = np.arange(30) / 30.0
    motion[:, 3], motion[:, 6] = np.cos(angle / 2), np.sin(angle / 2)
    qpos, vel = sc.resample_to_50hz(motion)
    assert qpos.shape == (50, 36) and vel.shape == (50, 29)
    t = 20 / 50.0
    assert np.isclose(qpos[20, 0], t)
    assert np.isclose(sc.yaw_of(qpos[20, 3:7]), t, atol=1e-4)
    assert np.isclose(vel[20, 0], 0.5)
    assert np.allclose(np.linalg.norm(qpos[:, 3:7], axis=1), 1.0)


def test_blend_starts_old_and_ends_new():
    old = np.tile(standing_qpos(), (40, 1))
    new = old.copy()
    new[:, 0] = 1.0
    qpos, vel = sc.blend_motions((old, sc.joint_velocities(old)), (new, sc.joint_velocities(new)), 10, 12)
    assert len(qpos) == len(vel) == 42
    assert qpos[2, 0] == 0.0 and np.isclose(qpos[6, 0], 0.5) and qpos[10, 0] == 1.0


class FakeSession:
    def __init__(self, outputs):
        self.outputs = outputs
        self.feeds = []

    def run(self, names, feed):
        self.feeds.append(feed)
        return self.outputs


def test_step_and_replanning(monkeypatch):
    motion = np.tile(standing_qpos(), (64, 1))[None].astype(np.float32)
    outputs = {
        "planner_sonic.onnx": [motion, np.array([64])],
        "model_encoder.onnx": [np.zeros((1, 64), np.float32)],
        "model_decoder.onnx": [np.zeros((1, 29), np.float32)],
    }
    import onnxruntime as ort

    monkeypatch.setattr(ort, "InferenceSession", lambda path, **kwargs: FakeSession(outputs[Path(path).name]))
    controller = sc.SonicController("unused")
    qpos = standing_qpos()
    controller.reset(qpos)

    def run(steps):
        for _ in range(steps):
            targets = controller.step(qpos, np.zeros(29), np.zeros(3), qpos[3:7])
        return targets

    assert np.allclose(run(100), sc.DEFAULT_ANGLES)
    assert controller.plan_count == 1            # idle plans once
    controller.set_command(0.5, 0.0, True)
    run(75)
    assert controller.plan_count == 3            # on the change, then 1.0 s later
    feed = controller.planner.feeds[-1]
    assert feed["mode"][0] == sc.MODE_WALK and np.isclose(feed["target_vel"][0], 0.5)
    controller.set_command(0.0, 0.0, False)
    run(1)
    assert controller.plan_count == 4 and controller.planner.feeds[-1]["mode"][0] == sc.MODE_IDLE
