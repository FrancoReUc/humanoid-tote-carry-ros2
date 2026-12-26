from pathlib import Path

import mujoco
import numpy as np
import pytest

from g1_tote_carry import robot_spec as spec
from g1_tote_carry.upper_body_controller import BimanualUpperBodyController, set_tote_mass

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "assets" / "warehouse_tote_scene.xml"


@pytest.fixture(scope="module")
def model():
    return mujoco.MjModel.from_xml_path(str(SCENE))


@pytest.fixture
def data(model):
    d = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, d, 0)
    mujoco.mj_forward(model, d)
    return d


def joint_adr(model, name):
    return model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]


def place_tote(model, data, pos, quat=(1.0, 0.0, 0.0, 0.0)):
    adr = joint_adr(model, "tote_freejoint")
    data.qpos[adr:adr + 3] = pos
    data.qpos[adr + 3:adr + 7] = quat
    mujoco.mj_forward(model, data)


def test_actuated_dofs_match_spec(model):
    rs = spec.RobotSpec(model)
    assert model.nu == spec.NUM_ACTUATED_DOF
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(model.nu)]
    assert names == list(spec.ALL_JOINTS)
    assert len(rs.legs.names) == 12
    assert len(rs.waist.names) == 3
    assert len(rs.left_arm.names) == 7
    assert len(rs.right_arm.names) == 7
    assert list(rs.legs.actuator_ids) == list(range(0, 12))
    assert list(rs.waist.actuator_ids) == list(range(12, 15))
    assert list(rs.left_arm.actuator_ids) == list(range(15, 22))
    assert list(rs.right_arm.actuator_ids) == list(range(22, 29))


def test_pd_gains_and_torque_limits(model):
    rs = spec.RobotSpec(model)
    assert np.all(rs.kp > 0.0)
    assert np.all(rs.kv > 0.0)
    arm_limits = rs.torque_limits[rs.arms.actuator_ids, 1]
    assert np.all(arm_limits[:4] == 25.0)
    assert np.all(rs.torque_limits[rs.legs.actuator_ids, 1] >= 50.0)


def test_standing_pose_is_valid(model, data):
    rs = spec.RobotSpec(model)
    q = rs.stand_qpos
    assert q[2] > 0.7
    assert np.allclose(q[3:7], [1.0, 0.0, 0.0, 0.0])
    for group in (rs.legs, rs.waist, rs.arms):
        limits = model.jnt_range[group.joint_ids]
        values = q[group.qpos_adr]
        assert np.all(values >= limits[:, 0]) and np.all(values <= limits[:, 1])
    for _ in range(1000):
        data.ctrl[:] = rs.stand_ctrl
        mujoco.mj_step(model, data)
    assert data.qpos[2] > 0.7
    assert abs(data.qpos[4]) < 0.05 and abs(data.qpos[5]) < 0.05


def test_scene_contains_tote_with_handles(model):
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tote") >= 0
    for name in ("left_handle", "right_handle"):
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name) >= 0
    tote = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tote")
    assert model.body_mass[tote] == pytest.approx(spec.DEFAULT_TOTE_MASS)


def test_tote_mass_is_configurable(model):
    tote = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tote")
    original = model.body_mass[tote]
    set_tote_mass(model, 5.0)
    assert model.body_mass[tote] == pytest.approx(5.0)
    set_tote_mass(model, original)
    with pytest.raises(ValueError):
        set_tote_mass(model, 6.0)


@pytest.mark.parametrize("tote_pos", [
    spec.DEFAULT_TOTE_POS,
    spec.DEFAULT_TOTE_POS + np.array([0.03, 0.0, 0.04]),
    spec.DEFAULT_TOTE_POS + np.array([-0.04, 0.02, -0.03]),
])
def test_bimanual_ik_reaches_handles(model, data, tote_pos):
    ctrl = BimanualUpperBodyController(model)
    _, errors, targets = ctrl.solve_bimanual(data, tote_pos)
    assert errors["left"] < 0.005
    assert errors["right"] < 0.005
    place_tote(model, data, tote_pos)
    for side in ("left", "right"):
        site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{side}_handle")
        assert np.linalg.norm(data.site_xpos[site] - targets[side]) < 1e-6
        assert np.linalg.norm(ctrl.grasp_point(data, side) - data.site_xpos[site]) < 0.005


@pytest.mark.parametrize("pitch,roll", [(0.25, 0.0), (0.0, 0.2), (0.2, -0.15), (-0.2, 0.15)])
def test_torso_tilt_compensation_keeps_tote_level(model, data, pitch, roll):
    data.qpos[joint_adr(model, "waist_pitch_joint")] = pitch
    data.qpos[joint_adr(model, "waist_roll_joint")] = roll
    mujoco.mj_forward(model, data)
    torso = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    torso_up = data.xmat[torso].reshape(3, 3)[:, 2]
    assert np.degrees(np.arccos(np.clip(torso_up[2], -1.0, 1.0))) > 5.0

    ctrl = BimanualUpperBodyController(model)
    _, errors, targets = ctrl.solve_bimanual(data, spec.DEFAULT_TOTE_POS)
    assert errors["left"] < 0.005
    assert errors["right"] < 0.005

    left = ctrl.grasp_point(data, "left")
    right = ctrl.grasp_point(data, "right")
    assert abs(left[2] - right[2]) < 0.005
    across = left - right
    assert abs(across[2]) / np.linalg.norm(across) < 0.02

    place_tote(model, data, spec.DEFAULT_TOTE_POS)
    tote = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tote")
    assert data.xmat[tote].reshape(3, 3)[2, 2] == pytest.approx(1.0, abs=1e-6)


def test_arm_pd_torque_is_limited(model, data):
    ctrl = BimanualUpperBodyController(model)
    q_des, _, _ = ctrl.solve_bimanual(data, spec.DEFAULT_TOTE_POS)
    tau = ctrl.pd_torque(data, q_des + 10.0)
    limits = ctrl.spec.torque_limits[ctrl.spec.arms.actuator_ids]
    assert np.all(tau <= limits[:, 1] + 1e-9) and np.all(tau >= limits[:, 0] - 1e-9)
    hold = ctrl.pd_torque(data, data.qpos[ctrl.spec.arms.qpos_adr])
    assert np.allclose(hold, 0.0)


def test_egl_rendering(model, data):
    renderer = mujoco.Renderer(model, 240, 320)
    renderer.update_scene(data)
    image = renderer.render()
    renderer.close()
    assert image.shape == (240, 320, 3)
    assert image.std() > 5.0
