import numpy as np

from g1_tote_carry import sonic_task as st


class FakeController:
    motion = None

    def set_command(self, vx, wz, moving):
        self.command = (vx, wz, moving)

    def step(self, qpos, joint_vel, gyro, quat):
        return np.zeros(29)


def command_for(vx, wz):
    controller = FakeController()
    st.SonicTask(controller).targets(np.zeros(36), np.zeros(29), np.zeros(3), np.array([1.0, 0, 0, 0]), [vx, 0.0, wz])
    return controller.command


def test_forward_command_is_scaled():
    assert np.isclose(command_for(0.6, 0.0)[0], 0.6 * st.SPEED_GAIN)


def test_small_forward_command_is_raised():
    assert command_for(0.1, 0.0)[0] == st.MIN_FORWARD


def test_zero_command_stands_still():
    assert command_for(0.0, 0.0) == (0.0, 0.0, False)
