"""Optional smoothing and turn correction of the velocity commands."""

import numpy as np
import pytest

from g1_tote_carry.command_smoothing import CommandSmoother, SmoothingConfig

DT = 0.02


def run(smoother, commands, start=0):
    return np.array([smoother((start + i) * DT, cmd) for i, cmd in enumerate(commands)])


def test_stop_is_immediate_and_clears_the_filter():
    smoother = CommandSmoother(SmoothingConfig(turn_gain=0.5, turn_bias=0.2))
    run(smoother, [(0.45, 0.0, 0.8)] * 100)
    np.testing.assert_array_equal(smoother(100 * DT, (0.0, 0.0, 0.0)), np.zeros(3))
    np.testing.assert_array_equal(smoother(101 * DT, (0.45, 0.0, 0.8)), np.float32([0.45, 0.0, 0.0]))


def test_fast_reversals_are_removed_and_rate_is_limited():
    commands = [(0.45, 0.3, 0.8 if (i // 3) % 2 == 0 else -0.8) for i in range(500)]
    out = run(CommandSmoother(), commands)
    np.testing.assert_allclose(out[:, 0], 0.45)
    np.testing.assert_array_equal(out[:, 1], 0.0)
    assert np.abs(np.diff(out[:, 2])).max() <= 1.0 * DT + 1e-6
    settled = out[100:, 2]
    assert np.abs(settled).max() < 0.2


def test_constant_turn_is_identity_by_default():
    out = run(CommandSmoother(), [(0.6, 0.0, -0.4)] * 100)
    assert out[-1, 2] == pytest.approx(-0.4)


def test_gain_and_bias_correction():
    smoother = CommandSmoother(SmoothingConfig(turn_gain=0.8, turn_bias=0.1))
    out = run(smoother, [(0.6, 0.0, 0.5)] * 100)
    assert out[-1, 2] == pytest.approx((0.5 - 0.1) / 0.8)


def test_target_is_held_between_updates():
    smoother = CommandSmoother(SmoothingConfig(max_wz_rate=1000.0))
    out = run(smoother, [(0.6, 0.0, 0.2)] + [(0.6, 0.0, 0.6)] * 25)
    np.testing.assert_allclose(out[1:, 2], 0.2)    # steps 1 to 25 keep the first target
    assert smoother(26 * DT, (0.6, 0.0, 0.6))[2] == pytest.approx(0.6)


@pytest.mark.parametrize("kwargs", [{"turn_gain": 0.0}, {"turn_gain": -1.0}, {"turn_bias": float("nan")}])
def test_bad_calibration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        SmoothingConfig(**kwargs)
