import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import eval_agv_avoidance as ev  # noqa: E402
from g1_tote_carry import lidar  # noqa: E402


def test_scan_sees_racks_at_the_aisle_sides():
    sim = ev.AgvCarrySimulation(ev.DEFAULT)
    sim.reset()
    ranges = lidar.PlanarLidar(sim.model).scan(sim.data, 0.0, 0.0, 0.0)
    left = ranges[np.argmin(np.abs(lidar.ANGLES - np.pi / 2))]
    assert 0.8 < left < 1.4


def test_odometry_drifts_with_distance():
    odometry = lidar.DriftingOdometry(0.0, 0.0, 0.0)
    for x in np.linspace(0.0, 5.0, 501)[1:]:
        pose = odometry.update(x, 0.0, 0.0)
    assert 0.05 < np.hypot(pose[0] - 5.0, pose[1]) < 1.0
