"""Simulated planar LiDAR and drifting odometry for mapping and localization.

The scan keeps, for each beam, the closest hit of two horizontal planes (low for
the AGV and pallet deck, high for loads). Only obstacle geoms are visible.
"""

import mujoco
import numpy as np

from g1_tote_carry.navigation import NavConfig, SimulatedRangeSensor

BEAMS = 360
RANGE_MIN = 0.1
RANGE_MAX = 12.0
RANGE_NOISE = 0.01            # m, standard deviation
HEIGHTS = (0.135, 0.75)       # m
ANGLES = -np.pi + 2.0 * np.pi * np.arange(BEAMS) / BEAMS


class PlanarLidar:
    def __init__(self, model, seed=0):
        sensor = SimulatedRangeSensor(model, NavConfig())
        self.model, self.groups = sensor.model, sensor.groups
        self.rng = np.random.default_rng(seed)

    def scan(self, data, x, y, yaw):
        """Ranges per beam, inf where nothing is hit."""
        ranges = np.full(BEAMS, np.inf)
        geom_id = np.zeros((1, 1), dtype=np.int32)
        for height in HEIGHTS:
            origin = np.array([x, y, height])
            for i, angle in enumerate(ANGLES):
                direction = np.array([np.cos(yaw + angle), np.sin(yaw + angle), 0.0])
                dist = mujoco.mj_ray(self.model, data, origin, direction, self.groups, True, -1, geom_id)
                if RANGE_MIN <= dist <= RANGE_MAX:
                    ranges[i] = min(ranges[i], dist)
        hit = np.isfinite(ranges)
        ranges[hit] += self.rng.normal(0.0, RANGE_NOISE, int(hit.sum()))
        return ranges


class DriftingOdometry:
    """Integrates the true planar motion with a scale error, a heading bias and noise."""

    def __init__(self, x, y, yaw, scale=1.03, yaw_bias=0.02, noise=0.002, seed=0):
        self.scale, self.yaw_bias, self.noise = scale, yaw_bias, noise
        self.rng = np.random.default_rng(seed)
        self.true = np.array([x, y, yaw], dtype=np.float64)
        self.pose = np.zeros(3)   # the odom frame starts at the robot

    def update(self, x, y, yaw):
        dx, dy = x - self.true[0], y - self.true[1]
        c, s = np.cos(self.true[2]), np.sin(self.true[2])
        forward, left = c * dx + s * dy, c * dy - s * dx
        turn = np.angle(np.exp(1j * (yaw - self.true[2])))
        travelled = np.hypot(forward, left)
        forward, left = self.scale * np.array([forward, left]) + self.rng.normal(0.0, self.noise * travelled, 2)
        turn += self.yaw_bias * travelled
        heading = self.pose[2] + 0.5 * turn
        self.pose += [forward * np.cos(heading) - left * np.sin(heading),
                      forward * np.sin(heading) + left * np.cos(heading), turn]
        self.true[:] = x, y, yaw
        return self.pose.copy()
