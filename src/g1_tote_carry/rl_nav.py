"""Learned navigator: the observation, the action mapping and the runtime policy.

The policy is trained in scripts/rl_train.py on a simplified planar simulator and
sees only what the classical navigator also has: the LiDAR, the pose estimate and
its own recent commands and displacements. This module needs numpy only; the
constants below are shared with the trainer, which mirrors the same steps in torch.
"""

import numpy as np

from g1_tote_carry import lidar
from g1_tote_carry.navigation import yaw_from_quat

PERIOD = 0.1                 # s between decisions
CONTROL_STEPS = 5            # control steps of 0.02 s per decision
BINS = 72                    # LiDAR sectors, each the minimum of its beams
MAX_RANGE = 8.0
STACK = (0, 4, 8)            # decisions back of the stacked scans
PAST = 4                     # commands and displacements kept in the observation
SCALE = (0.06, 0.03, 0.08)   # displacement per decision, as in the motion model
WALL = 1.005                 # rack faces; returns beyond them are cut off here
GOAL_X = 5.0
OBS_SIZE = BINS * len(STACK) + 4 + PAST * 5


def command_from_action(action):
    """[-1, 1]^2 to the [vx, vy, wz] range the classical navigator uses."""
    vx = 0.6 * float(np.clip(action[0], -1.0, 1.0))
    if abs(vx) < 0.15:
        return np.zeros(3, dtype=np.float32)
    vx = np.sign(vx) * min(max(abs(vx), 0.3), 0.45 if vx < 0 else 0.6)
    return np.array([vx, 0.0, 0.8 * np.clip(action[1], -1.0, 1.0)], dtype=np.float32)


def scan_bins(ranges, y, yaw):
    """Beam ranges cut at the rack faces and MAX_RANGE, reduced to BINS values in [0, 1]."""
    s = np.sin(yaw + lidar.ANGLES)
    with np.errstate(divide="ignore", invalid="ignore"):
        wall = np.where(s > 0, (WALL - y) / s, np.where(s < 0, (-WALL - y) / s, np.inf))
    wall = np.where(wall > 0, wall, np.inf)
    cut = np.minimum(np.minimum(ranges, wall), MAX_RANGE)
    return cut.reshape(BINS, -1).min(axis=1) / MAX_RANGE


def displacement(before, after):
    """Body-frame (dx, dy, dyaw) between two poses, divided by SCALE."""
    dx, dy = after[0] - before[0], after[1] - before[1]
    c, s = np.cos(before[2]), np.sin(before[2])
    turn = np.angle(np.exp(1j * (after[2] - before[2])))
    return np.array([c * dx + s * dy, c * dy - s * dx, turn]) / SCALE


class RLNavigator:
    """Same command(t, data) interface as the classical navigator."""

    def __init__(self, model, weights, pose_source=None):
        z = np.load(weights)
        self.layers = [(z[f"w{i}"], z[f"b{i}"]) for i in range(int(z["layers"]))]
        self.lidar = lidar.PlanarLidar(model)
        self.pose_source = pose_source
        self.state, self.first_motion = "RL", None
        self._count, self._scans, self._pose = 0, [], None
        self._commands = np.zeros((PAST, 2))
        self._moves = np.zeros((PAST, 3))
        self._command = np.zeros(3, dtype=np.float32)

    def observe(self, ranges, pose):
        x, y, yaw = pose
        self._scans.append(scan_bins(ranges, y, yaw))
        if self._pose is not None:
            self._moves = np.vstack([self._moves[1:], displacement(self._pose, pose)])
        self._pose = pose
        scans = [self._scans[max(0, len(self._scans) - 1 - back)] for back in STACK]
        self._scans = self._scans[-(max(STACK) + 1):]
        state = [y, np.sin(yaw), np.cos(yaw), (GOAL_X - x) / GOAL_X]
        return np.concatenate(scans + [state, self._commands.ravel(), self._moves.ravel()]).astype(np.float32)

    def act(self, obs):
        h = obs
        for i, (w, b) in enumerate(self.layers):
            h = w @ h + b
            if i < len(self.layers) - 1:
                h = np.where(h > 0, h, np.expm1(h))     # ELU
        return h

    def command(self, t, data):
        if self._count % CONTROL_STEPS == 0:
            true = (float(data.qpos[0]), float(data.qpos[1]), yaw_from_quat(data.qpos[3:7]))
            pose = true if self.pose_source is None else self.pose_source(t, data)
            if pose is None:
                self._command = np.zeros(3, dtype=np.float32)
            else:
                ranges = self.lidar.scan(data, *true)
                self._command = command_from_action(self.act(self.observe(ranges, pose)))
                self._commands = np.vstack([self._commands[1:], self._command[[0, 2]]])
        self._count += 1
        return self._command
