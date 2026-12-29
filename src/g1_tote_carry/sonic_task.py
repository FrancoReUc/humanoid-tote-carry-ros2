"""Settings and command handling for SONIC in the tote carry task."""

import numpy as np

from g1_tote_carry import sonic_controller as sc
from g1_tote_carry.navigation import NavConfig

SPEED_GAIN = 1.3      # SONIC walks slower than commanded while carrying
MIN_FORWARD = 0.35    # m/s; smaller forward commands are raised to this
STOP_DISTANCE = 0.3   # m; SONIC keeps walking about this far after a stop command


def nav_config(**changes):
    """Navigator settings for SONIC."""
    return NavConfig(**{"stop_distance": STOP_DISTANCE, **changes})


class SonicTask:
    def __init__(self, controller, speed_gain=SPEED_GAIN, min_forward=MIN_FORWARD, hide_arms=True):
        self.controller = controller
        self.speed_gain = speed_gain
        self.min_forward = min_forward
        self.hide_arms = hide_arms

    def reset(self, qpos36):
        self.controller.reset(qpos36)

    def targets(self, qpos36, joint_vel, gyro, base_quat, command):
        """Joint position targets (29,) for a [vx, vy, wz] velocity command."""
        c = self.controller
        vx = float(command[0]) * self.speed_gain
        if 0.0 < vx < self.min_forward:
            vx = self.min_forward
        c.set_command(vx, command[2], bool(np.any(np.asarray(command) != 0.0)))
        q = np.array(qpos36, dtype=np.float64)
        dq = np.array(joint_vel, dtype=np.float64)
        # The classical controller owns the arms, so SONIC sees its planned arm joints.
        if self.hide_arms and c.motion is not None:
            frame = min(c.frame, len(c.motion[0]) - 1)
            q[22:sc.QPOS_DIM] = c.motion[0][frame, 22:sc.QPOS_DIM]
            dq[15:sc.NUM_JOINTS] = c.motion[1][frame, 15:sc.NUM_JOINTS]
        return c.step(q, dq, gyro, base_quat)
