"""Optional filter between the navigation commands and the walking policy.

Nothing uses it unless a caller creates a CommandSmoother.

The yaw-rate command is averaged over a short window and a new target is taken
once per update period (one gait step). The output moves toward that target at a
limited rate, so it cannot reverse every few control steps. The target can be
corrected for the measured turn response of a policy,

    measured_wz = gain * commanded_wz + bias
    corrected_wz = (wz - bias) / gain

with gain 1 and bias 0 (identity) by default. vx is passed through and vy is 0.
A stop command [0, 0, 0] is returned at once, without filtering or correction,
and clears the filter.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np

_TIME_TOL = 1e-6    # accumulated simulation time is not exact


@dataclass(frozen=True)
class SmoothingConfig:
    update_period_s: float = 0.52    # one step, half of the 1.04 s gait cycle
    average_window_s: float = 0.52   # raw yaw rates averaged for each new target
    max_wz_rate: float = 1.0         # rad/s per second
    max_wz: float = 0.8              # rad/s, limit on the corrected command
    turn_gain: float = 1.0
    turn_bias: float = 0.0           # rad/s, positive is to the left

    def __post_init__(self):
        if not all(np.isfinite(v) for v in (self.turn_gain, self.turn_bias)):
            raise ValueError("turn_gain and turn_bias must be finite")
        if self.turn_gain <= 0.0:
            raise ValueError("turn_gain must be positive")
        if min(self.update_period_s, self.average_window_s, self.max_wz_rate, self.max_wz) <= 0.0:
            raise ValueError("periods and limits must be positive")


class CommandSmoother:
    """Call once per control step with the time and the command [vx, vy, wz]."""

    def __init__(self, config=SmoothingConfig()):
        self.config = config
        self.reset()

    def reset(self):
        self._samples = deque()    # (t, raw wz)
        self._target = 0.0
        self._wz = 0.0
        self._updated_t = None
        self._last_t = None

    def __call__(self, t, cmd):
        cfg = self.config
        vx, vy, wz = (float(v) for v in cmd)
        if vx == 0.0 and vy == 0.0 and wz == 0.0:
            self.reset()
            return np.zeros(3, dtype=np.float32)

        self._samples.append((t, wz))
        while t - self._samples[0][0] >= cfg.average_window_s - _TIME_TOL:
            self._samples.popleft()

        if self._updated_t is None or t - self._updated_t >= cfg.update_period_s - _TIME_TOL:
            mean = sum(w for _, w in self._samples) / len(self._samples)
            corrected = (mean - cfg.turn_bias) / cfg.turn_gain
            self._target = float(np.clip(corrected, -cfg.max_wz, cfg.max_wz))
            self._updated_t = t

        dt = 0.0 if self._last_t is None else t - self._last_t
        self._last_t = t
        limit = cfg.max_wz_rate * dt
        self._wz += float(np.clip(self._target - self._wz, -limit, limit))
        return np.array([vx, 0.0, self._wz], dtype=np.float32)
