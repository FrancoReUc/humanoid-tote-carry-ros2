"""Fleet coordination: the AGV brakes while the humanoid is in its lane ahead.

A fleet manager knows where its vehicles and the humanoid are, so the vehicle can
yield instead of leaving all the avoiding to the robot. The robot keeps its own
perception: this only covers vehicles that belong to the fleet.
"""

import numpy as np

from g1_tote_carry.navigation import NavConfig


class Fleet:
    """Drives one AGV along -x; `robot_pose` returns the reported (x, y, yaw)."""

    def __init__(self, layout, robot_pose, yield_distance=2.5, pass_behind=0.6,
                 half_width=0.28, brake=1.0, accelerate=0.5):
        self.layout, self.robot_pose = layout, robot_pose
        self.yield_distance, self.pass_behind = yield_distance, pass_behind
        self.half_width, self.brake, self.accelerate = half_width, brake, accelerate
        self.footprint = NavConfig()
        self.reset()

    def reset(self):
        self.t, self.x, self.speed, self.stopped_s = 0.0, self.layout.agv_x0, 0.0, 0.0

    def must_yield(self):
        """True while the robot and tote overlap the lane, from just behind the AGV centre to ahead."""
        pose = self.robot_pose()
        if pose is None:
            return True     # unknown position: do not move towards it
        x, y, yaw = pose
        f = self.footprint
        along = (-f.footprint_back * np.sin(yaw), f.footprint_front * np.sin(yaw))
        across = f.footprint_half_width * abs(np.cos(yaw))
        low, high = y + min(along) - across, y + max(along) + across
        in_lane = high > self.layout.agv_y - self.half_width and low < self.layout.agv_y + self.half_width
        return in_lane and -self.pass_behind < self.x - x < self.yield_distance
    def state(self, t):
        """Position and velocity of the AGV at time t, which must not go back."""
        if t < self.t:
            self.reset()
        dt, self.t = t - self.t, t
        layout = self.layout
        if t <= layout.agv_delay_s or self.x <= layout.agv_end_x:
            self.speed = 0.0
        else:
            target = 0.0 if self.must_yield() else layout.agv_speed
            step = (self.brake if target < self.speed else self.accelerate) * dt
            self.speed += float(np.clip(target - self.speed, -step, step))
            if target == 0.0:
                self.stopped_s += dt
        self.x = max(layout.agv_end_x, self.x - self.speed * dt)
        return self.x, -self.speed
