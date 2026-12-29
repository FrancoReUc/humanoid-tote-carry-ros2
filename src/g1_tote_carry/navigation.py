"""Aisle navigation on top of a velocity-commanded walking policy.

The controller reads the robot pose and a range scan and returns a velocity
command [vx, vy, wz] for the walking policy. It never writes to the simulation
state, so the robot moves only as far as the policy follows the command.

Sensing is SIMULATED range sensing, not a real sensor:
- rays are cast with mujoco.mj_ray against obstacle geoms only, so the robot,
  the tote and the floor are invisible to them;
- rays start at the pelvis x, y in two horizontal planes, one at pelvis height
  and one low plane, because the AGV and the pallet deck are below the pelvis;
- each hit is labelled "moving" (AGV) or "static" from the geom name, which a
  real range sensor cannot do;
- there is no noise, latency or occlusion by the carried tote;
- the robot pose is read from the simulator (perfect localization), and the
  aisle center line and width are assumed to be known from a map.
"""

import copy
import heapq
from dataclasses import dataclass, replace

import mujoco
import numpy as np

OBSTACLE_PREFIXES = ("rack_", "stock_", "pallet_", "crate_", "agv_")
MOVING_PREFIX = "agv_"
_RAY_GROUP = 5


@dataclass(frozen=True)
class NavConfig:
    goal_x: float = 5.0
    num_rays: int = 91
    half_fov_deg: float = 90.0
    max_range: float = 8.0
    low_plane_z: float = 0.135

    aisle_half_width: float = 1.005   # rack upright inner faces

    # Footprint of robot plus tote around the pelvis.
    footprint_front: float = 0.57
    footprint_back: float = 0.20
    footprint_half_width: float = 0.315

    margin: float = 0.08              # kept around static obstacles and racks
    behind: float = 0.8               # static points remembered behind the pelvis

    # Path planning: forward arcs of one step length with a change of heading.
    plan_period_s: float = 0.4
    plan_step: float = 0.2
    plan_turn_deg: float = 18.0
    plan_max_heading_deg: float = 90.0
    plan_horizon: float = 3.0
    plan_max_nodes: int = 1500
    turn_cost: float = 0.05
    center_cost: float = 0.3          # per metre walked and metre off the aisle center

    # Tracking. Every non-zero command walks at least min_speed.
    min_speed: float = 0.3
    speed: float = 0.45
    cruise_speed: float = 0.6
    pursuit_distance: float = 0.45
    heading_gain: float = 1.8
    heading_integral: float = 0.3     # makes up for the weak and biased turning of the policy
    max_wz: float = 0.8

    # Recovery when the planner above finds no way on, for example after giving
    # way has left the robot close in front of an obstacle. Tighter forward arcs
    # at a lower speed; never reverses or steps sideways.
    recovery_speed: float = 0.2
    recovery_step: float = 0.1
    recovery_turn_deg: float = 22.5   # per step: 0.79 rad/s at recovery_speed
    recovery_max_nodes: int = 4000
    recovery_exit_heading_deg: float = 30.0
    recovery_cross_gain: float = 4.0  # rad/s per metre off the recovery path

    # Giving way to a moving obstacle.
    give_way_speed: float = 0.45
    wait_clearance: float = 0.08      # footprint to the obstacle's path, needed before standing
    wait_room: float = 0.9            # stand with this much free length ahead of the footprint
    wait_max_heading_deg: float = 45.0
    moving_pad: float = 0.03          # sparse rays underestimate the width of a moving obstacle
    moving_width: float = 0.56        # assumed least width: few rays hit a distant obstacle
    moving_length: float = 1.1        # assumed length, for deciding that it has gone by
    moving_hold_s: float = 0.5
    moving_forget_s: float = 4.0      # unseen this long: gone, however slow it was
    # Give way only once the obstacle is this close ahead; inf gives way on sight.
    give_way_distance: float = np.inf
    # How far the robot keeps walking after a stop command.
    stop_distance: float = 0.0

    # Backing out when there is no way forward. reverse_speed 0 disables it.
    reverse_speed: float = 0.45
    reverse_distance: float = 0.5
    reverse_room: float = 0.3         # free length needed behind the footprint
    reverse_after_s: float = 1.0      # stopped this long with no way on
    reverse_tries: int = 3            # without getting further than before

    # Anticipating a moving obstacle: walk on if a path stays clear of where it will be.
    anticipate: bool = False
    anticipate_slack_s: float = 1.5   # the path must be clear this much earlier and later
    anticipate_speed: float = 0.45    # walked speed assumed for timing the path


def yaw_from_quat(quat):
    w, x, y, z = quat
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


@dataclass(frozen=True)
class RangeScan:
    points: np.ndarray   # (n, 2) world x, y of the hits
    moving: np.ndarray   # (n,) bool


class SimulatedRangeSensor:
    def __init__(self, model, config=NavConfig()):
        self.config = config
        # A private copy, so the geom groups used as a ray filter do not affect the simulation.
        self.model = copy.copy(model)
        self.moving_geom = np.zeros(model.ngeom, dtype=bool)
        self.model.geom_group[:] = 0
        count = 0
        for g in range(model.ngeom):
            name = model.geom(g).name
            if name.startswith(OBSTACLE_PREFIXES):
                self.model.geom_group[g] = _RAY_GROUP
                self.moving_geom[g] = name.startswith(MOVING_PREFIX)
                count += 1
        if count == 0:
            raise ValueError("the scene has no obstacle geoms")
        self.groups = np.zeros(6, dtype=np.uint8)
        self.groups[_RAY_GROUP] = 1
        half = np.radians(config.half_fov_deg)
        self.angles = np.linspace(-half, half, config.num_rays)

    def scan(self, data):
        x, y, z = data.qpos[0:3]
        yaw = yaw_from_quat(data.qpos[3:7])
        points, moving = [], []
        geom_id = np.zeros((1, 1), dtype=np.int32)
        for height in (float(z), self.config.low_plane_z):
            origin = np.array([x, y, height], dtype=np.float64)
            for angle in self.angles:
                direction = np.array([np.cos(yaw + angle), np.sin(yaw + angle), 0.0])
                dist = mujoco.mj_ray(self.model, data, origin, direction, self.groups, True, -1, geom_id)
                if dist < 0.0 or dist > self.config.max_range:
                    continue
                points.append(origin[:2] + dist * direction[:2])
                moving.append(self.moving_geom[geom_id[0, 0]])
        return RangeScan(np.array(points).reshape(-1, 2), np.array(moving, dtype=bool))


class AvoidanceNavigator:
    """States: FOLLOW, AVOID, PASS, GIVE_WAY, WAIT, RECOVER, BACK_UP, STOP, GOAL."""

    def __init__(self, model, config=NavConfig()):
        self.config = config
        self.sensor = SimulatedRangeSensor(model, config)
        self.reset()

    def reset(self):
        self.state = "FOLLOW"
        self._static = {}          # 10 cm grid cell -> (x, y)
        self._threat = None        # the moving obstacle being given way to
        self._path = None          # planned (x, y) points
        self._planned_t = -np.inf
        self._recovery = None      # committed recovery path (x, y) points
        self._recovery_index = 0
        self._backing_from = None  # where the current back-up started
        self._stuck_since = None
        self._backed = (-np.inf, 0)  # farthest x backed out from, tries there
        self._integral = 0.0       # heading error, rad s
        self._last_t = None

    def command(self, t, data):
        cfg = self.config
        x, y = float(data.qpos[0]), float(data.qpos[1])
        yaw = yaw_from_quat(data.qpos[3:7])
        if x >= cfg.goal_x or self.state == "GOAL":
            self.state = "GOAL"
            return np.zeros(3, dtype=np.float32)
        dt = 0.0 if self._last_t is None else t - self._last_t
        self._last_t = t

        scan = self.scan(data)
        for px, py in scan.points[~scan.moving]:
            # Points at the racks are part of the known map and already bound the aisle.
            if abs(py) < cfg.aisle_half_width - 0.03:
                self._static[(int(round(px * 10)), int(round(py * 10)))] = (px, py)
        self._static = {k: p for k, p in self._static.items() if p[0] > x - cfg.behind}
        static = np.array(list(self._static.values())).reshape(-1, 2)
        had_threat = self._threat is not None
        self._track(t, x, scan.points[scan.moving])
        if had_threat != (self._threat is not None):
            self._planned_t = -np.inf   # the objective changed

        pose = (x, y, yaw)
        if self._backing_from is not None:
            cmd = self._back_up(pose, static)
            if cmd is not None:
                return cmd
        if self._threat is not None:
            self._recovery = None
            return self._give_way(t, dt, pose, static)
        return self._proceed(t, dt, pose, static)

    def scan(self, data):
        """Labelled range hits used by command(); perception.SensedNavigator replaces it."""
        return self.sensor.scan(data)

    def _track(self, t, x, points):
        """Keep the extent of the moving obstacle until it has gone past the robot."""
        cfg = self.config
        threat = self._threat
        if len(points):
            front = float(points[:, 0].min())
            low, high = float(points[:, 1].min()), float(points[:, 1].max())
            if threat is None:
                # Start giving way only to an obstacle ahead; one behind is moving away.
                if float(points[:, 0].max()) < x + 0.2 or front - x > cfg.give_way_distance:
                    return
                threat = self._threat = {"low": low, "high": high, "first": (t, front), "speed": 0.0}
            threat["low"], threat["high"] = min(threat["low"], low), max(threat["high"], high)
            # The nearest face is only visible as such while it is ahead of the pelvis.
            if front > x + 0.2:
                start_t, start_x = threat["first"]
                if t - start_t > 0.5:
                    if start_x - front < 0.05:
                        threat["first"] = (t, front)   # not moving yet
                    else:
                        threat["speed"] = (start_x - front) / (t - start_t)
                threat["front"], threat["time"] = front, t
            threat["seen"] = t
        if threat is None or t - threat["seen"] < cfg.moving_hold_s:
            return
        if t - threat["seen"] > cfg.moving_forget_s:
            # A vehicle that braked has an estimated speed near zero and would
            # otherwise never be counted as gone by.
            self._threat = None
            return
        front = threat.get("front", -np.inf) - threat["speed"] * (t - threat.get("time", t))
        if front + cfg.moving_length < x - cfg.footprint_back:
            self._threat = None

    def _collides(self, pose, static, margin):
        cfg = self.config
        x, y, yaw = pose
        c, s = np.cos(yaw), np.sin(yaw)
        front, back = cfg.footprint_front + margin, cfg.footprint_back
        half = cfg.footprint_half_width + margin
        wall = cfg.aisle_half_width - margin
        for along in (-back, front):
            for across in (-half + margin, half - margin):
                if abs(y + along * s + across * c) > wall:
                    return True
        if not len(static):
            return False
        dx, dy = static[:, 0] - x, static[:, 1] - y
        along, across = c * dx + s * dy, c * dy - s * dx
        return bool(((along > -back) & (along < front) & (np.abs(across) < half)).any())

    def _footprint_y(self, y, yaw):
        """Lowest and highest y covered by robot plus tote."""
        cfg = self.config
        along = (-cfg.footprint_back * np.sin(yaw), cfg.footprint_front * np.sin(yaw))
        across = cfg.footprint_half_width * abs(np.cos(yaw))
        return y + min(along) - across, y + max(along) + across

    def _search(self, start, static, margin, done, remaining, preferred_y, allowed, config=None, blocked=None):
        """A* over forward arcs. Returns the (x, y) points to a pose where done() holds."""
        cfg = config or self.config
        turn = np.radians(cfg.plan_turn_deg)
        limit = np.radians(cfg.plan_max_heading_deg)
        queue = [(remaining(start), 0, 0.0, start, None, 0)]
        nodes, seen, count = [], set(), 1
        best = None
        while queue and len(nodes) < cfg.plan_max_nodes:
            _, _, cost, pose, parent, depth = heapq.heappop(queue)
            x, y, yaw = pose
            key = (int(round(x * 10)), int(round(y * 10)), int(round(yaw / turn)))
            if key in seen:
                continue
            seen.add(key)
            nodes.append((pose, parent))
            index = len(nodes) - 1
            if depth and done(pose):
                best = index
                break
            for change in (-turn, 0.0, turn):
                heading = yaw + change
                if abs(heading) > limit and abs(heading) >= abs(yaw):
                    continue
                middle = yaw + 0.5 * change
                nxt = (x + cfg.plan_step * np.cos(middle), y + cfg.plan_step * np.sin(middle), heading)
                if not allowed(nxt) or self._collides(nxt, static, margin):
                    continue
                if blocked is not None and blocked(nxt, depth + 1):
                    continue
                step = cfg.plan_step * (1.0 + cfg.center_cost * abs(nxt[1] - preferred_y))
                total = cost + step + (cfg.turn_cost if change else 0.0)
                heapq.heappush(queue, (total + remaining(nxt), count, total, nxt, index, depth + 1))
                count += 1
        if best is None:
            return None
        path = []
        while best is not None:
            pose, best = nodes[best]
            path.append(pose[:2])
        return np.array(path[::-1])

    def _plan(self, t, pose, static, done, remaining, preferred_y, allowed=lambda p: True):
        cfg = self.config
        if t - self._planned_t < cfg.plan_period_s:
            return
        self._planned_t = t
        self._path = None
        # Tracking errors can leave the robot inside the margin; plan out of it then.
        for margin in (cfg.margin, 0.4 * cfg.margin, 0.0):
            path = self._search(pose, static, margin, done, remaining, preferred_y, allowed)
            if path is not None:
                self._path = path
                return

    def _proceed(self, t, dt, pose, static):
        """Walk toward the goal."""
        cfg = self.config
        x, y, yaw = pose
        if self._recovery is not None:
            cmd = self._follow_recovery(pose, static)
            if cmd is not None:
                return cmd
        target = min(cfg.goal_x + 0.2, x + cfg.plan_horizon)
        fresh = t - self._planned_t >= cfg.plan_period_s
        self._plan(t, pose, static, lambda p: p[0] >= target, lambda p: max(0.0, target - p[0]), 0.0)
        if self._path is None:
            if fresh:
                self._recovery = self._plan_recovery(pose, static)
                self._recovery_index = 0
                if self._recovery is not None:
                    cmd = self._follow_recovery(pose, static)
                    if cmd is not None:
                        return cmd
            if self._stuck_since is None:
                self._stuck_since = t
            elif t - self._stuck_since >= cfg.reverse_after_s:
                cmd = self._start_back_up(pose, static)
                if cmd is not None:
                    return cmd
            self.state = "STOP"
            return np.zeros(3, dtype=np.float32)
        self._stuck_since = None
        turning = abs(yaw) > 0.3 or np.ptp(self._path[:6, 1]) > 0.15
        self.state = "AVOID" if turning else "FOLLOW"
        return self._track_path(dt, pose, cfg.speed if turning else cfg.cruise_speed)

    def _room_behind(self, pose, static):
        cfg = self.config
        x, y, yaw = pose
        c, s = np.cos(yaw), np.sin(yaw)
        end = -cfg.footprint_back - cfg.reverse_room
        half = cfg.footprint_half_width
        for across in (-half, half):
            if abs(y + end * s + across * c) > cfg.aisle_half_width:
                return False
        if not len(static):
            return True
        dx, dy = static[:, 0] - x, static[:, 1] - y
        along, across = c * dx + s * dy, c * dy - s * dx
        return not ((along > end) & (along < -cfg.footprint_back) & (np.abs(across) < half)).any()

    def _start_back_up(self, pose, static):
        cfg = self.config
        farthest, tries = self._backed
        if pose[0] > farthest + 0.3:
            farthest, tries = pose[0], 0
        if cfg.reverse_speed <= 0.0 or tries >= cfg.reverse_tries or not self._room_behind(pose, static):
            return None
        self._backed = (farthest, tries + 1)
        self._stuck_since = None
        self._backing_from = pose[:2]
        return self._back_up(pose, static)

    def _back_up(self, pose, static):
        """Walk backward, turning back toward the aisle direction, until far enough."""
        cfg = self.config
        x, y, yaw = pose
        travelled = np.hypot(x - self._backing_from[0], y - self._backing_from[1])
        if travelled >= cfg.reverse_distance or not self._room_behind(pose, static):
            self._backing_from = None
            self._recovery = None
            self._planned_t = -np.inf
            return None
        self.state = "BACK_UP"
        self._integral = 0.0
        wz = np.clip(-cfg.heading_gain * yaw, -cfg.max_wz, cfg.max_wz)
        return np.array([-cfg.reverse_speed, 0.0, wz], dtype=np.float32)

    def _plan_recovery(self, pose, static):
        """Tight forward arcs to a pose from which the normal planner finds a way on."""
        cfg = self.config
        tight = replace(cfg, plan_step=cfg.recovery_step, plan_turn_deg=cfg.recovery_turn_deg,
                        plan_max_nodes=cfg.recovery_max_nodes, plan_max_heading_deg=180.0)

        def way_on(p):
            if abs(p[2]) > np.radians(cfg.recovery_exit_heading_deg):
                return False
            target = min(cfg.goal_x + 0.2, p[0] + cfg.plan_horizon)
            return self._search(
                p, static, 0.4 * cfg.margin, lambda q: q[0] >= target,
                lambda q: max(0.0, target - q[0]), 0.0, lambda q: True,
            ) is not None

        for margin in (0.4 * cfg.margin, 0.0):
            path = self._search(
                pose, static, margin, way_on, lambda p: 0.0, 0.0, lambda p: True, config=tight,
            )
            if path is not None:
                return path
        return None

    def _follow_recovery(self, pose, static):
        """Command along the committed recovery path, or None once it is finished."""
        cfg = self.config
        x, y, yaw = pose
        path = self._recovery
        segments = np.diff(path, axis=0)
        headings = np.arctan2(segments[:, 1], segments[:, 0])
        # Advance only forward along the path, so that a curl back cannot be skipped.
        i = self._recovery_index
        while i < len(segments) and np.dot((x, y) - path[i], segments[i]) >= np.dot(segments[i], segments[i]):
            i += 1
        self._recovery_index = i
        off = np.inf if i == len(segments) else float(np.hypot(*((x, y) - path[i])))
        if off > 3.0 * cfg.recovery_step:
            self._recovery = None
            self._planned_t = -np.inf
            return None
        following = headings[min(i + 1, len(headings) - 1)]
        turn = np.angle(np.exp(1j * (following - headings[i])))
        error = np.angle(np.exp(1j * (headings[i] - yaw)))
        dx, dy = (x, y) - path[i]
        cross = dy * np.cos(headings[i]) - dx * np.sin(headings[i])   # positive: left of the path
        wz = (turn * cfg.recovery_speed / cfg.recovery_step
              + cfg.heading_gain * error - cfg.recovery_cross_gain * cross)
        self.state = "RECOVER"
        self._integral = 0.0
        return np.array([cfg.recovery_speed, 0.0, np.clip(wz, -cfg.max_wz, cfg.max_wz)], dtype=np.float32)

    def _give_way(self, t, dt, pose, static):
        """Walk out of the path of the moving obstacle and stand there."""
        cfg = self.config
        x, y, yaw = pose
        low, high = self._threat["low"], self._threat["high"]
        # Extend what was seen to the assumed width, on whichever side is unseen.
        low, high = min(low, high - cfg.moving_width), max(high, low + cfg.moving_width)
        low, high = low - cfg.moving_pad, high + cfg.moving_pad
        side = 1.0 if low + high < 0.0 else -1.0
        edge = high if side > 0.0 else low

        def gap(p):
            foot_low, foot_high = self._footprint_y(p[1], p[2])
            return (foot_low - high) if side > 0.0 else (low - foot_high)

        def stopped(p):
            """Pose where the robot ends up if told to stop at p."""
            return (p[0] + cfg.stop_distance * np.cos(p[2]), p[1] + cfg.stop_distance * np.sin(p[2]), p[2])

        def stops_free(p):
            return cfg.stop_distance == 0.0 or not self._collides(stopped(p), static, 0.5 * cfg.margin)

        if cfg.anticipate:
            cmd = self._pass_ahead(t, dt, pose, static, low, high)
            if cmd is not None:
                return cmd

        clear = gap(stopped(pose)) > cfg.wait_clearance
        if (self.state == "WAIT" and gap(pose) > 0.0) or (
                clear and abs(yaw) <= np.radians(cfg.wait_max_heading_deg)
                and stops_free(pose) and self._can_pass(stopped(pose), static)):
            self.state = "WAIT"
            return np.zeros(3, dtype=np.float32)

        heading_limit = np.radians(cfg.wait_max_heading_deg)
        wait_y = edge + side * (cfg.footprint_half_width + cfg.wait_clearance)

        def place(need_pass):
            def done(p):
                if gap(stopped(p)) <= cfg.wait_clearance + 0.02 or abs(p[2]) > heading_limit:
                    return False
                if not stops_free(p):
                    return False
                return not need_pass or self._can_pass(stopped(p), static)
            return done

        def remaining(p):
            return max(0.0, side * (wait_y - p[1]))

        def not_back(p):
            return side * (p[1] - y) > -0.1        # never head further into its path

        if t - self._planned_t >= cfg.plan_period_s:
            self._planned_t = t
            self._path = self._search(pose, static, cfg.margin, place(True), remaining, wait_y, not_back)
            if self._path is None and not clear:
                # No place leaves a way on: getting out of its path comes first.
                self._path = self._search(pose, static, 0.0, place(False), remaining, wait_y, not_back)
        if self._path is None:
            if clear:
                self.state = "WAIT"
                return np.zeros(3, dtype=np.float32)
            # Never stand in the path of the moving obstacle: keep walking out of it,
            # or back out if something static is in the way.
            ahead = (x + 0.2 * np.cos(yaw), y + 0.2 * np.sin(yaw), yaw)
            if self._collides(ahead, static, 0.0):
                cmd = self._start_back_up(pose, static)
                if cmd is not None:
                    return cmd
            self.state = "GIVE_WAY"
            return self._steer(dt, cfg.min_speed, side * heading_limit, yaw)
        self.state = "GIVE_WAY"
        return self._track_path(dt, pose, cfg.give_way_speed)

    def _pass_ahead(self, t, dt, pose, static, low, high):
        """Command along a path to the goal that the obstacle will not cross, or None."""
        cfg = self.config
        threat = self._threat
        speed = threat.get("speed", 0.0)
        if "front" not in threat or speed < 0.1:
            return None
        front = threat["front"] - speed * (t - threat["time"])
        x, y, yaw = pose
        step_s = cfg.plan_step / cfg.anticipate_speed
        half = cfg.footprint_half_width
        slack = speed * cfg.anticipate_slack_s

        def blocked(p, depth):
            foot_low, foot_high = self._footprint_y(p[1], p[2])
            if foot_low > high + cfg.wait_clearance or foot_high < low - cfg.wait_clearance:
                return False
            near = front - speed * depth * step_s
            reach = (-cfg.footprint_back * np.cos(p[2]), cfg.footprint_front * np.cos(p[2]))
            side = half * abs(np.sin(p[2]))
            return (p[0] + max(reach) + side > near - slack
                    and p[0] + min(reach) - side < near + cfg.moving_length + slack)

        target = cfg.goal_x + 0.2
        if t - self._planned_t >= cfg.plan_period_s or self.state != "PASS":
            path = self._search(
                pose, static, cfg.margin, lambda p: p[0] >= target, lambda p: max(0.0, target - p[0]),
                0.0, lambda p: True, config=replace(cfg, plan_max_nodes=cfg.recovery_max_nodes), blocked=blocked)
            if path is None:
                if self.state == "PASS":
                    self._planned_t = -np.inf
                return None
            self._path, self._planned_t = path, t
        self.state = "PASS"
        return self._track_path(dt, pose, cfg.cruise_speed)

    def _can_pass(self, pose, static):
        """True if an S-shaped walk from pose gets past every static point ahead."""
        cfg = self.config
        ahead = static[static[:, 0] > pose[0]]
        if not len(ahead):
            return True
        end = min(cfg.goal_x, float(ahead[:, 0].max()) + 0.2)
        turn = np.radians(cfg.plan_turn_deg)
        for sign in (1.0, -1.0):
            for first in range(6):
                for second in range(max(0, first - 2), first + 3):
                    x, y, yaw = pose
                    changes = [sign * turn] * first + [-sign * turn] * second
                    for i in range(40):
                        change = changes[i] if i < len(changes) else float(np.clip(-yaw, -turn, turn))
                        x += cfg.plan_step * np.cos(yaw + 0.5 * change)
                        y += cfg.plan_step * np.sin(yaw + 0.5 * change)
                        yaw += change
                        if self._collides((x, y, yaw), static, 0.5 * cfg.margin):
                            break
                        if x >= end:
                            return True
        return False

    def _track_path(self, dt, pose, speed):
        cfg = self.config
        x, y, yaw = pose
        path = self._path
        nearest = int(np.argmin(np.hypot(path[:, 0] - x, path[:, 1] - y)))
        ahead = path[nearest:]
        far = np.hypot(ahead[:, 0] - x, ahead[:, 1] - y) >= cfg.pursuit_distance
        if far.any():
            point = ahead[int(np.argmax(far))]
        else:
            # Past the end of the path: continue along its last segment.
            tail = path[-1] - path[-2]
            point = path[-1] + tail / np.linalg.norm(tail) * cfg.pursuit_distance
        heading = np.arctan2(point[1] - y, point[0] - x)
        return self._steer(dt, speed, heading, yaw)

    def _steer(self, dt, speed, heading, yaw):
        cfg = self.config
        error = heading - yaw
        self._integral = float(np.clip(self._integral + error * dt, -0.6, 0.6))
        wz = np.clip(cfg.heading_gain * error + cfg.heading_integral * self._integral, -cfg.max_wz, cfg.max_wz)
        return np.array([max(speed, cfg.min_speed), 0.0, wz], dtype=np.float32)
