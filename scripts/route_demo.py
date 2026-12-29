"""G1 carrying the tote along a zigzag route with six corners, boxes and AGVs.

The scene is the warehouse scene without racks, with walls 3 m apart along the
route. On each straight leg the usual sensed navigator (LiDAR and camera) runs in
the leg's own frame, as if it were a straight aisle; corners are walked by pure
pursuit of the centreline. The AGVs of a leg start when the robot enters it. The
pose is the true one. --empty removes boxes and AGVs.
"""

import argparse
import copy
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import eval_agv_avoidance as ev  # noqa: E402
import eval_sensed as sensed_eval  # noqa: E402
from g1_tote_carry import perception, vehicle_camera  # noqa: E402
from g1_tote_carry import policy_interface as pi  # noqa: E402
from g1_tote_carry import sonic_task as st  # noqa: E402
from g1_tote_carry.navigation import yaw_from_quat  # noqa: E402

SCENE = ROOT / "assets" / "warehouse_route_scene.xml"
ROUTE = np.array([(0, 0), (4, 0), (4, 6), (12.6, 6), (12.6, 0), (22.2, 0), (22.2, 7.8), (32.2, 7.8)], dtype=float)
HALF_WIDTH = 1.5
LOOKAHEAD = 0.7
SPEED = 0.45
CORNER = 0.9          # this close to a turn point the centreline follower takes over
LANE = 0.45           # AGV lanes either side of the centreline
WALL_FACE = HALF_WIDTH - 0.04
# (leg, X along it, Y across it, half size x, half size y)
BOXES = ((1, 2.3, 0.75, 0.2, 0.3), (1, 3.9, -0.75, 0.2, 0.3), (4, 7.6, 1.05, 0.2, 0.2),
         (5, 2.4, -0.75, 0.2, 0.3), (5, 4.9, 0.75, 0.2, 0.3))
PALLET = (3, 3.0, 0.75)
# (leg, lane, speed m/s, delay s after the robot enters the leg)
AGVS = ((2, 1, 0.6, 1.0), (2, -1, 0.6, 7.0), (4, -1, 0.5, 1.0), (6, 1, 0.6, 1.0), (6, -1, 0.6, 7.0))


def wall_points(side):
    """The route offset sideways by HALF_WIDTH (+1 left, -1 right), mitred at the corners."""
    heading = np.diff(ROUTE, axis=0)
    heading /= np.linalg.norm(heading, axis=1)[:, None]
    normal = np.stack([-heading[:, 1], heading[:, 0]], axis=1)
    before = np.vstack([normal[:1], normal])
    after = np.vstack([normal, normal[-1:]])
    after[0], before[-1] = 0.0, 0.0
    before[0] = normal[0]
    after[-1] = 0.0
    points = ROUTE + side * HALF_WIDTH * (before + after)
    points[0] = ROUTE[0] + side * HALF_WIDTH * normal[0] - 1.0 * heading[0]
    points[-1] = ROUTE[-1] + side * HALF_WIDTH * normal[-1] + 1.0 * heading[-1]
    return points


class Leg:
    """One straight piece of the route: its frame has X along it and Y to the left."""

    def __init__(self, index):
        self.index, self.start, self.end = index, ROUTE[index], ROUTE[index + 1]
        self.length = float(np.linalg.norm(self.end - self.start))
        self.along = (self.end - self.start) / self.length
        self.across = np.array([-self.along[1], self.along[0]])
        self.heading = float(np.arctan2(self.along[1], self.along[0]))

    def local(self, point):
        offset = np.asarray(point) - self.start
        return offset @ self.along, offset @ self.across

    def world(self, x, y):
        return self.start + np.multiply.outer(x, self.along) + np.multiply.outer(y, self.across)


class WallMap:
    """The known map in a leg's frame: which hits are walls."""

    def __init__(self, leg, tolerance=0.12):
        self.leg, self.tolerance = leg, tolerance
        sides = [wall_points(side) for side in (1, -1)]
        self.a = np.concatenate([p[:-1] for p in sides])
        self.b = np.concatenate([p[1:] for p in sides])

    def contains(self, points):
        world = self.leg.world(points[:, 0], points[:, 1])
        ab = self.b - self.a
        t = np.clip(((world[:, None] - self.a) * ab).sum(-1) / (ab * ab).sum(-1), 0.0, 1.0)
        distance = np.linalg.norm(world[:, None] - (self.a + t[..., None] * ab), axis=-1)
        return distance.min(axis=1) < self.tolerance


def quat(heading):
    return f"{np.cos(heading / 2):.6f} 0 0 {np.sin(heading / 2):.6f}"


def write_scene(obstacles):
    tree = ET.parse(ev.AGV_SCENE)
    world = tree.getroot().find("worldbody")
    for child in list(world):
        name = child.get("name") or ""
        if name.startswith(("rack_", "stock_", "ceiling_", "aisle_")):
            world.remove(child)
        elif name == "floor":
            child.set("size", "45 25 0.05")
    for side, label in ((1, "left"), (-1, "right")):
        points = wall_points(side)
        for i, (a, b) in enumerate(zip(points[:-1], points[1:])):
            middle, half = (a + b) / 2, np.abs(b - a) / 2 + 0.04
            ET.SubElement(world, "geom", name=f"rack_wall_{label}_{i}", type="box", material="rack_blue"
                          if any(m.get("name") == "rack_blue" for m in tree.getroot().find("asset")) else "crate_batten",
                          size=f"{half[0]:.3f} {half[1]:.3f} 0.45", pos=f"{middle[0]:.3f} {middle[1]:.3f} 0.45")
    agv = next(c for c in world if c.get("name") == "agv")
    pallet = next(c for c in world if c.get("name") == "pallet")
    world.remove(agv)
    if obstacles:
        leg = Leg(PALLET[0])
        pallet.set("pos", "{:.3f} {:.3f} 0".format(*leg.world(PALLET[1], PALLET[2])))
        pallet.set("quat", quat(leg.heading))
        for i, (index, x, y, hx, hy) in enumerate(BOXES):
            leg = Leg(index)
            body = ET.SubElement(world, "body", name=f"box_{i}", quat=quat(leg.heading),
                                 pos="{:.3f} {:.3f} 0".format(*leg.world(x, y)))
            ET.SubElement(body, "geom", name=f"crate_box_{i}", type="box", material="crate_panel",
                          size=f"{hx} {hy} 0.45", pos="0 0 0.45")
    else:
        pallet.set("pos", "60 60 0")
    # The first AGV keeps the names the base simulation expects; unused ones are parked far away.
    for i, (index, lane, *_) in enumerate(AGVS):
        leg = Leg(index)
        body = copy.deepcopy(agv)
        prefix = "agv" if i == 0 else f"agv_{i}"
        body.set("name", prefix)
        body.set("quat", quat(leg.heading))
        origin = leg.world(0.0, lane * LANE) if obstacles else np.array([60.0 + 2 * i, -60.0])
        body.set("pos", "{:.3f} {:.3f} 0".format(*origin))
        for element in body:
            if element.tag == "joint":
                element.set("name", f"{prefix}_slide")
            elif element.tag == "geom":
                element.set("name", element.get("name").replace("agv_", f"{prefix}_", 1))
        world.append(body)
    tree.write(SCENE)


class RouteSimulation(ev.AgvCarrySimulation):
    """Every AGV drives down its leg, from the far end, once the robot is on that leg."""

    def __init__(self, layout):
        self.entered = {}         # leg -> time the robot got there
        self.sliders = []
        super().__init__(layout)
        m = self.model
        # The base class moves the pallet and first AGV to the layout; keep the scene's places.
        tree = ET.parse(SCENE).getroot().find("worldbody")
        for name in ("pallet", "agv"):
            position = next(c for c in tree if c.get("name") == name).get("pos").split()
            m.body_pos[m.body(name).id] = [float(v) for v in position]
        for i in range(len(AGVS)):
            joint = m.joint("agv_slide" if i == 0 else f"agv_{i}_slide").id
            self.sliders.append((int(m.jnt_qposadr[joint]), int(m.jnt_dofadr[joint])))

    def set_agv(self, t):
        for (adr, dof), (index, _, speed, delay) in zip(self.sliders, AGVS):
            start, end = Leg(index).length + 0.6, -0.8
            run = max(0.0, t - self.entered[index] - delay) if index in self.entered else 0.0
            x = max(end, start - speed * run)
            self.data.qpos[adr], self.data.qvel[dof] = x, -speed if run > 0 and x > end else 0.0


class Follower:
    """Pure pursuit of the route's centreline."""

    def __init__(self):
        self.lengths = np.linalg.norm(np.diff(ROUTE, axis=0), axis=1)
        self.total = float(self.lengths.sum())
        self.s = 0.0

    def point(self, s):
        start = 0.0
        for a, b, length in zip(ROUTE[:-1], ROUTE[1:], self.lengths):
            if s <= start + length:
                return a + (b - a) * (s - start) / length
            start += length
        return ROUTE[-1]

    def command(self, d):
        here = d.qpos[:2]
        # Progress only moves forward, searched just ahead of where it was.
        near = np.linspace(self.s, min(self.s + 2.0, self.total), 41)
        self.s = float(near[np.argmin([np.linalg.norm(self.point(s) - here) for s in near])])
        target = self.point(min(self.s + LOOKAHEAD, self.total))
        error = np.angle(np.exp(1j * (np.arctan2(*(target - here)[::-1]) - yaw_from_quat(d.qpos[3:7]))))
        return np.array([SPEED, 0.0, np.clip(2.0 * error, -0.8, 0.8)], dtype=np.float32)


class NearestVehicleNavigator(perception.SensedNavigator):
    """Gives way to the nearest moving object only.

    The base navigator keeps one box around every moving hit, so two vehicles in
    different lanes looked like one as wide as the aisle.
    """

    def _track(self, t, x, points):
        # Only what is inside this corridor: past a corner the next one is in sight,
        # and a pallet seen there is not something to wait for.
        points = points[(points[:, 0] > x - self.config.footprint_back)
                        & (np.abs(points[:, 1]) < self.config.aisle_half_width)]
        if len(points):
            first = points[np.argmin(points[:, 0])]
            order = points[np.argsort(points[:, 1])]
            groups = np.split(order, np.nonzero(np.diff(order[:, 1]) > 0.2)[0] + 1)
            near = next(g for g in groups if g[:, 1].min() <= first[1] <= g[:, 1].max())
            points = near[near[:, 0] < first[0] + 1.2]
            threat = self._threat
            if threat is not None and (points[:, 1].max() < threat["low"] - 0.1
                                       or points[:, 1].min() > threat["high"] + 0.1):
                self._threat = None          # a different vehicle, in another lane
        super()._track(t, x, points)


def leg_navigator(model, leg):
    """The sensed navigator of a straight aisle, placed on this leg."""
    config = st.nav_config(goal_x=leg.length, aisle_half_width=WALL_FACE)

    def pose(t, data):
        x, y = leg.local(data.qpos[:2])
        yaw = yaw_from_quat(data.qpos[3:7]) - leg.heading
        return float(x), float(y), float(np.angle(np.exp(1j * yaw)))

    navigator = NearestVehicleNavigator(model, sensed_eval.MAP, config, pose_source=pose,
                                        vehicle_camera=vehicle_camera.VehicleCamera(model))
    navigator.map = WallMap(leg)
    return navigator


def walk(obstacles=True, record_every=10, seconds=420.0):
    es = sensed_eval.es
    write_scene(obstacles)
    original, ev.AGV_SCENE = ev.AGV_SCENE, SCENE
    try:
        sim = RouteSimulation(ev.Layout("route"))
    finally:
        ev.AGV_SCENE = original
    es.apply_gains(sim)
    sim.reset()
    d = sim.data
    task = st.SonicTask(es.sc.SonicController(es.DEFAULT_MODELS))
    task.reset(d.qpos[:36])
    monitor, follower = ev.CollisionMonitor(sim.model, d), Follower()
    legs = [Leg(i) for i in range(len(ROUTE) - 1)]
    current, navigator, state = 0, None, "CORNER"
    frames, log, done = [], [], False
    for i in range(int(seconds / pi.CONTROL_DT)):
        follow = follower.command(d)          # also tracks progress along the route
        leg = legs[current]
        x, y = leg.local(d.qpos[:2])
        last = current == len(legs) - 1
        if x > leg.length - CORNER and not last:
            current, navigator = current + 1, None
            leg = legs[current]
            x, y = leg.local(d.qpos[:2])
        sim.entered.setdefault(current, sim.time) if x > -CORNER else None
        turning = np.abs(np.angle(np.exp(1j * (yaw_from_quat(d.qpos[3:7]) - leg.heading))))
        if navigator is None and x > CORNER - 0.3 and turning < 0.45 and obstacles:
            navigator = leg_navigator(sim.model, leg)
        if navigator is None:
            cmd, state = follow, "CORNER"
        else:
            cmd, state = navigator.command(sim.time, d), navigator.state
            if state == "GOAL":
                navigator, cmd, state = None, follow, "CORNER"
        targets = task.targets(d.qpos[:36], d.qvel[6:35], d.sensordata[sim.gyro:sim.gyro + 3], d.qpos[3:7], cmd)
        es.step_sonic(sim, targets, monitor)
        if i % record_every == 0:
            frames.append((sim.time, d.qpos.copy(), current, state))
        if i % 100 == 0:
            log.append((round(sim.time, 1), current + 1, round(float(x), 2), round(float(y), 2), state))
        if sim.fallen():
            break
        if follower.s > follower.total - 0.3:
            done = True
            break
    summary = monitor.summary()
    events = [(e["t"], e["actor"], e["obstacle"]) for e in summary["collision_events"][:6]]
    result = dict(done=done, fell=sim.fallen(), time_s=round(sim.time, 1), progress_m=round(follower.s, 1),
                  route_m=round(follower.total, 1), leg=current + 1, contacts=summary["collision_count"], events=events)
    return sim, frames, result, log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--empty", action="store_true")
    args = parser.parse_args()
    sensed_eval.single_thread()
    _, _, result, log = walk(obstacles=not args.empty)
    for row in log[::2]:
        print("LOG", *row)
    print("RESULT", result)


if __name__ == "__main__":
    main()
