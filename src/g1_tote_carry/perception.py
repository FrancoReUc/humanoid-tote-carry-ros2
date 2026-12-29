"""Navigation from a LiDAR scan, a map and a pose estimate, without ground-truth labels.

A hit that lies on the map is a rack and is dropped. The other hits are grouped
into clusters, and a cluster counts as moving once both of its ends have
travelled far enough the same way. Until then it is treated as a static obstacle.
"""

from collections import deque
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from g1_tote_carry import lidar
from g1_tote_carry.navigation import AvoidanceNavigator, NavConfig, RangeScan, yaw_from_quat

MAP_TOLERANCE = 0.12      # m, a hit this close to a mapped cell belongs to the map
CLUSTER_GAP = 0.3         # m, between neighbouring hits of one object
MIN_HITS = 3
TRACK_GATE = 0.4          # m, between the boxes of a track and its next cluster
TRACK_HOLD = 1.0          # s without a match before a track is dropped
MOTION_WINDOW = 0.8       # s of history compared against
MOTION_MIN_TIME = 0.3     # s of history before a cluster can be called moving
MOTION_DISTANCE = 0.15    # m travelled by a face within the window
FORGET_RADIUS = 0.3       # m, static memory cleared around a moving hit
SEE_THROUGH = 0.15        # m, a beam this much longer than a remembered point clears it


class OccupancyMap:
    def __init__(self, path, tolerance=MAP_TOLERANCE):
        info = yaml.safe_load(Path(path).read_text())
        image = np.array(Image.open(Path(path).parent / info["image"]).convert("L"))[::-1]
        occupied = (255 - image) / 255.0 > info.get("occupied_thresh", 0.65)
        self.resolution = float(info["resolution"])
        self.origin = np.array(info["origin"][:2], dtype=np.float64)
        reach = int(np.ceil(tolerance / self.resolution))
        grown = occupied.copy()
        rows, cols = np.nonzero(occupied)
        for dr in range(-reach, reach + 1):
            for dc in range(-reach, reach + 1):
                if np.hypot(dr, dc) * self.resolution <= tolerance:
                    r = np.clip(rows + dr, 0, grown.shape[0] - 1)
                    c = np.clip(cols + dc, 0, grown.shape[1] - 1)
                    grown[r, c] = True
        self.grid = grown

    def contains(self, points):
        """True for each (x, y) point that lies on a mapped obstacle."""
        cells = np.floor((points - self.origin) / self.resolution).astype(int)
        cols, rows = cells[:, 0], cells[:, 1]
        inside = (rows >= 0) & (rows < self.grid.shape[0]) & (cols >= 0) & (cols < self.grid.shape[1])
        out = np.zeros(len(points), dtype=bool)
        out[inside] = self.grid[rows[inside], cols[inside]]
        return out


def clusters(points, gap=CLUSTER_GAP):
    """Index arrays of groups of hits, given in scan order."""
    if not len(points):
        return []
    breaks = np.nonzero(np.hypot(*np.diff(points, axis=0).T) > gap)[0] + 1
    groups = np.split(np.arange(len(points)), breaks)
    # The scan is a full circle: the last group may continue into the first.
    if len(groups) > 1 and np.hypot(*(points[0] - points[-1])) <= gap:
        groups[0] = np.concatenate([groups.pop(), groups[0]])
    return groups


class Tracker:
    """Follows clusters over time and decides which ones move."""

    def __init__(self):
        self.tracks = []

    def update(self, t, points, vehicle=None):
        """Boolean per point: does it belong to a moving object.

        vehicle marks points the camera recognized; their cluster counts as
        moving from then on, even while it stands.
        """
        moving = np.zeros(len(points), dtype=bool)
        self.tracks = [k for k in self.tracks if t - k["seen"] <= TRACK_HOLD]
        free = list(self.tracks)
        for index in sorted(clusters(points), key=len, reverse=True):
            if len(index) < MIN_HITS:
                continue
            low, high = points[index].min(axis=0), points[index].max(axis=0)
            gaps = [np.hypot(*np.maximum(0.0, np.maximum(low - k["high"], k["low"] - high))) for k in free]
            if gaps and min(gaps) <= TRACK_GATE:
                track = free.pop(int(np.argmin(gaps)))
            else:
                track = {"history": deque(), "moving": False}
                self.tracks.append(track)
            track.update(low=low, high=high, seen=t)
            history = track["history"]
            history.append((t, low, high))
            while len(history) > 1 and t - history[1][0] >= MOTION_WINDOW:
                history.popleft()
            start_t, start_low, start_high = history[0]
            if t - start_t >= MOTION_MIN_TIME - 1e-9:
                # A view that opens or closes moves one end of a static object;
                # an object that travels moves both ends the same way. Only travel
                # along the aisle (x) counts: a small heading error in the pose
                # estimate slides everything ahead sideways.
                first, second = low[0] - start_low[0], high[0] - start_high[0]
                if first * second > 0 and min(abs(first), abs(second)) > MOTION_DISTANCE:
                    track["moving"] = True
            if vehicle is not None and vehicle[index].mean() >= 0.3:
                track["moving"] = True
            moving[index] = track["moving"]
        return moving


class SensedNavigator(AvoidanceNavigator):
    """The avoidance navigator fed by a simulated LiDAR instead of labelled rays.

    pose_source(t, data) returns the estimated (x, y, yaw) or None while there is
    no estimate yet, in which case the robot stands still.
    """

    SCAN_PERIOD = 0.1

    def __init__(self, model, map_path, config=NavConfig(), pose_source=None, seed=0, vehicle_camera=None):
        self.vehicle_camera = vehicle_camera
        self.map = OccupancyMap(map_path)
        self.lidar = lidar.PlanarLidar(model, seed)
        self.pose_source = pose_source or true_pose
        super().__init__(model, config)

    def reset(self):
        super().reset()
        self.tracker = Tracker()
        self._scan_t = -np.inf
        self._scan = RangeScan(np.zeros((0, 2)), np.zeros(0, dtype=bool))

    def command(self, t, data):
        pose = self.pose_source(t, data)
        if pose is None:
            self.state = "LOCALIZING"
            return np.zeros(3, dtype=np.float32)
        if t - self._scan_t >= self.SCAN_PERIOD - 1e-9:
            self._scan_t = t
            self._scan = self._sense(t, data, pose)
        estimated = _PoseView(pose, data.qpos[2])
        return super().command(t, estimated)

    def scan(self, data):
        return self._scan

    def _sense(self, t, data, pose):
        # The sensor is where the robot really is; its hits are placed with the estimate.
        ranges = self.lidar.scan(data, float(data.qpos[0]), float(data.qpos[1]), yaw_from_quat(data.qpos[3:7]))
        self._forget_seen_through(ranges, pose)
        hit = np.isfinite(ranges) & (ranges <= self.config.max_range)
        x, y, yaw = pose
        bearing = lidar.ANGLES[hit]
        angles = yaw + bearing
        points = np.stack([x + ranges[hit] * np.cos(angles), y + ranges[hit] * np.sin(angles)], axis=1)
        off_map = ~self.map.contains(points)
        points, bearing = points[off_map], bearing[off_map]
        vehicle = None
        if self.vehicle_camera is not None and len(points):
            vehicle = self.vehicle_camera.see(data, ranges[hit][off_map], bearing)
        # Track with the whole circle, so that objects do not look cut off at the sides.
        moving = self.tracker.update(t, points, vehicle)
        if moving.any():
            # What now moves was remembered as static while it stood or was still unproven.
            gone = points[moving]
            self._static = {k: p for k, p in self._static.items()
                            if np.hypot(*(gone - p).T).min() > FORGET_RADIUS}
        # The navigator gets static hits from ahead, and moving ones until they are behind.
        keep = np.where(moving, points[:, 0] > x - self.config.footprint_back,
                        np.abs(bearing) <= np.radians(self.config.half_fov_deg))
        return RangeScan(points[keep], moving[keep])

    def _forget_seen_through(self, ranges, pose):
        """Drop remembered points that a beam now passes: whatever stood there has left."""
        if not self._static:
            return
        x, y, yaw = pose
        keys = list(self._static)
        offsets = np.array([self._static[k] for k in keys]) - (x, y)
        bearing = np.angle(np.exp(1j * (np.arctan2(offsets[:, 1], offsets[:, 0]) - yaw)))
        beam = np.round((bearing + np.pi) / (2.0 * np.pi) * lidar.BEAMS).astype(int)
        nearby = (beam[:, None] + np.arange(-2, 3)) % lidar.BEAMS
        passes = ranges[nearby].min(axis=1) > np.hypot(*offsets.T) + SEE_THROUGH
        for key, gone in zip(keys, passes):
            if gone:
                del self._static[key]


def true_pose(t, data):
    return float(data.qpos[0]), float(data.qpos[1]), yaw_from_quat(data.qpos[3:7])


class _PoseView:
    """The part of MjData the navigator reads, with the estimated pose in it."""

    def __init__(self, pose, z):
        x, y, yaw = pose
        self.qpos = np.array([x, y, z, np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
