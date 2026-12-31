"""Head depth camera of the G1 and the crate pose from it: no marker, no colour, only the known size of the lid.
Camera: D435 mount of the G1 (torso frame), 58 deg vertical view, 47.6 deg down; noise grows with the square of the distance."""
import numpy as np, mujoco
from scipy.optimize import least_squares
MOUNT, DOWN, FOVY, W, H = np.array([.0576, .0175, .4299]), np.radians(47.6), 58.0, 212, 120
HALF, LID = .105, .01                                       # half size of the lid; lid surface above the crate origin

class Eye:
    def __init__(self, m, rng):
        self.m, self.rng, self.torso = m, rng, m.body("torso_link").id
        self.r = mujoco.Renderer(m, H, W); self.r.enable_depth_rendering()
        f = H / 2 / np.tan(np.radians(FOVY / 2)); u, v = np.meshgrid(np.arange(W) + .5 - W / 2, np.arange(H) + .5 - H / 2); self.ray = np.stack([u / f, v / f, np.ones_like(u)], -1)
        self.slip, self.turn = rng.normal(0, .003, 3), rng.normal(0, np.radians(.4), 3)      # what is left of the calibration error, fixed per run
        self.last = None
    def points(self, d):
        """Point cloud in world axes, relative to the believed pose of the torso."""
        t, Rt = d.xpos[self.torso], d.xmat[self.torso].reshape(3, 3); f = np.array([np.cos(DOWN), 0, -np.sin(DOWN)]); right = np.array([0, -1., 0]); Rc = np.stack([right, np.cross(f, right), f], 1)
        pos, Rw = t + Rt @ MOUNT, Rt @ Rc; c = mujoco.MjvCamera(); c.type = mujoco.mjtCamera.mjCAMERA_FREE; keep = self.m.vis.global_.fovy; self.m.vis.global_.fovy = FOVY
        self.r.update_scene(d, c); s = self.r.scene
        for g in s.camera: g.pos[:] = pos; g.forward[:] = Rw[:, 2]; g.up[:] = -Rw[:, 1]
        for g in s.camera:
            h = g.frustum_near * np.tan(np.radians(FOVY / 2)); g.frustum_top, g.frustum_bottom, g.frustum_center = h, -h, 0; g.frustum_width = 0
        z = self.r.render().copy(); self.m.vis.global_.fovy = keep
        z = z + self.rng.normal(0, 1, z.shape) * .004 * z ** 2 + self.rng.normal(0, 1, (H // 10, W // 10 + 1)).repeat(10, 0).repeat(10, 1)[:, :W] * .002 * z ** 2
        ok = (z > .17) & (z < 3) & (self.rng.random(z.shape) > .03); p = self.ray[ok] * z[ok][:, None]
        from scipy.spatial.transform import Rotation as R
        return pos + self.slip + (p @ R.from_rotvec(self.turn).as_matrix().T) @ Rw.T
    def crate(self, d, guess, reach=.30):
        """Crate origin and heading near a rough guess, or None when the lid is not in view."""
        p = self.points(d); q = p[(np.hypot(*(p[:, :2] - guess[:2]).T) < reach) & (np.abs(p[:, 2] - guess[2] - LID) < .15)]
        if len(q) < 60: return None
        h, e = np.histogram(q[:, 2], np.arange(q[:, 2].min(), q[:, 2].max() + .012, .006)); h = h + np.r_[h[1:], 0]
        big = np.nonzero(h > max(50, .25 * h.max()))[0]
        if not len(big): return None
        top = e[big[-1]] + .006; q = q[np.abs(q[:, 2] - top) < .012]; top = np.median(q[:, 2]); q = q[np.abs(q[:, 2] - top) < .010]; level = q
        cell = np.round((q[:, :2] - guess[:2]) / .01).astype(int) + 40; img = np.zeros((81, 81)); np.add.at(img, tuple(cell[(cell >= 0).all(1) & (cell < 81).all(1)].T), 1); full = img > 0
        from scipy import ndimage as nd
        full = nd.binary_opening(nd.binary_closing(full, np.ones((3, 3))), np.ones((6, 6))); lab, n = nd.label(full)      # the thin bars go, the lid stays
        if not n: return None
        k = 1 + np.argmax(nd.sum(full, lab, range(1, n + 1))); on = lab == k; keep = (cell >= 0).all(1) & (cell < 81).all(1); q = q[keep][on[tuple(cell[keep].T)]]
        if len(q) < 50: return None
        def edges(x):
            c, s = np.cos(x[2]), np.sin(x[2]); a = (q[:, :2] - x[:2]) @ np.array([[c, -s], [s, c]]); out = np.maximum(np.abs(a) - HALF, 0).max(1)
            return a, out
        def cost(x):
            a, out = edges(x); lo, hi = np.percentile(a, 1, axis=0), np.percentile(a, 99, axis=0); return np.r_[(lo + HALF - .003), (hi - HALF + .003), 3 * np.sqrt(np.mean(out ** 2)), .02 * (x[2] - guess[3])]
        fits = [least_squares(cost, [*q[:, :2].mean(0), b], loss="soft_l1", f_scale=.01, diff_step=1e-3) for b in np.r_[guess[3], -.6, -.3, 0, .3, .6]]
        def side(x):
            """Share of the points beside the lid that lie where the bars are; the lid is square, so only the bars tell the heading."""
            c, s_ = np.cos(x[2]), np.sin(x[2]); a = np.abs((level[:, :2] - x[:2]) @ np.array([[c, -s_], [s_, c]])); bar, front = ((a[:, 1] > HALF + .008) & (a[:, 1] < HALF + .07) & (a[:, 0] < HALF)).sum(), ((a[:, 0] > HALF + .008) & (a[:, 0] < HALF + .07) & (a[:, 1] < HALF)).sum(); return (bar - front) / (bar + front + 20)
        low = min(f.cost for f in fits); tries = [(np.r_[f.x[:2], f.x[2] + k * np.pi / 2], f.cost) for f in fits if f.cost < 1.5 * low + 1e-4 for k in (-1, 0, 1)]
        x, c = min(((x, c) for x, c in tries if abs(x[2]) < 1.2), key=lambda t: t[1] / (low + 1e-4) - 6 * side(t[0]) + .5 * abs(t[0][2] - guess[3]))
        return np.r_[x[:2], top - LID, x[2]], c, len(q)

def track(self, d, pos, Rm):
    """Follow the lid from its last pose while it is lifted and carried: plane first, then the square inside the plane."""
    p = self.points(d); pos, Rm = pos.copy(), Rm.copy()
    for wide in (.045, .025, .015, .012):
        a = (p - pos) @ Rm; q = p[(np.abs(a[:, :2]) < HALF + .015).all(1) & (np.abs(a[:, 2] - LID) < wide)]
        if len(q) < 150: return None
        c = q.mean(0); n = np.linalg.svd(q - c, full_matrices=False)[2][2]; n = n * np.sign(n[2])
        x = Rm[:, 0] - n * (Rm[:, 0] @ n); x /= np.linalg.norm(x); Rm = np.stack([x, np.cross(n, x), n], 1)
        pos = pos + n * ((c - pos) @ n - LID); b = (q - pos) @ Rm[:, :2]; side, front = b[np.abs(b[:, 0]) > .04, 1], b[np.abs(b[:, 1]) < .09, 0]      # side edges away from the bars
        if len(side) < 60 or len(front) < 60: return None
        lo, hi = np.array([np.percentile(front, 1), np.percentile(side, 1)]), np.array([np.percentile(front, 99), np.percentile(side, 99)])
        pos = pos + Rm[:, :2] @ np.clip((lo + hi) / 2, -.03, .03)
    b = (q - pos) @ Rm[:, :2]; near = b[(b[:, 0] < np.percentile(b[:, 0], 12)) & (np.abs(b[:, 1]) < .085)]
    turn = 0.0
    if len(near) > 15:                                       # direction of the edge closest to the robot
        cols = np.round(near[:, 1] / .012).astype(int); e = np.array([[k * .012, b[np.round(b[:, 1] / .012).astype(int) == k, 0].min()] for k in np.unique(cols)])
        if len(e) > 6: turn = np.clip(-np.polyfit(e[:, 0], e[:, 1], 1)[0], -.05, .05) * .3
    c, s = np.cos(turn), np.sin(turn); return pos, Rm @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
Eye.track = track
