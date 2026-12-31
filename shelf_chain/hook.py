"""Crate with a horizontal bar on each side, taken from below with the palms up and the fingers closed around the bars."""
import os
import fingers as F, mj, palmup, numpy as np, mujoco
from scipy.spatial.transform import Rotation as R
E = lambda k, v: float(os.environ.get(k, v))
HANDY, BARZ, BARR, PITCH = E("HANDY", .19), E("BARZ", .01), E("BARR", .012), np.radians(E("PITCH", 12))
YAWIN = np.radians(E("YAWIN", 33))
PREF = np.r_[-.6, .45, .6, .3, -.9, .4, 0]; PREF = np.r_[PREF, PREF * [1, -1, -1, 1, -1, 1, -1]]
ROLLMIN = .2
LOADMAX = np.r_[np.full(3, .10), np.full(3, .04)]
CURL = E('CURL', 1.0)
BAR = (.075, .06)
OPENED = {s: k * np.array([0, -.70, 0, 0, 0, 0, 0]) for s, k in (("left", 1), ("right", -1))}
SHUT = {s: k * np.array([0, 1.0, 1.2, -1.5, -1.7, -1.5, -1.7]) for s, k in (("left", 1), ("right", -1))}

def edit(spec, mass, com):
    F.edit(spec, mass, com)
    tote = spec.body("tote")
    for g in list(tote.geoms):
        if g.name.startswith(("tote_grip", "tote_disc", "tote_top", "tote_foot")): spec.delete(g)
    dark = dict(rgba=(.2, .2, .2, 1), friction=(1, .005, .0001), mass=0)
    for s in (1, -1):                                    # bars turned like the hands; a post carries the inner end
        c, u = np.array([0, s * HANDY, BARZ]), np.array([np.sin(YAWIN), s * np.cos(YAWIN), 0])
        a, b = c - u * BAR[0], c + u * BAR[1]
        tote.add_geom(name=f"tote_grip_{s}", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=(BARR, 0, 0), fromto=[*a, *b], condim=4, **dark)
        tote.add_geom(name=f"tote_disc_{s}", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=(.02, 0, 0), fromto=[*b, *(b + u * .006)], condim=4, **dark)
        root = np.array([a[0], s * .10, BARZ])
        if np.linalg.norm(a - root) > .01: tote.add_geom(name=f"tote_foot_{s}", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=(.009, 0, 0), fromto=[*root, *a], **dark)
F.cm.edit = edit

class Hands:
    """Wrist poses for the bar grasp, all relative to the bar centre between the hands."""
    def __init__(self, m, wrists):
        self.rot = palmup.orientation(m, wrists, PITCH); self.rot = [R.from_euler('z', k * YAWIN) * q for k, q in zip((-1, 1), self.rot)]; d = mujoco.MjData(m); self.off = []
        for s, w, r in zip(("left", "right"), wrists, self.rot):
            for f, v in zip(F.FINGERS, SHUT[s]): d.qpos[m.joint(f"{s}_hand_{f}").qposadr[0]] = v
            mujoco.mj_forward(m, d); Rw = d.xmat[w].reshape(3, 3)
            pts = [d.geom_xpos[m.geom(f"{s}_finger_{f}").id] for f in ("index_0", "index_1", "middle_0", "middle_1", "thumb_1", "thumb_2")]
            local = Rw.T @ (np.mean(pts, 0) - d.xpos[w]); self.off.append(r.apply(local))
        self.off = np.array(self.off)                       # wrist -> middle of the closed hand
    def wrists(self, bar, half=HANDY): return bar + mj.SIDES * half - self.off

def solve(p, frame, rot, gain=.04, ki=0.0):
    """One step of the arm command: wrist poses first, elbows away from the body with what is left."""
    d, m = p.sim.data, p.sim.model; q = d.qpos[p.adr]; new = p.arm.copy(); lim = p.lim.copy(); lim[1, 0], lim[8, 1] = ROLLMIN, -ROLLMIN
    for s, b in enumerate(p.wrists):
        c = slice(7 * s, 7 * s + 7); jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv)); mujoco.mj_jacBody(m, d, jp, jr, b)
        jp, jr, lag = jp[:, p.dof[c]], jr[:, p.dof[c]], p.arm[c] - q[c]
        err = (R.from_euler("z", frame) * rot[s] * R.from_matrix(d.xmat[b].reshape(3, 3)).inv()).as_rotvec()
        miss = np.r_[p.target[s] - d.xpos[b], .1 * err]                       # steady error under load, integrated slowly
        if ki: p.load[s] = np.clip(p.load[s] + ki * miss, -LOADMAX, LOADMAX)
        e, A = miss + p.load[s] - np.r_[jp @ lag, .1 * (jr @ lag)], np.vstack([jp, .1 * jr])
        P = A.T @ np.linalg.inv(A @ A.T + 3e-4 * np.eye(6)); new[c] += np.clip(P @ e + (np.eye(7) - P @ A) @ (.05 * (PREF[c] - p.arm[c])), -gain, gain)
    p.arm = np.clip(new, lim[:, 0], lim[:, 1])

if __name__ == "__main__":
    import sys
    from PIL import Image
    TOP = E('TOP', .76); mass = float(sys.argv[1]); film = len(sys.argv) > 2; LOW, IN, PALM = E("LOW", .035), E("IN", 0.0), E("PALM", .03); gap = E("GAP", .30)
    sim = mj.scene(mass, (E("CX", .02), .02), gap, TOP); p = mj.Shelf(sim, None, (gap, 0), 0, TOP); m, d = sim.model, sim.data
    h = Hands(m, p.wrists); print("wrist to grip", h.off.round(3).tolist())
    fa = {s: [m.actuator(f"{s}_hand_{f}").id for f in F.FINGERS] for s in ("left", "right")}
    root = np.array([0, 0, .79, 1, 0, 0, 0]); tote = np.array([gap, 0, TOP + .191]); d.qpos[sim.tote_adr:sim.tote_adr + 7] = [*tote, 1, 0, 0, 0]
    p.arm = PREF.copy(); waist = p.qi[19:22]; bar = tote + [0, 0, BARZ]
    d.qpos[:7] = root; d.qpos[waist] = 0
    for s in fa:
        for f, v in zip(F.FINGERS, OPENED[s]): d.qpos[m.joint(f"{s}_hand_{f}").qposadr[0]] = v
    for _ in range(150):
        p.target = h.wrists(bar - [IN, 0, LOW]); d.qpos[p.adr] = p.arm; mujoco.mj_forward(m, d); solve(p, 0.0, h.rot)
    d.qpos[p.adr] = p.arm; d.qvel[:] = 0; mujoco.mj_forward(m, d)
    r = mujoco.Renderer(m, 480, 640); o = mujoco.MjvOption(); ims = []
    for g in range(m.ngeom):
        if (m.geom(g).name or "").startswith(("tote_rim", "tote_crate")): m.geom_rgba[g, 3] = .3
    for k in range(450):
        t = k * .02; u = np.clip((t - .5) / 1.2, 0, 1); close = np.clip((t - 1.8) / .6, 0, 1); lift = np.clip(.08 * (t - 2.6), 0, .15)
        shake = np.array([.05 * np.sin(6 * (t - 5)), 0, .03 * np.sin(9 * (t - 5))]) if t > 5 else 0
        p.target = h.wrists(bar + [-(1 - u) * IN, 0, lift - (1 - u) * LOW + u * PALM] + shake)
        d.qpos[:7] = root; d.qvel[:6] = 0; mujoco.mj_forward(m, d); solve(p, 0.0, h.rot); d.ctrl[p.ids] = np.r_[mj.sc.DEFAULT_ANGLES[:15], p.arm]
        for s in fa: d.ctrl[fa[s]] = (1 - close) * OPENED[s] + close * SHUT[s]
        for _ in range(mj.SUB): d.qpos[:7] = root; d.qpos[waist] = 0; d.qvel[p.vi[12:15]] = 0; d.qvel[:6] = 0; mujoco.mj_step(m, d)
        if film and k in (3, 88, 128, 245):
            c = mujoco.MjvCamera(); c.lookat[:] = d.xpos[p.wrists[0]] + [.08, 0, .05]; c.distance, c.azimuth, c.elevation = .5, 250, -8; r.update_scene(d, c, o); ims.append(Image.fromarray(r.render()))
        if k % 25 == 0 or k == 449:
            pos, _ = p.tote(); w = np.array([d.xpos[b] for b in p.wrists]); g = w + h.off
            names = [sorted((m.geom(int(x)).name or m.body(m.geom_bodyid[int(x)]).name) for x in c.geom) for c in d.contact]
            on = sorted({n[0].replace("left_", "") for n in names if any("tote" in x for x in n) and "left" in n[0]})
            on += ["SHELF:" + n[0] for n in names if any("shelf" in x for x in n) and not any("tote" in x for x in n)][:2]
            q = d.qpos[p.adr]; on.append("sag " + str((p.arm - q)[:7].round(2).tolist()) if k in (75, 225) else "")
            print(f"{t:.1f} bar-hands {(pos + [0, 0, BARZ] - g.mean(0)).round(3)} lifted {pos[2] - tote[2]:.3f} (hands {lift if t<5 else 0:.2f}) tilt {p.tilt():.0f} err {100 * np.linalg.norm(p.target - w, axis=1).max():.1f} left touches {on}")
    if film:
        s = Image.new("RGB", (1280, 960)); [s.paste(x, (640 * (i % 2), 480 * (i // 2))) for i, x in enumerate(ims)]; s.save("rl/grip.png")
