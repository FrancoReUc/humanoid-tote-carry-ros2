"""Skill chain: walk up, pick with the fingers, carry along a zigzag between obstacles, walk up to a table, put down, let go, step back.
Every skill ends with a check; the next one starts from the state it leaves. Robot, table and obstacle positions are known (map)."""
import os, sys
for k, v in dict(TASK="walk", EYE="1", STRICT="0", LIMIT="180").items(): os.environ.setdefault(k, v)
import numpy as np, mujoco, fshelf as S, pick, eye
from mj import spin, DT
H = S.H; V, WMAX = float(os.environ.get("V", .42)), float(os.environ.get("WMAX", .35))
TOP2, AMP, STEPY = float(os.environ.get("TOP2", .66)), float(os.environ.get("AMP", .9)), float(os.environ.get("STEPY", 3.0))
COAST2 = float(os.environ.get('COAST2', .24)); UP = H.BARZ - .01      # m, roll-out with the load; bars higher than on the first crate
IN = .04                                                       # m, crate middle deeper than the usual .10 behind the table edge
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi

def layout(shelf_x):
    c = shelf_x - 1.25; ys = 2.4 + STEPY * np.arange(3); s = np.array([-1, 1, -1]); end = ys[-1] + 4.0
    way = [(c + AMP * k, y) for k, y in zip(s, ys)] + [(c, end - 2.0), (c, end)]            # last point: middle of the crate on the table
    return np.array(way), [(c - .15 * k, y) for k, y in zip(s, ys)]
def furnish(spec, tote_x, top):
    OLD(spec, tote_x, top); way, obs = layout(tote_x); box = mujoco.mjtGeom.mjGEOM_BOX; w = spec.worldbody
    f = spec.geom("floor"); f.size = [16, 20, .05]                # the plane is endless for contacts; this is only what is drawn
    for y in (4.0, 8.0, 12.0): w.add_light(pos=(0, y, 4.5), dir=(0, 0, -1), type=mujoco.mjtLightType.mjLIGHT_SPOT, diffuse=(.35, .35, .35), specular=(.1, .1, .1), castshadow=False, cutoff=70)
    b = w.add_body(name="table2", pos=(way[-1][0], way[-1][1] + .10 - IN, 0))
    b.add_geom(name="shelf_table2", type=box, size=(.50, .20, .01), pos=(0, 0, TOP2 - .01), rgba=(.62, .64, .66, 1))
    for i, (x, y) in enumerate(((-.47, -.17), (.47, -.17), (-.47, .17), (.47, .17))): b.add_geom(name=f"shelf_leg2_{i}", type=box, size=(.02, .02, TOP2 / 2 - .01), pos=(x, y, TOP2 / 2 - .01), rgba=(.12, .28, .55, 1))
    for i, (x, y) in enumerate(obs):
        o = w.add_body(name=f"obst{i}", pos=(x, y, 0)); o.add_geom(name=f"obst_{i}", type=box, size=(.25, .25, .45), pos=(0, 0, .45), rgba=(.45, .47, .50, 1)); o.add_geom(name=f"obst_band_{i}", type=box, size=(.252, .252, .04), pos=(0, 0, .80), rgba=(.85, .65, .10, 1), contype=0, conaffinity=0)
OLD, pick.add_shelf = pick.add_shelf, furnish

class Chain(S.Picker):
    phase, open, behind, fade, hit = "walk up", 0.0, None, 1.0, None
    def script(self):
        super().script()
        if self.open:
            for s in self.fa: a = self.fa[s]; self.sim.data.ctrl[a] = (1 - self.open) * self.sim.data.ctrl[a] + self.open * H.OPENED[s]
    def observe(self):
        d = self.sim.data
        if self.behind is not None: self.rack = d.qpos[:3] + spin(self.behind, self.yaw)      # after the pick the shelf stays where the network last knew it
        return super().observe()
    def tick(self, cmd, picking=True):
        if not self.policy and self.cam and picking: self.follow()      # without a network the camera still has to know where the crate is
        if self.policy and self.fade < 1 and picking:
            net = self.policy; self.policy = lambda o: self.fade * net(o)
            try: super().tick(cmd, picking)
            finally: self.policy = net
            self.full = self.full * self.fade
        else: super().tick(cmd, picking)
        m, d = self.sim.model, self.sim.data
        for k in range(d.ncon):
            n = [m.geom(int(g)).name or m.body(m.geom_bodyid[int(g)]).name for g in d.contact[k].geom]
            if any(x.startswith("obst") for x in n) and not any("floor" in x for x in n): self.hit = self.hit or (round(self.sim.time, 1), n)

def run(case, net=None, log=False, film=None):
    """Returns (last skill reached or 'ok', details)."""
    mass, top, _ = S.mj.GRID[case]; rng = np.random.default_rng(500 + case + S.DRAW); x = rng.uniform(1.2, 1.9)
    aside, side, turn, com, noise = rng.uniform(-.35, .35), rng.uniform(-.08, .08), rng.uniform(-.05, .05), (rng.uniform(-.03, .03), rng.uniform(-.05, .05)), rng.uniform(-.01, .01, 3)
    sim = S.mj.scene(mass, com, x, top); p = Chain(sim, net, (x, 0), 0, top); d = sim.data; crate = np.array([x, side, top + .191]); S.HOLD[:] = [float(os.environ.get('HX', .26)), 0, .94 + UP]
    d.qpos[sim.tote_adr:sim.tote_adr + 7] = [*crate, np.cos(turn / 2), 0, 0, np.sin(turn / 2)]
    p.pose_arms([.25, 0, crate[2] + H.BARZ - .10]); d.qpos[1] = -aside; mujoco.mj_forward(sim.model, d); p.eye = noise * [1, 1, 0]
    p.cam = eye.Eye(sim.model, np.random.default_rng(900 + case + S.DRAW)); p.belief = np.r_[crate, turn] + rng.uniform(-1, 1, 4) * [.05, .05, .02, .10]
    info = {}; worst = [0.0]
    def end(what): return what, dict(info, tilt=round(worst[0]), hit=p.hit, time=round(sim.time, 1))
    def step(cmd):
        """One control step with the crate in the hands; tells whether it is still there."""
        p.tick(np.array(cmd, float)); pos = p.tote()[0]; away = pos - d.qpos[:3]; worst[0] = max(worst[0], p.tilt())
        if film: film(p)
        if log and round(p.t / DT) % 50 == 0: print(f"{p.t:5.1f} {p.phase:14s} at {d.qpos[:2].round(2)} yaw {np.degrees(p.yaw):4.0f} crate rel {spin(away, -p.yaw).round(2)} tilt {p.tilt():.0f}", flush=True)
        return not (sim.fallen() or d.qpos[2] < .45 or away[2] < -.15 or np.hypot(*away[:2]) > .6 or p.tilt() > 57.3)
    # 1 walk up, 2 pick
    if not p.approach(p.belief[:3].copy(), 0.0, film, log=log): return end("walk up")
    last = p.look(5); p.start(noise); p.full[:] = 0; p.turn = np.clip(p.heading_seen() - p.facing, -.22, .22); p.noise = spin(last - p.tote()[0], -p.facing); p.phase = "pick"
    while p.t < S.BACK - 1e-6:
        if not step((0, 0, 0)): return end("pick")
    # 3 carry: back out, then follow the zigzag
    p.phase = "carry"; way, _ = layout(x)
    from0 = d.qpos[:2].copy(); t0 = p.t; push = .35              # back until the crate is clear of the shelf; push harder while nothing moves
    while (gone := -spin(np.r_[d.qpos[:2] - from0, 0], -p.facing)[0]) < .65:
        push = min(.60, push + .15 * DT) if gone < .10 + .15 * (p.t - t0 - 1) else .35
        if not step((-push, 0, np.clip(-1.0 * wrap(p.yaw - p.facing), -.2, .2))) or p.t - t0 > 15: return end("back out")
    t0 = p.t
    while p.t < t0 + 1.5 or p.t < S.BACK + 4.7:
        if not step((0, 0, 0)): return end("back out")
    p.behind = spin(p.rack - d.qpos[:3], -p.yaw); goal = way[-1]; pts = np.vstack([d.qpos[:2], way]); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    at = lambda s: np.array([np.interp(s, L, pts[:, k]) for k in (0, 1)]); s = 0.0; t0 = p.t; info["path"] = 0.0; speed = 0.0; trim = 0.0
    while d.qpos[1] < goal[1] - 1.75:                          # pure pursuit on the polyline
        q = d.qpos[:2]; g = np.linspace(s, min(s + .8, L[-1]), 40); s = g[np.argmin([np.linalg.norm(at(a) - q) for a in g])]
        speed += .02 * (float(np.linalg.norm(d.qvel[:2])) - speed); info["path"] = max(info["path"], round(float(np.linalg.norm(at(s) - q)), 2)) if q[1] > 1.2 else 0.0; aim = at(min(s + .7, L[-1])) - q; e = wrap(np.arctan2(aim[1], aim[0]) - p.yaw)
        ask = V if abs(e) < .5 else .27; trim = np.clip(trim + .3 * DT * (ask - speed), -.2, .1)
        if not step((max(.15, ask + trim + .4 * min(0, ask + .05 - speed)), 0, np.clip(1.5 * e, -WMAX, WMAX))): return end("carry")
        if p.t - t0 > 90: return end("carry")
    # 4 walk up to the table (it lies in +y), stop with the crate over it; step back and repeat when it is not
    p.phase = "to the table"; mode, coast, wait, t0, tries = "leg", COAST2, 0.0, p.t, 0; ahead = np.pi / 2
    while True:
        e = spin(np.r_[goal - d.qpos[:2], 0], -ahead); far = e[0] - .33; head = wrap(p.yaw - ahead); wait += DT; cmd = (0, 0, 0)
        if mode == "leg":
            if far > coast: cmd = (np.clip(.30 + .5 * (.32 - np.linalg.norm(d.qvel[:2])), .2, .34), 0, np.clip(1.5 * (np.clip(1.5 * e[1], -.4, .4) - head), -.35, .35))
            else: mode, wait, seen = "rest", 0.0, far
        elif mode == "rest" and wait > 2.0:
            coast = np.clip(coast + .6 * (seen - far - coast), .05, .35); cr = spin(np.r_[goal - d.qpos[:2], 0], -p.yaw)
            if log: print(f"  stands {100 * far:.0f} cm short, side {100 * cr[1]:.0f} cm, heading {np.degrees(head):.0f}")
            if -.06 < far < .08 and abs(e[1]) < .25 and abs(head) < .38: break
            mode = "back"; tries += 1
        elif mode == "back":
            cmd = (-.50, 0, np.clip(-2 * head, -.35, .35))          # straight back; the side error is taken out on the way in
            if far > min(1.9, .65 + 2.2 * abs(e[1])): mode, wait = "stand", 0.0
        elif mode == "stand" and wait > 1.6: mode = "leg"
        if not step(cmd): return end("to the table")
        if p.t - t0 > 90: return end("to the table")
    info["table tries"] = tries + 1
    # 5 put down: crate over its place, down until it stands, 6 let go
    p.phase = "put down"; over = spin(np.r_[goal - d.qpos[:2], 0], -p.yaw); spot = np.r_[d.qpos[:2], 0] + spin(np.r_[np.clip(over[0], .30, .38), np.clip(over[1], -.05, .05), 0], p.yaw)
    rest = TOP2 + .191 + H.BARZ; t0 = p.t
    while p.t - t0 < 7.5:
        S.HOLD[:2] = spin(spot - np.r_[d.qpos[:2], 0], -p.yaw)[:2]; u = p.t - t0
        if u > 1.0: S.HOLD[2] = max(rest - .012, S.HOLD[2] - .0010)
        if not step((0, 0, 0)): return end("put down")
    p.phase = "let go"; t0 = p.t
    while p.t - t0 < 1.4:
        u = p.t - t0; p.open = min(1.0, u / .8); p.fade = max(0.0, 1 - u / 1.0); S.HOLD[2] = max(rest - S.LOW, S.HOLD[2] - .0006); S.HOLD[:2] = spin(spot - np.r_[d.qpos[:2], 0], -p.yaw)[:2]
        if not step((0, 0, 0)): return end("let go")
    p.res[:] = 0; p.full[:] = 0; seen = p.frame[0] + d.qpos[:3]; p.belief = np.r_[seen, np.arctan2(p.frame[1][1, 0], p.frame[1][0, 0])]; 
    look = p.cam.crate(d, np.r_[spot[:2], TOP2 + .191, p.yaw])
    if look is not None: p.belief = np.array(look[0], float); seen = p.belief[:3].copy()
    info["seen cm"] = round(100 * float(np.linalg.norm(seen - p.tote()[0])), 1)
    p.crate = seen; before = p.tote()[0].copy(); p.reach(film, out=True)
    p.phase = "step back"; low = np.array([.25, 0, seen[2] + H.BARZ - .10])
    for k in range(150):
        p.hands(low, np.r_[d.qpos[:2], 0], S.WIDE); p.tick(np.array([-.35, 0, 0]) if k < 90 else np.zeros(3), picking=False)
        if film: film(p)
    pos = p.tote()[0]; info["off cm"] = round(100 * float(np.linalg.norm(pos[:2] - goal)), 1); info["final tilt"] = round(p.tilt(), 1); info["pushed cm"] = round(100 * float(np.linalg.norm(pos - before)), 1)
    if sim.fallen(): return end("step back")
    return end("ok" if abs(pos[2] - TOP2 - .191) < .02 and p.tilt() < 5 else "not on the table")

if __name__ == "__main__":
    print("RES", int(sys.argv[1]), *run(int(sys.argv[1]), S.Net(sys.argv[2]) if len(sys.argv) > 2 else None, log=os.environ.get("LOG", "1") == "1"))
