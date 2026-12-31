"""Finger grasp with the robot on its own legs: palms under the bars, close, lift, step back, turn, walk."""
import os, sys, json
os.environ.setdefault("PALM", ".02"); os.environ.setdefault("YAWIN", "14")
import hook as H, fingers as F, mj, numpy as np, mujoco
from mj import spin, DT, vmp
RAISE, TOUCH, GRASP, LIFT, BACK = .6, 1.8, 1.9, 2.7, 5.6      # s: hands rise, touch, fingers close, lift, step back
mj.CLOSE, mj.SHUT, mj.LIFT = RAISE, TOUCH, LIFT
LOW, PALM, RISE = .035, .02, float(os.environ.get('RISE', .04)); KI = float(os.environ.get('KI', .01)); GRIP = float(os.environ.get('GRIP', .65))
HOLD = np.array([float(os.environ.get('HX', .32)), 0, float(os.environ.get('HZ', .94))])                                 # bar middle while walking: ahead of the pelvis, above the floor
MASSES, TOPS, GAPS = (1.0, 2.5, 4.0, 6.0), tuple(eval(os.environ.get('TOPS', '(.64,.67,.70,.73)'))), tuple(eval(os.environ.get('GAPS', '(.30,.32,.34)')))
mj.GRID[:] = [(m, t, g) for m in MASSES for t in TOPS for g in GAPS]

FJ = [f"{s}_hand_{f}" for s in ("left", "right") for f in F.FINGERS]                      # order of the finger actions
ISAAC = [f"{s}_hand_{f}" for g in (("index_0", "middle_0", "thumb_0"), ("index_1", "middle_1", "thumb_1")) for s in ("left", "right") for f in g] + ["left_hand_thumb_2", "right_hand_thumb_2"]
SIDE, TURN = float(os.environ.get('SIDE', .08)), float(os.environ.get('TURN', .20))
class Net(mj.Net):
    """Split output: body correction for the parent class, finger correction kept aside."""
    def __call__(self, x):
        out = super().__call__(x); self.owner.full = out; return out[:29]

S_yaw = mj.vmp.yaw_of
def turnz(a): c, z = np.cos(a), np.sin(a); return np.array([[c, -z, 0], [z, c, 0], [0, 0, 1.]])
LIMIT, CHECK = float(os.environ.get('LIMIT', 120)), float(os.environ.get('CHECK', .05))      # s to arrive; m of hand error accepted before closing
EYE = os.environ.get('EYE', '0') == '1'; AIM = float(os.environ.get('AIM', 0)); BRAKE = os.environ.get('BRAKE', '1') == '1'
if BRAKE and __name__ != '__mp_main__' and os.path.exists(os.path.dirname(os.path.abspath(__file__)) + '/data/brake.npz'):
    B = dict(np.load(os.path.dirname(os.path.abspath(__file__)) + '/data/brake.npz')); sys.modules.setdefault('fshelf', sys.modules[__name__]); import brake
WZ = float(os.environ.get('WZ', .32)); mj.PLAN = ((5.6, 0., 0.), (3.2, -.35, 0.), (1.5, 0., 0.), (1.6 / WZ, .25, WZ), (99., .45, 0.)); mj.END = 11.0 + 1.6 / WZ + float(os.environ.get('MORE', 1))
class Picker(mj.Shelf):
    def tick(self, command, picking=True):
        super().tick(command, picking); d = self.sim.data
        if picking and self.t > LIFT: self.lean = max(-BACKLEAN, self.lean - .002)      # lean back against the weight of the crate
        self.pace = self.pace + DT / .5 * (np.r_[spin(d.qvel[:3], -self.yaw)[:2], mj.R.from_quat(d.qpos[[4, 5, 6, 3]]).apply(d.qvel[3:6])[2]] - self.pace)      # half a second average
    def __init__(self, *a):
        super().__init__(*a); m = self.sim.model; self.h = H.Hands(m, self.wrists)
        self.fa = {s: [m.actuator(f"{s}_hand_{f}").id for f in F.FINGERS] for s in ("left", "right")}
        for s in self.fa:
            for f, v in zip(F.FINGERS, H.OPENED[s]): self.sim.data.qpos[m.joint(f"{s}_hand_{f}").qposadr[0]] = v
        self.full = np.zeros(43); self.fq = [m.joint(n).qposadr[0] for n in ISAAC]; self.fv = [m.joint(n).dofadr[0] for n in ISAAC]
        if self.policy: self.policy.owner = self
        self.arm = H.PREF.copy(); self.load = np.zeros((2, 6)); self.pace = np.zeros(3); self.wants_pace = bool(self.policy) and len(self.policy.mean) == 214
    def pose_arms(self, bar, facing=0.0):
        """Put the arms at the start pose under the bars."""
        d, m = self.sim.data, self.sim.model
        for _ in range(150):
            self.place_target(bar, facing, turn=self.turn); d.qpos[self.adr] = self.arm; mujoco.mj_forward(m, d); H.solve(self, facing + self.turn, self.h.rot, .1)
        d.qpos[self.adr] = self.arm; d.qvel[:] = 0; mujoco.mj_forward(m, d)
    turn = bend = 0.0                                          # measured turn of the crate; turn of the grasp while carrying
    def place_target(self, bar, yaw, origin=(0, 0, 0), wide=0.0, turn=0.0):
        self.target = np.asarray(origin) + spin(np.asarray(bar) + spin(self.h.wrists(np.zeros(3), H.HANDY + wide), turn), yaw)
    def script(self):
        d, t, yaw = self.sim.data, self.t, self.yaw
        u, rise = np.clip((t - RAISE) / (TOUCH - RAISE), 0, 1), np.clip(.06 * (t - LIFT), 0, RISE)
        bar = self.tote0 + self.noise + [0, 0, H.BARZ + rise - (1 - u) * LOW + u * PALM]
        here = np.array([d.qpos[0], d.qpos[1], 0.0]); carrying = t >= BACK
        if carrying:
            if t - DT < BACK: self.rel = spin(self.station + spin(bar, self.facing) - here, -yaw); self.bend = self.facing + self.turn - yaw
            goal = HOLD if t > BACK + 3.5 else np.r_[HOLD[:2], self.rel[2]]; goal = np.r_[max(goal[0], .32), goal[1:]] if t < BACK + LATE else goal; self.rel = self.rel + np.clip(goal - self.rel, -.0012, .0012); self.bend -= np.clip(self.bend, -.002, .002); self.place_target(self.rel, yaw, here, turn=self.bend); frame = yaw + self.bend
        else: self.place_target(bar, self.facing, self.station, turn=self.turn); frame = self.facing + self.turn
        H.solve(self, frame, self.h.rot, ki=KI if t > GRASP else 0.0)
        c = np.clip((t - GRASP) / .6, 0, 1)
        fix = .40 * self.full[29:]
        for k, s in enumerate(("left", "right")): d.ctrl[self.fa[s]] = (1 - c) * H.OPENED[s] + c * GRIP * H.SHUT[s] + fix[7 * k:7 * k + 7]
    def observe(self):
        """Same list as in training: joint state and last correction now include the fourteen finger joints."""
        o = super().observe(); d = self.sim.data
        if self.cam:
            self.follow(); rel, Rm, vel = self.frame; o[136:139] = np.clip(spin(rel, -self.yaw), -1.5, 1.5); o[139:142] = Rm[:, 2]; o[142:145] = spin(vel, -self.yaw)
        o = np.r_[o[:29], d.qpos[self.fq], np.clip(o[29:58], -3, 3), np.clip(.1 * d.qvel[self.fv], -3, 3), o[58:93], self.full, o[122:]]
        return np.r_[o, 4 * self.smooth[[0, 2]], 4 * self.pace] if self.wants_pace else o      # newer networks also get the asked and the measured walking speed
    def approach(self, crate, yaw, film=None, limit=LIMIT, log=False):
        """Walk up and reach under the bars; when a hand is not where it should be, take the hands out, step back and try again."""
        self.stand = float(np.clip(STAND - CLOSER * (.08 - (crate[2] + H.BARZ - LOW - .785)), .26, STAND))      # closer to a low shelf, where the arms reach less far
        self.spent, self.bias, self.coast, self.reaches = 0.0, 0.0, float(os.environ.get('COAST', .20)), 0; mode = "go"; d_ = self.sim.data
        while True:
            if not self.drive(crate, yaw, film, limit, log, mode): return False
            err = self.reach(film); self.reaches += 1
            if log: print(f"hands under the bars, error {100 * err:.1f} cm, reach {self.reaches}")
            if log: print("   hand minus target (ahead, left, up) cm", (100 * spin(np.array([d_.xpos[b] for b in self.wrists]) - self.target, -self.yaw)).round(1).tolist())
            if err < CHECK: return True
            self.reach(film, out=True); mode = "back"; crate = self.look()
    def drive(self, crate, yaw, film, limit, log, mode):
        """Drive to the picking spot (SONIC takes forward speed and turning only), then bring the hands under the bars."""
        d, m_ = self.sim.data, self.sim.model; near = np.array([.25, 0, crate[2] + H.BARZ - .10]); t0, wait, tries = self.spent, 0.0, 0; far = head = np.nan; self.legs, bias = getattr(self, "legs", []), self.bias
        while t0 < limit:
            if round(t0 / DT) % 25 == 0: crate = self.look()      # the crate is looked at again twice a second
            if BRAKE: yaw = np.clip(self.heading_seen(), -.35, .35)              # line up with the crate itself, it may have been touched
            here = np.r_[d.qpos[:2], 0]; e = spin(crate - here, -yaw); head = (self.yaw - yaw + np.pi) % (2 * np.pi) - np.pi; cmd = np.zeros(3)
            want = np.arctan2(e[1], e[0]); far = np.hypot(e[0], e[1]) - self.stand; wait += DT
            if mode == "leg": past = past[:int(round(wait / DT)) - 1] + [far]
            if mode == "go":                                    # walk to a waiting point half a metre short, already on the line
                aim = np.clip(2.0 * e[1], -.6, .6); cmd = np.array([.27, 0, np.clip(1.5 * (aim - head), -.6, .6)])
                if e[0] - self.stand < .65: mode, wait = "face", 0.0
            elif mode == "face" and wait > 1.6:                 # at rest: back up when too close or too oblique, else take the last walk
                if far > 1.0: mode = "go"
                elif far < .42 or abs(want) > .30 or abs(want - head) > .45: mode = "back"; tries += 1
                else: self.legs.append([far, e[1], head]); mode, wait, stop, wzc, past = "leg", 0.0, None, 0.0, []
            elif mode == "leg" and stop is None and wait > 2.0 and far > past[int((wait - 2.0) / DT)] - .04 and STUCK: mode = "back"; tries += 1; self.legs[-1] += ["stuck"]; log and print("  STUCK", {(m_.geom(int(c.geom1)).name or m_.body(m_.geom_bodyid[c.geom1]).name, m_.geom(int(c.geom2)).name or m_.body(m_.geom_bodyid[c.geom2]).name) for c in d.contact[:d.ncon] if c.geom1 != m_.geom("floor").id})      # something blocks the way
            elif mode == "leg":                                 # last walk: watch the distance and stop early enough to roll out on the spot
                if stop is None and WIN[0] < far < WIN[1] and abs(spin(crate - here, -self.yaw)[1]) > ABORT: mode = "back"; tries += 1; self.legs[-1] += ["off line"]      # a hand would hit the crate
                elif stop is None and (not self.time_to_stop(crate, yaw, wzc) if BRAKE else far > self.coast): cmd = np.array([.27, 0, np.clip(1.5 * (want + LINE * (want - self.heading_seen() + yaw) - head), -.5, .5)])
                elif stop is None: stop = wait, far
                if stop is None: wzc = cmd[2]
                elif wait > stop[0] + 2.0:                      # at rest again: remember how far it rolled on after the stop
                    self.legs[-1] += [far, want, head]; self.coast = np.clip(self.coast + .5 * (stop[1] - far - self.coast), .05, .35)
                    if -.06 < far < NEAR and abs(want - head) < .25 and abs(self.heading_seen() - self.yaw) < SQUARE: break
                    if log: print(f"  LEG missed: to go {far:.2f} sideways {want - head:.2f} rad, crate against robot {self.heading_seen() - self.yaw:.2f}, true crate {self.crate_yaw():.2f} seen {self.heading_seen():.2f}, seen place off {100 * np.linalg.norm(crate - self.tote()[0]):.0f} cm, looks {self.looks}")
                    mode = "back"; tries += 1
            elif mode == "back":
                aim = np.clip(-SIDEK * e[1], -.35, .35); cmd = np.array([-.35, 0, np.clip(2 * (aim - head), -.4, .4)])      # backwards, sliding onto the axis of the crate
                if far > 1.6 or (far > max(BACKTO, abs(e[1]) / .15 - self.stand) and abs(want - head) < .25): mode, wait = "face", 0.0
            self.hands(near, here, WIDE); self.tick(cmd, picking=False); t0 += DT
            if log and round(t0 / DT) % 50 == 0: print(f"  {t0:4.1f} {mode} to go {far:.3f} side {spin(crate - here, -self.yaw)[1]:.3f} heading {head:.2f}")
            if film: film(self)
        if log: print(f"arrived after {t0:.1f} s, {100 * far:.1f} cm to go, heading {np.degrees(head):.0f} deg, retries {tries}")
        self.spent, self.bias, self.crate = t0, bias, crate; return t0 < limit
    def time_to_stop(self, crate, yaw, wz):
        """Predict where the robot comes to rest if it is told to stop now (it depends on the step it is in); stop on a good
        step, or at the latest when going on would bring it too close."""
        d = self.sim.data; x = (np.array(brake.feat(self, wz)) - B["M"]) / B["Q"]; dx, dy, turn = B["mean"] + np.exp(-((B["a"] - x) ** 2).sum(1) / B.get("two_l2", 18)) @ B["w"]
        at = np.r_[d.qpos[:2], 0] + spin(np.array([dx, dy, 0]), self.yaw); e = spin(crate - at, -yaw); far = np.hypot(e[0], e[1]) - self.stand; head = (self.yaw + turn - yaw + np.pi) % (2 * np.pi) - np.pi; want = np.arctan2(e[1], e[0])
        return (-.03 < far < AIM and abs(head) < .12 and abs(want - head) < .15) or far < -.01
    def reach(self, film, out=False):
        """Hands forward below the bars and up; out=True plays it backwards. Returns the largest hand error."""
        d, crate = self.sim.data, self.crate; near = np.array([.25, 0, crate[2] + H.BARZ - .10])
        steps, bent, n = (range(80, -1, -1) if out else range(200)), self.lean, 0
        for k in steps:
            n += 1
            if out: self.lean = bent * min(1, k / 60)
            elif k >= 70:                                      # low shelf: when the arms are too short, bend forward until the hands are there
                miss = np.linalg.norm(self.target - [d.xpos[b] for b in self.wrists], axis=1).max()
                if miss > .025: self.lean = min(LEAN, self.lean + .003)
                elif k >= 110: break
                if k >= 110 and self.lean >= LEAN - 1e-9 and k >= 160 or LEAN == 0 and k >= 110: break
            here = np.r_[d.qpos[:2], 0]; rel = spin(crate - here, -self.yaw); u = np.clip(k / 80, 0, 1)
            goal = np.array([rel[0], rel[1], crate[2] + H.BARZ - LOW]); low = np.array([rel[0], rel[1], near[2]])
            self.hands(near + (low - near) * min(1, 1.5 * u) if u < .667 else low + (goal - low) * (3 * u - 2), here, WIDE * np.clip(2 - 3 * u, 0, 1), np.clip(3 * u, 0, 1) * np.clip(self.heading_seen() - self.yaw, -.22, .22)); self.tick(np.zeros(3), picking=False)
            if film: film(self)
        self.spent += .02 * n; return np.linalg.norm(self.target - [d.xpos[b] for b in self.wrists], axis=1).max()
    eye_turn, cam, belief, frame = 0.0, None, None, None
    def heading_seen(self): return self.belief[3] if self.cam else self.crate_yaw() + self.eye_turn
    def look(self, times=1):
        """Where the crate is believed to be: from the head camera when the lid is in view, else the last belief."""
        if not self.cam: return self.tote()[0] + self.eye
        d = self.sim.data; got = []
        for _ in range(times):
            if np.hypot(*(self.belief[:2] - d.qpos[:2])) < 1.05: got.append(self.cam.crate(d, self.belief))
        got = [g for g in got if g is not None and g[2] > 80]
        if got:
            new = np.median([g[0] for g in got], 0); far = np.hypot(*(new[:2] - d.qpos[:2])); self.looks += 1
            if far < .70 or self.looks < 3: self.belief[:3] = new[:3]
            if far < .70: self.belief[3] = new[3]
        return self.belief[:3].copy()
    looks, held = 0, None
    def follow(self):
        """While picking and carrying: a new picture every third control step, used one picture later. The pose is kept in the
        heading frame of the robot at the moment of the picture, so that walking and turning during the delay do not shift it."""
        d = self.sim.data; k = round(self.t / DT); root, yaw = d.qpos[:3].copy(), self.yaw
        if self.held is None:
            self.held = [spin(self.belief[:3] - root, -yaw), turnz(self.belief[3] - yaw)]; self.speed = np.zeros(3); self.waiting = None; self.lost = self.missed = self.again = 0; self.yaw0 = yaw
        if k % 3 == 0:
            if self.waiting is not None: self.speed += .5 * ((self.waiting[0] - self.held[0]) / (3 * DT) - self.speed); self.held = self.waiting
            if self.t > LIFT + .3:                             # the crate hangs from the hands: use them when the picture disagrees
                hang = spin(np.mean([d.xpos[b] + spin(o, yaw) for b, o in zip(self.wrists, self.h.off)], 0) - [0, 0, .03] - root, -yaw); Rm = self.held[1]; ahead = np.arctan2(Rm[1, 0], Rm[0, 0])
                if np.linalg.norm(self.held[0] - hang) > .05 or self.missed > 3 or Rm[2, 2] < .6 or abs(ahead) > .5:
                    keep = self.missed <= 3 and Rm[2, 2] >= .6 and abs(ahead) <= .5; self.held = [hang, Rm if keep else np.eye(3)]; self.speed = np.zeros(3); self.missed = 0; self.again += 1
            Z = turnz(yaw); g = self.cam.track(d, root + Z @ self.held[0], Z @ self.held[1]); self.waiting = None if g is None else (Z.T @ (g[0] - root), Z.T @ g[1]); self.lost += g is None; self.missed = self.missed + 1 if g is None else 0
        Z = turnz(yaw); rel = Z @ self.held[0]; rate = (yaw - self.yaw0 + np.pi) % (2 * np.pi) - np.pi; self.yaw0 = yaw; self.rate = getattr(self, "rate", 0) * .8 + .2 * rate / DT
        self.frame = [rel, Z @ self.held[1], Z @ self.speed + self.rate * np.array([-rel[1], rel[0], 0])]
    def crate_yaw(self): return S_yaw(self.tote()[1])
    def hands(self, bar, here, wide=0.0, turn=0.0):
        self.place_target(bar, self.yaw, here, wide, turn); H.solve(self, self.yaw + turn, self.h.rot)
        for s in self.fa: self.sim.data.ctrl[self.fa[s]] = H.OPENED[s]

BACKLEAN = float(os.environ.get('BACKLEAN', 0)); LATE = float(os.environ.get('LATE', 0)); STUCK = os.environ.get('STUCK', '1') == '1'; CLOSER = float(os.environ.get('CLOSER', .9)); WIDE = float(os.environ.get('WIDE', .12)); LEAN = float(os.environ.get('LEAN', 0))      # rad, largest extra bend of the waist
DRAW = 1000 * int(os.environ.get('DRAW', 0))
SQUARE = float(os.environ.get('SQUARE', .22))              # largest angle between robot and crate accepted at arrival
WIN, BACKTO = (.16, float(os.environ.get('WIN', .30))), float(os.environ.get('BACKTO', .58))      # where the line is judged; how far to step back
ABORT = float(os.environ.get('ABORT', 9)); NEAR, SIDEK = float(os.environ.get('NEAR', .07)), float(os.environ.get('SIDEK', 2.0))
LINE = float(os.environ.get('LINE', .3))                  # last walk: enter along the axis of the crate, not just towards it
STAND, STOPAT = float(os.environ.get('STAND', .32)), float(os.environ.get('STOPAT', .10))
def walking(case, net=None, log=False, film=None):
    """Start one to two metres away, off to the side and turned; walk up, pick, step back, turn and walk away."""
    mass, top, _ = mj.GRID[case]; rng = np.random.default_rng(500 + case + DRAW); x = rng.uniform(1.2, 1.9)
    aside, side, turn, com, noise = rng.uniform(-.35, .35), rng.uniform(-.08, .08), rng.uniform(-.05, .05), (rng.uniform(-.03, .03), rng.uniform(-.05, .05)), rng.uniform(-.01, .01, 3)
    sim = mj.scene(mass, com, x, top); p = Picker(sim, net, (x, 0), 0, top); d = sim.data; crate = np.array([x, side, top + .191])
    d.qpos[sim.tote_adr:sim.tote_adr + 7] = [*crate, np.cos(turn / 2), 0, 0, np.sin(turn / 2)]
    p.pose_arms([.25, 0, crate[2] + H.BARZ - .10]); d.qpos[1] = -aside; mujoco.mj_forward(sim.model, d)      # the robot starts off to the side; the crate stays clear of the posts
    p.eye = noise * [1, 1, 0]; p.eye_turn = rng.uniform(-.03, .03)
    if EYE:                                                    # the map says roughly where the crate stands, the head camera does the rest
        import eye; p.cam = eye.Eye(sim.model, np.random.default_rng(900 + case + DRAW)); p.belief = np.r_[crate, turn] + rng.uniform(-1, 1, 4) * [.05, .05, .02, .10]
    if not p.approach(p.belief[:3].copy() if EYE else crate + p.eye, 0.0, film, log=log): return "did not arrive", 0, 0
    moved = np.linalg.norm(p.tote()[0] - crate); last = p.look(5) if EYE else None; p.start(noise); p.full[:] = 0; p.turn = np.clip(p.heading_seen() - p.facing, -.22, .22)
    if EYE:
        p.noise = spin(last - p.tote()[0], -p.facing)
        if log: print("camera error before closing, cm", (100 * p.noise).round(1), "turn deg", np.degrees(p.belief[3] - p.crate_yaw()).round(1))
    if moved > .10: return "bumped the crate", round(100 * moved), 0
    return mj.finish(p, film, log)

def standing(case, net=None, log=False, film=None, trace=None):
    mass, top, gap = mj.GRID[case]; rng = np.random.default_rng(100 + case + DRAW)
    side, turn, com, noise = SIDE * rng.uniform(-1, 1), TURN * rng.uniform(-1, 1), (rng.uniform(-.03, .03), rng.uniform(-.05, .05)), rng.uniform(-.01, .01, 3)
    sim = mj.scene(mass, com, gap, top); p = Picker(sim, net, (gap, 0), 0, top); d = sim.data
    d.qpos[sim.tote_adr:sim.tote_adr + 7] = [gap, side, top + .191, np.cos(turn / 2), 0, 0, np.sin(turn / 2)]
    p.turn = turn + rng.uniform(-.03, .03); p.pose_arms([gap, side, top + .191 + H.BARZ - LOW]); p.start(noise); return mj.finish(p, film, log)
MODEFN, POLICY = {"stand": standing, "walk": walking}[os.environ.get("TASK", "stand")], os.environ.get("NET")
def job(c):
    try: return c, MODEFN(c, Net(POLICY) if POLICY else None)
    except Exception as e: return c, (repr(e)[:300], 0, 0)
if __name__ == "__main__":
    import multiprocessing as mp, collections
    if sys.argv[1] == "one": print(MODEFN(int(sys.argv[2]), Net(POLICY) if POLICY else None, log=True)); sys.exit()
    cases, rows = list(range(*map(int, sys.argv[2].split(":")))), []
    with mp.get_context("spawn").Pool(int(sys.argv[3])) as pool:
        for c, r in pool.imap_unordered(job, cases):
            rows.append((c, r)); print("case", c, mj.GRID[c], *r, flush=True)
    print("FINGERS", "net" if POLICY else "script", os.environ.get("TASK", "stand"), dict(collections.Counter(r[0] for _, r in rows)), "median worst tilt", np.median([r[2] for _, r in rows]), flush=True)
