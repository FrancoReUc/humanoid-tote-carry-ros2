"""The shelf policy from Isaac Lab run in MuJoCo: same script, same observations, SONIC driven by its planner."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import carry_mujoco as cm, pick
import mujoco, numpy as np
import onnxruntime as _ort
_make = _ort.InferenceSession
def _quiet(path, *a, **k):                      # onnxruntime otherwise spins on every core
    o = _ort.SessionOptions(); o.intra_op_num_threads = int(os.environ.get("ORT", 1)); o.inter_op_num_threads = 1; o.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return _make(path, sess_options=o, **k)
_ort.InferenceSession = _quiet
from scipy.spatial.transform import Rotation as R
from g1_tote_carry import sonic_controller as sc, sonic_task as st
import verify_mjx_policies as vmp

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data") + os.sep
T = np.load(HERE + "arms.npz")
HALF, CARRY_REL, ROT = float(T["half"]), T["carry"], [R.from_quat(q[[1, 2, 3, 0]]) for q in T["rot"]]
CLOSE, SHUT, LIFT, BACK, END = 0.8, 2.4, 2.7, 5.6, 14.0
REACH, UNDER, SPREAD, RISE, DT = 0.05, 0.125, 0.08, 0.12, 0.02
SIDES = np.array([[0, 1, 0], [0, -1, 0.]])
I2M, M2I = sc.isaaclab_to_mujoco_order, sc.mujoco_to_isaaclab_order
PLAN = ((5.6, 0., 0.), (3.2, -0.35, 0.), (1.5, 0., 0.), (3.2, 0.25, 0.5), (99., 0.45, 0.))   # as in the recorded reference

def spin(v, yaw):
    c, s = np.cos(yaw), np.sin(yaw); v = np.asarray(v, float)
    return np.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1], v[..., 2]], -1)

class Net:
    def __init__(self, file):
        w = np.load(file); self.l = [(w[f"{i}.weight"], w[f"{i}.bias"]) for i in (0, 2, 4, 6)]; self.mean, self.var = w["mean"], w["var"]
    def __call__(self, x):
        x = np.clip((x - self.mean) / np.sqrt(self.var + 1e-5), -5, 5)
        for i, (w, b) in enumerate(self.l):
            x = w @ x + b
            if i < 3: x = np.where(x > 0, x, np.exp(np.minimum(x, 0)) - 1)
        return np.clip(x, -1, 1)

class Shelf(cm.Carry):
    lean = 0.0                                                 # extra bend of the waist, forward
    def __init__(self, sim, net, shelf_xy, shelf_yaw, top):
        super().__init__(sim, None)
        self.policy, m, d = net, sim.model, sim.data
        self.task = st.SonicTask(self.controller)
        j = m.actuator_trnid[self.ids, 0]                       # finger joints may sit between the arms in the state
        self.qi, self.vi = np.r_[np.arange(7), m.jnt_qposadr[j]], m.jnt_dofadr[j]
        self.adr, self.dof = self.qi[22:], self.vi[15:]
        d.qpos[self.qi[7:]] = sc.DEFAULT_ANGLES; d.qvel[:] = 0; mujoco.mj_forward(m, d); self.controller.reset(d.qpos[self.qi])
        self.lim = m.jnt_range[m.dof_jntid[self.dof]]
        self.arm, self.res, self.t, self.smooth = np.zeros(14), np.zeros(29), 0.0, np.zeros(3)
        self.rel, self.target = np.zeros((2, 3)), np.zeros((2, 3))
        self.rack = np.array([*shelf_xy, top]); self.pelvis = m.body("pelvis").id
    # state in the terms used by the policy
    @property
    def yaw(self): return vmp.yaw_of(self.sim.data.qpos[3:7])
    def tote(self):
        d, s = self.sim.data, self.sim; return d.qpos[s.tote_adr:s.tote_adr + 3].copy(), d.qpos[s.tote_adr + 3:s.tote_adr + 7].copy()
    def com_vel(self, qadr, vadr, body):
        d, m = self.sim.data, self.sim.model; M = R.from_quat(d.qpos[qadr + 3:qadr + 7][[1, 2, 3, 0]])
        return d.qvel[vadr:vadr + 3] + M.apply(np.cross(d.qvel[vadr + 3:vadr + 6], m.body_ipos[body]))
    def tilt(self):
        q = self.tote()[1]; return np.degrees(np.arccos(np.clip(1 - 2 * (q[1] ** 2 + q[2] ** 2), -1, 1)))
    def start(self, guess_noise=np.zeros(3)):
        """Fix the station at the present pelvis pose; the tote position is measured once here."""
        d = self.sim.data; self.t = 0.0; self.facing = self.yaw
        self.station = np.array([d.qpos[0], d.qpos[1], 0.0])
        self.tote0 = spin(self.tote()[0] - self.station, -self.facing); self.noise = guess_noise
        self.res[:] = 0
    def ready_arm(self, gap, side, top, height):
        h = np.array([gap - REACH, side, top + 0.191 - UNDER - height]); return T["Y"][np.linalg.norm(T["X"] - h, axis=1).argmin()].copy()
    def script(self):
        d, m, t, yaw = self.sim.data, self.sim.model, self.t, self.yaw
        u, rise = np.clip((t - CLOSE) / (SHUT - CLOSE), 0, 1), np.clip(0.06 * (t - LIFT), 0, RISE)
        mid = self.tote0 + self.noise + [-REACH, 0, rise - UNDER]
        pick_w = self.station + spin(mid + SIDES * (HALF + (1 - u) * SPREAD), self.facing)
        here = np.array([d.qpos[0], d.qpos[1], 0.0]); carrying = t >= BACK
        if carrying and t - DT < BACK: self.rel = spin(pick_w - here, -yaw)
        goal = np.stack([np.full(2, CARRY_REL[0]), HALF * SIDES[:, 1], np.full(2, self.rel[:, 2].mean())], -1)
        if t > BACK + 3.5: goal[:, 2] = 0.96
        self.rel = self.rel + np.clip(goal - self.rel, -.0012, .0012)
        self.target = here + spin(self.rel, yaw) if carrying else pick_w
        self.solve(yaw if carrying else self.facing)
    def solve(self, frame):
        d, m = self.sim.data, self.sim.model; q = d.qpos[self.adr]; new = self.arm.copy()
        for s, b in enumerate(self.wrists):
            c = slice(7 * s, 7 * s + 7); jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv)); mujoco.mj_jacBody(m, d, jp, jr, b)
            jp, jr, lag = jp[:, self.dof[c]], jr[:, self.dof[c]], self.arm[c] - q[c]
            err = (R.from_euler("z", frame) * ROT[s] * R.from_matrix(d.xmat[b].reshape(3, 3)).inv()).as_rotvec()
            e, A = np.concatenate([self.target[s] - d.xpos[b] - jp @ lag, 0.1 * (err - jr @ lag)]), np.vstack([jp, 0.1 * jr])
            new[c] += np.clip(A.T @ np.linalg.solve(A @ A.T + 1e-3 * np.eye(6), e), -.04, .04)
        self.arm = np.clip(new, self.lim[:, 0], self.lim[:, 1])
    def observe(self):
        d, m, s = self.sim.data, self.sim.model, self.sim; yaw, root = self.yaw, d.qpos[:3]
        tp, tq = self.tote(); w = np.array([d.xpos[b] for b in self.wrists]); t = self.t
        vel = self.com_vel(s.tote_adr, s.tote_dof, m.body("tote").id) - self.com_vel(0, 0, self.pelvis)
        drift = spin(root - self.station, -self.facing)
        return np.concatenate([M2I(d.qpos[self.qi[7:]] - sc.DEFAULT_ANGLES), 0.1 * M2I(d.qvel[self.vi]), sc.gravity_direction(d.qpos[3:7]), 0.25 * d.qvel[3:6],
            self.controller.last_action, self.res, self.arm, np.clip(spin(tp - root, -yaw), -1.5, 1.5), R.from_quat(tq[[1, 2, 3, 0]]).apply([0, 0, 1]),
            spin(vel, -yaw), np.clip(10 * spin(self.target - w, -yaw), -.3, .3).ravel(), spin(w - root, -yaw).ravel(),
            np.clip(spin(self.rack - root, -yaw), -1, 1), (t < BACK) * drift[:2] * 5, np.clip(t - np.array([CLOSE, SHUT, LIFT, BACK, BACK + 3.5]), -1, 1)])
    def tick(self, command, picking=True):
        sim, m, d = self.sim, self.sim.model, self.sim.data
        self.smooth = self.smooth + DT / 0.4 * (np.asarray(command, float) - self.smooth)
        if not np.any(command) and np.abs(self.smooth).max() < 0.12: self.smooth = np.zeros(3)
        out = self.task.targets(d.qpos[self.qi], d.qvel[self.vi], d.sensordata[sim.gyro:sim.gyro + 3], d.qpos[3:7], self.smooth).copy()
        if picking:
            if self.policy: self.res = self.policy(self.observe())
            self.script()
        out[15:] = self.arm; out += I2M(self.res) * cm.SCALE; out[14] += self.lean
        d.ctrl[self.ids] = out
        for _ in range(SUB): mujoco.mj_step(m, d); sim.time += m.opt.timestep
        mujoco.mj_forward(m, d); self.t += DT

STEP = float(os.environ.get("STEP", .002)); SUB = int(round(DT / STEP))
def scene(mass, com, x, top):
    """Contacts between hands, tote and shelf stiff enough that thin parts do not sink into each other."""
    sim = pick.build(mass, com, x, top); m = sim.model; m.opt.timestep = STEP
    if os.environ.get("STIFF", "1") == "1":
        for g in range(m.ngeom):
            if any(k in (m.geom(g).name or "") for k in ("tote", "hand_col", "finger", "shelf")): m.geom_solref[g] = (2 * STEP, 1); m.geom_solimp[g] = (.95, .99, .001, .5, 2)
    return sim

STRICT = os.environ.get('STRICT', '1') == '1'       # early stop when the crate is not 3 cm up at the first step; otherwise only the outcome counts
def finish(p, film=None, log=False):
    """Pick, step back, turn and walk; returns the outcome."""
    worst = 0.0; low = False
    while p.t < END - 1e-6:
        t, a, cmd = p.t, 0.0, None
        for sec, vx, wz in PLAN:
            a += sec
            if t < a - 1e-6: cmd = (vx, 0, wz); break
        p.tick(cmd)
        d = p.sim.data; pos, _ = p.tote(); away = pos - d.qpos[:3]; tilt = p.tilt(); worst = max(worst, tilt); lift = pos[2] - p.tote0[2]
        if film: film(p)
        if log and round(p.t / DT) % 25 == 0:
            w = np.array([d.xpos[b] for b in p.wrists]); print(f"{p.t:4.1f} drift {spin(d.qpos[:3]-p.station,-p.facing)[:2].round(2)} hand err {100*np.linalg.norm(p.target-w,axis=1).max():.1f} cm lift {lift:.3f} tilt {tilt:.0f} tote yaw {np.degrees(vmp.yaw_of(p.tote()[1])):.0f} dxyz L {100*(p.target-w)[0].round(3)} R {100*(p.target-w)[1].round(3)} |res| {np.abs(p.res).mean():.2f}", flush=True)
        if p.sim.fallen() or d.qpos[2] < 0.45: return "fell", round(p.t, 1), round(worst)
        if away[2] < -.15 or np.hypot(*away[:2]) > .6 or tilt > 57.3 or (STRICT and BACK < p.t < BACK + 1 and lift < .03):
            return "lost picking" if p.t < BACK + 1 else "lost later", round(p.t, 1), round(worst)
    return "ok" if p.tilt() < 25 else "not level", round(p.t, 1), round(worst)

MASSES, TOPS, GAPS = (1.0, 2.5, 4.0, 6.0), (0.80, 0.84, 0.88, 0.92), (0.23, 0.26, 0.29)
GRID = [(m, t, g) for m in MASSES for t in TOPS for g in GAPS]

def standing(case, net, log=False, film=None):
    mass, top, gap = GRID[case]; rng = np.random.default_rng(100 + case)
    side, turn, com, noise = rng.uniform(-.03, .03), rng.uniform(-.14, .14), (rng.uniform(-.03, .03), rng.uniform(-.05, .05)), rng.uniform(-.01, .01, 3)
    sim = scene(mass, com, gap, top); p = Shelf(sim, net, (gap, 0), 0, top); d = sim.data
    d.qpos[sim.tote_adr:sim.tote_adr + 7] = [gap, side, top + .191, np.cos(turn / 2), 0, 0, np.sin(turn / 2)]; d.qvel[:] = 0
    p.arm = p.ready_arm(gap, side, top, d.qpos[2]); d.qpos[p.adr] = p.arm; mujoco.mj_forward(sim.model, d)
    p.start(noise); return finish(p, film, log)
