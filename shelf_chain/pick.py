"""First test: the G1 takes a loose tote off a shelf with classical arms, SONIC on the legs."""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import carry_mujoco as cm
import mujoco, numpy as np
from g1_tote_carry import sonic_controller as sc
import verify_mjx_policies as vmp

REACH = float(os.environ.get("REACH", 0.05))   # m, wrists behind the tote centre
LIFT = float(os.environ.get("LIFT", 0.10))
HIDE = os.environ.get("HIDE", "1") == "1"
UNDER, SPREAD = float(os.environ.get("UNDER", 0.125)), float(os.environ.get("SPREAD", 0.18))   # m, wrists below the rim and extra spread before sliding in


def add_shelf(spec, tote_x, top):
    """An open rack: a board that starts at the front edge of the crate, on four posts."""
    b = spec.worldbody.add_body(name="shelf", pos=(tote_x + 0.10, 0, 0))
    box = mujoco.mjtGeom.mjGEOM_BOX
    if os.environ.get("NOSHELF"):             # diagnosis: only a pedestal under the crate
        b.add_geom(name="shelf_board", type=box, size=(0.08, 0.08, 0.01), pos=(-0.10, 0, top - 0.01), rgba=(.55, .58, .62, 1))
        return
    b.add_geom(name="shelf_board", type=box, size=(0.20, 0.50, 0.01), pos=(0, 0, top - 0.01), rgba=(.62, .64, .66, 1))
    for i, (x, y) in enumerate(((-.17, -.52), (-.17, .52), (.18, -.52), (.18, .52))):
        b.add_geom(name=f"shelf_post_{i}", type=box, size=(0.02, 0.02, 0.8), pos=(x, y, 0.8), rgba=(.12, .28, .55, 1))
    b.add_geom(name="shelf_upper", type=box, size=(0.20, 0.50, 0.01), pos=(0, 0, 1.5), rgba=(.62, .64, .66, 1))


def build(mass, com, shelf_x, top):
    original = cm.edit
    def edit(spec, m, c):
        original(spec, m, c)
        spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720
        add_shelf(spec, shelf_x, top)
    cm.edit = edit
    try:
        sim = cm.build(lambda: vmp.CarrySimulation(2.5), mass, com)
    finally:
        cm.edit = original
    sim.time, sim.set_agv = 0.0, lambda t: None
    return sim


class Picker(cm.Carry):
    def __init__(self, sim, net, tote_pose):
        super().__init__(sim, net)
        self.tote_start = tote_pose
        self.age = 99.0                     # never hold the tote by hand
        d = sim.data
        d.qpos[sim.tote_adr:sim.tote_adr + 7] = [*tote_pose, 1, 0, 0, 0]
        d.qvel[sim.tote_dof:sim.tote_dof + 6] = 0
        mujoco.mj_forward(sim.model, d)
        self.ik = mujoco.MjData(sim.model)
        self.arm = cm.CARRY + cm.OPEN * cm.OPENING
        self.use_net = net is not None
        self.adr = 7 + 15 + np.arange(14)
        self.dof = 6 + 15 + np.arange(14)
        self.touch = set()

    def wrist(self, d=None):
        d = d or self.sim.data
        return np.array([d.xpos[w] for w in self.wrists]), np.array([d.xmat[w].reshape(3, 3) for w in self.wrists])

    def reach(self, target, rot, iterations=6):
        """Arm joints that bring both wrists to world positions target (2,3) with orientation rot."""
        m, ik = self.sim.model, self.ik
        ik.qpos[:] = self.sim.data.qpos
        ik.qpos[self.adr] = self.arm
        for _ in range(iterations):
            mujoco.mj_kinematics(m, ik); mujoco.mj_comPos(m, ik)
            for s, w in enumerate(self.wrists):
                jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
                mujoco.mj_jacBody(m, ik, jp, jr, w)
                cols = self.dof[7 * s:7 * s + 7]
                e = np.concatenate([target[s] - ik.xpos[w], 0.3 * cm.R.from_matrix(rot[s] @ ik.xmat[w].reshape(3, 3).T).as_rotvec()])
                J = np.vstack([jp[:, cols], 0.3 * jr[:, cols]])
                dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), e)
                a = self.adr[7 * s:7 * s + 7]
                j = m.dof_jntid[cols]
                ik.qpos[a] = np.clip(ik.qpos[a] + np.clip(dq, -.1, .1), m.jnt_range[j, 0], m.jnt_range[j, 1])
        new = ik.qpos[self.adr].copy()
        self.arm = self.arm + np.clip(new - self.arm, -0.04, 0.04)     # 2 rad/s

    def tick(self, vx, wz):
        """One 50 Hz step with the arm targets in self.arm."""
        sim, m, d = self.sim, self.sim.model, self.sim.data
        carry, opening = cm.CARRY, cm.OPENING
        cm.CARRY, cm.OPENING = self.arm, np.zeros(14)
        net, self.net = self.net, (self.net if self.use_net else None)
        if self.net is None:
            self.residual = np.zeros(29)
        real = self.controller.step
        def hidden(q, dq, gyro, quat):       # SONIC sees its own planned arms, as in the warehouse task
            c = self.controller
            if c.motion is not None:
                f = min(c.frame, len(c.motion[0]) - 1)
                q, dq = q.copy(), dq.copy()
                q[22:36], dq[15:29] = c.motion[0][f, 22:36], c.motion[1][f, 15:29]
            return real(q, dq, gyro, quat)
        if HIDE: self.controller.step = hidden
        try:
            self.step(vx, wz)
        finally:
            self.controller.step = real
            cm.CARRY, cm.OPENING, self.net = carry, opening, net
        for c in d.contact:
            n = [m.geom(int(g)).name or m.body(m.geom_bodyid[int(g)]).name for g in c.geom]
            if any(x.startswith("shelf") for x in n) and not any(x.startswith("tote") for x in n):
                self.touch.add([x for x in n if not x.startswith("shelf")][0])


def run(mass=2.5, com=(0, 0), top=0.62, gap=0.30, net=None, frames=None, verbose=True, seed=0, dx=0.0, dy=0.0):
    rng = np.random.default_rng(seed)
    crate_bottom = 0.19                       # below the rim centre
    tote = np.array([gap + dx, dy, top + crate_bottom + 0.001])
    tote_pose = tote.copy()
    sim = build(mass, com, gap + dx, top)
    p = Picker(sim, net, tote)
    d, log = sim.data, []
    renderer = mujoco.Renderer(sim.model, 540, 960) if frames is not None else None
    cam = mujoco.MjvCamera()
    phase, t0, result = "settle", 0.0, None
    rot0 = None
    def tote_pos(): return d.qpos[sim.tote_adr:sim.tote_adr + 3].copy()
    worst = 0.0
    start_x = None
    k = 0
    while sim.time < 40.0:
        t = sim.time - t0
        tp = tote_pos()
        q = d.qpos[sim.tote_adr + 3:sim.tote_adr + 7]
        tilt = np.degrees(np.arccos(np.clip(1 - 2 * (q[1] ** 2 + q[2] ** 2), -1, 1)))
        vx = wz = 0.0
        if phase == "settle":
            if rot0 is None:                 # the carry posture gives the hand orientation and offsets
                ref = p.ik; ref.qpos[:] = d.qpos; ref.qpos[p.adr] = cm.CARRY - cm.SQUEEZE * cm.OPENING
                mujoco.mj_kinematics(sim.model, ref)
                pos, rot0 = p.wrist(ref)
                mid = pos.mean(axis=0)
                half = abs(pos[0, 1] - pos[1, 1]) / 2
                carry_rel = mid - d.qpos[:3]
                if verbose: print("carry wrists rel pelvis", carry_rel.round(3), "half width", round(half, 3), "pelvis z", round(d.qpos[2], 3))
                wide = np.array([0, half + SPREAD, 0])
                ready = np.array([tote_pose[0] - REACH, tote_pose[1], tote_pose[2] - UNDER])
                p.arm = ref.qpos[p.adr].copy()
                for _ in range(200): p.reach(np.array([ready + wide, ready - wide]), rot0, 2)
                d.qpos[p.adr] = p.arm                    # start with open, low arms (no approach walk yet)
                d.qvel[:] = 0; mujoco.mj_forward(sim.model, d)
            p.reach(np.array([ready + wide, ready - wide]), rot0)
            if t > 1.5:
                phase, t0 = "under", sim.time
                if verbose: print("tote moved before the grasp", np.round(tp - tote_pose, 3))
        if phase in ("under", "raise"):
            # hands go down outside the rim, then slide in under it from both sides
            u = np.clip(t / 2.0, 0, 1) if phase == "under" else 1.0
            low = tote_pose[2] - UNDER if phase == "under" else lift_z
            entry = np.array([tote_pose[0] - REACH, tote_pose[1], low])
            side = np.array([0, half + (1 - u) * SPREAD, 0])
            target = np.array([entry + side, entry - side])
            p.reach(target, rot0)
            if phase == "under" and t > 2.6:
                phase, t0, lift_z, tote0 = "raise", sim.time, low, tp.copy()
            elif phase == "raise":
                lift_z = min(lift_z + 0.06 / 50, p.wrist()[0][:, 2].mean() + 0.05)   # 6 cm/s, never far above the hands
                if tp[2] - tote0[2] > LIFT:
                    phase, t0, start_x = "back", sim.time, d.qpos[0]
                    yaw0 = vmp.yaw_of(d.qpos[3:7]); c, s_ = np.cos(yaw0), np.sin(yaw0)
                    rel = np.array([[c, s_, 0], [-s_, c, 0], [0, 0, 1]]) @ (p.wrist()[0] - [d.qpos[0], d.qpos[1], 0]).T
                elif t > 7: result = "not lifted"; break
        if phase == "back":
            vx = -0.35
            if start_x - d.qpos[0] > 0.8: phase, t0 = "stop", sim.time
            elif t > 12: result = "stuck"; break
        if phase == "stop" and t > 1.5: phase, t0 = "walk", sim.time
        if phase in ("back", "stop", "walk"):   # hands level and at a fixed height, whatever the torso does
            yaw = vmp.yaw_of(d.qpos[3:7]); c, s_ = np.cos(yaw), np.sin(yaw)
            turn = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
            goal = np.array([[carry_rel[0]] * 2, [half, -half], [rel[2].mean()] * 2])
            if phase != "back": goal[2] = 0.96
            rel = rel + np.clip(goal - rel, -0.0012, 0.0012)   # 6 cm/s
            p.reach((turn @ rel).T + [d.qpos[0], d.qpos[1], 0], turn @ rot0)
        if phase == "walk":
            yaw = vmp.yaw_of(d.qpos[3:7])
            wz = np.clip(1.2 * (np.pi / 2 - yaw), -0.6, 0.6); vx = 0.45 if abs(np.pi / 2 - yaw) < 0.8 else 0.25
            if t > 10:
                on_hands = not any("shelf" in (sim.model.geom(int(g)).name or "") for c in d.contact for g in c.geom)
                result = "carried" if on_hands and tilt < 25 else "ended with the tote not level"; break
        p.tick(vx, wz)
        k += 1
        if sim.fallen(): result = f"fell in {phase}"; break
        away = tote_pos() - d.qpos[:3]
        if phase in ("back", "stop", "walk") and (away[2] < -0.15 or np.hypot(*away[:2]) > 0.55):
            result = f"lost in {phase}"; break
        if renderer is not None and k % 5 == 0:
            cam.lookat[:] = [d.qpos[0] + 0.15, d.qpos[1], 0.85]; cam.distance, cam.azimuth, cam.elevation = 1.9, 60, -12
            renderer.update_scene(d, cam); frames.append((round(sim.time, 2), phase, renderer.render().copy()))
        q = d.qpos[sim.tote_adr + 3:sim.tote_adr + 7]
        tilt = np.degrees(np.arccos(np.clip(1 - 2 * (q[1] ** 2 + q[2] ** 2), -1, 1)))
        if phase != "walk" or t < 9: worst = max(worst, tilt)
        if verbose and k % 50 == 0:
            w, _ = p.wrist()
            print(f"{sim.time:5.1f} {phase:6} pelvis {d.qpos[:3].round(2)} tote {tote_pos().round(3)} tilt {tilt:3.0f} L {w[0].round(3)} R {w[1].round(3)}", flush=True)
    return result or f"time out in {phase}", round(sim.time, 1), f"max tilt {worst:.0f} deg", "robot touched shelf with " + str(sorted(p.touch))


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--mass", type=float, default=2.5); a.add_argument("--top", type=float, default=0.62)
    a.add_argument("--gap", type=float, default=0.30); a.add_argument("--net"); a.add_argument("--gif"); a = a.parse_args()
    frames = [] if a.gif else None
    print(run(a.mass, top=a.top, gap=a.gap, net=a.net, frames=frames))
    if frames:
        from PIL import Image, ImageDraw
        idx = np.linspace(0, len(frames) - 1, 8).astype(int)
        sheet = Image.new("RGB", (1920, 1080))
        for i, j in enumerate(idx):
            im = Image.fromarray(frames[j][2]).resize((480, 270)); ImageDraw.Draw(im).text((8, 6), f"{frames[j][0]} s {frames[j][1]}", fill=(0, 0, 0))
            sheet.paste(im, (480 * (i % 4), 270 * (i // 4)))
        sheet.crop((0, 0, 1920, 540)).save(a.gif + ".png")
