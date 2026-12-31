"""The Isaac Lab carry correction run in MuJoCo, with a tote that can fall."""
import os, sys, types, xml.etree.ElementTree as ET
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import mujoco, numpy as np
from scipy.spatial.transform import Rotation as R
import eval_sonic_baseline as es, verify_mjx_policies as vmp
from g1_tote_carry import sonic_controller as sc

DESC = Path(os.environ["SONIC_REPO"]) / "gear_sonic/data/assets/robot_description"      # clone of the SONIC repository
ARM = {"shoulder_pitch": -0.2828, "shoulder_roll": 0.5413, "shoulder_yaw": -0.0943, "elbow": 0.3621,
       "wrist_roll": -0.5314, "wrist_pitch": -0.2268, "wrist_yaw": -0.2374}
MIRRORED = ("shoulder_roll", "shoulder_yaw", "wrist_roll", "wrist_yaw")
CARRY = np.array([v * (s if j in MIRRORED else 1.0) + (-0.35 if j == "elbow" else 0.0)
                  for s in (1.0, -1.0) for j, v in ARM.items()])
OPENING = np.array([s if j == "shoulder_roll" else 0.0 for s in (1.0, -1.0) for j in ARM])
OPEN, SQUEEZE, HOLD = 0.30, 0.10, 1.4
SCALE = np.full(29, 0.12)
SCALE[15:] = 0.30                      # MuJoCo order: the last 14 joints are the arms
ARM_KP = 200.0


def hand_parts(side):
    """(mesh file, position, quaternion) of the collision meshes beyond the wrist, in the wrist frame."""
    urdf = ET.parse(DESC / "urdf/g1/main.urdf").getroot()
    joints = {j.find("child").get("link"): j for j in urdf.findall("joint")}

    def origin(element):
        o = element.find("origin") if element is not None else None
        T = np.eye(4)
        if o is not None:
            T[:3, :3] = R.from_euler("xyz", [float(v) for v in o.get("rpy", "0 0 0").split()]).as_matrix()
            T[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
        return T

    parts = []
    for link in urdf.findall("link"):
        name, T, node = link.get("name"), np.eye(4), link.get("name")
        if not (name.startswith(f"{side}_hand") or name == f"{side}_wrist_yaw_link"):
            continue
        while node != f"{side}_wrist_yaw_link" and node in joints:
            T = origin(joints[node]) @ T
            node = joints[node].find("parent").get("link")
        for col in link.findall("collision"):
            mesh = col.find("geometry/mesh")
            if node != f"{side}_wrist_yaw_link" or mesh is None:
                continue
            M = T @ origin(col)
            path = DESC / mesh.get("filename").split("robot_description/")[1]
            parts.append((path, M[:3, 3], R.from_matrix(M[:3, :3]).as_quat()[[3, 0, 1, 2]]))
    return parts


def edit(spec, mass, com):
    for geom in list(spec.geoms):
        if geom.name.startswith(("rack_", "stock_")) and not geom.name.startswith("rack_wall"):
            spec.delete(geom)                  # a free straight walk needs no shelves
    tote = spec.body("tote")
    for geom in list(tote.geoms):
        spec.delete(geom)
    boxes = (("tote_rim", (0.11, 0.25, 0.01), 0.0, (0.90, 0.60, 0.0, 1)),
             ("tote_crate", (0.10, 0.10, 0.09), -0.10, (0.45, 0.30, 0.15, 1)))
    volumes = np.array([8 * np.prod(h) for _, h, _, _ in boxes])
    share = volumes / volumes.sum()
    zc = sum(s * z for s, (_, _, z, _) in zip(share, boxes))
    inertia = np.zeros(3)
    for s, (name, h, z, rgba) in zip(share, boxes):
        tote.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=h, pos=(0, 0, z), rgba=rgba,
                      friction=(1.0, 0.005, 0.0001), mass=0.0)
        a, b, c = np.array(h) * 2
        d2 = (z - zc) ** 2
        inertia += s * mass * np.array([(b * b + c * c) / 12 + d2, (a * a + c * c) / 12 + d2, (a * a + b * b) / 12])
    tote.explicitinertial = True
    tote.mass, tote.ipos, tote.inertia = mass, (com[0], com[1], zc), inertia
    for side in ("left", "right"):
        wrist = spec.body(f"{side}_wrist_yaw_link")
        for geom in list(wrist.geoms):
            if geom.contype or geom.conaffinity:
                geom.contype = geom.conaffinity = 0
        for i, (path, pos, quat) in enumerate(hand_parts(side)):
            spec.add_mesh(name=f"{side}_hand_col_{i}", file=str(path))
            wrist.add_geom(name=f"{side}_hand_col_{i}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"{side}_hand_col_{i}",
                           pos=pos, quat=quat, contype=1, conaffinity=1, mass=0.0, group=3, friction=(1.0, 0.005, 0.0001))


def build(factory, mass, com):
    """Run a simulation class's constructor on the edited scene."""
    values = {}

    def load(path):
        spec = mujoco.MjSpec.from_file(path)
        edit(spec, mass, com)
        model = spec.compile()
        body = model.body("tote").id
        values.update(body=body, inertia=model.body_inertia[body].copy(), ipos=model.body_ipos[body].copy(),
                      iquat=model.body_iquat[body].copy())
        return model

    shim = types.SimpleNamespace(**{k: getattr(mujoco, k) for k in dir(mujoco) if not k.startswith("__")})
    shim.MjModel = types.SimpleNamespace(from_xml_path=load)
    vmp.mujoco = shim
    try:
        sim = factory()
    finally:
        vmp.mujoco = mujoco
    # The base class resets the tote's mass to its nominal value: put the load back.
    m, body = sim.model, values["body"]
    m.body_mass[body], m.body_inertia[body] = mass, values["inertia"]
    m.body_ipos[body], m.body_iquat[body] = values["ipos"], values["iquat"]
    mujoco.mj_setConst(m, sim.data)
    mujoco.mj_resetData(m, sim.data)
    assert abs(m.body_mass[body] - mass) < 1e-9
    if os.environ.get("GRIP", "1") == "1":     # MuJoCo's default soft friction lets a resting load creep
        m.opt.impratio, m.opt.cone, m.opt.noslip_iterations = 10.0, mujoco.mjtCone.mjCONE_ELLIPTIC, 5
    return sim


class Carry:
    """SONIC plus the correction, with the same actuator settings as in Isaac Lab."""

    def __init__(self, sim, residual_file):
        self.sim, m = sim, sim.model
        self.ids = es.actuator_ids(sim)
        for i, a in enumerate(self.ids):
            motor = sc.MOTORS[i]
            factor = 2.0 if i in (4, 5, 10, 11, 13, 14) else 1.0
            kp, kd = (sc.KP[i], sc.KD[i]) if i < 15 else (ARM_KP, ARM_KP / 15.0)
            m.actuator_gainprm[a, 0], m.actuator_biasprm[a, 1], m.actuator_biasprm[a, 2] = kp, -kp, -kd
            m.actuator_forcelimited[a] = 1
            m.actuator_forcerange[a] = (-factor * sc.EFFORT_LIMIT[motor], factor * sc.EFFORT_LIMIT[motor])
            joint = m.actuator_trnid[a, 0]
            dof = m.jnt_dofadr[joint]
            m.dof_armature[dof], m.dof_frictionloss[dof] = factor * sc.ARMATURE[motor], 0.0
            m.jnt_actfrclimited[joint] = 0
        self.net = None
        if residual_file:
            w = np.load(residual_file)
            self.net = [(w[f"{i}.weight"], w[f"{i}.bias"]) for i in (0, 2, 4, 6)]
            self.mean, self.var = w["mean"], w["var"]
        self.controller = sc.SonicController(es.DEFAULT_MODELS)
        self.residual = np.zeros(29)            # IsaacLab order
        self.age = 0.0
        sim.reset()
        d = sim.data
        d.qpos[7:36] = sc.DEFAULT_ANGLES
        d.qpos[7 + 15:36] = CARRY + OPEN * OPENING
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)
        self.controller.reset(d.qpos[:36])
        self.wrists = [m.body(f"{s}_wrist_yaw_link").id for s in ("left", "right")]
        self.hold_tote()

    def hold_tote(self):
        d, s = self.sim.data, self.sim
        yaw = vmp.yaw_of(d.qpos[3:7])
        pos = (d.xpos[self.wrists[0]] + d.xpos[self.wrists[1]]) / 2 + (0.05 * np.cos(yaw), 0.05 * np.sin(yaw), 0.12)
        d.qpos[s.tote_adr:s.tote_adr + 7] = (*pos, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
        d.qvel[s.tote_dof:s.tote_dof + 6] = 0.0

    def step(self, vx, wz, monitor=None):
        sim, m, d = self.sim, self.sim.model, self.sim.data
        moving = bool(vx != 0.0 or wz != 0.0)
        self.controller.set_command(vx, wz, moving)
        q, dq = d.qpos[:36].copy(), d.qvel[6:35].copy()
        targets = self.controller.step(q, dq, d.sensordata[sim.gyro:sim.gyro + 3], d.qpos[3:7])
        if self.net is not None:
            x = np.concatenate([
                sc.mujoco_to_isaaclab_order(q[7:] - sc.DEFAULT_ANGLES), 0.1 * sc.mujoco_to_isaaclab_order(dq),
                sc.gravity_direction(d.qpos[3:7]), 0.25 * d.qvel[3:6], self.controller.last_action, self.residual,
                np.zeros(9), [float(self.age < HOLD)]])
            x = np.clip((x - self.mean) / np.sqrt(self.var + 1e-5), -5.0, 5.0)
            x[-10:-1] = 0.0                     # the correction never sees the tote
            for i, (w, b) in enumerate(self.net):
                x = w @ x + b
                if i < 3:
                    x = np.where(x > 0, x, np.exp(np.minimum(x, 0.0)) - 1.0)
            self.residual = np.clip(x, -1.0, 1.0)
        ramp = np.clip((self.age - 0.2) / 0.8, 0.0, 1.0)
        out = targets.copy()
        out[15:] = CARRY + (OPEN + ramp * (-SQUEEZE - OPEN)) * OPENING
        out += sc.isaaclab_to_mujoco_order(self.residual) * SCALE
        d.ctrl[self.ids] = out
        for _ in range(vmp.DECIMATION):
            if self.age < HOLD:
                self.hold_tote()
            sim.set_agv(sim.time)
            mujoco.mj_step(m, d)
            if monitor:
                monitor.update(sim.time)
            sim.time += m.opt.timestep
        sim.set_agv(sim.time)
        mujoco.mj_forward(m, d)
        self.age += vmp.DECIMATION * m.opt.timestep

    def lost(self):
        d, s = self.sim.data, self.sim
        gap = d.qpos[s.tote_adr:s.tote_adr + 3] - d.qpos[:3]
        return self.age >= HOLD and (gap[2] < -0.15 or np.hypot(*gap[:2]) > 0.75)


OFFSETS = {"centred": (0.0, 0.0), "back": (-0.08, 0.0), "forward": (0.08, 0.0), "side": (0.0, 0.10)}


def straight(job):
    mass, offset, net = job
    es.single_thread() if hasattr(es, "single_thread") else None
    sim = build(lambda: vmp.CarrySimulation(2.5), mass, OFFSETS[offset])
    sim.time, sim.set_agv = 0.0, lambda t: None
    carry = Carry(sim, str(HERE / "residual_v3.npz") if net else None)
    fell = lost = False
    touched = set()
    start = sim.data.qpos[:2].copy()
    while sim.time < 20.0 and not (fell or lost):
        carry.step(0.0 if carry.age < 0.5 else 0.55, 0.0)
        fell, lost = bool(sim.fallen()), bool(carry.lost())
        for c in sim.data.contact:
            names = [sim.model.geom(int(g)).name for g in c.geom]
            other = [x for x in names if not x.startswith(("tote", "left_hand", "right_hand", "floor"))]
            if any(x.startswith("tote") for x in names) and other and other[0]:
                touched.add(other[0])
    return mass, offset, net, fell, lost, round(float(sim.time), 1), round(float(np.linalg.norm(sim.data.qpos[:2] - start)), 1), sorted(touched)[:3]
