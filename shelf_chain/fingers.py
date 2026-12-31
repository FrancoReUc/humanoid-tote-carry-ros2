"""Tote with a vertical grip on each side, and three-finger hands that really close (URDF joints, limits and efforts)."""
import os, sys, xml.etree.ElementTree as ET
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import carry_mujoco as cm, mj, pick
import mujoco, numpy as np
from scipy.spatial.transform import Rotation as R
from g1_tote_carry import sonic_controller as sc
import verify_mjx_policies as vmp
OUT = float(os.environ.get("OUT", 0.035))                  # hands this much wider than in the open-hand version
GX, GY, GR = float(os.environ.get("GX", 0.0)), float(os.environ.get("GY", 0.148)), float(os.environ.get("GR", 0.014))
STOP, DISC = float(os.environ.get("STOP", .057)), .042
FINGERS = ("thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1")
CLOSED = {"left": np.array([0.0, 0.7, 1.2, -1.3, -1.5, -1.3, -1.5]), "right": np.array([0.0, -0.7, -1.2, 1.3, 1.5, 1.3, 1.5])}
URDF = ET.parse(cm.DESC / "urdf/g1/main.urdf").getroot()
J = {j.get("name"): j for j in URDF.findall("joint")}; L = {l.get("name"): l for l in URDF.findall("link")}
vec = lambda s: [float(v) for v in s.split()]
def origin(e):
    o = e.find("origin"); o = {} if o is None else o; q = R.from_euler("xyz", vec(o.get("rpy", "0 0 0"))).as_quat()[[3, 0, 1, 2]]; return vec(o.get("xyz", "0 0 0")), q

plain = cm.edit
def edit(spec, mass, com):
    plain(spec, mass, com)
    tote = spec.body("tote")
    for g in tote.geoms:
        if g.name == "tote_rim": g.size = (.105, .105, .01)       # with grips the wide rim is only in the way
    for s in (1, -1):
        axis = np.array([-.42, 0, .9]) / np.hypot(.42, .9); c = np.array([GX, s * GY, -.075])      # parallel to the closing axis of the fingers
        a, b = c + axis * STOP, c - axis * .085 / axis[2]
        dark = dict(rgba=(.2, .2, .2, 1), friction=(1, .005, .0001), mass=0)
        tote.add_geom(name=f"tote_grip_{s}", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=(GR, 0, 0), fromto=[*a, *b], condim=4, **dark)
        tote.add_geom(name=f"tote_disc_{s}", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=(DISC, 0, 0), fromto=[*a, *(a + axis * .008)], condim=4, **dark)   # stops the hand from sliding up
        for n, e in (("top", a + axis * .004), ("foot", b)):
            tote.add_geom(name=f"tote_{n}_{s}", type=mujoco.mjtGeom.mjGEOM_BOX, size=(.012, (GY - .1) / 2, .006), pos=(e[0], s * (GY + .1) / 2, e[2]), **dark)
    for side in ("left", "right"):
        wrist = spec.body(f"{side}_wrist_yaw_link")
        for g in list(wrist.geoms):                        # everything beyond the palm becomes moving fingers
            if "rubber_hand" in g.meshname: spec.delete(g)
            elif g.name in (f"{side}_hand_col_0", f"{side}_hand_col_1"): g.group, g.rgba = 2, (.25, .25, .27, 1)
        parts = [q[0].stem for q in cm.hand_parts(side)]
        for i, n in enumerate(parts):
            if any(f in n for f in FINGERS):
                for g in list(wrist.geoms):
                    if g.name == f"{side}_hand_col_{i}": spec.delete(g)
        pos, q = origin(J[f"{side}_hand_palm_joint"]); base = R.from_quat(np.array(q)[[1, 2, 3, 0]])
        made = {}
        for f in FINGERS:
            j = J[f"{side}_hand_{f}_joint"]; parent = j.find("parent").get("link"); fp, fq = origin(j)
            if parent in made: body = made[parent]
            else:
                body = wrist; T = base * R.from_quat(np.array(fq)[[1, 2, 3, 0]]); fp = base.apply(fp) + pos; fq = T.as_quat()[[3, 0, 1, 2]]
            b = body.add_body(name=f"{side}_hand_{f}", pos=fp, quat=fq); made[f"{side}_hand_{f}_link"] = b
            lim = j.find("limit"); effort = float(lim.get("effort"))
            b.add_joint(name=f"{side}_hand_{f}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=vec(j.find("axis").get("xyz")), range=tuple((np.degrees if spec.compiler.degree else float)(float(lim.get(k))) for k in ("lower", "upper")),
                        limited=mujoco.mjtLimited.mjLIMITED_TRUE, damping=.05, armature=.002)
            i = L[f"{side}_hand_{f}_link"].find("inertial")
            b.mass = float(i.find("mass").get("value")); b.ipos = vec(i.find("origin").get("xyz")); b.inertia = (3e-5,) * 3; b.explicitinertial = True
            for k, col in enumerate(L[f"{side}_hand_{f}_link"].findall("collision")):
                mesh = f"{side}_hand_col_{parts.index(f'{side}_hand_{f}_link')}"; cp, cq = origin(col)
                b.add_geom(name=f"{side}_finger_{f}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh, pos=cp, quat=cq, contype=1, conaffinity=1, mass=0, rgba=(.25, .25, .27, 1), friction=(1, .005, .0001), condim=4)
            a = spec.add_actuator(name=f"{side}_hand_{f}", target=f"{side}_hand_{f}", trntype=mujoco.mjtTrn.mjTRN_JOINT)
            a.set_to_position(kp=3.0, kv=.1); a.forcelimited, a.forcerange = True, (-effort, effort)

    # adjacent finger links and palm overlap by design
    for side in ("left", "right"):
        names = [f"{side}_hand_{f}" for f in FINGERS] + [f"{side}_wrist_yaw_link"]
        for i, a in enumerate(names):
            for b in names[i + 1:]: spec.add_exclude(bodyname1=a, bodyname2=b)
cm.edit = edit

def body_actuators(sim):
    """The 29 body actuators in SONIC's order, without the finger motors."""
    m = sim.model; ids = [a for a in range(m.nu) if "_hand_" not in m.actuator(a).name]
    assert len(ids) == 29; return np.array(sorted(ids, key=lambda a: m.jnt_qposadr[m.actuator_trnid[a, 0]]))
cm.es.actuator_ids = body_actuators
