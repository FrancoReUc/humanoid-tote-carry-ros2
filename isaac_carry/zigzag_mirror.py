"""The tote of the Isaac Lab task added to a MuJoCo scene: rim, crate and hand collision meshes."""
import os, sys, types, xml.etree.ElementTree as ET
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import mujoco, numpy as np
from scipy.spatial.transform import Rotation as R
import verify_mjx_policies as vmp

DESC = Path(os.environ["SONIC_CARRY"]) / "repo/gear_sonic/data/assets/robot_description"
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
            spec.delete(geom)                  # the zigzag scene has walls, not shelves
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
    return sim
