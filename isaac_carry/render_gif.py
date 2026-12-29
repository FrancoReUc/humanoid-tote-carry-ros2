"""Replay recorded Isaac Lab episodes in MuJoCo, SONIC alone beside SONIC plus the correction.

usage: render_gif.py ALONE.npz CORRECTED.npz CONDITION_INDEX OUT.gif
The .npz files hold the arrays of the TRAJ file that carry_rl.py saves.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import mujoco, numpy as np
from PIL import Image, ImageDraw, ImageFont
import verify_mjx_policies as vmp

runs = [(sys.argv[1], "SONIC alone"), (sys.argv[2], "SONIC + trained correction")]
condition = int(sys.argv[3])        # index in the conditions list
out = sys.argv[4]

sim = vmp.CarrySimulation(2.5)
model, data = sim.model, sim.data
# Show only the robot and the floor: the warehouse would hide them.
pelvis = model.body("pelvis").id
for g in range(model.ngeom):
    if model.body_rootid[model.geom_bodyid[g]] != pelvis and model.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE:
        model.geom_group[g] = 5
renderer = mujoco.Renderer(model, 360, 420)
camera = mujoco.MjvCamera()
camera.distance, camera.elevation, camera.azimuth = 3.2, -14, 130
bold = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
def load(path):
    if path.endswith(".npz"):
        return np.load(path)
    raise SystemExit("convert the TRAJ file to .npz first (see README.md in this folder)")


loaded = [load(path) for path, _ in runs]
mass, offset = loaded[0]["mass"][condition], str(loaded[0]["offset"][condition])

def add_box(scene, pos, quat, local, half, color):
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, quat)
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_BOX, np.array(half), pos + mat.reshape(3, 3) @ local, mat,
                        np.array(color, dtype=np.float32))
    scene.ngeom += 1

def frame(traj, i):
    row = traj["frames"][i, condition].astype(float)
    n = len(traj["joints"])
    data.qpos[:3], data.qpos[3:7] = row[:3], row[3:7]
    for name, value in zip(traj["joints"].tolist(), row[7:7 + n]):
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if j >= 0:
            data.qpos[model.jnt_qposadr[j]] = value
    mujoco.mj_forward(model, data)
    camera.lookat[:] = [row[0], row[1], 0.75]
    renderer.update_scene(data, camera=camera)
    pos, quat = row[7 + n:10 + n], row[10 + n:14 + n]
    add_box(renderer.scene, pos, quat, np.zeros(3), (0.15, 0.25, 0.01), (0.90, 0.62, 0.0, 1))
    add_box(renderer.scene, pos, quat, np.array([0, 0, -0.10]), (0.10, 0.10, 0.09), (0.55, 0.38, 0.2, 1))
    held = row[9 + n] > row[2] - 0.15 and np.hypot(*(row[7 + n:9 + n] - row[:2])) < 0.75
    return Image.fromarray(renderer.render()), held

images, lost = [], [False, False]
for i in range(0, len(loaded[0]["frames"]), 2):
    canvas = Image.new("RGB", (840, 420), (245, 245, 245))
    d = ImageDraw.Draw(canvas)
    d.text((10, 6), f"G1 carrying a {mass:g} kg tote   t = {i * loaded[0]['dt']:4.1f} s", font=bold, fill=(30, 30, 30))
    for side, (traj, (_, label)) in enumerate(zip(loaded, runs)):
        view, held = frame(traj, i)
        lost[side] |= i * traj["dt"] > 1.6 and not held
        canvas.paste(view, (side * 420, 44))
        d.text((side * 420 + 10, 27), label + ("   tote lost" if lost[side] else ""), font=bold,
               fill=(213, 94, 0) if lost[side] else (0, 114, 178))
    d.text((10, 404), "Isaac Lab episodes, replayed in MuJoCo for viewing", font=small, fill=(90, 90, 90))
    images.append(canvas)
palette = images[len(images) // 2].quantize(colors=160)
images = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in images]
images[0].save(out, save_all=True, append_images=images[1:], duration=200, loop=0, optimize=True)
