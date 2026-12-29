"""Synthetic images with domain randomization for the AGV and pallet detector.

Writes outputs/yolo/data/{images,masks}/{train,val,test}. train and val are
randomized (object and camera pose, lights, colours, noise, blur, occluders).
test is the unchanged scene seen along the run layouts, to check the detector on
what the robot will actually see. Labels come from the simulator segmentation.
"""

import argparse
import sys
from multiprocessing import get_context
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import eval_agv_avoidance as ev  # noqa: E402
from g1_tote_carry import head_camera as hc  # noqa: E402

OUT = ROOT / "outputs" / "yolo" / "data"


def quat_z(yaw):
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


class Scene:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.sim = ev.AgvCarrySimulation(ev.DEFAULT, ev.TOTE_MASS)
        self.sim.reset()
        m = self.sim.model
        self.camera = hc.HeadCamera(m)
        self.base_qpos = self.sim.data.qpos.copy()
        self.colors = (m.mat_rgba.copy(), m.geom_rgba.copy())
        self.lights = (m.light_diffuse.copy(), m.light_pos.copy(), m.vis.headlight.diffuse.copy(),
                       m.vis.headlight.ambient.copy())
        self.agv, self.pallet = m.body("agv").id, m.body("pallet").id
        self.home = (m.body_pos.copy(), m.body_quat.copy())

    def place(self, body, x, y, yaw):
        m = self.sim.model
        m.body_pos[body][:2] = x, y
        m.body_quat[body] = quat_z(yaw)

    def randomize(self):
        rng, m, d = self.rng, self.sim.model, self.sim.data
        d.qpos[:] = self.base_qpos
        d.qpos[self.sim.agv_adr] = 0.0
        x, y, yaw = rng.uniform(-1.0, 3.0), rng.uniform(-0.6, 0.6), rng.uniform(-0.9, 0.9)
        dx, dy = x - d.qpos[0], y - d.qpos[1]
        d.qpos[0:2] = x, y
        d.qpos[3:7] = quat_z(yaw)
        # The tote is a free body: carry it along with the robot.
        tote = m.jnt_qposadr[m.joint("tote_freejoint").id]
        offset = d.qpos[tote:tote + 2] - (x - dx, y - dy)
        c, s = np.cos(yaw), np.sin(yaw)
        d.qpos[tote:tote + 2] = x + c * offset[0] - s * offset[1], y + s * offset[0] + c * offset[1]
        d.qpos[tote + 3:tote + 7] = quat_z(yaw)

        # AGV: mostly ahead and facing along the aisle, sometimes at any angle or absent.
        kind = rng.random()
        heading = rng.uniform(-np.pi, np.pi) if rng.random() < 0.35 else rng.uniform(-0.2, 0.2) + np.pi * rng.integers(2)
        if kind < 0.88:
            self.place(self.agv, x + rng.uniform(0.9, 6.5), rng.uniform(-0.75, 0.75), heading)
        else:
            self.place(self.agv, -20.0, 0.0, 0.0)
        if rng.random() < 0.8:
            self.place(self.pallet, x + rng.uniform(0.8, 5.0), rng.uniform(-0.65, 0.65), rng.uniform(-0.6, 0.6))
        else:
            self.place(self.pallet, -30.0, 0.0, 0.0)

        m.mat_rgba[:], m.geom_rgba[:] = self.colors
        for rgba in (m.mat_rgba, m.geom_rgba):
            tint = rng.uniform(0.6, 1.4, (len(rgba), 3))
            recolor = rng.random(len(rgba)) < 0.12
            rgba[:, :3] = np.clip(rgba[:, :3] * tint, 0, 1)
            rgba[recolor, :3] = rng.random((int(recolor.sum()), 3))
        diffuse, position, head_diffuse, head_ambient = self.lights
        m.light_diffuse[:] = np.clip(diffuse * rng.uniform(0.3, 1.8, (len(diffuse), 1)), 0, 1)
        m.light_pos[:] = position + rng.uniform(-1.5, 1.5, position.shape) * (1, 1, 0.3)
        m.vis.headlight.diffuse[:] = head_diffuse * rng.uniform(0.4, 1.5)
        m.vis.headlight.ambient[:] = head_ambient * rng.uniform(0.4, 2.0)
        mujoco.mj_forward(m, d)
        position, heading = hc.head_pose(d)
        position = position + rng.uniform(-0.08, 0.08, 3)
        return hc.camera_at(position, heading + rng.uniform(-0.12, 0.12), hc.PITCH_DEG + rng.uniform(-8.0, 8.0))

    def augment(self, image, labels):
        """Occluders, exposure, blur and noise on the finished picture."""
        rng = self.rng
        picture = Image.fromarray(image)
        draw = ImageDraw.Draw(picture)
        for _ in range(rng.integers(0, 4)):
            w, h = rng.integers(20, 130, 2)
            x, y = rng.integers(0, hc.WIDTH - w), rng.integers(0, hc.HEIGHT - h)
            color = tuple(int(v) for v in rng.integers(0, 256, 3))
            draw.rectangle((x, y, x + w, y + h), fill=color)
            labels[y:y + h + 1, x:x + w + 1] = -1
        for enhance in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
            picture = enhance(picture).enhance(rng.uniform(0.55, 1.45))
        if rng.random() < 0.4:
            picture = picture.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.8)))
        noisy = np.asarray(picture, dtype=np.float32) + rng.normal(0.0, rng.uniform(0.0, 12.0), image.shape)
        return np.clip(noisy, 0, 255).astype(np.uint8), labels


def save(split, name, image, labels):
    Image.fromarray(image).save(OUT / "images" / split / f"{name}.jpg", quality=90)
    Image.fromarray((labels + 1).astype(np.uint8)).save(OUT / "masks" / split / f"{name}.png")


def randomized(job):
    split, start, count = job
    scene = Scene(start + {"train": 0, "val": 1_000_000}[split])
    for i in range(start, start + count):
        camera = scene.randomize()
        d = scene.sim.data
        image = scene.camera.render(d, camera)
        labels = scene.camera.labels(d, camera)
        save(split, f"{i:05d}", *scene.augment(image, labels))


def test_set(count):
    """The real scene, along the AGV layouts, with the robot at places it walks through."""
    scene = Scene(2_000_000)
    rng, sim = scene.rng, scene.sim
    for i in range(count):
        layout = ev.LAYOUTS[int(rng.integers(len(ev.LAYOUTS)))]
        sim.reset()
        d, m = sim.data, sim.model
        m.body_pos[scene.pallet][:2] = layout.pallet_x, layout.pallet_y
        m.body_pos[scene.agv][1] = layout.agv_y
        d.qpos[sim.agv_adr] = layout.agv_state(rng.uniform(0.0, 12.0))[0]
        dx, dy = rng.uniform(0.0, 2.5), rng.uniform(-0.45, 0.45)
        tote = m.jnt_qposadr[m.joint("tote_freejoint").id]
        d.qpos[[0, tote]] += dx
        d.qpos[[1, tote + 1]] += dy
        mujoco.mj_forward(m, d)
        save("test", f"{i:05d}", scene.camera.render(d), scene.camera.labels(d))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", type=int, default=6000)
    parser.add_argument("--val", type=int, default=800)
    parser.add_argument("--test", type=int, default=600)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    for split in ("train", "val", "test"):
        for kind in ("images", "masks"):
            (OUT / kind / split).mkdir(parents=True, exist_ok=True)
    jobs = []
    for split, count in (("train", args.train), ("val", args.val)):
        jobs += [(split, start, min(200, count - start)) for start in range(0, count, 200)]
    with get_context("spawn").Pool(args.workers) as pool:
        for n, _ in enumerate(pool.imap_unordered(randomized, jobs), 1):
            print(f"{n}/{len(jobs)} blocks", flush=True)
    test_set(args.test)
    print("done")


if __name__ == "__main__":
    main()
