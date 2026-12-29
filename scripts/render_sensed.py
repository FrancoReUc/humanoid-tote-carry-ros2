"""Video of a recorded ROS run: the robot on the left, what it perceives on the right.

Record with RECORD=$PWD/outputs/phase7/run.npz ros2/run_sensed.sh LAYOUT, then
python scripts/render_sensed.py outputs/phase7/run.npz
"""

import argparse
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import eval_agv_avoidance as ev  # noqa: E402
import eval_sonic_baseline as es  # noqa: E402
import validate_sonic as vs  # noqa: E402
from g1_tote_carry.perception import OccupancyMap  # noqa: E402

FPS = 25
WIDTH, HEIGHT, VIEW = 1280, 720, 760
BAR = 70
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
# Okabe-Ito
BLUE, ORANGE, SKY, VERMILLION, GREEN = (0, 114, 178), (230, 159, 0), (86, 180, 233), (213, 94, 0), (0, 158, 115)
INK, PAPER = (30, 30, 30), (245, 245, 245)
SCALE = 76.0                       # pixels per metre of the top view
X_MIN, X_MAX = -0.8, 6.0


def find_layout(name):
    if name.startswith("random_"):
        _, seed, index = name.split("_")
        return vs.layouts(30, int(seed))[int(index)]
    return next(l for l in es.LAYOUTS if l.name == name)


class TopView:
    """The aisle seen from above, robot walking up the panel."""

    def __init__(self, map_path):
        self.width, self.height = WIDTH - VIEW, HEIGHT - BAR
        grid = OccupancyMap(map_path, tolerance=0.0)
        rows, cols = np.nonzero(grid.grid)
        cells = np.stack([cols, rows], axis=1) * grid.resolution + grid.origin + grid.resolution / 2
        self.base = Image.new("RGB", (self.width, self.height), PAPER)
        draw = ImageDraw.Draw(self.base)
        for x, y in cells:
            self.dot(draw, (x, y), 2, (120, 120, 120))

    def pixel(self, point):
        x, y = point
        return (self.width / 2 - y * SCALE,
                self.height - 20 - (x - X_MIN) * (self.height - 40) / (X_MAX - X_MIN))

    def dot(self, draw, point, radius, color):
        u, v = self.pixel(point)
        draw.ellipse((u - radius, v - radius, u + radius, v + radius), fill=color)

    def draw(self, pose, points, moving, trail, font):
        image = self.base.copy()
        draw = ImageDraw.Draw(image)
        if len(trail) > 1:
            draw.line([self.pixel(p) for p in trail], fill=SKY, width=3)
        for point, is_moving in zip(points, moving):
            self.dot(draw, point, 4, VERMILLION if is_moving else BLUE)
        if np.isfinite(pose[0]):
            x, y, yaw = pose
            c, s = np.cos(yaw), np.sin(yaw)
            corners = ((0.57, 0.315), (0.57, -0.315), (-0.2, -0.315), (-0.2, 0.315))
            draw.polygon([self.pixel((x + c * a - s * b, y + s * a + c * b)) for a, b in corners],
                         outline=ORANGE, width=4)
            self.dot(draw, (x, y), 6, ORANGE)
        for i, (color, label) in enumerate(((ORANGE, "robot (AMCL estimate)"), (BLUE, "LiDAR: static"),
                                            (VERMILLION, "LiDAR: moving"), ((120, 120, 120), "SLAM map"))):
            draw.rectangle((12, 12 + 24 * i, 26, 26 + 24 * i), fill=color)
            draw.text((34, 10 + 24 * i), label, font=font, fill=INK)
        return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    record = np.load(args.record)
    name = str(record["layout"])
    output = Path(args.output or Path(args.record).with_suffix(".mp4"))
    sim = ev.AgvCarrySimulation(find_layout(name), ev.TOTE_MASS)
    model, data = sim.model, sim.data
    for i in range(model.ngeom):
        if (model.geom(i).name or "").startswith(("rack_", "stock_")):
            model.geom_group[i] = 5
    option = mujoco.MjvOption()
    option.geomgroup[5] = 0
    renderer = mujoco.Renderer(model, HEIGHT - BAR, VIEW)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.distance, camera.elevation, camera.azimuth = 3.6, -28, 35
    top = TopView(ROOT / "assets" / "maps" / "aisle.yaml")
    title, font, small = (ImageFont.truetype(FONT_BOLD, 26), ImageFont.truetype(FONT, 22),
                          ImageFont.truetype(FONT, 17))
    ends = np.cumsum(record["counts"])
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}",
         "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", str(output)],
        stdin=subprocess.PIPE)
    trail = []
    for i, t in enumerate(record["t"]):
        data.qpos[:] = record["qpos"][i]
        mujoco.mj_forward(model, data)
        camera.lookat[:] = [data.qpos[0] + 0.4, 0.0, 0.5]
        renderer.update_scene(data, camera=camera, scene_option=option)
        pose = record["pose"][i]
        if np.isfinite(pose[0]):
            trail.append(pose[:2])
        points = slice(ends[i] - record["counts"][i], ends[i])
        frame = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
        frame.paste(Image.fromarray(renderer.render()), (0, BAR))
        frame.paste(top.draw(pose, record["points"][points], record["moving"][points], trail, small), (VIEW, BAR))
        draw = ImageDraw.Draw(frame)
        draw.text((16, 8), "G1 tote carry: LiDAR, SLAM map and AMCL (simulated sensing)", font=title, fill=INK)
        draw.text((16, 40), f"layout = {name}    t = {t:4.1f} s    state = {record['state'][i]}",
                  font=font, fill=INK)
        ffmpeg.stdin.write(frame.tobytes())
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise SystemExit("ffmpeg failed")
    print(output)


if __name__ == "__main__":
    main()
