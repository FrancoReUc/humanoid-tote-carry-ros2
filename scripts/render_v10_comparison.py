"""Render a 2x2 comparison of the v8 and v10 policies carrying the 2.5 kg tote in CPU MuJoCo.

Top row is isaac_v8, bottom row is isaac_v10 mid. Left panels are front views with
the warehouse visible, right panels are side views with the racks hidden. The
control loop matches evaluate_v10.evaluate_case without a push.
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

from evaluate_v10 import step_control  # noqa: E402
from verify_mjx_policies import CarrySimulation  # noqa: E402
from g1_tote_carry import policy_interface as pi  # noqa: E402
from g1_tote_carry.policy_profiles import leg_targets, profile_for  # noqa: E402

PANEL_W, PANEL_H, FPS = 640, 480, 25
BANNER_H = 72
SECONDS = 6.0
TOTE_MASS = 2.5
COMMAND = (0.6, 0.0, 0.0)
STILL_TIMES = (0.0, 2.0, 4.0, 5.8)
RACK_GROUP = 5
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
POLICIES = (
    ("isaac_v8", ROOT / "models" / "g1_isaac_sim2sim.onnx"),
    ("isaac_v10_mid", ROOT / "outputs" / "v10_work" / "onnx" / "isaac_v10_mid.onnx"),
)
# view name, azimuth, elevation, racks visible
VIEWS = (("front view", 180.0, -12.0, True), ("side view", 90.0, -6.0, False))
CAMERA_DISTANCE = 2.35


def hide_group_for_racks(model):
    """Moves rack and stock geoms to their own group so a view can switch them off."""
    for i in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if name.startswith(("rack_", "stock_")):
            model.geom_group[i] = RACK_GROUP


def render_views(sim, renderer, pelvis):
    images = []
    for _, azimuth, elevation, racks in VIEWS:
        cam = mujoco.MjvCamera()
        cam.distance = CAMERA_DISTANCE
        cam.azimuth = azimuth
        cam.elevation = elevation
        cam.lookat[:] = sim.data.xpos[pelvis]
        option = mujoco.MjvOption()
        option.geomgroup[RACK_GROUP] = int(racks)
        renderer.update_scene(sim.data, cam, scene_option=option)
        images.append(renderer.render().copy())
    return images


def rollout(name, path):
    """Returns per video frame (front, side, fell) tuples and a summary."""
    policy = pi.OnnxLocomotionPolicy(path)
    profile = profile_for(name)
    sim = CarrySimulation(TOTE_MASS)
    sim.reset()
    hide_group_for_racks(sim.model)
    pelvis = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    renderer = mujoco.Renderer(sim.model, PANEL_H, PANEL_W)

    cmd = np.asarray(COMMAND, dtype=np.float32)
    prev = np.zeros(pi.ACTION_DIM, dtype=np.float32)
    phase = 0.0
    x0 = float(sim.data.qpos[0])
    render_every = int(round(1.0 / (FPS * pi.CONTROL_DT)))
    frames = []
    fell_at = None
    for i in range(int(round(SECONDS / pi.CONTROL_DT))):
        if i % render_every == 0:
            frames.append((*render_views(sim, renderer, pelvis), fell_at is not None))
        if fell_at is not None:
            continue  # hold the pose at the moment of the fall
        action = policy(sim.observe(cmd, prev, phase))
        prev = action
        targets = leg_targets(np.clip(action, -4.0, 4.0), phase, float(cmd[0]), profile)
        step_control(sim, targets, 0.0)
        phase = (phase + pi.CONTROL_DT / profile.gait_period) % 1.0
        if sim.fallen():
            fell_at = (i + 1) * pi.CONTROL_DT
    renderer.close()
    summary = f"{name}: distance {float(sim.data.qpos[0]) - x0:.3f} m, fell_at_s {fell_at}"
    return frames, summary


def compose(rows, t):
    """rows holds one (front, side, fell) tuple per policy."""
    canvas = Image.new("RGB", (2 * PANEL_W, BANNER_H + len(rows) * PANEL_H), (20, 20, 20))
    for r, (front, side, _) in enumerate(rows):
        for c, image in enumerate((front, side)):
            canvas.paste(Image.fromarray(image), (c * PANEL_W, BANNER_H + r * PANEL_H))

    draw = ImageDraw.Draw(canvas, "RGBA")
    title = ImageFont.truetype(FONT_B, 24)
    sub = ImageFont.truetype(FONT, 17)
    tag = ImageFont.truetype(FONT_B, 18)
    draw.text((16, 9), "CPU MuJoCo tote carry at 0.6 m/s, 2.5 kg tote", font=title, fill=(255, 255, 255))
    draw.text((16, 43), "v10 uses the walking reference as a residual leg target. v10 was not promoted.",
              font=sub, fill=(220, 220, 220))
    draw.text((2 * PANEL_W - 16, 9), f"t = {t:4.2f} s", font=title, fill=(255, 255, 255), anchor="ra")

    for r, ((name, _), (_, _, fell)) in enumerate(zip(POLICIES, rows)):
        for c, view in enumerate(VIEWS):
            x, y = c * PANEL_W + 10, BANNER_H + r * PANEL_H + 10
            text = f"{name}  |  {view[0]}" + ("  |  FELL" if fell else "")
            left, top, right, bottom = draw.textbbox((x, y), text, font=tag)
            draw.rectangle([left - 6, top - 6, right + 6, bottom + 6], fill=(0, 0, 0, 170))
            draw.text((x, y), text, font=tag, fill=(255, 255, 255))
    draw.line([(PANEL_W, BANNER_H), (PANEL_W, canvas.height)], fill=(20, 20, 20), width=3)
    draw.line([(0, BANNER_H + PANEL_H), (canvas.width, BANNER_H + PANEL_H)], fill=(20, 20, 20), width=3)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default=str(ROOT / "outputs" / "v10_work" / "g1_v8_vs_v10_front_side.mp4"))
    args = parser.parse_args()

    rollouts = []
    for name, path in POLICIES:
        frames, summary = rollout(name, path)
        rollouts.append(frames)
        print(summary)
    images = [compose(rows, k / FPS) for k, rows in enumerate(zip(*rollouts))]

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    width, height = images[0].size
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
         "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "19", str(out)],
        stdin=subprocess.PIPE,
    )
    for image in images:
        proc.stdin.write(image.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    print(f"saved {out} ({len(images)} frames, {width}x{height})")

    still_dir = out.parent / "stills"
    still_dir.mkdir(exist_ok=True)
    for t in STILL_TIMES:
        still = still_dir / f"v8_vs_v10_t{t:.1f}s.png"
        images[int(round(t * FPS))].save(still)
        print(f"saved {still}")


if __name__ == "__main__":
    main()
