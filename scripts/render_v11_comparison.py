"""Render a 2x2 comparison of the NVIDIA walking reference and the trained isaac_v11 mid policy.

Top row is direct kinematic playback of g1_walk.npz (not a policy): pelvis, legs
and waist follow the recording and the arms are solved onto the tote handles, as
in outputs/reference_walk/render_reference_playback.py. Bottom row is the v11 mid
policy in CPU MuJoCo, with the control loop of evaluate_v11.evaluate_case without
a push. Left panels are front views, right panels are side views with racks hidden.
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
from render_v10_comparison import hide_group_for_racks, render_views  # noqa: E402
from verify_mjx_policies import CarrySimulation, yaw_of  # noqa: E402
from g1_tote_carry import policy_interface as pi  # noqa: E402
from g1_tote_carry import reference_gait_v11  # noqa: E402
from g1_tote_carry.policy_profiles_v11 import leg_targets, profile_for  # noqa: E402

PANEL_W, PANEL_H, FPS = 640, 480, 25
BANNER_H = 72
SECONDS = 6.0
TOTE_MASS = 2.5
COMMAND = (1.0, 0.0, 0.0)
STILL_TIMES = (0.0, 2.0, 4.0, 5.8)
MOTION = ROOT / "outputs" / "reference_walk" / "g1_walk.npz"
POLICY = ("isaac_v11_mid", ROOT / "outputs" / "v11_work" / "onnx" / "isaac_v11_mid.onnx")
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
ROW_NAMES = ("NVIDIA reference playback", "isaac_v11 mid policy")
VIEW_NAMES = ("front view", "side view")


def new_scene():
    """Fresh warehouse simulation with a renderer and the pelvis body id."""
    sim = CarrySimulation(TOTE_MASS)
    sim.reset()
    hide_group_for_racks(sim.model)
    pelvis = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    return sim, mujoco.Renderer(sim.model, PANEL_H, PANEL_W), pelvis


def reference_playback():
    """Returns per video frame (front, side, fell) tuples and a summary."""
    motion = np.load(MOTION)
    sim, renderer, pelvis = new_scene()
    model, data = sim.model, sim.data
    qadr = []
    for name in motion["joint_names"]:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, str(name))
        if jid < 0:
            raise ValueError(f"joint {name} is not in the MuJoCo model")
        qadr.append(int(model.jnt_qposadr[jid]))
    qadr = np.array(qadr)
    root = [str(n) for n in motion["body_names"]].index("pelvis")
    stride = float(motion["fps"][0]) / FPS
    if not stride.is_integer():
        raise ValueError("source frame rate must be a multiple of the video frame rate")
    count = int(round(SECONDS * FPS))
    if (count - 1) * int(stride) >= len(motion["joint_pos"]):
        raise ValueError("reference motion is shorter than the video")

    frames = []
    for k in range(count):
        i = k * int(stride)
        data.qpos[0:3] = motion["body_pos_w"][i, root]
        data.qpos[3:7] = motion["body_quat_w"][i, root]
        data.qpos[qadr] = motion["joint_pos"][i]
        data.qpos[sim.spec.arms.qpos_adr] = sim.arm_target
        mujoco.mj_forward(model, data)
        q_arm, _, _ = sim.controller.solve_bimanual(data, sim.tote_target(), yaw_of(data.qpos[3:7]))
        data.qpos[sim.spec.arms.qpos_adr] = q_arm
        sim.arm_target = q_arm
        sim.place_tote()
        mujoco.mj_forward(model, data)
        frames.append((*render_views(sim, renderer, pelvis), False))
    renderer.close()
    first, last = motion["body_pos_w"][0, root], motion["body_pos_w"][(count - 1) * int(stride), root]
    return frames, f"reference playback: x travel {float(last[0] - first[0]):.3f} m over {(count - 1) / FPS:.2f} s"


def policy_rollout(name, path):
    """Returns per video frame (front, side, fell) tuples and a summary."""
    policy = pi.OnnxLocomotionPolicy(path)
    profile = profile_for(name)
    settings = (profile.gait_period, profile.residual_scale, reference_gait_v11.WALK_GAIN)
    if settings != (1.04, 0.15, 1.0):
        raise ValueError(f"unexpected profile (gait period, residual scale, cycle gain): {settings}")
    sim, renderer, pelvis = new_scene()

    cmd = np.asarray(COMMAND, dtype=np.float32)
    prev = np.zeros(pi.ACTION_DIM, dtype=np.float32)
    phase = 0.0
    x0 = float(sim.data.qpos[0])
    render_every = int(round(1.0 / (FPS * pi.CONTROL_DT)))
    frames = []
    fell_at = None
    max_yaw = 0.0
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
        max_yaw = max(max_yaw, abs(float(np.degrees(yaw_of(sim.data.qpos[3:7])))))
        if sim.fallen():
            fell_at = (i + 1) * pi.CONTROL_DT
    renderer.close()
    summary = (f"{name}: distance {float(sim.data.qpos[0]) - x0:.3f} m, max heading {max_yaw:.1f} deg, "
               f"fell_at_s {fell_at}")
    return frames, summary


def compose(rows, t):
    """rows holds one (front, side, fell) tuple per row."""
    canvas = Image.new("RGB", (2 * PANEL_W, BANNER_H + len(rows) * PANEL_H), (20, 20, 20))
    for r, (front, side, _) in enumerate(rows):
        for c, image in enumerate((front, side)):
            canvas.paste(Image.fromarray(image), (c * PANEL_W, BANNER_H + r * PANEL_H))

    draw = ImageDraw.Draw(canvas, "RGBA")
    title = ImageFont.truetype(FONT_B, 24)
    sub = ImageFont.truetype(FONT, 17)
    tag = ImageFont.truetype(FONT_B, 18)
    draw.text((16, 9), "NVIDIA walking reference vs trained isaac_v11, 2.5 kg tote", font=title, fill=(255, 255, 255))
    draw.text((16, 43), "Top: direct kinematic playback, not a policy. Bottom: trained v11 mid at 1.0 m/s command.",
              font=sub, fill=(220, 220, 220))
    draw.text((2 * PANEL_W - 16, 9), f"t = {t:4.2f} s", font=title, fill=(255, 255, 255), anchor="ra")

    for r, (row_name, (_, _, fell)) in enumerate(zip(ROW_NAMES, rows)):
        for c, view in enumerate(VIEW_NAMES):
            x, y = c * PANEL_W + 10, BANNER_H + r * PANEL_H + 10
            text = f"{row_name}  |  {view}" + ("  |  FELL" if fell else "")
            left, top, right, bottom = draw.textbbox((x, y), text, font=tag)
            draw.rectangle([left - 6, top - 6, right + 6, bottom + 6], fill=(0, 0, 0, 170))
            draw.text((x, y), text, font=tag, fill=(255, 255, 255))
    draw.line([(PANEL_W, BANNER_H), (PANEL_W, canvas.height)], fill=(20, 20, 20), width=3)
    draw.line([(0, BANNER_H + PANEL_H), (canvas.width, BANNER_H + PANEL_H)], fill=(20, 20, 20), width=3)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default=str(ROOT / "outputs" / "v11_work" / "g1_reference_vs_v11_front_side.mp4"))
    args = parser.parse_args()

    rows = []
    for frames, summary in (reference_playback(), policy_rollout(*POLICY)):
        rows.append(frames)
        print(summary)
    if len(rows[0]) != len(rows[1]):
        raise RuntimeError("rows have different frame counts")
    images = [compose(pair, k / FPS) for k, pair in enumerate(zip(*rows))]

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
        still = still_dir / f"reference_vs_v11_t{t:.1f}s.png"
        images[int(round(t * FPS))].save(still)
        print(f"saved {still}")


if __name__ == "__main__":
    main()
