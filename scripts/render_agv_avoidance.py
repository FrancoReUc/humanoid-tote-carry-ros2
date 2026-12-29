"""Render the warehouse avoidance demo and a path plot.

The video follows the walking policy in CPU MuJoCo. The navigation controller
only sends velocity commands. The AGV follows its prescribed path.
"""

import argparse
import json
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
from g1_tote_carry import policy_interface as pi  # noqa: E402
from g1_tote_carry.navigation import AvoidanceNavigator, NavConfig, yaw_from_quat  # noqa: E402
from g1_tote_carry.policy_profiles_v13 import leg_targets, profile_for  # noqa: E402

FPS = 25
WIDTH, HEIGHT = 1280, 720
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def layout_named(name):
    for layout in ev.LAYOUTS:
        if layout.name == name:
            return layout
    raise SystemExit(f"unknown layout {name}")


def render_demo(onnx, layout_name, output, seconds=40.0):
    layout = layout_named(layout_name)
    sim = ev.AgvCarrySimulation(layout)
    sim.reset()
    monitor = ev.CollisionMonitor(sim.model, sim.data)
    navigator = AvoidanceNavigator(sim.model, NavConfig())
    policy = pi.OnnxLocomotionPolicy(onnx)
    profile = profile_for("isaac_v11")
    renderer = mujoco.Renderer(sim.model, HEIGHT, WIDTH)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.distance = 4.6
    camera.elevation = -28
    camera.azimuth = 0
    font = ImageFont.truetype(FONT, 28)
    font_b = ImageFont.truetype(FONT_B, 32)
    frames_dir = output.parent / (output.stem + "_frames")
    frames_dir.mkdir(parents=True, exist_ok=True)
    prev = np.zeros(pi.ACTION_DIM, dtype=np.float32)
    phase = 0.0
    d = sim.data
    frame_i = 0
    next_frame = 0.0
    fell = False
    reached = False
    for _ in range(int(round(seconds / pi.CONTROL_DT))):
        cmd = navigator.command(sim.time, d)
        action = policy(sim.observe(cmd, prev, phase))
        prev = action
        targets = leg_targets(np.clip(action, -4.0, 4.0), phase, float(cmd[0]), profile, float(cmd[2]))
        sim.step_targets(targets, monitor)
        phase = (phase + pi.CONTROL_DT / profile.gait_period) % 1.0
        monitor.measure_clearance()
        if sim.time + 1e-9 >= next_frame:
            camera.lookat[:] = [float(d.qpos[0]) + 1.6, 0.0, 0.45]
            renderer.update_scene(d, camera=camera)
            image = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, WIDTH, 78), fill=(245, 245, 245))
            draw.text((18, 8), "G1 tote carry: pallet and AGV avoidance", font=font_b, fill=(20, 20, 20))
            yaw = float(np.degrees(yaw_from_quat(d.qpos[3:7])))
            draw.text(
                (18, 44),
                f"t = {sim.time:4.1f} s    state = {navigator.state}    x = {d.qpos[0]:4.2f} m    y = {d.qpos[1]:5.2f} m    yaw = {yaw:5.1f} deg",
                font=font,
                fill=(30, 30, 30),
            )
            image.save(frames_dir / f"frame_{frame_i:04d}.png")
            frame_i += 1
            next_frame += 1.0 / FPS
        if sim.fallen():
            fell = True
            break
        if d.qpos[0] >= NavConfig().goal_x:
            reached = True
            break
    summary = monitor.summary()
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", str(FPS), "-i", str(frames_dir / "frame_%04d.png"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(output),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    gif = output.with_suffix(".gif")
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(output), "-vf", "fps=12,scale=800:-1:flags=lanczos",
            str(gif),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    stills = []
    for t in (1.0, 6.0, 16.0, 22.0, 25.5):
        idx = min(frame_i - 1, int(round(t * FPS)))
        still = output.parent / f"{output.stem}_t{t:.0f}.png"
        Image.open(frames_dir / f"frame_{idx:04d}.png").save(still)
        stills.append(str(still))
    return {
        "layout": layout_name,
        "frames": frame_i,
        "fell": fell,
        "goal_reached": reached,
        "collisions": summary["collision_count"],
        "min_clearance_m": summary["min_clearance_overall_m"],
        "video": str(output),
        "gif": str(gif),
        "stills": stills,
    }


def plot_paths(eval_path, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = json.loads(Path(eval_path).read_text())
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)
    panels = [
        (axes[0], "pallet_far", "Pallet farther down the aisle"),
        (axes[1], "static_only", "Static pallet, no moving AGV"),
    ]
    colors = {
        "baseline": "#D55E00",
        "avoidance": "#0072B2",
        "ideal": "#6A3D9A",
    }
    for ax, layout, title in panels:
        ax.axhspan(-1.005, 1.005, color="#F2F2F2", zorder=0)
        ax.axhline(1.005, color="#444444", lw=1.2)
        ax.axhline(-1.005, color="#444444", lw=1.2)
        pallet_x = 3.6 if layout == "pallet_far" else 2.8
        ax.add_patch(plt.Rectangle((pallet_x - 0.60, 0.10), 1.20, 0.80, color="#C8A46A", alpha=0.9, label="pallet and crate"))
        for row in data["results"]:
            if row["layout"] != layout:
                continue
            if row["policy"] == "v12_latest" and row["mode"] == "baseline":
                xs = [p["x"] for p in row["path"]]
                ys = [p["y"] for p in row["path"]]
                ax.plot(xs, ys, color=colors["baseline"], lw=2.0, ls="--", label="v12 latest, straight command")
            elif row["policy"] == "v12_latest" and row["mode"] == "avoidance":
                xs = [p["x"] for p in row["path"]]
                ys = [p["y"] for p in row["path"]]
                ax.plot(xs, ys, color=colors["avoidance"], lw=2.4, label="v12 latest, avoidance")
            elif row["policy"] == "v11_mid" and row["mode"] == "avoidance":
                xs = [p["x"] for p in row["path"]]
                ys = [p["y"] for p in row["path"]]
                ax.plot(xs, ys, color="#000000", lw=1.6, ls=":", label="v11 mid, avoidance")
            elif row["policy"] == "ideal_tracker":
                xs = [p["x"] for p in row["path"]]
                ys = [p["y"] for p in row["path"]]
                ax.plot(xs, ys, color=colors["ideal"], lw=1.6, ls="-.", label="ideal command tracker")
        ax.set_xlim(-0.4, 5.4)
        ax.set_ylim(-1.15, 1.15)
        ax.set_xlabel("aisle position x (m)")
        ax.set_title(title)
        ax.set_aspect("equal", adjustable="box")
    axes[0].set_ylabel("lateral position y (m)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Warehouse aisle paths, 2.5 kg tote")
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    fig.savefig(output, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", default=str(ROOT / "outputs/agv_work/onnx/isaac_v12_latest.onnx"))
    parser.add_argument("--layout", default="pallet_far")
    parser.add_argument("--video", default=str(ROOT / "outputs/agv_work/g1_agv_avoidance_pallet_far.mp4"))
    parser.add_argument("--plot", default=str(ROOT / "outputs/agv_work/agv_avoidance_paths.png"))
    parser.add_argument("--eval", default=str(ROOT / "outputs/agv_work/final_eval.json"))
    args = parser.parse_args()
    info = render_demo(args.onnx, args.layout, Path(args.video))
    plot_paths(args.eval, Path(args.plot))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
