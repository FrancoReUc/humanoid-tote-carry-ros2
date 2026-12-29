"""Render SONIC carrying the tote, from a side camera that keeps the legs visible."""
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
import eval_sonic_baseline as sb
from g1_tote_carry import sonic_task as st
import eval_agv_avoidance as ev
from g1_tote_carry import policy_interface as pi
from g1_tote_carry import sonic_controller as sc
from g1_tote_carry.navigation import AvoidanceNavigator, NavConfig, yaw_from_quat

FPS = 25
WIDTH, HEIGHT = 1280, 720
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
LAYOUT = "agv_fast"
OUT = ROOT / "outputs" / "phase3" / "g1_sonic_agv_fast.mp4"


def main():
    layout = next(l for l in sb.LAYOUTS if l.name == LAYOUT)
    sim = ev.AgvCarrySimulation(layout, ev.TOTE_MASS)
    sb.apply_gains(sim)
    sim.reset()
    d = sim.data
    controller = sc.SonicController(sb.DEFAULT_MODELS)
    task = st.SonicTask(controller)
    task.reset(d.qpos[:sc.QPOS_DIM])
    monitor = ev.CollisionMonitor(sim.model, d)
    navigator = AvoidanceNavigator(sim.model, st.nav_config())
    gait = ev.GaitMonitor(sim.model)
    rack_group = 5
    for i in range(sim.model.ngeom):
        name = mujoco.mj_id2name(sim.model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
        if name.startswith(("rack_", "stock_")):
            sim.model.geom_group[i] = rack_group
    view = mujoco.MjvOption()
    view.geomgroup[rack_group] = 0
    renderer = mujoco.Renderer(sim.model, HEIGHT, WIDTH)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.distance = 2.8
    camera.elevation = -8
    camera.azimuth = 90
    font = ImageFont.truetype(FONT, 26)
    font_b = ImageFont.truetype(FONT_B, 30)
    frames_dir = OUT.parent / (OUT.stem + "_frames")
    frames_dir.mkdir(parents=True, exist_ok=True)
    frame_i = 0
    next_frame = 0.0
    fell = False
    reached = False
    for _ in range(int(round(40.0 / pi.CONTROL_DT))):
        cmd = navigator.command(sim.time, d)
        targets = task.targets(
            d.qpos[:sc.QPOS_DIM], d.qvel[6:6 + sc.NUM_JOINTS],
            d.sensordata[sim.gyro:sim.gyro + 3], d.qpos[3:7], cmd,
        )
        sb.step_sonic(sim, targets, monitor, sonic_arms=False)
        gait.update(sim.model, d, cmd)
        monitor.measure_clearance()
        if sim.time + 1e-9 >= next_frame:
            camera.lookat[:] = [float(d.qpos[0]), float(d.qpos[1]), 0.45]
            renderer.update_scene(d, camera=camera, scene_option=view)
            image = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, WIDTH, 78), fill=(245, 245, 245))
            draw.text((18, 8), "G1 tote carry, SONIC planner and controller, side view", font=font_b, fill=(20, 20, 20))
            yaw = float(np.degrees(yaw_from_quat(d.qpos[3:7])))
            draw.text(
                (18, 44),
                f"layout = {LAYOUT}    t = {sim.time:4.1f} s    state = {navigator.state}    x = {d.qpos[0]:4.2f} m    y = {d.qpos[1]:5.2f} m    yaw = {yaw:5.1f} deg",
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
        ["ffmpeg", "-y", "-framerate", str(FPS), "-i", str(frames_dir / "frame_%04d.png"),
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(OUT)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    stills = []
    for t in (1.0, 4.0, 8.0, 12.0, 16.0, 20.0):
        idx = min(frame_i - 1, int(round(t * FPS)))
        still = OUT.parent / f"{OUT.stem}_t{int(t)}.png"
        Image.open(frames_dir / f"frame_{idx:04d}.png").save(still)
        stills.append(str(still))
    print(json.dumps({
        "layout": LAYOUT,
        "frames": frame_i,
        "duration_s": round(sim.time, 2),
        "fell": fell,
        "goal_reached": reached,
        "success": reached and not fell and summary["collision_count"] == 0,
        "collisions": summary["collision_count"],
        "final_x_m": round(float(d.qpos[0]), 3),
        "gait": gait.summary(),
        "video": str(OUT),
        "stills": stills,
    }, indent=1))


if __name__ == "__main__":
    main()
