"""Render a 6 s front three-quarter video of the Isaac Lab policy carrying the 2.5 kg tote with a push."""

import argparse
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from verify_mjx_policies import CarrySimulation  # noqa: E402
from g1_tote_carry import policy_interface as pi  # noqa: E402

WIDTH, HEIGHT, FPS = 960, 720, 25


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", default=str(ROOT / "models" / "g1_isaac_sim2sim.onnx"))
    parser.add_argument("--output", default=str(ROOT / "outputs" / "g1_isaac_sim2sim_front.mp4"))
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--tote-mass", type=float, default=2.5)
    parser.add_argument("--push-time", type=float, default=3.0)
    args = parser.parse_args()

    policy = pi.OnnxLocomotionPolicy(args.policy)
    sim = CarrySimulation(args.tote_mass)
    sim.reset()
    renderer = mujoco.Renderer(sim.model, HEIGHT, WIDTH)
    cam = mujoco.MjvCamera()
    cam.distance = 2.15
    cam.azimuth = -152
    cam.elevation = -14

    cmd = np.array([0.6, 0.0, 0.0], dtype=np.float32)
    prev = np.zeros(pi.ACTION_DIM, dtype=np.float32)
    phase = 0.0
    steps = int(round(args.seconds / pi.CONTROL_DT))
    render_every = int(round(1.0 / (FPS * pi.CONTROL_DT)))
    frames = []
    for i in range(steps):
        t = i * pi.CONTROL_DT
        action = policy(sim.observe(cmd, prev, phase))
        prev = action
        push = 80.0 if args.push_time <= t < args.push_time + 0.1 else 0.0
        sim.step_control(action, push)
        phase = (phase + pi.CONTROL_DT / pi.GAIT_PERIOD) % 1.0
        if i % render_every == 0:
            cam.lookat[:] = [sim.data.qpos[0], sim.data.qpos[1], 0.75]
            renderer.update_scene(sim.data, cam)
            frames.append(renderer.render().copy())
        if sim.fallen():
            break
    renderer.close()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}",
         "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out)],
        stdin=subprocess.PIPE,
    )
    for frame in frames:
        proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
    proc.stdin.close()
    proc.wait()
    print(f"saved {out} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
