"""Measure MJX GPU throughput while stepping the Unitree G1."""

import argparse
import time
from pathlib import Path

import jax
import mujoco
from mujoco import mjx

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(ROOT / "assets" / "unitree_g1" / "scene_mjx.xml"))
    parser.add_argument("--batch", type=int, nargs="+", default=[1024, 2048, 4096, 8192])
    parser.add_argument("--seconds", type=float, default=10.0)
    args = parser.parse_args()

    print("jax", jax.__version__, "devices", jax.devices())
    model = mujoco.MjModel.from_xml_path(args.model)
    mx = mjx.put_model(model)
    nstep = max(1, int(round(args.seconds / model.opt.timestep)))
    print(f"model {Path(args.model).name}: timestep {model.opt.timestep} s, {nstep} steps = {args.seconds} s sim time")

    def rollout(dx):
        def body(d, _):
            return mjx.step(mx, d), None
        dx, _ = jax.lax.scan(body, dx, None, length=nstep)
        return dx

    run = jax.jit(jax.vmap(rollout))

    for batch in args.batch:
        dx = mjx.make_data(mx)
        key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "knees_bent")
        if key >= 0:
            dx = dx.replace(qpos=jax.numpy.asarray(model.key_qpos[key]))
        dx = jax.vmap(lambda _: dx)(jax.numpy.arange(batch))
        t0 = time.perf_counter()
        out = run(dx)
        jax.block_until_ready(out.qpos)
        compile_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        out = run(dx)
        jax.block_until_ready(out.qpos)
        elapsed = time.perf_counter() - t0
        sps = batch * nstep / elapsed
        print(f"batch {batch:5d}: compile+run {compile_s:6.2f} s, run {elapsed:6.3f} s, {sps:,.0f} env steps/s")


if __name__ == "__main__":
    main()
