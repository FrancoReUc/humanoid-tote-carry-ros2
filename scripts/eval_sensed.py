"""Compare the navigator with labelled rays against the same navigator on LiDAR and map.

Both use the true pose here, so this isolates the cost of the perception. The run
with an estimated pose (AMCL) is ros2/eval_sensed_ros.py.
"""

import argparse
import json
import os
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import eval_sonic_baseline as es  # noqa: E402
import validate_sonic as vs  # noqa: E402
from g1_tote_carry import fleet, perception, rl_nav, vehicle_camera  # noqa: E402
from g1_tote_carry import sonic_task as st  # noqa: E402

MAP = ROOT / "assets" / "maps" / "aisle.yaml"
# The estimate can read ahead of the robot, so the navigator aims a little past the judged goal.
GOAL_MARGIN = 0.15
POLICY = Path(os.environ.get("RL_POLICY", ROOT / "models" / "rl_navigator.npz"))


def layout_set(name):
    if name == "base":
        return list(es.LAYOUTS)
    return vs.layouts(30, int(name.removeprefix("seed")))


def sensed(model, config, anticipate=False, camera=False):
    config = st.nav_config(goal_x=config.goal_x + GOAL_MARGIN, anticipate=anticipate)
    eye = vehicle_camera.VehicleCamera(model) if camera else None
    return perception.SensedNavigator(model, MAP, config, vehicle_camera=eye)


def learned(model, config):
    return rl_nav.RLNavigator(model, POLICY)


def single_thread():
    """One ONNX thread per worker; the default of one per core stalls a pool."""
    import onnxruntime as ort
    create = ort.InferenceSession

    def limited(path, *args, **kwargs):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        return create(path, options, *args, **kwargs)

    ort.InferenceSession = limited


def run(job):
    mode, layout = job
    controller = es.sc.SonicController(es.DEFAULT_MODELS)
    base, *options = mode.split("+")
    anticipate = "anticipate" in options
    extra = {"config": st.nav_config(anticipate=anticipate)}
    if base == "rl":
        extra["navigator_factory"] = learned
    if base == "sensed":
        extra["navigator_factory"] = partial(sensed, anticipate=anticipate, camera="camera" in options)
    if "fleet" in options:
        extra["fleet_factory"] = fleet.Fleet
    row = es.run_rollout(layout, controller, **extra)
    row.pop("path")
    row.pop("gait")
    return mode, row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sets", nargs="+", default=["base", "seed7"])
    parser.add_argument("--modes", nargs="+", default=["labelled", "sensed"])
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--output", default=str(ROOT / "outputs" / "phase7" / "perception_eval.json"))
    args = parser.parse_args()
    jobs = [(mode, layout) for name in args.sets for mode in args.modes for layout in layout_set(name)]
    # Workers are recycled: memory grows with each episode that renders the camera.
    with Pool(args.workers, initializer=single_thread, maxtasksperchild=3) as pool:
        rows = []
        for mode, row in pool.imap(run, jobs, chunksize=1):
            rows.append((mode, row))
            print(f"  {len(rows)}/{len(jobs)} {mode} {row['layout']['name']} success={row['success']} t={row['duration_s']}", flush=True)
    report, start = {}, 0
    for name in args.sets:
        for mode in args.modes:
            count = len(layout_set(name))
            chunk = [r for _, r in rows[start:start + count]]
            start += count
            report[f"{name}/{mode}"] = chunk
            times = [r["goal_time_s"] for r in chunk if r["success"]]
            waits = [r["state_time_s"].get("WAIT", 0.0) for r in chunk]
            print(f"{name:7s} {mode:20s} mean_time_s={sum(times) / max(1, len(times)):.1f} "
                  f"mean_wait_s={sum(waits) / len(waits):.1f}", flush=True)
            failed = [r["layout"]["name"] for r in chunk if not r["success"]]
            print(f"{name:7s} {mode:9s} success {count - len(failed)}/{count} "
                  f"falls={sum(r['fell_at_s'] is not None for r in chunk)} "
                  f"contacts={sum(r['collision_count'] for r in chunk)} failed={failed}", flush=True)
    Path(args.output).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
