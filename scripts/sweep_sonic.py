"""Compare SONIC task settings on the 11 AGV layouts."""

import argparse
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import eval_agv_avoidance as ev  # noqa: E402
import eval_sonic_baseline as es  # noqa: E402

_controller = None


def run(setting, layout):
    global _controller
    if _controller is None:
        _controller = es.sc.SonicController(es.DEFAULT_MODELS)
    distance, hide, arms, gain, min_forward, *stop = setting
    row = es.run_rollout(layout, _controller, hide_arm_observation=hide, min_forward=min_forward,
                         speed_gain=gain, arm_reference=arms,
                         config=ev.NavConfig(give_way_distance=distance, stop_distance=stop[0] if stop else 0.0))
    # Largest step back while standing to wait.
    back, peak = 0.0, None
    for sample in row["path"]:
        if sample["state"] != "WAIT":
            peak = None
            continue
        peak = sample["x"] if peak is None else max(peak, sample["x"])
        back = max(back, peak - sample["x"])
    row.update(setting=setting, backslide_m=round(back, 3))
    return row


def summary(rows):
    return (f"success {sum(r['success'] for r in rows)}/{len(rows)} "
            f"falls {sum(r['fell_at_s'] is not None for r in rows)} "
            f"contacts {sum(r['collision_count'] for r in rows)} "
            f"time {np.mean([r['duration_s'] for r in rows]):.1f} s "
            f"backslide {max(r['backslide_m'] for r in rows):.2f} m "
            f"stride {np.mean([r['gait']['mean_stride_m'] or 0 for r in rows]):.3f} m")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--distances", type=float, nargs="+", default=[float("inf"), 3.0, 2.2])
    parser.add_argument("--hide", type=int, nargs="+", default=[1])
    parser.add_argument("--arms", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--gains", type=float, nargs="+", default=[1.0, 1.3])
    parser.add_argument("--min-forward", type=float, nargs="+", default=[0.35])
    parser.add_argument("--output", default=str(ROOT / "outputs" / "phase3" / "sweep.json"))
    args = parser.parse_args()
    settings = list(itertools.product(args.distances, map(bool, args.hide), map(bool, args.arms),
                                      args.gains, args.min_forward))
    jobs = [(s, l) for s in settings for l in es.LAYOUTS]
    with ProcessPoolExecutor(12) as pool:
        rows = list(pool.map(run, *zip(*jobs)))
    Path(args.output).write_text(json.dumps(rows))
    for i, setting in enumerate(settings):
        group = rows[i * len(es.LAYOUTS):(i + 1) * len(es.LAYOUTS)]
        print("dist={} hide={} arms={} gain={} min={}:".format(*setting), summary(group))


if __name__ == "__main__":
    main()
