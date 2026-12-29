"""Check the chosen SONIC settings on layouts that were not used to choose them."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import eval_agv_avoidance as ev  # noqa: E402
import sweep_sonic as sweep  # noqa: E402

# (give way distance, hide arm observation, arm reference, speed gain, min forward)
SETTINGS = {
    "current": (float("inf"), True, False, 1.0, 0.35),
    "arm reference, gain 1.3": (float("inf"), False, True, 1.3, 0.35),
    "hidden arms, gain 1.3": (float("inf"), True, False, 1.3, 0.35),
}


def layouts(count=30, seed=7):
    rng = np.random.default_rng(seed)
    result = []
    for i in range(count):
        side = float(rng.choice((-0.5, 0.5)))
        result.append(replace(
            ev.DEFAULT, name=f"random_{i:02d}", pallet_x=float(rng.uniform(2.2, 3.6)), pallet_y=-side,
            agv_y=side, agv_speed=float(rng.uniform(0.4, 0.8)), agv_delay_s=float(rng.uniform(0.0, 4.0)),
        ))
    return result


def main():
    cases = layouts()
    with ProcessPoolExecutor(12) as pool:
        for name, setting in SETTINGS.items():
            rows = list(pool.map(sweep.run, [setting] * len(cases), cases))
            (ROOT / "outputs" / "phase3" / f"validate_{name.split(',')[0].replace(' ', '_')}.json").write_text(json.dumps(rows))
            print(f"{name}: {sweep.summary(rows)}", flush=True)


if __name__ == "__main__":
    main()
