"""Compare stopping distances in the navigator on the 11 and the 30 random layouts."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import eval_sonic_baseline as es  # noqa: E402
import sweep_sonic as sweep  # noqa: E402
import validate_sonic as validate  # noqa: E402

DISTANCES = (0.0, 0.15, 0.2, 0.25, 0.3)


def main():
    out = ROOT / "outputs" / "phase6"
    with ProcessPoolExecutor(12) as pool:
        for distance in DISTANCES:
            setting = (float("inf"), True, False, 1.3, 0.35, distance)
            for label, cases in (("original", list(es.LAYOUTS)), ("random", validate.layouts())):
                rows = list(pool.map(sweep.run, [setting] * len(cases), cases))
                (out / f"stop_{distance}_{label}.json").write_text(json.dumps(rows))
                failed = [r["layout"]["name"] for r in rows if not r["success"]]
                print(f"stop={distance} {label}: {sweep.summary(rows)} failed={failed}", flush=True)


if __name__ == "__main__":
    main()
