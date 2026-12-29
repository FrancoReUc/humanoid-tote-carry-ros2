"""Final check of the chosen stopping distance on layouts not used to choose it."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import sweep_sonic as sweep  # noqa: E402
import validate_sonic as validate  # noqa: E402


def main():
    cases = [replace(l, name=f"fresh_{seed}_{i:02d}")
             for seed in (11, 23) for i, l in enumerate(validate.layouts(30, seed))]
    with ProcessPoolExecutor(12) as pool:
        for distance in (0.0, 0.3):
            setting = (float("inf"), True, False, 1.3, 0.35, distance)
            rows = list(pool.map(sweep.run, [setting] * len(cases), cases))
            (ROOT / "outputs" / "phase6" / f"fresh_{distance}.json").write_text(json.dumps(rows))
            print(f"stop={distance}: {sweep.summary(rows)}", flush=True)


if __name__ == "__main__":
    main()
