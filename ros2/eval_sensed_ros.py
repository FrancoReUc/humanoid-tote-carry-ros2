"""Run the sensed navigator (LiDAR, map, AMCL) on layout sets, one run at a time.

Sets: base (the 11 layouts) or seedN (30 random layouts with seed N).
"""

import csv
import json
import os
import subprocess
import sys

import common


def names(layout_set):
    if layout_set == "base":
        import eval_sonic_baseline as es
        return [layout.name for layout in es.LAYOUTS]
    return [f"random_{layout_set.removeprefix('seed')}_{i}" for i in range(30)]


def main():
    out = common.ROOT / "outputs" / "phase7"
    suffix = "".join(f"_{name}" for name in ("camera", "fleet") if os.environ.get(name.upper()) == "true")
    suffix += "_rl" if os.environ.get("RL") else ""
    for layout_set in sys.argv[1:] or ["base"]:
        results = []
        for name in names(layout_set):
            (out / f"sensed_{name}.csv").unlink(missing_ok=True)
            (out / f"sim_{name}.log").unlink(missing_ok=True)
            subprocess.run([str(common.ROOT / "ros2" / "run_sensed.sh"), name], capture_output=True, timeout=300)
            log = (out / f"sim_{name}.log").read_text()
            line = [l for l in log.splitlines() if "goal=" in l]
            fields = dict(part.split("=", 1) for part in line[-1].split() if "=" in part) if line else {}
            errors = []
            if (out / f"sensed_{name}.csv").exists():
                with (out / f"sensed_{name}.csv").open(newline="") as handle:
                    errors = [float(r["loc_error"]) for r in csv.DictReader(handle) if r["loc_error"]]
            row = {
                "layout": name,
                "success": fields.get("goal") == "True" and fields.get("fell") == "False"
                and fields.get("collisions") == "0",
                **{k: fields.get(k) for k in ("time", "x", "goal", "fell", "collisions")},
                "loc_error_mean_m": round(sum(errors) / len(errors), 3) if errors else None,
                "loc_error_max_m": round(max(errors), 3) if errors else None,
            }
            results.append(row)
            print(json.dumps(row), flush=True)
            (out / f"ros_{layout_set}{suffix}.json").write_text(json.dumps(results, indent=1))
        print(f"{layout_set}: success {sum(r['success'] for r in results)}/{len(results)}", flush=True)


if __name__ == "__main__":
    main()
