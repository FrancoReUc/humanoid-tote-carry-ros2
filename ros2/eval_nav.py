"""Run Nav2 on the 11 AGV layouts, one after another, and summarize them."""

import csv
import json
import subprocess
import sys

import common
import eval_sonic_baseline as es


def main():
    out = common.ROOT / "outputs" / "phase5"
    names = sys.argv[1:] or [layout.name for layout in es.LAYOUTS]
    results = []
    for name in names:
        (out / f"nav_{name}.csv").unlink(missing_ok=True)
        subprocess.run([str(common.ROOT / "ros2" / "run_nav.sh"), name], capture_output=True, timeout=400)
        log = (out / f"nav_sim_{name}.log").read_text()
        line = [l for l in log.splitlines() if "goal=" in l]
        fields = dict(part.split("=", 1) for part in line[-1].split() if "=" in part) if line else {}
        with (out / f"nav_{name}.csv").open(newline="") as handle:
            errors = [float(r["loc_error"]) for r in csv.DictReader(handle) if r["loc_error"]]
        row = {
            "layout": name,
            "success": fields.get("goal") == "True" and fields.get("fell") == "False" and fields.get("collisions") == "0",
            **{k: fields.get(k) for k in ("time", "x", "goal", "fell", "collisions")},
            "loc_error_mean_m": round(sum(errors) / len(errors), 3) if errors else None,
            "loc_error_max_m": round(max(errors), 3) if errors else None,
        }
        results.append(row)
        print(json.dumps(row), flush=True)
        (out / "nav_eval.json").write_text(json.dumps(results, indent=1))
    print(f"success {sum(r['success'] for r in results)}/{len(results)}")


if __name__ == "__main__":
    main()
