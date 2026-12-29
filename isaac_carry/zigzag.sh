#!/usr/bin/env bash
# 24 random layouts x (with, without correction), 8 robots at a time.
# usage: SONIC_CARRY=/path/to/workdir OMNI_KIT_ACCEPT_EULA=YES zigzag.sh OUT_DIR
set -eo pipefail
: "${1:?output folder}"
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$1"; OUT="$(cd "$1" && pwd)"
for b in 0 1 2 3 4 5; do
  [ -f "$OUT/b$b/result.json" ] && continue
  mkdir -p "$OUT/b$b"
  cases=$(python3 -c "
import json
b=$b
print(json.dumps([[(3,5,7,9)[k], 'R%d' % (4*b+k), c] for c in (1,0) for k in range(4)]))")
  CASES="$cases" OUT="$OUT/b$b" MODE=drive BLIND=1 RESIDUAL="$HERE/models/residual_v3_blind.pt" \
    SCRIPT=zigzag_drive.py RUN=carry_drive_run.py "$HERE/run.sh" 8 > "$OUT/b$b/run.log" 2>&1 < /dev/null
  echo "batch $b done"
done
python3 - "$OUT" <<'EOF'
import collections, glob, json, sys
runs = [r for f in sorted(glob.glob(sys.argv[1] + "/b*/result.json")) for r in json.load(open(f))]
json.dump(runs, open(sys.argv[1] + "/all.json", "w"), indent=1)
for corrected in (0, 1):
    for mass in (3, 5, 7, 9):
        v = [r for r in runs if r["case"][0] == mass and r["case"][2] == corrected]
        print("corrected" if corrected else "alone", mass, "kg",
              dict(collections.Counter(r["end"] for r in v)), "contacts", sum(r["contacts"] for r in v))
EOF
