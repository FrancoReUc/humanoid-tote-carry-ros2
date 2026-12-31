#!/usr/bin/env bash
# run_set.sh OUTPUT_DIR SET PROCESSES a|b|none : the 48 cases of one random set, one process each (about 2.2 GB of memory per process)
set -eu
cd "$(dirname "$0")"; source ../scripts/env.sh
export DRAW=$2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; mkdir -p "$1"; export RUN_DIR=$(cd "$1" && pwd)
net=""; [ "$4" = none ] || net=data/network_$4.npz; export net
seq 0 47 | xargs -P "$3" -I{} sh -c 'timeout 600 python chain.py {} $net > "$RUN_DIR/{}.log" 2> "$RUN_DIR/{}.err" || true'
echo "finished well: $(grep -h '^RES' "$RUN_DIR"/*.log | grep -c ' ok ') of 48"
