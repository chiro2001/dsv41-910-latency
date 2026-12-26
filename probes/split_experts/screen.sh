#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
ep=$1
grid=$2
seed=$3
for side in up down; do
    log=scan_${ep}_${grid}_${seed}_${side}.log
    timeout -k 10 180 python3 probe.py --routes "${TRACE_INPUTS:?}" --ep "$ep" --grid "$grid" \
        --seed "$seed" --count 24 --layers 12 --lengths 128 --screen "$side" --part target > "$log" 2>&1 || { tail -20 "$log" |cut -c1-189;exit 1; }
    python3 -c 'import json,sys; print(sys.argv[1], sorted((r["mean"],r["config"][0]) for r in map(json.loads,(l for l in open(sys.argv[1]) if l.startswith("{"))) if r["config"])[:3])' "$log"
done
