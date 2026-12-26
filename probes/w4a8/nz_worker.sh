#!/usr/bin/env bash
set -eo pipefail
umask 077
cd "$(dirname "$0")/../.."
source env/base.sh
source moe/vendor.sh
export PYTHONPATH=$PWD:${PYTHONPATH:-}
export ASCEND_RT_VISIBLE_DEVICES=${DIE:-0} OMP_NUM_THREADS=1
cd probes/w4a8
out=$(mktemp -d "$PWD/repro.XXXXXX")
echo "Output $out"
python3 -c 'import sys; sys.exit(0 if __debug__ else "Enable Python assertions")'
bash nz8build.sh
bash nz8worker.sh
bash nz5build.sh
bash nz8worker.sh draft
run() {
    local name=$1
    shift
    python3 "$@" >"$out/$name.log" 2>&1 || { tail -25 "$out/$name.log";exit 1; }
    echo "Completed $name"
}
TASK_QUEUE_ENABLE=0 run nz8 nz8.py
grep '^nz8 checked' "$out/nz8.log" >"$out/nz8checks.txt"
export TASK_QUEUE_ENABLE=1
run nz8screenup nz8screen.py up
run nz8screendown nz8screen.py down 2
run nz8screenconfirm nz8screen.py confirm 2 9 3
for part in up down confirm; do
    grep '^{"k":' "$out/nz8screen$part.log" >"$out/nz8screen$part.jsonl"
done
for seed in 1784 3657; do
    run nzworker$seed check_nzworker.py 40 96 "$seed"
    grep '^{"path":' "$out/nzworker$seed.log" >"$out/nzworker$seed.jsonl"
    grep -E '^prepared 40 |^native and worker eager|^checked ' "$out/nzworker$seed.log" >>"$out/nz8checks.txt"
done
for seed in 1294 6531; do
    run nz5worker$seed check_nzworker.py 3 96 "$seed" 128
    grep '^{"path":' "$out/nz5worker$seed.log" >"$out/nz5worker$seed.jsonl"
    grep -E '^prepared 3 |^native and worker eager|^checked ' "$out/nz5worker$seed.log" >>"$out/nz5checks.txt"
done
python3 verify_nz8.py "$out"
