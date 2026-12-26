#!/usr/bin/env bash
set -eo pipefail
umask 077
cd "$(dirname "$0")/../.."
source env/base.sh
source moe/vendor.sh
export PYTHONPATH=$PWD/runner:$PWD:${PYTHONPATH:-}
export ASCEND_RT_VISIBLE_DEVICES=${DIE:-0} OMP_NUM_THREADS=1
bash mhc/build.sh
bash qkv/build_wo8.sh
cd probes/w4a8
out=$(mktemp -d "$PWD/repro.XXXXXX")
echo "Output $out"
for proj in oalayout oblayout; do
    TASK_QUEUE_ENABLE=0 python3 "$proj.py" > "$out/$proj.log" 2>&1
    grep '^{' "$out/$proj.log" >> "$out/wolayout.jsonl"
done
TASK_QUEUE_ENABLE=1 python3 ../../qkv/check_wo8.py > "$out/woworker.log" 2>&1
grep '^{' "$out/woworker.log" > "$out/woworker.jsonl"
python3 verify_wo_worker.py "$out"
