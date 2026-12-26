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
TASK_QUEUE_ENABLE=0 python3 ../../runner/w2pad910.py "$out/padchecks.jsonl"
for step in nzcheck check_pad; do
    queue=0
    if [[ $step == check_pad ]]; then queue=1; fi
    TASK_QUEUE_ENABLE=$queue python3 "$step.py" >"$out/$step.log" 2>&1 || {
        tail -25 "$out/$step.log";exit 1
    }
    grep '^{"t":' "$out/$step.log" >> "$out/padchecks.jsonl"
done
python3 verify_pad.py "$out"
