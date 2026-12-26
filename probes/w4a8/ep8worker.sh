#!/usr/bin/env bash
set -eo pipefail
umask 077
cd "$(dirname "$0")/../.."
source env/base.sh
source moe/vendor.sh
export PYTHONPATH=$PWD:$PWD/runner:${PYTHONPATH:-}
export ASCEND_RT_VISIBLE_DEVICES=${DIE:-0} OMP_NUM_THREADS=1 TASK_QUEUE_ENABLE=1
cd probes/w4a8
out=$(mktemp -d "$PWD/repro.XXXXXX")
echo "Output $out"
python3 -c 'import sys; sys.exit(0 if __debug__ else "Enable Python assertions")'
case "${LX_KERNEL_CORES:-24}" in
    24) bash ep8build.sh; bash nz8worker.sh ep8 ;;
    20) bash ep8build.sh 20; bash nz8worker.sh ep20 ;;
    *) echo 'Choose LX_KERNEL_CORES=20 or 24 for this screen' >&2; exit 2 ;;
esac
run() {
    local name=$1
    shift
    python3 "$@" >"$out/$name.log" 2>&1 || { tail -25 "$out/$name.log";exit 1; }
    grep '^{' "$out/$name.log" >"$out/$name.jsonl"
    echo "Completed $name"
}
run ep8tune6 ep8screen.py 20 32 8916 3 384
run ep8tune5 ep8screen.py 18 32 8174 5 128
export EP_BUSY=1
probe() {
    local name=$1
    shift
    run "$name" check_epworker.py "$@"
    echo "$name" >>"$out/ep8checks.txt"
    grep -E '^check |^native and worker eager|^checked ' "$out/$name.log" >>"$out/ep8checks.txt"
}
probe epworker5492 40 96 5492 1 384
probe epworker2285 40 96 2285 7 384
probe epdraft4186 3 96 4186 5 128
probe epdraft5179 3 96 5179 0 128
python3 verify_ep8worker.py "$out"
