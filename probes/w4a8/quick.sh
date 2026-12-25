#!/bin/bash
# Use an isolated copy of the project and an idle, authorized A3.
# Single DIE by default. For two allocated DIEs, pass PAIR_DIES=0,1.
set -eo pipefail
umask 077
ulimit -c 0
dir=$(realpath "$(dirname "$0")")
cd "$dir/../.."
source env/base.sh
source moe/vendor.sh
export PYTHONPATH=$PWD:${PYTHONPATH:-} ASCEND_RT_VISIBLE_DEVICES=${DIE:-0} OMP_NUM_THREADS=1
export TASK_QUEUE_ENABLE=0
for lib in qkv/build/qkv910.so moe/a3build/liblx_a3_moe.so mhc/exact/build/{stages.h,mhc910_fast.so}; do
    if ! test -f "$lib"; then echo "Missing $lib, run bash runner/build_910.sh in the project first"; exit 1; fi
done
cd "$dir"
out=$(mktemp -d "$dir/fast.XXXXXX")
echo "Logs under $out"
measure() {
    local name=$1
    shift
    "$@" >"$out/$name.log" 2>&1 || { tail -30 "$out/$name.log";return 1; }
    grep '^{' "$out/$name.log" >"$out/$name.jsonl"
}
python3 prepare.py
python3 tpbuild.py
bash tpbuild/a3_stream_build.sh
bash tpbuild/a3_build.sh --candidate
bash mix_build.sh
bash wobuild.sh
bash gate_build.sh
bash join_build.sh
measure best1 python3 faststack.py --tp --live --samples 128 --seed 831 --modes base both direct tail join jpace cache_jpace --profile "$out/besttrace"
python3 extract_timeline.py "$out/besttrace" > "$out/bestkernels.csv"
measure best2 python3 faststack.py --tp --live --samples 128 --seed 2479 --modes base both direct tail join jpace cache_jpace
measure tilelive python3 faststack.py --tp --live --samples 128 --seed 2479 --modes base cache_direct cache_interleave cache_jpace cache_jpace@128x640 cache_jpace@128x512 cache_jpace@320x512 cache_jpace@320x1024
if [[ -n ${PAIR_DIES:-} ]]; then
    for name in pairproof pairlive; do
        if [[ $name == pairproof ]]; then seed=831; else seed=2479; fi
        ASCEND_RT_VISIBLE_DEVICES="$PAIR_DIES" measure "$name" timeout -k 15s 180s torchrun \
            --rdzv-endpoint=127.0.0.1:0 --rdzv-backend=c10d --nnodes=1 --nproc-per-node=2 \
            faststack.py --tp --live --pair --samples 96 --seed "$seed" --modes base both direct cache_direct cache_interleave
    done
    for name in pairtile pairtile2; do
        if [[ $name == pairtile2 ]]; then seed=831; else seed=2479; fi
        ASCEND_RT_VISIBLE_DEVICES="$PAIR_DIES" measure "$name" timeout -k 15s 180s torchrun \
            --rdzv-endpoint=127.0.0.1:0 --rdzv-backend=c10d --nnodes=1 --nproc-per-node=2 \
            faststack.py --tp --live --pair --samples 96 --seed "$seed" --modes base cache_direct cache_interleave cache_direct@320x512 cache_interleave@320x512
    done
fi
if [[ ${DETAIL:-0} == 1 ]]; then
    measure woeval python3 wo8.py
    measure gatev python3 gate8.py
    measure tpbench python3 tprun.py 3209 48 vllm
    measure fasttp python3 faststack.py --tp --samples 96
    bash build/a3_build.sh --candidate
    bash build/a3_stream_build.sh
    measure fastep python3 faststack.py --samples 96
fi
(cd "$out"; PYTHONPATH="$dir:$PYTHONPATH" python3 - <<'PY'
from pathlib import Path
from verifyfast import paired
paired(['best1','best2'])
paired(['tilelive'])
if Path('pairlive.jsonl').exists():
    paired(['pairproof','pairlive'])
    paired(['pairtile','pairtile2'])
PY
)
