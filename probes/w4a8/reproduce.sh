#!/bin/bash
# Run inside an isolated copy e.g. PROJ/probes/w4a8_NAME on the authorized A3.
# Requires the project's prebuilt qkv and mhc.exact.fast binaries and headers.
set -eo pipefail
dir=$(realpath "$(dirname "$0")")
cd "$dir/../.."
source env/base.sh
source moe/vendor.sh
export PYTHONPATH=$PWD:${PYTHONPATH:-} ASCEND_RT_VISIBLE_DEVICES=${DIES:-0} OMP_NUM_THREADS=1
cd "$dir"
umask 077
ulimit -c 0
out=$(mktemp -d "$dir/repro.XXXXXX")
echo "Logs under $out"
measure() {
    local name=$1
    shift
    "$@" >"$out/$name.log" 2>&1 || { tail -20 "$out/$name.log";return 1; }
    grep '^{' "$out/$name.log" >"$out/$name.jsonl"
}
# routes.npz is part of the archive. To recapture it, first run capture.sh
# in a fresh directory, then python3 extract.py. No access to real weights needed.
measure balance python3 balance.py
python3 prepare.py
bash build/a3_build.sh --candidate
bash build/a3_stream_build.sh
bash half.sh
bash inline_build.sh
bash mix_build.sh
measure sweep1 python3 bench.py --layers 12 --samples 17 --cases 48:4:4 48:5:5 48:7:7 48:8:8 48:9:9 48:10:10 16:1:1 16:2:2 16:4:3 --methods vllm 256,512 192,256 128,256 384,512 768,1024 64,256 192,640 256,640 768,512 384,1024
measure rank python3 replay.py --policy r0 r25 r50 r100 ideal --methods 256,512_r 128,256_r 128,256_st8 128,256_ot8 128,256_ot1 128,256_st1
measure half python3 replay.py --half --full --policy pair pairfixed --methods 256,512_r 128,256_r 256,512_st8 256,512_ot8 --samples 128 --banks 6
export TASK_QUEUE_ENABLE=0
measure mixcheck python3 mix.py 51 40 1873
measure chain2 python3 chain.py 40 41 8073
measure inside python3 replay.py --banks 4 --seed 2652 --samples 96 --policy r0 r25 r50 --methods 128,256_r mix_r 128,256_st8 mix_st8 128,256_ot8 mix_ot8
measure stack8 python3 stack.py 8 0 96 831
measure stack1 python3 stack.py 1 0 96 831
measure stackpair python3 stack.py 8 1 96 831
measure layout8 python3 stack.py 8 0 96 831 1
measure confirm python3 stack.py 8 0 128 2479 2
