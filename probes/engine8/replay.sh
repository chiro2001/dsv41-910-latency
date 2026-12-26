#!/bin/bash
# vLLM with eight-way shards. Only the selected one or two local DIEs participate.
set -eo pipefail
umask 077
ulimit -c 0
here=$(realpath "$(dirname "$0")")
cd "$here/../.."
source env/base.sh
source moe/vendor.sh
export PYTHONPATH="$here:$PWD/runner:$PWD/deploy/ascend:$PWD:${PYTHONPATH:-}"
export ASCEND_RT_VISIBLE_DEVICES=${DIES:?set DIES to one or two devices}
IFS=, read -ra units <<<"$DIES"
n=${#units[@]}
[[ $n -ge 1 && $n -le 2 ]] || exit 2
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_V2_MODEL_RUNNER=1 VLLM_DISABLE_COMPILE_CACHE=1
export VLLM_CACHE_ROOT=$PWD/cache/vllm PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 TASK_QUEUE_ENABLE=1 HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=256
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
python3 -c 'import sys; sys.exit(0 if __debug__ else "Enable Python assertions")'
out=$(mktemp -d "$here/test.XXXXXX")
echo "Output $out"
extra=()
if [[ ${TRACE_RANK0:-0} == 1 ]]; then
    extra+=(--profdir "$out/profile")
fi
if [[ ${TRACE_LONG:-0} == 1 ]]; then
    extra+=(--profdir-long "$out/profile_long")
fi
timeout -k 15 640 python3 "$here/run.py" "$n" "$@" "${extra[@]}" >"$out/log" 2>&1 || { tail -40 "$out/log"; exit 1; }
sed -n 's/^SHARD_RESULT //p' "$out/log" >"$out/data.jsonl"
grep -E 'SHARD8 (step|events)' "$out/log"
if [[ ${TRACE_RANK0:-0} == 1 ]]; then
    python3 "$here/export.py" "$out/profile" "$out/kernels.csv"
fi
if [[ ${TRACE_LONG:-0} == 1 ]]; then
    python3 "$here/export.py" "$out/profile_long" "$out/kernels_long.csv"
fi
