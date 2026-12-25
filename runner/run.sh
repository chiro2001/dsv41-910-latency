#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
source env/base.sh
export ASCEND_RT_VISIBLE_DEVICES=${DIES:-0}
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV HCCL_BUFFSIZE=256
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_CACHE_ROOT=$PWD/cache/vllm
export VLLM_DISABLE_COMPILE_CACHE=${VLLM_DISABLE_COMPILE_CACHE:-1}
export PYTHONPATH=$PWD/runner:$PWD:$PYTHONPATH
exec python3 runner/serve_bench.py "$@"
