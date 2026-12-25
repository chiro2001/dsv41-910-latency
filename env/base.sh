#!/usr/bin/env bash
# Source the CANN runtime first, then this file in bash.
DSV41_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [[ -n "${DSV41_PYTHON_ROOT:-}" ]]; then
    export PATH="$DSV41_PYTHON_ROOT/bin:$PATH"
    export LD_LIBRARY_PATH="$DSV41_PYTHON_ROOT/lib:${LD_LIBRARY_PATH:-}"
fi
export TMPDIR="$DSV41_ROOT/tmp"
export XDG_CACHE_HOME="$DSV41_ROOT/cache"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export HF_HOME="$XDG_CACHE_HOME/hf"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TASK_QUEUE_ENABLE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_ASCEND_DIR=${VLLM_ASCEND_DIR:-/vllm-workspace/vllm-ascend/vllm_ascend}
export HC=${HC:-$(dirname "$VLLM_ASCEND_DIR")/csrc/moe/hc_pre/op_kernel}
