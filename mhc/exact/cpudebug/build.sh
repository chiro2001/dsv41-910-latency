#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
: "${ASCEND_HOME_PATH:?Source CANN first}"
export HC=${HC:-/vllm-workspace/vllm-ascend/csrc/moe/hc_pre/op_kernel}
export RMS=${RMS:-$ASCEND_HOME_PATH/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/rms_norm}
mkdir -p .tmp .cache/home
export TMPDIR="$PWD/.tmp" XDG_CACHE_HOME="$PWD/.cache" HOME="$PWD/.cache/home" ASCEND_WORK_PATH="$PWD/.cache"
python3 -B prepare.py
cmake -DCMAKE_CXX_COMPILER=clang++ -S cpudebug -B build/icpu
cmake --build build/icpu -j1 --target "${1:-all}"
