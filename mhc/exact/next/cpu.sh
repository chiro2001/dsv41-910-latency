#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
: "${ASCEND_HOME_PATH:?Source CANN first}"
export HC=${HC:-/vllm-workspace/vllm-ascend/csrc/moe/hc_pre/op_kernel}
export RMS=${RMS:-$ASCEND_HOME_PATH/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/rms_norm}
mkdir -p .tmp .cache/home
export TMPDIR="$PWD/.tmp" XDG_CACHE_HOME="$PWD/.cache" HOME="$PWD/.cache/home" ASCEND_WORK_PATH="$PWD/.cache"
export ASCEND_SLOG_PRINT_TO_STDOUT=1 LD_LIBRARY_PATH="$ASCEND_HOME_PATH/tools/tikicpulib/lib64:${LD_LIBRARY_PATH:-}"
test -f build/basic.h || python3 -B prepare.py
cmake -DCMAKE_CXX_COMPILER=clang++ -S next -B build/next
cmake --build build/next -j1
cd build/next
ulimit -c 0
timeout --kill-after=5s 35s nice -n 10 ./mixed
for n in "$@"; do
    case "$n" in 5|6) ;; *) echo 'Expected T=5 or T=6' >&2; exit 1;; esac
    cmake --build . -j1 --target "full$n"
    timeout --kill-after=5s 120s nice -n 10 "./full$n" 145 >"full$n.log" 2>&1 || {
        tail -35 "full$n.log"; exit 1; }
    grep -E '^(check|mixed reference)' "full$n.log"
done
