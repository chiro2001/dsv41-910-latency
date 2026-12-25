#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
: "${ASCEND_HOME_PATH:?Source CANN first}"
mkdir -p .tmp .cache/home
export TMPDIR="$PWD/.tmp" XDG_CACHE_HOME="$PWD/.cache" HOME="$PWD/.cache/home" ASCEND_WORK_PATH="$PWD/.cache"
export ASCEND_SLOG_PRINT_TO_STDOUT=1 LD_LIBRARY_PATH="$ASCEND_HOME_PATH/tools/tikicpulib/lib64:${LD_LIBRARY_PATH:-}"
test -f ../exact/build/basic.h
cmake -DCMAKE_CXX_COMPILER=clang++ -S cpu -B build/cpu
cmake --build build/cpu -j1
cd build/cpu
ulimit -c 0
nice -n 10 ./check
