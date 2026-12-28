#!/usr/bin/env bash
set -euo pipefail
: "${ASCEND_HOME_PATH:?source the CANN environment first}"
: "${ASCEND_RT_VISIBLE_DEVICES:?select a free 910C device first}"
cd "$(dirname "$0")"
build=$(mktemp -d)
trap 'rm -f "$build/w1.so"; rmdir "$build"' EXIT
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 \
  -I"$ASCEND_HOME_PATH/include" w1.asc -o "$build/w1.so" -shared \
  -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
OMP_NUM_THREADS=1 TASK_QUEUE_ENABLE=0 python3 -B check.py "$build/w1.so"
