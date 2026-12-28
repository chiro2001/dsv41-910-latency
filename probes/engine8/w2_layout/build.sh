#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?source the CANN environment first}"
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared \
    -I"$ASCEND_HOME_PATH/include" w2.asc -o w2_layout.so \
    -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
