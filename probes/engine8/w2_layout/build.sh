#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?source the CANN environment first}"
for src in w2 prefetch; do
    out=w2_layout
    if [[ $src == prefetch ]]; then out=w2_prefetch; fi
    bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared \
        -I"$ASCEND_HOME_PATH/include" "$src.asc" -o "$out.so" \
        -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
done
