#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?Source CANN first}"
for op in routed shared; do
    bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared "$op.asc" \
        -o "$op.tmp" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
    nm -D "$op.tmp" | grep " T t5_${op}_launch$"
    mv "$op.tmp" "$op.so"
done
sha256sum routed.so shared.so
