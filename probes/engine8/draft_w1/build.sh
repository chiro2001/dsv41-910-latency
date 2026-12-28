#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?Source CANN first}"
for op in nz packed; do
    bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared "$op.asc" -o "$op.tmp" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
    mv "$op.tmp" "$op.so"
done
sha256sum nz.so packed.so
