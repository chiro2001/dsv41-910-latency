#!/usr/bin/env bash
set -euo pipefail
: "${ASCEND_HOME_PATH:?Source CANN first}"
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
out=${1:-"$here/build"}
mkdir -p "$out"
cp "$here"/{rfhost.cpp,compile.sh} "$out"
cd "$out"
pids=()
for op in up top act; do
    bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -I"$root/moe" \
        -I"$ASCEND_HOME_PATH/include" "$here/$op.asc" -o "${op}_reg.so" -shared \
        -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
((rc == 0)) || exit 1
bash -e compile.sh
sha256sum *_reg.so rfhost.so
