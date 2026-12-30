#!/usr/bin/env bash
set -euo pipefail
: "${ASCEND_HOME_PATH:?Source CANN first}"
here=$(cd "$(dirname "$0")" && pwd)
dir=${1:-"$here/build"}
mkdir -p "$dir"
python3 -B "$here/headroom.py" "$dir/headroom.asc"
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared \
    -I"$ASCEND_HOME_PATH/include" -I"$here/../../../moe" "$dir/headroom.asc" -o "$dir/headroom.so" \
    -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
