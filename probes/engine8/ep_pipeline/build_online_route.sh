#!/usr/bin/env bash
set -euo pipefail
: "${ASCEND_HOME_PATH:?Source CANN first}"
here=$(cd "$(dirname "$0")" && pwd)
dir=${1:-"$here/build"}
mkdir -p "$dir"
python3 -B "$here/online_route.py" "$dir/online_route.asc"
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared \
    -I"$ASCEND_HOME_PATH/include" -I"$here/../../../moe" "$dir/online_route.asc" -o "$dir/online_route.so" \
    -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
