#!/usr/bin/env bash
set -euo pipefail
: "${ASCEND_HOME_PATH:?Source the CANN environment}"
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
dir=${1:-"$here/build"}
mkdir -p "$dir"
python3 -B "$here/emit.py" "$dir" --plan "${2:-split}"
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared \
    -I"$root/moe" -I"$ASCEND_HOME_PATH/include" \
    "$dir"/ep8_{dispatch,stream,activate}.asc "$root/probes/w4a8/ep8end.asc" \
    -o "$dir/libep8_cross.so" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
sha256sum "$dir/libep8_cross.so"
