#!/usr/bin/env bash
set -euo pipefail
: "${ASCEND_HOME_PATH:?Source the CANN environment first}"
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
dir=${1:-"$here/build"}
mkdir -p "$dir"
compile() {
    local suffix=$1
    shift
    python3 -B "$here/generate.py" "$dir/$suffix.asc" --grid "${GRID:-20}" "$@"
    bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared \
        -I"$ASCEND_HOME_PATH/include" -I"$root/moe" "$dir/$suffix.asc" -o "$dir/$suffix.so" \
        -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
}
compile waves &
a=$!
compile ticks --ticks &
b=$!
rc=0
wait "$a" || rc=1
wait "$b" || rc=1
exit "$rc"
