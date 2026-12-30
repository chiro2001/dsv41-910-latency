#!/usr/bin/env bash
set -euo pipefail
: "${ASCEND_HOME_PATH:?Source CANN first}"
here=$(cd "$(dirname "$0")" && pwd)
dir=${1:-"$here/build"}
mkdir -p "$dir"
compile() {
    local name=$1
    shift
    bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared "$@" \
        -I"$ASCEND_HOME_PATH/include" "$here/online.asc" -o "$dir/$name.so" \
        -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
}
compile online &
a=$!
compile online_ticks -DEP_TRACE &
b=$!
rc=0
wait "$a" || rc=1
wait "$b" || rc=1
exit "$rc"
