#!/usr/bin/env bash
set -euo pipefail
: "${ASCEND_HOME_PATH:?Source the CANN environment first}"
here=$(cd "$(dirname "$0")" && pwd)
dir=${1:-"$here/build"}
mkdir -p "$dir"
compile() {
    local src=$1 dst=$2
    shift 2
    bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared "$@" \
        -I"$ASCEND_HOME_PATH/include" -I"$here/../comm8_fanout" "$here/$src.asc" -o "$dir/$dst.so" \
        -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
}
compile scatter scatter &
a=$!
compile scatter scatter_sparse -DEP_SKIP_EMPTY &
s=$!
compile scatter scatter_ticks -DEP_TRACE &
b=$!
rc=0
wait "$a" || rc=1
wait "$b" || rc=1
wait "$s" || rc=1
exit "$rc"
