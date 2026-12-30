#!/usr/bin/env bash
set -euo pipefail
: "${ASCEND_HOME_PATH:?Source CANN first}"
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-"$here/build/column"}
python3 -B "$here/column_gen.py" "$out"
compile() {
    local peers=$1 name=$2
    shift 2
    bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared \
        -DLX_FAST8_GRAPH -DLX_FAST8_GROUPED -I"$here" -I"$here/../direct_sum" \
        -I"$ASCEND_HOME_PATH/include" "$out/column$peers.asc" "$@" -o "$out/$name.so" \
        -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
}
pids=()
for i in 1 2 8;do
    compile "$i" "col$i" &
    pids+=("$!")
    compile "$i" "trace$i" -DEP_TRACE &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1;done
exit "$rc"
