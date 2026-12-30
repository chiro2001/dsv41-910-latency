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
if [[ ${2:-} == ladder ]]; then
    python3 -B "$here/ladder.py" "$out"
    pids=()
    for i in 1 2 4 8; do compile "$i" "ladder$i" & pids+=("$!"); done
    rc=0
    for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
    exit "$rc"
fi
if [[ ${2:-} == split ]]; then
    python3 -B -c 'import sys;sys.path.insert(0,sys.argv[1]);import column_split;print(column_split.source(),end="")' "$here" >"$out/column8.asc"
    compile 8 split8
    exit
fi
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
