#!/usr/bin/env bash
set -euo pipefail
: "${ASCEND_HOME_PATH:?Source CANN first}"
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-"$here/build/branch"}
python3 -B "$here/../../../mhc/exact/prepare.py"
python3 -B "$here/branch_clock.py" "$out"
read -r torch npu inc < <(python3 -B - <<'PY'
import importlib.util as u, sysconfig
print(*(u.find_spec(p).submodule_search_locations[0] for p in ('torch', 'torch_npu')), sysconfig.get_paths()['include'])
PY
)
build() {
    local name=$1
    local root
    root=$(cd "$here/../../.." && pwd)
    local extra=()
    if [[ $name == gate ]]; then
        extra+=(-I"$root/mhc/exact/build" -I"$root/mhc/exact" -I"${HC:?}")
    fi
    bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared \
        "${extra[@]}" \
        -DLX_FAST8_GRAPH -DLX_FAST8_GROUPED -I"$here" -I"$here/../direct_sum" -I"$here/../fast8/join" -I"$root/moe" \
        -I"$ASCEND_HOME_PATH/include" "$out/$name.asc" -o "$out/$name.so" \
        -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
    g++ -fPIC -O2 -std=c++20 -shared "$out/$name.cpp" -o "$out/${name}_op.so" \
        -I"$torch/include" -I"$torch/include/torch/csrc/api/include" -I"$ASCEND_HOME_PATH/include" \
        -I"$npu/include" -I"$inc" -L"$out" -l:"$name.so" -L"$npu/lib" -L"$torch/lib" \
        -L"$ASCEND_HOME_PATH/lib64" -ltorch_npu -ltorch -ltorch_cpu -lc10 -lascendcl -Wl,-rpath,'$ORIGIN'
}
pids=()
for name in gate upper lower route merge join; do
    build "$name" &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}";do wait "$pid" || rc=1; done
exit "$rc"
cp "$here/branch_hook.py" "$here/edge_hook.py" "$out/"
