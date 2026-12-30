#!/usr/bin/env bash
set -euo pipefail
: "${ASCEND_HOME_PATH:?Source CANN first}"
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
dir=${1:-"$here/build/migrate"}
python3 -B "$here/online_engine.py" "$dir"
cd "$dir"
pids=()
for name in run plan exchange; do
    flags=()
    if [[ $name == exchange && ${EP_RETURN_CLOCK:-0} == 1 ]]; then
        flags+=(-DEP_TRACE)
    fi
    if [[ $name == exchange && ${EP_SKIP_EMPTY:-0} == 1 ]]; then
        [[ ${EP_RETURN_CLOCK:-0} == 0 ]] || { echo "Empty frames lack return-clock marks" >&2; exit 2; }
        flags+=(-DEP_SKIP_EMPTY)
    fi
    bisheng "${flags[@]}" -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared \
        -I"$ASCEND_HOME_PATH/include" -I"$root/moe" -I"$here" -I"$here/../comm8_fanout" \
        "$name.asc" -o "ep_$name.so" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}";do wait "$pid" || rc=1;done
((rc==0)) || exit 1
read -r torch npu inc < <(python3 -B - <<'PY'
import importlib.util as u, sysconfig
print(*(u.find_spec(p).submodule_search_locations[0] for p in ('torch', 'torch_npu')), sysconfig.get_paths()['include'])
PY
)
g++ -fPIC -O2 -std=c++20 -shared "$here/migration.cpp" -o entry.so \
    -I"$torch/include" -I"$torch/include/torch/csrc/api/include" \
    -I"$ASCEND_HOME_PATH/include" -I"$npu/include" -I"$inc" \
    -L. -l:ep_plan.so -l:ep_run.so -l:ep_exchange.so -L"$npu/lib" -L"$torch/lib" -L"$ASCEND_HOME_PATH/lib64" \
    -ltorch_npu -ltorch -ltorch_cpu -lc10 -lascendcl -Wl,-rpath,'$ORIGIN'
