#!/usr/bin/env bash
set -euo pipefail
: "${ASCEND_HOME_PATH:?Source CANN first}"
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
dir=${1:-"$here/build/clock"}
mkdir -p "$dir"
python3 -B "$here/route_clock.py" "$dir/route_clock.asc"
cd "$dir"
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared \
    -I"$ASCEND_HOME_PATH/include" -I"$root/moe" route_clock.asc -o route_clock.so \
    -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
read -r torch npu inc < <(python3 -B - <<'PY'
import importlib.util as u, sysconfig
print(*(u.find_spec(p).submodule_search_locations[0] for p in ('torch', 'torch_npu')), sysconfig.get_paths()['include'])
PY
)
g++ -fPIC -O2 -std=c++20 -shared "$here/route_binding.cpp" -o entry.so \
    -I"$torch/include" -I"$torch/include/torch/csrc/api/include" \
    -I"$ASCEND_HOME_PATH/include" -I"$npu/include" -I"$inc" \
    -L. -l:route_clock.so -L"$npu/lib" -L"$torch/lib" -L"$ASCEND_HOME_PATH/lib64" \
    -ltorch_npu -ltorch -ltorch_cpu -lc10 -lascendcl -Wl,-rpath,'$ORIGIN'
