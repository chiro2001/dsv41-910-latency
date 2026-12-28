#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?Source CANN first}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
read -r torch npu pyinc < <(python3 -B - <<'PY'
import importlib.util as u, sysconfig
print(*(u.find_spec(p).submodule_search_locations[0] for p in ("torch", "torch_npu")), sysconfig.get_paths()['include'])
PY
)
mkdir -p build
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared wkv.asc \
    -o build/libwkv.so -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
g++ -fPIC -O2 -std=c++20 -shared entry.cpp -o build/entry.so \
    -I"$torch/include" -I"$torch/include/torch/csrc/api/include" \
    -I"$ASCEND_HOME_PATH/include" -I"$npu/include" -I"$pyinc" \
    -Lbuild -lwkv -L"$npu/lib" -L"$torch/lib" -L"$ASCEND_HOME_PATH/lib64" \
    -ltorch_npu -ltorch -ltorch_cpu -lc10 -lascendcl -Wl,-rpath,'$ORIGIN'
