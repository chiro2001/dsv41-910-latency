#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?Source the CANN environment first}"
mkdir -p build
read -r torch_root npu_root py_inc abi < <(python3 -B - <<'PY'
import importlib.util
import sysconfig
import torch
print(*(importlib.util.find_spec(p).submodule_search_locations[0] for p in ("torch", "torch_npu")),
      sysconfig.get_paths()["include"], int(torch._C._GLIBCXX_USE_CXX11_ABI))
PY
)
bisheng -x asc --npu-arch=dav-2201 -O3 -std=c++17 -shared -fPIC probe.asc \
    -I"$ASCEND_HOME_PATH/include" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime \
    -o build/libtop6.so
g++ -std=c++20 -fPIC -shared -O2 -D_GLIBCXX_USE_CXX11_ABI="$abi" entry.cpp \
    -I"$torch_root/include" -I"$torch_root/include/torch/csrc/api/include" \
    -I"$ASCEND_HOME_PATH/include" -I"$npu_root/include" -I"$py_inc" \
    -Lbuild -ltop6 -L"$npu_root/lib" -L"$torch_root/lib" -L"$ASCEND_HOME_PATH/lib64" \
    -ltorch_npu -ltorch -ltorch_cpu -lc10 -lascendcl -Wl,-rpath,'$ORIGIN' -o build/entry.so
