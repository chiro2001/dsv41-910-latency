#!/bin/bash
set -eu
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?source CANN first}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
read -r TORCH NPU PYINC < <(python3 -B - <<'PY'
import importlib.util as u,sysconfig
print(*(u.find_spec(p).submodule_search_locations[0] for p in ("torch","torch_npu")),sysconfig.get_paths()['include'])
PY
)
g++ -fPIC -O2 -std=c++20 -shared nz8_binding.cpp -o nz8_op.tmp \
  -I"$TORCH/include" -I"$TORCH/include/torch/csrc/api/include" \
  -I"$ASCEND_HOME_PATH/include" -I"$NPU/include" -I"$PYINC" \
  -L. -lnz8 -L"$NPU/lib" -L"$TORCH/lib" -L"$ASCEND_HOME_PATH/lib64" \
  -ltorch_npu -ltorch -ltorch_cpu -lc10 -lascendcl -Wl,-rpath,'$ORIGIN'
mv nz8_op.tmp nz8_op.so
