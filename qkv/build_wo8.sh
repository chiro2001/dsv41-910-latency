#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?source CANN first}"
mkdir -p build .tmp .cache
export TMPDIR=$PWD/.tmp XDG_CACHE_HOME=$PWD/.cache PYTHONPYCACHEPREFIX=$PWD/.cache/pycache
read -r TORCH NPU PYINC < <(python3 -B - <<'PY'
import importlib.util as u,sysconfig
print(*(u.find_spec(p).submodule_search_locations[0] for p in ("torch","torch_npu")),sysconfig.get_paths()['include'])
PY
)
python3 ../probes/w4a8/wogen.py --dest build
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared build/wo8b.asc build/wo8c.asc build/wo8d.asc \
  -o build/libwo8_kernels.so -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
g++ -fPIC -O2 -std=c++20 -shared wo8_binding.cpp -o build/wo8.so \
  -I"$TORCH/include" -I"$TORCH/include/torch/csrc/api/include" \
  -I"$ASCEND_HOME_PATH/include" -I"$NPU/include" -I"$PYINC" \
  -Lbuild -lwo8_kernels -L"$NPU/lib" -L"$TORCH/lib" -L"$ASCEND_HOME_PATH/lib64" \
  -ltorch_npu -ltorch -ltorch_cpu -lc10 -lascendcl -Wl,-rpath,'$ORIGIN'
