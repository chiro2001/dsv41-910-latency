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
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared -DLX_PAGED \
    ../probes/w4a8/shortkv.asc -o build/libpaged.tmp -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
mv build/libpaged.tmp build/libpaged.so
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared -DLX_PREFIX \
    ../probes/w4a8/shortkv.asc -o build/libprefix.tmp -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
mv build/libprefix.tmp build/libprefix.so
g++ -fPIC -O2 -std=c++20 -shared paged_binding.cpp -o build/paged.tmp \
  -I"$TORCH/include" -I"$TORCH/include/torch/csrc/api/include" \
  -I"$ASCEND_HOME_PATH/include" -I"$NPU/include" -I"$PYINC" \
  -Lbuild -lpaged -lprefix -L"$NPU/lib" -L"$TORCH/lib" -L"$ASCEND_HOME_PATH/lib64" \
  -ltorch_npu -ltorch -ltorch_cpu -lc10 -lascendcl -Wl,-rpath,'$ORIGIN'
mv build/paged.tmp build/paged.so
