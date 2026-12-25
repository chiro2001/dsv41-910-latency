#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
: "${ASCEND_HOME_PATH:?Source CANN first}"
mkdir -p build/next .tmp .cache
export TMPDIR=$PWD/.tmp XDG_CACHE_HOME=$PWD/.cache PYTHONPYCACHEPREFIX=$PWD/.cache/pycache
HC=${HC:-/vllm-workspace/vllm-ascend/csrc/moe/hc_pre/op_kernel}
test -f build/basic.h || python3 -B prepare.py
read -r TORCH NPU PYINC < <(python3 -B - <<'PY'
import importlib.util as u,sysconfig
print(*(u.find_spec(p).submodule_search_locations[0] for p in ("torch","torch_npu")),sysconfig.get_paths()['include'])
PY
)
sed 's/mhc910_exact/mhc910_pair/g' binding.cpp >build/next/pair_binding.cpp
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared -Ibuild -I. -I"$HC" next/paired_static.asc \
  -o build/next/libmhc910_pair_kernel.so -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
g++ -shared -fPIC -O2 -std=c++20 build/next/pair_binding.cpp -o build/next/mhc910_pair.so \
  -I"$TORCH/include" -I"$TORCH/include/torch/csrc/api/include" \
  -I"$ASCEND_HOME_PATH/include" -I"$NPU/include" -I"$PYINC" \
  -Lbuild/next -lmhc910_pair_kernel -L"$NPU/lib" -L"$TORCH/lib" -L"$ASCEND_HOME_PATH/lib64" \
  -ltorch_npu -ltorch -ltorch_cpu -lc10 -lascendcl -Wl,-rpath,'$ORIGIN'
