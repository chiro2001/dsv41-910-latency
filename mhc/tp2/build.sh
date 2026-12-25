#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?Source CANN first}"
mkdir -p build .tmp .cache
export TMPDIR=$PWD/.tmp XDG_CACHE_HOME=$PWD/.cache PYTHONPYCACHEPREFIX=$PWD/.cache/pycache
HC=${HC:-/vllm-workspace/vllm-ascend/csrc/moe/hc_pre/op_kernel}
python3 -B prepare.py
read -r TORCH NPU PYINC < <(python3 -B - <<'PY'
import importlib.util as u,sysconfig
print(*(u.find_spec(p).submodule_search_locations[0] for p in ("torch","torch_npu")),sysconfig.get_paths()['include'])
PY
)
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared -Ibuild -I../exact/fast -I../exact -I"$HC" kernel.asc \
  -o build/libmhc910_tp2_kernel.so -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
g++ -shared -fPIC -O2 -std=c++20 build/binding.cpp -o build/mhc910_tp2.so \
  -I"$TORCH/include" -I"$TORCH/include/torch/csrc/api/include" \
  -I"$ASCEND_HOME_PATH/include" -I"$NPU/include" -I"$PYINC" \
  -Lbuild -lmhc910_tp2_kernel -L"$NPU/lib" -L"$TORCH/lib" -L"$ASCEND_HOME_PATH/lib64" \
  -ltorch_npu -ltorch -ltorch_cpu -lc10 -lascendcl -Wl,-rpath,'$ORIGIN'
