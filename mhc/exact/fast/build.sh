#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
: "${ASCEND_HOME_PATH:?Source CANN first}"
mkdir -p build .tmp .cache
export TMPDIR=$PWD/.tmp XDG_CACHE_HOME=$PWD/.cache PYTHONPYCACHEPREFIX=$PWD/.cache/pycache
HC=${HC:-/vllm-workspace/vllm-ascend/csrc/moe/hc_pre/op_kernel}
if [ ! -e build/binding.o ] || [ "$(cksum binding.cpp)" != "$(cat build/host.cksum 2>/dev/null || true)" ]; then
    bash build.sh
fi
read -r TORCH NPU < <(python3 -B - <<'PY'
import importlib.util as u
print(*(u.find_spec(p).submodule_search_locations[0] for p in ("torch","torch_npu")))
PY
)
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared -Ibuild -I. -I"$HC" fast/kernel.asc \
  -o build/libmhc910_fast_kernel.so -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
g++ -shared -o build/mhc910_fast.so build/binding.o -Lbuild -lmhc910_fast_kernel \
  -L"$NPU/lib" -L"$TORCH/lib" -L"$ASCEND_HOME_PATH/lib64" \
  -ltorch_npu -ltorch -ltorch_cpu -lc10 -lascendcl -Wl,-rpath,'$ORIGIN'
