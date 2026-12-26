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
HOST_KEY=$(cksum binding.cpp)
if [ ! -e build/binding.o ] || [ "$HOST_KEY" != "$(cat build/host.cksum 2>/dev/null || true)" ]; then
    g++ -fPIC -O2 -std=c++20 -c binding.cpp -o build/binding.o \
      -I"$TORCH/include" -I"$TORCH/include/torch/csrc/api/include" \
      -I"$ASCEND_HOME_PATH/include" -I"$NPU/include" -I"$PYINC" &
    HOST_PID=$!
fi
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared packed.asc qb8.asc \
  -o build/libqkv910_kernel.so -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
if [ -n "${HOST_PID:-}" ]; then wait "$HOST_PID"; echo "$HOST_KEY" > build/host.cksum; fi
g++ -shared -o build/qkv910.so build/binding.o -Lbuild -lqkv910_kernel \
  -L"$NPU/lib" -L"$TORCH/lib" -L"$ASCEND_HOME_PATH/lib64" \
  -ltorch_npu -ltorch -ltorch_cpu -lc10 -lascendcl -Wl,-rpath,'$ORIGIN'
