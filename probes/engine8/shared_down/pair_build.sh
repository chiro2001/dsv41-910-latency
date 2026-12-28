#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?Source CANN before this check}"
mkdir -p build
export TMPDIR="$PWD/build" PYTHONDONTWRITEBYTECODE=1
case "$1" in
    up|down)
        exec bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared "$1.asc" \
            -o "build/$1.so" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime ;;
    binding|link) ;;
    *) echo "Expected up, down, binding or link" >&2; exit 2 ;;
esac
read -r torch npu inc < <(python3 -B - <<'PY'
import importlib.util as u, sysconfig
print(*(u.find_spec(p).submodule_search_locations[0] for p in ('torch','torch_npu')),sysconfig.get_paths()['include'])
PY
)
if [[ "$1" == binding ]]; then
    exec g++ -fPIC -O2 -std=c++20 -DLX_SHARED_PAIR -c binding.cpp -o build/binding.o \
        -I"$torch/include" -I"$torch/include/torch/csrc/api/include" \
        -I"$ASCEND_HOME_PATH/include" -I"$npu/include" -I"$inc"
fi
exec g++ -shared -o build/op.so build/binding.o -Lbuild -l:down.so -l:up.so \
    -L"$npu/lib" -L"$torch/lib" -L"$ASCEND_HOME_PATH/lib64" \
    -ltorch_npu -ltorch -ltorch_cpu -lc10 -lascendcl -Wl,-rpath,'$ORIGIN'
