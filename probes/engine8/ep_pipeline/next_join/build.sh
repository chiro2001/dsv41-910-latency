#!/usr/bin/env bash
set -euo pipefail
: "${ASCEND_HOME_PATH:?请先加载 CANN 环境}"
: "${1:?请传入 stage.py 生成的目录}"
: "${2:?请传入全新输出目录}"
SRC_DIR="$(realpath "$1/join")"
mkdir "$2"
OUT_DIR="$(realpath "$2")"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
read -r torch npu inc < <(python3 -B - <<'PY'
import importlib.util as u, sysconfig
print(*(u.find_spec(p).submodule_search_locations[0] for p in ("torch", "torch_npu")),
      sysconfig.get_paths()['include'])
PY
)

bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared \
    -I"$SRC_DIR" "$SRC_DIR/p8.asc" \
    -o "$OUT_DIR/joined.so" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime

g++ -std=c++20 -O2 -fPIC -shared "$SRC_DIR/p8.cpp" \
    -I"$torch/include" -I"$torch/include/torch/csrc/api/include" \
    -I"$ASCEND_HOME_PATH/include" -I"$npu/include" -I"$inc" \
    -L"$OUT_DIR" -l:joined.so -L"$npu/lib" -L"$torch/lib" \
    -L"$ASCEND_HOME_PATH/lib64" -ltorch_npu -ltorch -ltorch_cpu -lc10 -lascendcl \
    -Wl,-rpath,'$ORIGIN' -o "$OUT_DIR/entry.so"

sha256sum "$OUT_DIR/joined.so" "$OUT_DIR/entry.so" | tee "$OUT_DIR/BUILD_SHA256SUMS"
