#!/usr/bin/env bash
# 仅构建直写绑定。运行期复用引擎加载的投影库。
set -euo pipefail
: "${ASCEND_HOME_PATH:?请先加载 CANN}"
test "$#" -eq 1
here=$(cd "$(dirname "$0")" && pwd)
out=$(realpath "$1")
test -d "$out" && test ! -e "$out/wo_out.so" && test ! -L "$out/wo_out.so" || exit 1
read -r torch npu inc < <(python3 -B - <<'PY'
import importlib.util as u, sysconfig
print(*(u.find_spec(p).submodule_search_locations[0] for p in ('torch', 'torch_npu')), sysconfig.get_paths()['include'])
PY
)
g++ -fPIC -O2 -std=c++20 -shared "$here/wo_out.cpp" -o "$out/wo_out.so" \
    -I"$torch/include" -I"$torch/include/torch/csrc/api/include" \
    -I"$ASCEND_HOME_PATH/include" -I"$npu/include" -I"$inc" \
    -ldl -L"$npu/lib" -L"$torch/lib" -L"$ASCEND_HOME_PATH/lib64" \
    -ltorch_npu -ltorch -ltorch_cpu -lc10 -lascendcl -Wl,-rpath,'$ORIGIN'
