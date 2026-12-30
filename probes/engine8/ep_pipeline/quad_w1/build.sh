#!/usr/bin/env bash
# 在已加载 CANN、torch_npu 和 vLLM-Ascend 的环境执行。
set -euo pipefail
: "${ASCEND_HOME_PATH:?请先加载 CANN}" "${HC:?请指定 hc_pre 的 op_kernel 头文件目录}"
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../.." && pwd)
test "$#" -eq 1
out=$(realpath "$1")
test -f "$out/quad_hook.py" && test -f "$HC/hc_pre_cube_compute.h" || exit 1
test ! -e "$out/entry.so" && test ! -e "$out/gate/entry.so" || exit 1
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
read -r torch npu inc < <(python3 -B - <<'PY'
import importlib.util as u
import sysconfig
print(*(u.find_spec(p).submodule_search_locations[0] for p in ("torch", "torch_npu")),
      sysconfig.get_paths()["include"])
PY
)
hc_dir=$(realpath "$HC")
cd "$out"
mkdir -p mhc/csrc mhc/exact
cp "$root/mhc/csrc/mhc910.asc" mhc/csrc/
cp "$root/mhc/exact/prepare.py" mhc/exact/
python3 -B mhc/exact/prepare.py
build_component() {
    local dir=$1 kernel=$2 entry=$3 lib=$4
    bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared \
        -I"$ASCEND_HOME_PATH/include" -I"$root/moe" -Imhc/exact/build -I"$root/mhc/exact" \
        -I"$hc_dir" -I"$root/probes/engine8/comm8_fanout" "$dir/$kernel" \
        -o "$dir/$lib" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
    g++ -fPIC -O2 -std=c++20 -shared "$dir/$entry" -o "$dir/entry.so" \
        -I"$torch/include" -I"$torch/include/torch/csrc/api/include" \
        -I"$ASCEND_HOME_PATH/include" -I"$npu/include" -I"$inc" \
        -L"$dir" -l:"$lib" -L"$npu/lib" -L"$torch/lib" -L"$ASCEND_HOME_PATH/lib64" \
        -ltorch_npu -ltorch -ltorch_cpu -lc10 -lascendcl -Wl,-rpath,'$ORIGIN'
}
build_component . pair.asc entry.cpp pair.so
build_component gate gate.asc binding.cpp gate_q.so
sha256sum pair.so entry.so gate/gate_q.so gate/entry.so
