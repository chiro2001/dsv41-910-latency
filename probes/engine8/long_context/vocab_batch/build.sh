#!/bin/bash
# 在已就绪 CANN 和 PyTorch 环境中编译。无需设备或权重，生成物留在指定目录。
set -euo pipefail
umask 077
src=$(cd "$(dirname "$0")" && pwd)
mkdir "$src/lib"
dest="$src/lib"
: "${ASCEND_HOME_PATH:?请先加载 CANN}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
read -r torch npu pyinc < <(python3 -B - <<'PY'
import importlib.util as u,sysconfig
print(*(u.find_spec(p).submodule_search_locations[0] for p in ("torch","torch_npu")),sysconfig.get_paths()['include'])
PY
)
cd "$dest"
g++ -O2 -std=c++20 -fPIC -I"$torch/include" -I"$torch/include/torch/csrc/api/include" \
    -I"$ASCEND_HOME_PATH/include" -I"$npu/include" -I"$pyinc" \
    -c "$src/binding.cpp" -o "binding.o"
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared \
    -I"$ASCEND_HOME_PATH/include" "$src/kernel.asc" -o libvocab_batch_kernel.so \
    -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
g++ -shared binding.o -o vocab_batch.so -L. -lvocab_batch_kernel \
    -L"$npu/lib" -L"$torch/lib" -L"$ASCEND_HOME_PATH/lib64" \
    -ltorch_npu -ltorch -ltorch_cpu -lc10 -lascendcl -Wl,-rpath,'$ORIGIN'
sha256sum libvocab_batch_kernel.so vocab_batch.so > SHA256SUMS
sha256sum --check SHA256SUMS
