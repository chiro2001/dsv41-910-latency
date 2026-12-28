#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?Source CANN first}"
root=../../../mhc/exact
python3 -B "$root/prepare.py"
HC=${HC:-/vllm-workspace/vllm-ascend/csrc/moe/hc_pre/op_kernel}
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared -I"$root/build" -I"$root" -I"$HC" wo_gate.asc -o wo_gate.tmp -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
mv wo_gate.tmp wo_gate.so
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
read -r TORCH NPU PYINC < <(python3 -B - <<'PY'
import importlib.util as u,sysconfig
print(*(u.find_spec(p).submodule_search_locations[0] for p in ("torch","torch_npu")),sysconfig.get_paths()['include'])
PY
)
g++ -fPIC -O2 -std=c++20 -shared entry.cpp -o entry.tmp \
 -I"$TORCH/include" -I"$TORCH/include/torch/csrc/api/include" \
 -I"$ASCEND_HOME_PATH/include" -I"$NPU/include" -I"$PYINC" \
 -L. -l:wo_gate.so -L"$NPU/lib" -L"$TORCH/lib" -L"$ASCEND_HOME_PATH/lib64" \
 -ltorch_npu -ltorch -ltorch_cpu -lc10 -lascendcl -Wl,-rpath,'$ORIGIN'
mv entry.tmp entry.so
sha256sum entry.so wo_gate.so
