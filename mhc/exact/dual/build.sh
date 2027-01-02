#!/usr/bin/env bash
set -euo pipefail
: "${ASCEND_HOME_PATH:?请先加载 CANN}"
: "${HC:?请指定包含 hc_pre_cube_compute.h 的目录}"
test -f "$HC/hc_pre_cube_compute.h"
HC=$(cd "$HC" && pwd)
src=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$src/../build/dual"
cd "$src/../build/dual"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
python3 -B "$src/generate.py" "$src/.." .
read -r T N P < <(python3 -B - <<'PY'
import importlib.util as u,sysconfig
print(*(u.find_spec(p).submodule_search_locations[0] for p in ("torch","torch_npu")),sysconfig.get_paths()['include'])
PY
)
g++ -O2 -std=c++20 -fPIC -I"$T/include" -I"$T/include/torch/csrc/api/include" \
    -I"$ASCEND_HOME_PATH/include" -I"$N/include" -I"$P" -c binding.cpp -o binding.o &
pid=$!
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared -I. -I"$HC" "$src/kernel.asc" \
  -o libmhc910_pair_kernel.so -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
wait "$pid"
g++ -shared binding.o -o mhc910_pair.so -L. -lmhc910_pair_kernel \
    -L"$N/lib" -L"$T/lib" -L"$ASCEND_HOME_PATH/lib64" \
    -ltorch_npu -ltorch -ltorch_cpu -lc10 -lascendcl -Wl,-rpath,'$ORIGIN'
sha256sum libmhc910_pair_kernel.so mhc910_pair.so | tee pair.sha256
