#!/usr/bin/env bash
set -eo pipefail
umask 077
cd "$(dirname "$0")"
root=$(realpath ../../..)
source "$root/env/base.sh"
: "${ASCEND_HOME_PATH:?source the CANN environment first}"
m="$root/mhc/exact"
test -r "$m/build/stages.h" || { echo 'Build mhc/exact first'; exit 2; }
(cd "$root/probes/w4a8" && python3 rollgen.py)
python3 generate.py
read -r TORCH NPU PYINC < <(python3 -B - <<'PY'
import importlib.util as u,sysconfig
print(*(u.find_spec(p).submodule_search_locations[0] for p in ("torch","torch_npu")),sysconfig.get_paths()['include'])
PY
)
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared \
    -Ibuild -I. -I"$m/build" -I"$m" -I"$HC" build/{gate,qa}.asc \
    -o build/libsio.so -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
g++ -DLX_DUMMY_SIO -fPIC -O2 -std=c++20 -shared "$root/qkv/boundary_binding.cpp" \
    -o build/pair.so -I"$TORCH/include" -I"$TORCH/include/torch/csrc/api/include" \
    -I"$ASCEND_HOME_PATH/include" -I"$NPU/include" -I"$PYINC" \
    -Lbuild -lsio -L"$NPU/lib" -L"$TORCH/lib" -L"$ASCEND_HOME_PATH/lib64" \
    -ltorch_npu -ltorch -ltorch_cpu -lc10 -lascendcl -Wl,-rpath,'$ORIGIN'
