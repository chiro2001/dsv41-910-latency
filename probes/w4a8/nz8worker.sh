#!/bin/bash
set -eu
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?source CANN first}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
read -r TORCH NPU PYINC < <(python3 -B - <<'PY'
import importlib.util as u,sysconfig
print(*(u.find_spec(p).submodule_search_locations[0] for p in ("torch","torch_npu")),sysconfig.get_paths()['include'])
PY
)
case ${1:-main} in
    main) lib=nz8; flags=() ;;
    draft) lib=nz5; flags=(-DLX_DRAFT5) ;;
    ep8) lib=ep8; flags=() ;;
    *) echo "Expected main, draft or ep8" >&2; exit 2 ;;
esac
binding=nz8_binding.cpp
if [[ $lib == ep8 ]]; then binding=ep8_binding.cpp; fi
g++ "${flags[@]}" -fPIC -O2 -std=c++20 -shared "$binding" -o "${lib}_op.tmp" \
  -I"$TORCH/include" -I"$TORCH/include/torch/csrc/api/include" \
  -I"$ASCEND_HOME_PATH/include" -I"$NPU/include" -I"$PYINC" \
  -L. -l"$lib" -L"$NPU/lib" -L"$TORCH/lib" -L"$ASCEND_HOME_PATH/lib64" \
  -ltorch_npu -ltorch -ltorch_cpu -lc10 -lascendcl -Wl,-rpath,'$ORIGIN'
mv "${lib}_op.tmp" "${lib}_op.so"
