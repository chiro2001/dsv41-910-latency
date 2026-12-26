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
extra=()
case ${1:-main} in
    main) lib=nz8; flags=() ;;
    resident) lib=nz8; flags=(-DLX_SHARD_RESIDENT); extra=(-lnz_resident) ;;
    core20) lib=nz8; flags=(-DLX_SHARD_RESIDENT -DLX_CORE20); extra=(-lcore20) ;;
    side6) lib=nz8; flags=(-DLX_SHARD_RESIDENT -DLX_SIDE6); extra=(-lcore20) ;;
    draft) lib=nz5; flags=(-DLX_DRAFT5) ;;
    ep8|ep20) lib=$1; flags=() ;;
    *) echo "Expected main, draft, resident, core20, side6, ep8 or ep20" >&2; exit 2 ;;
esac
binding=nz8_binding.cpp
if [[ $lib == ep8 || $lib == ep20 ]]; then binding=ep8_binding.cpp; fi
target=${lib}_op
if [[ ${1:-main} == side6 ]]; then target=nz8_side6_op; fi
if [[ ${1:-main} == resident ]]; then target=nz8_resident_op; fi
if [[ ${1:-main} == core20 ]]; then target=nz8_core20_op; fi
options=("${flags[@]}" -fPIC -O2 -std=c++20
  -I"$TORCH/include" -I"$TORCH/include/torch/csrc/api/include" \
  -I"$ASCEND_HOME_PATH/include" -I"$NPU/include" -I"$PYINC")
case ${2:-full} in
    full) input=$binding ;;
    compile)
        g++ "${options[@]}" -c "$binding" -o "${DSV41_HOST_OBJECTS:?}/$target.o"
        exit 0 ;;
    link) input="${DSV41_HOST_OBJECTS:?}/$target.o" ;;
    *) echo "Invalid worker build mode" >&2; exit 2 ;;
esac
g++ "${options[@]}" -shared "$input" -o "${target}.tmp" \
  -L. "${extra[@]}" -l"$lib" -L"$NPU/lib" -L"$TORCH/lib" -L"$ASCEND_HOME_PATH/lib64" \
  -ltorch_npu -ltorch -ltorch_cpu -lc10 -lascendcl -Wl,-rpath,'$ORIGIN'
mv "${target}.tmp" "${target}.so"
