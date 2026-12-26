#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?source CANN first}"
mkdir -p build .tmp .cache
export TMPDIR=$PWD/.tmp XDG_CACHE_HOME=$PWD/.cache PYTHONPYCACHEPREFIX=$PWD/.cache/pycache
read -r TORCH NPU PYINC < <(python3 -B - <<'PY'
import importlib.util as u,sysconfig
print(*(u.find_spec(p).submodule_search_locations[0] for p in ("torch","torch_npu")),sysconfig.get_paths()['include'])
PY
)
M=${MHC_EXACT:-../mhc/exact}
test -r "$M/build/basic.h"
: "${HC:?source env/base.sh first}"
opts=()
libs=()
if [[ ${1:-0} == 1 ]]; then
    MHC_EXACT=$(realpath "$M") bash ../probes/w4a8/dualbuild.sh
    cp ../probes/w4a8/libdualgate.so build/
    opts=(-DLX_DUAL)
    libs=(-ldualgate)
fi
if [[ ${2:-0} == 1 ]]; then
    (cd ../probes/w4a8 && python3 rollgen.py)
    bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared -I"$M/build" -I"$M" -I"$HC" \
        ../probes/w4a8/roll_piece.asc -o build/librollp.so -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
    opts+=(-DLX_ROLL_PIECE)
    libs+=(-lrollp)
fi
for unit in mix gate; do
    bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared -I"$M/build" -I"$M" -I"$HC" \
        "../probes/w4a8/$unit.asc" -o "build/libboundary_$unit.so" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
done
g++ "${opts[@]}" -fPIC -O2 -std=c++20 -shared boundary_binding.cpp -o build/boundary.so \
  -I"$TORCH/include" -I"$TORCH/include/torch/csrc/api/include" \
  -I"$ASCEND_HOME_PATH/include" -I"$NPU/include" -I"$PYINC" \
  -Lbuild -lboundary_mix -lboundary_gate "${libs[@]}" -L"$NPU/lib" -L"$TORCH/lib" -L"$ASCEND_HOME_PATH/lib64" \
  -ltorch_npu -ltorch -ltorch_cpu -lc10 -lascendcl -Wl,-rpath,'$ORIGIN'
