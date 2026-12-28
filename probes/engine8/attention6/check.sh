#!/usr/bin/env bash
# Standalone A/B. A single authorized device must be visible to torch_npu.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?Source the CANN environment first}"
root=$(cd ../../.. && pwd)
paged="$root/qkv/build"
for lib in libpaged.so libprefix.so paged.so; do
    [[ -f "$paged/$lib" ]] || { echo "Run bash qkv/build_paged.sh first." >&2; exit 2; }
done
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
export TMPDIR="$work" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export PYTHONPATH="$root/runner:${PYTHONPATH:-}"
read -r torch npu inc < <(python3 -B - <<'PY'
import importlib.util as u,sysconfig
print(*(u.find_spec(p).submodule_search_locations[0] for p in ('torch','torch_npu')),sysconfig.get_paths()['include'])
PY
)
python3 -B emit.py "$work"
build_variant() {
    local n=$1
    cd "$work/$n"
    bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared -DLX_PREFIX shortkv.asc \
        -o "libattn6v$n.so" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
    g++ -fPIC -O2 -std=c++20 -shared binding.cpp -o variant.so \
        -I"$torch/include" -I"$torch/include/torch/csrc/api/include" \
        -I"$ASCEND_HOME_PATH/include" -I"$npu/include" -I"$inc" \
        -L. -l"attn6v$n" -L"$paged" -lpaged \
        -L"$npu/lib" -L"$torch/lib" -L"$ASCEND_HOME_PATH/lib64" \
        -ltorch_npu -ltorch -ltorch_cpu -lc10 -lascendcl -Wl,-rpath,'$ORIGIN' -Wl,-rpath,"$paged"
}
build_variant 1 & a=$!
build_variant 2 & b=$!
status=0
wait "$a" || status=1
wait "$b" || status=1
test "$status" = 0
python3 -B check.py "$work"
