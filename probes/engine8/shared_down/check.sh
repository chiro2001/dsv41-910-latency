#!/usr/bin/env bash
# A closed-loop test on one visible NPU with generated weights.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?Source CANN before this check}"
root=$(cd ../../.. && pwd)
base="$root/qkv/build"
for lib in share8.so libshare.so; do
    [[ -f "$base/$lib" ]] || { echo "Run bash qkv/build_share8.sh first." >&2; exit 2; }
done
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
export TMPDIR="$work" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
read -r torch npu inc < <(python3 -B - <<'PY'
import importlib.util as u, sysconfig
print(*(u.find_spec(p).submodule_search_locations[0] for p in ('torch', 'torch_npu')), sysconfig.get_paths()['include'])
PY
)
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared down.asc \
    -o "$work/down.so" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime &
pid=$!
status=0
g++ -fPIC -O2 -std=c++20 -c binding.cpp -o "$work/binding.o" \
    -I"$torch/include" -I"$torch/include/torch/csrc/api/include" \
    -I"$ASCEND_HOME_PATH/include" -I"$npu/include" -I"$inc" || status=1
wait "$pid" || status=1
test "$status" = 0
g++ -shared -o "$work/op.so" "$work/binding.o" -L"$work" -l:down.so \
    -L"$npu/lib" -L"$torch/lib" -L"$ASCEND_HOME_PATH/lib64" \
    -ltorch_npu -ltorch -ltorch_cpu -lc10 -lascendcl -Wl,-rpath,'$ORIGIN'
python3 -B check.py "$base/share8.so" "$work/op.so" "$@"
