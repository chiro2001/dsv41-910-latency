#!/usr/bin/env bash
set -eo pipefail
cd /opt/dsv41
source env/base.sh
set -u
out=${1:?output directory}
mkdir -p "$out"/{gate,join,reduce}
here="$PWD/probes/engine8/fast8"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
read -r torch npu inc < <(python3 -B - <<'PY'
import importlib.util as u,sysconfig
print(*(u.find_spec(p).submodule_search_locations[0] for p in ("torch","torch_npu")),sysconfig.get_paths()['include'])
PY
)
compile() {
    local name=$1 src=$2 lib=$3 binding=$4
    shift 4
    bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared "$@" \
        "$src" -o "$out/$name/$lib.so" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
    g++ -std=c++20 -O2 -fPIC -shared "$here/$name/$binding.cpp" \
        -I"$torch/include" -I"$torch/include/torch/csrc/api/include" -I"$ASCEND_HOME_PATH/include" \
        -I"$npu/include" -I"$inc" -L"$out/$name" -l:"$lib.so" -L"$npu/lib" -L"$torch/lib" \
        -L"$ASCEND_HOME_PATH/lib64" -ltorch_npu -ltorch -ltorch_cpu -lc10 -lascendcl \
        -Wl,-rpath,'$ORIGIN' -o "$out/$name/entry.so"
}
pids=()
compile gate "$here/gate/gate.asc" gate_q binding -I"$PWD/mhc/exact/build" -I"$PWD/mhc/exact" \
    -I"$HC" -I"$PWD/moe" -I"$ASCEND_HOME_PATH/include" &
pids+=("$!")
compile join "$here/join/p8.asc" joined p8 -I"$here/join" &
pids+=("$!")
schedule=${2:-base}
if [[ "$schedule" == gather ]]; then
    mkdir -p "$out/gather"
    compile gather "$here/gather/wire.asc" wire binding -DLX_FAST8_GRAPH -I"$here/../direct_sum" &
    pids+=("$!")
    schedule=pipeline
fi
publish=()
if [[ "$schedule" == grouped || "$schedule" == pipeline ]]; then publish=(-DLX_FAST8_GROUPED); fi
if [[ "$schedule" == merge || "$schedule" == both || "$schedule" == grouped || "$schedule" == pipeline ]]; then
    compile reduce "$here/reduce/merge.asc" hop merged "${publish[@]}" -DLX_FAST8_GRAPH -I"$here/../direct_sum" &
else
    compile reduce "$here/../direct_sum/hop.asc" hop op -DLX_FAST8_GRAPH -I"$here/../direct_sum" &
fi
pids+=("$!")
if [[ "$schedule" == index || "$schedule" == both || "$schedule" == grouped || "$schedule" == pipeline ]]; then
    mkdir -p "$out/index"
    compile index "$here/index/ixli.asc" ixsort binding &
    pids+=("$!")
fi
if [[ "$schedule" == pipeline ]]; then
    for op in ixop ixpool ixcache ixc2; do
        kernel=$op
        if [[ "$op" == ixop ]]; then kernel=ixq; fi
        mkdir -p "$out/$op"
        compile "$op" "$here/$op/$kernel.asc" "$kernel" binding &
        pids+=("$!")
    done
fi
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
