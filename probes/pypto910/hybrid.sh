#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
ref=${1:-../w4a8}
export PTODSL_CACHE_DIR="$PWD/qcache"
mkdir -p "$PTODSL_CACHE_DIR"
src=$(python3 qkv_pto.py | tail -1)
python3 emit_hybrid.py "$src" "$ref/mix.asc"
m=../../mhc/exact
: "${HC:?Set HC to the vLLM-Ascend hc_pre kernel include directory}"
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared -I"$m/build" -I"$m" -I"$HC" \
    -I"$ASCEND_HOME_PATH/include" pto_mix.asc asc_mix.asc -o libhybrid.tmp -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
mv libhybrid.tmp libhybrid.so
