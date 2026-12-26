#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
ref=${1:-../w4a8}
export PTODSL_CACHE_DIR="$PWD/qcache"
mkdir -p "$PTODSL_CACHE_DIR"
src=$(python3 restore_pto.py | tail -1)
python3 emit_down.py "$src" "$ref"
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared \
    -I"$ASCEND_HOME_PATH/include" mix_down.asc -o libmixdown.tmp -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
mv libmixdown.tmp libmixdown.so
