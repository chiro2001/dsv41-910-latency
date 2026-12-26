#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?source CANN first}"
ep=${1:?EP group count}
grid=${2:?Cube block count}
inc=$(python3 gen.py --ep "$ep" --cores "$grid")
lib=libhy_${ep}_${grid}
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared -I"$inc" -I"$ASCEND_HOME_PATH/include"  gen_"$ep"_"$grid"/{dispatch,stream,act,sum}.asc -o "$lib.tmp" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
mv "$lib.tmp" "$lib.so"
