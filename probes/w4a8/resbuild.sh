#!/bin/bash
set -eu
cd "$(dirname "$0")"
pto_dir=${1:-../pypto910}
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared -I"$PWD" -I"$pto_dir" \
    -I"$ASCEND_HOME_PATH/include" resident.asc -o libresident.tmp -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
mv libresident.tmp libresident.so
