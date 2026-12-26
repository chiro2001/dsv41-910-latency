#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared -I"$ASCEND_HOME_PATH/include" nz_resident.asc -o libnz_resident.tmp -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
mv libnz_resident.tmp libnz_resident.so
