#!/bin/bash
set -eu
cd "$(dirname "$0")"
cores=${1:-24}
lib=ep8
if [[ $cores == 20 ]]; then lib=ep20; fi
python3 ep8gen.py --cores "$cores"
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared -I../../moe -I"$ASCEND_HOME_PATH/include" \
    tpbuild/"${lib}"_{dispatch,stream,activate}.asc ep8end.asc -o "lib${lib}.tmp" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
mv "lib${lib}.tmp" "lib${lib}.so"
