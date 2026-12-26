#!/bin/bash
set -eu
cd "$(dirname "$0")"
python3 ep8gen.py
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared -I../../moe -I"$ASCEND_HOME_PATH/include" \
    tpbuild/ep8_{dispatch,stream,activate}.asc ep8end.asc -o libep8.tmp -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
mv libep8.tmp libep8.so
