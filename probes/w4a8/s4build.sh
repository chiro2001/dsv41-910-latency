#!/bin/bash
set -eu
cd "$(dirname "$0")"
pto_dir=${1:-../pypto910}
python3 s4gen.py
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared -I"$PWD" -I"$pto_dir" \
    -I"$ASCEND_HOME_PATH/include" tpbuild/s4.asc -o libs4gemm.tmp -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
mv libs4gemm.tmp libs4gemm.so
