#!/bin/bash
set -eu
cd "$(dirname "$0")"
m=../../mhc/exact
pto_dir=${1:-../pypto910}
HC=${HC:-/vllm-workspace/vllm-ascend/csrc/moe/hc_pre/op_kernel}
python3 flatgen.py
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared \
    -I"$m/build" -I"$m" -I"$HC" -I"$PWD" -I"$pto_dir" -I../../moe -I"$ASCEND_HOME_PATH/include" \
    tpbuild/flat{gate,up,act,down}.asc -o libflat.tmp -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
mv libflat.tmp libflat.so
