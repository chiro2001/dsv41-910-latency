#!/bin/bash
set -eu
cd "$(dirname "$0")"
m=${MHC_EXACT:-../../mhc/exact}
mkdir -p tpbuild
HC=${HC:-/vllm-workspace/vllm-ascend/csrc/moe/hc_pre/op_kernel}
python3 dualgen.py
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared \
    -I"$m/build" -I"$m" -I"$HC" -I"$PWD" -I"$ASCEND_HOME_PATH/include" \
    tpbuild/dualgate.asc -o libdualgate.tmp -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
mv libdualgate.tmp libdualgate.so
