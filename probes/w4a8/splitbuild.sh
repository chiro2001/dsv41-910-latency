#!/bin/bash
set -eu
cd "$(dirname "$0")"
m=../../mhc/exact
HC=${HC:-/vllm-workspace/vllm-ascend/csrc/moe/hc_pre/op_kernel}
python3 splitgen.py
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared \
    -I"$m/build" -I"$m" -I"$HC" -I"$PWD" -I"$ASCEND_HOME_PATH/include" \
    tpbuild/splitgate.asc -o libsplitgate.tmp -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
mv libsplitgate.tmp libsplitgate.so
