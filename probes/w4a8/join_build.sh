#!/bin/bash
set -eu
cd "$(dirname "$0")"
python3 join.py
m=../../mhc/exact
HC=${HC:-/vllm-workspace/vllm-ascend/csrc/moe/hc_pre/op_kernel}
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared -I"$m/build" -I"$m" -I"$HC" joined.asc -o libjoin.so -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
