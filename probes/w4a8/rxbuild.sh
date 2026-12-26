#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p tpbuild
sed '/^extern "C" __global__/,$d' mix.asc > tpbuild/roll_pair.asc
grep -q '^#define ARGS' tpbuild/roll_pair.asc
cat rolltail.h >> tpbuild/roll_pair.asc
m=../../mhc/exact
HC=${HC:-/vllm-workspace/vllm-ascend/csrc/moe/hc_pre/op_kernel}
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared -I"$m/build" -I"$m" -I"$HC" tpbuild/roll_pair.asc -o librollpair.tmp -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
mv librollpair.tmp librollpair.so
