#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?source the CANN environment first}"
HC=${HC:-/vllm-workspace/vllm-ascend/csrc/moe/hc_pre/op_kernel}
test -f "$HC/hc_pre_cube_compute.h" || { echo "Set HC to the hc_pre/op_kernel directory" >&2; exit 2; }
m=../../../mhc/exact
python3 -B "$m/prepare.py"
mkdir -p build
python3 -B prepare_w8.py
for layout in tp ep; do
    bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared \
      -I"$layout" -Ibuild -I../route_inline -I"$m/build" -I"$m" -I"$m/.." -I"$HC" \
      -I../../../moe -I../../w4a8 -I../../pypto910 -I"$ASCEND_HOME_PATH/include" \
      "$layout/step.asc" -o "build/lib${layout}_step.so.tmp" \
      -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
    mv "build/lib${layout}_step.so.tmp" "build/lib${layout}_step.so"
done
