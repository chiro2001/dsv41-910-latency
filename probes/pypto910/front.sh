#!/bin/bash
# Run hybrid.sh first. Generates Ascend C and PTODSL-augmented variants.
set -eo pipefail
cd "$(dirname "$0")"
python3 emit_front.py
m=../../mhc/exact
: "${HC:?Set HC to the vLLM-Ascend hc_pre kernel include directory}"
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared -I"$m/build" -I"$m" -I"$HC" \
    -I"$ASCEND_HOME_PATH/include" pto_front.asc asc_front.asc -o libfront.tmp -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
mv libfront.tmp libfront.so
