#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?source CANN first}"
python3 -B core20gen.py "$@"
compile_kernel_pair() {
    local prefix=$1 lib=$2
    bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared -I"$PWD" -I../pypto910 \
        -I"$ASCEND_HOME_PATH/include" "tpbuild/${prefix}_up.asc" "tpbuild/${prefix}_down.asc" \
        -o "lib${lib}.tmp" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
    mv "lib${lib}.tmp" "lib${lib}.so"
}
compile_kernel_pair core20 core20
if [[ ${1:-} == --screen ]]; then compile_kernel_pair proxy proxy20; fi
