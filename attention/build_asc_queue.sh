#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?load the CANN environment first}"
mkdir -p tmp
export TMPDIR="$PWD/tmp"
if [[ ! -f tmp/woa_queue.so || tmp/woa_queue.so -ot woa_queue.cpp || tmp/woa_queue.so -ot "$0" ]]; then
    site="$(python -c 'import sysconfig;print(sysconfig.get_path("purelib"))')"
    torch="$site/torch"
    npu="$site/torch_npu"
    g++ -std=c++17 -O1 -fPIC -shared -Wno-deprecated-declarations \
        -I"$torch/include" -I"$torch/include/torch/csrc/api/include" \
        -I"$npu/include" -I"$npu/include/third_party/acl/inc" \
        -I"$ASCEND_HOME_PATH/include" -I"$(python -c 'import sysconfig;print(sysconfig.get_path("include"))')" \
        woa_queue.cpp -L"$npu/lib" -L"$torch/lib" -ltorch_npu -ltorch_cpu -lc10 \
        -o "tmp/woa_queue.so.tmp.$$"
    mv -- "tmp/woa_queue.so.tmp.$$" tmp/woa_queue.so
fi
printf 'Ready tmp/woa_queue.so\n'
