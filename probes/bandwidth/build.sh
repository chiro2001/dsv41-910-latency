#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?source CANN first}"
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared stream.asc -o libread.tmp -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
mv libread.tmp libread.so
