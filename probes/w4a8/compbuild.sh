#!/bin/bash
set -eu
cd "$(dirname "$0")"
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared compressed.asc -o libcompressed.tmp -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
mv libcompressed.tmp libcompressed.so
