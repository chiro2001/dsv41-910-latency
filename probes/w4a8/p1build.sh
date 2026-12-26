#!/bin/bash
set -eu
cd "$(dirname "$0")"
python3 p1vec.py
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared -I../../moe vec320.asc -o libv320.tmp -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
mv libv320.tmp libv320.so
