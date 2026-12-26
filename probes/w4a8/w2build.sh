#!/bin/bash
set -eu
cd "$(dirname "$0")"
python3 w2gen.py
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared tpbuild/w2.asc -o libw2.tmp -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
mv libw2.tmp libw2.so
