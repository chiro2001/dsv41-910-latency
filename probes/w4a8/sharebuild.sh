#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p tpbuild
python3 sharegen.py
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared tpbuild/share.asc -o libshare.tmp -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
mv libshare.tmp libshare.so
