#!/bin/bash
set -eu
cd "$(dirname "$0")"
python3 inline.py
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared build/inline.asc -o libinline.so.tmp -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
mv libinline.so.tmp libinline.so
