#!/bin/bash
set -eu
cd "$(dirname "$0")"
python3 slots.py
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared tpbuild/slots.asc -o libslots.tmp -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
mv libslots.tmp libslots.so
