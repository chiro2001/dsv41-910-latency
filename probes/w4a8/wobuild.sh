#!/bin/bash
set -eu
python3 wogen.py
for mode in a b c; do
  bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared wo8$mode.asc -o libwo8$mode.tmp -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
  mv libwo8$mode.tmp libwo8$mode.so
done
