#!/bin/bash
set -eu
cd "$(dirname "$0")"
python3 slots.py
python3 p1vec.py
python3 narrow_build.py
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared -I../../moe tpbuild/narrow.asc tpbuild/vec576.asc -o libnarrow.tmp -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
mv libnarrow.tmp libnarrow.so
