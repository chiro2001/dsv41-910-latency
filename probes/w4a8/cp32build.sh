#!/bin/bash
set -eu
cd "$(dirname "$0")"
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared cp32.asc -o libcp32.tmp -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
mv libcp32.tmp libcp32.so
