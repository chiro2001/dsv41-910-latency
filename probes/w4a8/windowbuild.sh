#!/bin/bash
set -eu
cd "$(dirname "$0")"
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared -DLX_WINDOW shortkv.asc -o libwindow.tmp -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
mv libwindow.tmp libwindow.so
