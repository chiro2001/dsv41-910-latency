#!/usr/bin/env bash
set -euo pipefail
cd /out
cp /test/{probe.py,basic.h,transfer.h,hop.asc} .
flags=()
if [[ ${LX_SWEEP_GROUPS:-0} == 1 ]]; then flags=(-DLX_SWEEP_GROUPS); fi
if [[ ${LX_PRIME_ENTRY:-0} == 1 ]]; then flags=(-DLX_PRIME_ENTRY); fi
if [[ ${LX_GRAPH_POLL:-0} == 1 ]]; then flags+=(-DLX_DIRECT_GRAPH_POLL); fi
bisheng "${flags[@]}" -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared -I. hop.asc -o hop.so \
    -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
python3 -B -u probe.py samples
