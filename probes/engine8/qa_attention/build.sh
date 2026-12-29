#!/usr/bin/env bash
set -euo pipefail
: "${ASCEND_HOME_PATH:?Source the CANN environment first}"
cd "$(dirname "$0")"
if (( $# > 1 )) || [[ ${1:-} != "" && $1 != --history ]]; then
    echo "usage: bash build.sh [--history]" >&2
    exit 2
fi
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
export PYTHONDONTWRITEBYTECODE=1
python3 -B emit.py "$work/attn"
args=(-x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared)
libs=(-L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime)
bisheng "${args[@]}" -DLX_PREFIX "$work/attn/shortkv.asc" -o attention.so "${libs[@]}"
bisheng "${args[@]}" -I. -I"$work/attn" join.asc -o projection.so "${libs[@]}"
if [[ ${1:-} == --history ]]; then
    bisheng "${args[@]}" -DLX_SWA_HISTORY -I. -I"$work/attn" join.asc -o history.so "${libs[@]}"
fi
