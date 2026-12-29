#!/usr/bin/env bash
set -euo pipefail
: "${ASCEND_HOME_PATH:?Source the CANN environment first}"
cd "$(dirname "$0")"
variant=${1:-}
if (( $# > 1 )) || [[ ! $variant =~ ^(--history|--mhc-no-l2|--retire|--token|--early-kv)?$ ]]; then
    echo "usage: bash build.sh [--history | --mhc-no-l2 | --retire | --token | --early-kv]" >&2
    exit 2
fi
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
export PYTHONDONTWRITEBYTECODE=1
if [[ $variant == --early-kv ]]; then
    python3 -B emit.py "$work/attn" --early-kv
elif [[ $variant == --retire || $variant == --token ]]; then
    python3 -B emit.py "$work/attn" --retire
else
    python3 -B emit.py "$work/attn"
fi
args=(-x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared)
libs=(-L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime)
bisheng "${args[@]}" -DLX_PREFIX "$work/attn/shortkv.asc" -o attention.so "${libs[@]}"
bisheng "${args[@]}" -I. -I"$work/attn" join.asc -o projection.so "${libs[@]}"
case $variant in
    --history)
        bisheng "${args[@]}" -DLX_SWA_HISTORY -I. -I"$work/attn" join.asc -o history.so "${libs[@]}"
        ;;
    --mhc-no-l2)
        bisheng "${args[@]}" -DLX_MHC_NO_L2 -I. -I"$work/attn" join.asc -o mhc_no_l2.so "${libs[@]}"
        ;;
    --early-kv)
        args+=(-DLX_SWA_RETIRE -DLX_QB_TOKEN)
        bisheng "${args[@]}" -I. -I"$work/attn" join.asc -o qb_token.so "${libs[@]}"
        bisheng "${args[@]}" -DLX_EARLY_KV -I. -I"$work/attn" join.asc -o qb_early_kv.so "${libs[@]}"
        ;;
    --retire|--token)
        args+=(-DLX_SWA_RETIRE)
        bisheng "${args[@]}" -I. -I"$work/attn" join.asc -o retire.so "${libs[@]}"
        if [[ $variant == --token ]]; then
            bisheng "${args[@]}" -DLX_QB_TOKEN -I. -I"$work/attn" join.asc -o qb_token.so "${libs[@]}"
        else
            bisheng "${args[@]}" -DLX_MHC_NO_L2 -I. -I"$work/attn" join.asc -o retire_mhc_no_l2.so "${libs[@]}"
        fi
        ;;
esac
