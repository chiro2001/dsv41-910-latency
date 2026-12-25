#!/bin/bash
set -eo pipefail
d=$(realpath "$(dirname "$0")")
cd "$d/../.."
export DIES=${DIES:-0} LX_QKV_SPLIT=asc LX_MOE_EXACT=1 LX_QSLI_TABLE=1 LX_QKV_MODE=4
export LX_PATCH=bank910,kv910,qkv910,moe.adapter,meta910,engram910,slot910,mhc.exact.fast.adapter,probes.$(basename "$d").capture
test ! -e "$d/routes.trace"
bash runner/run.sh --model models/e384 --tp 1 --prompts 128 2048 --out 1296 --repeat 1 --compile '{"mode":0}' --trace "$d/routes.trace"
