#!/bin/bash
# One leased DIE. "--tp 2" selects local matrix shapes only. No TP collective.
set -eo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
exec python3 bench_projection.py --tp 2 --device npu:0 --rows 6,5,4 \
  --weights 40 --depth 1 \
  --pairs native+native,nz+nz,split:6x256x1+nz,split:6x256x1+native,blocked:64x512x1+nz,nk:64x512+nz_mm \
  "$@"
