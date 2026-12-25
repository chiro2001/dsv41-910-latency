#!/usr/bin/env bash
# Build the worker-local extensions inside the benchmark environment.
set -eo pipefail
cd "$(dirname "$0")/.."
mkdir -p tmp cache models profiles results
source env/base.sh
: "${ASCEND_HOME_PATH:?Source the CANN environment first}"
for src in qkv mhc mhc/exact mhc/exact/fast; do
    bash "$src/build.sh"
done
bash moe/a3_build.sh
bash moe/a3_build.sh --sparse
bash moe/a3_build.sh --candidate
bash moe/a3_stream_build.sh
if [[ ${1:-} == --kernels-only ]]; then exit 0; fi
(cd conf/1214 && sha256sum -c ../../env/1214.sha256)
for spec in '16 8' '384 128'; do
    read -r e d <<< "$spec"
    python3 runner/reduce.py --source conf/1214 --output models/e"$e" --experts "$e" --draft-experts "$d"
done
