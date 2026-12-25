#!/usr/bin/env bash
# CPU compilation only. Source the same CANN environment as the target engine.
set -euo pipefail
cd "$(dirname "$0")"
: "${ASCEND_HOME_PATH:?load the CANN environment first}"
mkdir -p tmp
export TMPDIR="$PWD/tmp"
if [[ $# -eq 0 ]]; then
    set -- 256x4x0x0 256x4x1x0 128x4x0x0 128x8x0x0 256x2x0x0 512x2x0x0 256x4x0x1
fi
for spec in "$@"; do
    [[ "$spec" =~ ^(128|256|512)x([2-8])x([01])x([01])$ ]] || {
        echo "Expected CHUNKxSTAGESxBYPASS_L2xND_TRANSPOSE, got $spec" >&2
        exit 2
    }
    IFS=x read -r chunk stages no_l2 nk <<<"$spec"
    out="tmp/woa_$spec.so"
    if [[ ! -f "$out" || "$out" -ot woa910.asc || "$out" -ot "$0" ]]; then
        bisheng -O3 -std=c++17 -fPIC --npu-soc=Ascend910_9382 -shared \
            -DLX_CHUNK="$chunk" -DLX_STAGES="$stages" -DLX_NO_L2="$no_l2" -DLX_NK="$nk" \
            woa910.asc -o "$out.tmp.$$" -L"$ASCEND_HOME_PATH/lib64" \
            -lascendcl -lruntime -lascendc_runtime
        mv -- "$out.tmp.$$" "$out"
    fi
    printf 'Ready %s\n' "$out"
    if [[ ${CPUDEBUG:-0} == 1 ]]; then
        dir="tmp/cpu${chunk}_${stages}_${nk}"
        cmake -S asc_cpu -B "$dir" -DCHUNK="$chunk" -DSTAGES="$stages" -DNK="$nk"
        cmake --build "$dir" -j1
    fi
done
