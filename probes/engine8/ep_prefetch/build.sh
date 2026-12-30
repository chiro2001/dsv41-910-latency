#!/usr/bin/env bash
set -euo pipefail
: "${ASCEND_HOME_PATH:?Source the CANN environment}"
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
dir=${1:-"$here/build"}
mkdir -p "$dir"
python3 -B "$here/emit.py" "$dir" --plan "${2:-split}"
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared \
    -I"$root/moe" -I"$ASCEND_HOME_PATH/include" \
    "$dir"/ep8_{dispatch,stream,activate}.asc "$root/probes/w4a8/ep8end.asc" \
    -o "$dir/libep8_cross.so" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
sha256sum "$dir/libep8_cross.so"
if [[ ${3:-} == d84 ]]; then
    # The pair build writes to its own source directory. Use a fresh copy.
    work=$(mktemp -d)
    trap 'rm -rf -- "$work"' EXIT
    cp "$here"/../shared_down/{pair_build.sh,binding.cpp,up.asc,down.asc} "$work/"
    for part in up down binding link; do
        bash "$work/pair_build.sh" "$part"
    done
    cp "$work"/build/{op,up,down}.so "$dir/"
fi
if [[ ${4:-} == sparse6 ]]; then
    cd "$dir"
    python3 -B "$here/../attention6/emit.py" . --sparse-only
    bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared -DLX_PREFIX \
        ref/shortkv.asc six/shortkv.asc -o libprefix.so \
        -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
    sha256sum libprefix.so
fi
if [[ ${5:-} == bitmap ]]; then
    bash "$here/../ep_bitmap/build.sh" "$dir/bitmap"
fi
if [[ ${6:-} == fast8 ]]; then
    bash "$here/../fast8/build.sh" "$dir/fast8" "${7:-base}"
fi
