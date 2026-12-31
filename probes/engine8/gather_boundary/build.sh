#!/usr/bin/env bash
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
out=${1:-$here/build}
mkdir -p "$out"
out=$(cd "$out" && pwd)
: "${ASCEND_HOME_PATH:?请先加载 CANN 环境}" "${HC:?请设置 hc_pre 头文件目录}"
test -f "$HC/hc_pre_cube_compute.h"
python3 -B "$here/generate.py" "$out"
compile_roll() {
    local src=$1 lib=$2
    bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared \
        -I"$(dirname "$src")" -I"$out/mhc/exact/build" -I"$root/mhc/exact" -I"$HC" \
        "$src" -o "$out/lib$lib.so" -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
}
compile_roll "$out/probes/w4a8/roll_piece.asc" roll_piece
for world in 2 8; do
    compile_roll "$out/rank$world/gather_roll.asc" "gather_roll$world"
done
compile_roll "$out/probes/w4a8/tpbuild/nz8_sum.asc" nz8_sum_fused
compile_roll "$out/probes/w4a8/tpbuild/nz5_sum.asc" nz5_sum_fused
compile_roll "$root/probes/w4a8/ep8end.asc" ep8_sum
