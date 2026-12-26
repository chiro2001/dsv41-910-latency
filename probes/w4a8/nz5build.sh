#!/bin/bash
set -eu
cd "$(dirname "$0")"
case ${1:-full} in
    full)
        python3 p1vec.py
        python3 nz8gen.py ;;
    prepared) test -s tpbuild/nz8_up.asc ;;
    *) echo "Invalid source generation mode" >&2; exit 2 ;;
esac
python3 nz5gen.py
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared -I"$PWD" -I../../moe -I../pypto910 \
    -I"$ASCEND_HOME_PATH/include" tpbuild/nz5_{quant,up,act,down,pad,sum}.asc \
    -o libnz5.tmp -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
mv libnz5.tmp libnz5.so
