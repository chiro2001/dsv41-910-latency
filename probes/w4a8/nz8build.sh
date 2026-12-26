#!/bin/bash
set -eu
cd "$(dirname "$0")"
case ${1:-full} in
    full|generate)
        python3 p1vec.py
        python3 nz8gen.py
        if [[ ${1:-} == generate ]]; then exit 0; fi ;;
    prepared) test -s tpbuild/nz8_up.asc ;;
    *) echo "Invalid source generation mode" >&2; exit 2 ;;
esac
bisheng -x asc --npu-arch=dav-2201 -O3 -fPIC -std=c++17 -shared -I"$PWD" -I../../moe -I../pypto910 \
    -I"$ASCEND_HOME_PATH/include" tpbuild/nz8_{quant,up,act,down,sum}.asc token_down.asc flatend.asc \
    -o libnz8.tmp -L"$ASCEND_HOME_PATH/lib64" -lascendcl -lruntime
mv libnz8.tmp libnz8.so
