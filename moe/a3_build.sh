#!/usr/bin/env bash
# Run under the same Python/CANN environment as runner/run.sh.
set -euo pipefail
cd "$(dirname "$0")"
root="${ASCEND_HOME_PATH:?Source the CANN environment first}"
build="$PWD/a3build"
mkdir -p "$build" "$PWD/tmp" "$PWD/cache"
export TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/cache"
site=$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
pyinc=$(python3 -c 'import sysconfig; print(sysconfig.get_path("include"))')
torch="$site/torch"
npu="$site/torch_npu"
abi=$(TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -c 'import torch; print(int(torch.compiled_with_cxx11_abi()))')
target=moe
kernels=(kernels)
binding=a3_binding
case "${1-}" in
    --memory) target=memory; kernels=(cube vector); binding=a3_sparse_binding ;;
    --candidate) target=candidate; kernels=(cube vector); binding=a3_sparse_binding ;;
    --sparse) target=sparse; kernels=(cube vector); binding=a3_sparse_binding ;;
    "") ;;
    *) echo "Usage: bash a3_build.sh [--sparse]" >&2; exit 2 ;;
esac
obj=()
for src in "${kernels[@]}"; do
    name="a3_${src}.asc"
    object="$build/$src.o"
    key="$(cksum "$name" a3_nibbles.h) $root"
    if [[ ! -f "$object" || "$key" != "$(cat "$object.key" 2>/dev/null || true)" ]]; then
        bisheng -xasc --npu-arch=dav-2201 -std=c++17 -O3 -fPIC \
            -I"$root/asc/include" -I"$root/include" -I"$root/include/ascendc/basic_api" \
            -I"$root/asc" -I"$root/asc/include/adv_api" -c "$name" -o "$object"
        echo "$key" >"$object.key"
    fi
    obj+=("$object")
done
bind_key="$(cksum "$binding.cpp") $abi $site $root"
if [[ ! -f "$build/$binding.o" || "$bind_key" != "$(cat "$build/$binding.key" 2>/dev/null || true)" ]]; then
    g++ -std=c++20 -O2 -fPIC -D_GLIBCXX_USE_CXX11_ABI="$abi" \
        -I"$pyinc" -I"$torch/include" -I"$torch/include/torch/csrc/api/include" \
        -I"$npu/include" -I"$root/include" -c "$binding.cpp" -o "$build/$binding.o"
    echo "$bind_key" >"$build/$binding.key"
fi
out="$build/liblx_a3_$target.so"
g++ -shared -Wl,-z,defs "${obj[@]}" "$build/$binding.o" \
    -L"$torch/lib" -L"$npu/lib" -L"$root/lib64" \
    -Wl,-rpath,"$torch/lib:$npu/lib:$root/lib64" \
    -ltorch_npu -ltorch -ltorch_cpu -lc10 -lascendc_runtime -lascendcl -lruntime -lprofapi -lmmpa -lunified_dlog -lc_sec -ldl \
    -o "$out.tmp"
mv -f "$out.tmp" "$out"
echo "Built $out"
