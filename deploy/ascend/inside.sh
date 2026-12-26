#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
umask 022
if [[ $1 == help ]]; then echo "Use bench8.sh on the host"; exit 0; fi
if [[ -z ${ASCEND_HOME_PATH:-} ]] || ! command -v bisheng >/dev/null; then
    for candidate in /usr/local/Ascend/{ascend-toolkit,nnal/atb,cann}/set_env.sh; do
        if [[ -f $candidate ]]; then source "$candidate"; fi
    done
fi
: "${ASCEND_HOME_PATH:?CANN environment unavailable}"
export PYTHONDONTWRITEBYTECODE=1
export VLLM_ASCEND_DIR=${VLLM_ASCEND_DIR:-/vllm-workspace/vllm-ascend/vllm_ascend}
source env/base.sh
source moe/vendor.sh
export PYTHONPATH="$PWD/runner:$PWD:$PWD/deploy/ascend:${PYTHONPATH:-}"
if [[ $1 == micro ]]; then
    shift
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
    exec python3 -u deploy/ascend/micro910.py "$@"
fi
if [[ $1 == wo-check ]]; then
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 bash qkv/build_wo8.sh
    exec python3 -u qkv/check_wo8.py --mixed --allow-native --summary-only
fi
if [[ $1 == paged-check ]]; then
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 bash qkv/build_paged.sh
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
    exec python3 -u deploy/ascend/paged_check.py
fi
if [[ $1 == build ]]; then
    python3 -c 'import importlib.metadata as m; print({k:m.version(k) for k in ("torch","torch-npu","vllm","vllm-ascend")})'
    if [[ $2 == 1 ]]; then
        export TORCH_DEVICE_BACKEND_AUTOLOAD=0
        test -r "$HC/hc_pre_cube_compute.h" || { echo "Missing $HC/hc_pre_cube_compute.h"; exit 1; }
        for d in mhc mhc/exact/fast qkv; do bash "$d/build.sh"; done
        bash qkv/build_wo8.sh
        if [[ ${6:-0} == 1 ]]; then bash qkv/build_share8.sh; fi
        if [[ ${7:-0} == 1 ]]; then bash qkv/build_boundary.sh "${9:-0}" "${10:-0}"; fi
        if [[ ${8:-0} == 1 ]]; then bash qkv/build_paged.sh; fi
    fi
    if [[ ${3:-0} == 1 ]]; then
        bash probes/w4a8/nz8build.sh
        bash probes/w4a8/nz8worker.sh
        if [[ ${10:-0} == 1 && ${9:-0} == 1 ]]; then
            bash probes/w4a8/nz_resident_build.sh
            bash probes/w4a8/nz8worker.sh resident
            if [[ ${11:-0} == 1 ]]; then
                bash probes/w4a8/core20build.sh
                bash probes/w4a8/nz8worker.sh core20
                bash probes/w4a8/nz8worker.sh side6
            fi
        fi
        if [[ ${4:-0} == 1 ]]; then
            bash probes/w4a8/nz5build.sh
            bash probes/w4a8/nz8worker.sh draft
        fi
    fi
    if [[ ${5:-0} == 1 ]]; then
        bash probes/w4a8/ep8build.sh
        bash probes/w4a8/nz8worker.sh ep8
        if [[ ${11:-0} == 1 ]]; then
            bash probes/w4a8/ep8build.sh 20
            bash probes/w4a8/nz8worker.sh ep20
        fi
    fi
    exit 0
fi
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_DISABLE_COMPILE_CACHE=1 VLLM_CACHE_ROOT=$PWD/cache/vllm
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=256 HCCL_CONNECT_TIMEOUT=1200 VLLM_ENGINE_READY_TIMEOUT_S=36000
if [[ $1 == comm-check ]]; then
    exec python3 -u deploy/ascend/comm910.py --compare "${DSV41_COMM_COMPARE:-expansion}" --output /results/comm.json
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
unset LX_PATCH LX_QB_ROPE LX_WO8 LX_NZ8 LX_NZ5 LX_STREAM_EP LX_TP8_W2_PAD LX_EP_OVERLAP LX_TP_OVERLAP LX_TAIL
for flag in "$@"; do
    if [[ $flag == --operators && $1 != check ]]; then
        python3 -u deploy/ascend/engine.py "$@"
        # Daemon workers cannot spawn CANN's offline parser.
        exec python3 -u deploy/ascend/operators.py /results
    fi
done
exec python3 -u deploy/ascend/engine.py "$@"
