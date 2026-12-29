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
    fi
    shift
    exec python3 -u deploy/ascend/build910.py "$@" --jobs "${BUILD_JOBS:-6}"
fi
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_DISABLE_COMPILE_CACHE=1 VLLM_CACHE_ROOT=$PWD/cache/vllm
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=256 HCCL_CONNECT_TIMEOUT=1200 VLLM_ENGINE_READY_TIMEOUT_S=36000
if [[ $1 == quick-check ]]; then
    export OMP_NUM_THREADS=1
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    exec python3 -B -m torch.distributed.run --standalone --nproc-per-node="$2" deploy/ascend/quick910.py --world "$2" --soc "$3" "${@:4}"
fi
if [[ $1 == comm-check ]]; then
    exec python3 -u deploy/ascend/comm910.py --world "${2:-8}" --compare "${DSV41_COMM_COMPARE:-expansion}" --output /results/comm.json
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
unset LX_PATCH LX_QB_ROPE LX_WO8 LX_NZ8 LX_NZ5 LX_STREAM_EP LX_TP8_W2_PAD LX_EP_OVERLAP LX_TP_OVERLAP LX_TAIL
if [[ $1 == shard-prepare ]]; then
    shift
    case "$1" in 1|2|4) physical=$1 ;; *) exit 2 ;; esac
    shift
    mkdir -p cache/{ascend,torch_extensions,triton,vllm}
    export PYTHONPATH="$PWD/probes/engine8:$PYTHONPATH"
    exec python3 -B -u probes/engine8/run.py "$physical" --model /weights --reject --prepare-output /results "$@"
fi
for flag in "$@"; do
    if [[ $flag == --operators && $1 != check ]]; then
        python3 -u deploy/ascend/engine.py "$@"
        # Daemon workers cannot spawn CANN's offline parser.
        exec python3 -u deploy/ascend/operators.py /results
    fi
done
exec python3 -u deploy/ascend/engine.py "$@"
