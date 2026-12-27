#!/usr/bin/env bash
# Select the same SwiGLU operator as a bootstrapped vLLM process.
set -euo pipefail
cd "$(dirname "$0")"
: "${ASCEND_RT_VISIBLE_DEVICES:?select one visible DIE for check, or two SIO peers for gate/joint}"
export VLLM_ASCEND_DIR="${VLLM_ASCEND_DIR:-/vllm-workspace/vllm-ascend/vllm_ascend}"
vendor="$VLLM_ASCEND_DIR/_cann_ops_custom/vendors/custom_transformer"
test -d "$vendor/op_api/lib" || { echo "Missing vLLM-Ascend custom_transformer vendor library" >&2; exit 2; }
export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$vendor/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TASK_QUEUE_ENABLE=0
case "${1:-check}" in
    check) exec timeout -k 10s 150s python3 -Bu check_inline.py ;;
    gate|joint) exec timeout -k 10s 150s python3 -Bu paired.py --suite "$1" ;;
    *) echo "Usage: bash inline.sh [check|gate|joint]" >&2; exit 2 ;;
esac
