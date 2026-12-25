#!/usr/bin/env bash
set -eu
: "${ASCEND_RT_VISIBLE_DEVICES:?Set the assigned single physical DIE}"
case "$ASCEND_RT_VISIBLE_DEVICES" in *,*) echo 'Expected one device' >&2; exit 1;; esac
cd "$(dirname "$0")/.."
mkdir -p .cache .tmp
export TMPDIR="$PWD/.tmp" XDG_CACHE_HOME="$PWD/.cache" ASCEND_WORK_PATH="$PWD/.cache"
export TRITON_CACHE_DIR="$PWD/.cache/triton" PYTHONPYCACHEPREFIX="$PWD/.cache/pycache"
export ASCEND_CUSTOM_OPP_PATH=/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
export PYTHONPATH="$PWD/../..:$PWD/..:${PYTHONPATH:-}"
exec python3 -u -B -m mhc.exact.fast.probe --modes 204 --bench 204 --strict 204 "$@"
