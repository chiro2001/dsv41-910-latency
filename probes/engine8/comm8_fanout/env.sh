# Activate the local Python 3.12/CANN runtime before sourcing this file.
: "${ASCEND_HOME_PATH:?Source the CANN environment first}"
export ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TMPDIR="$ROOT/tmp" XDG_CACHE_HOME="$ROOT/cache"
export TRITON_CACHE_DIR="$ROOT/cache/triton" ASCEND_CACHE_PATH="$ROOT/cache/ascend"
export TORCH_EXTENSIONS_DIR="$ROOT/cache/torch_extensions" ASCEND_WORK_PATH="$ROOT/cache"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}" PYTHONDONTWRITEBYTECODE=1
export TASK_QUEUE_ENABLE=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
