#!/usr/bin/env bash
# Pure CPU. Each test launches exactly one simulated core at a time.
set -eu
cd "$(dirname "$0")/.."
: "${ASCEND_HOME_PATH:?Source CANN first}"
mkdir -p .tmp .cache/home
export TMPDIR="$PWD/.tmp" XDG_CACHE_HOME="$PWD/.cache" HOME="$PWD/.cache/home"
export ASCEND_WORK_PATH="$PWD/.cache" ASCEND_SLOG_PRINT_TO_STDOUT=1
export LD_LIBRARY_PATH="$ASCEND_HOME_PATH/tools/tikicpulib/lib64:${LD_LIBRARY_PATH:-}"
cd build/icpu
ulimit -c 0
./compare >compare.log 2>&1 || { tail -25 compare.log; exit 1; }
grep -E '^projection=' compare.log
case "${TOKENS:-6}" in
    6) pipeline=pipeline ;;
    5) pipeline=pipeline5 ;;
    *) echo "Expected TOKENS=5 or TOKENS=6" >&2; exit 1 ;;
esac
for seed in "${@:-89267}"; do
    ./"$pipeline" "$seed" "${PACKED:-0}" >"$pipeline-$seed.log" 2>&1 || { tail -25 "$pipeline-$seed.log"; exit 1; }
    grep -E '^(check|norm=)' "$pipeline-$seed.log"
done
