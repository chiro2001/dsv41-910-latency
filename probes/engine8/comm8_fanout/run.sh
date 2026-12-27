#!/usr/bin/env bash
set -eo pipefail
umask 077
ulimit -c 0
cd "$(dirname "$0")"
source env.sh
name=${1:?specify a new run name}
probe=${2:-bench.py}
case "$probe" in bench.py|fault.py|credit_fault.py) ;; *) exit 2 ;; esac
[[ "$name" =~ ^[A-Za-z0-9_]+$ && ! -e "$name" && ! -e "$name.log" ]] || exit 3
: "${DIES:?Set DIES to the two approved physical device indices}"
[[ "$DIES" =~ ^[0-9]+,[0-9]+$ ]] || exit 4
export ASCEND_RT_VISIBLE_DEVICES="$DIES"
# The host allocation must already cover both peers. This probe also requires
# the visible container to have no active NPU workloads before starting.
inventory=$(npu-smi info)
grep -q 'No running processes' <<<"$inventory" || exit 17
if grep -Eq '^\|[[:space:]]*[0-9]+[[:space:]]+[0-9]+[[:space:]]*\|[[:space:]]*[0-9]+[[:space:]]' <<<"$inventory"; then exit 17; fi
timeout -k 15 600 python -u "$probe" "$name" >"$name.log" 2>&1 || {
    echo 'Probe failed. Inspect the private log locally.' >&2
    exit 1
}
grep -E '^PASS' "$name.log"
