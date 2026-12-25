#!/usr/bin/env bash
# Offline code generation only. Source the CANN environment before running.
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")" && pwd)
overlay=$(cd "${1:?Pass the path to the isolated PTOAS 0.86 installation}" && pwd)
out=$(mktemp -d "$PWD/pto-compare.XXXXXXXX")
printf 'Build directory %s\n' "$out"
for variant in system overlay; do
    (
        if [[ "$variant" == overlay ]]; then
            export PYTHONPATH="$overlay:${PYTHONPATH:-}"
            export PTOAS_BIN="$overlay/bin/ptoas"
        else
            export PTOAS_BIN="$(command -v ptoas)"
        fi
        "$PTOAS_BIN" --version
        python3 -c 'from ptodsl import pto; print(pto.__file__)'
        for target in a2 a3; do
            folder="$out/$variant-$target"
            mkdir "$folder"
            cd "$folder"
            export PTODSL_CACHE_DIR="$folder/cache" PTO_TARGET="$target"
            python3 "$root/rolling.py"
            grep -Fq "pto.target_arch = \"$target\"" rolling_step.pto
            grep -Fq 'scf.for' rolling_step.pto
            msobjdump --sass cache/*/kernel.o > asm.txt
            sed -n '/Disassembly of section .text:/,$p' asm.txt > machine.txt
            for instr in '<rolling_step_mix_aic>:' '<rolling_step_mix_aiv>:' MOV_OUT_TO_L1 MMAD.s8 VADD.s32 SET_CROSS_CORE WAIT_FLAG_DEV JUMP; do
                grep -Fq "$instr" machine.txt || { echo "Missing $instr" >&2; exit 1; }
            done
            sha256sum machine.txt
        done
    )
done
for target in a2 a3; do
    if cmp -s "$out/system-$target/machine.txt" "$out/overlay-$target/machine.txt"; then
        printf '%s identical disassembly\n' "$target"
    else
        printf '%s differs, inspect both machine.txt files\n' "$target"
    fi
done
