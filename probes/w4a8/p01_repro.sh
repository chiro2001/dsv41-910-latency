#!/bin/bash
# Requires the common libraries from runner/build_910.sh --kernels-only.
set -eo pipefail
umask 077
ulimit -c 0
here=$(realpath "$(dirname "$0")")
if [[ ${1:-} == hybrid || ${1:-} == down || ${1:-} == balanced || ${1:-} == s4 ]]; then
    overlay=$(realpath "${2:?pass a PTOAS 0.86 overlay path}")
    export HYBRID_LIB="$here/../pypto910/libhybrid.so"
    export FRONT_LIB="$here/../pypto910/libfront.so"
    export DOWN_LIB="$here/../pypto910/libmixdown.so"
fi
cd "$here/../.."
source env/base.sh
source moe/vendor.sh
export PYTHONPATH=$PWD:${PYTHONPATH:-}
export ASCEND_RT_VISIBLE_DEVICES=${DIE:-0} OMP_NUM_THREADS=1 TASK_QUEUE_ENABLE=0
cd "$here"
python3 -c 'import sys; sys.exit(0 if __debug__ else "Enable Python assertions")'
out=$(mktemp -d "$here/repro.XXXXXX")
echo "Output $out"
measure() {
    local group=$1 name=$2
    shift 2
    python3 p0rank.py "$@" >"$out/$name.log" 2>&1 || { tail -24 "$out/$name.log";return 1; }
    grep '^{' "$out/$name.log" >"$out/$name.jsonl"
    {
        echo "$name"
        grep -E '^(initial GiB|banks |staged |checked |completed |switch |dispatch checks passed |owner |all outputs |mirrored |converted NZ |conversion checked |S4 staged )' "$out/$name.log"
    } >>"$out/${group}checks.txt"
    echo "Completed $name"
}
build_tp8() {
    bash slotbuild.sh
    bash narrow_build.sh
    bash s4build.sh
    bash w2build.sh
    bash flatbuild.sh
    bash qb8build.sh
    bash splitbuild.sh
    bash resbuild.sh
    bash tdbuild.sh
}

# keys, order and tag are supplied by the selected experiment.
paired_tp8() {
    local i j seed
    local -a modes
    local -a seeds=(831 2479) extra=()
    local -a layout=(--s4-width 144 --w2-width 640) controls=(direct narrow192x2)
    if [[ $tag == er ]]; then seeds=(9046 7341); controls=(direct); fi
    if [[ $tag == nd ]]; then seeds=(1239 7612); layout=(--modelslim-nz); controls=(direct); fi
    if [[ $tag == nr ]]; then seeds=(5278 6349); layout=(--modelslim-nz); controls=(direct); fi
    if [[ $tag == long ]]; then seeds=(3955 4409); extra=(--count 256 --chunk 32); fi
    for seed in "${seeds[@]}"; do
        if [[ $tag == er ]]; then
            if [[ $seed == 9046 ]]; then layout=(--ep 8 --stream-ep 4); else layout=(--ep 8 --stream-ep 6); fi
        fi
        modes=()
        for ((i=0;i<${#indices[@]};i++)); do
            if [[ $seed == "${seeds[0]}" ]]; then j=$i;else j=$((${#indices[@]}-1-i));fi
            modes+=("${keys[indices[j]]}")
        done
        for ((i=${#indices[@]}-1;i>=0;i--)); do modes+=("${modes[i]}+b");done
        measure "$tag" "${tag}rank$seed" --seed "$seed" "${extra[@]}" "${layout[@]}" --modes "${controls[@]}" "${modes[@]}" \
            --check-outputs "${keys[@]}" --profile "$out/${tag}trace$seed"
        python3 extract_timeline.py "$out/${tag}trace$seed" | tr -d '\r' > "$out/${tag}kernels$seed.csv"
    done
}
python3 prepare.py
python3 tpbuild.py
bash tpbuild/a3_stream_build.sh
bash tpbuild/a3_build.sh --candidate
bash mix_build.sh
bash wobuild.sh
bash gate_build.sh
bash join_build.sh
bash p1build.sh
bash epibuild.sh
modes=(direct wide avec2 rvec2 jpace wd2 wj2 wi22 wr22)
case "${1:-confirm}" in
    confirm|full)
        if [[ ${1:-} == full ]]; then
            # Two raw W4 layouts in CPU RAM need over 72 GiB plus framework memory.
            python3 p0build.py
            bash p0build/a3_stream_build.sh
            python3 p0.py
            measure p01 p0paired --packed --seed 831 --modes direct jpace ahead split
            measure p01 p1blocks --packed --seed 2479 --modes direct jpace rotate wide interleave avec0 avec1 avec2 avec3 jvec3
            measure p01 p1tail --seed 831 --modes direct tail interleave restore0 restore1 restore2 rvec0 rvec1 rvec2 avec2
        fi
        measure p01 p1confirm1 --seed 831 --modes "${modes[@]}" --profile "$out/p1ranktrace"
        python3 extract_timeline.py "$out/p1ranktrace" | tr -d '\r' > "$out/p1kernels.csv"
        measure p01 p1confirm2 --seed 2479 --modes "${modes[@]}"
        python3 verify_p01.py "$out"
        ;;
    slots)
        python3 p0build.py
        bash p0build/a3_stream_build.sh
        bash slotbuild.sh
        measure slot slots1 --seed 831 --packed --modes direct wide jpace wr22 slot10 slot20 slot01 slot02 slot11 slot22 slot12 slot21
        measure slot slots2 --seed 2479 --modes direct slot21 slot12 slot22 slot11 slot02 slot01 slot20 slot10 wr22 jpace wide slot00 slot02_b slot12_b slot22_b --check-outputs wr22 slot02 slot12 slot22 slot00 slot02_b slot12_b slot22_b
        python3 verify_slots.py "$out"
        ;;
    hybrid)
        bash slotbuild.sh
        (
            cd ../pypto910
            export PYTHONPATH="$overlay:$PYTHONPATH" PTOAS_BIN="$overlay/bin/ptoas"
            export PTODSL_CACHE_DIR="$out/rollcache" PTO_TARGET=a3
            mkdir -p "$PTODSL_CACHE_DIR"
            cd "$out"
            python3 "$here/../pypto910/rolling.py" > build_rolling.log
            python3 "$here/../pypto910/run_rolling.py" "$(tail -1 build_rolling.log)" > rolling_hw.log
            grep '^{' rolling_hw.log > rolling_hw.jsonl
            cd "$here/../pypto910"
            bash hybrid.sh
            bash front.sh
        )
        python3 front_check.py > "$out/frontsmoke.log" 2>&1
        grep '^front checked' "$out/frontsmoke.log" > "$out/hybridchecks.txt"
        for seed in 831 2479; do
            python3 pto_qkv.py "$seed" > "$out/hybrid$seed.log" 2>&1
            grep '^{' "$out/hybrid$seed.log" > "$out/hybrid$seed.jsonl"
            grep '^checked' "$out/hybrid$seed.log" >> "$out/hybridchecks.txt"
        done
        measure hybrid front831 --seed 831 --modes direct slot12 slot12_asc_early slot12_pto_early slot12_asc_front slot12_pto_front slot12_pto_overlap slot12_pto_serial slot12_pto_front+b slot12_asc_front+b slot12_pto_early+b slot12_asc_early+b slot12_b --check-outputs slot12 slot12_asc_front slot12_pto_front slot12_pto_early
        measure hybrid front2479 --seed 2479 --modes direct slot12_b slot12_asc_early+b slot12_pto_early+b slot12_asc_front+b slot12_pto_front+b slot12_pto_serial slot12_pto_overlap slot12_pto_front slot12_asc_front slot12_pto_early slot12_asc_early slot12 --check-outputs slot12 slot12_asc_front slot12_pto_front slot12_pto_early
        python3 verify_hybrid.py "$out"
        ;;
    narrow)
        bash slotbuild.sh
        bash narrow_build.sh
        python3 narrow.py > "$out/narrow_check.log" 2>&1
        grep '^narrow checked' "$out/narrow_check.log" > "$out/narrowchecks.txt"
        measure narrow narrow831 --seed 831 --modes direct slot12 narrow320x2 narrow192x2 narrow320x0 narrow192x0 narrow320x10 narrow192x10 narrow320x6 narrow192x6 narrow320x14 narrow192x14 narrow320x2+b narrow192x2+b slot12_b --check-outputs slot12 narrow320x2 narrow192x2 narrow320x10 narrow192x10
        measure narrow narrow2479 --seed 2479 --modes direct slot12_b narrow192x2+b narrow320x2+b narrow192x14 narrow320x14 narrow192x6 narrow320x6 narrow192x10 narrow320x10 narrow192x0 narrow320x0 narrow192x2 narrow320x2 slot12 --check-outputs slot12 narrow320x2 narrow192x2 narrow320x10 narrow192x10
        python3 verify_projection.py "$out" narrow
        ;;
    convert)
        bash slotbuild.sh
        bash narrow_build.sh
        measure converted converted3955 --convert --seed 3955 --modes direct slot12 narrow320x2 narrow192x2 narrow192x2+wait narrow192x2+wait+b slot12_b narrow320x2+b narrow192x2+b --check-outputs slot12 narrow320x2 narrow192x2 narrow192x2+wait --profile "$out/slimtrace"
        python3 extract_timeline.py "$out/slimtrace" | tr -d '\r' > "$out/slimkernels.csv"
        python3 verify_projection.py "$out" converted
        ;;
    stream-ep)
        bash epbuild.sh
        bash ep8build.sh
        bash nz8worker.sh ep8
        bash qb8build.sh
        bash compbuild.sh
        bash shortbuild.sh
        bash cp32build.sh
        bash wobbld.sh
        bash windowbuild.sh
        tag=er
        local_att=qb9+wb5+cmp4+sa2+cp9+win2
        keys=(ep0+qb9 ep1+qb9 ep2+qb9 ep0+qb9+wb5 ep2+qb9+wb5 "ep0+$local_att" "ep2+$local_att")
        indices=(6 2 1 5 3 4 0)
        paired_tp8
        python3 verify_ep8rank.py "$out"
        ;;
    sh|sx|win|long|nz|draft|resident)
        build_tp8
        bash compbuild.sh
        bash shortbuild.sh
        bash endbuild.sh
        bash cp32build.sh
        bash wobbld.sh
        bash dualbuild.sh
        bash sharebuild.sh
        python3 cporder.py > "$out/cporder.log" 2>&1
        python3 wborder.py > "$out/wborder.log" 2>&1
        b=s4_13x2+flat0x0+early+qb9+gs0+res12+td16+cmp4+sa2+end20+cp9+wb5
        if [[ $1 == nz || $1 == draft || $1 == resident ]]; then
            tag=nr
            bash windowbuild.sh
            bash nz8build.sh
            bash nz8worker.sh
            local_att=qb9+wb5+cmp4+sa2+cp9+win2
            if [[ $1 == resident ]]; then
                bash nz5build.sh
                bash nz_resident_build.sh
                python3 nz_resident_screen.py >"$out/screen.log" 2>&1 || { tail -24 "$out/screen.log"; exit 1; }
                sed -n 's/^NZSTAT //p' "$out/screen.log" >"$out/nz_resident_screen.jsonl"
                # Capture once in each order. The second run checks both copies in full.
                for seed in 4918 6591; do
                    order=(412 4 437 434)
                    if [[ $seed == 6591 ]]; then order=(434 437 4 412); fi
                    modes=()
                    for i in "${order[@]}"; do modes+=("nz$i+$local_att"); done
                    check=("${modes[@]}")
                    for i in 3 2 1 0; do modes+=("${modes[i]}+b"); done
                    if [[ $seed == 6591 ]]; then check=("${modes[@]}"); fi
                    measure nz_resident_ "nz_resident_$seed" --seed "$seed" --modelslim-nz --count 96 \
                        --modes direct "${modes[@]}" --check-outputs "${check[@]}"
                done
                python3 verify_nz_resident.py "$out"
                exit 0
            fi
            gate_nz=nz2+early+gs0+dg4+$local_att
            keys=(nz0 nz1 nz0+qb9+wb5 nz1+qb9+wb5 "nz1+$local_att" "$gate_nz" "$gate_nz+sh11x-1")
            indices=(6 2 4 1 3 5 0)
            if [[ $1 == draft ]]; then
                tag=nd
                bash nz5build.sh
                bash nz64build.sh
                for op in nz5 nz64; do
                    python3 "$op.py" > "$out/$op.log" 2>&1 || { tail -24 "$out/$op.log";exit 1; }
                    grep '^{' "$out/$op.log" > "$out/${op}screen.jsonl"
                done
                blend=nz5+early+gs0+dg4+$local_att
                keys=(nz1+qb9+wb5 nz3+qb9+wb5 "nz1+$local_att" "nz3+$local_att" "nz4+$local_att"
                      "$blend" "$blend+sh11x-1" "nz4+$local_att+sh11x-1")
                indices=(4 3 0 6 7 2 5 1)
                paired_tp8
                python3 verify_nz5.py "$out"
                exit 0
            fi
            paired_tp8
            python3 verify_nzrank.py "$out"
            exit 0
        fi
        if [[ $1 == long ]]; then
            tag=long
            bash windowbuild.sh
            before=${b%+cmp4*}
            keys=("$before" "$before+cmp4" "$before+cmp4+sa0+end20" "${b%+wb5}" "$b" "$b+dg4" "$b+dg4+win2" "$b+dg4+sh11x-1+win2" "$b+dg4+dh3x1+win2")
            indices=(6 3 8 1 7 5 2 4 0)
            paired_tp8
            python3 verify_long.py "$out"
            exit 0
        fi
        if [[ $1 == win ]]; then
            tag=win
            bash windowbuild.sh
            python3 window.py > "$out/window.log" 2>&1
            grep '^{' "$out/window.log" > "$out/winscreen.jsonl"
            grep '^window checked' "$out/window.log" > "$out/winchecks.txt"
            keys=("$b" "$b+dg4" "$b+dg4+win0" "$b+dg4+win2" "$b+dg4+sh11x-1+win2" "$b+dg4+dh3x1+win2" "$b+win2" "$b+dg1+win2")
            indices=(3 5 2 7 6 4 0 1)
            paired_tp8
            python3 verify_window.py "$out"
            exit 0
        fi
        if [[ $1 == sx ]]; then
            tag=sx
            keys=("$b" "$b+dg1" "$b+dg4" "$b+dg1+sh1x-1" "$b+dg1+sh7x-1" "$b+dg1+sh11x-1" "$b+dg1+sh-1x1" "$b+dg1+dh3x1" "$b+dh3x1" "$b+dg4+dh3x1")
            indices=(3 9 7 6 1 8 2 0 4 5)
            paired_tp8
            python3 verify_shared.py "$out" sx
            exit 0
        fi
        python3 dualgate.py > "$out/dualgate.log" 2>&1
        python3 share.py > "$out/share.log" 2>&1
        grep '^{' "$out/dualgate.log" > "$out/dgscreen.jsonl"
        grep '^{' "$out/share.log" > "$out/shscreen.jsonl"
        grep '^dual checked' "$out/dualgate.log" > "$out/shchecks.txt"
        grep '^shared checked' "$out/share.log" >> "$out/shchecks.txt"
        tag=sh
        keys=("$b" "$b+dg1" "$b+sh1x1" "$b+dg1+sh1x1" "$b+dg4+sh1x1" "$b+dg1+sh3x1" "$b+dg1+sh1x3" "$b+dg1+sh7x3" "$b+dg1+sh11x3")
        indices=(3 7 6 1 4 5 2 8 0)
        paired_tp8
        python3 verify_shared.py "$out" sh
        ;;
    rx)
        build_tp8
        bash compbuild.sh
        bash shortbuild.sh
        bash endbuild.sh
        bash cp32build.sh
        bash rxbuild.sh
        bash wobbld.sh
        python3 cporder.py > "$out/cporder.log" 2>&1
        python3 wborder.py > "$out/wborder.log" 2>&1
        python3 wob.py > "$out/wob.log" 2>&1
        python3 rollpair.py > "$out/rollpair.log" 2>&1
        grep '^{' "$out/wob.log" > "$out/wbscreen.jsonl"
        grep '^{' "$out/rollpair.log" > "$out/rxscreen.jsonl"
        grep '^WoB order checked' "$out/wborder.log" > "$out/rxchecks.txt"
        grep '^WoB checked' "$out/wob.log" >> "$out/rxchecks.txt"
        grep '^pair checked' "$out/rollpair.log" >> "$out/rxchecks.txt"
        b=s4_13x2+flat0x0+early+qb9+gs0+res12+td16+cmp4+sa2+end20+cp9
        tag=rx
        keys=("$b" "$b+wb5" "$b+rx11" "$b+wb5+rx11" "$b+wb1+rx11" "$b+wb9+rx10" "$b+wb5+rx10" "$b+wb1+rx19")
        indices=(3 7 1 6 5 2 4 0)
        paired_tp8
        python3 verify_pair.py "$out"
        ;;
    sr)
        build_tp8
        bash compbuild.sh
        bash shortbuild.sh
        bash endbuild.sh
        bash cp32build.sh
        python3 shortrot.py > "$out/shortrot.log" 2>&1
        python3 cporder.py > "$out/cporder.log" 2>&1
        python3 cp32.py > "$out/cp32.log" 2>&1
        grep '^{' "$out/shortrot.log" > "$out/srscreen.jsonl"
        grep '^{' "$out/cp32.log" > "$out/fp32screen.jsonl"
        grep '^short checked' "$out/shortrot.log" > "$out/srchecks.txt"
        grep '^order checked' "$out/cporder.log" >> "$out/srchecks.txt"
        grep '^initial ' "$out/cp32.log" >> "$out/srchecks.txt"
        c=s4_13x2+flat0x0+early+qb9+gs0+res12+td16+cmp4
        b=$c+sa0+end20
        r=$c+sa1+end20
        tag=sr
        keys=("$b" "$r" "$b+cp9" "$r+cp9" "$r+cp6" "$c+sa2+end20+cp9" "$r+cp2")
        indices=(3 1 2 4 6 5 0)
        paired_tp8
        python3 verify_rotation.py "$out"
        ;;
    sa)
        build_tp8
        bash compbuild.sh
        bash shortbuild.sh
        bash endbuild.sh
        python3 shortkv.py > "$out/shortkv.log" 2>&1
        python3 flatend.py > "$out/flatend.log" 2>&1
        grep '^{' "$out/shortkv.log" > "$out/sascreen.jsonl"
        grep '^{' "$out/flatend.log" > "$out/endscreen.jsonl"
        grep '^short checked' "$out/shortkv.log" > "$out/sachecks.txt"
        grep '^end checked' "$out/flatend.log" >> "$out/sachecks.txt"
        b=s4_13x2+flat0x0+early+qb9+gs0+res12+td16+cmp4
        tag=sa
        keys=("$b" "$b+sa0" "$b+end20" "$b+sa0+end20" "$b+sa0+end12" "$b+sa0+end17")
        indices=(3 2 1 5 4 0)
        paired_tp8
        python3 verify_short.py "$out"
        ;;
    cp)
        build_tp8
        bash compbuild.sh
        python3 compressed.py > "$out/compressed.log" 2>&1
        grep '^{' "$out/compressed.log" > "$out/cpscreen.jsonl"
        grep '^publish checked' "$out/compressed.log" > "$out/cpchecks.txt"
        b=s4_13x2+flat0x0+early+qb9+gs0+res12+td16
        tag=cp
        keys=("$b" "$b+cmp4" "$b+cmp4+kv" "$b+kv")
        indices=(1 2 3 0)
        paired_tp8
        python3 verify_compressed.py "$out"
        ;;
    td)
        build_tp8
        bash tdmixbuild.sh
        python3 token_down.py > "$out/token_down.log" 2>&1
        python3 tdmix.py > "$out/tdmix.log" 2>&1
        grep '^{' "$out/token_down.log" > "$out/tdscreen.jsonl"
        grep '^{' "$out/tdmix.log" > "$out/tdmixed.jsonl"
        grep '^down checked' "$out/token_down.log" > "$out/tdchecks.txt"
        grep '^mixed checked' "$out/tdmix.log" >> "$out/tdchecks.txt"
        b=s4_13x2+flat0x0+early+qb9+gs0+res12
        keys=("$b" "$b+td0" "$b+td3" "$b+tm5" "$b+td16" "$b+td19" "$b+tm25")
        for seed in 831 2479; do
            order=()
            indices=(5 2 6 1 3 4 0)
            if [[ $seed == 2479 ]]; then indices=(0 4 3 1 6 2 5);fi
            for i in "${indices[@]}"; do order+=("${keys[i]}");done
            for i in 6 5 4 3 2 1 0; do order+=("${order[i]}+b");done
            measure td "tdrank$seed" --seed "$seed" --s4-width 144 --w2-width 640 --modes direct narrow192x2 "${order[@]}" \
                --check-outputs "${keys[@]}" --profile "$out/tdtrace$seed"
            python3 extract_timeline.py "$out/tdtrace$seed" | tr -d '\r' > "$out/tdkernels$seed.csv"
        done
        python3 verify_down.py "$out"
        ;;
    res)
        bash slotbuild.sh
        bash narrow_build.sh
        bash s4build.sh
        bash w2build.sh
        bash flatbuild.sh
        bash qb8build.sh
        bash splitbuild.sh
        bash resbuild.sh
        bash inversebuild.sh
        python3 resident.py > "$out/resident.log" 2>&1
        python3 wo_inverse.py > "$out/wo_inverse.log" 2>&1
        grep '^{' "$out/resident.log" > "$out/resscreen.jsonl"
        grep '^{' "$out/wo_inverse.log" > "$out/invscreen.jsonl"
        grep '^resident checked' "$out/resident.log" > "$out/reschecks.txt"
        grep '^inverse checked' "$out/wo_inverse.log" >> "$out/reschecks.txt"
        b=s4_13x2+flat0x0+early+qb9+gs0
        keys=("$b" "$b+res1" "$b+res12" "$b+res13" "$b+res15" "$b+res13+inv11")
        for seed in 831 2479; do
            order=()
            indices=(3 4 2 5 1 0)
            if [[ $seed == 2479 ]]; then indices=(0 1 5 2 4 3);fi
            for i in "${indices[@]}"; do order+=("${keys[i]}");done
            for i in 5 4 3 2 1 0; do order+=("${order[i]}+b");done
            measure res "resrank$seed" --seed "$seed" --s4-width 144 --modes direct narrow192x2 "${order[@]}" \
                --check-outputs "${keys[@]}" --profile "$out/restrace$seed"
            python3 extract_timeline.py "$out/restrace$seed" | tr -d '\r' > "$out/reskernels$seed.csv"
        done
        python3 verify_resident.py "$out"
        ;;
    gs)
        bash slotbuild.sh
        bash narrow_build.sh
        bash s4build.sh
        bash w2build.sh
        bash flatbuild.sh
        bash qb8build.sh
        bash splitbuild.sh
        python3 splitgate.py > "$out/splitgate.log" 2>&1
        grep '^{' "$out/splitgate.log" > "$out/gsscreen.jsonl"
        grep '^split checked' "$out/splitgate.log" > "$out/gschecks.txt"
        b=s4_13x2+flat0x0+early+qb9
        keys=("$b" "$b+gs0" "$b+gs4" "$b+gs6")
        for seed in 831 2479; do
            order=("${keys[@]}")
            if [[ $seed == 2479 ]]; then order=("$b+gs6" "$b+gs4" "$b+gs0" "$b");fi
            for i in 3 2 1 0; do order+=("${order[i]}+b");done
            measure gs "gsrank$seed" --seed "$seed" --s4-width 144 --modes direct narrow192x2 "${order[@]}" \
                --check-outputs "${keys[@]}" --profile "$out/gstrace$seed"
            python3 extract_timeline.py "$out/gstrace$seed" | tr -d '\r' > "$out/gskernels$seed.csv"
        done
        python3 compare_rank.py "$out"
        ;;
    qb)
        bash slotbuild.sh
        bash narrow_build.sh
        bash s4build.sh
        bash w2build.sh
        bash flatbuild.sh
        bash qb8build.sh
        python3 qb8.py > "$out/qb8.log" 2>&1
        grep '^{' "$out/qb8.log" > "$out/qbscreen.jsonl"
        grep '^qb8 checked' "$out/qb8.log" > "$out/qbchecks.txt"
        TASK_QUEUE_ENABLE=1 PYTHONPATH="$here/../../runner:$PYTHONPATH" python3 ../../qkv/check_query.py > "$out/qworker.log" 2>&1
        grep '^{' "$out/qworker.log" > "$out/qbworker.jsonl"
        measure qb qbrank831 --seed 831 --s4-width 144 --modes direct narrow192x2 s4_13x2+flat0x0+early+qb6 s4_13x2+flat0x0+early+qb1 s4_13x2+flat0x0+early s4_13x2+flat0x0+early+qb9 s4_13x2+flat0x0+early+qb7 s4_13x2+flat0x0+early+qb7+b s4_13x2+flat0x0+early+qb9+b s4_13x2+flat0x0+early+b s4_13x2+flat0x0+early+qb1+b s4_13x2+flat0x0+early+qb6+b --check-outputs s4_13x2+flat0x0+early s4_13x2+flat0x0+early+qb1 s4_13x2+flat0x0+early+qb6 s4_13x2+flat0x0+early+qb7 s4_13x2+flat0x0+early+qb9 --profile "$out/qbtrace831"
        measure qb qbrank2479 --seed 2479 --s4-width 144 --modes direct narrow192x2 s4_13x2+flat0x0+early+qb7 s4_13x2+flat0x0+early+qb9 s4_13x2+flat0x0+early s4_13x2+flat0x0+early+qb1 s4_13x2+flat0x0+early+qb6 s4_13x2+flat0x0+early+qb6+b s4_13x2+flat0x0+early+qb1+b s4_13x2+flat0x0+early+b s4_13x2+flat0x0+early+qb9+b s4_13x2+flat0x0+early+qb7+b --check-outputs s4_13x2+flat0x0+early s4_13x2+flat0x0+early+qb1 s4_13x2+flat0x0+early+qb6 s4_13x2+flat0x0+early+qb7 s4_13x2+flat0x0+early+qb9 --profile "$out/qbtrace2479"
        for seed in 831 2479; do
            python3 extract_timeline.py "$out/qbtrace$seed" | tr -d '\r' > "$out/qbkernels$seed.csv"
        done
        python3 verify_qb.py "$out"
        ;;
    flat)
        bash slotbuild.sh
        bash narrow_build.sh
        bash s4build.sh
        bash w2build.sh
        bash flatbuild.sh
        python3 w2screen.py > "$out/w2quick.log" 2>&1
        grep '^{' "$out/w2quick.log" > "$out/w2screen.jsonl"
        grep -E '^(w2 checked|screen checked)' "$out/w2quick.log" > "$out/flatchecks.txt"
        python3 flat.py > "$out/flatcheck.log" 2>&1
        grep '^flat checked' "$out/flatcheck.log" >> "$out/flatchecks.txt"
        measure flat flatrank831 --seed 831 --s4-width 144 --modes direct narrow192x2 s4_13x2 s4_13x2+w21x8 s4_13x2+flat1x0 s4_13x2+flat0x0 s4_13x2+flat0x0+early s4_13x2+early s4_13x2+early+b s4_13x2+flat0x0+early+b s4_13x2+flat0x0+b s4_13x2+flat1x0+b s4_13x2+w21x8+b s4_13x2+b --check-outputs s4_13x2 s4_13x2+w21x8 s4_13x2+flat1x0 s4_13x2+flat0x0 s4_13x2+flat0x0+early s4_13x2+early
        measure flat flatrank2479 --seed 2479 --s4-width 144 --modes direct narrow192x2 s4_13x2+early+b s4_13x2+flat0x0+early+b s4_13x2+flat0x0+b s4_13x2+flat1x0+b s4_13x2+w21x8+b s4_13x2+b s4_13x2 s4_13x2+w21x8 s4_13x2+flat1x0 s4_13x2+flat0x0 s4_13x2+flat0x0+early s4_13x2+early --check-outputs s4_13x2 s4_13x2+w21x8 s4_13x2+flat1x0 s4_13x2+flat0x0 s4_13x2+flat0x0+early s4_13x2+early --profile "$out/flattrace"
        python3 extract_timeline.py "$out/flattrace" | tr -d '\r' > "$out/flatkernels.csv"
        measure flat flatrank3955 --seed 3955 --s4-width 144 --modes direct narrow192x2 s4_13x2+flat0x0+early s4_13x2 s4_13x2+early s4_13x2+flat0x2+early s4_13x2+flat2x0+early s4_13x2+flat1x0+early s4_13x2+flat0x0+early+kv s4_13x2+flat0x0+early+kv+b s4_13x2+flat1x0+early+b s4_13x2+flat2x0+early+b s4_13x2+flat0x2+early+b s4_13x2+early+b s4_13x2+b s4_13x2+flat0x0+early+b --check-outputs s4_13x2 s4_13x2+early s4_13x2+flat0x0+early s4_13x2+flat0x0+early+kv s4_13x2+flat0x2+early s4_13x2+flat2x0+early s4_13x2+flat1x0+early --profile "$out/flatbesttrace"
        python3 extract_timeline.py "$out/flatbesttrace" | tr -d '\r' > "$out/flatbestkernels.csv"
        python3 verify_flat.py "$out"
        ;;
    s4)
        (
            cd "$out"
            export PYTHONPATH="$overlay:$PYTHONPATH" PTOAS_BIN="$overlay/bin/ptoas"
            export PTODSL_CACHE_DIR="$out/s4build/ptocache"
            mkdir -p "$PTODSL_CACHE_DIR"
            for arch in a2 a3; do
                PTO_TARGET=$arch python3 "$here/../pypto910/s4_probe.py"
            done | grep '^{' > s4asm.jsonl
            python3 "$here/../pypto910/run_s4.py" | grep '^{' > s4hw.jsonl
        )
        bash slotbuild.sh
        bash narrow_build.sh
        bash s4build.sh
        python3 s4mm.py > "$out/s4smoke.log" 2>&1
        python3 s4screen.py > "$out/s4screen.log" 2>&1
        grep '^s4 checked' "$out/s4smoke.log" > "$out/s4checks.txt"
        grep '^screen checked' "$out/s4screen.log" >> "$out/s4checks.txt"
        grep '^{' "$out/s4screen.log" > "$out/s4screen.jsonl"
        measure s4 s4rank831 --seed 831 --s4-width 144 --modes direct narrow192x2 s4_0x2 s4_1x2 s4_1x2+b s4_0x2+b narrow192x2+b s4_12x2 s4_13x2 s4_12x0 s4_13x0 s4_13x0+b s4_12x0+b s4_13x2+b s4_12x2+b --check-outputs narrow192x2 s4_0x2 s4_1x2 s4_12x2 s4_13x2 s4_12x0 s4_13x0
        measure s4 s4rank2479 --seed 2479 --s4-width 144 --modes direct narrow192x2+b s4_0x2+b s4_1x2+b s4_1x2 s4_0x2 narrow192x2 s4_12x2+b s4_13x2+b s4_12x0+b s4_13x0+b s4_13x0 s4_12x0 s4_13x2 s4_12x2 --check-outputs narrow192x2 s4_0x2 s4_1x2 s4_12x2 s4_13x2 s4_12x0 s4_13x0 --profile "$out/s4trace"
        python3 extract_timeline.py "$out/s4trace" | tr -d '\r' > "$out/s4kernels.csv"
        python3 verify_s4.py "$out"
        ;;
    balanced|down)
        bash slotbuild.sh
        bash narrow_build.sh
        (
            cd ../pypto910
            export PYTHONPATH="$overlay:$PYTHONPATH" PTOAS_BIN="$overlay/bin/ptoas"
            bash hybrid.sh
            if [[ $1 == down ]]; then bash down.sh; fi
        )
        if [[ $1 == balanced ]]; then
            measure balanced balanced3955 --seed 3955 --modes direct narrow192x2 narrow192x2+asc narrow192x2+pto narrow192x2+pto+b narrow192x2+asc+b narrow192x2+b narrow192x2+asc+c narrow192x2+c narrow192x2+pto+c narrow192x2+pto+d narrow192x2+d narrow192x2+asc+d --check-outputs narrow192x2 narrow192x2+asc narrow192x2+pto
            python3 verify_projection.py "$out" balanced
            exit 0
        fi
        python3 mixdown.py > "$out/downcheck.log" 2>&1
        grep '^mixdown checked' "$out/downcheck.log" > "$out/downchecks.txt"
        measure down down831 --seed 831 --modes direct slot12 narrow320x2 narrow320x2+wait narrow320x2+d0 narrow320x2+d1 narrow320x2+d2 narrow320x2+pto narrow320x2+pto+d2 narrow320x2+pto+d2+b narrow320x2+pto+b narrow320x2+d2+b narrow320x2+d1+b narrow320x2+d0+b narrow320x2+wait+b narrow320x2+b slot12_b --check-outputs narrow320x2 narrow320x2+d0 narrow320x2+d1 narrow320x2+d2 narrow320x2+pto+d2
        measure down down2479 --seed 2479 --modes direct slot12_b narrow320x2+b narrow320x2+wait+b narrow320x2+d0+b narrow320x2+d1+b narrow320x2+d2+b narrow320x2+pto+b narrow320x2+pto+d2+b narrow320x2+pto+d2 narrow320x2+pto narrow320x2+d2 narrow320x2+d1 narrow320x2+d0 narrow320x2+wait narrow320x2 slot12 --check-outputs narrow320x2 narrow320x2+d0 narrow320x2+d1 narrow320x2+d2 narrow320x2+pto+d2
        python3 verify_projection.py "$out" down
        ;;
    ep)
        bash epbuild.sh
        modes=(direct t128x256 t192x512 t256x1024 t384x512 t384x1024 i256x512 i384x1024)
        for run in 1 2; do
            seed=831
            if [[ $run == 2 ]]; then seed=2479; fi
            measure ep epfour$run --ep 4 --seed "$seed" --modes "${modes[@]}"
            measure ep epeight$run --ep 8 --seed "$seed" --modes "${modes[@]}"
        done
        python3 verify_ep.py "$out"
        ;;
    *) echo 'Use confirm, full, ep, hybrid, narrow, convert, balanced, down, s4, flat, qb, gs, res, td, cp, sa, sr, rx, sh, sx, win, long, nz, draft, resident, stream-ep or slots' >&2; exit 2 ;;
esac
