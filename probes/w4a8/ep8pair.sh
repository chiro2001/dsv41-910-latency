#!/bin/bash
# Two local participants in a logical TP8 + EP8 graph. Use only on two free DIEs.
set -eo pipefail
umask 077
ulimit -c 0
here=$(realpath "$(dirname "$0")")
cd "$here/../.."
source env/base.sh
source moe/vendor.sh
export PYTHONPATH=${PAIR_OVERLAY:+$PAIR_OVERLAY:}$PWD:${PYTHONPATH:-}
export ASCEND_RT_VISIBLE_DEVICES=${PAIR_DIES:?set PAIR_DIES to two devices} OMP_NUM_THREADS=1 TASK_QUEUE_ENABLE=0
cd "$here"
python3 -c 'import sys; sys.exit(0 if __debug__ else "Enable Python assertions")'
if [[ ${1:-} != --reuse ]]; then
    python3 prepare.py
    python3 tpbuild.py
    bash tpbuild/a3_stream_build.sh
    bash tpbuild/a3_build.sh --candidate
    for step in mix_build wobuild gate_build join_build p1build epibuild; do bash "$step.sh"; done
    bash epbuild.sh
    bash ep8build.sh
    bash nz8worker.sh ep8
    bash qb8build.sh
    bash compbuild.sh
    bash shortbuild.sh
    bash cp32build.sh
    bash wobbld.sh
    bash windowbuild.sh
fi
out=$(mktemp -d "$here/ep_pair.XXXXXX")
echo "Output $out"
A=qb9+wb5+cmp4+sa2+cp9+win2
keys=(ep0+qb9 ep1+qb9 ep2+qb9 ep0+qb9+wb5 ep2+qb9+wb5 "ep0+$A" "ep2+$A")
for seed in 9046 7341; do
    if [[ $seed == 9046 ]]; then owner=4; order=(6 2 1 5 3 4 0)
    else owner=6; order=(0 4 3 5 1 2 6); fi
    modes=()
    for idx in "${order[@]}"; do modes+=("${keys[idx]}"); done
    for ((j=${#order[@]}-1;j>=0;j--)); do modes+=("${keys[order[j]]}+b"); done
    tag=pe8rank$seed
    echo "$tag" >>"$out/pe8checks.txt"
    timeout -k 12 600 torchrun --rdzv-endpoint=127.0.0.1:0 --rdzv-backend=c10d \
        --nnodes=1 --nproc-per-node=2 --log-dir "$out/$tag" --redirects 3 \
        p0rank.py --seed "$seed" --ep 8 --stream-ep "$owner" --pair-ep \
        --modes direct "${modes[@]}" --check-outputs "${keys[@]}"
    for rank in 0 1; do
        file=$(find "$out/$tag" -path "*/attempt_0/$rank/stdout.log")
        if [[ $rank == 0 ]]; then grep '^{' "$file" >"$out/$tag.jsonl"; fi
        echo "rank $rank" >>"$out/pe8checks.txt"
        grep -E '^(initial GiB|banks |checked |completed |dispatch checks passed |owner |all outputs |two EP8 ranks agree )' "$file" >>"$out/pe8checks.txt"
    done
    echo "Complete $tag"
done
python3 verify_ep8pair.py "$out"
