#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
python3 -c 'import sys,numpy; assert __debug__, "enable Python assertions"'
python3 bench/verify_suite.py matched0/matched1 p1bank0/p1bank3 tpbase1/tpar2 tppace1/finalA finalA/finalB
python3 bench/a3_single_die.py
python3 bench/test_a3_single_die.py
python3 bench/test_a3_route_load.py
python3 probes/engine8/resident40/verify.py
python3 probes/engine8/verify.py
python3 probes/engine8/qa_attention/verify_history.py
python3 probes/engine8/verify_t6probe.py
python3 probes/engine8/verify_reuse.py
python3 probes/engine8/verify_core.py
python3 probes/engine8/verify_tp_overlap.py
python3 probes/engine8/verify_tail.py
python3 probes/engine8/verify_comm.py
python3 bench/critical.py results/finalA.kernels.csv
python3 bench/footprint.py results/audit384.jsonl
python3 moe/a3_report.py >/dev/null
python3 probes/w4a8/report.py
python3 probes/w4a8/verify.py
python3 probes/w4a8/rank_summary.py
python3 probes/w4a8/verify_p01.py
python3 probes/w4a8/verify_ep.py
python3 probes/w4a8/verify_slots.py
python3 probes/w4a8/verify_hybrid.py
python3 probes/w4a8/verify_projection.py
python3 probes/w4a8/verify_s4.py
python3 probes/w4a8/verify_flat.py
python3 probes/w4a8/verify_qb.py
python3 probes/w4a8/compare_rank.py
python3 probes/w4a8/verify_resident.py
python3 probes/w4a8/verify_down.py
python3 probes/w4a8/verify_compressed.py
python3 probes/w4a8/verify_short.py
python3 probes/w4a8/verify_rotation.py
python3 probes/w4a8/verify_pair.py
python3 probes/w4a8/verify_shared.py
python3 probes/w4a8/verify_wo_worker.py
python3 probes/w4a8/verify_wo_cann.py
python3 probes/w4a8/verify_window.py
python3 probes/w4a8/verify_long.py
python3 probes/w4a8/verify_pad.py
python3 probes/w4a8/verify_nz8.py
python3 probes/w4a8/verify_nzrank.py
python3 probes/w4a8/verify_nz5.py
python3 probes/w4a8/verify_nz_resident.py
python3 probes/w4a8/verify_ep8worker.py
python3 probes/w4a8/verify_ep8rank.py
python3 probes/w4a8/verify_ep8pair.py
(cd probes/w4a8 && python3 verifyfast.py)
python3 -m unittest discover -s deploy/ascend -p test_bench8.py
python3 -m unittest discover -s deploy/ascend -p test_prepare_pair.py
python3 -m unittest discover -s deploy/ascend -p test_compile910.py
python3 -m unittest discover -s deploy/ascend -p test_prepare_tail.py
python3 -m unittest discover -s deploy/ascend -p test_feedback.py
python3 -m unittest discover -s deploy/ascend -p test_micro910.py
echo "PASS - archived CPU checks"
