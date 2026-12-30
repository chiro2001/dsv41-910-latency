# Eight-way BF16 sum microbenchmark

Use an idle, dedicated eight-device allocation and the same local image and
device order as the reference plan. Only synthetic inputs are used. The
launcher builds one Ascend C library for dav-2201. A local CPU process group
exchanges device IPC descriptors. Each exported input mailbox is restricted to
its sending process. Keep the output directory and logs local. Share only
`direct.json` and sanitized failure summaries.

Each vector block owns a contiguous stripe, pushes that stripe to the seven
other ranks, and signals readiness after the data write. The first peer depends
on the block index. Each receiver waits on local generation counters and
performs a balanced reduction, rounding at each BF16 addition. Two alternating
buffers allow a peer to start the next round. No peer can send generation n+2
until it has received generation n+1 from every peer, including the consumer of
its generation n data. A timeout or a mismatch on any rank invalidates the run.

The probe uses 16 and 20 vector blocks for T6 and T5 separately. Each captured
graph has 88 reductions of the same shape. Eight replays use changing inputs
with a bitwise CPU reference, followed by eight warmups and 32 timed replays.
The output reports the median and maximum across per-rank medians in
microseconds per reduction. These timings exclude intervening computation.
Check the reduction order with `../ep_scale/sum_order.py` before interpreting
results. This experiment does not replace HCCL in vLLM or certify full-model
equivalence.

## A3 notification grouping

Use a separate output directory for the optional sweep. The reference plan
supplies the local image ID. This does not load the model or change the default
probe. Use the same exclusive eight-DIE allocation as for the engine.

```bash
python3 -B probes/engine8/direct_sum/launch.py \
    --reference "${REFERENCE:?}" --output "${OUT:?}/sum-groups" \
    --devices "${DEVICES:?}" --runtime manual --sweep-groups
```

For each of 1, 7, 4 and 2 destinations per group, the probe measures T6 and T5
on 16 and 20 vector blocks and T6 on 24 blocks. A completion fence covers all
payloads in each group before any of its generation markers is sent. The
24-block case tests only the stripe size of the fused W2 path. Its inputs are
already combined. Use the engine for the cost of W2 combination, expert
imbalance, and the effects of overlapping streams. For the 910B3 use the
deterministic native engine path pending a full-engine peer validation.

## First launch diagnostic

Pass `--prime-entry` alone for the A2 startup diagnostic. The probe primes the
same kernel entry with zero tokens, synchronizes, and aligns all processes
before the first real send. It keeps the original 60,000 poll limit. If the
first sum times out, each process reads the generation markers of its own
local inbox after all streams finish. The report distinguishes markers that
became visible after the wait from markers still missing. Neither outcome
makes a timed-out run valid. No model or engine settings change.

For a second run add `--graph-poll` to `--prime-entry`. This uses the engine's
1,200,000 poll bound in the standalone probe, including eager sends.
`VERIFY_FAILED` identifies the failed check and the number of affected lanes
across ranks. Each lane retains only the latest fault generation. The extrema
of these values do not give the first fault or the number of polling failures.
The final timing check covers all timed replays for sticky faults and the last
replay for output values. All checks must pass to emit timings.

## A2 isolated replay timings

Use `--prime-entry --graph-poll --isolate 5` and then `--prime-entry
--graph-poll --isolate 6` in two fresh output directories. Each process group
gets its own 220-second budget including startup, CPU reference generation and
verification. The elapsed seconds in `SUM_STAGE` include torchrun startup.
They are separate from device event timings.

On eight 910B3 devices, the isolated 16-block runs at revisions `a914d57`
and `b37c1cf` both passed all eight changing-input replays. Times are μs per
reduction over 32 timed graphs, with 88 sums per graph.

| Tokens | Median of rank medians | Slowest rank median |
|---:|---:|---:|
| 5 | 9.1572 | 9.1586 |
| 6 | 9.3197 | 9.3214 |

The earlier combined probe exceeded the process timeout after T6 completed
and T5 primed. Its partial timings are excluded. These isolated results leave
mixed-shape replay, rank arrival skew and full-model accuracy untested.
