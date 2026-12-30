"""Generate a two-DIE stress test from held-out Top6 IDs. Synthetic weights only."""
import argparse
from pathlib import Path
import numpy as np

from layout import calibrate, encode, move, validate


def critical(ids):
    def weight(i):
        live = ids[ids//48 == i]
        return len(set(live)), len(live), -i
    return max(range(8), key=weight)//2


def layer_plan(ids, order, cap):
    after, moved = move(ids, order, cap)
    # The probe has four return slots. Skip a whole move if it doesn't fit.
    for pair in range(4):
        used = 0
        for expert, _, hits in moved:
            if expert//96 != pair:
                continue
            if used+hits > 4:
                after[ids == expert] = expert
            else:
                used += hits
    remote = ids != after
    # A one-to-one slot per unique expert, same random weights on both ranks.
    # Moved rows are contiguous and last on both the donor and the receiver.
    indices = sorted(set(ids[~remote])) + sorted(set(ids[remote]))
    dense = np.array([indices.index(x) for x in ids], dtype=np.int32)
    assert len(set(indices)) == len(indices) <= 36
    result = np.zeros((2, 4, 56), np.int32)
    original, new = critical(ids), critical(after)
    for mode, pair in enumerate((original, new, new, new)):
        owners = (ids if mode < 2 else after)//48
        words = 48*owners+dense
        for rank in range(2):
            owner = 2*pair+rank
            row = result[rank, mode]
            row[:48] = encode(words, owner)[0]
            if mode == 2:
                row[48] = (owners == owner).sum()-(ids//48 == owner).sum()
                row[49] = ((owners == owner) & ~remote).sum()
                assert abs(row[48]) <= 4
    assert result[0, 2, 48] == -result[1, 2, 48]
    return result


def prepare(workload, order, cap):
    rows = [[layer_plan(ids, order[l], cap) for l, ids in enumerate(step)] for step in validate(workload)]
    return np.stack(rows).transpose(2, 3, 0, 1, 4).copy()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--calibration", nargs="+", type=Path, required=True)
    cli.add_argument("--workload", type=Path, required=True)
    cli.add_argument("--copies", type=int, choices=(2, 3, 8), required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if any(p.samefile(args.workload) for p in args.calibration):
        cli.error("Use a held-out workload")
    order = calibrate(np.concatenate([np.load(p, allow_pickle=False) for p in args.calibration]))
    x = prepare(np.load(args.workload, allow_pickle=False), order, args.copies)
    with args.output.open("xb") as f:
        np.save(f, x, allow_pickle=False)
