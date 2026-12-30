"""Pack T6 inputs and an independent expected result for the device scheduler."""
import numpy as np

from layout import calibrate, validate
from owner_plan import plan


def words(ids, copies, pair, side):
    x = np.zeros(64, dtype=np.int32)
    x[:36] = ids.ravel()
    for i in range(2):
        base = pair*96+i*48
        x.view(np.uint64)[18+6*i:24+6*i] = [
            sum(1 << (int(e)-base) for e in row if base <= e < base+48) for row in ids]
        x[60+i] = sum(int(e) << (8*q) for q, e in enumerate(copies[i]))
    x[62:] = pair, side
    return x


def expected(ids, copies, pair, side):
    compute, work, _, _, donor, moved = plan(ids, copies, pair)
    y = np.full(64, -1, dtype=np.int32)
    y[:36] = compute[side]
    if donor == side:
        for row in moved:
            index = list(copies[donor]).index(int(ids.flat[row]) % 48)
            y[row] = 51+index
    y.view(np.uint64)[18:24] = [
        sum(1 << int(e) for e in row if e < 51) for row in y[:36].reshape(6, 6)]
    y[48] = (-1 if donor == side else 1)*len(moved)
    y[49] = len(work[side])-max(0, y[48])
    y[50] = sum(int(e) << (8*q) for q, e in enumerate(copies[donor]))
    return y


def inputs(calibration, workload):
    validate(workload)
    copies = calibrate(calibration)[:, :, :3]
    args = [(row, copies[j, 2*p:2*p+2], p, i)
            for frame in workload for p in range(4) for i in range(2) for j, row in enumerate(frame)]
    return (np.stack([words(*a) for a in args]).reshape(-1, 40, 64),
            np.stack([expected(*a) for a in args]).reshape(-1, 40, 64))


def read(args):
    if any(p.samefile(args.workload) for p in args.calibration):
        raise ValueError('Use independent evaluation inputs')
    base = np.concatenate([np.load(p, allow_pickle=False) for p in args.calibration])
    work = np.load(args.workload, allow_pickle=False)
    return base, work


def paired_inputs(calibration, workload, side):
    """Three views of the same layer. Put the original heavier side on lane zero."""
    from pair_layout import critical
    import replica_budget

    work = validate(workload)
    order = calibrate(calibration)
    counts = replica_budget.multiplicity(workload)
    live = (counts > 0).sum(-1)
    changes = replica_budget.select(counts, live, order[:, :, :3], 4, by_rank=True)
    out = []
    for frame, new in zip(work, changes, strict=True):
        data = [[], [], [], []]
        for j, row in enumerate(frame):
            before = critical(row)
            after = int(new[j].argmax())//2
            for k, pair in enumerate([before, after]):
                x = row.copy().reshape(6, 6)
                hot = order[j, pair*2:pair*2+2, :3].copy()
                # Relabel both owners together, preserving Top6 slot order.
                a, b = [len(set(row[row//48 == pair*2+i])) for i in range(2)]
                if a < b:
                    valid = x//96 == pair
                    x[valid] = 96*pair+(x[valid]-96*pair+48)%96
                    hot = hot[::-1]
                raw = words(x, hot, pair, side)
                labels = raw.copy()
                labels[:36] -= (pair*2+side)*48
                labels[:36][(labels[:36]<0) | (labels[:36]>=48)] = 255
                labels[36:48] = raw[36+12*side:48+12*side]
                labels[48:] = 0
                data[k].append(labels)
                if k == 1:
                    data[2].append(raw)
                    data[3].append(expected(x, hot, pair, side))
        out.append(data)
    return np.asarray(out, dtype=np.int32)
