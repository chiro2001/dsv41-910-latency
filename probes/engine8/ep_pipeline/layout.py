"""Offline EP8 compute-load replay. No token IDs, credentials or model weights."""
import argparse
from pathlib import Path

import numpy as np


def validate(matrix):
    if matrix.ndim != 4 or matrix.shape[1:] != (40, 6, 6) or not len(matrix):
        raise ValueError("Expected [steps,40,6,6] Top6 expert IDs")
    if (not np.issubdtype(matrix.dtype, np.integer) or matrix.min() < 0 or matrix.max() >= 384 or
            (np.diff(np.sort(matrix, axis=-1), axis=-1) == 0).any()):
        raise ValueError("Expected six distinct expert IDs per token in [0,384)")
    return matrix.astype(np.int32).reshape(-1, 40, 36)


def calibrate(matrix):
    """Count unique expert reads, even if multiple tokens select the same expert."""
    count = np.zeros((40, 384), dtype=np.int64)
    for frame in validate(matrix):
        active = np.zeros_like(count)
        np.put_along_axis(active, frame, 1, axis=1)
        count += active
    return np.argsort(-count.reshape(40, 8, 48), axis=2, kind="stable")


def move(ids, order, copies):
    """Use idle local IDs to model storage for replicated experts in a timing-only replay.

    The logical IDs are never changed in the actual engine. Here the dummy
    weights are unrelated to the original model. Restoring owner identity
    and returning both FP16 rows plus the scale is necessary for inference.
    """
    if not 0 <= copies <= 48:
        raise ValueError("Invalid replica budget")
    after = ids.copy()
    moved = []
    for rank in range(0, 8, 2):
        active = [set(ids[ids//48 == j]) for j in (rank, rank+1)]
        src, dst = (0, 1) if len(active[0]) >= len(active[1]) else (1, 0)
        limit = (len(active[src])-len(active[dst]))//2
        if not limit:
            continue
        candidates = [48*(rank+src)+i for i in order[rank+src, :copies]]
        hits = [i for i in candidates if i in active[src]]
        free = [48*(rank+dst)+i for i in range(48) if 48*(rank+dst)+i not in active[dst]]
        for j, expert in enumerate(hits[:limit]):
            after[ids == expert] = free[j]
            moved.append((expert, free[j], int(np.sum(ids == expert))))
    restored = after.copy()
    for origin, target, _ in moved:
        restored[after == target] = origin
    if not np.array_equal(restored, ids):
        raise ValueError("ID alias during load emulation")
    return after, moved


def encode(ids, rank=None):
    """Rotate the most loaded logical rank onto rank zero, preserving token order."""
    n = [len(set(ids[ids//48 == rank])) for rank in range(8)]
    if rank is None:
        rank = max(range(8), key=lambda i: (n[i], int((ids//48 == i).sum()), -i))
    x = (ids-rank*48) % 384
    code = x.tolist()
    for token in x.reshape(6, 6):
        bits = sum(1 << int(i) for i in token if i < 48)
        lo = bits & 0xffffffff
        code.extend([lo if lo < 2**31 else lo-2**32, bits >> 32])
    return code, max(n), int(np.sum(x < 48))


def prepare(matrix, order, copies):
    frames = validate(matrix)
    out = np.empty((*frames.shape[:2], 48), dtype=np.int32)
    stats = np.empty((*frames.shape[:2], 3), dtype=np.int32)
    for j, frame in enumerate(frames):
        for layer, ids in enumerate(frame):
            shifted, moved = move(ids, order[layer], copies)
            code, experts, hits = encode(shifted)
            out[j, layer] = code
            stats[j, layer] = experts, hits, sum(m[2] for m in moved)
    return out, stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, nargs="+", required=True)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(path.samefile(args.workload) for path in args.calibration):
        parser.error("Use held-out requests for the measured workload")
    order = calibrate(np.concatenate([np.load(p, allow_pickle=False) for p in args.calibration]))
    workload = np.load(args.workload, allow_pickle=False)
    output = {}
    for cap in (0, 2, 3, 8):
        output[str(cap)], stats = prepare(workload, order, cap)
        print("copies", cap, "mean max experts, hits, transferred rows across all pairs",
              stats.mean(axis=(0, 1)).round(4))
    with args.output.open("xb") as out:
        np.savez_compressed(out, **output)
