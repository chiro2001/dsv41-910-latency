"""Eight-rank T6 event rings. Never subtract marks from different devices."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def decode(root, record, grid=18):
    if grid not in (18,24):
        raise ValueError("Unexpected W1 grid")
    rank = record["rank"]
    start, end, digest = record["hooks"]["clock73"]
    if (type(rank) is not int or not 0 <= rank < 8 or type(start) is not int or type(end) is not int
            or start < 0 or not 6 < end-start <= 64):
        raise ValueError("Invalid device record bounds")
    cycles = sum(r["t"] == 6 and r.get("k") == 5 and r.get("target_graph") == 6 for r in record["rows"])
    if cycles != end-start:
        raise ValueError(("Incomplete capture", cycles, end-start))
    blob = (root/f"clock_{rank}_{start}_{end}.bin").read_bytes()
    if hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError("Ring digest changed")
    ring = np.frombuffer(blob, dtype='<i8').reshape(40, cycles, grid+56, 6)
    if not np.all(ring[..., 0] == np.arange(start+1, end+1)[None, :, None]):
        raise ValueError("Invocation generation mismatch")
    if (ring[..., 1].min() <= 0 or np.diff(ring[..., 1:5], axis=-1).min() < 0
            or np.any(ring[:, :, 1:, 5]) or np.any(ring[:, :, 0, 5] >> 48)):
        raise ValueError("Invalid clock or mask")
    if np.any(ring[1:, :, :, 1].min(2) < ring[:-1, :, :, 4].max(2)):
        raise ValueError("Layer clock order")
    return ring[:, 3:-3]


def windows(x):
    origin = x[..., 1].min(-1)
    end = x[..., 4].max(-1)
    return origin, end


def measure(x):
    # rank, layer, step, lane, marker
    grid = x.shape[-2]-56
    if grid not in (18,24):
        raise ValueError("Unexpected W1 grid")
    mask = x[..., 0, 5]
    n = np.unpackbits(np.ascontiguousarray(mask).view(np.uint8).reshape(*mask.shape, 8), axis=-1).sum(-1)
    up, act, down = [windows(x[..., v, :]) for v in (slice(grid), slice(grid, grid+36), slice(grid+36, None))]
    data = {"up": up[1]-up[0], "gap1": act[0]-up[1], "pack": act[1]-act[0],
            "gap2": down[0]-act[1], "down": down[1]-down[0], "total": down[1]-up[0]}
    if min(int(r.min()) for r in data.values()) < 0:
        raise ValueError("Unexpected overlap of ordered launches")
    return n, data


def read(path):
    sets = {}
    for line in (path/'requests.jsonl').read_text().splitlines():
        item = json.loads(line)
        entries = sorted(item['details'], key=lambda r: r['rank'])
        if [r["rank"] for r in entries] != list(range(8)):
            raise ValueError("Missing rank")
        bounds = [r['hooks']['clock73'][:2] for r in entries]
        if any(b != bounds[0] for b in bounds):
            raise ValueError("Divergent graph replay counts")
        sets.setdefault(item['prompt'], []).append(np.stack([decode(path, r) for r in entries]))
    for prompt, chunks in sets.items():
        yield prompt, measure(np.concatenate(chunks, axis=2))


def report(path):
    for prompt, (n, data) in read(path):
        total = data["total"]
        max_idx = total.argmax(0, keepdims=True)
        pick = lambda r: np.take_along_axis(r, max_idx, axis=0)[0]
        maximum = n.max(0)
        stats = {"prompt": prompt, "samples": int(maximum.size), "steps": int(n.shape[2]),
                 "max_load_hit": float((pick(n) == maximum).mean()),
                 "ties_by_load": float(((n == maximum).sum(0) > 1).mean()),
                 "mean_unique": float(n.mean()), "mean_max_unique": float(maximum.mean())}
        stats["unique_max"] = int(((n == maximum).sum(0) == 1).sum())
        stats["all_slowest_in_max"] = bool(np.all((total < total.max(0)) | (n == maximum)))
        for k, v in data.items():
            # The same longest total rank in all stages. Deltas are additive.
            stats[k] = {"slow_ticks": float(pick(v).mean()),
                        "mean_ticks": float(v.mean()), "excess_ticks": float((pick(v)-v.mean(0)).mean())}
        coef = np.polyfit(n.ravel(), total.ravel(), 1)
        stats["slope"] = float(coef[0])
        stats["r2"] = 1-float(np.square(total-np.polyval(coef, n)).sum()/np.square(total-total.mean()).sum())
        yield stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument('dir', type=Path)
    for row in report(p.parse_args().dir):
        print(json.dumps(row, allow_nan=False))
