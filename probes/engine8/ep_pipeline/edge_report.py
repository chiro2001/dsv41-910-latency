"""Relate W1, W2, block exchange and the next attention ingress in one DIE's clock."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from edge_hook import REUSE
from route_report import decode, measure

PAIRS = np.array(REUSE)-1


def ordered(x, markers):
    values = x[..., markers]
    if values.min() <= 0 or np.any(np.diff(values, axis=-1) < 0):
        raise ValueError(f"Missing or non-monotonic markers {markers}")


def validate(x):
    if x.ndim != 4 or x.shape[0] != 40 or x.shape[2:] != (64, 16):
        raise ValueError("Invalid trace shape")
    m, c, v = x[:, :, :24], x[PAIRS, :, 24:44], x[PAIRS, :, 44:]
    other = sorted(set(range(40))-set(PAIRS))
    if x[other, :, 24:].any():
        raise ValueError("Unexpected attention record")
    ordered(m, [1, 2, 3, 4, 5, 6, 14])
    if np.any(m[..., 7:14] < 0) or np.any(m[..., 7:14].sum(-1) > m[..., 6]-m[..., 5]):
        raise ValueError("Polling exceeds enclosing window")
    if np.any((m[..., 15] < 0) | (m[..., 15] > 6)):
        raise ValueError("Bad hit count")
    if np.any(np.diff(m[..., 15].reshape(*m.shape[:2], 6, 4), axis=-1)):
        raise ValueError("Split block hit mismatch")
    ordered(c, [1, 2, 3, 4, 5, 12, 6, 7, 8, 9, 10, 11, 14])
    ordered(v[:, :, :18], [1, 2, 3, 4, 5, 6, 9, 7, 8, 14])
    ordered(v[:, :, 18:], [1, 4, 5, 6, 9, 7, 8, 14])


def load(root, rec, grid=18):
    route = decode(root, rec, grid)
    h = rec["hooks"]
    start, end, digest = h["edge_clock"]
    if [start, end] != h["clock73"][:2] or h["edge_capture"] != [120, 90]:
        raise ValueError("Capture or generation count mismatch")
    path = root/f"edge_{rec['rank']}_{start}_{end}.bin"
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Trace digest mismatch")
    frames = np.frombuffer(raw, dtype="<i8").reshape(40, end-start, 64, 16)
    seq = np.arange(start+1, end+1)[None, :, None]
    if not np.all(frames[:, :, :24, 0] == seq) or not np.all(frames[PAIRS, :, 24:, 0] == seq):
        raise ValueError("Stale record")
    validate(frames)
    return route, frames[:, 3:-3].copy()


def cohorts(root):
    sets = {}
    for line in (root/'requests.jsonl').read_text().splitlines():
        q = json.loads(line)
        details = sorted(q['details'], key=lambda r: r['rank'])
        if [r['rank'] for r in details] != list(range(8)) or len({tuple(r['hooks']['clock73'][:2]) for r in details}) != 1:
            raise ValueError("Peer missing or out of step")
        batch = tuple(np.stack(x) for x in zip(*(load(root, r) for r in details), strict=True))
        sets.setdefault(q['prompt'], []).append(batch)
    for length, chunks in sets.items():
        yield length, tuple(np.concatenate(v, axis=2) for v in zip(*chunks, strict=True))


def analyze(route, edge):
    unique, elapsed = measure(route)
    total = elapsed["total"]
    m = edge[..., :24, :]
    c, v = edge[:, PAIRS, :, 24:44], edge[:, PAIRS, :, 44:]
    last = m[..., 14].argmax(-1)
    ticks = m[..., 7:14].sum(axis=-1)

    def slow_block(x):
        return np.take_along_axis(x, last[..., None], axis=-1)[..., 0]

    def by_rank(x):
        def pick(idx):
            return np.take_along_axis(x, idx[None], axis=0)[0]
        return np.stack([pick(total.argmax(0)), pick(total.argmin(0)), x.mean(0)])

    boundary = m[..., 14].max(-1)
    entrance = m[..., 1].min(-1)
    route_end = route[..., 4].max(-1)
    bridge = v[..., :18, 2].min(-1)-boundary[:, PAIRS]
    if (np.any(entrance < route_end) or np.any(bridge < 0)
            or np.any(route[:, PAIRS+1][..., 1].min(-1) < edge[:, PAIRS][:, :, :, 24:, 14].max(-1))):
        raise ValueError("Impossible same-DIE dependency order")
    if np.any(unique > m[..., ::4, 15].sum(-1)):
        raise ValueError("Not enough rows for observed experts")
    phases = {
        "route": total,
        "before_merge": entrance-route_end,
        "block_start_skew": slow_block(m[..., 1])-entrance,
        "local": slow_block(m[..., 4]-m[..., 1]),
        "publish": slow_block(m[..., 5]-m[..., 4]),
        "poll": slow_block(ticks),
        "read_other": slow_block(m[..., 6]-m[..., 5]-ticks),
        "finish": slow_block(m[..., 14]-m[..., 6]),
    }
    end_to_end = boundary-route[..., 1].min(-1)
    if np.any(sum(phases.values()) != end_to_end):
        raise ValueError("Accounting mismatch")
    phases["w1_to_merge_end"] = end_to_end
    phases["poll_median_block"] = np.median(ticks, axis=-1)
    phases["poll_longest_single"] = slow_block(m[..., 7:14].max(-1))
    following = {
        "to_read": bridge, "to_launch": edge[:, PAIRS][:, :, :, 24:, 1].min(-1)-boundary[:, PAIRS],
        "to_read_done": v[..., :18, 3].max(-1)-boundary[:, PAIRS],
        "cube_input_wait": c[..., :18, 3]-c[..., :18, 2],
        "cube_input_join": c[..., 4]-c[..., 3],
        "cube_mhc": c[..., 5]-c[..., 4],
        "cube_wait_quant": c[..., 6]-c[..., 12],
        "vector_wait_projection": v[..., :18, 7]-v[..., :18, 9],
        "to_qa_issue": c[..., :19, 7].min(-1)-boundary[:, PAIRS],
        "to_qb_issue": c[..., :16, 9].min(-1)-boundary[:, PAIRS],
        "through_attention": edge[:, PAIRS][:, :, :, 24:, 14].max(-1)-boundary[:, PAIRS],
    }
    # Sort once on the expert interval, keeping the same pair through the exchange.
    route_gap = total.max(0)-total.min(0)
    slow, fast, _ = by_rank(phases["poll"])
    end_slow, end_fast, _ = by_rank(end_to_end)
    median_slow, median_fast, _ = by_rank(phases["poll_median_block"])
    comparisons = {
        "fast_waits_more": int((fast > slow).sum()),
        "fast_waits_more_median_block": int((median_fast > median_slow).sum()),
        "different_route_time": int((route_gap > 0).sum()),
        "poll_to_route_gap": round(float((fast-slow).sum()/route_gap.sum()), 5) if route_gap.any() else None,
        "abs_end_delta_p50_p95": np.percentile(np.abs(end_slow-end_fast), [50, 95]).round(3).tolist(),
        "abs_route_delta_p50_p95": np.percentile(route_gap, [50, 95]).round(3).tolist(),
    }
    return dict(layers=total[0].size, reuse=bridge[0].size, comparisons=comparisons,
                slow_fast_avg={k: by_rank(x).mean((1, 2)).round(3).tolist() for k,x in phases.items()},
                bridge_mean_p50_p95={k: [round(float(x.mean()), 3), *np.percentile(x, [50, 95]).round(3).tolist()]
                                     for k,x in following.items()})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('path', type=Path)
    for length, pair in cohorts(p.parse_args().path):
        print(json.dumps(dict(length=length, **analyze(*pair)), allow_nan=False))
