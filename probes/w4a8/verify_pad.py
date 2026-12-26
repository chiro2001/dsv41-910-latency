"""Validate TP8 ModelSlim layout and capture records without an NPU."""
from pathlib import Path
import json
import sys


def verify(root):
    rows = list(map(json.loads, (root / 'padchecks.jsonl').read_text().splitlines()))
    assert len(rows) == 5
    assert rows[0]['k'] in (288, 320) and rows[0]['checked'] == 36 * 5120
    total = 0
    for i, (t, e, k) in enumerate(((6, 384, 6), (5, 128, 3))):
        r = rows[i+1]
        assert r == dict(t=t, experts=e, topk=k, seed=4876+t,
                         weights=[[e, 5120, 72], [e, 288, 640]], formats=[29, 29],
                         mid=[t*k, 288], output=[t, 5120], k=320, finite=True)
        r = rows[i+3]
        checked = (t+128) * k * 5120 * 12
        seen = [36, 768] if i == 0 else [15, 36, 384, 768]
        assert r == dict(t=t, e=e, k=k, seed=9951+t, replays=12, checked=checked,
                         counts=dict(layers=i+1, rows=seen), errors=0)
        total += checked
    print('TP8 W2 native K selected', rows[0]['k'], 'padded GMM2 BF16 outputs checked', total)


if __name__ == '__main__':
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent)
