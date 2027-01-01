import unittest
from mc2_calls import CASES, MODES, compare


def example():
    for run, m in enumerate(MODES):
        for i, (n, hit, out) in enumerate(CASES):
            watch = m in ('check', 'audit') or (m == 'on' and i == 0)
            timed = m in ('native', 'on') and i > 0
            frames = 12 if i == 0 else 45
            yield dict(run=run, mode=m, case=i, limit=1048576, input=n, cached=hit,
                       output=out, ranks=8, preemptions=0, matched=1, fallbacks=0,
                       target_layers=40 if run else 0, draft_layers=3 if run else 0,
                       target_executions=frames if watch else None,
                       draft_executions=frames+int(m == 'check') if watch else None,
                       target_rows=1440*frames if m == 'check' else None,
                       draft_rows=45*(frames+1) if m == 'check' else None,
                       errors=0 if m == 'check' else None, drafts=frames-1,
                       proposed=5*(frames-1), verified=5*(frames-1), accepted=out-frames,
                       decode_ms=(2000 if m == 'native' else 1000) if timed else None,
                       ttft_ms=20 if timed else None, elapsed_ms=2030 if timed else None)


class Live(unittest.TestCase):
    def test_ratio(self):
        rows = list(compare(example()))
        self.assertEqual(rows[1][:7], ('warm', 2, 2000, 1000, 127.5, 255, 2))

    def test_refuse(self):
        for pos, key, value in [(0, 'decode_ms', 100), (9, 'target_executions', 12), (4, 'target_rows', 1), (6, 'errors', 1),
                                (8, 'ttft_ms', 10), (11, 'draft_layers', 2), (15, 'fallbacks', 1),
                                (13, 'draft_executions', 45), (14, 'accepted', 201),
                                (14, 'elapsed_ms', 1), (14, 'decode_ms', float('nan'))]:
            rows = list(example())
            rows[pos][key] = value
            with self.subTest(pos=pos, key=key), self.assertRaises(ValueError):
                list(compare(rows))

    def test_missing(self):
        for rows in (list(example())[1:], list(example())*2, []):
            with self.assertRaises(ValueError):
                list(compare(rows))
