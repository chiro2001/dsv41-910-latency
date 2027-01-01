import unittest

from layer_clock import CORE, DETAIL, SAMPLES, summarize


class TestLayerClock(unittest.TestCase):
    def setUp(self):
        self.rows = []
        for b in [1, 2, 4, 8]:
            for i in range(40):
                stages = dict.fromkeys(DETAIL, 0)
                if i in SAMPLES:
                    stages.update(dict.fromkeys(DETAIL, 100))
                    stages.update(attn=400, moe=600, expert=500)
                self.rows.append(dict(sessions=b, layer=i, frames=32,
                                      body_ticks=40*3000 + 39, target_ns=2400000,
                                      front=1000, ffn=1000, post=1000,
                                      between=int(i != 39), **stages))

    def test_sums(self):
        result = {(b, k): (l, ms, pct) for b, k, l, _, ms, pct in summarize(self.rows)}
        self.assertEqual(result[1, 'body'], (40, 0.075081, 100.0))
        self.assertEqual(result[8, 'target_event'], (40, 0.075, ''))
        self.assertAlmostEqual(sum(result[4, k][-1] for k in CORE), 100, places=3)
        self.assertEqual(result[2, 'index'][0], 8)
        self.assertEqual(result[4, 'between'][0], 39)

    def test_invalid(self):
        for i, change in [(0, dict(layer=1)), (1, dict(up=10)), (3, dict(moe=500)),
                          (39, dict(between=1)), (5, dict(ffn=900)), (4, dict(frames=30)),
                          (9, dict(index=300)), (8, dict(post=-1)), (20, dict(up=0)),
                          (12, dict(target_ns=2000)), (10, dict(sessions=2))]:
            rows = list(self.rows)
            rows[i] = dict(rows[i], **change)
            with self.subTest(i=i), self.assertRaises(ValueError):
                list(summarize(rows))
        with self.assertRaises(ValueError):
            list(summarize(self.rows[40:]))
