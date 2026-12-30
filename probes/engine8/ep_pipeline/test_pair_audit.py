import unittest

import pair_audit


def ranks():
    return [dict(rank=i, hooks=dict(
        gate8={"audit": {"calls": 40}},
        pair109=dict(gate_pair=True, capture=120, errors=[0] * 4, prefetch=0,
                     hits=360, calls=40))) for i in reversed(range(8))]


class PairTest(unittest.TestCase):
    def test_order_and_steps(self):
        self.assertEqual(pair_audit.check_pair(ranks(), "check", True, [0] * 8), ([360] * 8, 1))

    def test_four(self):
        items = ranks()
        for row in items:
            row["hooks"]["pair109"].update(width=4, hits=720)
        self.assertEqual(pair_audit.check_pair(items, "check", True, [0] * 8, 4)[1], 1)
        self.assertRaises(ValueError, pair_audit.check_pair, items, "check", True, [0] * 8)
        # 保持总命中数以及相邻两路相等，破坏四路一致性。
        for i, diff in enumerate((1, 1, -1, -1)):
            items[i]["hooks"]["pair109"]["hits"] += diff
        self.assertRaises(ValueError, pair_audit.check_pair, items, "check", True, [0] * 8, 4)

    def test_woa(self):
        items = ranks()
        for row in items:
            h = row["hooks"]
            a = dict(wo_a=0, wo_a_calls=34)
            h["join8"] = dict(audit=dict(a, calls=34))
            h["bridge_woa"] = dict(mode="on", always=30, short_only=4, total=94,
                                   early_ahead=4, late_ahead=4, wo_mode=73,
                                   weight_source=dict(reuse=34), audit=a)
        self.assertEqual(pair_audit.check_pair(items, "check", True, [0] * 8, woa=True)[1], 1)
        h = items[0]["hooks"]
        self.assertRaises(ValueError, pair_audit.check_woa, h, "on")
        h["bridge_woa"]["audit"]["wo_a_calls"] -= 1
        self.assertRaises(ValueError, pair_audit.check_woa, h, "check")
        h["bridge_woa"]["audit"] = {}
        h["join8"]["audit"] = {}
        pair_audit.check_woa(h, "on")
        h["bridge_woa"]["late_ahead"] = 0
        self.assertRaises(ValueError, pair_audit.check_woa, h, "on")

    def test_replay(self):
        self.assertRaises(ValueError, pair_audit.check_pair, ranks(), "check", True, [360] * 8)

    def test_mismatch(self):
        for change in (dict(hits=361), dict(errors=[0, 1, 0, 0]), dict(calls=0),
                       dict(gate_pair=False), dict(capture=119)):
            with self.subTest(change=change):
                items = ranks()
                items[0]["hooks"]["pair109"].update(change)
                self.assertRaises(ValueError, pair_audit.check_pair, items, "check", True, [0] * 8)

    def test_partial_step(self):
        items = ranks()
        for item in items[:2]:
            item["hooks"]["pair109"]["hits"] += 1
        self.assertRaises(ValueError, pair_audit.check_pair, items, "check", True, [0] * 8)

    def test_checks_and_diagnostics(self):
        self.assertRaises(ValueError, pair_audit.check_pair, ranks(), "on", True, [0] * 8)
        items = ranks()
        for item in items:
            item["hooks"]["pair109"]["calls"] = 0
        self.assertEqual(pair_audit.check_pair(items, "on", True, [0] * 8)[1], 1)
        items[0]["hooks"]["p112"] = []
        self.assertRaises(ValueError, pair_audit.check_pair, items, "on", True, [0] * 8)


if __name__ == "__main__":
    unittest.main()
