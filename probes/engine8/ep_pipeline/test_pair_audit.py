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
