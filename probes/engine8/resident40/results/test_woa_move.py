from pathlib import Path
import unittest

from woa_move import check, placement, PAIRS, report


class Move(unittest.TestCase):
    def test_mapping(self):
        for pair in ((), *PAIRS):
            wa = placement(pair)
            wb = {i: i for i in range(20)}
            check(wa, wb, range(6))
            for bad in ((wa, wb, range(5)), (wa, {**wb, 22: 0}, range(6)),
                        ({**wa, 20: 0}, wb, range(6))):
                with self.assertRaises(ValueError):
                    check(*bad)

    def test_trace(self):
        rows = list(report(Path(__file__).resolve().parent))
        self.assertEqual(len(rows), 10)
        self.assertLess(max(r[-1] for r in rows), 2.)
