import unittest

from slot_validation import scores

from crossed_positions import B, C, ORDER, ROUNDS, SEEDS, TEST, cases, placement, report


class CrossedPositions(unittest.TestCase):
    def test_duplicate_order(self):
        with self.assertRaises(ValueError):
            placement({r: ORDER[TEST] for r in ROUNDS})

    def test_nonuniform_slot_and_batch_cost(self):
        slots, names = placement(ORDER)
        observed = {}
        for j, run in enumerate(ROUNDS):
            frames = {}
            for seed in SEEDS:
                for mode, length in cases(TEST):
                    frame = {}
                    for k, slot in enumerate(slots[run]):
                        t = 500 + k**3 + 13 * j - (names[slot] == B) * 4 + (names[slot] == C) * 5
                        frame[slot] = t, t + 100
                    frames[seed, mode, length] = frame
            observed[run] = frames
        rows = list(report(observed))
        self.assertEqual(len(rows), 32)
        for row in rows:
            self.assertEqual(row[7:10], (4, 4, 0) if row[0] == B else (-5, 0, 0))
            self.assertGreater(row[-1], 0)
        cv = list(scores(observed))
        self.assertEqual(len(cv), 32)
        for row in cv:
            self.assertGreater(row[6], 0)
            self.assertEqual(row[7], 0)
        with self.assertRaises(ValueError):
            list(report({TEST: observed[TEST]}))
