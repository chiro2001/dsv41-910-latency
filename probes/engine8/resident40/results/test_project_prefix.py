import unittest
from project_prefix import correct, paired
from compare import CASES


class TestProjection(unittest.TestCase):
    def test_bias(self):
        self.assertEqual(correct(20, [8, 12]), dict(expected_us=10, scenarios_us=[12, 8]))
        for seq in [[], [4], [float("inf"), 1]]:
            with self.assertRaises(ValueError):
                correct(10, seq)

    def test_weight(self):
        rows = {}
        for i, s in enumerate([77, 77, 78, 79, 80]):
            for mode, length in CASES:
                rows[i, s, mode, length] = {1686: (2100, 2101),
                                            1862: (2092 if s == 77 else 2100, 2099)}
        self.assertEqual(paired(rows, 1862, range(5)), ([2, 2], [0, 2]))
        del next(iter(rows.values()))[1686]
        with self.assertRaises(ValueError):
            paired(rows, 1862, range(5))

    def test_missing(self):
        with self.assertRaises(ValueError):
            paired({}, 1862, [1])
