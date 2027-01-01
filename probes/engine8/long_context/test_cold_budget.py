import unittest
from cold_budget import budget, rows


class BudgetTest(unittest.TestCase):
    def test_optimistic(self):
        self.assertEqual(budget(13, 11), (10, 13/11, 1))
        self.assertEqual(budget(13, 7), (10, 13/7, 0))

    def test_invalid(self):
        for sample in [(10, 11), (1, 0), (5, 2, 1), (float('inf'), 2), (3, 2, float('nan'))]:
            with self.assertRaises(ValueError):
                budget(*sample)

    def test_all_cells_need_earlier_first_tokens(self):
        matrix = list(rows())[1:]
        self.assertEqual(len(matrix), 8)
        self.assertTrue(all(1 <= r[-2] < 1.30 and r[-1] > 0 for r in matrix))
