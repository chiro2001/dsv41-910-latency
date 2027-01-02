import unittest

from mhc_coverage import read, report


class CoverageTest(unittest.TestCase):
    def test_results(self):
        values = list(report(read()))
        self.assertEqual([x[3] for x in values], [473, 473, 481, 481])
        self.assertEqual(sum(x[4] for x in values), 306824)
        self.assertEqual(sum(x[-1] for x in values), 46679343296)

    def test_failures(self):
        for key in ('paired', 'differences', 'nonfinite', 'site_calls', 'sites', 'graph_rows'):
            rows = list(read())
            rows[5][key] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                list(report(rows))
        rows = list(read())
        for data in (rows[:-1], rows + rows[:1]):
            with self.assertRaises(ValueError):
                list(report(data))
