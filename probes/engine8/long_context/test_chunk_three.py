import unittest
from chunk_three import OUTPUT, load, summary


class TestThree(unittest.TestCase):
    def test_recalculate(self):
        data = load()
        result = [dict(zip(OUTPUT, row, strict=True)) for row in summary(data)]
        self.assertEqual(len(result)*9, len(data))
        for row in result:
            t = {int(r['case']): float(r['elapsed_s']) for r in data
                 if int(r['run']) == row['run'] and r['variant'] == row['variant'] and r['elapsed_s']}
            self.assertAlmostEqual(row['increment'], (t[5]+t[8])/(t[6]+t[7]), places=6)
            self.assertAlmostEqual(row['ratio'], (t[4]+t[9])/(t[6]+t[7]), places=6)
            self.assertAlmostEqual(row['saved_reverse_ms'], (t[8]-t[7])*1000, places=5)
            self.assertAlmostEqual(row['saved_forward_ms'], (t[5]-t[6])*1000, places=5)

    def test_contamination(self):
        for case, k, v in ((1, 'tpot_ms', '1'), (2, 'calls', '640'), (3, 'ref_calls', '0'),
                           (4, 'exact', '0'), (5, 'mode', 'variant'), (6, 'ref_calls', '1'),
                           (7, 'parts', '1'), (8, 'checked_rows', '1'), (9, 'accepted', '0')):
            with self.subTest(case=case, k=k):
                data = load()
                data[case-1][k] = v
                with self.assertRaises(ValueError):
                    list(summary(data))

    def test_bounds(self):
        rows = load()
        for bad in ([], rows[1:], rows + rows, rows[:8]):
            with self.assertRaises(ValueError):
                list(summary(bad))
        for k, v in (('free_mib', '1023'), ('peak_ratio', '1.020001')):
            for r in rows:
                r[k] = v
            self.assertTrue(all(q[-1] == 0 for q in summary(rows)))
