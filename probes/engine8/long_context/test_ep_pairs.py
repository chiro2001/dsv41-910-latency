import unittest
from ep_pairs import read, compare


class ExpertPairs(unittest.TestCase):
    def test_isolate_change(self):
        rows = list(read())
        results = list(compare(rows))
        self.assertEqual(results, list(compare(reversed(rows))))
        self.assertEqual([x[2] for x in results[1:7] if x[5] and x[6]], [0, 5])
        self.assertEqual({x[:2] for x in results[1:]}, {(3066, 3081), (3081, 3082)})
        for row in results[1:]:
            if not all(row[5:7]):
                self.assertEqual(row[-2:], (None, None))

    def test_hold_counts_and_output_separately(self):
        rows = list(read())
        for patch in (dict(accepted=1), dict(output_group=999)):
            data = [dict(r, **patch) if (r['run'], r['case']) == (3081, 0) else r for r in rows]
            self.assertEqual(list(compare(data))[1][-2:], (None, None))

    def test_reject(self):
        rows = list(read())
        for sample in (rows[:-1], rows + [rows[0]]):
            with self.assertRaises(ValueError):
                list(compare(sample))
        for patch in (dict(input_group=1000), dict(batch_s=.001), dict(cached=99),
                      dict(decode_s=float('nan')), dict(verified=0)):
            with self.assertRaises(ValueError):
                list(compare([*rows[:-1], dict(rows[-1], **patch)]))
