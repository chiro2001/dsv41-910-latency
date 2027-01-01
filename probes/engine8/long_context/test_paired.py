import unittest
from paired import compare, pairs


class TestPairing(unittest.TestCase):
    def test_missing_comparability(self):
        a = dict(input=131072, sessions=2, output=256, temperature=1, reset=1,
                 drafts=88, draft_tokens=440, verified=440, accepted=425,
                 preemptions=0, elapsed_s=3.)
        r = [dict(session=i, prompt_id=i, cached=0, answer_id=i,
                  first_offset_s=0.) for i in range(2)]
        self.assertEqual(compare(a, a, r, r)[-1], 1.)
        self.assertIsNone(compare(a, dict(a, accepted=420), r, r)[-1])
        self.assertIsNone(compare(a, dict(a, preemptions=1), r, r)[-1])
        self.assertIsNone(compare(a, a, r, [r[0], dict(r[1], first_offset_s=.1)])[-1])
        self.assertIsNone(compare(a, a, r, [dict(r[0], answer_id=42), r[1]])[-1])
        split = [r[0], dict(r[1], first_offset_s=.1)]
        reversed_order = [dict(r[0], first_offset_s=.1), r[1]]
        self.assertIsNone(compare(a, a, split, reversed_order)[-1])
        with self.assertRaises(ValueError):
            compare(a, a, r, [dict(r[0], cached=128), r[1]])

    def test_mismatched_memory_limit(self):
        with self.assertRaisesRegex(ValueError, 'incompatible configurations'):
            list(pairs(3066, 3069))

    def test_observed_divergence(self):
        data = list(pairs(3066, 3067))[1:]
        self.assertEqual(len(data), 12)
        self.assertTrue(all(row[6:8] == (0, 1) for row in data[:11]))
        self.assertEqual(data[11][6:], (1, 0, '1+1+6', '1+7', None))

    def test_controlled_batches(self):
        from memory import compare as compare_memory
        from native import rows
        from baseline import summary
        all_pairs = list(pairs(3069, 3070))[1:]
        self.assertEqual([x[2] for x in all_pairs], list(range(28)))
        self.assertEqual(sum(x[4] for x in all_pairs), 115)
        self.assertTrue(all(x[6:8] == (0, 1) and x[-1] is not None for x in all_pairs))
        a, b = [[x for x in rows('devices') if x['run'] == run] for run in (3069, 3070)]
        increase, free = compare_memory(a, b)
        self.assertLess(increase, .00001)
        self.assertEqual(free, 2227)
        ref, candidate = (list(summary(run))[1:] for run in (3069, 3070))
        self.assertEqual(len(candidate), 10)
        self.assertEqual([x[1:5] for x in ref], [x[1:5] for x in candidate])
        self.assertTrue(all(float(x[8]) > float(y[8]) for x, y in zip(ref, candidate)))

    def test_large_batch(self):
        from native import report, rows
        data = [r for r in report() if r['run'] == 3067]
        self.assertEqual(data[0]['estimate_delta'], 0)
        self.assertEqual(data[0]['free_mib'], 4792)
        self.assertEqual(data[-2]['overlap_s'], 0.)
        self.assertAlmostEqual(data[-1]['overlap_s'], 2.259, places=3)
        for case in (12, 13):
            c, = [r for r in rows('calls') if r['run'] == 3067 and r['case'] == case]
            self.assertEqual((c['sessions'], c['input'], c['output'], c['preemptions']),
                             (8, 524288, 256, 0))
            hits = [r['cached'] for r in rows('requests')
                    if r['run'] == 3067 and r['case'] == case]
            self.assertEqual(hits, [524160 if case == 13 else 0] * 8)
