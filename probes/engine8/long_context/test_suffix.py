import unittest
import suffix


class TestSuffix(unittest.TestCase):
    def test_checks(self):
        records = suffix.read()
        refs = [r for r in records if r['reference'] == r['case']]
        self.assertGreaterEqual(len(refs), 5)
        self.assertTrue(all(suffix.matched(r) for r in refs))
        ref = refs[0]
        with self.assertRaises(ValueError):
            suffix.verify(dict(ref, cached=128), ref)
        with self.assertRaises(ValueError):
            suffix.verify(dict(ref, seed=987), ref)
        for bad in (dict(counts_match=0), dict(matching_start=0), dict(first_logp_equal=0)):
            self.assertFalse(suffix.matched(dict(ref, **bad)))

    def test_not_assuming_a_hit(self):
        r = dict(suffix.read()[0], input=131072, suffix=128, cached=129024, logprobs=0)
        self.assertEqual(next(suffix.summary([r]))[1], 0)

    def test_observations(self):
        r = suffix.read()
        self.assertEqual(len(r), 47)
        self.assertEqual([r[i]['matching_start'] for i in (2, 4, 6)], [256, 0, 2])
        self.assertEqual([r[i]['matching_start'] for i in (24, 26)], [27, 256])
        self.assertTrue(suffix.matched(r[26]))
        self.assertEqual([x['case'] for x in r if x['top1_equal'] == 0], [40, 45])
        self.assertTrue(all(ok < count for _, ok, count, _, _ in suffix.summary(r)))
