import unittest

import iteration_cost as cost
from native import rows


class TestCosts(unittest.TestCase):
    def test_same_six_calls(self):
        real, dummy = cost.read()
        baseline = [c for c in rows('calls') if c['run'] == 3066]
        for a, b, c in zip(real, dummy, baseline):
            self.assertEqual(a['case'], b['case'])
            self.assertEqual((a['input'], a['cached']), (b['input'], b['cached']))
            for k in ('input', 'drafts', 'verified', 'accepted', 'output'):
                self.assertEqual(a[k], c[k])
        self.assertEqual(real[0]['drafts'], 11)
        self.assertEqual(dummy[0]['drafts'], 63)
        self.assertEqual(dummy[0]['accepted'], 0)
        self.assertGreater(real[1]['drafts'], dummy[1]['drafts'])
        self.assertLess(real[3]['drafts'], dummy[3]['drafts'])
        self.assertGreater(dummy[0]['pool_bytes'], real[0]['pool_bytes'])

    def test_constructor_only(self):
        real, dummy = list(cost.report())[:2]
        self.assertAlmostEqual(real['startup'] - dummy['startup'], 67.866, places=3)
        for group in (real, dummy):
            self.assertEqual(group['combined'], group['startup'] + group['requests'])
