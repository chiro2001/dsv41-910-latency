from itertools import product
from pathlib import Path
import unittest

from flat_pairs import control_for
from release_cost import FIELDS, SEEDS, LENGTHS, slope, verify, gain, indexed, TRAIN, TEST


class ReleaseCost(unittest.TestCase):
    def test_train(self):
        self.assertFalse(set(TRAIN) & set(TEST))
        self.assertEqual(slope([(2, 4), (-1, -2)]), 2)
        self.assertEqual(slope([(1, -2)]), 0)
        with self.assertRaises(ValueError):
            slope([(0, 1)])
        old = indexed(Path(__file__).resolve().parent, 2788)
        self.assertAlmostEqual(gain(old, TEST, 128, 2, (2776, 2782)), 2.296, places=3)
        self.assertEqual(control_for(2929, 2917), 2920)
        self.assertEqual(control_for(2929, 2927), 2926)

    def test_boundaries(self):
        sample = []
        for n, l, p in product(range(2913, 2917), LENGTHS, range(2905, 2913)):
            v = dict.fromkeys(FIELDS.split(), 1.)
            v.update(run=n, seed=SEEDS[n-2913], length=l, probe=p, span_us=5., max_local_us=6.,
                     sender={2911: 1, 2912: 36}.get(p, 42), cut=4*(p-2905) if p < 2911 else 12)
            sample.append(v)
        self.assertEqual(len(verify(sample)), 64)
        for bad in (sample[:-1], sample+sample[:1], [dict(sample[0], post_us=0)]+sample[1:],
                    [dict(sample[0], sender=1)]+sample[1:]):
            with self.assertRaises(ValueError):
                verify(bad)
