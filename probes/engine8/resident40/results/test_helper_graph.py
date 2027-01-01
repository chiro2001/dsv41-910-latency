import unittest

from helper_graph import BASE, BYTES, RANKS, choices, loads, mapping, partition, price


class Helpers(unittest.TestCase):
    def test_coverage(self):
        families = choices()
        counts = (3, 7, 2, 1, 5, 6, 4, 6)
        for (name, plans), n in zip(families.items(), (8, 35, 64, 4096), strict=True):
            self.assertEqual(len(set(plans)), n)
            self.assertEqual(plans[0], BASE)
            for plan in plans:
                self.assertEqual(sum(loads(plan, counts)), 4 * sum(counts))
                for i, mask in enumerate(plan):
                    self.assertEqual(mask.bit_count(), 4)
                    self.assertTrue(mask >> i & 1)
                    self.assertEqual(sum(m >> i & 1 for m in plan), 4)
                    if name != 'directed':
                        self.assertTrue(all((mask >> j & 1) == (plan[j] >> i & 1) for j in RANKS))
                    if name != 'partition':
                        self.assertEqual((mask & 15) ^ (mask >> 4), 15)
        self.assertEqual(set(families['residue']),
                         set(families['partition']) & set(families['symmetric']))
        self.assertTrue(set(families['symmetric']) <= set(families['directed']))

    def test_price(self):
        self.assertEqual(BYTES, 2949120)
        self.assertEqual(price(BASE, (5, 5, 5, 4, 3, 4, 4, 4)), (19, 5))
        for callback, args in [(loads, (BASE, [0] * 8)), (loads, (BASE, [5] * 8)),
                               (mapping, (64, False)), (mapping, (4096, True)),
                               (partition, (7,)), (partition, (271,))]:
            with self.assertRaises(ValueError):
                callback(*args)
