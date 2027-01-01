import unittest
from w2_resident import address, dependency, BLOCK


class TestW2(unittest.TestCase):
    def test_space(self):
        for a, b, s, n, total in ((40, 192, 8, 2, 480), (18, 180, 3, 2, 402), (18, 180, 3, 1, 384)):
            self.assertEqual(address(a*1024, b*1024, s*1024, n), total*1024)
        with self.assertRaises(ValueError):
            address(BLOCK-32, 180*1024, 3072, 2)

    def test_events(self):
        for slots in (1, 2):
            for whole in (False, True):
                for t in range(5):
                    self.assertEqual(dependency(t, slots, whole), (t if whole else 12*t, t*BLOCK))
                for arg in ("release_a1", "release_a2"):
                    with self.assertRaises(ValueError):
                        dependency(4, slots, whole, **{arg: False})
        with self.assertRaises(ValueError):
            dependency(4, 1, True, stride=BLOCK-32)

    def test_fixed_load_controls(self):
        from flat_pairs import first, control_for
        self.assertEqual(first(2399), 2387)
        for base in (2387, 2393):
            for n in range(base, base+3):
                self.assertEqual(control_for(2399, n+3), n)
