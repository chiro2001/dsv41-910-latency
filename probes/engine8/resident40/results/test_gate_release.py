import unittest
from gate_release import dependencies
from flat_pairs import parent, control_for


class GateRelease(unittest.TestCase):
    def test_positive(self):
        self.assertEqual(parent(2693), 2525)
        for b in range(2681, 2693):
            group = (b-2681) % 6
            self.assertEqual(control_for(2693, b), b-group)
            deps = dependencies(b)
            for c in range(24):
                self.assertEqual("join" in deps["init", c], group not in (3, 5))
                self.assertIn("join", deps["read", c])

    def test_incomplete(self):
        for b in range(2683, 2687):
            for k in (0, 5, 9, 11, 15, 17, 23):
                for kwargs in (dict(skip=k), dict(omit=2*k), dict(omit=2*k+1)):
                    with self.assertRaises(ValueError):
                        dependencies(b, **kwargs)
            with self.assertRaises(ValueError):
                dependencies(b, no_fix=True)
        for b in (2684, 2686):
            with self.assertRaises(ValueError):
                dependencies(b, premature=True)
