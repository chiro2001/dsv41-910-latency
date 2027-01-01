import unittest

from flat_pairs import parent, control_for
from w1_ring import activation, simulate


class Lookahead(unittest.TestCase):
    def test_ring(self):
        self.assertEqual(parent(2526), 2397)
        for b in range(2514, 2526):
            lag = (0, 1, 1, 0, 2, 2)[(b-2514) % 6]
            self.assertEqual(control_for(2526, b), b-(b-2514) % 3)
            for waves in range(10):
                for tail in (0, 64, 128, 192):
                    self.assertEqual(simulate(b, waves, tail), lag*max(waves-1, 0))
            if lag:
                for options in (dict(leak=True), dict(bad_slot=True)):
                    with self.assertRaises(ValueError):
                        simulate(b, 4, 192, **options)

    def test_first_pair(self):
        self.assertEqual(parent(2629), 2525)
        for b in range(2617, 2629):
            policy = (b-2617) % 3
            self.assertEqual(control_for(2629, b), b-policy)
            for waves in range(10):
                for tail in (0, 64, 128, 192):
                    self.assertEqual(simulate(b, waves, tail), 2*max(waves-1, 0))
                    n = waves+bool(tail)
                    actions = activation(b, n)
                    self.assertEqual(actions.count("use"), n)
                    self.assertEqual(actions.count("copy"), int(n > 0 or policy > 0))
                    self.assertEqual(actions.count("load"), int(n > 0 or policy == 2))
                    if n:
                        self.assertEqual(actions.index("load") < actions.index("mask"), policy == 2)
                        self.assertEqual(actions.index("copy") < actions.index("mask"), policy > 0)
            if policy == 1:
                with self.assertRaises(ValueError):
                    activation(b, 0, omit_drain=True)

    def test_release_with_gate(self):
        self.assertEqual(parent(2661), 2525)
        for start in (2649, 2655):
            for j in range(6):
                self.assertEqual(control_for(2661, start+j), start+(3 if j >= 3 else 0))


class Steps(unittest.TestCase):
    def test_stages(self):
        from w1_ring import chunks, simulate
        for build in range(2733, 2745):
            for w in (64, 128, 192):
                z = list(chunks(build, w))
                self.assertEqual(sum(q[3]*512 for q in z), 5120*w//2)
                self.assertEqual([i for start, k, _, _ in z for i in range(start, start+k, 64)],
                                 list(range(0, 5120, 64)))
                self.assertTrue(all(a[2] != b[2] for a, b in zip(z, z[1:])))
                self.assertEqual(z[-1][2], 32768)
                for n in range(10):
                    self.assertEqual(simulate(build, n, w), 2*max(n-1, 0))
