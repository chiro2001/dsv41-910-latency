import unittest

from flat_pairs import control_for, parent
from operation_pairs import controls
from projection_params import stage


class Params(unittest.TestCase):
    def test_roles(self):
        self.assertEqual(parent(2761), 2525)
        for build in range(2749, 2761):
            self.assertEqual(stage(build, "query"), 5120)
            self.assertEqual(stage(build, "kv"), (0, 2048, 3072)[(build-2749) % 3])
            with self.assertRaises(ValueError):
                stage(build, "query", gain=4096)
        pairs = {tuple(k[-2:]) for k in controls(2761)}
        for target in range(2749, 2761):
            other = control_for(2761, target)
            if other != 2525:
                self.assertIn((other, target), pairs)
        self.assertIn((2754, 2760), pairs)
