import unittest
from pathlib import Path

from split_path import read, replay
from operation_pairs import controls


class Split(unittest.TestCase):
    def test_response(self):
        waits = [(0., 1., [(1., 0.)]), (2., 4., [(4., -1.), (3.75, .5)])]
        self.assertEqual(replay(1., waits), .25)
        self.assertEqual(replay(1., waits[:1], .5), .5)
        self.assertEqual(replay(-1., waits[:1]), 0.)
        self.assertEqual(replay(.125, []), .125)
        with self.assertRaises(ValueError):
            replay(0., [(1, 2, [(3, 2)])])

    def test_frozen(self):
        rows = read(Path(__file__).resolve().parent)
        self.assertEqual(rows["eight_24", "test", 128, 1.5, 0], (122.181, 34.02))
        self.assertLess(rows["eight_24", "test", 2048, 1.5, 1][1], 0)
        pairs = {(a, b) for *_, a, b in controls(2788)}
        self.assertIn((2779, 2778), pairs)
        self.assertIn((2785, 2787), pairs)
