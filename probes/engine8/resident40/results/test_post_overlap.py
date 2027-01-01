import unittest

from post_overlap import graph, offsets


class TestOverlap(unittest.TestCase):
    def test_placement(self):
        self.assertEqual(len(offsets()), 12)
        with self.assertRaises(ValueError):
            offsets(skip_blocks=199)

    def test_all_arms(self):
        for terminal in (False, True):
            for arm in range(8):
                order = graph(arm, terminal)
                self.assertEqual(sum(node[0] == "consume" for node in order), 144)
                self.assertEqual(sum(node[0] == "notify" for node in order), 384)
                self.assertEqual(sum(node[0] == "copy" for node in order), 480)
                with self.assertRaises(ValueError):
                    graph(arm, terminal, wait_sender=False)
                if arm & 4 and not terminal:
                    with self.assertRaises(ValueError):
                        graph(arm, terminal, finish=False)
