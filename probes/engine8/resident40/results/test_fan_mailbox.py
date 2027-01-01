import unittest

from fan_mailbox import Mailbox, LANES
from fan_tree import stages, SHAPES


class FanMailbox(unittest.TestCase):
    def test_last_two_generations(self):
        self.assertEqual(tuple(LANES), SHAPES)
        for rank in range(8):
            box = Mailbox(rank, 100)
            sent = {}
            calls = 100
            sequences = [SHAPES, (SHAPES[2], SHAPES[3]), SHAPES[::-1]]
            sequences.extend((shape,) for shape in SHAPES)
            for seq in sequences:
                for shape in seq:
                    calls += 1
                    for stage in stages(shape):
                        for sender in range(8):
                            if rank in stage.peers(sender, 29, True):
                                group = sender // stage.stride * stage.stride
                                sent[sender] = (calls, group, stage.stride)
                box.advance(seq, calls)
                self.assertEqual(len(sent), 7)
                for sender, (last, first, width) in sent.items():
                    for age in range(2):
                        expected = last * 40 - age, first, width
                        self.assertEqual(box.last(sender, age), expected)

    def test_no_uninitialized_history(self):
        box = Mailbox(3, 0)
        for shapes, calls in [([(2, 4)], 1), ([(8,)], 2), ([], 0)]:
            with self.assertRaises(ValueError):
                box.advance(shapes, calls)
            self.assertEqual((box.calls, box.writes), (0, {}))
        box.advance([(8,), (4, 2), (2, 2, 2)], 3)
        self.assertEqual(box.last(4, 0), (40, 4, 1))
        self.assertEqual(box.last(0, 1), (79, 0, 1))
        self.assertEqual(box.last(7, 1), (119, 4, 4))
        with self.assertRaises(ValueError):
            box.last(7, 2)
