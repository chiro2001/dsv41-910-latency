from itertools import product
from unittest import TestCase

from sparse_pair import pair


class SparsePair(TestCase):
    def test_crossing(self):
        table = [(13*i+17) % 64 for i in range(64)]
        table[3], table[13] = -1, 73
        for ratio in (1, 2):
            size = 128//ratio
            boundary = (0, 1, size-1, size, size+1, 3*size, 13*size, 64*size-1, 64*size, -1)
            for x, y, end, stride in product(boundary, boundary, (1, size, size*64), (65536, 2**29)):
                args = x, y, table, 64, stride, ratio, end
                baseline = pair(*args, False, 0)
                for packed, reuse in product((False, True), range(3)):
                    self.assertEqual(pair(*args, packed, reuse), baseline)

    def test_last(self):
        pages = list(reversed(range(64)))
        for mode in range(3):
            args = 2, 129, pages, 64, 65536, 1
            x, y = pair(*args, 130, True, mode)
            self.assertGreater(x, y)
            self.assertEqual(pair(*args, 131, True, mode), (y, x))
