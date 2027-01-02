import random
import unittest
from w13_exchange import PLANE, WORDS_PER_RANK, budget, inside, pack, restore


class TestExchange(unittest.TestCase):
    def test_tile(self):
        for offset in range(PLANE):
            self.assertEqual(inside(inside(offset)), offset)
            word, nibble = divmod(offset, 8)
            src = (word % 8) * 64 + (word & 56) + word // 64
            for step in (1, 2, 4):
                if bool(src & (8 * step)) != bool(nibble & step):
                    src ^= 8 * step
                    nibble ^= step
            self.assertEqual(inside(offset), src * 8 + nibble)

    def test_packets(self):
        rng = random.Random(17)
        for rank in range(8):
            for half in range(96):
                for side in range(4):
                    pos = (half * 4 + side) * 9 * 80 * PLANE
                    dest, off = pack(rank, pos)
                    self.assertEqual(dest, rank // 4 * 4 + side)
                    self.assertEqual(off // (WORDS_PER_RANK // 4), rank ^ dest)
                    self.assertEqual(restore(dest, off), (rank, pos))
            for pos in [0, WORDS_PER_RANK - 1] + [rng.randrange(WORDS_PER_RANK) for _ in range(1000)]:
                self.assertEqual(restore(*pack(rank, pos)), (rank, pos))
                self.assertEqual(pack(*restore(rank, pos)), (rank, pos))

    def test_bounds(self):
        for fn in (pack, restore):
            for pair in ((8, 0), (-1, 0), (0, -1), (0, WORDS_PER_RANK), (True, 1)):
                with self.assertRaises(ValueError):
                    fn(*pair)

    def test_cost(self):
        b = budget()
        self.assertEqual(b['net_bytes'], (40 * 405 - 405 - 1080) * 2**20)
        self.assertAlmostEqual(b['mean_ms'], 8.727432, places=5)
        self.assertAlmostEqual(b['serial_chunk_ms'], 349.09727, places=4)
