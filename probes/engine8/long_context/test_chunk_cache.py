import unittest
from chunk_cache import load, summary, validate


class TestCache(unittest.TestCase):
    def test_pair(self):
        data = list(summary(load()))
        self.assertEqual([r[-1] for r in data], [0, 0, 1, 1])
        self.assertEqual([r[-2] for r in data], [-1, -1, 0, 0])
        self.assertEqual([r[4] for r in data], [798, 798, 0, 0])

    def test_corrupt(self):
        cases = (dict(norm_diff=1), dict(physical_checked=0), dict(physical_reads_equal=0),
                 dict(last_tile=256), dict(counts_equal=0), dict(first_output=256), dict(full_tiles=6000))
        for changes in cases:
            with self.subTest(changes), self.assertRaises(ValueError):
                validate(dict(load()[-1], **changes))

    def test_partial(self):
        data = load()
        data[-1]['physical_equal'] = '0'
        self.assertEqual(list(summary(data))[-1][-3:], [1, 0, 0])
        with self.assertRaises(ValueError):
            list(summary(data[:-1]))
