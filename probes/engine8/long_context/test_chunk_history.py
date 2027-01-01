import unittest
from chunk_history import compare, load


class TestHistory(unittest.TestCase):
    def test_late_difference(self):
        a, b = compare(load())
        self.assertEqual(a[1:], [200, 170, 8, 4, 0])
        self.assertEqual(b[1:], [200, 205, 8, 4, 0])

    def test_coverage(self):
        for index, key in [(0, 'hash_diff'), (1, 'ranges'), (2, 'accepted'), (3, 'c2_tiles')]:
            rows = load()
            rows[index][key] = '1'
            with self.assertRaises(ValueError):
                list(compare(rows))

    def test_counters(self):
        rows = load()
        rows[1].update(first_output='-1', first_emission='-1')
        self.assertFalse(list(compare(rows))[0][-1])
