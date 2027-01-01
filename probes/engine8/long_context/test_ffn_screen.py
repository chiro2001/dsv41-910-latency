import unittest
from ffn_screen import screen, read


class WindowTests(unittest.TestCase):
    def test_direction(self):
        early, packed = screen(read())
        self.assertEqual(early[:2], ['partial', 'overlap'])
        self.assertEqual(packed[:2], ['partial', 'single'])
        self.assertTrue(min(early[3:6]) > 0 and max(packed[3:6]) < 0)
        self.assertAlmostEqual(early[5], 199.281)
        self.assertAlmostEqual(packed[5], -361.732)

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            list(screen(read()[:-1]))

    def test_guards(self):
        for key, value in [('status', 'complete'), ('verified', '255'), ('seconds', 'nan'),
                           ('case', '22'), ('arm', 'baseline'), ('batch', '2')]:
            with self.subTest(key=key):
                rows = read()
                rows[2][key] = value
                with self.assertRaises(ValueError):
                    list(screen(rows))
