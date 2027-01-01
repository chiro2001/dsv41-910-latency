from pathlib import Path
import unittest

from critical_path import read, verify


class TestTraces(unittest.TestCase):
    root = Path(__file__).resolve().parent

    def test_coverage(self):
        data = read(self.root)
        self.assertEqual(len(verify(data)), 32)
        data["route"][0] = data["route"][1]
        with self.assertRaises(ValueError):
            verify(data)

    def test_shifted_rows(self):
        for name, field in (("segments", "plain_us"), ("route", "front_us"),
                            ("activation", "later_us"), ("up", "rem3_us")):
            with self.subTest(name=name, field=field):
                data = read(self.root)
                data[name][0][field] += 10000
                with self.assertRaises(ValueError):
                    verify(data)

    def test_relative_times(self):
        data = read(self.root)
        data["activation"][0]["half_us"] = -1
        with self.assertRaises(ValueError):
            verify(data)
