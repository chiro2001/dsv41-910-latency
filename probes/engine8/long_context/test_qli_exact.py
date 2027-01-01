import csv
from pathlib import Path
import unittest
from qli_exact import summary


class TestReplay(unittest.TestCase):
    def test_record(self):
        with Path(__file__).with_name('qli_exact.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(list(summary(rows))), 12)
        for change in (dict(raw_diff_rows='1'), dict(slice_5_us='nan'), dict(seed='0'), dict(rounds='0')):
            with self.assertRaises(ValueError):
                list(summary([dict(rows[0], **change), *rows[1:]]))
        with self.assertRaises(ValueError):
            list(summary(rows[:-1]))
