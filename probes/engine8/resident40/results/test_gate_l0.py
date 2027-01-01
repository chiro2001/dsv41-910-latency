import unittest
from pathlib import Path
from gate_l0 import check, table, FIELDS


class TestGate(unittest.TestCase):
    def test_capacity(self):
        rows = table(Path(__file__).resolve().parent, "gate-l0-2424.csv", FIELDS)
        self.assertEqual(len(check(rows)), 4)
        for bad in (rows[1:], rows+rows[:1], [dict(rows[0], spill_us=100), *rows[1:]]):
            with self.assertRaises(ValueError):
                check(bad)
