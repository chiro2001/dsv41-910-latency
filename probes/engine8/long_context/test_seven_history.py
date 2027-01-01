import unittest

import seven_checks
from seven_history import compare, load


class TestHistory(unittest.TestCase):
    def test_match(self):
        self.assertIn([3177, 64, 32, 65344, 1127482, 3, 128, 1, 1],
                      list(compare(load(), seven_checks.load())))

    def test_missing(self):
        data = load()
        for rows in ([], data[1:], data[:-1], data+data):
            with self.assertRaises(ValueError):
                list(compare(rows, seven_checks.load()))
        with self.assertRaises(ValueError):
            list(compare(data, []))

    def test_guard(self):
        for i, name, value in ((1, 'full_long', 2), (1, 'hits', 18), (2, 'selected_changed', 7),
                               (2, 'exit_changes', 1), (2, 'full_rows', 65343), (2, 'readback', 1),
                               (2, 'first_frame', 32), (2, 'decode_changes', 2), (2, 'replay_long', 31)):
            rows = load()
            rows[i][name] = value
            with self.subTest(name=name), self.assertRaises(ValueError):
                list(compare(rows, seven_checks.load()))
