import unittest
from pathlib import Path
from audit_flat import FIELDS, coverage, read, table, verify_owner


class TestFlat(unittest.TestCase):
    def test_complete(self):
        self.assertIn(2368, coverage(Path(__file__).resolve().parent))

    def test_bad_cold_records(self):
        root = Path(__file__).resolve().parent
        row = table(root, "flat-owner.csv", FIELDS)[0]
        drafts = read(root, "draft-checks.csv")
        for field in FIELDS.split():
            with self.assertRaises(ValueError):
                verify_owner([{**row, field: -1}], drafts, 2368)
        for bad in ([], drafts+drafts):
            with self.assertRaises(ValueError):
                verify_owner([row], bad, 2368)

    def test_static_w2_build(self):
        root = Path(__file__).resolve().parent
        rows = table(root, "flat-owner.csv", FIELDS)
        drafts = read(root, "draft-checks.csv")
        self.assertEqual(verify_owner(rows[:4], drafts, 2439), [2368, 2369, 2370, 2439])
        for changes in (dict(build=2316), dict(check=0), dict(run=2371)):
            with self.assertRaises(ValueError):
                verify_owner(rows[:3]+[{**rows[3], **changes}], drafts, 2439)
        with self.assertRaises(ValueError):
            verify_owner(rows[:2]+rows[3:4], drafts, 2439)

    def test_two_panel_w1(self):
        root = Path(__file__).resolve().parent
        rows = table(root, "flat-owner.csv", FIELDS)
        drafts = read(root, "draft-checks.csv")
        self.assertEqual(verify_owner(rows[:7], drafts, 2614)[-2:], [2441, 2614])
        for changes in (dict(build=2397), dict(check=0), dict(run=2442)):
            with self.assertRaises(ValueError):
                verify_owner(rows[:6]+[{**rows[6], **changes}], drafts, 2614)
