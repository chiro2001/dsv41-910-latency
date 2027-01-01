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
