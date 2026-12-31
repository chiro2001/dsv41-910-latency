"""回归已发布的专家布局和预填充数据，拒绝覆盖不全或混入校验成绩。"""
import csv
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest

from verify_experts import verify

HERE = Path(__file__).resolve().parent


class ExpertChecks(unittest.TestCase):
    def test_results(self):
        layouts, cases, conversions, requests = verify(HERE)
        self.assertGreaterEqual(layouts, 29)
        self.assertEqual(cases, 16)
        self.assertGreaterEqual(conversions, 2)
        self.assertGreaterEqual(requests, 8)

    def reject(self, name, edit):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for item in ("helper-1660", "prefill-1661", "expert-layouts", "draft-checks",
                         "tile-checks", "restore-1649", "requests", "prefill-engine"):
                filename = item + ".csv"
                copyfile(HERE / filename, root / filename)
            file = root / (name + ".csv")
            with file.open(newline="") as stream:
                rows = list(csv.reader(stream))
            edit(rows)
            with file.open("w", newline="") as stream:
                csv.writer(stream).writerows(rows)
            with self.assertRaises(ValueError):
                verify(root)

    def test_missing_method(self):
        self.reject("prefill-1661", lambda rows: rows.pop())

    def test_partial_commit(self):
        self.reject("tile-checks", lambda rows: rows[2].__setitem__(11, "959"))

    def test_wrong_mode(self):
        self.reject("prefill-engine", lambda rows: rows[1].__setitem__(2, "0"))

    def test_missing_zeroes(self):
        self.reject("prefill-engine", lambda rows: rows[1].__setitem__(11, "0"))

    def test_duplicate_frame(self):
        self.reject("prefill-engine", lambda rows: rows.append(rows[1]))
