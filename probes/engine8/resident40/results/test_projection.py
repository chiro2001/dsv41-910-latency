"""使用小型合成记录，确保不会将另一份主干或含参考的记录当作正式投影。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from verify_tail import check_projection


class ProjectionTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.draft = {n: dict(reference=int(n == 3), resident=7, ranks=8, t5=2368, fused_per_rank=11840)
                      for n in (3, 4)}
        self.rows = ["run,check_run,build,reference,ranks,columns,graphs_per_rank,checked_columns_per_rank,"
                     "packed_bytes_per_rank,kv_tokens,min_free_bytes,peak_reserved_bytes",
                     "3,3,7,1,8,5,2368,11840,8290304,38870,712572928,63535316992",
                     "4,3,7,0,8,5,2368,0,8290304,38870,712572928,63535316992"]

    def attempt(self, rows):
        (self.folder / "projection-checks.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        check_projection(self.folder, self.draft)

    def test_pair(self):
        self.attempt(self.rows)
        self.attempt(self.rows[:2])

    def test_mismatch(self):
        for col, value in ((1, 4), (2, 8), (3, 1), (4, 7), (5, 4), (6, 2367),
                           (7, 1), (8, 8290303), (9, 4096), (10, 0)):
            with self.subTest(field=col), self.assertRaises(ValueError):
                row = self.rows[2].split(",")
                row[col] = str(value)
                self.attempt(self.rows[:2] + [",".join(row)])

    def test_missing_or_repeated(self):
        for rows in (self.rows[::2], self.rows + self.rows[-1:], self.rows[:1] + self.rows[:0:-1]):
            with self.assertRaises(ValueError):
                self.attempt(rows)
