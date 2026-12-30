import tempfile
from pathlib import Path
import unittest

import prefix_lane


class PrefixTest(unittest.TestCase):
    def test_count(self):
        self.assertEqual(prefix_lane.expected_joins({"ix95": {"pages": 0}}, 3), 102)
        self.assertEqual(prefix_lane.expected_joins({"ix95": {"pages": 5}}, 3), 98)
        self.assertEqual(prefix_lane.expected_joins({"ix95": {"pages": 15}}, 3), 90)
        for n in (-5, 4, 20, 5.0):
            with self.subTest(n=n), self.assertRaises(ValueError):
                prefix_lane.expected_joins({"ix95": {"pages": n}}, 3)

    def test_moved(self):
        self.assertEqual(prefix_lane.moved_sums({}, 3), 0)
        h = dict(ix95=dict(pages=5), next223=dict(captured=94, count=98, diff=0, calls=98))
        self.assertEqual(prefix_lane.moved_sums(h, 3), 98)
        for key in h["next223"]:
            h["next223"][key] += 7
            self.assertRaises(ValueError, prefix_lane.moved_sums, h, 3)
            h["next223"][key] -= 7

    def test_stage_once(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "out"
            prefix_lane.stage(out)
            self.assertEqual(sorted(p.name for p in out.iterdir()), ["attention.py", "pipeline.py"])
            self.assertIn("dynamic910._record_limit!=512", (out / "attention.py").read_text())
            self.assertIn("main.wait_stream(ix_stream)", (out / "pipeline.py").read_text())
            with self.assertRaises(FileExistsError):
                prefix_lane.stage(out)


if __name__ == "__main__":
    unittest.main()
