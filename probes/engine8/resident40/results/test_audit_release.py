from pathlib import Path
import unittest

from audit_release import errors, report


class TestRelease(unittest.TestCase):
    def test_reference(self):
        a = (128, 7., 6.97, 6.98)
        b = (2048, 7.5, 7.48, 7.49)
        check = lambda rows: errors([7., 7.5], [6.99, 7.51], rows)
        short, long = check([a, b])
        self.assertEqual(short["screen_overestimate_us"], 20.)
        self.assertEqual(long["saved_us"], -10.)
        for bad in ([b, a], [a], [a, b, b], [a, (*b[:3], float("nan"))], [a, (2048, 7., 7., 7.)]):
            with self.assertRaises(ValueError):
                check(bad)

    def test_release(self):
        result = report(Path(__file__).resolve().parent)
        self.assertEqual(result["latest"]["tasks"], 3)
        self.assertEqual([x["length"] for x in result["deltas"]], [128, 2048])
