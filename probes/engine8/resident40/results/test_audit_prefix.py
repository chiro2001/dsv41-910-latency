import unittest

from audit_prefix import audit, errors


class TestAudit(unittest.TestCase):
    def test_phases(self):
        batch = [dict(run=str(i), mode=m, build="23", device_task_s=10, other_s=4,
                      init_inside_constructor_s=5, llm_constructor_s=6)
                 for i, m in enumerate(("check", "on", "on"), 1)]
        self.assertEqual(audit([batch])["on"]["constructor_pct"], 60)
        for bad in [batch[1:], batch[::-1], [batch[0], batch[2], batch[1]],
                    [*batch[:2], dict(batch[2], build="24")]]:
            with self.assertRaises(ValueError):
                audit([bad])
        with self.assertRaises(ValueError):
            audit([batch, batch])

    def test_target(self):
        rows = [dict(length=n, quick_us=30, expected_us=10, expected_ms=6.99)
                for n in (128, 2048)]
        result = errors([7, 7], [6.98, 7.01], rows)
        self.assertEqual([r["raw_error_us"] for r in result], [10, 40])
        self.assertEqual([r["corrected_error_us"] for r in result], [-10, 20])
        for bad in (rows[:1], rows[::-1], [rows[0], dict(rows[1], expected_ms=7)]):
            with self.assertRaises(ValueError):
                errors([7, 7], [6.98, 7.01], bad)
