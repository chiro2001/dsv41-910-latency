import unittest

import expert_replay as replay


class TestExpertReplay(unittest.TestCase):
    def test_invariants(self):
        r = next(replay.rows())
        replay.validate(r)
        for field, value in [('ranks', 7), ('layers', 0), ('elements', r['elements'] - 1),
                             ('route_rows', 0), ('active_experts', 0), ('idle_groups', 999),
                             ('load_max', 0), ('bit_differences', r['elements'] + 1)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                replay.validate(dict(r, **{field: value}))
        with self.assertRaises(ValueError):
            replay.report([r, r])
        # Equal floating-point values can still differ in the sign bit of zero.
        a, = replay.report([dict(r, bit_differences=1, value_differences=0)])
        self.assertEqual(a[-2:], (1, 0))

    def test_batch_frames(self):
        data = [r for r in replay.rows() if r['run'] == 3075]
        self.assertEqual(len(data), 26)
        self.assertEqual(sum(r['elements'] for r in data), 480460800)
        self.assertFalse(any(r['bit_differences'] for r in data))
        for experts in (48, 16):
            for length in (8192, 131072, 524288):
                warm = [r for r in data if r['local_experts'] == experts and r['input'] == length]
                self.assertEqual([r['sessions'] for r in warm], [1, 2, 4, 8])
                self.assertEqual({r['cached'] for r in warm}, {length - 128})

    def test_target_frames(self):
        rows = list(replay.rows())
        replay.report(rows)
        data = [r for r in rows if r['run'] == 3080]
        self.assertEqual([r['input'] for r in data], [128, 131072, 131072, 131072, 524288, 524288])
        self.assertEqual([r['case'] for r in data], list(range(6)))
        self.assertTrue(all(r['sessions'] == 1 and r['local_experts'] == 48 for r in data))
        self.assertEqual(sum(r['elements'] for r in data), 58982400)
        self.assertEqual(sum(r['route_rows'] for r in data), 8640)
        self.assertEqual(sum(r['bit_differences'] for r in data), 0)
        self.assertEqual(max(r['load_max'] for r in data), 18)
