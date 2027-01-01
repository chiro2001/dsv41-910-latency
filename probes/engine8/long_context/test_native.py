import unittest
import native


class TestNative(unittest.TestCase):
    def test_baseline(self):
        lines = [r for r in native.report() if r['run'] == 3065]
        self.assertEqual(len(lines), 7)
        self.assertEqual(lines[0]['free_mib'], 4730)
        self.assertEqual(lines[0]['estimate_delta'], 0)
        self.assertAlmostEqual(lines[0]['process_gib'], 56.280, places=3)
        pair = [r for r in native.rows('requests')
                if r['run'] == 3065 and r['case'] in (4, 5)]
        self.assertEqual(len(pair), 2)
        self.assertEqual(len({(r['prompt_id'], r['answer_id']) for r in pair}), 1)
        self.assertAlmostEqual(510 / sum(r['decode_s'] for r in pair), 91.711, places=3)
        counters = [(x['drafts'], x['verified'], x['accepted'])
                    for x in native.rows('calls') if x['run'] == 3065 and x['case'] in (4, 5)]
        self.assertEqual(counters, [(82, 410, 178)] * 2)

    def test_batch_overlap(self):
        c = dict(next(native.rows('calls')), sessions=2, elapsed_s=5.)
        a = dict(next(native.rows('requests')), decode_s=2.)
        b = dict(a, session=1, prompt_id=9, first_offset_s=2.5)
        d = native.call_summary(c, [a, b])
        self.assertEqual(d['overlap_s'], 0.)
        self.assertEqual(d['decode_window_tps'], 126 / 4.5)
        b['first_offset_s'] = .75
        self.assertEqual(native.call_summary(c, [a, b])['overlap_s'], 1.25)
        with self.assertRaises(ValueError):
            native.call_summary(c, [a, dict(b, prompt_id=a['prompt_id'])])
        with self.assertRaises(ValueError):
            native.call_summary(dict(c, accepted=999), [a, b])

    def test_reject_missing_devices(self):
        with self.assertRaises(ValueError):
            native.device_summary(list(native.rows('devices'))[1:8])
