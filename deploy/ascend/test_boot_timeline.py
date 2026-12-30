import unittest

from boot_timeline import compare, parse


class StartupTests(unittest.TestCase):
    def test_midnight_and_no_raw_text(self):
        data = parse([
            'INFO 12-31 23:59:59 [host] private-id',
            'TRITON_CACHE start npubin 43',
            'INFO 01-01 00:00:02 Loading model from scratch...',
            'BOOT_S canary_begin 43.123',
            'BOOT_S bad_name 45.000',
            'Warmup complete private-value',
            'Measured 128 0',
            'INFO 01-01 00:03:00 Graph capturing finished in 1 secs',
        ])
        self.assertEqual(data['stages_s'], {'load': 3})
        self.assertEqual(data['npubin'], {'start': 43})
        self.assertEqual(data['boot_elapsed_s'], {'canary_begin': 43.123})
        self.assertEqual(data['markers'], {'Warmup complete': 1, 'Measured': 1})
        self.assertNotIn('private', str(data))

    def test_skip_missing_and_out_of_order_stages(self):
        a = dict(stages_s=dict(engine=1, load=3, warmup=4, captured=8))
        b = dict(stages_s=dict(engine=5, load=4, captured=16))
        result = compare(a, b)['common_intervals']
        self.assertEqual([i['end'] for i in result], ['engine','captured'])
        self.assertEqual(result[-1]['extra_s'], 4)
        self.assertEqual(compare(a, parse([]))['common_intervals'], [])

    def test_timeout_does_not_imply_profiler_or_completed_canary(self):
        data = parse(['INFO 12-30 01:01:00 Starting',
                      'INFO 12-30 01:10:01 ACL graph replay is active for the V2 target model',
                      'BOOT_S canary_begin 550.001'])
        self.assertEqual(data['stages_s'], {'replay': 541})
        self.assertEqual(data['markers'], {})
        self.assertNotIn('canary_done', data['boot_elapsed_s'])
