import unittest
from unittest.mock import patch

import emission
import native


class TestEmission(unittest.TestCase):
    def test_warm_pairs(self):
        pairs = list(emission.report())
        self.assertEqual([x[:3] for x in pairs], [(run, length, n) for run in (3069, 3070)
                                                  for length in (8192, 131072, 524288)
                                                  for n in (1, 2, 4, 8)])
        self.assertEqual(pairs[11], (3069, 524288, 8, 4068, 4398.318, 924.9))
        # 改变调用编号和记录顺序，热对选择及求和应保持不变。
        batches = list(emission.measurements())
        for c, requests, r in batches:
            for item in (c, *requests, r):
                item['case'] += 100
        with patch.object(emission, 'measurements', return_value=reversed(batches)):
            self.assertEqual(list(emission.report()), pairs)

    def test_history_and_supplement(self):
        req = list(native.rows('requests'))
        history = [r for r in req if r['run'] <= 3070]
        new = [r for r in req if r['run'] == 3073]
        self.assertEqual(len(history), 308)
        self.assertEqual(len(new), 16)
        self.assertEqual(req[:len(history)], history)
        for k, size in (('prompt_id', 27), ('answer_id', 52)):
            numbers = list(dict.fromkeys(r[k] for r in history))
            self.assertEqual(numbers, list(range(1, size + 1)))
            self.assertTrue(all(r[k] in numbers for r in new))

    def test_reject_unmatched_windows(self):
        windows = list(emission.rows())
        for bad in (windows[:-1], windows + windows[-1:], windows + [dict(windows[0], case=100)]):
            with patch.object(emission, 'rows', return_value=bad), self.assertRaises(ValueError):
                list(emission.report())

    def test_reject_invalid_warm_calls(self):
        pair = [x for x in emission.measurements()
                if x[0]['run'] == 3069 and x[0]['input'] == 131072 and x[0]['sessions'] == 1]
        a, (c, requests, window) = pair
        for call, req in ((dict(c, reset=1), requests), (dict(c, reset=0), requests),
                          (dict(c, preemptions=1), requests), (c, [dict(requests[0], cached=0)]),
                          (c, [dict(requests[0], answer_id=999)])):
            with patch.object(emission, 'measurements', return_value=[a, (call, req, window)]):
                with self.assertRaises(ValueError):
                    list(emission.report())

    def test_return_intervals(self):
        c, requests, single = next(emission.measurements())
        with self.assertRaisesRegex(ValueError, 'incomplete single-session'):
            emission.check_window(c, [dict(requests[0], decode_s=1.)], single)
        for invalid in (dict(interval_p95_ms=None), dict(stable_tps=None), dict(stable_ms=None),
                        dict(deliveries=0),
                        dict(stable_tokens=single['output']), dict(stable_intervals=10)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                emission.validate(dict(single, **invalid))
