import unittest
from unittest.mock import patch

import cold_matrix
import emission
import native


class TestCold(unittest.TestCase):
    def test_single_source(self):
        c, requests, bursts = next(x for x in emission.measurements()
                                   if (x[0]['run'], x[0]['case']) == (3069, 19))
        row = cold_matrix.cell(c, requests, bursts)
        self.assertEqual(row[3], 8)
        self.assertEqual(row[8:10], (0., 0))
        for invalid in (dict(reset=None), dict(reset=0), dict(input=8192), dict(output=64),
                        dict(temperature=0), dict(preemptions=1), dict(draft_tokens=0)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                cold_matrix.cell(dict(c, **invalid), requests, bursts)
        for invalid in (dict(cached=128), dict(cached=None), dict(run=3073), dict(case=10)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                cold_matrix.cell(c, [dict(requests[0], **invalid), *requests[1:]], bursts)
        with self.assertRaises(ValueError):
            cold_matrix.cell(c, requests, dict(bursts, case=10))
        with self.assertRaisesRegex(ValueError, 'overlapping decode'):
            cold_matrix.cell(c, requests, dict(bursts, all_active=2, stable_intervals=1,
                                               stable_tokens=8, stable_ms=10.,
                                               interval_p95_ms=10., stable_tps=800.))

    def test_matrix(self):
        header, *data = cold_matrix.matrix()
        self.assertEqual([r[2:4] for r in data],
                         [(n, b) for n in (131072, 524288) for b in (1, 2, 4, 8)])
        self.assertEqual([r[1] for r in data], [2, 3, 4, 10, 5, 6, 7, 19])
        for row in data:
            self.assertEqual(row[0], 3069 if row[3] == 8 else 3073)
            self.assertLessEqual(row[4], row[5])
            self.assertLess(row[5], row[6])
            self.assertAlmostEqual(256 * row[3] / row[6], row[7], places=3)
        multi = [dict(zip(header, row)) for row in data if row[3] > 1]
        self.assertEqual([r['common_decode_s'] for r in multi], [.3164, 0., 0., 0., 0., 0.])
        self.assertEqual([r['all_active_deliveries'] for r in multi], [5, 0, 0, 0, 0, 0])
        self.assertEqual([r['stable_intervals'] for r in multi], [4, 0, 0, 0, 0, 0])

    def test_incompatible_sources(self):
        devices = list(native.rows('devices'))
        for change in (dict(utilization=.9), dict(chunk=512), dict(prefix=0), dict(bounded=0)):
            changed = [dict(r, **change) if r['run'] == 3073 else r for r in devices]
            with self.subTest(change=change), patch.object(native, 'rows', return_value=changed):
                with self.assertRaisesRegex(ValueError, 'incompatible engine settings'):
                    list(cold_matrix.matrix())

    def test_duplicate_missing_or_changed_session(self):
        batches = list(emission.measurements())
        index = next(i for i, (c, _, _) in enumerate(batches)
                     if (c['run'], c['case']) == (3073, 7))
        call, requests, window = batches.pop(index)
        other = [dict(requests[0], prompt_id=999), *requests[1:]]
        for extra, message in (([], 'incomplete'), ([(call, requests, window)] * 2, 'duplicate'),
                               ([(call, other, window)], 'session input changed')):
            with self.subTest(message=message), patch.object(emission, 'measurements',
                                                            return_value=batches + extra):
                with self.assertRaisesRegex(ValueError, message):
                    list(cold_matrix.matrix())
