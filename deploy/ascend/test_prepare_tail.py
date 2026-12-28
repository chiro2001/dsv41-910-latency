import unittest
from prepare_tail import MODES, analyze, describe


def fixture():
    meta = dict(candidate='compare', weights='real', lengths={})
    rows = []
    for length in (128,2048):
        summary = meta['lengths'][str(length)] = {}
        for seed in range(77,81):
            for mode in (MODES if seed % 2 else MODES[::-1]):
                x = [30., 10., 20., 40.]
                rows.append(dict(prompt=length, seed=seed, mode=mode, tokens=512, temperature=1.,
                                 step_ms=x, rank_means=[25.]*8))
                summary[mode] = dict(n=16, mean=25., p50=25., p95=40., accept=4., decode_tps=160.)
        for k in ('vs_fused','fused_vs_off',None):
            pair = summary.setdefault(k,{}) if k else summary
            pair.update(same_output=[False]*4, same_counters=[True]*4, paired_ms_saved=[0.]*4)
    return meta, rows


class TestTail(unittest.TestCase):
    def test_boundaries(self):
        meta, rows = fixture()
        obj = analyze(meta, [dict(mode='check-single')] + rows)
        result = obj['lengths']['128']['off']
        self.assertEqual((result['slow'], result['longest'], result['excess_ms']), (8,1,5.))
        self.assertEqual(obj['chronological'][1]['last_quarter'], 40.)
        self.assertEqual(obj['lengths']['2048']['off_minus_single']['same_output'], [False]*4)
        self.assertEqual(describe([25.,26.,28.,24.],25.)['longest'], 2)

    def test_dummy(self):
        meta, rows = fixture()
        meta["weights"] = "dummy"
        for row in rows:
            row["tokens"] = 256
        self.assertEqual(analyze(meta, rows)["tokens"], 256)

    def test_bad(self):
        for field, value in [('seed',78),('mode','single'),('tokens',128),('rank_means',[25.]),
                             ('step_ms',[float('nan')]*4),('step_ms',[0.,20.,40.,40.])]:
            meta, rows = fixture()
            rows[0][field] = value
            with self.assertRaises(ValueError):
                analyze(meta, rows)
        with self.assertRaises(ValueError):
            analyze(meta, rows[:-1])


class TestHistory(unittest.TestCase):
    def test_history(self):
        from prepare_history import compare, history
        _, rows = fixture()
        audit = dict(rows[0], mode='check-single')
        early = dict(rows[0], step_ms=[10.]*4, rank_means=[10.]*8)
        h = history([early], [audit, rows[0], rows[1], rows[-1]])
        self.assertEqual([r['phase'] for r in h], ['ordinary'] + ['compare']*4)
        self.assertNotIn('mean', h[1])
        self.assertEqual(h[2]['index'], 2)
        d = list(compare(h))
        self.assertEqual([r['compare_minus_ordinary_ms'] for r in d], [15., None])
        self.assertIsNone(next(compare(h + [h[0]]))['compare_minus_ordinary_ms'])
        self.assertNotIn('step_ms', h[0])
