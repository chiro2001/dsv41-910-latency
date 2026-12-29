"""Regression checks for the published single-DIE request archive."""
import json
import unittest

from a3_single_die import DEFAULT, RUNS, summarize, validate


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        with DEFAULT.open() as fh:
            self.rows = [json.loads(line) for line in fh]

    def test_pooled(self):
        got = {tuple(r[:3]): r[3:] for r in summarize(self.rows)}
        for length, count, avg, p95, norm in [(128, 1012, 6.6296, 7.8212, 703.1),
                                             (2048, 992, 7.0966, 8.2627, 656.8)]:
            steps, mean, _, tail, tps, _ = got['guard', 'pool', length]
            self.assertEqual((steps, round(mean, 4), round(tail, 4), round(tps, 1)), (count, avg, p95, norm))

    def test_shared_down_pairs(self):
        got = {tuple(r[:3]): r[3:] for r in summarize(self.rows)}
        for length, count, control, candidate, tail, norm in [
                (128, 1012, 6.5801, 6.5619, 7.7363, 710.3),
                (2048, 992, 6.9642, 6.9246, 8.0933, 673.1)]:
            a = got['down_control', 'pool', length]
            b = got['down_resident', 'pool', length]
            self.assertEqual((a[0], b[0], round(a[1],4), round(b[1],4), round(b[3],4), round(b[4],1)),
                             (count, count, control, candidate, tail, norm))
            self.assertEqual(a[5], b[5])

    def test_attention_join_pairs(self):
        got = {tuple(r[:3]): r[3:] for r in summarize(self.rows)}
        for prefix, length, count, control, candidate, tail, norm in [
                ('qa_', 128, 1012, 6.5479, 6.4313, 7.6138, 724.7),
                ('qa_', 2048, 992, 6.9344, 6.8286, 8.0039, 682.6),
                ('qa_packed_', 128, 1012, 6.5111, 6.3958, 7.5428, 728.8),
                ('qa_packed_', 2048, 992, 6.8678, 6.7884, 7.9432, 686.6)]:
            before, after = prefix + 'control', prefix + 'joined'
            a, b = got[before, 'pool', length], got[after, 'pool', length]
            self.assertEqual((a[0], b[0], round(a[1], 4), round(b[1], 4), round(b[3], 4), round(b[4], 1)),
                             (count, count, control, candidate, tail, norm))
            self.assertEqual(a[5], b[5])
            paired = {}
            for row in self.rows:
                if row['length'] == length and row['series'] in (before, after):
                    key = row['device'], row['run'], row['seed']
                    ns = row['step_ns']
                    paired.setdefault(key, {})[row['series']] = sum(ns) / len(ns)
            runs = RUNS[before]
            self.assertEqual(runs, RUNS[after])
            self.assertEqual(len(paired), 3 * sum(runs.values()))
            for key, means in paired.items():
                self.assertLess(means[after], means[before], (length, key, prefix))

    def test_w2_prefetch_pairs(self):
        self.check_schedule_pairs('prefetch', [
                (128, 1012, 6.4055, 6.3946, 7.5416, 728.9, 7, 2),
                (2048, 992, 6.8100, 6.7851, 7.9360, 686.9, 9, 3)])

    def test_wo_gate_pairs(self):
        self.check_schedule_pairs('wo_gate', [
                (128, 1012, 6.4015, 6.3745, 7.5194, 731.2, 9, 3),
                (2048, 992, 6.7843, 6.7662, 7.8971, 688.9, 10, 3)])

    def test_target_layout_pairs(self):
        self.check_schedule_pairs('target_layout', [
                (128, 759, 6.3640, 6.2886, 7.4138, 741.2, 9, 3),
                (2048, 744, 6.7694, 6.6978, 7.7914, 695.9, 9, 3)])

    def test_draft_layout_pairs(self):
        self.check_schedule_pairs('draft_layout', [
                (128, 759, 6.2848, 6.2650, 7.3704, 744.0, 8, 3),
                (2048, 744, 6.6843, 6.6692, 7.7719, 698.9, 6, 2)])

    def check_schedule_pairs(self, prefix, cases):
        got = {tuple(r[:3]): r[3:] for r in summarize(self.rows)}
        before, after = prefix + '_control', prefix + '_next'
        for length, count, control, candidate, tail, norm, wins, starts in cases:
            a = got[before, 'pool', length]
            b = got[after, 'pool', length]
            self.assertEqual((a[0], b[0], round(a[1], 4), round(b[1], 4), round(b[3], 4), round(b[4], 1)),
                             (count, count, control, candidate, tail, norm))
            self.assertEqual(a[5], b[5])
            paired = {}
            for row in self.rows:
                if row['length'] == length and row['series'] in (before, after):
                    key = row['device'], row['run'], row['seed']
                    paired.setdefault(key, {})[row['series']] = sum(row['step_ns'])
            runs = RUNS[before]
            self.assertEqual(runs, RUNS[after])
            self.assertEqual(len(paired), 3 * sum(runs.values()))
            # Three requests from a single start are not independent replicates.
            delta = {k: v[before] - v[after] for k, v in paired.items()}
            self.assertEqual(sum(d > 0 for d in delta.values()), wins)
            launches = [sum(delta[device, run, seed] for seed in range(77, 80))
                        for device, size in runs.items() for run in range(1, size + 1)]
            self.assertEqual(sum(d > 0 for d in launches), starts)

    def test_w2_layout_pairs(self):
        got = {tuple(r[:3]): r[3:] for r in summarize(self.rows)}
        for length, count, control, candidate, tail, norm, wins in [
                (128, 1012, 6.5572, 6.5084, 7.6679, 716.2, 9),
                (2048, 992, 6.9211, 6.9015, 8.0171, 675.4, 11)]:
            a = got['w2_control', 'pool', length]
            b = got['w2_packed', 'pool', length]
            self.assertEqual((a[0], b[0], round(a[1], 4), round(b[1], 4), round(b[3], 4), round(b[4], 1)),
                             (count, count, control, candidate, tail, norm))
            self.assertEqual(a[5], b[5])
            paired = {}
            for row in self.rows:
                if row['length'] == length and row['series'] in ('w2_control', 'w2_packed'):
                    key = row['device'], row['run'], row['seed']
                    paired.setdefault(key, {})[row['series']] = sum(row['step_ns'])
            self.assertEqual(len(paired), 12)
            self.assertEqual(sum(t['w2_packed'] < t['w2_control'] for t in paired.values()), wins)

    def test_projection_and_split(self):
        got = {tuple(r[:3]): r[3:] for r in summarize(self.rows)}
        for base, trial, length, avg, tail in [
                ('up_control', 'up_grouped', 128, 6.7013, 8.4466),
                ('up_control', 'up_grouped', 2048, 7.0264, 8.3669),
                ('split_control', 'split_21_3', 128, 6.7176, 8.6246),
                ('split_control', 'split_21_3', 2048, 6.9481, 8.0878)]:
            x = got[base, 'pool', length]
            y = got[trial, 'pool', length]
            self.assertEqual(x[0], y[0])
            self.assertEqual(y[0], 1012 if length == 128 else 992)
            self.assertEqual((round(y[1], 4), round(y[3], 4)), (avg, tail))
            self.assertEqual(x[5], y[5])

    def test_attention_pairs(self):
        got = {tuple(r[:3]): r[3:] for r in summarize(self.rows)}
        for length, count, control, candidate, tail, norm in [
                (128, 1012, 6.6185, 6.5725, 7.7396, 709.2),
                (2048, 992, 7.0856, 6.9503, 8.0716, 670.6)]:
            a = got['attention_control', 'pool', length]
            b = got['attention_6v', 'pool', length]
            self.assertEqual((a[0], b[0], round(a[1],4), round(b[1],4), round(b[3],4), round(b[4],1)),
                             (count, count, control, candidate, tail, norm))
            self.assertEqual(a[5], b[5])

    def test_w1_pairs(self):
        got = {tuple(r[:3]): r[3:] for r in summarize(self.rows)}
        for length, count, control, stagger, tail, norm in [
                (128, 1012, 6.6424, 6.5978, 7.7570, 706.5),
                (2048, 992, 7.1123, 7.0802, 8.1858, 658.3)]:
            a = got['w1_control', 'pool', length]
            b = got['w1_stagger', 'pool', length]
            self.assertEqual((a[0], b[0]), (count, count))
            self.assertEqual((round(a[1], 4), round(b[1], 4)), (control, stagger))
            self.assertEqual((round(b[3], 4), round(b[4], 1)), (tail, norm))
            self.assertEqual(a[-1], b[-1])

    def test_window_history(self):
        got = {tuple(r[:3]): r[3:] for r in summarize(self.rows)}
        for length, count, avg, tail, norm in [
                (128, 506, 6.2220, 7.3607, 749.1),
                (2048, 496, 6.5863, 7.6829, 707.7)]:
            ref = got['index_rank', 'C', length]
            cand = got['window_history', 'C', length]
            self.assertEqual((cand[0], round(cand[1], 4), round(cand[3], 4), round(cand[4], 1)),
                             (count, avg, tail, norm))
            self.assertEqual((ref[0], ref[-1]), (count, cand[-1]))
            for series in ('index_control', 'index_packed'):
                self.assertEqual(got[series, 'C', length][-1], ref[-1])

    def test_retire_comparison(self):
        got = {tuple(r[:3]): r[3:] for r in summarize(self.rows)}
        for length, count, avg, tail, norm, saved in [
                (128, 506, 6.2117, 7.3387, 750.4, 12.88),
                (2048, 496, 6.5843, 7.6832, 707.9, -19.43)]:
            ref = got['retire_control', 'C', length]
            cand = got['window_retire', 'C', length]
            self.assertEqual((cand[0], round(cand[1], 4), round(cand[3], 4), round(cand[4], 1)),
                             (count, avg, tail, norm))
            self.assertEqual((ref[0], ref[-1]), (count, cand[-1]))
            self.assertEqual(round((ref[1] - cand[1])*1000, 2), saved)

    def test_packed_mhc_hint(self):
        got = {tuple(r[:3]): r[3:] for r in summarize(self.rows)}
        for length, n, avg, p95, norm in [(128, 253, 6.2151, 7.3213, 749.9),
                                          (2048, 248, 6.5525, 7.6383, 711.3)]:
            row = got['retire_mhc_bypass', 'C', length]
            self.assertEqual((row[0], round(row[1], 4), round(row[3], 4), round(row[4], 1)),
                             (n, avg, p95, norm))
            self.assertEqual(row[5], got['window_retire', 'C', length][5])

    def test_wo_schedule_candidates(self):
        got = {tuple(r[:3]): r[3:] for r in summarize(self.rows)}
        for series, runs, short, long in [
                ('retire_repeat', 2, (6.2170, 7.3531, 749.7), (6.5775, 7.6674, 708.6)),
                ('wo_a_l0', 1, (6.2267, 7.3030, 748.5), (6.5707, 7.6661, 709.4)),
                ('wo_gate_l0', 2, (6.2226, 7.3049, 749.0), (6.5775, 7.6736, 708.6))]:
            for n, expected, count in [(128, short, 253), (2048, long, 248)]:
                steps, avg, _, p95, norm, accept = got[series, 'C', n]
                self.assertEqual(steps, count * runs)
                self.assertEqual((round(avg, 4), round(p95, 4), round(norm, 1)), expected)
                self.assertEqual(accept, got['window_retire', 'C', n][5])

    def check_query_pair(self, baseline, candidate, controls, expected):
        got = {tuple(r[:3]): r[3:] for r in summarize(self.rows)}
        req = {(r['series'], r['run'], r['length'], r['seed']): r
               for r in self.rows if r['device'] == 'C'}
        for length, steps, before, after, wins, saved in expected:
            for variant, measured in [(baseline, before), (candidate, after)]:
                n, mean, _, p95, tps, _ = got[variant, 'C', length]
                self.assertEqual(n, steps)
                self.assertEqual((round(mean, 4), round(p95, 4), round(tps, 1)), measured)
            for run, (series, index) in enumerate(controls, start=1):
                delta = count = faster = 0
                for seed in (77, 78, 79):
                    x = req[series, index, length, seed]
                    y = req[candidate, run, length, seed]
                    self.assertEqual((x['drafts'], x['accepted']), (y['drafts'], y['accepted']))
                    self.assertEqual(len(x['step_ns']), len(y['step_ns']))
                    diff = sum(x['step_ns']) - sum(y['step_ns'])
                    faster += diff > 0
                    delta += diff
                    count += len(x['step_ns'])
                self.assertEqual(faster, wins[run - 1])
                self.assertEqual(round(delta / count / 1000, 3), saved[run - 1])

    def test_single_owner_queries(self):
        self.check_query_pair('token_control', 'token_query', [('token_control', 1), ('token_control', 2)], [
            (128, 506, (6.2182, 7.3353, 749.6), (6.1820, 7.2904, 754.0), [3, 3], [59.245, 13.122]),
            (2048, 496, (6.5859, 7.6906, 707.7), (6.5659, 7.6701, 709.9), [3, 3], [23.327, 16.715])])

    def test_query_prefetch(self):
        controls = [('token_query', 2), ('query_prefetch_control', 1)]
        self.check_query_pair('query_prefetch_baseline', 'query_prefetch', controls, [
            (128, 506, (6.1899, 7.2840, 753.0), (6.1727, 7.2927, 755.1), [2, 3], [9.245, 25.281]),
            (2048, 496, (6.5689, 7.6782, 709.6), (6.5546, 7.6580, 711.1), [3, 3], [11.721, 16.880])])

    def test_draft_prepare(self):
        controls = [('query_prefetch', 2), ('draft_prepare_control', 1)]
        self.check_query_pair('draft_prepare_baseline', 'draft_prepare', controls, [
            (128, 506, (6.1741, 7.2584, 754.9), (6.1425, 7.2421, 758.8), [3, 3], [20.38, 42.867]),
            (2048, 496, (6.5562, 7.658, 710.9), (6.5152, 7.5919, 715.4), [3, 3], [69.887, 12.198])])

    def test_draft_pair_baseline(self):
        got = {tuple(r[:3]): r[3:] for r in summarize(self.rows)}
        req = {(r['series'], r['run'], r['length'], r['seed']): r
               for r in self.rows if r['device'] == 'C'}
        controls = [('retire_repeat', 2), ('draft_pair_control', 1)]
        for length, steps, before, after, wins, saved in [
                (128, 506, (6.2206, 7.3214, 749.3), (6.2008, 7.3096, 751.7), 6, [21.61, 18.03]),
                (2048, 496, (6.5661, 7.6554, 709.9), (6.5557, 7.6518, 711.0), 3, [23.97, -3.28])]:
            baseline = got['draft_pair_baseline', 'C', length]
            candidate = got['draft_pair', 'C', length]
            for row, expected in ((baseline, before), (candidate, after)):
                self.assertEqual(row[0], steps)
                self.assertEqual((round(row[1], 4), round(row[3], 4), round(row[4], 1)), expected)
            self.assertEqual(baseline[5], candidate[5])
            self.assertEqual(got['draft_pair_control', 'C', length][0], steps // 2)
            faster, deltas = 0, []
            for run, (series, index) in enumerate(controls, start=1):
                delta = count = 0
                for seed in (77, 78, 79):
                    a = req[series, index, length, seed]
                    b = req['draft_pair', run, length, seed]
                    self.assertEqual((a['drafts'], a['accepted']), (b['drafts'], b['accepted']))
                    self.assertEqual(len(a['step_ns']), len(b['step_ns']))
                    diff = sum(a['step_ns']) - sum(b['step_ns'])
                    faster += diff > 0
                    delta += diff
                    count += len(a['step_ns'])
                deltas.append(round(delta / count / 1000, 2))
            self.assertEqual((faster, deltas), (wins, saved))

    def test_missing_and_duplicate(self):
        for rows in (self.rows[1:], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                validate(rows)

    def test_invalid_sample(self):
        first = self.rows[0]
        for patch in ({'step_ns': first['step_ns'][1:]}, {'step_ns': [0] + first['step_ns'][1:]},
                      {'accepted': first['accepted'] - 1}, {'unexpected': True}):
            with self.assertRaises(ValueError):
                validate([dict(first, **patch)] + self.rows[1:])


if __name__ == '__main__':
    unittest.main()
