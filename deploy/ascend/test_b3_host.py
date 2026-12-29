"""CPU-only host timing fixtures. No engine or device imports."""
import json
from pathlib import Path
import tempfile
import unittest

from b3_host import host_budget


def sample():
    return {p: [1000, 800, 0, 0, 0, 0] for p in ('inputs', 'tables', 'metadata', 'engram')}


def requests(size):
    return [dict(mode=m, repeat=i, greedy_match=True,
                 ranks=[dict(rank=r, samples=[sample()]) for r in range(size)])
            for m in ('off', 'fused', 'single') for i in range(2)]


class HostBudget(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def summarize(self, rows, size):
        (self.folder/'prepare-cpu.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
        return host_budget(self.folder, size)

    def test_four_sizes_and_lookup(self):
        for size in (1, 2, 4, 8):
            with self.subTest(size=size):
                rows = requests(size)
                for row in rows:
                    row['ranks'][-1]['samples'][0]['metadata'][0] = 3000
                    for rank in row['ranks']:
                        rank['samples'][0]['lookup'] = [90000, 100, 11, 1, 0, 0]
                    row['ranks'].reverse()
                out = self.summarize(rows, size)
                self.assertEqual(out, json.loads(json.dumps(out, allow_nan=False)))
                self.assertEqual(set(out), {'off', 'fused', 'single'})
                for result in out.values():
                    self.assertEqual(result['total']['wall_mean_us'], 6.)
                    self.assertEqual(result['total']['slowest_rank_counts'], {str(size-1): 2})
                    self.assertEqual(result['total']['all_rank_events']['minor_faults'], 0)
                    self.assertEqual(result['phases']['lookup']['wall_p95_us'], 90.)
                    self.assertEqual(result['phases']['lookup']['slowest_rank_counts'], {'0': 2})

    def test_crossing_winners_and_paired_cpu(self):
        rows = requests(2)
        for i, row in enumerate(rows[:2]):
            a, b = [r['samples'][0] for r in row['ranks'][::1 if i == 0 else -1]]
            a['inputs'] = [9000, 500, 1, 2, 3, 4]
            b['tables'] = [8000, 7400, 5, 6, 7, 8]
        rows[1]['greedy_match'] = False
        out = self.summarize(rows, 2)
        self.assertEqual(out['single']['total']['wall_mean_us'], 4.)
        self.assertEqual(out['off']['greedy_match'], [True, False])
        inputs = out['off']['phases']['inputs']
        self.assertEqual((inputs['wall_mean_us'], inputs['cpu_p95_us']), (9., .5))
        self.assertEqual(out['off']['phases']['tables']['wall_p95_us'], 8.)
        total = out['off']['total']
        self.assertEqual(total['slowest_rank_counts'], {'0': 1, '1': 1})
        self.assertEqual((total['wall_mean_us'], total['wall_p95_us']), (12., 12.))
        self.assertEqual((total['cpu_mean_us'], total['wall_minus_cpu_mean_us']), (2.9, 9.1))
        self.assertEqual(total['slowest_rank_events'],
                         dict(minor_faults=2, major_faults=4, voluntary_switches=6, involuntary_switches=8))
        self.assertEqual(total['all_rank_events']['involuntary_switches'], 24)

    def test_pool_steps_and_keep_signed_differences(self):
        rows = requests(1)
        # 20 steps across two unequal repeats. The last step is a wall outlier.
        rows[0]['ranks'][0]['samples'] = [sample() for _ in range(19)]
        for row in rows[:2]:
            for step in row['ranks'][0]['samples']:
                for values in step.values():
                    del values[2:]
                step['inputs'] = [1000, 1200]
        rows[1]['ranks'][0]['samples'][0]['inputs'] = [21000, 9000]
        out = self.summarize(rows, 1)['off']
        self.assertEqual((out['steps'], out['repeat_steps']), (20, [19, 1]))
        phase = out['phases']['inputs']
        self.assertEqual((phase['wall_mean_us'], phase['wall_p95_us']), (2., 1.))
        self.assertEqual(phase['wall_minus_cpu_p95_us'], -.2)
        self.assertNotIn('all_rank_events', phase)

    def test_incomplete_data(self):
        for size in (0, 3, 16):
            with self.assertRaises(ValueError):
                self.summarize(requests(1), size)
        for corrupt in (lambda rows: rows.pop(),
                        lambda rows: rows[1].update(repeat=0),
                        lambda rows: rows[0].update(greedy_match='unknown'),
                        lambda rows: rows[0]['ranks'][1].update(rank=0),
                        lambda rows: rows[1]['ranks'][0]['samples'].append(sample()),
                        lambda rows: rows[0]['ranks'][0]['samples'][0].update(inputs=None),
                        lambda rows: rows[0]['ranks'][0]['samples'][0].pop('engram'),
                        lambda rows: rows[1]['ranks'][1]['samples'][0].update(tables=[10, 5]),
                        lambda rows: rows[0]['ranks'][1]['samples'][0].update(inputs=[1, -1, 0, 0, 0, 0])):
            rows = requests(2)
            corrupt(rows)
            with self.assertRaises(ValueError):
                self.summarize(rows, 2)


if __name__ == '__main__':
    unittest.main()
