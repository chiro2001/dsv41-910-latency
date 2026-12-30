"""Synthetic rank data. No model, Docker, NPU, VM tuning or network."""
import json
from pathlib import Path
import tempfile
import unittest

from b3_quick import compare_rank, cpu, delta, probe
from quick910 import CASES, HOST_CASES, PLACEMENT_CASES, STAGE_CASES, summary


def make(folder, host):
    folder.mkdir()
    rows = []
    for i in range(8):
        keys = HOST_CASES + STAGE_CASES + PLACEMENT_CASES if host else CASES
        times = {k: [j + 1 + 10 * (i == 1) for j in range(32)] for k in keys}
        row = dict(rank=i, soc='a2', world=8, checked=True, times=times)
        if host:
            names = ('h2d', 'slots', 'codes0', 'codes1', 'scales0', 'scales1', 'cpu')
            row.update(stage_version=2, host_node=None, buffers={k: dict(pinned=True) for k in names})
        rows.append(row)
        (folder/f'probe-{i}.json').write_text(json.dumps(row))
    data = summary(rows, 8, 'a2', host)
    data['revision'] = '0d0d0d0'
    (folder/'quick.json').write_text(json.dumps(data))


class Quick(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_worker_launch_requires_unprofiled_dummy(self):
        from contextlib import redirect_stderr, redirect_stdout
        from unittest.mock import patch
        import io, os, sys, host
        args=['host.py','plan','--soc','a2','--profiles',host.TAIL_EP,'--weights','dummy',
              '--prepare-t6','single','--worker-launch','--prepare-cpu']
        with patch.dict(os.environ,{},clear=True), patch.object(host,'revision',return_value='a'*40):
            with patch.object(sys,'argv',args),redirect_stdout(io.StringIO()) as stream:
                host.main()
            self.assertEqual(len(json.loads(stream.getvalue())['worker_launch']),64)
            for opt in (['--weights','real'],['--prepare-t6','compare'],['--rank-trace'],['--operators']):
                with patch.object(sys,'argv',args+opt),redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                    host.main()

    def test_launch_summary(self):
        from quick910 import launch_summary
        for r in range(2):
            samples={k:[[1000*i,1000*(40-i),2000*r] for i in range(32)]
                     for k in ('eager24','graph24')}
            path=self.root/f'launch-{r}.json'
            path.write_text(json.dumps(dict(rank=r,world=2,samples=samples)))
        stats=launch_summary(self.root,2)
        self.assertEqual(stats['0']['eager24']['wall'],[40.,40.])
        self.assertEqual(stats['1']['graph24']['enqueue'],[15.5,30.])
        self.assertEqual(stats['1']['graph24']['thread_cpu'],[2.,2.])
        samples['graph24'].pop()
        path.write_text(json.dumps(dict(rank=1,world=2,samples=samples)))
        with self.assertRaises(ValueError):
            launch_summary(self.root,2)

    def test_host(self):
        make(self.root/'host', True)
        a = probe(self.root, 'host', 1)
        self.assertEqual(a['cases']['uva_pair']['p50'], dict(
            focus_us=26.5, others_us=16.5, ratio=1.606, slowest=[1]))
        self.assertEqual(a['cases']['submit2m']['p95']['focus_us'], 41)
        self.assertIsNone(a['vmstat_window_delta'])

    def test_core(self):
        make(self.root/'core', False)
        self.assertEqual(probe(self.root, 'core', 2)['cases']['reduce88']['p50']['ratio'], 1)
        path = self.root/'core/probe-1.json'
        row = json.loads(path.read_text())
        row['times']['reduce88'][-1] *= 2
        path.write_text(json.dumps(row))
        with self.assertRaises(ValueError):
            probe(self.root, 'core', 1)

    def test_incorrect_probe(self):
        make(self.root/'core', True)
        with self.assertRaises(ValueError):
            probe(self.root, 'core', 1)

    def test_vmstat(self):
        (self.root/'host.before').write_text('compact_stall 50000\npgmajfault 9\ncompact_fail 2\n')
        (self.root/'host.after').write_text('compact_stall 50002\npgmajfault 8\nallocstall_normal 2\ninfo 4\n')
        self.assertEqual(delta(self.root, 'host'), dict(
            compact_stall=2, pgmajfault=None, compact_fail=None, allocstall_normal=None))

    def test_ties(self):
        self.assertEqual(compare_rank([2, 2, 0, 0, 0, 0, 0, 0], 1),
                         dict(focus_us=2, others_us=0, ratio=None, slowest=[0, 1]))

    def test_by_step(self):
        def steps(i):
            return [{p: [ns, 2000, 1, 0, 2, 3] for p in ('inputs', 'tables', 'engram', 'metadata', 'lookup')}
                    for ns in ([3000, 1000, 12000] if i == 1 else [2000, 1000, 9000])]
        rows = [dict(mode=m, repeat=r, greedy_match=False, ranks=[
            dict(rank=i, samples=steps(i)) for i in reversed(range(8))])
                for m in ('off', 'fused', 'single') for r in range(2)]
        f = self.root/'prepare-cpu.jsonl'
        f.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        values = cpu(self.root, 1)
        self.assertEqual(len(values), 6)
        p = values[0]['phases']['lookup']
        self.assertEqual(p['paired_wall_excess_p50_us'], 1)
        self.assertEqual(p['focus_events']['minor_faults'], 3)
        self.assertEqual(p['wall_minus_thread']['others_us'], 0)
        rows[-1]['ranks'][0]['samples'].pop()
        f.write_text(''.join(json.dumps(r)+'\n' for r in rows))
        with self.assertRaises(ValueError):
            cpu(self.root, 1)


if __name__ == '__main__':
    unittest.main()
