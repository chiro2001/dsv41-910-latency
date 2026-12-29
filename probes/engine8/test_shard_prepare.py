"""CPU-only checks for the partial EP8 request/prepare protocol."""
import contextlib
from importlib.util import module_from_spec, spec_from_file_location
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'deploy/ascend')]
from probes.engine8 import run
import report
import prepare_summary


class Worker:
    mode = 'off'

    def __init__(self, physical=1):
        self.physical = physical
        self.events = []

    def collective_rpc(self, method, args):
        mode, = args
        if method == 'lx_fetch':
            assert mode == 'events'
            self.events.append(self.mode)
        elif mode not in ('cpu-on', 'cpu-off'):
            self.mode = mode.removeprefix('pair-')
        return [mode] * self.physical

    def prompt(self, _, length):
        return length

    def generate(self, *unused):
        cpu = {k:[1000, 500, 0, 0, 0, 0] for k in ('inputs','tables','metadata','engram')}
        rows = [dict(t=6, k=5, new=0, ns=i*6000000, target_graph=6, draft_graph=5,
                     upper=100, graph_limit=512, prepare_cpu=cpu) for i in range(9)]
        item = dict(rank=0, rows=rows, hooks={'engram_tp8':{'widths':[3200]}})
        checking = int(self.mode.startswith('check-'))
        if self.mode != 'off':
            item['prepare_t6'] = dict(eligible=9, joined=9, slots=117, checked=9*checking,
                fallback=0, rebuilt=checking, warmed=1, front=8, history=8, plans=45, audited=8*checking)
            if self.mode.endswith('single'):
                item['prepare_t6'].update(replays=8, single=8, captures=0, table_checks=8*checking)
        details = [dict(item,rank=i) for i in reversed(range(self.physical))]
        return dict(details=details, elapsed_s=2., decode_s=1., ttft_ms=10., output_sha256='test',
                    counters={report.ACCEPTED:8,report.DRAFTS:2,report.PROPOSED:10})


class TestShard(unittest.TestCase):
    def test_crossover(self):
        for n in (1,2,4):
            with self.subTest(physical=n):
                self.run_crossover(n)

    def run_crossover(self, n):
        llm = Worker(n)
        with tempfile.TemporaryDirectory() as name, contextlib.redirect_stdout(io.StringIO()), \
                patch('diagnostics._spans', return_value=[[],[]]), patch.object(report,'check_hooks') as check:
            args = run.options([str(n),'--profile','fast-qb-wo-overlap-ep','--kernel-cores','20',
                 '--reject','--repeat','4','--tokens','256','--prepare-t6','compare',
                 '--engram-nodes','4,4,4,4,6,6,6,6','--prepare-output',name,'--prepare-cpu',
                 '--prepare-events'])
            run.crossover(llm,None,None,args,llm,llm.generate())
            self.assertTrue(check.call_args.kwargs['probe_wkv'])
            folder = Path(name)
            result = json.loads((folder/'prepare.json').read_text())
            self.assertEqual((result['physical'],result['logical']), (n,8))
            self.assertEqual(result['checked_steps'], [9]*n)
            self.assertEqual(result['long_checked_steps'], [9]*n)
            rows = [json.loads(line) for line in (folder/'prepare.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows), 28)
            self.assertEqual([x['mode'] for x in rows[4:10]], ['off','fused','single','single','fused','off'])
            self.assertTrue(all(x['rank_means']==[6.]*n for x in rows[4:]))
            self.assertEqual(len((folder/'requests.jsonl').read_text().splitlines()),8)
            self.assertEqual(len((folder/'prepare-cpu.jsonl').read_text().splitlines()),6)
            events = json.loads((folder/'events.json').read_text())
            self.assertEqual(len(events),2)
            for ev in events:
                self.assertEqual([d['rank'] for d in ev['details']],list(range(n)))
                self.assertEqual(len(ev['parts']),n)
            self.assertEqual(llm.events,['fused']*2+['single']*2+['off']*2)
            candidates = [json.loads(s) for s in (folder/'prepare-events.jsonl').read_text().splitlines()]
            self.assertEqual(len(candidates),4)
            self.assertTrue(all(len(ev['details'])==n for ev in candidates))
            prepare_summary.summarize(folder)

    def test_physical_process_groups(self):
        dist = Mock()
        fake = SimpleNamespace(distributed=dist, npu=Mock(), empty_like=Mock(),
                               cat=lambda xs,dim: xs)
        fake.npu.is_current_stream_capturing.return_value = False
        modules = {'torch':fake,'torch.distributed':dist,'trace910':SimpleNamespace(TimingExtension=object)}
        spec = spec_from_file_location('shard910',Path(__file__).with_name('shard910.py'))
        shard = module_from_spec(spec)
        with patch.dict(sys.modules,modules):
            spec.loader.exec_module(shard)
        for n in (2,4):
            dist.reset_mock()
            dist.get_rank.return_value=n-1
            dist.get_world_size.return_value=n
            dist.get_backend.return_value='hccl'
            pg=object()
            group=SimpleNamespace(device_group=pg,world_size=n,rank_in_group=n-1)
            shard.adapt_group(group,n,'tp')
            self.assertEqual(shard.group_evidence(group,n),
                             dict(rank=n-1,physical=n,logical=8,backend='hccl'))
            tensor=Mock()
            group.all_reduce(tensor)
            dist.all_reduce.assert_called_once_with(tensor.clone(),group=pg)
            result=group.all_gather(tensor)
            gathered=dist.all_gather.call_args.args[0]
            self.assertEqual(len(gathered), n)
            self.assertEqual(dist.all_gather.call_args.kwargs['group'],pg)
            self.assertEqual(result,gathered*(8//n))
            dist.get_world_size.return_value=8
            with self.assertRaises(RuntimeError):
                shard.group_evidence(group,n)

    def test_old_modes_and_invalid_combinations(self):
        base=['--profile','fast-qb-wo-overlap-ep','--reject']
        self.assertEqual(run.options(['2',*base,'--sum-method','fp32']).physical,2)
        compare=[*base,'--prepare-t6','compare','--prepare-output','test']
        for invalid in (['4',*base], ['2',*compare,'--sum-method','fp32'],
                        ['4',*compare,'--profdir','test'], ['1',*compare,'--prepare-events']):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                run.options(invalid)

    def test_partial_is_opt_in(self):
        rec = Worker().generate()
        with self.assertRaises(ValueError):
            report.measure(rec,'fast-qb-wo-overlap-ep','graph')
        with self.assertRaises(ValueError):
            report.ranks([dict(rank=1)],physical=1)


if __name__ == '__main__':
    unittest.main()
