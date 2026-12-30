"""Control isolation and rejection of partial rank coverage, without a device."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import host
import prepare_pair as pair


class Engine:
    def __init__(self):
        self.calls = []
        self.mode = None

    def collective_rpc(self, method, args):
        assert method == 'lx_prepare_t6'
        self.mode, = args
        self.calls.append(self.mode)
        return [self.mode]*8


def sample(mode):
    details = []
    for i in range(8):
        d = dict(rank=i, rows=[dict(t=128,k=0,new=1), dict(t=6,k=5,new=0)])
        if mode != 'off':
            d['prepare_t6'] = dict(eligible=1, joined=1, slots=13, checked=int(mode=='check'),
                                   fallback=0, rebuilt=int(mode=='check'))
        details.append(d)
    return dict(output_sha256='same', details=details, decode_s=1.0,
                counters={pair.ACCEPTED:8, pair.DRAFTS:2})


class TestPrepare(unittest.TestCase):
    def test_coverage(self):
        for key, val in [('fallback',1), ('rebuilt',1), ('checked',1), ('joined',0), ('slots',0)]:
            record = sample('slots')
            record['details'][7]['prepare_t6'][key] = val
            with self.assertRaises(ValueError):
                pair.check_coverage(record,'slots')
        with self.assertRaises(ValueError):
            pair.check_coverage(sample('slots'),'off')
        with self.assertRaises(ValueError):
            pair.check_coverage(sample('slots'),'check')
        with self.assertRaises(ValueError):
            pair.check_coverage(dict(details=sample('check')['details'][:-1]),'check')

    def test_front_audit(self):
        for mode in ('front','check-front','graph','check-graph','fused','check-fused','joined','check-joined','single','check-single','lookup','check-lookup'):
            req = sample(mode)
            for d in req['details']:
                d['rows'].append(dict(t=6,k=5,new=0))
                d['prepare_t6'].update(eligible=2, joined=2, slots=26, warmed=1,
                     front=1, history=1, plans=10, audited=int(mode.startswith('check')), checked=2*int(mode.startswith('check')))
                if 'single' in mode or 'lookup' in mode:
                    d['prepare_t6'].update(replays=1,table_checks=int(mode.startswith('check-')),captures=0,single=1)
                if 'lookup' in mode:
                    d['prepare_t6'].update(lookups=1,lookup_checks=int(mode.startswith('check-')))
                if 'joined' in mode:
                    d['prepare_t6'].update(replays=1, table_checks=int(mode=='check-joined'), captures=0)
            self.assertEqual(len(pair.check_coverage(req,mode)),8)
            fields = ['slots','warmed','history','front']
            if 'graph' in mode or 'fused' in mode or 'joined' in mode or 'single' in mode:
                fields.append('plans')
            if 'joined' in mode:
                fields.extend(('replays','table_checks'))
                if mode == 'joined':
                    fields.append('captures')
            if 'single' in mode or 'lookup' in mode:
                fields.extend(('replays', 'single', 'table_checks','captures'))
            if 'lookup' in mode:
                fields.extend(('lookups','lookup_checks'))
            for key in fields:
                stats = req['details'][-1]['prepare_t6']
                stats[key] -= 1
                with self.assertRaises(ValueError):
                    pair.check_coverage(req,mode)
                stats[key] += 1

    def run_pair(self, folder, engine, generate):
        args = SimpleNamespace(prepare_t6='slots', profile='fast-qb-wo-overlap-ep', weights='dummy',
                               draft='graph', seed=77, tokens=256, temperature=1., repeat=2, lengths='128,2048')
        with patch.object(pair,'measure',side_effect=lambda *a: [[20 if engine.mode=='off' else 19]*2]*8):
            pair.run(engine,None,None,args,folder,generate,lambda _,n:n,sample('off'))

    def test_abba(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            llm = Engine()
            self.run_pair(root,llm,lambda llm,*a:sample(llm.mode))
            result = json.loads((root/'prepare.json').read_text())
            self.assertEqual(llm.calls,['check']+['off','slots','slots','off']*2+['off'])
            self.assertEqual(result['checked_steps'],[1]*8)
            self.assertTrue(result['greedy_match'])
            self.assertEqual(result['lengths']['2048']['paired_ms_saved'],[1,1])
            self.assertEqual(result['lengths']['128']['slots']['accept'],5.0)
            rows = [json.loads(s) for s in (root/'prepare.jsonl').read_text().splitlines()]
            self.assertEqual([x['seed'] for x in rows],[77]+[77,77,78,78]*2)

    def test_same_session_fused_single(self):
        import prepare_summary
        args = SimpleNamespace(prepare_t6='compare', profile='fast-qb-wo-overlap-ep', weights='dummy',
                               draft='graph', seed=77, tokens=256, repeat=2, lengths='128,2048', temperature=1.)

        def generate(engine, *unused):
            mode = engine.mode.removeprefix('pair-')
            rec = sample(mode)
            checked = int(mode.startswith('check-'))
            for rank in rec['details']:
                rank['rows'].append(dict(t=6, k=5, new=0))
                if mode != 'off':
                    rank['prepare_t6'].update(eligible=2, joined=2, slots=26, warmed=1, checked=2*checked,
                                             audited=checked, front=1, history=1, plans=10)
                    if mode.endswith('single'):
                        rank['prepare_t6'].update(replays=1, single=1, captures=0, table_checks=checked)
            if mode == 'fused':
                rec['output_sha256'] = 'different'
            return rec

        def measure(*unused):
            return [[{'off': 70, 'pair-fused': 16, 'pair-single': 17}[llm.mode]]]*8

        llm = Engine()
        with tempfile.TemporaryDirectory() as tmp, patch.object(pair, 'measure', side_effect=measure):
            folder = Path(tmp)
            pair.run(llm, None, None, args, folder, generate, lambda _, n:n, sample('off'))
            result = json.loads((folder/'prepare.json').read_text())
            self.assertEqual(llm.calls[:5], ['pair-check-single', 'pair-check-fused', 'off',
                                             'pair-check-single', 'pair-check-fused'])
            order = ['off', 'pair-fused', 'pair-single']
            self.assertEqual(llm.calls[5:], (order + order[::-1])*2 + ['off'])
            for audit in [result, result['fused_audit']]:
                self.assertEqual(audit['checked_steps'], [2]*8)
                self.assertEqual(audit['long_checked_steps'], [2]*8)
            for data in result['lengths'].values():
                self.assertEqual(data['paired_ms_saved'], [53,53])
                self.assertEqual(data['fused_vs_off']['paired_ms_saved'], [54,54])
                self.assertEqual(data['vs_fused']['paired_ms_saved'], [-1,-1])
                self.assertEqual(data['vs_fused']['same_output'], [False,False])
                self.assertEqual(data['same_output'], [True,True])
            prepare_summary.summarize(folder)
            seen = []
            def collect(*items, prepare_mode):
                seen.append((llm.mode, items[-1], prepare_mode))
            pair.candidate_profile(collect, llm, None, None, None, None, args, folder)
            self.assertEqual(seen, [('pair-' + m, folder/'prepare-trace'/m, m) for m in ('fused', 'single')])
            self.assertEqual(llm.mode, 'off')
            bad = generate(SimpleNamespace(mode='pair-fused'))
            bad['details'][1]['prepare_t6']['single'] = 1
            with self.assertRaisesRegex(ValueError, 'Separate fused'):
                pair.check_coverage(bad, 'fused')

    def test_pair_worker_restores_tables(self):
        import importlib.util
        import sys
        class Hook:
            def __init__(self, runner, batch):
                self.enabled = False
            def reset(self, enabled):
                self.enabled = enabled
        class Batch:
            def __init__(self, runner, check, fused):
                self.native = runner.model_state.prepare_attn
            def prepare(self):
                pass
            def report(self):
                pass
        path = host.ROOT/'runner/prepare910.py'
        spec = importlib.util.spec_from_file_location('prepare_test_worker', path)
        mod = importlib.util.module_from_spec(spec)
        triton = SimpleNamespace(jit=lambda f:f, language=SimpleNamespace(constexpr=int))
        mocks = {'torch': SimpleNamespace(), 'triton':triton, 'triton.language':triton.language,
                 'prepare_input910':SimpleNamespace(Front=Hook),
                 'prepare_graph910':SimpleNamespace(Graph=Batch),
                 'prepare_single910':SimpleNamespace(Single=Hook)}
        old = object()
        state = SimpleNamespace(prepare_attn=old)
        worker = SimpleNamespace(model_runner=SimpleNamespace(model_state=state))
        with patch.dict(sys.modules, mocks):
            spec.loader.exec_module(mod)
            with self.assertRaises(RuntimeError):
                mod.switch(worker, 'pair-check-fused')
            mod.switch(worker, 'pair-check-single')
            batch = worker.model_runner._lx_t6_batch
            with self.assertRaises(RuntimeError):
                mod.switch(worker, 'pair-single')
            for mode in ['pair-check-fused','pair-fused','pair-single','off','pair-fused','off']:
                self.assertEqual(mod.switch(worker, mode), mode)
                self.assertEqual(batch.packet.enabled, mode.endswith('single'))
                self.assertEqual(batch.packet_active, mode.endswith('single'))
                self.assertEqual(batch.front.enabled, mode != 'off')
                self.assertEqual(state.prepare_attn is old, mode == 'off')
            with self.assertRaises(RuntimeError):
                mod.switch(worker, 'single')

    def test_lookup_isolated_crossover(self):
        args = SimpleNamespace(prepare_t6='lookup', profile='fast-qb-wo-overlap-ep', weights='dummy',
                               draft='graph', seed=77, tokens=256, repeat=2, lengths='128,2048', temperature=1.)
        def generate(engine,*unused):
            audit = engine.mode=='check-lookup'
            look = engine.mode in ('lookup','check-lookup')
            req = sample(engine.mode)
            for item in req['details']:
                item['rows'].append(dict(t=6,k=5,new=0))
                if engine.mode!='off':
                    item['prepare_t6'].update(eligible=2, joined=2, slots=26, warmed=1,
                        front=1, history=1, plans=10, audited=int(audit), checked=2*int(audit),
                        replays=1, table_checks=int(audit), captures=0, single=1,
                        lookups=int(look), lookup_checks=int(audit))
            if engine.mode=='single':
                req['output_sha256']='different'
            return req
        engine = Engine()
        def measure(*unused):
            return [[dict(off=20,single=17,lookup=16)[engine.mode]]]*8
        with tempfile.TemporaryDirectory() as name, patch.object(pair,'measure',side_effect=measure):
            root = Path(name)
            pair.run(engine,None,None,args,root,generate,lambda _,n:n,sample('off'))
            result = json.loads((root/'prepare.json').read_text())
            self.assertEqual(engine.calls, ['check-lookup','off','check-lookup'] +
                             ['off','single','lookup','lookup','single','off']*2 + ['off'])
            for data in result['lengths'].values():
                self.assertEqual(data['paired_ms_saved'],[4,4])
                self.assertEqual(data['same_output'],[True,True])
                self.assertEqual(data['vs_single']['paired_ms_saved'],[1,1])
                self.assertEqual(data['vs_single']['same_output'],[False,False])

    def test_lookup_host_details(self):
        from prepare_summary import cpu_summary
        rec = sample('off')
        for d in rec['details']:
            d['rows'] = [dict(t=6,k=5,new=0,prepare_cpu={
                k:(2000,1500,3,1,2,0) for k in ('inputs','tables','metadata','engram','lookup')})
                for _ in range(10)]
        info = pair.host_details(rec)
        self.assertEqual(cpu_summary(info)['lookup_max_p95_us'],2)
        del info[7]['samples'][2]['lookup']
        with self.assertRaises(ValueError):
            cpu_summary(info)

    def test_restores_on_failure(self):
        with tempfile.TemporaryDirectory() as name:
            llm = Engine()
            with self.assertRaises(ValueError):
                self.run_pair(Path(name),llm,lambda llm,*a:sample('off'))
            self.assertEqual(llm.mode,'off')
            self.assertFalse((Path(name)/'prepare.json').exists())

    def test_host_details(self):
        rec=sample('off')
        for d in rec['details']:
            d['rows'] = [dict(t=6,k=5,new=0,prepare_cpu={
                k:(2000,1500,3,1,2,0) for k in ('inputs','tables','metadata','engram')})
                for _ in range(10)]
        entry = pair.host_details(rec)[3]
        self.assertEqual(entry['rank'],3)
        self.assertEqual(entry['stats']['inputs'],dict(wall_us=2.,cpu_us=1.5,minor=12,
                                                       major=4,switches=[8,0]))
        rec['details'][6]['rows'][5]['prepare_cpu'].pop('engram')
        with self.assertRaises(ValueError):
            pair.host_details(rec)

    def test_graph_long_audit(self):
        llm = Engine()
        a = SimpleNamespace(prepare_t6='graph', profile='fast-qb-wo-overlap-ep',
                            draft='graph',seed=77,tokens=256,temperature=1.,repeat=2,lengths='128,2048',
                            weights='dummy')
        def generate(engine, sampling, n, *args):
            rec = sample(engine.mode)
            if engine.mode != 'off':
                for d in rec['details']:
                    d['rows'].append(dict(t=6,k=5,new=0))
                    audit = int(engine.mode == 'check-graph')
                    d['prepare_t6'].update(eligible=2,joined=2,slots=26,plans=10,warmed=1,front=1,
                                           history=1,audited=audit,checked=2*audit)
            if n==2048 and engine.mode=='check-graph':
                rec['output_sha256']='different'
            return rec
        with tempfile.TemporaryDirectory() as name, patch.object(pair,'measure',return_value=[[20]]*8):
            pair.run(llm,None,None,a,Path(name),generate,lambda _,n:n,sample('off'))
            data = json.loads((Path(name)/'prepare.json').read_text())
            self.assertTrue(data['greedy_match'])
            self.assertFalse(data['long_greedy_match'])
            self.assertEqual(data['long_checked_steps'],[2]*8)
            self.assertEqual(llm.calls[:3],['check-graph','off','check-graph'])

    def test_cache_policy(self):
        import io
        from contextlib import redirect_stdout, redirect_stderr
        def plan(*args):
            stream = io.StringIO()
            argv = ['bench8', 'plan', '--soc', 'a2', '--profiles', 'fast-qb-wo-overlap-ep', *args]
            with patch('sys.argv', argv), redirect_stdout(stream), redirect_stderr(io.StringIO()):
                host.main()
            return json.loads(stream.getvalue())
        dummy = ['--weights', 'dummy', '--prepare-t6', 'compare']
        self.assertTrue(plan(*dummy)['triton_cache'])
        self.assertFalse(plan(*dummy, '--no-triton-cache')['triton_cache'])
        self.assertFalse(plan('--weights','real','--prepare-t6','fused')['triton_cache'])
        self.assertFalse(plan('--weights','dummy').get('triton_cache'))
        self.assertTrue(plan('--weights','dummy','--triton-cache')['triton_cache'])
        with self.assertRaises(SystemExit):
            plan('--weights','real','--triton-cache')

        self.assertTrue(plan('--weights','real','--prepare-t6','compare','--triton-cache')['triton_cache'])
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)/'ids.jsonl'
            src.write_text(json.dumps({'prompt_token_ids':[7, 42]})+'\n')
            args = ['--eval-prompts', str(src), '--eval-prepare-t6', 'single']
            self.assertEqual(plan('--prepare-t6','compare',*args)['eval_prepare_t6'],'single')
            with self.assertRaises(SystemExit):
                plan('--prepare-t6','single',*args)
            with self.assertRaises(SystemExit):
                plan(*dummy,*args)
            with self.assertRaises(SystemExit):
                plan('--prepare-t6','compare','--eval-prepare-t6','fused')

    def test_evaluate_pair(self):
        import engine
        class Mock(Engine):
            bad = False
            def collective_rpc(self, method, args=()):
                if method != 'lx_fetch':
                    return super().collective_rpc(method, args)
                details = sample(self.mode)['details']
                if self.mode != 'off':
                    for r in details:
                        r['rows'].append(dict(t=6,k=5,new=0))
                        r['prepare_t6'].update(eligible=2,joined=2,slots=26,warmed=1,
                                               front=1,history=1,plans=10,audited=0)
                        if self.mode == 'pair-single':
                            r['prepare_t6'].update(single=1,replays=1,table_checks=0,captures=0)
                    if self.bad:
                        details[6]['prepare_t6']['joined'] = 1
                return details

            def generate(self, req, params, use_tqdm=False):
                self_test.assertEqual(params['temperature'],0.)
                self_test.assertFalse(params['ignore_eos'])
                tokens = [1] if self.mode == 'off' else [2,3]
                return [SimpleNamespace(prompt_token_ids=req[0]['prompt_token_ids'],
                                        outputs=[SimpleNamespace(token_ids=tokens)])]

        self_test = self
        for arm in ('single','fused'):
            with tempfile.TemporaryDirectory() as tmp, patch.object(engine,'ROOT',Path(tmp)):
                obj=Mock()
                pair.evaluate_pair(obj, dict, [[9],[5,6]], arm, Path(tmp), engine.evaluate)
                self.assertEqual(obj.mode,'off')
                def lines(name):
                    return list(map(json.loads,(Path(tmp)/name).read_text().splitlines()))
                self.assertEqual([r['front'] for r in lines('eval-prepare.jsonl')],[0,0,1,1])
                self.assertEqual(lines('eval-output.jsonl')[0]['token_ids'],[1])
                self.assertEqual(lines('eval-'+arm+'-output.jsonl')[0]['token_ids'],[2,3])
        with tempfile.TemporaryDirectory() as tmp, patch.object(engine,'ROOT',Path(tmp)):
            obj=Mock()
            obj.bad=True
            with self.assertRaisesRegex(ValueError, 'rank 6'):
                pair.evaluate_pair(obj,dict,[[2]],'single',Path(tmp),engine.evaluate)
            self.assertEqual(obj.mode,'off')

    def test_short_eos_has_no_accelerated_front(self):
        record = sample('single')
        for r in record['details']:
            r['prepare_t6'].update(warmed=1,front=0,history=0,plans=5,audited=0)
        self.assertEqual(len(pair.check_coverage(record,'single',allow_short=True)),8)
        with self.assertRaises(ValueError):
            pair.check_coverage(record,'single')
        for r in record['details']:
            r['rows'].pop()
            r['prepare_t6'].update(eligible=0,joined=0,warmed=0,slots=0,plans=0)
        self.assertEqual(len(pair.check_coverage(record,'single',allow_short=True)),8)
        record['details'][1]['prepare_t6']['fallback']=1
        with self.assertRaises(ValueError):
            pair.check_coverage(record,'single',allow_short=True)

    def test_cache_volume_scope(self):
        image = 'sha256:' + 'b' * 64
        vol = host.triton_volume('a2', image)
        self.assertNotEqual(vol, host.triton_volume('a3', image))
        self.assertNotEqual(vol, host.triton_volume('a2', image[:-1]+'a'))
        with self.assertRaises(ValueError):
            host.triton_volume('a2', 'a-tag')
        a = SimpleNamespace(soc='a2', docker='docker', model=Path('model'), image_id=image, lengths='128,2048',
                tokens=256, repeat=4, context=8192, memory=.9, draft='graph', temperature=1., seed=77,
                weights='dummy', eval_prompts=None, tp8_w2_k=None, sum_method='native', hccl_mode='inherit',
                kernel_cores='20', trust_remote_code=False, diagnose=False, operators=False, rank_trace=False,
                record_routes=False, timeout=3600, triton_cache=True, prepare_t6='compare')
        with tempfile.TemporaryDirectory() as tmp, patch.object(host.subprocess,'Popen') as popen:
            folder = Path(tmp)
            (folder/'done.json').write_text('{}')
            popen.return_value.wait.return_value = 0
            for profile, enabled in [('check', True),('fast-qb-wo-overlap-ep',True),('fast-qb-wo-overlap-ep',False)]:
                a.triton_cache = enabled
                a.compile_probe = 'observe' if enabled else None
                host.run_one(a, [], folder, profile)
                cmd = popen.call_args.args[0]
                flags = cmd[:cmd.index(image)]
                active = enabled and profile!='check'
                self.assertEqual((vol+':/opt/dsv41/cache/triton:rw') in flags, active)
                self.assertEqual('DSV41_TRITON_VOLUME=1' in flags, active)
                self.assertEqual('DSV41_COMPILE_PROBE=observe' in flags, active)
                self.assertEqual('--prepare-t6' in cmd, profile!='check')

            a.prepare_t6 = None
            a.compile_probe = 'one'
            a.triton_cache = True
            host.run_one(a, [], folder, 'fast-qb-wo-overlap-ep')
            cmd = popen.call_args.args[0]
            self.assertNotIn('--prepare-t6', cmd)
            self.assertIn('DSV41_COMPILE_PROBE=one', cmd[:cmd.index(image)])
            self.assertTrue(any('/runner/compile910.py:' in t for t in cmd))

    def test_overlay(self):
        flags = host.prepare_overlay()
        self.assertEqual(flags[::2],['-v']*len(host.PREPARE_FILES))
        for mount, file in zip(flags[1::2],host.PREPARE_FILES):
            self.assertEqual(mount, str(host.ROOT/file)+':/opt/dsv41/'+file+':ro')

    def test_crossover_cpu_runs_last(self):
        class ProbeEngine(Engine):
            def collective_rpc(self, method, args):
                if args[0].startswith('cpu-'):
                    self.calls.append(args[0])
                    return [args[0]] * 8
                return super().collective_rpc(method, args)
        llm = ProbeEngine()
        a = SimpleNamespace(prepare_t6='front', prepare_cpu=True, profile='fast-qb-wo-overlap-ep',
                            draft='graph', seed=77, tokens=256, temperature=1., repeat=2, lengths='128',
                            weights='dummy')
        def generate(engine, *args):
            rec = sample(engine.mode)
            for d in rec['details']:
                d['rows'] = [dict(t=6,k=5,new=0,prepare_cpu={
                    k:(2000,1500,3,1,2,0) for k in ('inputs','tables','metadata','engram')})
                    for _ in range(8)]
                audit = engine.mode=='check-front'
                if engine.mode != 'off':
                    d['prepare_t6'].update(eligible=8, joined=8, slots=104, warmed=1,
                       front=7, history=7, audited=7*int(audit), checked=8*int(audit))
            return rec
        with tempfile.TemporaryDirectory() as name, patch.object(pair,'measure',return_value=[[20]]*8):
            pair.run(llm,None,None,a,Path(name),generate,lambda _,n:n,sample('off'))
            self.assertEqual(llm.calls,['check-front','off','front','front','off',
                             'off','cpu-on','cpu-off','front','cpu-on','cpu-off','off'])
            data = [json.loads(x) for x in (Path(name)/'prepare-cpu.jsonl').read_text().splitlines()]
            self.assertEqual([d['mode'] for d in data],['off','off','front','front'])

    def test_mount_order_and_unchanged_control(self):
        a = SimpleNamespace(docker='docker',model=Path('/weights-test'),image_id='sha256:test',
                soc='a2',lengths='128,2048',tokens=256,repeat=2,context=8192,memory=.90,
                draft='graph',temperature=1.,seed=77,weights='dummy',eval_prompts=None,
                hccl_mode='inherit',sum_method='native',kernel_cores='20',trust_remote_code=False,
                diagnose=False,operators=False,rank_trace=False,record_routes=False,
                timeout=60,prepare_t6='graph',prepare_cpu=True,tp8_w2_k=320)
        with tempfile.TemporaryDirectory() as name, patch.object(host.subprocess,'Popen') as launch:
            launch.return_value.wait.return_value = 0
            (Path(name)/'done.json').write_text('{}')
            for profile, mode in [('fast-qb-wo-overlap-ep','graph'),('check','graph'),
                                  ('fast-qb-wo-overlap-ep','joined'),('check','joined'),
                                  ('fast-qb-wo-overlap-ep','single'),('check','single'),
                                  ('fast-qb-wo-overlap-ep','lookup'),('check','lookup'),
                                  ('fast-qb-wo-overlap-ep',None)]:
                a.prepare_t6 = mode
                a.prepare_trace = a.operators = mode=='single'
                host.run_one(a,[],Path(name),profile)
                args = launch.call_args.args[0]
                i = args.index(a.image_id)
                if mode and profile != 'check':
                    self.assertEqual(args[i-len(host.prepare_overlay()):i],host.prepare_overlay())
                    self.assertIn('--prepare-cpu',args[i:])
                    self.assertEqual('--prepare-trace' in args[i:], mode=='single')
                    self.assertTrue(any(x.endswith(':/opt/dsv41/runner/prepare_lookup910.py:ro') for x in args[:i]))
                    self.assertTrue(any(x.endswith(':/opt/dsv41/runner/prepare_single910.py:ro') for x in args[:i]))
                    self.assertTrue(any(x.endswith(':/opt/dsv41/runner/prepare_joined910.py:ro') for x in args[:i]))
                    self.assertEqual(args[args.index('--prepare-t6')+1],mode)
                else:
                    self.assertNotIn('--prepare-cpu',args)
                    self.assertNotIn('--prepare-t6',args)
                    self.assertNotIn(host.prepare_overlay()[1],args)

    def test_cpu_summary_uses_one_rank_per_step(self):
        from prepare_summary import cpu_summary
        def request(rank):
            samples = []
            for i in range(8):
                samples.append({'inputs': [10000 if rank==i else 0],
                                'tables': [8000 if rank==(i+1)%8 else 0],
                                'metadata': [1000], 'engram': [90000]})
            return dict(rank=rank, samples=samples)
        rows = [request(i) for i in reversed(range(8))]
        totals = cpu_summary(rows)
        self.assertEqual(totals['pre_engram_max_p95_us'],11)
        self.assertEqual(totals['max_minus_median_p95_us'],10)
        self.assertEqual(totals['slowest_rank_counts'],dict.fromkeys(range(8),1))
        with self.assertRaises(ValueError):
            cpu_summary(rows[:7])
        rows[0]['samples'].pop()
        with self.assertRaises(ValueError):
            cpu_summary(rows)


    def test_parse_compare_trace_layout(self):
        import operators
        with tempfile.TemporaryDirectory() as name, patch.object(operators,'process') as process:
            base=Path(name)
            extra=base/'prepare-trace'
            for mode in ('off','single','fused'):
                root=base if mode=='off' else extra/mode
                for n in (128,2048):
                    path=root/'operators'/str(n)
                    path.mkdir(parents=True)
                    (path/'capture.json').write_text(json.dumps(dict(prepare_mode=mode,length=n)))
            operators.process_run(base)
            self.assertEqual([c.args[0] for c in process.call_args_list],
                             [base,extra/'single',extra/'fused'])
            f=extra/'single/operators/128/capture.json'
            f.write_text(json.dumps(dict(prepare_mode='off',length=128)))
            with self.assertRaisesRegex(ValueError,'Mismatched single'):
                operators.process_run(base)
            f.unlink()
            with self.assertRaisesRegex(ValueError,'Incomplete single'):
                operators.process_run(base)

    def test_parse_legacy_trace_layout(self):
        import operators
        with tempfile.TemporaryDirectory() as name, patch.object(operators,'process') as process:
            root=Path(name)
            operators.process_run(root)
            process.assert_called_once_with(root)
            process.reset_mock()
            extra=root/'prepare-trace'
            (extra/'operators').mkdir(parents=True)
            operators.process_run(root)
            self.assertEqual([c.args[0] for c in process.call_args_list],[root,extra])
            (extra/'single').mkdir()
            with self.assertRaisesRegex(ValueError,'Mixed single'):
                operators.process_run(root)

    def test_profile_restores_and_isolates(self):
        llm = Engine()
        args = SimpleNamespace(prepare_t6='single')
        def collect(*items, prepare_mode):
            self.assertEqual(prepare_mode, 'single')
            self.assertEqual(llm.mode, 'single')
            self.assertEqual(items[-1], Path('run/prepare-trace'))
            raise RuntimeError('capture failed')
        with self.assertRaisesRegex(RuntimeError, 'capture failed'):
            pair.candidate_profile(collect, llm, None, None, None, None, args, Path('run'))
        self.assertEqual(llm.calls,['single','off'])

    def test_matching_profile_evidence(self):
        from operators import collect
        class Profiler:
            def __init__(self):
                self.paths = []
            def collective_rpc(self,method,args):
                self.paths.append(args[0])
                return list(range(8))
        engine = Profiler()
        args = SimpleNamespace(prepare_trace=True, lengths='128', profile='fast-qb-wo-overlap-ep',
                               seed=77, temperature=1., draft='graph', rank_trace=True)
        with tempfile.TemporaryDirectory() as name, patch('report.measure', return_value=[[12]*12]*8):
            root = Path(name)
            collect(engine, lambda *_: sample('slots'), lambda *_: [11], None, None, args,
                    root, prepare_mode='slots')
            info = json.loads((root/'operators/128/capture.json').read_text())
            self.assertEqual(info['prepare_mode'],'slots')
            self.assertEqual(len(info['prepare_coverage']),8)
            self.assertEqual(engine.paths[-1],'')
            with self.assertRaisesRegex(ValueError, 'Incomplete prepare coverage'):
                collect(engine, lambda *_: sample('off'), lambda *_: [11], None, None, args,
                        root/'second', prepare_mode='slots')
            self.assertEqual(engine.paths[-1],'')

    def test_paired_trace_details(self):
        from prepare_summary import trace_details
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            path = root/'operators/128'
            path.mkdir(parents=True)
            summary = dict(prepare_mode='single',length=128,cycles=9,records_per_cycle=1000,
                           by_name=[dict(op='one',calls_per_step=1,mean_us_per_step=12.5)],
                           rank_trace=True)
            (path/'summary.json').write_text(json.dumps(summary))
            intervals = [dict(index=i,mean_gap_us=[100]*8,mean_reduce_us=[50]*8,max_gap_us=101)
                         for i in range(88)]
            (path/'ranks.json').write_text(json.dumps(dict(world=8,cycles=8,intervals=intervals)))
            data = trace_details(root,128,'single')
            self.assertEqual(data['boundaries'][87]['mean_of_max_gap_us'],101)
            self.assertEqual(data['rank0_us_per_cycle'],{'one':12.5})
            with self.assertRaisesRegex(ValueError,'mode or length'):
                trace_details(root,128,'off')
