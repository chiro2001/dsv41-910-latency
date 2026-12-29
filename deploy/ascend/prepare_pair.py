"""Same-engine off/on crossover. The ordinary benchmark remains the unmodified control."""
import json
import math
from statistics import mean, median

from report import ACCEPTED, DRAFTS, measure, ranks
from weights import require


def describe(values):
    require(values and all(math.isfinite(x) and x > 0 for x in values), 'Missing T6 intervals')
    return dict(n=len(values), mean=mean(values), p50=median(values),
                p95=sorted(values)[math.ceil(.95*len(values))-1], norm4661=4661/mean(values))


def _rank_args(physical):
    # The eight-rank overlay can still be used with an older image's report.py.
    require(physical in (1, 2, 4, 8), 'Expected 1, 2, 4 or 8 physical ranks')
    return {} if physical == 8 else {'physical': physical}


def check_coverage(req, mode, *, allow_short=False, physical=8):
    data = []
    for item in ranks(req['details'], **_rank_args(physical)):
        stats = item.get('prepare_t6')
        if mode == 'off':
            require(stats is None, 'Control ran candidate code')
            continue
        n = sum((r['t'], r['k'], r['new']) == (6, 5, 0) for r in item['rows'])
        if allow_short and n < 2:
            # Natural EOS may end before the first reusable decode template.
            require(mode in ('single','fused') and stats is not None and item['rows']
                    and stats['eligible'] == stats['joined'] == stats['warmed'] == n
                    and stats['slots'] == n*13 and stats['plans'] == n*5
                    and not any(stats.get(k, 0) for k in ('fallback','checked','rebuilt','front',
                                                          'history','replays','single','audited')),
                    'Invalid coverage for short evaluation output')
            data.append(stats)
            continue
        require(stats is not None and stats['eligible'] == stats['joined'] == n and n > 0
                and stats['fallback'] == 0 and stats['slots'] == 13*n,
                f'Incomplete prepare coverage on rank {item["rank"]}: expected {n}, got {stats}')
        plan = mode.removeprefix('check-')
        if plan in ('graph', 'fused', 'joined', 'single', 'lookup'):
            require(stats['plans'] == n*5, 'Incomplete T6 plan coverage')
        if plan in ('front', 'graph', 'fused', 'joined', 'single', 'lookup'):
            require(stats['front'] == stats['history'] == n-1 > 0 and stats['warmed'] == 1
                    and stats['audited'] == (n-1 if mode.startswith('check') else 0),
                    f'Incomplete T6 inputs, rank {item["rank"]} got {stats}')
        if plan == 'fused':
            require(not any(stats.get(k, 0) for k in ('single','replays','lookups','table_checks')),
                    'Separate fused arm ran the single-call path')
        if plan in ('joined', 'single', 'lookup'):
            checking = mode.startswith('check')
            lookups = n-1 if plan=='lookup' else 0
            require(stats.get('lookups', 0)==lookups
                    and stats.get('lookup_checks', 0)==(lookups if checking else 0),
                    'Missing or unexpected T6 Engram lookup')
            if plan in ('single', 'lookup'):
                require(stats['single'] == n-1 and stats['captures']==0, 'Incomplete T6 single launch')
            require(stats['replays'] == n-1 and stats['table_checks'] == (n-1 if checking else 0)
                    and (checking or stats['captures'] == 0), 'Incomplete T6 input graph')
        if mode.startswith('check'):
            require(stats['checked'] == n, 'Audit skipped a T6 step')
        else:
            require(stats['checked'] == stats['rebuilt'] == 0,
                    'Slot addresses changed during measurement')
        data.append(stats)
    return data


def run(llm, sampling, tokenizer, args, folder, generate, prompt, canary, *, physical=8):
    compare = args.prepare_t6 == 'compare'
    rank_args = _rank_args(physical)
    if physical < 8:
        require(compare and args.weights == 'dummy' and args.draft == 'graph',
                'Partial TP8 preparation is only for a dummy graph crossover')
    def switch(mode):
        if compare and mode not in ('off', 'cpu-on', 'cpu-off'):
            mode = 'pair-' + mode
        result = llm.collective_rpc('lx_prepare_t6', args=(mode,))
        require(len(result)==physical and all(x==mode for x in result), 'Incomplete mode switch')

    def request(mode, n, count, temp, seed):
        switch(mode)
        rec = generate(llm, sampling, prompt(tokenizer, n), count, temp, seed)
        coverage = check_coverage(rec, mode, **rank_args)
        row = dict(mode=mode, prompt=n, seed=seed, tokens=count, temperature=temp,
                   sha256=rec['output_sha256'], counters=rec['counters'], coverage=coverage)
        if not mode.startswith('check'):
            spans = measure(rec, args.profile, args.draft, **rank_args)
            row.update(step_ms=spans[0], decode_tps=(count-1)/rec['decode_s'],
                       rank_means=[mean(x) for x in spans])
        return row

    def append(file, row):
        file.write(json.dumps(row, allow_nan=False)+'\n')
        file.flush()

    if compare:
        modes = ('off', 'fused', 'single')
    elif args.prepare_t6 == 'lookup':
        modes = ('off', 'single', 'lookup')
    else:
        modes = ('off', args.prepare_t6)
    out = dict(profile=args.profile, weights=args.weights, candidate=args.prepare_t6,
               observed_only=True, lengths={})
    if physical < 8:
        out.update(physical=physical, logical=8)
    try:
        with (folder/'prepare.jsonl').open('x') as f:
            def audit_arm(arm, length, reference, fields):
                prefix = 'long_' if length == 2048 else ''
                mode = 'check' if arm == 'slots' else 'check-' + arm
                audit = request(mode, length, 64, 0., args.seed)
                same = audit['sha256'] == reference['output_sha256']
                checked = [x['checked'] for x in audit['coverage']]
                fields[prefix + 'greedy_match'] = same
                fields[prefix + 'checked_steps'] = checked
                append(f, audit)
                print('PREPARE_CHECK_LONG' if prefix else 'PREPARE_CHECK',
                      checked, same, arm, flush=True)

            arms = (modes[-1], 'fused') if compare else (modes[-1],)
            for arm in arms:
                audit_arm(arm, 128, canary, out if arm == modes[-1] else out.setdefault('fused_audit', {}))
            if args.prepare_t6 != 'slots' and '2048' in args.lengths.split(','):
                switch('off')
                long_ref = generate(llm, sampling, prompt(tokenizer, 2048), 64, 0., args.seed)
                check_coverage(long_ref, 'off', **rank_args)
                for arm in arms:
                    audit_arm(arm, 2048, long_ref, out if arm == modes[-1] else out['fused_audit'])
            for n in map(int, args.lengths.split(',')):
                rows = {m: [] for m in modes}
                for i in range(args.repeat):
                    for m in modes[::1 if i%2==0 else -1]:
                        rec = request(m, n, args.tokens, args.temperature, args.seed+i)
                        rows[m].append(rec)
                        append(f, rec)
                        print('PREPARE_REQUEST', n, i, m, describe(rec['step_ms']), flush=True)
                out['lengths'][n] = result = {}
                for m in modes:
                    xs = rows[m]
                    result[m] = dict(**describe([v for x in xs for v in x['step_ms']]),
                        decode_tps=mean(x['decode_tps'] for x in xs),
                        accept=1+sum(x['counters'][ACCEPTED] for x in xs)/sum(x['counters'][DRAFTS] for x in xs))
                comparisons = [(m, modes[-1], None if m == 'off' else 'vs_' + m)
                               for m in modes[:-1]]
                if compare:
                    comparisons.append(('off', 'fused', 'fused_vs_off'))
                for control, trial, name in comparisons:
                    pairs = list(zip(rows[control], rows[trial]))
                    require(all(x['seed'] == y['seed'] for x,y in pairs), 'Unpaired T6 seeds')
                    diff = result if name is None else result.setdefault(name, {})
                    diff['same_output'] = [x['sha256']==y['sha256'] for x,y in pairs]
                    diff['same_counters'] = [x['counters']==y['counters'] for x,y in pairs]
                    diff['paired_ms_saved'] = [mean(x['step_ms'])-mean(y['step_ms']) for x,y in pairs]
                print('PREPARE_RESULT', n, json.dumps(result, allow_nan=False), flush=True)
        if getattr(args, 'prepare_cpu', False):
            with (folder/'prepare-cpu.jsonl').open('x') as file:
                for mode in modes:
                    switch(mode)
                    try:
                        switch('cpu-on')
                        for i in range(2):
                            rec = generate(llm, sampling, prompt(tokenizer, 128), 64, 0., args.seed)
                            check_coverage(rec, mode, **rank_args)
                            data = host_details(rec, **rank_args)
                            append(file, dict(mode=mode, repeat=i, ranks=data,
                                              greedy_match=rec['output_sha256']==canary['output_sha256']))
                            print('PREPARE_CPU', mode, i, 'metadata_us',
                                  [round(d['stats']['metadata']['wall_us'],1) for d in data], flush=True)
                    finally:
                        switch('cpu-off')
        if getattr(args, 'prepare_events', False):
            require(compare and args.weights=='dummy' and args.prepare_cpu, 'Expected dummy compare')
            with (folder/'prepare-events.jsonl').open('x') as file:
                for mode in ('fused','single'):
                    switch(mode)
                    for n in map(int, args.lengths.split(',')):
                        llm.collective_rpc('lx_fetch',args=('events',))
                        rec = generate(llm,sampling,prompt(tokenizer,n),96,args.temperature,args.seed)
                        check_coverage(rec,mode,**rank_args)
                        measure(rec,args.profile,args.draft,**rank_args)
                        append(file,dict(mode=mode,prompt=n,details=rec['details']))
    finally:
        switch('off')
    (folder/'prepare.json').write_text(json.dumps(out, allow_nan=False, indent=2)+'\n')


def evaluate_pair(llm, sampling, prompts, candidate, folder, evaluate):
    """Keep both evaluations out of the timers. Verify each request on all ranks."""
    require(candidate in ('single', 'fused') and prompts, 'Expected one audited compare arm')

    def switch(mode):
        reply = llm.collective_rpc('lx_prepare_t6', args=(mode,))
        require(len(reply)==8 and all(x==mode for x in reply), 'Incomplete evaluation mode switch')

    try:
        # Discard prior post-run diagnostics before starting the first question.
        switch('off')
        llm.collective_rpc('lx_fetch')
        with (folder/'eval-prepare.jsonl').open('x') as log:
            for arm in ('off', candidate):
                switch('off' if arm == 'off' else 'pair-' + arm)
                covered = []

                def after(i):
                    details = llm.collective_rpc('lx_fetch')
                    stats = check_coverage(dict(details=details), arm, allow_short=True)
                    spans = [sum((x['t'], x['k'], x['new']) == (6, 5, 0)
                                 for x in r['rows']) for r in ranks(details)]
                    require(len(set(spans)) == 1 and all(r['rows'] for r in details),
                            'Inconsistent evaluation steps across ranks')
                    used = min((r['front'] for r in stats), default=0)
                    require(i == len(covered), 'Evaluation request order changed')
                    covered.append(used)
                    log.write(json.dumps(dict(index=i, mode=arm, eligible=spans[0],
                                              front=used, coverage=stats), allow_nan=False)+'\n')
                    log.flush()

                name = 'eval-output.jsonl' if arm == 'off' else f'eval-{arm}-output.jsonl'
                evaluate(llm, sampling, prompts, filename=name, after=after)
                require(len(covered) == len(prompts) and (arm == 'off' or sum(covered) > 0),
                        'Incomplete paired evaluation or no candidate input preparation')
    finally:
        switch('off')


def host_details(rec, *, physical=8):
    phases = ('inputs','tables','metadata','engram')
    result = []
    for d in ranks(rec['details'], **_rank_args(physical)):
        steps = [r for r in d['rows'] if (r['t'],r['k'],r['new']) == (6,5,0)]
        samples = [r.get('prepare_cpu',{}) for r in steps[3:-3]]
        expected = phases+('lookup',) if samples and 'lookup' in samples[0] else phases
        require(samples and all(set(x)==set(expected) for x in samples),
                f'Incomplete T6 host stages on rank {d["rank"]}')
        stats = {}
        for name in expected:
            wall, cpu, minor, major, voluntary, involuntary = zip(*(x[name] for x in samples))
            stats[name] = dict(wall_us=mean(wall)/1e3, cpu_us=mean(cpu)/1e3,
                               minor=sum(minor), major=sum(major),
                               switches=[sum(voluntary),sum(involuntary)])
        result.append(dict(rank=d['rank'], stats=stats, samples=samples))
    return result


def candidate_profile(collect, llm, generate, prompt, sampling, tokenizer, args, folder):
    """The normal crossover restores off. Reactivate only for an explicit extra trace."""
    def switch(mode):
        results = llm.collective_rpc('lx_prepare_t6', args=(mode,))
        require(len(results) == 8 and all(m == mode for m in results),
                'Incomplete profile mode switch')

    try:
        compare = args.prepare_t6 == 'compare'
        for mode in (('fused', 'single') if compare else (args.prepare_t6,)):
            switch('pair-' + mode if compare else mode)
            dest = folder/'prepare-trace'
            collect(llm, generate, prompt, sampling, tokenizer, args,
                    dest/mode if compare else dest, prepare_mode=mode)
    finally:
        switch('off')
