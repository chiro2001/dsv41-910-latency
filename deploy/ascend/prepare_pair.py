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


def check_coverage(req, mode):
    data = []
    for item in ranks(req['details']):
        stats = item.get('prepare_t6')
        if mode == 'off':
            require(stats is None, 'Control ran candidate code')
            continue
        n = sum((r['t'], r['k'], r['new']) == (6, 5, 0) for r in item['rows'])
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


def run(llm, sampling, tokenizer, args, folder, generate, prompt, canary):
    def switch(mode):
        result = llm.collective_rpc('lx_prepare_t6', args=(mode,))
        require(len(result)==8 and all(x==mode for x in result), 'Incomplete mode switch')

    def request(mode, n, count, temp, seed):
        switch(mode)
        rec = generate(llm, sampling, prompt(tokenizer, n), count, temp, seed)
        coverage = check_coverage(rec, mode)
        row = dict(mode=mode, prompt=n, seed=seed, tokens=count, temperature=temp,
                   sha256=rec['output_sha256'], counters=rec['counters'], coverage=coverage)
        if not mode.startswith('check'):
            spans = measure(rec, args.profile, args.draft)
            row.update(step_ms=spans[0], decode_tps=(count-1)/rec['decode_s'],
                       rank_means=[mean(x) for x in spans])
        return row

    def append(file, row):
        file.write(json.dumps(row, allow_nan=False)+'\n')
        file.flush()

    modes = ('off', 'single', 'lookup') if args.prepare_t6=='lookup' else ('off', args.prepare_t6)
    out = dict(profile=args.profile, weights=args.weights, candidate=args.prepare_t6,
               observed_only=True, lengths={})
    try:
        with (folder/'prepare.jsonl').open('x') as f:
            audit = request('check' if args.prepare_t6 == 'slots' else 'check-'+args.prepare_t6, 128, 64, 0., args.seed)
            out['greedy_match'] = audit['sha256']==canary['output_sha256']
            out['checked_steps'] = [x['checked'] for x in audit['coverage']]
            append(f, audit)
            print('PREPARE_CHECK', out['checked_steps'], out['greedy_match'], flush=True)
            if args.prepare_t6 != 'slots' and '2048' in args.lengths.split(','):
                switch('off')
                long_ref = generate(llm, sampling, prompt(tokenizer, 2048), 64, 0., args.seed)
                check_coverage(long_ref, 'off')
                long_audit = request('check-'+args.prepare_t6, 2048, 64, 0., args.seed)
                append(f, long_audit)
                out['long_greedy_match'] = long_audit['sha256'] == long_ref['output_sha256']
                out['long_checked_steps'] = [x['checked'] for x in long_audit['coverage']]
                print('PREPARE_CHECK_LONG', out['long_checked_steps'], out['long_greedy_match'], flush=True)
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
                for control in modes[:-1]:
                    pairs = list(zip(rows[control],rows[args.prepare_t6]))
                    diff = result if control=='off' else result.setdefault('vs_single', {})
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
                            check_coverage(rec, mode)
                            data = host_details(rec)
                            append(file, dict(mode=mode, repeat=i, ranks=data,
                                              greedy_match=rec['output_sha256']==canary['output_sha256']))
                            print('PREPARE_CPU', mode, i, 'metadata_us',
                                  [round(d['stats']['metadata']['wall_us'],1) for d in data], flush=True)
                    finally:
                        switch('cpu-off')
    finally:
        switch('off')
    (folder/'prepare.json').write_text(json.dumps(out, allow_nan=False, indent=2)+'\n')


def host_details(rec):
    phases = ('inputs','tables','metadata','engram')
    result = []
    for d in ranks(rec['details']):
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
        switch(args.prepare_t6)
        collect(llm, generate, prompt, sampling, tokenizer, args, folder/'prepare-trace',
                prepare_mode=args.prepare_t6)
    finally:
        switch('off')
