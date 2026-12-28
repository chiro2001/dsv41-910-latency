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
                and stats['fallback'] == 0 and stats['slots'] > 0,
                f'Incomplete prepare coverage on rank {item["rank"]}: expected {n}, got {stats}')
        if mode == 'check':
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
        if mode != 'check':
            spans = measure(rec, args.profile, args.draft)
            row.update(step_ms=spans[0], decode_tps=(count-1)/rec['decode_s'],
                       rank_means=[mean(x) for x in spans])
        return row

    def append(file, row):
        file.write(json.dumps(row, allow_nan=False)+'\n')
        file.flush()

    out = dict(profile=args.profile, weights=args.weights, candidate=args.prepare_t6,
               observed_only=True, lengths={})
    try:
        with (folder/'prepare.jsonl').open('x') as f:
            audit = request('check', 128, 64, 0., args.seed)
            out['greedy_match'] = audit['sha256']==canary['output_sha256']
            out['checked_steps'] = [x['checked'] for x in audit['coverage']]
            append(f, audit)
            print('PREPARE_CHECK', out['checked_steps'], out['greedy_match'], flush=True)
            for n in map(int, args.lengths.split(',')):
                modes = ('off', args.prepare_t6)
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
                pairs = list(zip(rows['off'],rows[args.prepare_t6]))
                result['same_output'] = [x['sha256']==y['sha256'] for x,y in pairs]
                result['same_counters'] = [x['counters']==y['counters'] for x,y in pairs]
                result['paired_ms_saved'] = [mean(x['step_ms'])-mean(y['step_ms']) for x,y in pairs]
                print('PREPARE_RESULT', n, json.dumps(result, allow_nan=False), flush=True)
    finally:
        switch('off')
    (folder/'prepare.json').write_text(json.dumps(out, allow_nan=False, indent=2)+'\n')
