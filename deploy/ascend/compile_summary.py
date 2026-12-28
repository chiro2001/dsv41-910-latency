"""Cross-check the eight workers and locate Triton callbacks in ordinary decode."""
import json
import math
from pathlib import Path
import sys
from statistics import mean

from report import ACCEPTED, DRAFTS, ranks, t6_intervals, require


def summarize(req):
    details = ranks(req['details'])
    ms, hits, misses, matched = [], 0, 0, []
    for detail in details:
        rank, rows, stats = detail['rank'], detail['rows'], detail['compiler']
        require(stats['active'], 'Triton listener did not stay installed')
        require(stats['hits'] + stats['misses'] == len(stats['calls']), 'missing callback')
        hits += stats['hits']
        misses += stats['misses']
        steps = t6_intervals([(r['t'], r['k'], r['new']) for r in rows])[3:-3]
        require(steps, 'No retained T6 intervals')
        for i in steps:
            a, b = rows[i]['ns'], rows[i+1]['ns']
            if rank == 0:
                ms.append((b-a)/1e6)
            for call in stats['calls']:
                if a <= call['end_ns'] < b:
                    matched.append(dict(rank=rank, row=i, step_ms=round((b-a)/1e6, 3),
                                        hit=call['hit'], us=call['us'], name=call['name']))
    return dict(prompt=req['prompt'], seed=req['seed'], mean_ms=round(mean(ms), 3),
                p95_ms=round(sorted(ms)[math.ceil(.95*len(ms))-1], 3),
                max_ms=round(max(ms), 3), hits=hits, misses=misses,
                acceptance=round(1+req['counters'][ACCEPTED]/req['counters'][DRAFTS], 4),
                output_sha256=req['output_sha256'],
                retained_hits=sum(x['hit'] for x in matched),
                retained_misses=sum(not x['hit'] for x in matched),
                longest_callbacks=sorted(matched, key=lambda x: -x['us'])[:4])


def validate(events, mode):
    require(events and all(e['mode']==mode for e in events), 'missing or mixed modes')
    for name in ('installed', 'sample_equal', 'reselected'):
        seen = [e['rank'] for e in events if e['event']==name]
        expected = range(8) if mode=='static' or name=='installed' else []
        require(sorted(seen)==list(expected), 'incomplete or repeated '+name)
    jobs = [e for e in events if e['event']=='compiler']
    if mode=='static':
        require(len(jobs)==1 and jobs[0]['rank']==0 and jobs[0]['status']==0,
                'static compiler failed, skipped or repeated')
    else:
        require(not jobs, 'compiler in control')
    return jobs


def main(path, mode):
    events = []
    for line in (path/'engine.log').read_text(errors='replace').splitlines():
        if 'LX_COMPILE {' in line:
            events.append(json.JSONDecoder().raw_decode(line.split('LX_COMPILE ', 1)[1])[0])
    print('compiler', validate(events, mode))
    requests = (path/'requests.jsonl').read_text().splitlines()
    require(len(requests)==4, 'incomplete ordinary requests')
    for line in requests:
        print(json.dumps(summarize(json.loads(line))))


if __name__=='__main__':
    main(Path(sys.argv[1]), sys.argv[2])
