"""Cross-check the eight workers and locate Triton callbacks in ordinary decode."""
import json
import math
from pathlib import Path
import sys
from statistics import mean

from report import ACCEPTED, DRAFTS, ranks, t6_intervals, require


def summarize(req, listener=True):
    details = ranks(req['details'])
    ms, hits, misses, matched = [], 0, 0, []
    for detail in details:
        rank, rows = detail['rank'], detail['rows']
        if not listener:
            require('compiler' not in detail, 'listener unexpectedly enabled')
            stats = dict(active=True, hits=0, misses=0, calls=[])
        else:
            stats = detail['compiler']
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
    result = dict(prompt=req['prompt'], seed=req['seed'], mean_ms=round(mean(ms), 3),
                p95_ms=round(sorted(ms)[math.ceil(.95*len(ms))-1], 3),
                max_ms=round(max(ms), 3), hits=hits, misses=misses,
                acceptance=round(1+req['counters'][ACCEPTED]/req['counters'][DRAFTS], 4),
                output_sha256=req['output_sha256'],
                retained_hits=sum(x['hit'] for x in matched),
                retained_misses=sum(not x['hit'] for x in matched),
                longest_callbacks=sorted(matched, key=lambda x: -x['us'])[:4])

    if not listener:
        for key in ('hits', 'misses', 'retained_hits', 'retained_misses', 'longest_callbacks'):
            del result[key]
        result['listener'] = False
    return result


def validate(events, mode):
    require(events and all(e['mode']==mode for e in events), 'missing or mixed modes')
    for name in ('installed', 'sample_equal', 'reselected'):
        seen = [e['rank'] for e in events if e['event']==name]
        expected = range(8) if mode in ('static','one') or name=='installed' else []
        require(sorted(seen)==list(expected), 'incomplete or repeated '+name)
    if mode in ('control','one'):
        require(all(e.get('listener') is False for e in events if e['event']=='installed')
                and not any(e['event']=='fetch' for e in events), 'unexpected listener')
    jobs = [e for e in events if e['event']=='compiler']
    if mode in ('static','one'):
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
        print(json.dumps(summarize(json.loads(line), mode not in ('control','one'))))


if __name__=='__main__':
    main(Path(sys.argv[1]), sys.argv[2])
