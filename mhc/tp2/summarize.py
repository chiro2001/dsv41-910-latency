"""Summarize data from both vLLM workers, excluding unrelated runner output."""
import argparse
from collections import defaultdict
from pathlib import Path
import json
import re
import statistics


def parse(path):
    data=defaultdict(dict)
    finished=set()
    starts=set()
    active=set()
    for line in Path(path).read_text(errors='replace').splitlines():
        for m in re.finditer(r'LX_TP2_AR active (\d+ direct_out (?:True|False))',line):
            active.add(m[1])
        for part in line.split('LX_TP2_MICRO ')[1:]:
            row,_=json.JSONDecoder().raw_decode(part.lstrip())
            rank=row['rank']
            if row.get('start'): starts.add(rank)
            if row.get('complete'): finished.add(rank)
            if 't' in row:
                data[(row['t'],rank)].update(row)
    result={'started':sorted(starts),'complete':sorted(finished),
            'inplace_calls':sorted(active),'cases':[]}
    for t in (6,5):
        ranks=[data[t,i] for i in (0,1)]
        if not all('checks' in d for d in ranks): continue
        out={'t':t,'rank_checks':[d['checks'] for d in ranks]}
        out['bitwise']={key:all(not any(r['checks'][key]['changed'].values()) for r in ranks)
                        for key in ranks[0]['checks']}
        if all('samples_us' in d for d in ranks):
            samples=[d['samples_us'] for d in ranks]
            assert samples[0].keys()==samples[1].keys()
            critical={key:[max(a,b) for a,b in zip(samples[0][key],samples[1][key],strict=True)]
                      for key in samples[0]}
            out['critical_us']=critical
            out['median_us']={k:round(statistics.median(v),4) for k,v in critical.items()}
            pairs=[('ar_mhc','ag_mhc'),('wo_native','wo_copy'),('wo_native','wo_direct'),
                   ('wo_native','wo_ag'),('wo_native','wo_ag_out'),('wo_direct','wo_ag_out')]
            out['comparison']={}
            for ref,tag in pairs:
                if tag not in critical or ref not in critical: continue
                df=[a-b for a,b in zip(critical[ref],critical[tag],strict=True)]
                out['comparison'][ref+'__'+tag]={'median_saved_us':round(statistics.median(df),4),
                                               'wins':sum(d>0 for d in df),'rounds':len(df)}
        result['cases'].append(out)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('log')
    parser.add_argument('--brief',action='store_true')
    args=parser.parse_args()
    out=parse(args.log)
    if args.brief:
        for case in out['cases']:
            case.pop('rank_checks',None); case.pop('critical_us',None)
    print(json.dumps(out,ensure_ascii=False,indent=2))
