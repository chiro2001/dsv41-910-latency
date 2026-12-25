"""Compare private engine traces, emitting only aggregate token and timing data."""
from pathlib import Path
import argparse
import hashlib
import json


def profile(path,run):
    rows=[json.loads(line) for line in Path(path).read_text().splitlines() if line.startswith('{')]
    cfg={k:v for k,v in rows[0]['args'].items() if k!='trace'}
    warm=next(r['summary'] for r in rows if r.get('summary',{}).get('run')==-1)
    assert all(q['finite']==q['total'] for q in warm['checks'].values())
    row=next(r for r in rows if r.get('summary',{}).get('run')==run)
    summary=row['summary']
    show={k:summary[k] for k in ('step_ms','e2e_tps','normalized_tps','peak_gib','stats')}
    return cfg,show,row['token_ids']


def paired(path,baseline,run):
    cfg,ref,ref_ids=profile(baseline,run)
    gotcfg,actual,actual_ids=profile(path,run)
    differences={k:[cfg.get(k),gotcfg.get(k)] for k in cfg.keys()|gotcfg.keys() if cfg.get(k)!=gotcfg.get(k)}
    matches=[x==y for x,y in zip(ref_ids,actual_ids)]
    return dict(native=ref,candidate=actual,config=gotcfg,config_changes=differences,
                same_decode_stats=ref['stats']==actual['stats'],tokens=len(actual_ids),
                common_prefix=next((i for i,eq in enumerate(matches) if not eq),len(matches)),
                same_positions=sum(matches),tokens_identical=actual_ids==ref_ids,
                mean_saved_ms=ref['step_ms']['mean']-actual['step_ms']['mean'],
                mean_saved_pct=100*(1-actual['step_ms']['mean']/ref['step_ms']['mean']))


def measure(path):
    rows=[json.loads(line) for line in Path(path).read_text().splitlines() if line.startswith('{')]
    checks=[row for row in rows if 'changed' in row]
    return dict(checks=checks,benchmarks=[row for row in rows if 'bench' in row])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('trace')
    parser.add_argument('--native',default='../same_native.jsonl')
    parser.add_argument('--micro')
    parser.add_argument('--run',type=int,default=0)
    args=parser.parse_args()
    result={'engine':paired(args.trace,args.native,args.run)}
    if args.micro: result.update(measure(args.micro))
    sources=sorted(p for p in Path('.').iterdir() if p.suffix in {'.asc','.py','.cpp','.h','.sh'})
    sources.extend(sorted(p for p in Path('fast').iterdir() if p.suffix in {'.asc','.py','.cpp','.h','.sh'}))
    sources.append(Path('../csrc/mhc910.asc'))
    binaries=sorted(Path('build').glob('*.so'))
    result['sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources+binaries}
    print(json.dumps(result,indent=2))
