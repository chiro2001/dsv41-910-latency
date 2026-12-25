"""Compact display of bit mismatches and median latency in probe.py output."""
import json
from pathlib import Path
import sys

for filename in sys.argv[1:]:
    rows=[json.loads(s) for s in Path(filename).read_text().splitlines() if s.startswith('{')]
    for t in (6,5):
        modes={}
        times={}
        for row in rows:
            if row.get('t')==t:
                name=str(row['mode'])
                issues={k:v for k,v in row['changed'].items() if v}
                modes.setdefault(name,[]).append(f"{row['kind'].split('_')[0]}={issues or 'OK'}")
            if row.get('bench','').startswith(f'T{t}/'):
                times[row['bench'].split('/')[1]]=row['median_us']
        for name in ('native','old',*[k for k in modes if k not in ('native','old')],*[k for k in times if k not in modes and k not in ('native','old')]):
            if name in times or name in modes:
                print(f'T={t} mode={name:>6} us={times.get(name,"-")!s:>7}',*modes.get(name,[]))
