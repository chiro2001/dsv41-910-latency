"""Render a standalone command for one of the local bench result records."""
import argparse
import json
import shlex
import re
from pathlib import Path


def invocation(path,tag,devices=None,profile=False):
    with open(path) as f:
        first=json.loads(next(f))
    args=first['args'].copy()
    env=first['env'].copy()
    if not re.fullmatch('[a-zA-Z0-9_-]+',tag):raise ValueError('bad result name')
    args['trace']=f'results/{tag}.jsonl'
    args['profdir']=f'profiles/{tag}' if profile else None
    if 'LX_TEACHER_DIR' in env:env['LX_TEACHER_DIR']='valid/'+tag
    if devices:
        if len(devices.split(','))!=args['tp']:raise ValueError('devices must match TP')
        env['DIES']=devices
    argv=[]
    for k,v in args.items():
        if v is None or v is False:continue
        argv+=['--'+k.replace('_','-')]
        if v is True:continue
        if isinstance(v,list):argv.extend(map(str,v))
        elif isinstance(v,dict):argv.append(json.dumps(v,separators=(',',':')))
        else:argv.append(str(v))
    keep=lambda k: k in ('DIES','VLLM_DISABLE_COMPILE_CACHE') or (k.startswith('LX_') and re.fullmatch('[A-Z0-9_]+',k))
    e=shlex.join(['env',*(k+'='+env[k] for k in sorted(env) if keep(k))])
    return (f"test ! -e results/{tag}.jsonl && test ! -e results/{tag}.log && "
            +e+" bash runner/run.sh "+shlex.join(argv)+f" > results/{tag}.log 2>&1")


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('path',type=Path)
    p.add_argument('tag')
    p.add_argument('--devices')
    p.add_argument('--profile',action='store_true')
    a=p.parse_args()
    print(invocation(a.path,a.tag,a.devices,a.profile))
