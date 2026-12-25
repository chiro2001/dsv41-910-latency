"""Replay the exact CLI from trusted local traces; never execute log text."""
import argparse
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from replay import invocation

def main():
    p=argparse.ArgumentParser()
    p.add_argument('source',help='experiment name under results/')
    p.add_argument('name',help='fresh local result name')
    p.add_argument('--profile',action='store_true')
    p.add_argument('--print-only',action='store_true')
    args=p.parse_args()
    os.chdir(Path(__file__).resolve().parent.parent)
    for key in (args.source,args.name):
        if not re.fullmatch('[a-zA-Z0-9_-]+',key):p.error('expected a local experiment name')
    cmd=invocation(Path('results',args.source+'.jsonl'),args.name,profile=args.profile)
    print(cmd,flush=True)
    if args.print_only:return
    # Invocation validates the output name, only quotes arguments parsed from JSON
    # and restricts environment variables. Do not inherit settings from other runs.
    env={k:v for k,v in os.environ.items() if not k.startswith('LX_')}
    subprocess.run(['bash','-ec',cmd],env=env,check=True)
    trace=Path('results',args.name+'.jsonl')
    if '"finished": true' not in trace.with_suffix('.log').read_text():sys.exit('incomplete run')
    subprocess.run([sys.executable,'bench/report.py',str(trace)],check=True)
if __name__=='__main__':main()
