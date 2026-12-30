"""Embed precomputed numeric aggregates, never paths or per-worker traces."""
import json
from pathlib import Path
import argparse
import math


def render(data):
    def check(obj):
        if isinstance(obj, list):
            return len(obj)==3 and all(check(v) for v in obj)
        if isinstance(obj, dict):
            return bool(obj) and all(key.isascii() and key.replace('_','').isalnum() and check(value)
                                     for key, value in obj.items())
        return type(obj) in (float,int) and math.isfinite(obj)
    if set(data) != {'128','2048'} or not check(data):
        raise ValueError('Expected numeric summaries of both lengths')
    template = Path(__file__).with_name('branch.template.html').read_text()
    return template.replace('/*DATA*/', json.dumps(data,allow_nan=False,separators=(',',':')))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('report',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    args.output.write_text(render(json.loads(args.report.read_text())))
