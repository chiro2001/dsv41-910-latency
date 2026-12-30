"""Export only phase spans and counts, ordered independently at each layer."""
from pathlib import Path
import argparse
import json

import numpy as np

from route_report import read


def build(path):
    payload = {}
    for prompt, (n, data) in read(path):
        if prompt not in (128, 2048):
            raise ValueError("Expected a short or long request cohort")
        keys = ['up', 'gap1', 'pack', 'gap2', 'down', 'total']
        order = np.argsort(-data['total'], axis=0)
        columns = [np.take_along_axis(a, order, axis=0) for a in [n, *[data[k] for k in keys]]]
        # step, layer, lane sorted by duration, metric
        payload[str(prompt)] = np.stack(columns, axis=-1).transpose(2, 1, 0, 3).astype(int).tolist()
    if set(payload) != {"128", "2048"}:
        raise ValueError("Both cohorts required")
    template = Path(__file__).with_name('route.template.html').read_text()
    return template.replace('/*DATA*/{}', json.dumps(payload, separators=(',', ':'), allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument('dir', type=Path)
    p.add_argument('out', type=Path)
    a = p.parse_args()
    a.out.write_text(build(a.dir))
