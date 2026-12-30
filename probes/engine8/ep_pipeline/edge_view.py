"""Export only aggregate durations from the eight-way diagnostic."""
import argparse
import json
from pathlib import Path

from edge_report import cohorts, analyze


def render(data):
    template = Path(__file__).with_name('edge.template.html').read_text()
    return template.replace('/*DATA*/', json.dumps(data, allow_nan=False, separators=(',', ':')))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('path', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    data = {int(length): analyze(*pair) for length, pair in cohorts(args.path)}
    if set(data) != {128, 2048}:
        raise ValueError('Expected both input lengths')
    args.output.write_text(render(data))
