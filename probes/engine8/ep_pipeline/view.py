"""Build a standalone view of a single invocation per load and mode."""
import argparse
import json
from pathlib import Path
from statistics import median
from timeline import read_frame, review

HERE = Path(__file__).resolve().parent


def build(paths):
    cases = []
    for path in paths:
        d = json.loads(path.read_text())
        rate = review(d)
        for n, modes in d["ticks"].items():
            for m, frames in modes.items():
                first, wide = d["modes"][int(m)]
                if type(first) is not int or type(wide) is not bool:
                    raise ValueError("Invalid configuration")
                lanes = read_frame(frames[0], wide)
                base, mix = (d["timings"][n][key] for key in ("-1", m))
                cases.append(dict(seed=int(d["seed"]), n=int(n), mode=int(m), first=first,
                                  rest=24 if wide else 18, rate=rate,
                                  base=median(base), mix=median(mix), pairs=len(base),
                                  names=[list(lanes[i]) for i in (0, 18, 20, 22, 24, 60, 66, 68)],
                                  starts=[[a for a,b in row.values()]+[list(row.values())[-1][1]] for row in lanes]))
    raw = json.dumps(cases, separators=(',', ':'), allow_nan=False)
    return (HERE/'view.template.html').read_text().replace('/*DATA*/[]', raw.replace('<', r'\u003c'))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('out', type=Path)
    parser.add_argument('inputs', nargs='+', type=Path)
    args = parser.parse_args()
    args.out.write_text(build(args.inputs))
