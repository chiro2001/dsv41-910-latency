"""Predict the next decode step from paired replay. No engine outcome enters this estimate."""
from pathlib import Path
from compare import compare, select
from project_prefix import measured
from verify import require

RUNS = range(1967, 1971)


def project(folder):
    frames = select(folder, RUNS)
    base = measured(folder, 1880, 1862)
    result = {}
    for n in (1962, 1965):
        require(len(frames) == 16 and all({1862, n} <= row.keys() for row in frames.values()), "配对")
        seeds, gains, worst = compare(frames, 1862, n)
        require(seeds == [77, 78, 79, 80], "种子")
        raw = [(gains[i] + gains[i + 2]) / 2 for i in (0, 1)]
        result[n] = dict(worst_us=worst, gains_us=gains, raw_us=raw,
                         estimate_ms=[m - g / 1000 for m, g in zip(base, raw)])
    return result


if __name__ == "__main__":
    for build, fields in project(Path(__file__).resolve().parent).items():
        print(build, {name: [round(x, 6) for x in values] for name, values in fields.items()})
