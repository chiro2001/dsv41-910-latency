"""Recompute the paired WoB experiment. A positive difference means less time."""
from pathlib import Path
from statistics import mean

from compare import CASES, select
from verify import require

# Current order and reversed markers, each with a full drain or a vector-only
# dependency before POST. All four enforce the full drain after POST.
GRID = ((1951, 1952), (1954, 1955))
SEEDS = (79, 77, 78, 80)


def effects(values):
    (a, b), (c, d) = GRID
    normal = values[a] - values[b]
    reverse = values[c] - values[d]
    return {
        "overlap_normal": normal,
        "overlap_reverse": reverse,
        "order_full": values[a] - values[c],
        "order_vector": values[b] - values[d],
        "interaction": reverse - normal,
        "order_baseline": values[1862] - values[1932],
        "full_vs_baseline": values[1862] - values[a],
        "vector_vs_baseline": values[1862] - values[b],
        "combined_vs_baseline": values[1862] - values[d],
    }


def summarize(frames, column):
    expected = {(run, seed, mode, length)
                for run, seed in enumerate(SEEDS, 1957) for mode, length in CASES}
    require(set(frames) == expected, "missing paired case")
    samples = {}
    for key, data in frames.items():
        require({1862, 1932, 1951, 1952, 1954, 1955} <= data.keys(), "incomplete grid")
        samples[key] = effects({k: v[column] for k, v in data.items()})
    for name in next(iter(samples.values())):
        groups = [[v[name] for key, v in samples.items() if key[2:] == case] for case in CASES]
        yield name, [mean(g) for g in groups], min(map(min, groups)), max(map(max, groups))


if __name__ == "__main__":
    source = select(Path(__file__).resolve().parent, range(1957, 1961))
    for column, label in enumerate(("mean", "P95")):
        print(label, "us", *CASES, "min", "max")
        for name, values, worst, best in summarize(source, column):
            print(f"{name:23}", *(f"{v:+.2f}" for v in values + [worst, best]))
