"""Build the offline schedule review from independent, paired graph replay runs."""
import argparse
import json
from pathlib import Path
from statistics import median
from summarize import analyze

HERE = Path(__file__).resolve().parent


def aggregate(frames, grid):
    # Keep both W1 and W2 on the same participating Cube cohort. For each
    # Vector phase, use the lane with the longest scalar span in this frame.
    def center(rows):
        return [median(column) if None not in column else None for column in zip(*rows, strict=True)]

    cube, first, last = [], [], []
    for frame in frames:
        assert len(frame) == 3 * grid
        cube.append(center(frame[:18 if grid == 20 else 20]))
        vec = frame[grid:grid + 36]
        first.append(max(vec, key=lambda r: r[3] - r[2]))
        last.append(max(vec, key=lambda r: r[6] - r[5]))
    intervals = [analyze(frame)["w2_wait_tail"] for frame in frames]
    return dict(c=center(cube), a=center(first), b=center(last),
                wait=median(intervals) if None not in intervals else None)


def collect(paths):
    data = {20: {}, 24: {}}
    for path in paths:
        item = json.loads(path.read_text())
        for n, modes in item["ticks"].items():
            grid = len(modes["1"][0]) // 3
            timings = item["timings"][n]
            assert len(timings) == 6 and all(len(t) == 20 for t in timings)
            assert n not in data[grid] and all(len(t) == 8 for t in modes.values())
            data[grid][n] = dict(
                us=[round(median(t), 3) for t in timings],
                wins=[sum(a < b for a, b in zip(t, timings[0], strict=True)) for t in timings],
                marks={k: aggregate(v, grid) for k, v in modes.items()})
    if not all(set(d) == {str(i) for i in range(2, 12)} for d in data.values()):
        raise ValueError("Both grids need expert counts 2 through 11")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("results", nargs="+", type=Path)
    args = parser.parse_args()
    payload = json.dumps(collect(args.results), sort_keys=True, allow_nan=False, separators=(",", ":"))
    # The canonical offline HTML doubles as the template. Change only its dataset.
    template = (HERE.parents[2] / "docs" / "superkernel-pipeline.html").read_text()
    before, sep, tail = template.partition("\nconst D=")
    if not sep or not tail.startswith("{"):
        raise ValueError("Missing embedded data")
    args.output.write_text(before + sep + payload + ";\n" + tail.split("\n", 1)[1])
