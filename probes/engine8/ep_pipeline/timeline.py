"""Read same-launch marks and emit one real launch per Perfetto trace."""
import argparse
import json
from statistics import median
from pathlib import Path


def spans(row, lane, wide):
    if len(row) != 16 or not 0 <= lane < 72:
        raise ValueError("Expected 16 columns × (24+48) lanes")
    if lane < 24:
        indices = [*range(8), 15]
        stages = ["init", "W1 first" if lane < 18 else "shared up",
                  "W1 rest" if wide or lane < 18 else "reserved after up", "setup",
                  "wait V8", "W2 first" if lane < 20 else ("shared down" if lane >= 22 else "reserved"),
                  "wait V9", "W2 rest and drain" if lane < 20 else "exit"]
    else:
        v = lane-24
        indices = list(range(11))
        stages = ["init", "wait FIX2", "wait all 6",
                  "pack first or skip" if v < 36 else ("shared activation" if v < 42 else "reserved"),
                  "join + publish 8", "setup", "wait FIX3", "wait all 7", "pack rest or skip", "join + publish 9"]
        if v >= 44:
            i = 11 if wide else 9
            indices[i:i] = [11, 12, 13, 14]
            # Narrow variant scales before publishing V9. Wide scales after it.
            scale = ["scale setup", "wait shared 12", "scale first", "wait shared 13", "scale rest"]
            if wide:
                stages.extend(scale)
            else:
                stages[8:9] = scale
        indices.append(15)
        if v < 44 or not wide:
            stages.append("exit")
    if set(indices) != {i for i, v in enumerate(row) if v is not None}:
        raise ValueError(("missing or stray mark", lane, row))
    if len(indices) != len(stages)+1 or any(type(row[i]) is not int or row[i] < 0 for i in indices):
        raise ValueError(("invalid marks", lane, row))
    out = {}
    for tag, a, b in zip(stages, indices[:-1], indices[1:], strict=True):
        if tag in out or row[a] > row[b]:
            raise ValueError(("non-monotonic", lane, row))
        out[tag] = row[a], row[b]
    return out


def read_frame(rows, wide):
    if len(rows) != 72 or min(row[0] for row in rows) != 0:
        raise ValueError("Expected 72 lanes and a relative origin")
    return [spans(row, lane, wide) for lane, row in enumerate(rows)]


def metrics(frame):
    def mid(lo, hi, tag):
        return median(t[tag][1]-t[tag][0] for t in frame[lo:hi])
    return [mid(0, 20, "wait V8"), mid(0, 20, "wait V9"),
            mid(24, 60, "wait FIX3"), mid(24, 60, "wait all 7"),
            mid(24, 60, "join + publish 9"), mid(68, 72, "wait shared 12"),
            mid(68, 72, "wait shared 13")]


def export(frame, rate):
    events = []
    for lane, spans_by_name in enumerate(frame):
        name = f"C{lane:02}" if lane < 24 else f"V{lane-24:02}"
        events.append(dict(ph="M", pid=1, tid=lane+1, name="thread_name", args=dict(name=name)))
        for tag, (start, end) in spans_by_name.items():
            cat = "wait" if tag.startswith(("wait", "join")) else "issue"
            events.append(dict(pid=1, tid=lane+1, name=tag, cat=cat, ph="X" if end > start else "i",
                               ts=start/rate, **({"dur": (end-start)/rate} if end > start else {"s": "t"}),
                               args=dict(start_tick=start, end_tick=end, approximate_ticks_per_us=rate)))
    return {"traceEvents": events, "displayTimeUnit": "ns"}


def review(d):
    rates = [ticks/us for ticks, us in d["calibration"] if us > 0 and ticks > 0]
    rate = median(rates)
    if len(rates) < 5 or sum(abs(t/rate-1) <= .02 for t in rates) < len(rates)*2/3:
        raise ValueError("Unstable event calibration")
    print("approximate ticks/us", round(rate, 3), "checks", d["checks"])
    print("n mode separate_us mix_us paired_wins | V8 V9 FIX3 all7 join9 shared12 shared13 (ticks)")
    for n, modes in d["ticks"].items():
        base = d["timings"][n]["-1"]
        for mode, frames in modes.items():
            times = d["timings"][n][mode]
            wins = sum(t < b for t, b in zip(times, base, strict=True))
            vals = [metrics(read_frame(rows, d["modes"][int(mode)][1])) for rows in frames]
            print(n, mode, round(median(base), 3), round(median(times), 3), wins, "|",
                  *map(median, zip(*vals, strict=True)))
    return rate


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--mode", type=int, default=4)
    parser.add_argument("--sample", type=int, default=0)
    a = parser.parse_args()
    d = json.loads(a.source.read_text())
    rate = review(d)
    if a.out:
        rows = d["ticks"][str(a.count)][str(a.mode)][a.sample]
        frame = read_frame(rows, d["modes"][a.mode][1])
        with a.out.open("x") as dest:
            json.dump(export(frame, rate), dest, allow_nan=False)
