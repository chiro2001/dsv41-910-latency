"""Read completed bench_asc.py and CPU debugger summaries into one small JSON."""
import argparse
import json
from pathlib import Path


def collect(log):
    records, cfg = [], None
    finished = False
    for line in Path(log).read_text().splitlines():
        finished |= line == "DONE"
        if not line.startswith("{"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("stage") == "config":
            cfg = row
        elif row.get("stage") in ("stream", "A", "B", "AB"):
            assert row["neq"] == 0 and row["status"] == "ok"
            if row["stage"] != "stream":
                assert len(row["samples"]) == len(row["reference_samples"]) == cfg["rounds"]
            records.append(row)
    assert cfg and records and finished, log
    return dict(settings=cfg, records=records)


def cpu(log):
    records = []
    for line in Path(log).read_text().splitlines():
        if not line.startswith("CPUDEBUG "):
            continue
        label, spec, rows, _, diff, _, total = line.split()
        assert int(diff) == 0 and int(total) == int(rows) * 4096
        records.append(dict(spec=spec, rows=int(rows), neq=int(diff), total=int(total)))
    assert records, log
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+")
    a = p.parse_args()
    d = dict(cpu_debug=[r for f in ("sim_256x4", "sim_128x8", "sim_256x4x0x1")
                        for r in cpu(f"tmp/{f}.log")],
             single_die={name: collect(name + ".log") for name in a.names})
    print(json.dumps(d, ensure_ascii=False, indent=2))
