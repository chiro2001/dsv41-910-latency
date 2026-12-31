"""生成离线快测比较页。只使用已发布的同帧统计，数据内嵌，不访问网络。"""
import argparse
import json
from pathlib import Path

from screen import screen
from compare import select


def write_view(folder, runs, base, out):
    frames = select(folder, runs)
    seeds = sorted({k[1] for k in frames})
    items = screen(frames, base, seeds)
    for item in items:
        b = item["build"]
        item["pairs"] = [
            [r, s, 0 if m == "steady" else 1, length,
             *(round(x-y, 4) for x, y in zip(row[base], row[b]))]
            for (r, s, m, length), row in sorted(frames.items()) if b in row
        ]
    data = json.dumps(dict(base=base, runs=sorted(set(runs)), seeds=seeds, items=items),
                      allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    template = (folder / "search.html.in").read_text(encoding="utf-8")
    with out.open("x", encoding="utf-8") as fp:
        fp.write(template.replace("__DATA__", data))
    return len(items)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=int, nargs="+")
    p.add_argument("--base", type=int, required=True)
    p.add_argument("--out", type=Path, required=True, help="新的 HTML 文件")
    a = p.parse_args()
    print("已生成，候选数", write_view(Path(__file__).resolve().parent, a.runs, a.base, a.out))
