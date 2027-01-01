"""Rebuild the two README assets from published steady-step results, offline."""
import argparse
import csv
from html import escape
from io import StringIO
import json
from pathlib import Path
from statistics import mean

from a3_single_die import summarize

ROOT = Path(__file__).resolve().parents[1]
ENGINE = Path("probes/engine8")
RESIDENT = ENGINE / "resident40/results"
LENGTHS = (128, 2048)
SINGLE = """
previous s5 guard w1_stagger attention_6v down_resident w2_packed
qa_joined qa_packed_joined prefetch_next wo_gate_next target_layout_next
draft_layout_next index_packed index_rank window_history window_retire
draft_pair token_query query_prefetch draft_prepare
""".split()

# These steps were published only in tables. Each pair is checked in its source.
TABLES = (
    ("ep_prefetch/README.md", [
        ("八路对照", "13.8271", "15.1505"),
        ("交错预取与共享分支", "13.0791", "14.3946"),
        ("稀疏注意力", "13.0465", "14.1779"),
    ]),
    ("ep_bitmap/README.md", [("专家位图", "12.7009", "13.9066")]),
    ("fast8/README.md", [
        ("图内规约", "11.5391", "12.7266"),
        ("W2 合并与索引", "11.3570", "12.1121"),
        ("合并发送等待", "10.9873", "11.7429"),
        ("索引投影", "10.7660", "11.2754"),
        ("按布局汇集", "10.6218", "11.1355"),
    ]),
    ("ep_pipeline/PREFIX.md", [("独立提前投影", "10.39737", "10.98230")]),
    ("ep_pipeline/PAIR.md", [
        ("两路协作 W1", "10.13194", "10.68041"),
        ("四路协作 W1", "9.91488", "10.49225"),
        ("加入 Wo_A", "9.75417", "10.36180"),
        ("草稿与采样准备", "9.59860", "10.20312"),
        ("末波分列", "9.52232", "10.09663"),
        ("输出规约", "9.37206", "9.92531"),
        ("跨层入口", "9.18810", "9.77321"),
        ("草稿投影分列", "9.09876", "9.68814"),
        ("草稿 KV 写入", "8.97514", "9.56352"),
        ("联合验收", "8.80780", "9.39340"),
        ("三层草稿注意力", "8.69333", "9.24477"),
    ]),
)


def jsonlines(path):
    return [json.loads(s) for s in (ROOT / path).read_text(encoding="utf-8").splitlines()]


def reported(path, label, short, long):
    rows = [s for s in (ROOT / path).read_text(encoding="utf-8").splitlines() if s.startswith("|")]
    if not any(short in r and (long in r or i+1 < len(rows) and long in rows[i+1])
               for i, r in enumerate(rows)):
        raise ValueError(f"Missing paired means for {label} in {path}")
    return label, float(short), float(long), path


def points():
    # Early one-shard intervals already exclude each request's first/last three steps.
    for key in ("eprej1", "epbrej1", "epaddrej1"):
        path = ENGINE / (key + ".jsonl")
        cfg, *data = jsonlines(path)
        if (cfg["logical"], cfg["physical"], cfg["synthetic"]) != (8, 1, None):
            raise ValueError(key)
        times = []
        for length, n in zip(LENGTHS, (253, 248)):
            requests = [v for v in data if v["kind"] == "timing" and v["prompt"] == length]
            samples = [t for v in requests for t in v["ms"][0]]
            if len(samples) != n or sorted(v["seed"] for v in requests) != [77, 78, 79]:
                raise ValueError((key, length))
            times.append(mean(samples))
        yield 1, key, *times, path
    yield 1, *reported(Path("docs/tail-910.md"), "tail-ep 20", "9.897", "10.968")
    path = Path("results/a3_single_die.jsonl")
    stats = list(summarize(jsonlines(path)))
    for key in SINGLE:
        # summarize provides a pooled estimate when the series spans devices.
        part = [v for v in stats if v[0] == key]
        pooled = [v for v in part if v[1] == "pool"] or part
        if sorted(v[2] for v in pooled) != list(LENGTHS):
            raise ValueError(key)
        yield 1, key, *(v[4] for v in sorted(pooled)), path

    for path, records in TABLES:
        for row in records:
            yield 8, *reported(ENGINE / path, *row)

    # Independent on runs. Where available, plot the published pooled result
    # once at the second run. Keep regressions, not a running maximum.
    path = RESIDENT / "decode.csv"
    with (ROOT / path).open(encoding="utf-8") as f:
        runs = list(csv.DictReader(f))
    for run in (1006, 1074, 1140, 1280, 1351, 1476, 1588, 1589, 1692, 1781, 1808, 1827, 1880, 1973, 2006, 2304, 2370, 2441, 2616, 2888):
        if run == 1476:
            yield 8, *reported(RESIDENT / "README.md", "R1475 + R1476", "7.29901", "7.69446")
            continue
        if run in (1589, 1692, 1781, 1808, 1827, 1880, 1973, 2006, 2304, 2370, 2441, 2616, 2888):
            src = RESIDENT / f"combined-{run}.csv"
            with (ROOT / src).open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            name = f"R{rows[0]['first']} + R{run}"
        else:
            src = path
            rows = [r for r in runs if int(r["run"]) == run]
            name = f"R{run}" if run != 1006 else "R1006（旧 POST）"
        if [int(r["length"]) for r in rows] != list(LENGTHS):
            raise ValueError(name)
        yield 8, name, *(float(r["mean_ms"]) for r in rows), src


def export(rows):
    buf = StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["iteration", "dies", "version", "L128_ms", "L2048_ms",
                     "L128_token_s", "L2048_token_s", "source"])
    for i, (dies, version, short, long, source) in enumerate(rows, 1):
        writer.writerow([i, dies, version, round(short, 8), round(long, 8),
                         f"{4661/short:.2f}", f"{4661/long:.2f}", source.as_posix()])
    return buf.getvalue()

def chart(rows):
    if [v[0] for v in rows] != [1]*25 + [8]*41:
        raise ValueError("Update milestone labels if the selected series changes")
    ink, grey, rule = "#132B41", "#506275", "#D4DEE6"
    single, multi = "#B54C0B", "#007070"
    left, right = 78, 1077
    def x(i):
        return left + (i - 1) * (right - left) / (len(rows) - 1)

    def y(value):
        return 505 - (value - 100) * 0.55

    cut = (x(25) + x(26))/2
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="590" '
        'viewBox="0 0 1200 590" role="img" aria-labelledby="title description">',
        f'<title id="title">{len(rows)} 个代表性版本的归一吞吐</title>',
        f'<desc id="description">前 25 个版本是单 DIE 裁剪引擎，后 {len(rows)-25} 个版本是八路完整引擎。'
        f'第 26 个版本切换测试条件。八路最后两次正式计时合并为 {4661/rows[-1][2]:.2f} 和 {4661/rows[-1][3]:.2f} token/s。</desc>',
        '<rect width="1200" height="590" rx="16" fill="#FFFFFF"/>',
        '<g font-family="Arial, PingFang SC, Microsoft YaHei, Noto Sans CJK SC, sans-serif">',
    ]

    def label(px, py, text, color=grey, size=18, anchor="start", weight=400):
        out.append(f'<text x="{px:g}" y="{py:g}" fill="{color}" font-size="{size}" '
                   f'text-anchor="{anchor}" font-weight="{weight}">{escape(str(text))}</text>')

    def line(a, b, c, d, color=rule, width=1, dash=""):
        style = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<path d="M{a:g} {b:g}L{c:g} {d:g}" stroke="{color}" '
                   f'stroke-width="{width}"{style}/>')

    def marker(px, py, color, short, r):
        if short:
            out.append(f'<circle cx="{px:g}" cy="{py:g}" r="{r}" fill="{color}"/>')
        else:
            out.append(f'<rect x="{px-r:g}" y="{py-r:g}" width="{2*r:g}" height="{2*r:g}" '
                       f'fill="white" stroke="{color}" stroke-width="2.1"/>')

    label(30, 42, "归一吞吐", ink, 25, weight=700)
    label(150, 42, "token/s", grey, 21)
    for xx, short, name in [(907, True, "L128"), (1037, False, "L2048")]:
        line(xx, 35, xx+40, 35, ink, 3)
        marker(xx+20, 35, ink, short, 5)
        label(xx+52, 42, name, ink, 19, weight=600)
    for a, b, hue, caption in [
        (left, cut-5, single, "单卡裁剪引擎  ·  1 DIE"),
        (cut+5, right, multi, "八路完整引擎  ·  8 DIE"),
    ]:
        line(a, 64, b, 64, hue, 3)
        label((a+b)/2, 96, caption, hue, 21, "middle", 700)
    for tick in range(100, 801, 100):
        line(left, y(tick), right, y(tick))
        label(left-14, y(tick)+6, tick, anchor="end")
    for tick in [1, *range(5, len(rows)-1, 5), len(rows)]:
        line(x(tick), 505, x(tick), 511, grey)
        label(x(tick), 534, tick, anchor="middle")
    label((left+right)/2, 571, "迭代序号（代表性实测版本）", ink, 20, "middle", 600)
    for col in (2, 3):
        offset = 7 if col == 2 else -7
        a, b = y(4661/rows[24][col]), y(4661/rows[25][col])
        out.append(f'<path d="M{x(25):g} {a:g} Q{cut+offset:g} {(a+b)/2:g} {x(26):g} {b:g}" '
                   'stroke="#98A7B5" stroke-width="1.6" stroke-dasharray="6 5" fill="none"/>')
    label(cut+24, 274, "切换测量范围", grey, 17)
    target = y(4661/6)
    line(x(26), target, right, target, "#788898", 2, "8 5")
    label(right, target+24, "6 ms 目标  ·  776.83", grey, 18, "end", 600)

    for start, end, hue in [(1, 25, single), (26, len(rows), multi)]:
        for short in (False, True):
            field = 2 if short else 3
            coords = [(x(i), y(4661 / rows[i-1][field])) for i in range(start, end+1)]
            pairs = " ".join(f"{a:.2f},{b:.2f}" for a, b in coords)
            out.append(f'<polyline points="{pairs}" fill="none" stroke="{hue}" '
                       'stroke-width="3" stroke-linejoin="round"/>')
            for i, (a, b) in enumerate(coords, start):
                marker(a, b, hue, short, 5 if i in (start, end) else 3.1)
            if end == len(rows):
                value = 4661 / rows[-1][field]
                label(right+16, y(value)+(2 if short else 13), f"{value:.2f}",
                      hue, 23, weight=700)

    for i, title, px, py, hue in [
        (1, "单卡起点", 128, 417, single),
        (25, "单卡收尾", 310, 251, single),
        (26, "切换至八路", 596, 417, multi),
        (47, "早期常驻版", 665, 184, multi),
    ]:
        a, b = (4661 / v for v in rows[i-1][2:4])
        label(px, py, title, hue, 19, weight=600)
        label(px, py+25, f"{a:.2f} / {b:.2f}", ink, 18)
        if i in (1, 26):
            line(x(i)+6, y(b)+7, px-9, py+6, hue, 1.4)
        elif i == 25:
            line(x(i)-4, y(b)+8, px+135, py+6, hue, 1.4)
        else:
            line(x(i)-8, y(a)-1, px+140, py+6, hue, 1.4)
    out.extend(["</g>", "</svg>"])
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare without writing")
    data = list(points())
    check = parser.parse_args().check
    for suffix, render in [("csv", export), ("svg", chart)]:
        path = ROOT / "results" / ("iteration-throughput." + suffix)
        expected = render(data)
        if check:
            if path.read_bytes() != expected.encode("utf-8"):
                raise SystemExit(f"Stale chart asset: {path.name}")
        else:
            path.write_bytes(expected.encode("utf-8"))
    print(f"{len(data)} milestones, {data[-1][1]}")
