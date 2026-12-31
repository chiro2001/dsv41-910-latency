"""生成自包含的合成回放 HTML，写入标准输出。"""
from html import escape

from interleave import RankLog, score, williams
from pipeline import Task, critical_path, replay


NAMES = ("对照", "预取", "预取并缩短 W1")


def simulate(length, seed, variant):
    """人为指定时长，仅演示就绪关系、跨路等待和评分。"""
    def cost(task):
        layer, rank, stage = task
        if stage == "注意力":
            return 8 + length / 256
        if stage in ("W1", "W2"):
            load = (seed + rank * 5 + layer) % 7
            return 9 + load - (2 if variant == 2 and stage == "W1" else 0)
        if stage == "出口":
            return 6 if layer in (0, 13, 39) else 1
        return 5 if stage == "读权重" else 2

    return replay(cost, prefetch=variant > 0)


def synthetic_frame(length, seed):
    plan = williams(NAMES)
    schedules = {name: simulate(length, seed, i) for i, name in enumerate(NAMES)}
    rows = []
    for rank in range(8):
        events = []
        for call in plan:
            us = None
            if call.mode != "warmup":
                us = schedules[call.name][Task(39, rank, "出口")].end
                # 合成顺序偏差和前驱效应。
                us += (seed + 2 * rank + len(events)) % 13
                if events[-1][0].name != call.name:
                    us += 3 + NAMES.index(call.name) * (length // 512 + 1)
            events.append((call, us))
        verified = ((b"route", bytes([rank])),) * len(NAMES)
        rows.append(RankLog(rank, (length, seed, 0), f"{length}/{seed}".encode(),
                            b"route", verified, verified, tuple(events)))
    return rows


def chart(spans, layer, path):
    rows = [[task for task in spans if task.layer == layer and task.rank == rank]
            for rank in range(8)]
    start = min(spans[t].start for row in rows for t in row)
    end = max(spans[t].end for row in rows for t in row)
    scale = 900 / (end - start)
    opened = " open" if layer == 2 else ""
    yield f"<details{opened}><summary>第 {layer} 层 · {start:g}–{end:g} µs</summary>"
    yield '<svg viewBox="0 0 980 280" role="img" aria-label="按路展开的任务时间线">'
    for rank, row in enumerate(rows):
        top = 34 * rank + 5
        yield f'<text x="5" y="{top+20}">路 {rank}</text>'
        # 两条泳道分开展示可并行的任务。
        for task in row:
            span = spans[task]
            x = 70 + (span.start - start) * scale
            w = (span.end - span.start) * scale
            y = top + 14 * (task.stage in ("读权重", "归一量化", "KV写回", "准备"))
            color = "#b74625" if task in path else "#107772"
            label = escape(f"{task.stage} · {span.start:g}–{span.end:g} µs")
            yield (f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="13" '
                   f'fill="{color}" stroke="white"><title>{label}</title></rect>')
    yield "</svg></details>"


def report():
    data = score(NAMES, [synthetic_frame(length, seed)
                         for length in (128, 2048) for seed in (1, 2)])
    yield """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>八路调度回放 · 合成示例</title>
<style>
body{font:16px/1.6 system-ui;margin:2rem auto;max-width:62rem;padding:0 1rem;color:#163944}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td,th{padding:.4rem;text-align:right;border-bottom:1px solid #c4d9d9}
th:first-child,td:first-child{text-align:left}summary{cursor:pointer;padding:.4rem}
details[open]{background:#f3f8f8}svg{width:100%}
</style><h1>八路调度回放 · 合成示例</h1>
<p>全部数值来自人为设置的时长和扰动。每轮取八路最大耗时，对照减候选，正值表示省时。
表内单位为 µs，P95 差按帧平均。</p>
<table><thead><tr><th>候选</th><th>长度</th><th>前驱模式</th><th>种子等权</th>
<th>正反配对中位数</th><th>P95 差</th></tr></thead><tbody>"""
    for (name, length, mode), row in sorted(data.items()):
        label = "混排" if mode == "mixed" else "连续"
        yield (f"<tr><td>{escape(name)}</td><td>{length}</td><td>{label}</td>"
               f"<td>{row['seed_equal_weight_us']:.2f}</td><td>{row['median_pair_us']:.2f}</td>"
               f"<td>{row['p95_gain_by_frame_us']:.2f}</td></tr>")
    yield """</tbody></table><h2>预取方案 · 长度 2048 · 种子 1</h2>
<p>展开各层，悬停查看任务和起止时间。每层独立缩放，橙色为一条全图关键路径。
每路下排为读权重、归一量化、KV 写回和发送准备。普通层读权重可早于上一层出口。</p>"""
    spans = simulate(2048, 1, 1)
    path = set(critical_path(spans))
    for layer in range(40):
        yield from chart(spans, layer, path)
    yield "</html>"


if __name__ == "__main__":
    print("\n".join(report()))
