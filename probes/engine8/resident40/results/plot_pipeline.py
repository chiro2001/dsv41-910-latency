"""按相对墙钟绘制 CPU 准备、排队与独占执行，保留实际间隙和阶段边界。"""
import argparse
from pathlib import Path
from xml.sax.saxutils import escape

from pipeline_cost import engine, read, timeline
from verify import require

INK = "#183546"
GRAY = "#4a6573"
TEAL = "#006e67"
BLUE = "#294e79"
GOLD = "#ae5910"
GRID = "#dae5ea"


def draw(folder):
    cold = read(folder, "engine-queue-1808.csv") + read(folder, "engine-queue-1827.csv")
    a = engine(cold)
    b = engine([row for row in cold if row["mode"] == "on"])
    first, next_group = [read(folder, f"pipeline-{n}.csv") for n in (1843, 1877)]
    one, two = map(timeline, (first, next_group))
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 690" role="img" '
           'aria-labelledby="title desc">',
           '<title id="title">搜索、快测和完整引擎的时间分配</title>',
           '<desc id="desc">两条实测时间线分别从零开始。CPU 可并行处理编译，'
           '设备任务互斥，快测可能因慢验等待。</desc>',
           '<rect width="1080" height="690" fill="#fff"/>',
           '<g font-family="Noto Sans CJK SC, Microsoft YaHei, sans-serif">']

    def label(x, y, s, size=16, color=INK, anchor="start", bold=False):
        wt = 700 if bold else 400
        out.append(f'<text x="{x:.2f}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'font-weight="{wt}" fill="{color}">{escape(str(s))}</text>')

    def bar(x, y, width, height, fill):
        require(width > 0, "非正时长")
        out.append(f'<rect x="{x:.2f}" y="{y}" width="{width:.3f}" height="{height}" fill="{fill}"/>')

    def x(t):
        return 146 + 1.38 * float(t)

    def scale(y, height):
        for t in range(0, 601, 100):
            bar(x(t), y, .9, height, GRID)
            label(x(t), y-7, f"{t} s", 13, GRAY, "middle")

    def span(r, y, height, color):
        lo, hi = map(x, [r["start_s"], r["end_s"]])
        bar(lo, y, hi-lo, height, color)
        return (lo+hi)/2

    def device(rows, y):
        label(36, y+25, "设备任务", 16, GRAY)
        for i, r in enumerate(v for v in rows if v["stage"] == "device"):
            name = "校验" if r["kind"] == "check" else "快测"
            color = BLUE if name == "校验" else (TEAL if i % 2 == 0 else "#235f62")
            mid = span(r, y, 39, color)
            label(mid, y+25, f'{name} R{r["run"]}', 16, "white", "middle", True)

    label(36, 44, "CPU 可以提前准备，八路设备按组交接", 27, bold=True)
    label(36, 76, "两段实测各从第一个设备任务开始计时。设备任务包含启动、运行、释放和现场复核。", 16, GRAY)
    label(36, 123, "01    引擎校验和候选准备并行", 20, bold=True)
    label(1040, 123, f'设备任务跨度 {one["device_span_s"]:.2f} 秒', 16, GRAY, "end")
    scale(164, 148)
    device(first, 164)
    label(36, 236, "CPU", 16, GRAY)
    label(36, 283, "就绪等待", 16, GRAY)
    for r in first:
        t = float(r["elapsed_s"])
        if r["stage"] == "compile_and_audit":
            span(r, 216, 26, GOLD)
            label(x(r["end_s"])+10, 236, f"编译与复核 {t:.2f} 秒", 15, GOLD)
        if r["stage"] == "replay_select_prepare":
            span(r, 216, 26, GOLD)
            label(x(r["start_s"])-10, 236, f"回放与选配 {t:.2f} 秒", 15, GOLD, "end")
        if r["stage"] == "ready_wait" and t >= 1:
            mid = span(r, 259, 32, "#e7edf2")
            label(mid, 281, f'R{r["run"]} 已就绪，等待 {t:.2f} 秒', 15, GRAY, "middle")
    label(36, 354, "02    常驻调度器依次处理五组快测", 20, bold=True)
    label(1040, 354, f'设备任务跨度 {two["device_span_s"]:.2f} 秒', 16, GRAY, "end")
    scale(395, 96)
    device(next_group, 395)
    label(36, 472, "CPU", 16, GRAY)
    r, = [v for v in next_group if v["stage"] == "replay_select_prepare"]
    span(r, 450, 29, GOLD)
    label(x(r["end_s"])+10, 472, f'回放与选配 {float(r["elapsed_s"]):.2f} 秒', 15, GOLD)
    label(146, 520, f'五组设备任务共 {two["device_busy_s"]:.2f} 秒，'
          f'组间空档合计 {two["between_tasks_s"]:.2f} 秒。两条时间线只画出已记录的主要 CPU 工作。', 15, GRAY)
    bar(36, 543, 1005, 1, GRID)
    label(36, 582, "03    完整引擎冷启动的时间分配", 20, bold=True)
    label(1040, 582, f'只看 {b["tasks"]} 次独立计时，加载占 {b["constructor_pct"]:.2f}%', 16, GRAY, "end")
    p = a["constructor_s"]/a["wall_s"]
    label(36, 622, f'{a["tasks"]} 次冷启动', 16, GRAY)
    for lo, hi, color, title in [(0, p, BLUE, f'模型加载与初始化 {a["constructor_pct"]:.2f}%'),
                                  (p, 1, TEAL, f'其余 {100-a["constructor_pct"]:.2f}%')]:
        bar(146+894*lo, 598, 894*(hi-lo), 38, color)
        label(146+447*(lo+hi), 623, title, 16, "white", "middle", True)
    label(146, 669, "冷启动统计取 R1753～R1827 的独立校验和计时。初始化在加载期间发生，只计一次。", 15, GRAY)
    return "\n".join(out + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent
    path = folder / "pipeline-1877.svg"
    text = draw(folder)
    if args.check:
        require(path.read_text(encoding="utf-8") == text, "图表与数据不一致")
    else:
        path.write_text(text, encoding="utf-8")
