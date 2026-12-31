"""复核冷启动、常驻筛查与独占调度的墙钟。子阶段不重复求和。"""
import csv
import json
from math import isfinite
from pathlib import Path

from verify import require


def read(folder, name):
    with (folder / name).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    require(bool(rows), name)
    return rows


def seconds(row, k):
    v = float(row[k])
    require(isfinite(v) and v > 0, k)
    return v


def engine(rows):
    total = loaded = inner = 0
    seen = set()
    for r in rows:
        task = seconds(r, "device_task_s")
        init = seconds(r, "init_inside_constructor_s")
        llm = seconds(r, "llm_constructor_s")
        require(r["mode"] in ("check", "on") and r["run"] not in seen, "模式或重复运行")
        require(init <= llm < task and abs(task - llm - seconds(r, "other_s")) < 2e-6,
                "构造函数范围或任务时长不闭合")
        seen.add(r["run"])
        total += task
        loaded += llm
        inner += init
    require(len(seen) > 0, "缺少引擎审计")
    return dict(tasks=len(seen), wall_s=round(total, 3), constructor_s=round(loaded, 3),
                constructor_pct=round(100*loaded/total, 2), nested_init_s=round(inner, 3))


def timeline(rows):
    device = []
    cpu = []
    wait = 0
    for r in rows:
        a, b = float(r["start_s"]), float(r["end_s"])
        duration = seconds(r, "elapsed_s")
        require(isfinite(a) and isfinite(b) and abs(b-a-duration) < 2e-6, "阶段起止不闭合")
        if r["stage"] == "device":
            require(r["kind"] in ("check", "on", "quick"), "设备任务类别")
            device.append((a, b, r["kind"]))
        elif r["kind"] == "cpu":
            cpu.append((a, b))
        elif r["stage"] == "ready_wait" and r["kind"] == "quick":
            wait += duration
    for items in (device, cpu):
        items.sort()
        require(all(x[1] <= y[0] for x, y in zip(items, items[1:])), "同类任务时段交叠")
    require(device and cpu, "缺少设备或 CPU 时段")
    busy = sum(b-a for a, b, _ in device)
    work = sum(b-a for a, b in cpu)
    overlap = sum(max(0, min(b, d) - max(a, c)) for a, b in cpu for c, d, _ in device)
    span = device[-1][1] - device[0][0]
    return dict(device_span_s=round(span, 3), device_busy_s=round(busy, 3),
                between_tasks_s=round(span-busy, 3), cpu_s=round(work, 3),
                cpu_overlapped_s=round(overlap, 3), quick_ready_wait_s=round(wait, 3))


def repeated(cold, warm):
    require((int(warm["launches"]), int(warm["rounds"])) == (1, 2), "需要同进程的双轮")
    pair = [r for r in cold if r["build"] == warm["build"] and r["mode"] == "on"]
    require(len(pair) == 2, "需要同构建的两个独立计时")
    engine(pair)
    hot = seconds(warm, "launch_to_exit_s")
    body = sum(seconds(warm, k) for k in ("loaded_s", "first_s", "second_s"))
    require(body <= hot, "筛查窗口不完整")
    # 仅替换第二次构造。保留其余启动、请求、审计和退出耗时。
    both = sum(seconds(r, "device_task_s") for r in pair)
    second = seconds(max(pair, key=lambda r: int(r["run"])), "llm_constructor_s")
    return dict(cold_pair_task_s=round(both, 3), second_constructor_s=round(second, 3),
                if_only_second_load_removed_s=round(both-second, 3),
                same_process_launch_to_exit_s=round(hot, 3),
                same_process_second_round_s=round(seconds(warm, "second_s"), 3))


def report(folder):
    prior = read(folder, "engine-queue-1808.csv")
    recent = read(folder, "engine-queue-1827.csv")
    rows = prior + recent
    warm, = read(folder, "warm-cost-1754.csv")
    return dict(prior=engine(prior), recent=engine(recent), all_cold=engine(rows),
                on=engine([r for r in rows if r["mode"] == "on"]),
                reuse=repeated(rows, warm),
                pipeline=timeline(read(folder, "pipeline-1843.csv")))


if __name__ == "__main__":
    print(json.dumps(report(Path(__file__).resolve().parent), indent=2, allow_nan=False))
