"""用原调度的逐任务等待与执行时标，估计 W2 重新分工的影响。"""
from verify import require


def build(source, clocks):
    require(len(source) == len(clocks) == 24, "矩阵核数")
    confirm = {}
    samples = {}
    for jobs, row in zip(source, clocks, strict=True):
        require(len(row) == 9 and 1 <= len(jobs) <= 3, "时标槽")
        end = row[-2]
        require(0 < row[0] <= row[1] <= end <= row[-1], "阶段边界")
        for j, task in enumerate(jobs):
            begin, done = row[1+2*j:3+2*j]
            close = end if j+1 == len(jobs) else row[3+2*j]
            require(begin <= done <= close and task not in samples, "任务顺序")
            samples[task] = begin, done, close
            confirm[task[:-1]] = min(confirm.get(task[:-1], done), done)
    return {t: (confirm[t[:-1]], b-max(a, confirm[t[:-1]]), c-b)
            for t, (a, b, c) in samples.items()}


def finish(work, clocks, steps, save=0):
    require(0 <= save <= 1 and len(work) == len(clocks) == 24, "节省假设")
    ends = []
    seen = set()
    for jobs, row in zip(work, clocks, strict=True):
        t = max(row[0], row[1]-save)
        for task in jobs:
            require(task not in seen and task in steps, "任务身份")
            seen.add(task)
            trigger, residual, cost = steps[task]
            t = max(t, trigger) + residual + cost
        ends.append(t+row[-1]-row[-2])
    require(seen == steps.keys(), "缺失任务")
    return max(ends)
