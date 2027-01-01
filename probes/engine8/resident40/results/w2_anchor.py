"""在排序后的 36 行上直接分工。每个矩阵核只检查三个位置。"""
from itertools import product
from statistics import mean
from verify import require
from w2_jump import layout

PLACES = ("compact", "first", "last")
FIELDS = ("seed length start_order place layers unique_mean tags_per_core idle_fraction "
          "three_fraction peak_tasks peak_rows shifted_fraction")


def plan(route, place, fixed=False):
    lo, hi, side, index = layout(route)
    require(place in PLACES, "代表行")
    start = side if not fixed and len(lo) > len(hi) and side < 36 else 0
    tags = [(e, n) for e, n in index.values() for _ in range(n)]
    work = [[] for _ in range(24)]
    lookups = 0
    for core, tasks in enumerate(work):
        if place == "compact":
            row, left, cursor = start, 36, core
            while left:
                e, hits = tags[row]
                lookups += 1
                if cursor < 2:
                    tasks.append((e, row, hits, cursor*320))
                    cursor += 24
                row = (row+hits) % 36
                left -= hits
                cursor -= 2
        else:
            delta = -1 if place == "first" else 1
            for slot in range(core, 72, 24):
                pos = (start+slot//2) % 36
                e, hits = tags[pos]
                lookups += 1
                peer = pos + delta
                if hits > 1 and 0 <= peer < 36:
                    lookups += 1
                    if tags[peer] == tags[pos]:
                        continue
                row = pos if delta < 0 else pos+1-hits
                tasks.append((e, row, hits, slot%2*320))
    expected = sorted((e, r, hits, col) for r, (e, hits) in index.items() for col in (0, 320))
    require(sorted(job for jobs in work for job in jobs) == expected, "漏算或重复")
    require(max(map(len, work)) <= 3, "任务上限")
    return work, lookups


def summarize(routes):
    require(len(routes) == 40, "层数")
    for fixed, place in product((False, True), PLACES):
        results = [plan(r, place, fixed) for r in routes]
        tasks = [jobs for work, _ in results for jobs in work]
        shifted = total = 0
        for r, (work, _) in zip(routes, results, strict=True):
            base, _ = plan(r, "compact")
            for i, jobs in enumerate(work):
                total += len(jobs)
                shifted += sum(job not in base[i] for job in jobs)
        yield (int(fixed), PLACES.index(place), len(routes), total/(2*len(routes)),
               sum(n for _, n in results)/len(tasks), mean(not q for q in tasks),
               mean(len(q) == 3 for q in tasks), max(map(len, tasks)),
               max(sum(x[2] for x in q) for q in tasks), shifted/total)
