"""验证 W2 两个 320 列任务对 640 列发件人的可见范围，估算最迟发件核的窗口。"""
from pathlib import Path
from statistics import mean

from verify import table, require

FIELDS = "run seed length first_sender waves fix_delay_us slack_us capped_us last_sender_us"


def owners(hits, rotation, waves):
    require(sum(hits) == 36 and all(1 <= h <= 6 for h in hits), "每专家命中范围")
    require(0 <= rotation < len(hits) and waves in (1, 2), "轮转和阈值")
    offset = sum(hits[:rotation])
    parts = hits[rotation:] + hits[:rotation]
    # 每个 Cube 独立跳过其余任务，两个相邻任务分别产生该专家的左右半行。
    cols = [set() for _ in range(36)]
    for core in range(24):
        cursor = core
        row = offset
        tasks = 0
        for h in parts:
            require(row+h <= 36, "专家跨越物理末行")
            if cursor < 2:
                if tasks < waves:
                    for p in range(row, row+h):
                        require(cursor not in cols[p], "两次发布同一半行")
                        cols[p].add(cursor)
                tasks += 1
                cursor += 22
            else:
                cursor -= 2
            row = (row+h) % 36
        require(tasks == (2*len(parts)+23-core)//24, "分工不完整")
    cut = {(offset+j) % 36 for j in range(12*waves)}
    require(all(cols[i] == {0, 1} for i in cut), "半行未就绪")
    return cut


def senders(first):
    require(first in (36, 42), "发件核起点")
    shift = first-18
    for i in range(48):
        if i < 36 and i % 2 == 0:
            continue
        j = i//2 if i < 36 else i-18
        job = j+shift if j < 6 else j-shift if shift <= j < shift+6 else j
        yield i, job


def windows(root):
    rows = table(root, "w2-window-2475.csv", FIELDS)
    keys = {(n, k, l, first, w, d) for n, k in enumerate((79, 77, 78, 80), 2472)
            for l in (128, 2048) for first in (36, 42) for w in (1, 2) for d in range(4)}
    require(len(rows) == len(keys) and {tuple(r[k] for k in FIELDS.split()[:6])
                                        for r in rows} == keys, "诊断组合缺失")
    for r in rows:
        require(0 <= r['capped_us'] <= min(r['slack_us'], 37*r['waves']/2), "窗口容量")
        require(0 <= r['last_sender_us'] <= 37*1.5, "最后发件人窗口")
    for first in (42, 36):
        for w in (1, 2):
            for l in (128, 2048):
                s = [r for r in rows if (r["first_sender"], r["waves"], r["length"]) == (first, w, l)]
                yield first, w, l, *(round(mean(r['last_sender_us'] for r in s
                                                 if r['fix_delay_us'] == d), 3) for d in range(4))


if __name__ == "__main__":
    for point in windows(Path(__file__).resolve().parent):
        print(*point)
