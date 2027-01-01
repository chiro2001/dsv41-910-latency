"""核对 W2 行发布与 POST 的对应关系，以及按原始逐核时标做的条件估计。"""
from collections import Counter
from pathlib import Path
from statistics import mean

from gate_timing import FLAGS, records
from verify import require, table

FIELDS = ("samples post_last sender_us post_lag_us spare_lag_us next_entry_us left middle right "
          "gain25_us gain50_us gain100_us gain50_tail3_us gain50_tail4_us")
LAYERS = 37


def split(last, quota=1):
    """一项检查由接收块、来源、行内标记编号共同确定。"""
    require(type(quota) is int and 1 <= quota <= 5, "每个交集需读 1～5 个标记")
    data, auxiliary = [], []
    for block in range(18):
        row, part = divmod(block, 3)
        offset = (0, 1728, 3392)[part]
        for peer in range(8):
            # 一个来源单次发布整行的 640 列，五个标记均在数据之后发布。
            items = [(block, peer, 5 * row + j) for j in range(5)
                     if offset - 128 < 640 * peer + 128 * j < offset + 1728]
            data.extend(items[-quota:] if last else items[:quota])
            auxiliary.extend(items[:-quota] if last else items[quota:])
    return data, auxiliary


def check_assignment(data, auxiliary, quota=1):
    # 从每个块实际读到的列反求其标记集合，跨块的重复检查必须保留。
    expected = set()
    for block in range(18):
        row, part = divmod(block, 3)
        offset = min(1728 * part, 5120 - 1728)
        for column in range(offset, offset + 1728):
            peer, inside = divmod(column, 640)
            expected.add((block, peer, 5 * row + inside // 128))
    require(Counter(data + auxiliary) == Counter(expected), "检查项有缺失或重复")
    counts = Counter((b, p) for b, p, _ in expected)
    require(type(quota) is int and 1 <= quota <= 5, "分工参数越界")
    require(Counter((b, p) for b, p, _ in data) == {k: min(v, quota) for k, v in counts.items()},
            "搬运前的标记数不符合分工")
    require(len(data) == (60, 120, 168, 216, 252)[quota - 1], "分工数量")
    return max(Counter(block for block, _, _ in auxiliary).values(), default=0)


def check_timing(rows):
    indexed = records(rows, True)
    per_lane = max(check_assignment(*split(direction)) for direction in (False, True))
    for row in indexed.values():
        require(row["samples"] == 2 * 8 * LAYERS, "重复次数、路数或边界数量不符")
        require(row["post_last"] == 1, "有其他核最后完成")
        ratios = [row[k] for k in ("left", "middle", "right")]
        require(min(ratios) >= 0 and abs(sum(ratios) - 1) <= 2e-6, "最晚核占比")
        require(all(abs(x * row["samples"] - round(x * row["samples"])) <= 0.0003
                    for x in ratios), "占比与样本数不符")
        require(min(row[k] for k in ("post_lag_us", "spare_lag_us", "next_entry_us")) >= 0,
                "时标次序不符")
        gains = [row[f"gain{ns}_us"] for ns in (25, 50, 100)]
        require(0 <= gains[0] <= gains[1] <= gains[2], "估计不单调")
        for ns, gain in zip((25, 50, 100), gains):
            require(gain <= LAYERS * per_lane * ns / 1000 + 1e-6, "超出局部上界")
        require(row["gain50_tail4_us"] <= row["gain50_tail3_us"] <= gains[1],
                "延后辅助核反而变快")
    return indexed


def summary(folder):
    rows = check_timing(table(folder, "stripe-1893.csv", FLAGS + FIELDS))
    return {length: {k: round(mean(rows[1862, length, seed, 1][k] for seed in (77, 79)), 4)
                     for k in FIELDS.split()} for length in (128, 2048)}


if __name__ == "__main__":
    print(summary(Path(__file__).resolve().parent))
