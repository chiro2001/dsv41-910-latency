"""逐步核对独立事件测量的草稿入图等待和图内耗时。"""
from pathlib import Path
from statistics import mean, median

from verify import require, table

FIELDS = ("run length step t6_us lead_us t5_us interval_us t5_min_us t5_max_us max_lead_us "
          "t5_at_max_lead_us pair_range_us interval_range_us")
EVENTS = ("run length clock ranks steps total_us t6_us before_row_us row_us sampling_us "
          "before_draft_us before_t5_us t5_us draft_return_us before_next_us")


def summarize(rows, events):
    require([r["step"] for r in rows] == list(range(1, 12)), "步序")
    require(events["clock"] == 0 and events["steps"] == 11 and events["ranks"] == 8, "事件覆盖")
    for r in rows:
        require((r["run"], r["length"]) == (events["run"], events["length"]), "运行或长度")
        require(0 < r["t5_min_us"] <= r["t5_us"] <= r["t5_max_us"] < r["interval_us"], "T5 范围")
        require(r["t5_min_us"] <= r["t5_at_max_lead_us"] <= r["t5_max_us"], "入图等待配对")
        require(0 < r["lead_us"] <= r["max_lead_us"], "入图等待")
        joint = r["max_lead_us"] + r["t5_at_max_lead_us"]
        require(abs(joint-r["lead_us"]-r["t5_us"]) < r["pair_range_us"]+.00001, "阶段和的极差")
        require(0 <= r["interval_range_us"] < r["interval_us"], "整步极差")
    for col, name in (("interval", "total"), ("lead", "before_t5"), ("t5", "t5"), ("t6", "t6")):
        require(abs(mean(r[col+"_us"] for r in rows)-events[name+"_us"]) <= .00051, name)
    return tuple(round(f([r["t5_us"] for r in rows]), 3) for f in (mean, median, max))


def report(folder):
    rows = table(folder, "draft-arrival-2888.csv", FIELDS)
    require(len(rows) == 88, "草稿图逐步数据覆盖")
    for n in (2615, 2616, 2887, 2888):
        events = table(folder, f"events-{n}.csv", EVENTS)
        for length in (128, 2048):
            e, = [r for r in events if r["clock"] == 0 and r["length"] == length]
            batch = [r for r in rows if r["run"] == n and r["length"] == length]
            yield n, length, *summarize(batch, e)


if __name__ == "__main__":
    for line in report(Path(__file__).resolve().parent):
        print(*line)
