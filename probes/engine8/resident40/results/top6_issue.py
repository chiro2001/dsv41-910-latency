"""Top6 排序之后，检查标量读取和两个独立输出之间的依赖。"""
from graphlib import TopologicalSorter

from verify import require


def plan(build, *, omit=None):
    require(2697 <= build < 2709, "Top6 构建")
    timing = (build-2697) % 3
    early = (build-2697) % 6 >= 3
    # 每条管线保留原指令次序，跨管线仅使用显式依赖。
    g = {"index": (), "weight": ("index",), "sum": ("weight",)}
    ready = "index" if timing == 1 else "sum"
    g["mask"] = () if omit == "index" else (ready,)
    g["den"] = () if omit == "sum" else ("sum",)
    if timing == 2:
        g["mask"] += ("den",)
    else:
        g["den"] += ("mask",)
    g["norm"] = ("sum", "den")
    g["store_mask"] = ("mask",)
    g["store_score"] = () if omit == "score" else ("norm",)
    g["store_ids"] = ("index",) if early else g["store_score"]
    if early:
        g["store_mask"] += ("store_ids",)
    else:
        g["store_ids"] += ("store_mask",)
    g["store_score"] += ("store_mask", "store_ids")
    g["join"] = ("store_score",)
    prior = {}
    for item in TopologicalSorter(g).static_order():
        prior[item] = set(g[item])
        for p in g[item]:
            prior[item].update(prior[p])
    require("index" in prior["mask"] and "sum" in prior["den"], "标量提前消费")
    require("norm" in prior["store_score"] and "index" in prior["store_ids"], "提前写回")
    require({"store_ids", "store_mask", "store_score"} <= prior["join"], "会合缺少生产者")
    return prior
