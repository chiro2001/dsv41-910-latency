"""R2367 用相同输入检验冷转换何时可安全读回，不涉及解码计时。"""
from itertools import product
from pathlib import Path

from verify import require, table

FIELDS = ("run rank side pair fenced framework_waits immediate_exact "
          "after_wait_exact independent_exact")


def review(records):
    keys = set(product(range(8), range(2), range(2)))
    direct_errors = {}
    for r in records:
        key = r["rank"], r["pair"], r["fenced"]
        require(key in keys and key == tuple(map(int, key)), "重复或越界")
        keys.remove(key)
        rank, pair, fenced = map(int, key)
        require(r["run"] == 2367 and r["side"] == rank % 4 and
                r["framework_waits"] == 8*fenced, "运行配置")
        require(r["after_wait_exact"] == r["independent_exact"] == 1, "等待后仍存在差异")
        require(r["immediate_exact"] in (0, 1) and r["immediate_exact"] >= fenced, "转换读回失败")
        if not r["immediate_exact"]:
            direct_errors[rank, pair] = 1
    require(not keys, "缺少配对")
    return sorted(direct_errors)


if __name__ == "__main__":
    print(review(table(Path(__file__).resolve().parent, "cold-2367.csv", FIELDS)))
