"""复核八路双路 W2 或四路 W1 加草稿准备的完整引擎记录。"""
import argparse
import json
from pathlib import Path

from pair_audit import audit, read_rows, require


def check_draft(detail, mode, canary):
    """首轮预检可有额外调用，正式请求必须逐步覆盖。"""
    hooks = detail["hooks"]
    z = hooks["neon117"]
    require("neon117_ga38" not in hooks and z["mode"] == mode, "图外全收集或模式不符")
    require(z["d6_preflight"] == 24 and z["in6_enabled"], "缺少预检或草稿准备")
    require(z["d6_active"] == ["mask", "repeat", "take", "anchor", "gather", "count"],
            "草稿操作集不符")
    require(z["d6_capture"] == dict(mask6=3, repeat6=3, mask5=1, repeat5=1, take5=1, anchor=1),
            "草稿捕图计数不符")
    n = sum((r["t"], r["k"], r["new"]) == (6, 5, 0) for r in detail["rows"])
    a = z["in6_calls"]
    m = a["prepared"]
    require(n == z["steady_rows"] > 0 and (m >= n if canary else m == n), "稳态调用不符")
    require(m == a["proposal"] == a["eligible"] and z["d6_live"] == dict(take6=m, gather=m, count=m),
            "准备覆盖不全")
    if mode == "on":
        require(z["audit"] == {} and a.get("checked", 0) == int(canary), "计时混入参考计算")
    else:
        require(a["checked"] == m and z["audit"] == dict(d6_diff=0, d6_calls=m*3, in6_diff=0, in6_calls=m),
                "草稿逐位核对失败或次数不符")
    return m


def check_peer(h, mode, dual):
    p = h["peer8"]
    require(p["groups"] == [7, 7] and p["merged"] == 120 and p["errors"] == p["diff"] == 0,
            "规约分组、覆盖或数值不符")
    require(p["calls"] == 0 if mode == "on" else p["calls"] > 0, "规约参考次数不符")
    require(h["pair109"].get("dual119") == (120 if dual else None), "W2 分列覆盖不符")
    require(("neon117" in h) != dual, "草稿路径不符")


def verify(root, reference, mode, variant):
    dual = variant == "w2"
    result = audit(root, reference, mode, True, 2 if dual else 4, not dual)
    rows = [json.loads((root / "canary.json").read_text())]
    rows += read_rows(root / "requests.jsonl") + read_rows(root / "prepare-events.jsonl")
    require(len(rows) == (13 if mode == "on" else 9), "请求数量不符")
    prepared = 0
    for i, row in enumerate(rows):
        counts = []
        for d in row["details"]:
            check_peer(d["hooks"], mode, dual)
            if not dual:
                counts.append(check_draft(d, mode, i == 0))
        require(len(set(counts)) <= 1, "草稿准备次数跨路不一致")
        prepared += sum(counts)
    if not dual:
        result["draft_prepared"] = prepared
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("mode", choices=("on", "check"))
    parser.add_argument("variant", choices=("w2", "draft"))
    args = parser.parse_args()
    print(json.dumps(verify(**vars(args))))
