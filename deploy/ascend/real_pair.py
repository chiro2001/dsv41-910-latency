"""对照同轮 A3 真权重请求。仅输出数值，不替代引擎审计或任务评分。"""
import json
from pathlib import Path
import sys

from real_scenes import ACCEPTED, DRAFTS, PROPOSED, summarize
from weights import require

PROFILES = ("native-ep", "fast-qb-wo-ep")


def pair(root):
    plan = json.loads((root / "plan.json").read_text())
    require(plan["weights"] == "real" and plan["soc"] == "a3" and plan["draft"] == "graph"
            and plan["real_scenes"] and sorted(plan["profiles"]) == sorted(PROFILES)
            and len(set(plan["devices"])) == 8, "需要 A3 八路真权重场景对照")
    expected = {(n, plan["seed"] + i) for n in plan["lengths"] for i in range(plan["repeat"])}
    require(expected and len(expected) == len(plan["lengths"])*plan["repeat"], "长度或重复数异常")
    results = {}
    keys = []
    for profile in PROFILES:
        folder = root / profile
        saved = json.loads((folder / "real-scenes.json").read_text())
        require(saved["context"] == plan["context"], "上下文配置不一致")
        seen = {}
        groups = {n: [] for n in plan["lengths"]}
        for line in (folder / "requests.jsonl").read_text().splitlines():
            r = json.loads(line)
            key = r["prompt"], r["seed"]
            require(key in expected and key not in seen and r["tokens"] == plan["tokens"]
                    and r["temperature"] == plan["temperature"], "请求参数不一致或重复")
            counts = tuple(r["counters"][k] for k in (DRAFTS, PROPOSED, ACCEPTED))
            require(counts[0] > 0 and r["prompt_sha256"] and r["output_sha256"], "缺少投机计数或摘要")
            seen[key] = r["prompt_sha256"], r["output_sha256"], counts
            groups[r["prompt"]].append(r)
        require(set(seen) == expected, "缺少请求")
        keys.append(seen)
        for n, rows in groups.items():
            stats = summarize(rows, profile, fixed=True)
            require(stats == saved["fixed"][str(n)], "场景汇总与逐请求复算不一致")
            results.setdefault(n, {})[profile] = stats
    a, b = keys
    for n, result in results.items():
        selected = [k for k in a if k[0] == n]
        require(all(a[k][0] == b[k][0] for k in selected), "输入摘要不一致")
        result["paired"] = dict(total=len(selected),
                                output=sum(a[k][1] == b[k][1] for k in selected),
                                counters=sum(a[k][2] == b[k][2] for k in selected),
                                both=sum(a[k] == b[k] for k in selected))
    return results


if __name__ == "__main__":
    print(json.dumps(pair(Path(sys.argv[1])), allow_nan=False, indent=2))
