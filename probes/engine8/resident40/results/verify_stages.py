"""检查门控和专家分段时标汇总。只使用已聚合的数字列。"""
from pathlib import Path

from verify import require, table

PARTS = "entry_us projection_us index_us attention_us handoff_us gate_us join_us experts_us exit_us gap_us".split()


def check_stages(folder, run):
    prefix = "run probe build detailed length seed plain_us instrumented_us span_mean_us span_max_us "
    stages = table(folder, f"stages-{run}.csv", prefix+" ".join(PARTS))
    windows = table(folder, f"windows-{run}.csv",
                    "run probe build length seed issued_fraction head_start_us wait_1_us wait_2_us "
                    "wait_3_us w1_us cube_us vector_us experts_us")
    coverage = set()
    plain = {}
    groups = {}
    for s in stages:
        key = s["build"], s["length"], s["seed"]
        tag = s["probe"], s["length"], s["seed"]
        require(s["run"] == run and s["detailed"] in (0, 1), tag)
        require(all(value >= 0 for value in s.values()), tag)
        require(groups.setdefault(s["probe"], (key[0], s["detailed"])) == (key[0], s["detailed"]), tag)
        require(plain.setdefault(key, s["plain_us"]) == s["plain_us"], key)
        require(s["plain_us"] > 0 and s["instrumented_us"] > 0, tag)
        require(0 < s["span_mean_us"] <= s["span_max_us"], tag)
        require(abs(sum(s[p] for p in PARTS)-s["span_mean_us"]) < 0.000006, tag)
        require((key, s["detailed"]) not in coverage, tag)
        coverage.add((key, s["detailed"]))
    builds = {k[0] for k in plain}
    seeds = {k[2] for k in plain}
    require(builds and seeds and coverage == {
        ((b, length, seed), level) for b in builds for seed in seeds
        for length in (128, 2048) for level in (0, 1)
    }, "分段时标覆盖不全")
    seen = set()
    for w in windows:
        key = w["build"], w["length"], w["seed"]
        require(key not in seen and w["run"] == run, key)
        require(groups.get(w["probe"]) == (key[0], 1), key)
        require(all(value >= 0 for value in w.values()), key)
        require(w["issued_fraction"] <= 1, key)
        require(w["w1_us"] <= w["cube_us"] <= w["experts_us"], key)
        require(w["vector_us"] <= w["experts_us"], key)
        seen.add(key)
    require(seen == plain.keys(), "等待区间缺少对应帧")
    return len(stages), len(windows)


if __name__ == "__main__":
    print("分段和等待统计行数", check_stages(Path(__file__).resolve().parent, 1306))
