"""交叉核对八路 W1 统一表的冷转换、预填充还原和引擎输出计数。"""
from pathlib import Path

from pipeline_cost import read
from verify import require, table

FIELDS = ("run build check ranks layers slots_per_rank verified_layers restores_per_rank "
          "conversion_peak_bytes conversion_max_s")


def verify_owner(rows, drafts, through):
    groups = ((2368, 2316), (2439, 2397), (2614, 2525), (2886, 2717))
    series = {start+i: (build, int(i == 0)) for start, build in groups for i in range(3)}
    require(through in series, "未知批次")
    runs = [n for n in series if n <= through]
    require([r["run"] for r in rows] == runs, "冷转换轮次")
    for r in rows:
        n = r["run"]
        build, flag = series[n]
        dims = tuple(r[k] for k in FIELDS.split()[1:8])
        require(dims == (build, flag, 8, 40, 120, 320, 1920), "覆盖或模式")
        require(r["conversion_peak_bytes"] == 566231552 and 0 < r["conversion_max_s"] < 900,
                "冷转换的空间和时长")
        paired = [d for d in drafts if int(d["run"]) == n]
        require(len(paired) == 1, "草稿输出记录缺失或重复")
        keys = "reference resident ranks records matched_outputs full prefill kv_only t5 fused_per_rank lanes"
        metrics = tuple(int(paired[0][k]) for k in keys.split())
        require(metrics == (flag, build, 8, 13, 37, 2320, 48, 12, 2368, 11840, 30), "草稿配对")
        require(r["restores_per_rank"] == r["layers"]*int(paired[0]["prefill"]), "预填充")
    return runs


def coverage(folder):
    rows = table(folder, "flat-owner.csv", FIELDS)
    return verify_owner(rows, read(folder, "draft-checks.csv"), rows[-1]["run"])


def report(folder):
    import latin_owner
    from audit_release import report as compare
    require(coverage(folder)[:3] == [2368, 2369, 2370], "完整验收轮次")
    return compare(folder, 2370, 2316, 2304, 2265, latin_owner.forecast)


def static_report(folder):
    import latin_w2
    from audit_release import report as compare
    require(coverage(folder)[3:6] == [2439, 2440, 2441], "静态 W2 的验收轮次")
    return compare(folder, 2441, 2397, 2370, 2316, latin_w2.forecast)


def ring_report(folder):
    import latin_ring
    from audit_release import report as compare
    require(coverage(folder)[6:9] == [2614, 2615, 2616], "W1 双片预取的验收轮次")
    return compare(folder, 2616, 2525, 2441, 2397, latin_ring.forecast)


def sender_report(folder):
    import latin_send
    from audit_release import report as compare
    require(coverage(folder)[9:12] == [2886, 2887, 2888], "发件核换位的验收轮次")
    return compare(folder, 2888, 2717, 2616, 2525, lambda f: latin_send.forecast(f, 2717))


if __name__ == "__main__":
    import json
    root = Path(__file__).resolve().parent
    summary = {"unified": report(root), "static": static_report(root), "ring": ring_report(root)}
    if coverage(root)[-1] == 2888:
        summary["sender"] = sender_report(root)
    print(json.dumps(summary, indent=2, allow_nan=False))
