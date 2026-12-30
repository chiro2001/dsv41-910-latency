"""在独立目录生成短图入口、独立投影和对应的八路审计。"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def once(source, before, after):
    if source.count(before) != 1:
        raise ValueError("无法唯一定位待替换的代码")
    return source.replace(before, after)


def stage(dest):
    names = ("attention.py", "pipeline.py")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for name in names:
            (work / name).write_bytes((HERE.parent / "fast8" / name).read_bytes())
        subprocess.run(["git", "apply", "--whitespace=error", str(HERE / "prefix_lane.patch")],
                       cwd=work, check=True)
        for name in names:
            compile((work / name).read_text(), name, "exec")
        dest.mkdir(parents=True, exist_ok=False)
        for name in names:
            (dest / name).write_bytes((work / name).read_bytes())


def checker():
    # 保留部署审计中的字段及数值约束。适配分组、短图与移入下一层的规约计数。
    import sys
    import inspect
    sys.path.insert(0, str(ROOT / "deploy" / "ascend"))
    try:
        import report
    finally:
        sys.path.pop(0)
    src = inspect.getsource(report.check_fast8)
    src = once(src, "[7,4]", "[7,7]")
    src = once(src, "== 30 * steps", "== expected_joins(hooks, steps)")
    src = once(src, "peer['calls'] - 81 * steps",
               "peer['calls'] + moved_sums(hooks, steps) - 81 * steps")
    scope = dict(vars(report), expected_joins=expected_joins, moved_sums=moved_sums)
    exec(src, scope)
    return scope["check_fast8"]


def expected_joins(hooks, steps):
    pages = hooks["ix95"]["pages"]
    indexed, rem = divmod(pages, 5)
    if type(pages) is not int or rem or not 0 <= indexed <= steps:
        raise ValueError("索引页数与步数不符")
    return 30 * steps + 4 * (steps - indexed)


def moved_sums(hooks, steps):
    """仅在检查模式下调用。单独核对合并到下一层入口的逐位比较次数。"""
    if "next223" not in hooks:
        return 0
    n = expected_joins(hooks, steps)
    if hooks["next223"] != dict(captured=94, count=n, diff=0, calls=n):
        raise ValueError("跨层规约的参考计数或结果错误")
    return n


def audit(root, mode, lane):
    check = checker()
    rows = [json.loads((root / "canary.json").read_text())]
    for name in ("requests.jsonl", "prepare-events.jsonl"):
        with (root / name).open() as f:
            rows.extend(map(json.loads, f))
    if len(rows) != {"check": 9, "on": 13}[mode]:
        raise ValueError("请求或诊断回放缺失")
    for row in rows:
        check(row, mode, "pipeline")
        for item in row["details"]:
            hooks = item["hooks"]
            if (hooks["prefix_join"] != dict(always=30, short_only=4)
                    or hooks["ix_lane"] != dict(placement=lane, extra=5)
                    or hooks["ix95"]["used"] != {"1": 2, "2": 8, "3": 3}
                    or hooks["bitmap910"]["w1_grid"] != 24
                    or hooks["paged910"]["reused"] != 30 or hooks["paged910"]["gathers"] != 8
                    or "fixed_routes" in hooks or "wkv_side" in hooks):
                raise ValueError("实验配置或覆盖不符")
            if mode == "check":
                if (hooks["ix1"]["audit"]["scale_page"] != 0
                        or (row["prompt"] == 2048 and not hooks["ix95"]["pages"])):
                    raise ValueError("长图索引或逐页缩放校验失败")
    return len(rows) * 8


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("stage").add_argument("dest", type=Path)
    a = sub.add_parser("audit")
    a.add_argument("root", type=Path)
    a.add_argument("mode", choices=("on", "check"))
    a.add_argument("--lane", choices=("dedicated", "shared"), default="dedicated")
    args = p.parse_args()
    if args.action == "stage":
        stage(args.dest)
    else:
        print("通过的 rank 记录数", audit(args.root, args.mode, args.lane))
