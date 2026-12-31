"""复核八路双路 W2 或四路 W1 加草稿准备的完整引擎记录。"""
import argparse
import json
from pathlib import Path

from pair_audit import audit, read_rows, require
from prefix_lane import expected_joins


def check_draft(detail, mode, canary, logits6=False):
    """首轮预检可有额外调用，正式请求必须逐步覆盖。"""
    hooks = detail["hooks"]
    z = hooks["neon117"]
    require(("neon117_ga38" in hooks) == logits6 and z["mode"] == mode, "图外全收集或模式不符")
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
    if logits6:
        proof = hooks["neon117_ga38"]
        ref = {} if mode == "on" else dict(diff=0, calls=m)
        require(proof == dict(enabled=True, calls=m, errors=0, audit=ref),
                "图外全收集未逐步覆盖或结果不符")
    if mode == "on":
        require(z["audit"] == {} and a.get("checked", 0) == int(canary), "计时混入参考计算")
    else:
        require(a["checked"] == m and z["audit"] == dict(d6_diff=0, d6_calls=m*3, in6_diff=0, in6_calls=m),
                "草稿逐位核对失败或次数不符")
    return m


def check_hc(hooks, mode):
    z = hooks["hcpre123"]
    require(z["mode"] == "on" and z["swa"] and z["l14"] and z["c2_fp32"], "入口融合配置不符")
    require(sorted(z["preflight_layers"]) == [0, 1, 14] and z["extra_weight_bytes"] == 33914880,
            "入口预检或额外权重不符")
    require(z["swa_captures"] == {"0": 3, "1": 3} and z["l14_captures"] == {"14": 3},
            "入口捕获覆盖不全")
    if mode == "on":
        require(z["audit"] == {}, "入口混入参考计算")
    else:
        n, rem = divmod(hooks["gate8"]["audit"]["calls"], 40)
        require(n > 0 and not rem, "门控调用次数不符")
        require(z["audit"] == dict(post=0, comb=0, pre=0, y=0, y_fp32=0, ab=0,
                                   q=0, kv=0, attention=0, swa_calls=2*n, l14_calls=n),
                "入口逐位核对失败或调用次数不符")


def check_peer(h, mode, dual, twin12=False):
    p = h["peer8"]
    require(p["groups"] == [7, 7] and p["merged"] == 120 and p["errors"] == p["diff"] == 0,
            "规约分组、覆盖或数值不符")
    require(p["calls"] == 0 if mode == "on" else p["calls"] > 0, "规约参考次数不符")
    require(not (dual and twin12), "W2 分列模式冲突")
    captures = 120 if dual else 36 if twin12 else None
    require(h["pair109"].get("dual119") == captures, "W2 分列覆盖不符")
    require(("neon117" in h) != dual, "草稿路径不符")


def path_config(variant):
    """完整路径由基础版本和实际启用的附加选项组成。"""
    base, *extra = variant.split("+")
    flags = set(extra)
    require(base in ("w2", "draft", "hc", "twin12", "logits6"), "未知路径")
    require(not extra or base == "hc", "新增算子只在三层入口融合对照上验证")
    require(len(flags) == len(extra) and flags <= {"reduce", "out", "down", "wkv1", "wkv2", "next", "markov", "sparse", "kv3", "select", "short", "tail16", "lm", "verify", "wogate", "lookup", "tile", "qli", "super5", "precast"},
            "未知或重复的附加算子")
    require("out" not in flags or "reduce" in flags, "直接写回需要融合规约")
    require(not {"wkv1", "wkv2"} <= flags, "不能同时使用两种列恢复路径")
    require(len(flags.intersection({"select", "short", "tail16"})) <= 1, "投影选择策略互斥")
    require("precast" not in flags or "wogate" in flags, "预转换需要门控融合")
    require("super5" not in flags or "kv3" in flags, "草稿三层融合需核验 KV 入口")
    require(not {"tile", "down"} <= flags, "W2 预排与原布局调度互斥")
    require(not {"out", "wogate"} <= flags, "直接写回与门控融合互斥")
    require("wogate" not in flags or "reduce" in flags, "门控融合需要发布规约")
    require("next" not in flags or flags.intersection({"out", "wogate"}), "跨层规约在直写路径上验证")
    require(not flags.intersection({"markov", "sparse"}) or "next" in flags,
            "草稿分列和稀疏投影仅在跨层入口上验证")
    require(not flags.intersection({"kv3", "select", "short", "tail16", "lm", "verify", "wogate", "lookup", "tile", "qli", "super5", "precast"}) or "markov" in flags,
            "该附加算子仅在草稿分列路径上验证")
    return base, flags


def bridge_counts(root, records):
    """按单个请求还原短图与长图的累计 T6 次数。计时模式关闭逐页核对。"""
    def lines(name):
        return list(map(json.loads, (root / (name + ".jsonl")).read_text().splitlines()))

    def check(ok):
        if not ok:
            raise ValueError("跨层规约的请求次序或执行次数不符")

    check(len(records) in (9, 13))
    n = (len(records)-5)//2
    counts = {128: 0, 2048: 0}
    result = []
    prompts = [128] + [128]*n + [2048]*n + [128, 2048]*2
    for i, (row, prompt) in enumerate(zip(records, prompts)):
        if i == 1 + 2*n:
            # 额外的长输入贪心参考及六次短输入 CPU 诊断都不写入 prepare.jsonl。
            cpu = lines("prepare-cpu")
            check(len(cpu) == 6 and all(x["greedy_match"] for x in cpu))
            counts[128] += 63*len(cpu)
            counts[2048] += 63
            prep = lines("prepare")
            check(len(prep) == 4 + 6*n)
            for j, sample in enumerate(prep):
                size = sample["prompt"]
                if j < 4:
                    check(size == [128, 128, 2048, 2048][j] and sample["tokens"] == 64)
                    k = 63
                else:
                    check(size == (128 if j < 4+3*n else 2048))
                    # 差分减一个间隔，再去首尾各三步。
                    k = len(sample["step_ms"]) + 7
                check(all(x["eligible"] == k for x in sample["coverage"]))
                counts[size] += k
        check(row["prompt"] == prompt and len(row["details"]) == 8)
        visits = {d["hooks"]["neon117"]["steady_rows"] for d in row["details"]}
        check(len(visits) == 1)
        k = visits.pop()
        check(k > 0 and (i or k == 63))
        counts[prompt] += k
        result.append((sum(counts.values()), 34*counts[128] + 30*counts[2048]))
    return result


def check_sampling(hooks, mode, flags, rows):
    """按请求核对两次词表投影与拒绝采样前的统计拆分。"""
    live = [r for r in rows if (r["t"], r["k"], r["new"]) == (6, 5, 0)]
    n = len(live)
    require(n > 0, "缺少目标图记录")
    cfg = dict(head="lm" in flags, vg="verify" in flags)
    packed = 253*320*64*16*2 if cfg["head"] else 0
    head = dict(enabled=False, packed_bytes=0)
    if cfg["head"]:
        actual = hooks.get("neon248", {}).get("head", {})
        count = actual.get("target_calls", 0)
        require(count >= n, "目标投影未覆盖稳态步")
        proof = {}
        if mode == "check":
            proof = actual.get("audit", {})
            require(set(proof) == {"target", "draft"}, "投影缺少核对记录")
            for key, lower in (("target", n), ("draft", sum(r.get("draft_graph") == 5 for r in live))):
                diff, calls = proof[key]
                require(diff == 0 and calls >= lower > 0, "词表投影偏差或缺少调用")
        head = dict(enabled=True, t6_mode=0, t5_mode=1, t6_flags=0, t5_flags=0, cores=24,
                    packed_bytes=packed, checks=dict(target=8, draft=8), draft_calls=1,
                    target_calls=count, t6=n, audit=proof)
    vg = dict(enabled=False)
    if cfg["vg"]:
        proof = dict(diff=0, calls=n) if mode == "check" else {}
        vg = dict(enabled=True, t6=n, early=n, late=n, checked=n if proof else 0, audit=proof)
    return dict(mode=mode, cfg=cfg, head=head, vg=vg, extra_weight_bytes=packed)


def draft_entry_proof(drafts):
    """要求三层各完整捕获一次，首层额外展开输入。检查路径每轮比较全部输出。"""
    hits = {"0": 1, "1": 1, "2": 1}
    proof = {}
    if drafts:
        proof = dict.fromkeys("r_init pre_init residual y post comb pre q kv attention wo_a".split(), 0)
        proof.update(l0_calls=drafts, l12_calls=2*drafts, woa_calls=3*drafts)
    return dict(
        cfg=dict(l0=True, l12=True, repeat_fused=True, woa=True, early_ahead=4, late_ahead=4, wo_mode=73),
        captures=hits, wo_captures=hits.copy(), repeat_captures={"l0_fused": 1},
        wo_source={"reuse": 3}, extra_weight_bytes=3*24*20480*4 + 19*5120*96, audit=proof)


def check_extra(hooks, mode, flags, steps, bridge=None, rows=()):
    """按路由总命中数还原的累计步数，核对每条路径的覆盖次数。"""
    require(steps > 0 and mode in ("on", "check"), "步数或模式不符")
    calls = steps if mode == "check" else 0
    expected = {}
    if "reduce" in flags:
        expected["pub175"] = dict(captured=120, count=steps*40, variant=2)
    if "out" in flags:
        expected["out214"] = 120
    if "down" in flags:
        expected["down194"] = dict(strategy=3, grid=20, captures=120, calls=calls*40, diff=0)
    for k in (1, 2):
        if f"wkv{k}" in flags:
            expected["wkv216"] = dict(captured=6, mode=k, calls=calls*2, diff=0)
    if "next" in flags:
        require(hooks.get("prefix_join") == dict(always=30, short_only=4), "跨层入口配置不符")
        require(bridge is not None and bridge[0] == steps, "跨层规约执行步数不符")
        count = bridge[1]
        if mode == "check":
            require(count == expected_joins(hooks, steps), "长短图执行次数与页计数不同")
        expected["next223"] = dict(captured=94, count=count, diff=0,
                                   calls=count if mode == "check" else 0)
    if "markov" in flags:
        drafts = 0
        if mode == "check":
            # 每次目标图的 81 个规约中，一部分移到了下层入口。草稿图另有 7 次。
            total = hooks["peer8"]["calls"] + expected["next223"]["calls"]
            drafts, rem = divmod(total - 81*steps, 7)
            require(not rem and drafts >= steps, "无法还原草稿图轮数")
        expected["mark229"] = dict(captured=[1, 5], method=1, diff=0, inputs=0, calls=5*drafts)
    if "sparse" in flags:
        proof = {}
        if mode == "check":
            pages = hooks["ix95"]["pages"]
            proof = dict(sparse_calls=pages, woa_calls=pages, prefix_calls=0,
                         att_diff=0, gathered_diff=0, woa_diff=0)
        expected["spwo139"] = dict(
            mode="on", sparse=True, prefix=False, early_ahead=4, late_ahead=4,
            weight_source={"reuse": 5}, extra_weight_bytes=0,
            captures=dict(prefix=0, sparse=10, woa=10),
            by_layer={f"s{i}": 2 for i in (20, 24, 28, 32, 36)}, audit=proof)
    if "wogate" in flags:
        packed = hooks.get("wogate255", {}).get("packed")
        require(packed in (40, 43), "输出投影权重覆盖不足")
        expected["wogate255"] = dict(captured=120, grid=20, packed=packed)
    if {"lm", "verify"}.intersection(flags):
        expected["neon248"] = check_sampling(hooks, mode, flags, rows)
    if "lookup" in flags:
        expected["look270"] = dict(generation=[steps]*2, calls=[steps]*2, audit=[0, calls]*2)
    if "precast" in flags:
        expected["gate301"] = dict(variant=1, captured=120, w20=True)
    if "super5" in flags:
        require("mark229" in expected, "草稿三层融合需要累计草稿轮数")
        expected["neon272"] = draft_entry_proof(expected["mark229"]["calls"] // 5)
    if "tile" in flags:
        tile = hooks.get("tile289")
        require(isinstance(tile, dict), "缺少 W2 预排记录")
        usage, streams = tile.get("usage"), tile.get("streams")
        require(type(streams) is int and 1 <= streams <= 4, "未捕图的 W2 工作区数量不符")
        require(isinstance(usage, dict) and usage and all(
            type(k) is str and k.isascii() and k.isdecimal() and not k.startswith("0")
            and type(v) is int and v >= 40 and v % 40 == 0 for k, v in usage.items()),
            "未捕图的 W2 还原次数不符")
        expected["tile289"] = dict(packed=40, captures=120, audit=[0, calls*40],
                                   streams=streams, usage=usage)
    if "qli" in flags:
        expected["ix291"] = dict(schedule=64, c1=18, c2=12, source=2, consume=8, compact=3)
    if "tail16" in flags:
        expected["tail285"] = {
            "2-1-2-0": 15, "1-1-2-0": 24, "1-1-3-0": 6,
            "2-0-2-2": 15, "1-0-2-3": 16, "1-0-3-3": 3}
    if flags.intersection({"select", "short"}):
        short = "short" in flags
        expected["short274" if short else "select254"] = {
            "2-1-2-0": 15, "1-1-2-0": 24, "1-1-3-0" if short else "1-1-3-1": 6,
            "2-0-2-0": 30, "1-0-2-1": 16, "1-0-3-0": 3}
    if "kv3" in flags:
        # 草稿图含非稳态首步。KV 计数在每次请求重置，分列投影计数则会累积。
        n = sum(r.get("draft_graph") == 5 for r in rows)
        require(n > 0, "缺少草稿图回放")
        proof = {} if mode == "on" else dict(kv3_diff=0, kv3_calls=n, embed5_diff=0,
                                             embed5_calls=0, map6_diff=0, map6_calls=0)
        expected["neon241"] = dict(
            mode=mode, cfg=dict(kv3=True, embed5=False, map6=False),
            kv3=dict(enabled=True, mode=12, captured=1, bound_via="speculator_attr", preflight=3),
            embed5=dict(enabled=False, captured=0, shared_embed=False, preflight=0, shard_info={}),
            map6=dict(enabled=False), extra_weight_bytes=0, audit=proof)
    keys = ("neon272", "gate301", "tile289", "ix291", "look270", "select254", "short274", "tail285", "neon241", "neon248", "wogate255",
            "pub175", "out214", "down194", "wkv216", "next223", "mark229", "spwo139")
    require(not {"q225", "neon252"}.intersection(hooks), "不能将核内时标作为正式成绩")
    actual = {k: hooks[k] for k in keys if k in hooks}
    require(actual == expected, "附加算子配置、检查次数或数值不符")


def check_tiles(inspection):
    """只允许目标路由 W2 的 40 份等字节预排布局，保留草稿和 W1 的原格式。"""
    require(isinstance(inspection, list) and len(inspection) == 8, "W2 检查缺路")
    ranks = [item.get("rank") for item in inspection]
    require(all(type(r) is int for r in ranks) and set(ranks) == set(range(8)), "W2 路号不全")
    for item in inspection:
        for name, n in (("target", 48), ("draft", 16)):
            model = item.get(name, {})
            weights = model.get("weights", {})
            require(weights.get("w13_weight", [])[1:] == [[n, 5120, 576], "torch.int32"],
                    "W1 权重形状或类型不符")
            info = model.get("tile302")
            w2 = weights.get("w2_weight", [])[1:]
            if name == "target":
                require(info == dict(layers=40, bytes_per_layer=48*2304*640*4, columns=256, k=2304)
                        and w2 == [[48, 20, 36, 256, 32], "torch.int8"], "W2 预排权重覆盖不完整")
            else:
                require(info is None and w2 == [[16, 2304, 640], "torch.int32"], "草稿 W2 权重格式不符")


def verify(root, reference, mode, variant):
    variant, flags = path_config(variant)
    if "tile" in flags:
        check_tiles(json.loads((root / "inspection.json").read_text()))
    dual = variant == "w2"
    hc = variant in ("hc", "twin12", "logits6")
    result = audit(root, reference, mode, True, 2 if dual else 4, not dual)
    rows = [json.loads((root / "canary.json").read_text())]
    rows += read_rows(root / "requests.jsonl") + read_rows(root / "prepare-events.jsonl")
    require(len(rows) == (13 if mode == "on" else 9), "请求数量不符")
    bridges = bridge_counts(root, rows) if "next" in flags else [None]*len(rows)
    prepared = 0
    for i, row in enumerate(rows):
        counts = []
        width = 2 if dual else 4
        hits = sum(d["hooks"]["pair109"]["hits"] for d in row["details"])
        steps, rem = divmod(hits, 40*36*width)
        require(not rem, "无法按命中数核对附加算子")
        for d in row["details"]:
            check_extra(d["hooks"], mode, flags, steps, bridges[i], d["rows"])
            check_peer(d["hooks"], mode, dual, variant == "twin12")
            require(("hcpre123" in d["hooks"]) == hc, "入口路径不符")
            if hc:
                check_hc(d["hooks"], mode)
            if not dual:
                counts.append(check_draft(d, mode, i == 0, variant == "logits6"))
        require(len(set(counts)) <= 1, "草稿准备次数跨路不一致")
        prepared += sum(counts)
    if not dual:
        result["draft_prepared"] = prepared
        if variant == "logits6":
            result["logits6_calls"] = prepared
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("mode", choices=("on", "check"))
    parser.add_argument("variant", help="基础路径 w2、draft、hc、twin12 或 logits6。hc 可追加 +reduce、+out、+down、+wkv1、+wkv2、+next、+markov、+sparse、+kv3、+select、+short、+tail16、+lm、+verify、+lookup、+tile、+qli、+super5、+precast 或 +wogate")
    args = parser.parse_args()
    print(json.dumps(verify(**vars(args))))
