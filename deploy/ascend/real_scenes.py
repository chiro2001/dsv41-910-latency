"""真权重单请求场景。只保存数值汇总，模型文本和分词结果不落盘。"""
from math import ceil, isfinite
from statistics import mean
from time import perf_counter

from report import ACCEPTED, DRAFTS, PROPOSED, measure, ranks, t6_intervals
from weights import require

TASKS = (
    "给初学者写一篇约四百字的说明，解释哈希表如何处理冲突，用一个例子比较链地址法和开放寻址法。",
    "写一个 Python 函数，按时间顺序合并多个日志迭代器。说明内存复杂度，给出包含重复时间戳和空输入的测试。",
    "仓库期初有 120 件商品，上午售出 35 件，又收到 6 箱每箱 18 件的补货，下午售出库存的三分之一。请分析是否能按整数件完成交易，并给出两种取整方案和最终库存。",
    "写一份约四百字的项目周报。周一完成需求评审，周三完成接口联调，发现缓存失效问题，周五完成修复但等待压力测试。请分开写进展、风险、下周计划。",
)


def distribution(values):
    if not values:
        return None
    vals = sorted(values)
    require(all(isfinite(v) and v >= 0 for v in vals), "时延样本无效")
    return dict(n=len(vals), mean=mean(vals), p50=vals[ceil(len(vals)*.5)-1],
                p95=vals[ceil(len(vals)*.95)-1])


def summarize(rows, profile, *, fixed=False):
    require(rows, "请求为空")
    steps, ttft, tpot = [], [], []
    elapsed = decode = tokens = after_first = accepted = drafts = short = 0
    for r in rows:
        n, dt, wall = r["tokens"], r["decode_s"], r["elapsed_s"]
        require(n > 0 and 0 <= dt <= wall and isfinite(wall) and wall > 0, "请求时标无效")
        ttft.append(r["ttft_ms"])
        tokens += n
        elapsed += wall
        if n > 1:
            require(dt > 0, "缺少解码时间")
            after_first += n - 1
            decode += dt
            tpot.append(1000 * dt / (n - 1))
        c = r["counters"]
        d, p, a = (c.get(k, 0) for k in (DRAFTS, PROPOSED, ACCEPTED))
        require(d >= 0 and p == 5*d and 0 <= a <= p, "DSpark K=5 计数异常")
        accepted += a
        drafts += d
        shapes = [[(x["t"], x["k"], x["new"]) for x in item["rows"]]
                  for item in ranks(r["details"])]
        require(shapes[0] and all(shape == shapes[0] for shape in shapes), "八路调度不一致")
        if len(t6_intervals(shapes[0])) <= 6 and not fixed:
            short += 1
        else:
            steps.extend(measure(r, profile, "graph")[0])
    return dict(requests=len(rows), input_tokens=sum(r["prompt"] for r in rows),
                output_tokens=tokens, ttft_ms=distribution(ttft), tpot_ms=distribution(tpot),
                weighted_tpot_ms=1000*decode/after_first if after_first else None,
                decode_tps=after_first/decode if decode else None, e2e_tps=tokens/elapsed,
                decode_step_ms=distribution(steps), insufficient_steps=short,
                normalized_tps=4661/mean(steps) if steps else None,
                drafts=drafts, accepted=accepted, accept_length=1+accepted/drafts if drafts else None,
                accept_rate=accepted/(5*drafts) if drafts else None)


def run(llm, sampling, tokenizer, args, root, counters, save):
    import json

    require(args.weights == "real" and args.profile in ("native-ep", "fast-qb-wo-ep")
            and args.draft == "graph", "仅支持真权重 EP8 图模式")
    with (root / "requests.jsonl").open() as f:
        records = [json.loads(line) for line in f]
    result = dict(context=args.context, fixed={})
    for length in map(int, args.lengths.split(",")):
        group = [r for r in records if r["prompt"] == length]
        require(len(group) == args.repeat and all(r["tokens"] == args.tokens for r in group),
                "固定长度请求不完整")
        result["fixed"][str(length)] = summarize(group, args.profile, fixed=True)
    save(root / "real-fixed.json", result)
    del records, group

    # 独立公开请求，允许 EOS。计时包括生成和解词，排除本地输入分词和采样后统计。
    rows = []
    use_chat = bool(getattr(tokenizer, "chat_template", None))
    for i, text in enumerate(TASKS):
        if use_chat:
            ids = tokenizer.apply_chat_template([dict(role="user", content=text)],
                                                tokenize=True, add_generation_prompt=True)
            if hasattr(ids, "keys"):
                ids = ids["input_ids"]
        else:
            ids = tokenizer.encode(text, add_special_tokens=True)
        ids = list(ids)
        require(0 < len(ids) <= args.context-518, "场景输入长度无效")
        params = sampling(temperature=args.temperature, top_p=1., seed=args.seed+i,
                          max_tokens=512, ignore_eos=False, detokenize=True)
        before = counters(llm)
        start = perf_counter()
        res = llm.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)[0]
        elapsed = perf_counter() - start
        delta = {k: v-before.get(k, 0) for k, v in counters(llm).items()}
        out = res.outputs[0]
        n = len(out.token_ids)
        require(list(res.prompt_token_ids) == ids and 0 < n <= 512
                and out.finish_reason in ("stop", "length"), "场景请求异常")
        metrics = res.metrics
        rows.append(dict(prompt=len(ids), tokens=n, elapsed_s=elapsed,
                         ttft_ms=1000*metrics.first_token_latency,
                         decode_s=metrics.last_token_ts-metrics.first_token_ts if n > 1 else 0.,
                         counters=delta, details=llm.collective_rpc("lx_fetch"),
                         capped=out.finish_reason == "length"))
    result["tasks"] = [dict(index=i, capped=r["capped"], **summarize([r], args.profile))
                       for i, r in enumerate(rows)]
    result["natural"] = summarize(rows, args.profile)
    result["natural"].update(chat_template=use_chat, hit_limit=sum(r["capped"] for r in rows))
    save(root / "real-scenes.json", result)
