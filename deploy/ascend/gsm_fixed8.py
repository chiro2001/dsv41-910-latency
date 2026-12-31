"""离线固定八示例对照。只读本地 GSM8K 和 tokenizer，不请求网络，不打印文本。"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

REV = "3101c7d5072418e28b9008a6636bde82a006892c"
DATA = {
    "train": ("17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465", 7473),
    "test": ("3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14", 1319),
}
GROUPS = ("native-ep", "fast-qb-wo-ep")


def require(ok, why):
    if not ok:
        raise ValueError(why)


def examples(folder, split):
    raw = (folder / (split + ".jsonl")).read_bytes()
    digest, count = DATA[split]
    require(sha256(raw).hexdigest() == digest, "题集版本或文件内容不符")
    rows = [json.loads(line) for line in raw.splitlines()]
    require(len(rows) == count, "题数不符")
    return rows[:8 if split == "train" else 200]


def answer(text):
    # 对齐 openai/grade-school-math 的 extract_answer，取第一个匹配，保留字符串比较。
    match = re.search(r"#### (-?[0-9.,]+)", text)
    return match.group(1).replace(",", "") if match else None


def prompts(tokenizer, train, test):
    require(len(train) == 8 and len(test) == 200 and tokenizer.chat_template, "题集或对话模板缺失")
    history = []
    for sample in train:
        history.extend([dict(role="user", content=sample["question"]),
                        dict(role="assistant", content=sample["answer"])])
    output = []
    for sample in test:
        messages = history + [dict(role="user", content=sample["question"])]
        ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        if hasattr(ids, "keys"):
            ids = ids["input_ids"]
        ids = list(ids)
        require(0 < len(ids) <= 8192-512 and all(type(i) is int and 0 <= i < 129280 for i in ids),
                "输入 token 或上下文长度异常")
        output.append(json.dumps(dict(prompt_token_ids=ids), separators=(",", ":")) + "\n")
    return "".join(output).encode()


def evaluate(tokenizer, test, rows):
    require(len(rows) == len(test) == 200, "评测输出必须有 200 条")
    correct = []
    missing = 0
    for index, (q, rec) in enumerate(zip(test, rows)):
        ids = rec["token_ids"]
        require(type(rec["index"]) is int and rec["index"] == index and isinstance(ids, list)
                and 0 < len(ids) <= 512 and all(type(i) is int and 0 <= i < 129280 for i in ids),
                "评测输出顺序或 token 异常")
        gold = answer(q["answer"])
        require(gold is not None, "标准答案解析失败")
        pred = answer(tokenizer.decode(ids, skip_special_tokens=True))
        missing += int(pred is None)
        correct.append(pred == gold)
    return correct, dict(correct=sum(correct), total=len(test), accuracy=sum(correct)/len(test),
                         unparsed=missing)


def _plan(root, encoded, groups):
    root = Path(root).resolve(strict=True)
    f = root / "plan.json"
    require(f.is_file() and not f.is_symlink(), "计划文件无效")
    plan = json.loads(f.read_text())
    spec = plan["evaluation"]
    profiles = plan["profiles"]
    require(isinstance(profiles, list) and len(profiles) == len(set(profiles))
            and set(groups) <= set(profiles) <= set(GROUPS), "计划组别不匹配")
    require(plan["weights"] == "real" and plan["soc"] == "a3" and plan["real_scenes"]
            and plan["context"] == 8192 and plan["draft"] == "graph"
            and len(plan["devices"]) == len(set(plan["devices"])) == 8 and spec["count"] == 200
            and spec["temperature"] == 0 and spec["max_tokens"] == 512
            and spec["sha256"] == sha256(encoded).hexdigest(), "评测输入或运行配置不匹配")
    return root, plan


def _group(root, group, tokenizer, test):
    p = root / group
    require(p.is_dir() and not p.is_symlink() and p.resolve().parent == root,
            "评测组目录无效")
    for name in ("eval-output.jsonl", "eval-finish.json"):
        require((p / name).is_file() and not (p / name).is_symlink(), "评测输出缺失或来源异常")
    rows = [json.loads(x) for x in (p / "eval-output.jsonl").read_text().splitlines()]
    passed, info = evaluate(tokenizer, test, rows)
    end = json.loads((p / "eval-finish.json").read_text())
    require(all(type(end[k]) is int and 0 <= end[k] <= 200
                for k in ("stop", "length", "at_max_tokens"))
            and end["stop"] + end["length"] == 200
            and end["length"] <= end["at_max_tokens"] == sum(len(r["token_ids"]) == 512 for r in rows),
            "结束原因与输出长度不一致")
    return passed, dict(info, truncated=end["length"], at_max_tokens=end["at_max_tokens"])


def score(root, tokenizer, test, encoded, *, profile=None, reference_run=None):
    require(profile is None or profile in GROUPS, "未知评测组")
    require(reference_run is None or profile in (None, GROUPS[1]), "独立配对仅支持候选组")
    if reference_run is not None:
        root, plan = _plan(root, encoded, (GROUPS[1],))
        reference, baseline = _plan(reference_run, encoded, (GROUPS[0],))
        require(root != reference and plan["profiles"] == [GROUPS[1]], "候选须来自单独新组计划")
        # 保留现有计划键；若任一来源记录该参数，两边必须同时存在且相同。
        keys = ("evaluation", "weights", "soc", "draft", "context", "devices", "memory",
                "seed", "temperature", "tokens", "repeat", "lengths", "hccl_mode", "sum_method",
                "image", "image_id", "image_revision", "base_image", "checkpoint", "version",
                "model", "trust_remote_code", "diagnose", "operators", "w2_k", "real_scenes")
        for key in keys:
            if key in plan or key in baseline:
                require(key in plan and key in baseline and plan[key] == baseline[key],
                        "独立计划参数不匹配 " + key)
        sources = ((reference, GROUPS[0]), (root, GROUPS[1]))
    else:
        groups = GROUPS if profile is None else (profile,)
        root, plan = _plan(root, encoded, groups)
        sources = [(root, group) for group in groups]
    result = dict(protocol="fixed8-v1")
    checks = []
    for folder, group in sources:
        passed, info = _group(folder, group, tokenizer, test)
        result[group] = info
        checks.append(passed)
    if len(checks) == 2:
        result["lost"] = sum(a and not b for a, b in zip(*checks))
        result["gained"] = sum(b and not a for a, b in zip(*checks))
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["prepare", "score"])
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--run", type=Path)
    cli.add_argument("--profile", choices=GROUPS)
    cli.add_argument("--reference-run", type=Path)
    a = cli.parse_args()
    train, test = (examples(a.data, key) for key in ("train", "test"))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(a.model.resolve(strict=True)), local_files_only=True,
                                       trust_remote_code=False)
    encoded = prompts(tok, train, test)
    if a.action == "prepare":
        require(a.output and a.run is None and a.profile is None and a.reference_run is None, "生成时只指定 --output")
        with a.output.open("xb") as f:
            f.write(encoded)
        print("fixed8-v1", len(test))
    else:
        require(a.run and a.output is None, "评分时只指定 --run")
        print(json.dumps(score(a.run, tok, test, encoded, profile=a.profile, reference_run=a.reference_run), allow_nan=False))


if __name__ == "__main__":
    main()
