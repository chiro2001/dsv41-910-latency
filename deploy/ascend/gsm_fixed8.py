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


def score(root, tokenizer, test, encoded):
    plan = json.loads((root / "plan.json").read_text())
    spec = plan["evaluation"]
    require(plan["weights"] == "real" and plan["soc"] == "a3" and plan["real_scenes"]
            and plan["context"] == 8192 and plan["draft"] == "graph"
            and sorted(plan["profiles"]) == sorted(GROUPS)
            and len(set(plan["devices"])) == 8 and spec["count"] == 200
            and spec["temperature"] == 0 and spec["max_tokens"] == 512
            and spec["sha256"] == sha256(encoded).hexdigest(), "评测输入或运行配置不匹配")
    result = dict(protocol="fixed8-v1")
    checks = []
    for group in GROUPS:
        p = root / group
        rows = [json.loads(x) for x in (p / "eval-output.jsonl").read_text().splitlines()]
        passed, info = evaluate(tokenizer, test, rows)
        end = json.loads((p / "eval-finish.json").read_text())
        require(all(type(end[k]) is int and 0 <= end[k] <= 200
                    for k in ("stop", "length", "at_max_tokens"))
                and end["stop"] + end["length"] == 200
                and end["length"] <= end["at_max_tokens"] == sum(len(r["token_ids"]) == 512 for r in rows),
                "结束原因与输出长度不一致")
        result[group] = dict(info, truncated=end["length"], at_max_tokens=end["at_max_tokens"])
        checks.append(passed)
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
    a = cli.parse_args()
    train, test = (examples(a.data, key) for key in ("train", "test"))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(a.model.resolve(strict=True)), local_files_only=True,
                                       trust_remote_code=False)
    encoded = prompts(tok, train, test)
    if a.action == "prepare":
        require(a.output and a.run is None, "生成时只指定 --output")
        with a.output.open("xb") as f:
            f.write(encoded)
        print("fixed8-v1", len(test))
    else:
        require(a.run and a.output is None, "评分时只指定 --run")
        print(json.dumps(score(a.run, tok, test, encoded), allow_nan=False))


if __name__ == "__main__":
    main()
