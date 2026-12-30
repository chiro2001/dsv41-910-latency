"""只测试统计和入口，不使用模型或加速器。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import engine
import real_scenes as scenes
from test_bench8 import trace


def row(n=11, duration=.1, count=10):
    return dict(prompt=128, tokens=n, ttft_ms=20., elapsed_s=duration+.02,
                decode_s=duration, counters={scenes.DRAFTS: 10, scenes.PROPOSED: 50,
                                           scenes.ACCEPTED: 30},
                details=[trace(i, False, count, True) for i in range(8)])


class TestScenes(unittest.TestCase):
    def test_weighting_and_steps(self):
        z = scenes.summarize([row(), row(21, .4)], "native-ep")
        self.assertAlmostEqual(z["weighted_tpot_ms"], 500/30)
        self.assertEqual(z["tpot_ms"]["mean"], 15)
        self.assertEqual(z["decode_tps"], 60)
        self.assertAlmostEqual(z["e2e_tps"], 32/.54)
        self.assertEqual(z["decode_step_ms"], dict(n=8, mean=12., p50=12., p95=12.))
        self.assertEqual(z["accept_length"], 4)
        self.assertEqual(z["accept_rate"], .6)

    def test_early_stop(self):
        r = row(1, 0., 0)
        r["counters"] = {}
        z = scenes.summarize([r], "native-ep")
        self.assertEqual(z["insufficient_steps"], 1)
        for key in ("tpot_ms", "decode_step_ms", "weighted_tpot_ms", "accept_length"):
            self.assertIsNone(z[key])
        self.assertRaises(ValueError, scenes.summarize, [r], "native-ep", fixed=True)

    def test_missing_rank_or_invalid_counters(self):
        r = row()
        r["details"].pop()
        self.assertRaises(ValueError, scenes.summarize, [r], "native-ep")
        r = row()
        r["counters"][scenes.PROPOSED] = 49
        self.assertRaises(ValueError, scenes.summarize, [r], "native-ep")

    def test_eval_finish(self):
        outputs = iter([NS(token_ids=[1]*512, finish_reason="stop"),
                        NS(token_ids=[1]*512, finish_reason="length"),
                        NS(token_ids=[3], finish_reason="stop")])

        def generate(requests, params, **kwargs):
            self.assertEqual((params.max_tokens, params.ignore_eos), (512, False))
            return [NS(prompt_token_ids=requests[0]["prompt_token_ids"], outputs=[next(outputs)])]

        with TemporaryDirectory() as tmp, patch.object(engine, "ROOT", Path(tmp)):
            engine.evaluate(NS(generate=generate), NS, [[11], [12], [13]], record_finish=True)
            self.assertEqual(json.loads((Path(tmp)/"eval-finish.json").read_text()),
                             dict(stop=2, length=1, at_max_tokens=2))
            rows = (Path(tmp)/"eval-output.jsonl").read_text().splitlines()
            self.assertEqual([set(json.loads(r)) for r in rows], [{"index", "token_ids"}]*3)

    def test_generate(self):
        args = NS(weights="real", profile="native-ep", draft="graph", lengths="128",
                  repeat=1, tokens=11, temperature=1., seed=77, context=8192)
        out = NS(token_ids=list(range(11)), finish_reason="stop", text="不可输出")
        res = NS(outputs=[out], prompt_token_ids=[3], metrics=NS(first_token_latency=.02,
                 first_token_ts=1., last_token_ts=1.1))
        llm = NS(generate=lambda *a, **k: [res], collective_rpc=lambda *_: row()["details"])
        tokenizer = NS(chat_template="template", apply_chat_template=lambda *a, **k: [3])
        cs = iter([{}, row()["counters"]] * 4)
        with TemporaryDirectory() as tmp, patch.object(scenes, "perf_counter", side_effect=range(8)):
            root = Path(tmp)
            (root / "requests.jsonl").write_text(json.dumps(row()))
            scenes.run(llm, NS, tokenizer, args, root, lambda _: next(cs),
                       lambda path, obj: path.write_text(json.dumps(obj, ensure_ascii=False)))
            text = (root / "real-scenes.json").read_text()
            self.assertNotIn(out.text, text)
            self.assertNotIn("token_ids", text)
            result = json.loads(text)
            self.assertEqual(result["natural"]["requests"], 4)
            self.assertEqual([r["index"] for r in result["tasks"]], list(range(4)))
            self.assertEqual(sum(r["decode_step_ms"]["n"] for r in result["tasks"]),
                             result["natural"]["decode_step_ms"]["n"])


if __name__ == "__main__":
    unittest.main()
