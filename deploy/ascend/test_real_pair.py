"""真权重两组配对的离线回归。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from test_bench8 import trace

from real_pair import pair, PROFILES, summarize, ACCEPTED
from test_real_scenes import row


class TestRealPair(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.plan = dict(weights="real", soc="a3", draft="graph", real_scenes=True, profiles=PROFILES,
                         devices=list(range(8)), lengths=[128], seed=77, repeat=2, tokens=11,
                         temperature=1., context=8192)
        self.save_plan()
        for profile in PROFILES:
            (self.root / profile).mkdir()
            self.write(profile, [self.sample(77), self.sample(78)])

    def save_plan(self):
        (self.root / "plan.json").write_text(json.dumps(self.plan))

    def sample(self, seed):
        return dict(row(), seed=seed, temperature=1., prompt_sha256="input_marker",
                    output_sha256="output_marker")

    def write(self, profile, rows):
        folder = self.root / profile
        if profile == PROFILES[1]:
            with patch.dict("os.environ", LX_QB_ROPE="9", LX_WO8="1"):
                for r in rows:
                    r["details"] = [trace(i, True, 10, True) for i in range(8)]
        (folder / "requests.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
        summary = summarize(rows, profile, fixed=True)
        (folder / "real-scenes.json").write_text(json.dumps(dict(context=8192, fixed={"128": summary})))

    def test_counts(self):
        x, y = self.sample(78), self.sample(77)
        x["output_sha256"] = "different"
        y["counters"][ACCEPTED] -= 1
        self.write(PROFILES[1], [x, y])
        out = pair(self.root)
        self.assertEqual(out[128]["paired"], dict(total=2, output=1, counters=1, both=0))
        self.assertNotIn("marker", json.dumps(out))

    def test_invalid(self):
        x, y = self.sample(77), self.sample(78)
        for bad in ([x], [x, x], [x, dict(y, prompt_sha256="other")]):
            self.write(PROFILES[1], bad)
            self.assertRaises(ValueError, pair, self.root)
        self.write(PROFILES[1], [x, y])
        self.plan["weights"] = "dummy"
        self.save_plan()
        self.assertRaises(ValueError, pair, self.root)

    def test_stale(self):
        self.assertEqual(pair(self.root)[128]["paired"]["both"], 2)
        f = self.root / PROFILES[1] / "real-scenes.json"
        data = json.loads(f.read_text())
        data["fixed"]["128"]["decode_tps"] = 0
        f.write_text(json.dumps(data))
        self.assertRaises(ValueError, pair, self.root)
