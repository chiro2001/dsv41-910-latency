import unittest

from step_audit import check_draft, check_extra, check_hc, check_peer, path_config


def detail():
    hooks = dict(peer8=dict(groups=[7, 7], merged=120, diff=0, errors=0, calls=0),
                 pair109={}, neon117=dict(
        mode="on", d6_preflight=24, in6_enabled=True,
        d6_active=["mask", "repeat", "take", "anchor", "gather", "count"],
        d6_capture=dict(mask6=3, repeat6=3, mask5=1, repeat5=1, take5=1, anchor=1),
        steady_rows=1, in6_calls=dict(prepared=1, proposal=1, eligible=1),
        d6_live=dict(take6=1, gather=1, count=1), audit={}))
    return dict(rows=[dict(t=6, k=5, new=0)], hooks=hooks)


class TestStepAudit(unittest.TestCase):
    def test_variant(self):
        self.assertEqual(path_config("hc"), ("hc", set()))
        self.assertEqual(path_config("hc+out+reduce"), ("hc", {"reduce", "out"}))
        for name in ("hc+reduce+reduce", "hc+out", "hc+z", "hc+wkv1+wkv2", "draft+down"):
            self.assertRaises(ValueError, path_config, name)

    def test_projection_generation(self):
        h = dict(pub175=dict(captured=120, count=200, variant=2), out214=120)
        check_extra(h, "on", {"reduce", "out"}, 5)
        self.assertRaises(ValueError, check_extra, h, "on", {"reduce"}, 5)
        self.assertRaises(ValueError, check_extra, h, "on", {"reduce", "out"}, 6)
        self.assertRaises(ValueError, check_extra, h, "on", set(), 5)

    def test_down_and_stripes(self):
        h = dict(down194=dict(strategy=3, grid=20, captures=120, calls=80, diff=0),
                 wkv216=dict(captured=6, mode=1, calls=4, diff=0))
        opts = {"down", "wkv1"}
        check_extra(h, "check", opts, 2)
        self.assertRaises(ValueError, check_extra, h, "on", opts, 2)
        self.assertRaises(ValueError, check_extra, h, "check", {"down", "wkv2"}, 2)
        h["wkv216"]["diff"] = 1
        self.assertRaises(ValueError, check_extra, h, "check", opts, 2)
        h["wkv216"]["diff"] = 0
        h["down194"]["calls"] = 0
        self.assertRaises(ValueError, check_extra, h, "check", opts, 2)

    def test_markov(self):
        self.assertRaises(ValueError, path_config, "hc+markov")
        self.assertRaises(ValueError, path_config, "hc+reduce+out+markov")
        opts = path_config("hc+reduce+out+next+markov")[1]
        h = dict(prefix_join=dict(always=30, short_only=4), ix95=dict(pages=10),
                 out214=120, pub175=dict(captured=120, count=200, variant=2),
                 peer8=dict(calls=285), next223=dict(captured=94, count=162, calls=162, diff=0),
                 mark229=dict(captured=[1, 5], method=1, diff=0, inputs=0, calls=30))
        check_extra(h, "check", opts, 5, (5, 162))
        self.assertRaises(ValueError, check_extra, h, "check", opts-{"markov"}, 5, (5, 162))
        for obj, key in ((h["mark229"], "inputs"), (h["mark229"], "diff"),
                         (h["mark229"], "calls"), (h["peer8"], "calls")):
            obj[key] += 1
            self.assertRaises(ValueError, check_extra, h, "check", opts, 5, (5, 162))
            obj[key] -= 1
        for name in ("next223", "peer8"):
            h[name]["calls"] = 0
        self.assertRaises(ValueError, check_extra, h, "on", opts, 5, (5, 162))
        h["mark229"]["calls"] = 0
        check_extra(h, "on", opts, 5, (5, 162))

    def test_draft_shards_and_sparse(self):
        for name in ("hc+markov", "hc+sparse", "hc+reduce+out+markov"):
            self.assertRaises(ValueError, path_config, name)
        opts = path_config("hc+reduce+out+next+markov+sparse")[1]
        h = dict(prefix_join=dict(always=30, short_only=4), ix95=dict(pages=10),
                 out214=120, pub175=dict(captured=120, count=200, variant=2),
                 peer8=dict(calls=285), next223=dict(captured=94, count=162, calls=162, diff=0),
                 mark229=dict(captured=[1, 5], method=1, diff=0, inputs=0, calls=30),
                 spwo139=dict(mode="on", sparse=True, prefix=False, early_ahead=4, late_ahead=4,
                              weight_source={"reuse": 5}, extra_weight_bytes=0,
                              captures=dict(prefix=0, sparse=10, woa=10),
                              by_layer={f"s{i}": 2 for i in (20, 24, 28, 32, 36)},
                              audit=dict(sparse_calls=10, woa_calls=10, prefix_calls=0,
                                         att_diff=0, gathered_diff=0, woa_diff=0)))
        check_extra(h, "check", opts, 5, (5, 162))
        for flag in ("sparse", "markov"):
            self.assertRaises(ValueError, check_extra, h, "check", opts-{flag}, 5, (5, 162))
        for obj, key in ((h["mark229"], "inputs"), (h["mark229"], "calls"),
                         (h["peer8"], "calls"), (h["spwo139"]["by_layer"], "s28"),
                         (h["spwo139"]["audit"], "gathered_diff"),
                         (h["spwo139"]["audit"], "sparse_calls")):
            obj[key] += 1
            self.assertRaises(ValueError, check_extra, h, "check", opts, 5, (5, 162))
            obj[key] -= 1
        for name in ("next223", "peer8", "mark229"):
            h[name]["calls"] = 0
        self.assertRaises(ValueError, check_extra, h, "on", opts, 5, (5, 162))
        h["spwo139"]["audit"] = {}
        check_extra(h, "on", opts, 5, (5, 162))

    def test_next_layer(self):
        opts = {"out", "reduce", "next"}
        self.assertEqual(path_config("hc+out+reduce+next"), ("hc", opts))
        self.assertRaises(ValueError, path_config, "hc+reduce+next")
        h = dict(prefix_join=dict(always=30, short_only=4), ix95=dict(pages=10),
                 out214=120, pub175=dict(captured=120, count=200, variant=2),
                 next223=dict(captured=94, count=162, calls=162, diff=0))
        check_extra(h, "check", opts, 5, (5, 162))
        self.assertRaises(ValueError, check_extra, h, "on", opts, 5, (5, 162))
        self.assertRaises(ValueError, check_extra, h, "check", opts, 5, (4, 162))
        self.assertRaises(ValueError, check_extra, h, "check", opts, 5, (5, 163))
        h["ix95"]["pages"] = 0
        self.assertRaises(ValueError, check_extra, h, "check", opts, 5, (5, 162))
        h["next223"]["calls"] = 0
        check_extra(h, "on", opts, 5, (5, 162))
        for key in ("captured", "count", "diff"):
            h["next223"][key] += 1
            self.assertRaises(ValueError, check_extra, h, "on", opts, 5, (5, 162))
            h["next223"][key] -= 1
        h["q225"] = [1]
        self.assertRaises(ValueError, check_extra, h, "on", opts, 5, (5, 162))

    def test_reference_only_in_canary(self):
        d = detail()
        self.assertEqual(check_draft(d, "on", False), 1)
        d["hooks"]["neon117"]["in6_calls"]["checked"] = 1
        self.assertEqual(check_draft(d, "on", True), 1)
        self.assertRaises(ValueError, check_draft, d, "on", False)

    def test_live_coverage(self):
        d = detail()
        d["hooks"]["neon117"]["d6_live"]["take6"] = 0
        self.assertRaises(ValueError, check_draft, d, "on", False)

    def test_check_requires_matching_calls(self):
        d = detail()
        z = d["hooks"]["neon117"]
        z["mode"] = "check"
        z["in6_calls"]["checked"] = 1
        z["audit"] = dict(d6_calls=3, d6_diff=0, in6_calls=1, in6_diff=0)
        self.assertEqual(check_draft(d, "check", False), 1)
        z["audit"]["d6_calls"] -= 1
        self.assertRaises(ValueError, check_draft, d, "check", False)

    def test_hc(self):
        h = dict(gate8=dict(audit=dict(calls=80)), hcpre123=dict(
            mode="on", swa=True, l14=True, c2_fp32=True, preflight_layers=[14, 1, 0],
            extra_weight_bytes=33914880, swa_captures={"0": 3, "1": 3}, l14_captures={"14": 3},
            audit=dict(post=0, comb=0, pre=0, y=0, y_fp32=0, ab=0, q=0, kv=0,
                       attention=0, swa_calls=4, l14_calls=2)))
        check_hc(h, "check")
        self.assertRaises(ValueError, check_hc, h, "on")
        z = h["hcpre123"]
        z["audit"]["q"] = 1
        self.assertRaises(ValueError, check_hc, h, "check")
        z["audit"] = {}
        check_hc(h, "on")
        z["swa_captures"]["1"] = 2
        self.assertRaises(ValueError, check_hc, h, "on")

    def test_logits6(self):
        d = detail()
        proof = dict(enabled=True, calls=1, errors=0, audit={})
        d["hooks"]["neon117_ga38"] = proof
        self.assertEqual(check_draft(d, "on", False, True), 1)
        self.assertRaises(ValueError, check_draft, d, "on", False, False)
        for key, value in (("calls", 2), ("errors", 1), ("audit", {"calls": 1, "diff": 0})):
            d["hooks"]["neon117_ga38"] = {**proof, key: value}
            self.assertRaises(ValueError, check_draft, d, "on", False, True)

    def test_partial_w2(self):
        h = detail()["hooks"]
        h["pair109"]["dual119"] = 36
        check_peer(h, "on", False, True)
        self.assertRaises(ValueError, check_peer, h, "on", False)
        for n in (0, 12, 35, 37, 120):
            h["pair109"]["dual119"] = n
            self.assertRaises(ValueError, check_peer, h, "on", False, True)

    def test_dual_and_peer(self):
        h = detail()["hooks"]
        check_peer(h, "on", False)
        del h["neon117"]
        self.assertRaises(ValueError, check_peer, h, "on", True)
        h["pair109"]["dual119"] = 120
        check_peer(h, "on", True)
        h["peer8"]["diff"] = 1
        self.assertRaises(ValueError, check_peer, h, "on", True)
