import unittest

from step_audit import check_draft, check_extra, check_hc, check_peer, path_config, draft_entry_proof, check_tiles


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

    def test_kv3(self):
        self.assertRaises(ValueError, path_config, "hc+kv3")
        rows = [dict(draft_graph=5, new=1), {}, dict(draft_graph=5, new=0)]
        proof = dict(kv3_diff=0, kv3_calls=2, embed5_diff=0, embed5_calls=0, map6_diff=0, map6_calls=0)
        z = dict(mode="check", cfg=dict(kv3=True, embed5=False, map6=False),
                 kv3=dict(enabled=True, mode=12, captured=1, bound_via="speculator_attr", preflight=3),
                 embed5=dict(enabled=False, captured=0, shared_embed=False, preflight=0, shard_info={}),
                 map6=dict(enabled=False), extra_weight_bytes=0, audit=proof)
        h = {"neon241": z}
        check_extra(h, "check", {"kv3"}, 5, rows=rows)
        self.assertRaises(ValueError, check_extra, h, "check", set(), 5, rows=rows)
        for key in proof:
            proof[key] += 1
            self.assertRaises(ValueError, check_extra, h, "check", {"kv3"}, 5, rows=rows)
            proof[key] -= 1
        z["mode"] = "on"
        self.assertRaises(ValueError, check_extra, h, "on", {"kv3"}, 5, rows=rows)
        z["audit"] = {}
        check_extra(h, "on", {"kv3"}, 5, rows=rows)

    def test_select_and_instrumentation(self):
        self.assertRaises(ValueError, path_config, "hc+select")
        h = {"select254": {"2-1-2-0": 15, "1-1-2-0": 24, "1-1-3-1": 6,
                           "2-0-2-0": 30, "1-0-2-1": 16, "1-0-3-0": 3}}
        check_extra(h, "on", {"select"}, 5)
        for key in ("neon252", "q225", "neon248", "wogate255"):
            self.assertRaises(ValueError, check_extra, {**h, key: {}}, "on", {"select"}, 5)
        h["select254"].update({"1-1-3-1": 5, "1-0-2-1": 17})
        self.assertRaises(ValueError, check_extra, h, "on", {"select"}, 5)

    def test_sampling(self):
        rows = [dict(t=6, k=5, new=0, draft_graph=5)]
        packed = 253*320*64*16*2
        head = dict(enabled=True, t6_mode=0, t5_mode=1, t6_flags=0, t5_flags=0, cores=24,
                    packed_bytes=packed, checks=dict(target=8, draft=8), draft_calls=1,
                    target_calls=1, t6=1, audit=dict(target=[0, 1], draft=[0, 1]))
        vg = dict(enabled=True, t6=1, early=1, late=1, checked=1, audit=dict(diff=0, calls=1))
        h = dict(neon248=dict(mode="check", cfg=dict(head=True, vg=True),
                              head=head, vg=vg, extra_weight_bytes=packed))
        flags = {"lm", "verify"}
        check_extra(h, "check", flags, 5, rows=rows)
        for t, k in ((head, "t5_mode"), (vg, "late"), (vg["audit"], "diff"),
                     (head["audit"]["draft"], 0), (head["audit"]["target"], 1)):
            old = t[k]
            t[k] = int(not old)
            self.assertRaises(ValueError, check_extra, h, "check", flags, 5, rows=rows)
            t[k] = old
        h["neon248"]["mode"] = "on"
        self.assertRaises(ValueError, check_extra, h, "on", flags, 5, rows=rows)
        head["audit"] = vg["audit"] = {}
        vg["checked"] = 0
        check_extra(h, "on", flags, 5, rows=rows)

    def test_tail16(self):
        path = "hc+reduce+wogate+next+markov+kv3+lookup+tail16"
        path_config(path)
        for flag in ("short", "select"):
            self.assertRaises(ValueError, path_config, path+"+"+flag)
        h = {"tail285": {"2-1-2-0": 15, "1-1-2-0": 24, "1-1-3-0": 6,
                         "2-0-2-2": 15, "1-0-2-3": 16, "1-0-3-3": 3}}
        check_extra(h, "on", {"tail16"}, 5)
        self.assertRaises(ValueError, check_extra, h, "on", set(), 5)
        h["tail285"]["2-0-2-3"] = h["tail285"].pop("2-0-2-2")
        self.assertRaises(ValueError, check_extra, h, "on", {"tail16"}, 5)

    def test_short(self):
        path_config("hc+reduce+out+next+markov+kv3+lookup+short")
        self.assertRaises(ValueError, path_config, "hc+markov+select+short")
        h = {"short274": {"2-1-2-0": 15, "1-1-2-0": 24, "1-1-3-0": 6,
                          "2-0-2-0": 30, "1-0-2-1": 16, "1-0-3-0": 3}}
        check_extra(h, "on", {"short"}, 5)
        for flags in (set(), {"select"}):
            self.assertRaises(ValueError, check_extra, h, "on", flags, 5)
        h["short274"]["1-1-3-1"] = h["short274"].pop("1-1-3-0")
        self.assertRaises(ValueError, check_extra, h, "on", {"short"}, 5)

    def test_draft_entry(self):
        path_config("hc+reduce+wogate+next+markov+kv3+lookup+super5")
        self.assertRaises(ValueError, path_config, "hc+reduce+wogate+next+markov+super5")
        self.assertRaises(ValueError, check_extra, {"neon272": draft_entry_proof(0)}, "on", set(), 7)
        h = dict(neon272=draft_entry_proof(0),
                 mark229=dict(captured=[1, 5], method=1, diff=0, inputs=0, calls=0))
        check_extra(h, "on", {"super5", "markov"}, 5)
        for bad in [dict(audit={"q": 0}), dict(captures={"0": 1}), dict(wo_source={"repack": 3})]:
            changed = dict(h, neon272=dict(h["neon272"], **bad))
            self.assertRaises(ValueError, check_extra, changed, "on", {"super5", "markov"}, 5)
        a = draft_entry_proof(7)["audit"]
        self.assertEqual([a["l0_calls"], a["l12_calls"], a["woa_calls"]], [7, 14, 21])
        self.assertFalse(any(v for k, v in a.items() if not k.endswith("_calls")))

    def test_gate_precast(self):
        path_config("hc+reduce+wogate+next+markov+kv3+lookup+precast")
        self.assertRaises(ValueError, path_config, "hc+reduce+out+next+markov+precast")
        h = dict(gate301=dict(variant=1, captured=120, w20=True))
        check_extra(h, "check", {"precast"}, 5)
        self.assertRaises(ValueError, check_extra, h, "on", set(), 5)
        h["gate301"]["variant"] = 0
        self.assertRaises(ValueError, check_extra, h, "check", {"precast"}, 5)

    def test_packed_inspection(self):
        def entry(n):
            return dict(weights=dict(w13_weight=["up", [n, 5120, 576], "torch.int32"],
                                     w2_weight=["down", [n, 2304, 640], "torch.int32"]))
        items = [dict(rank=i, target=entry(48), draft=entry(16)) for i in range(8)]
        self.assertRaises(ValueError, check_tiles, items)
        for item in items:
            target = item["target"]
            target["weights"]["w2_weight"][1:] = [[48, 20, 36, 256, 32], "torch.int8"]
            target["tile302"] = dict(layers=40, bytes_per_layer=283115520, columns=256, k=2304)
        check_tiles(items)
        self.assertRaises(ValueError, check_tiles, items[:7] + items[:1])
        items[-1]["target"]["tile302"]["layers"] = 39
        self.assertRaises(ValueError, check_tiles, items)
        items[-1]["target"]["tile302"]["layers"] = 40
        items[1]["draft"]["weights"]["w2_weight"][2] = "torch.int8"
        self.assertRaises(ValueError, check_tiles, items)

    def test_tile_and_qli(self):
        path_config("hc+reduce+wogate+next+markov+kv3+lookup+tile+qli")
        self.assertRaises(ValueError, path_config, "hc+reduce+out+next+markov+down+tile")
        ix = dict(schedule=64, c1=18, c2=12, source=2, consume=8, compact=3)
        tile = dict(packed=40, captures=120, audit=[0, 200], streams=2, usage={"6": 40, "128": 80})
        hooks = dict(ix291=ix, tile289=tile)
        flags = {"tile", "qli"}
        check_extra(hooks, "check", flags, 5)
        self.assertRaises(ValueError, check_extra, hooks, "on", flags, 5)
        self.assertRaises(ValueError, check_extra, hooks, "check", {"qli"}, 5)
        self.assertRaises(ValueError, check_extra, hooks, "check", {"tile"}, 5)
        for key, bad in (("streams", 0), ("streams", 5), ("packed", 39), ("captures", 119),
                         ("audit", [1, 200]), ("usage", {}), ("usage", {"6": 0}),
                         ("usage", {"6": 41}), ("usage", {"0": 40})):
            changed = dict(hooks, tile289=dict(tile, **{key: bad}))
            self.assertRaises(ValueError, check_extra, changed, "check", flags, 5)
        tile["audit"] = [0, 0]
        check_extra(hooks, "on", flags, 5)
        for key in ix:
            changed = dict(hooks, ix291=dict(ix, **{key: ix[key] + 1}))
            self.assertRaises(ValueError, check_extra, changed, "on", flags, 5)

    def test_lookup(self):
        path_config("hc+reduce+out+next+markov+kv3+lookup")
        self.assertRaises(ValueError, path_config, "hc+lookup")
        z = dict(generation=[5, 5], calls=[5, 5], audit=[0, 5, 0, 5])
        h = dict(look270=z)
        check_extra(h, "check", {"lookup"}, 5)
        for k, v in z.items():
            for i in range(len(v)):
                v[i] += 1
                self.assertRaises(ValueError, check_extra, h, "check", {"lookup"}, 5)
                v[i] -= 1
        self.assertRaises(ValueError, check_extra, h, "on", {"lookup"}, 5)
        z["audit"] = [0]*4
        check_extra(h, "on", {"lookup"}, 5)

    def test_gate_projection(self):
        path_config("hc+reduce+wogate+next+markov")
        self.assertRaises(ValueError, path_config, "hc+reduce+out+wogate+next+markov")
        h = dict(wogate255=dict(captured=120, grid=20, packed=40))
        check_extra(h, "on", {"wogate"}, 5)
        h["wogate255"]["packed"] = 39
        self.assertRaises(ValueError, check_extra, h, "on", {"wogate"}, 5)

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
