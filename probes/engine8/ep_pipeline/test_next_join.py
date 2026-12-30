"""八路跨层入口的补丁重建、布局与审计。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from next_join.stage import stage
from step_audit import bridge_counts


class NextJoin(unittest.TestCase):
    def test_stage(self):
        with TemporaryDirectory() as folder:
            target = Path(folder) / "staged"
            stage(target)
            self.assertRaises(FileExistsError, stage, target)
            kernel = (target/"join/p8.asc").read_text()
            self.assertIn("epjoin::fold223(", kernel)
            self.assertIn("KERNEL_TYPE_MIX_AIC_1_1", kernel)
            self.assertIn("if(audit) DataCopy", kernel)
            self.assertIn("x.size()==18", (target/"join/p8.cpp").read_text())
            self.assertTrue((target/"join/woa_bridge.h").is_file())

    def test_preload(self):
        with TemporaryDirectory() as folder:
            target = Path(folder) / "early"
            stage(target, early_qkv=True)
            text = (target/"join/p8.asc").read_text()
            start = text.index("packed_mhc(w,id);")
            end = text.index("CrossCoreWaitFlag(6);", start)
            for i in range(3):
                self.assertEqual(text[start:end].count(f"load_part(b,id,{i})"), 1)
            self.assertNotIn("load_part(qb,bid,", (target/"join/projection.h").read_text())

    def test_blocks(self):
        written = []
        for t in range(6):
            for offset, width in ((0, 1728), (1728, 1664), (3392, 1728)):
                self.assertLessEqual(offset+1728, 5120)
                written.extend(t*5120+offset+j for j in range(width))
        self.assertEqual(written, list(range(6*5120)))
        self.assertLessEqual(18*1728*2, 65536)
        self.assertLessEqual((2*65536+2048)+65536+18*128, 262144)

    def test_counts(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            def write(name, items):
                (root/(name+".jsonl")).write_text("".join(json.dumps(x)+"\n" for x in items))

            def row(size, k):
                return dict(prompt=size, details=[
                    dict(hooks=dict(neon117=dict(steady_rows=k))) for _ in range(8)])

            rows = [row(128, 63)] + [row(size, 18) for size in (128, 128, 2048, 2048)]
            rows += [row(size, 13) for size in (128, 2048, 128, 2048)]
            write("prepare-cpu", [dict(greedy_match=True)]*6)
            prep = [dict(prompt=size, tokens=64, coverage=[dict(eligible=63)]*8)
                    for size in (128, 128, 2048, 2048)]
            prep += [dict(prompt=size, step_ms=[1]*11, coverage=[])
                     for size in [128]*6+[2048]*6]
            write("prepare", prep)
            counts = bridge_counts(root, rows)
            self.assertEqual(counts[4], (135, 99*34+36*30))
            short = 99+126+378+108+26
            long = 36+126+63+108+26
            self.assertEqual(counts[-1], (short+long, short*34+long*30))
            rows[-1]["details"][2]["hooks"]["neon117"]["steady_rows"] += 1
            self.assertRaises(ValueError, bridge_counts, root, rows)
            rows[-1] = row(2048, 13)
            prep[1]["coverage"][0]["eligible"] = 62
            write("prepare", prep)
            self.assertRaises(ValueError, bridge_counts, root, rows)
